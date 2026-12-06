"""Paired six-model benchmark; fixed spatial holdout + buffered grouped CV."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,cohen_kappa_score,confusion_matrix,precision_recall_fscore_support,jaccard_score)
from xgboost import XGBClassifier
import joblib
CLASSES=np.arange(4); NAMES=['Corn','Potato','Winter wheat','Alfalfa']; SEED=42

def metrics(y,p):
    return dict(accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),macro_f1=f1_score(y,p,labels=CLASSES,average='macro',zero_division=0),kappa=cohen_kappa_score(y,p),macro_iou=jaccard_score(y,p,labels=CLASSES,average='macro',zero_division=0))

def make_model(kind,depth):
    if kind=='RF': return RandomForestClassifier(n_estimators=150,max_depth=depth,random_state=SEED,n_jobs=2)
    return XGBClassifier(n_estimators=150,max_depth=depth,learning_rate=.1,subsample=.9,colsample_bytree=.9,objective='multi:softprob',num_class=4,eval_metric='mlogloss',tree_method='hist',random_state=SEED,n_jobs=2)

def buffered(train,test,xy,block_pixels,buffer_pixels):
    # Exclude training points within buffer of any held-out block rectangle.
    pts=xy[train]; keep=np.ones(len(train),bool)
    for b in np.unique(xy[test]//block_pixels,axis=0):
        lo=b*block_pixels; hi=lo+block_pixels
        d=np.maximum(np.maximum(lo-pts,pts-hi),0)
        keep &= (d*d).sum(axis=1)>=buffer_pixels**2
    return train[keep]

def require_classes(y,idx):
    if set(y[idx])!=set(CLASSES): raise ValueError('A split lacks a crop class. Increase samples or revise block size BEFORE inspecting test scores.')

def run(csv,out,block_m=5000,buffer_m=500):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); (out/'models').mkdir(exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    raw=pd.read_csv(csv); s2=sorted(c for c in raw if c.startswith('S2_')); ae=[f'A{i:02d}' for i in range(64)]
    if len(s2)!=39: raise ValueError(f'Expected 39 S2 features, got {len(s2)}')
    cols=s2+ae+['label','col','row']; d=raw[cols].replace([np.inf,-np.inf,-9999],np.nan).dropna().copy()
    if not d.label.isin([1,2,3,4]).all(): raise ValueError('Unexpected labels')
    if d.groupby(['col','row']).label.nunique().max()>1: raise ValueError('Conflicting pixel labels')
    d=d.drop_duplicates(['col','row']).reset_index(drop=True); y=d.label.to_numpy(dtype=int)-1; xy=d[['col','row']].to_numpy(dtype=int)
    bp=block_m//10; buf=buffer_m/10; blocks=xy//bp; groups=np.array([f'{a}_{b}' for a,b in blocks]); ix=np.arange(len(d))
    require_classes(y,ix)
    split=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
    dev,test=next(split.split(d,y,groups)); dev=buffered(dev,test,xy,bp,buf)
    require_classes(y,dev); require_classes(y,test); assert not set(groups[dev])&set(groups[test])
    cv=[]
    for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(d.iloc[dev],y[dev],groups[dev]):
        tr,va=buffered(dev[a],dev[b],xy,bp,buf),dev[b]; require_classes(y,tr);require_classes(y,va);assert not set(groups[tr])&set(groups[va]);cv.append((tr,va))
    d['block']=groups;d['split']='buffer_excluded';d.loc[dev,'split']='development';d.loc[test,'split']='test';d[['col','row','label','block','split']].to_csv(out/'split.csv',index=False)
    pd.crosstab(d.split,d.label).to_csv(out/'split_counts.csv');
    (out/'qc.json').write_text(json.dumps(dict(raw_rows=len(raw),clean_rows=len(d),block_m=block_m,buffer_m=buffer_m,seed=SEED,n_blocks=len(set(groups)),test_blocks=len(set(groups[test])),development_blocks=len(set(groups[dev]))),indent=2))
    fig,ax=plt.subplots(figsize=(8,6));
    for role,z in d.groupby('split'): ax.scatter(z.col*10,z.row*10,s=3,label=role)
    ax.legend();ax.set_aspect('equal');ax.set_xlabel('Grid column × 10 m');ax.set_ylabel('Grid row × 10 m');fig.savefig(out/'figures/split.png',dpi=180);plt.close(fig)
    rows=[]; per=[]; tune=[]; folds=[]; predictions=d.loc[test,['col','row','label','block']].copy();
    for kind in ['RF','XGB']:
      for feature_name,features in [('S2',s2),('AE',ae),('Combined',s2+ae)]:
        name=f'{kind}_{feature_name}'; X=d[features].to_numpy(dtype=np.float32); scores=[]
        for depth in ([12,None] if kind=='RF' else [4,7]):
          values=[]
          for fold,(tr,va) in enumerate(cv):
            m=make_model(kind,depth);m.fit(X[tr],y[tr]); sc=metrics(y[va],m.predict(X[va]));values.append(sc['macro_f1']);folds.append(dict(experiment=name,depth=str(depth),fold=fold,**sc))
          scores.append((np.mean(values),depth));tune.append(dict(experiment=name,depth=str(depth),mean_cv_macro_f1=np.mean(values),sd_cv_macro_f1=np.std(values)))
        best,depth=max(scores,key=lambda v:v[0]);m=make_model(kind,depth);m.fit(X[dev],y[dev]);p=m.predict(X[test]);prob=m.predict_proba(X[test]);predictions[name]=p+1;predictions[name+'_confidence']=prob.max(axis=1)
        rows.append(dict(experiment=name,cv_macro_f1=best,depth=str(depth),**metrics(y[test],p)))
        pr,re,f,s=precision_recall_fscore_support(y[test],p,labels=CLASSES,zero_division=0);iou=jaccard_score(y[test],p,labels=CLASSES,average=None,zero_division=0)
        for i in CLASSES:per.append(dict(experiment=name,crop=NAMES[i],precision=pr[i],recall=re[i],f1=f[i],iou=iou[i],support=s[i]))
        cm=confusion_matrix(y[test],p,labels=CLASSES);pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(out/f'confusion_{name}.csv')
        fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(cm,cmap='Blues');ax.set_xticks(CLASSES,NAMES,rotation=30,ha='right');ax.set_yticks(CLASSES,NAMES);ax.set(xlabel='Predicted',ylabel='CDL reference',title=name)
        for i in CLASSES:
          for j in CLASSES:ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/f'figures/confusion_{name}.png',dpi=180);plt.close(fig)
        pd.DataFrame({'feature':features,'importance':m.feature_importances_}).sort_values('importance',ascending=False).to_csv(out/f'importance_{name}.csv',index=False)
        joblib.dump(dict(model=m,features=features),out/f'models/{name}.joblib')
        print(name,rows[-1],flush=True)
    results=pd.DataFrame(rows);results.to_csv(out/'metrics.csv',index=False);pd.DataFrame(per).to_csv(out/'class_metrics.csv',index=False);pd.DataFrame(tune).to_csv(out/'tuning.csv',index=False);pd.DataFrame(folds).to_csv(out/'cv_folds.csv',index=False);predictions.to_csv(out/'test_predictions.csv',index=False)
    # Paired block bootstrap of fixed holdout predictions; conditional on available held-out blocks.
    rng=np.random.default_rng(SEED); b=predictions.block.to_numpy(); unique=np.unique(b); by=[np.flatnonzero(b==k) for k in unique]; names=results.experiment.tolist(); yy=predictions.label.to_numpy()-1; boot=[]
    for _ in range(300):
      ids=np.concatenate([by[i] for i in rng.integers(0,len(by),len(by))]);
      if len(np.unique(yy[ids]))<4:continue
      boot.append([f1_score(yy[ids],predictions[n].to_numpy()[ids]-1,labels=CLASSES,average='macro',zero_division=0) for n in names])
    if boot:
      arr=np.array(boot); ci=[]
      for j,n in enumerate(names):
        base=names.index(n.split('_')[0]+'_S2');diff=arr[:,j]-arr[:,base];ci.append(dict(experiment=n,f1_lo=np.quantile(arr[:,j],.025),f1_hi=np.quantile(arr[:,j],.975),delta_vs_S2_lo=np.quantile(diff,.025),delta_vs_S2_hi=np.quantile(diff,.975),replicates=len(arr),test_blocks=len(unique)))
      pd.DataFrame(ci).to_csv(out/'block_bootstrap.csv',index=False)
    ax=results.set_index('experiment')[['accuracy','macro_f1','balanced_accuracy']].plot.bar(figsize=(10,5),ylim=(0,1));ax.set_ylabel('Score');plt.tight_layout();plt.savefig(out/'figures/model_comparison.png',dpi=180);plt.close()
    print('Results saved:',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--out',required=True);p.add_argument('--block-m',type=int,default=5000);p.add_argument('--buffer-m',type=int,default=500);a=p.parse_args();run(a.csv,a.out,a.block_m,a.buffer_m)
