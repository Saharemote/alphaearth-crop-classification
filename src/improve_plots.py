from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ORDER=['RF_S2','RF_AE','RF_Combined','XGB_S2','XGB_AE','XGB_Combined']
NAMES=['RF · S2','RF · AE','RF · Combined','XGB · S2','XGB · AE','XGB · Combined']
CROPS=['Corn','Potato','Winter wheat','Alfalfa']
COLORS=['#777777','#0072B2','#009E73']*2
CROP_COLORS=['#E6B422','#D55E00','#CCB9A2','#007F5F']
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'axes.titleweight':'bold'})

def save(fig, dest, name):
    fig.savefig(dest/f'{name}.png',dpi=350,bbox_inches='tight',pad_inches=.15)
    fig.savefig(dest/f'{name}.pdf',bbox_inches='tight',pad_inches=.15)
    plt.close(fig)

def plots(out,dest):
    out=Path(out);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(out/'metrics.csv').set_index('experiment').loc[ORDER]; c=pd.read_csv(out/'class_metrics.csv'); b=pd.read_csv(out/'block_bootstrap.csv').set_index('experiment').loc[ORDER]
    y=np.arange(6)
    fig,ax=plt.subplots(figsize=(8.6,4.7),layout='constrained');v=m.macro_f1.to_numpy()*100
    for i in range(6):
        ax.plot([b.f1_lo.iloc[i]*100,b.f1_hi.iloc[i]*100],[i,i],color=COLORS[i],lw=2);ax.scatter(v[i],i,c=COLORS[i],s=70,zorder=3,edgecolors='white');ax.text(98.55,i,f'{v[i]:.2f}',va='center',ha='left',fontsize=10)
    ax.set(yticks=y,yticklabels=NAMES,xlim=(93.5,99.7),xlabel='Macro F1 (%)',title='Spatial holdout performance');ax.invert_yaxis();ax.grid(axis='x',alpha=.22);ax.axhline(2.5,color='.8',lw=.8);ax.text(.01,-.18,'95% block-bootstrap intervals',transform=ax.transAxes,fontsize=9);save(fig,dest,'01_macro_f1_intervals')
    fig,ax=plt.subplots(figsize=(8.5,4.3),layout='constrained'); cols=['accuracy','balanced_accuracy','macro_f1','kappa','macro_iou']; arr=m[cols].to_numpy()*100
    im=ax.imshow(arr,cmap='YlGnBu',vmin=92,vmax=99,aspect='auto');ax.set_xticks(range(5),['Accuracy','Balanced\naccuracy','Macro F1','Kappa','Macro IoU']);ax.set_yticks(y,NAMES)
    for i in range(6):
        for j in range(5):ax.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',color='white' if arr[i,j]>96.7 else '#172b3a')
    ax.set_title('Model performance across metrics (%)');fig.colorbar(im,ax=ax,label='Score (%)',shrink=.8);save(fig,dest,'02_metric_heatmap')
    fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained');arr=c.pivot(index='experiment',columns='crop',values='f1').loc[ORDER,CROPS].to_numpy()*100;im=ax.imshow(arr,cmap='YlGnBu',vmin=92,vmax=100,aspect='auto');ax.set_xticks(range(4),CROPS);ax.set_yticks(y,NAMES)
    for i in range(6):
        for j in range(4):ax.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',color='white' if arr[i,j]>96.8 else '#172b3a')
    ax.set_title('Crop-wise F1-score (%)');fig.colorbar(im,ax=ax,label='F1 (%)',shrink=.8);save(fig,dest,'03_crop_f1')
    fig,ax=plt.subplots(figsize=(8.4,3.7),layout='constrained'); ids=[1,2,4,5]
    for k,i in enumerate(ids):
        base=0 if i<3 else 3;v=(m.macro_f1.iloc[i]-m.macro_f1.iloc[base])*100;lo=b.delta_vs_S2_lo.iloc[i]*100;hi=b.delta_vs_S2_hi.iloc[i]*100;ax.plot([lo,hi],[k,k],lw=2,color=COLORS[i]);ax.scatter(v,k,s=65,color=COLORS[i]);ax.text(2.25,k,f'+{v:.2f}',va='center',fontsize=10)
    ax.axvline(0,color='.3',ls='--');ax.set(yticks=range(4),yticklabels=[NAMES[i] for i in ids],xlabel='Macro F1 gain over same-algorithm S2 (percentage points)',title='Added value of satellite embeddings',xlim=(-.2,2.75));ax.invert_yaxis();ax.grid(axis='x',alpha=.2);save(fig,dest,'04_paired_improvement')
    fig,axs=plt.subplots(2,3,figsize=(12,8),layout='constrained');ims=[]
    for i,(ax,n) in enumerate(zip(axs.flat,ORDER)):
        mat=pd.read_csv(out/f'confusion_{n}.csv',index_col=0).to_numpy(); pct=mat/mat.sum(axis=1,keepdims=True)*100; im=ax.imshow(pct,cmap='Blues',vmin=0,vmax=100);ims.append(im)
        for r in range(4):
            for j in range(4):ax.text(j,r,f'{pct[r,j]:.1f}%\n({mat[r,j]})',ha='center',va='center',fontsize=9,color='white' if pct[r,j]>55 else '#172b3a')
        ax.set_xticks(range(4),['Corn','Potato','Wheat','Alfalfa'],rotation=25,ha='right');ax.set_yticks(range(4),['Corn','Potato','Wheat','Alfalfa']);ax.set_title(NAMES[i]);ax.set_xlabel('Predicted');ax.set_ylabel('CDL reference')
    fig.colorbar(ims[0],ax=axs,label='Row-normalized percentage',shrink=.75);fig.suptitle('Spatial holdout confusion matrices',fontsize=15,fontweight='bold');save(fig,dest,'05_confusion_matrices')
    s=pd.read_csv(out/'split_counts.csv').set_index('split').loc[['development','test','buffer_excluded']];fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained');left=np.zeros(4)
    for role,color in zip(s.index,['#0072B2','#E69F00','#999999']):
        values=s.loc[role].to_numpy();ax.barh(CROPS,values,left=left,color=color,label=role.replace('_',' ').title());
        for i,v in enumerate(values):ax.text(left[i]+v/2,i,str(v),ha='center',va='center',fontsize=9,color='white' if role=='development' else 'black')
        left+=values
    ax.set(xlabel='Samples',title='Spatial split by crop');ax.invert_yaxis();ax.legend(loc='lower center',bbox_to_anchor=(.5,-.36),ncol=3,frameon=False);save(fig,dest,'06_spatial_split_counts')
    if (out/'split.csv').exists():
        d=pd.read_csv(out/'split.csv');fig,ax=plt.subplots(figsize=(7,6),layout='constrained');
        for role,color in zip(s.index,['#0072B2','#E69F00','#999999']):
            q=d[d.split==role];ax.scatter((10*q.col-5)/1000,(10*q.row+5)/1000,s=4,c=color,label=role.replace('_',' ').title(),alpha=.7)
        ax.set(aspect='equal',xlabel='Grid easting (km)',ylabel='Grid northing (km)',title='Spatial holdout and buffer samples');ax.legend(frameon=False,markerscale=2);save(fig,dest,'07_spatial_split_map')
    for n in ORDER:
        p=out/f'importance_{n}.csv'
        if not p.exists():continue
        d=pd.read_csv(p).nlargest(15,'importance').sort_values('importance');fig,ax=plt.subplots(figsize=(8,5),layout='constrained');ax.barh(d.feature,d.importance,color=['#0072B2' if f.startswith('A') else '#009E73' for f in d.feature]);ax.set(xlabel='Model-specific feature importance',title=n.replace('_',' ')+' | Top 15 features');ax.grid(axis='x',alpha=.2);save(fig,dest,'importance_'+n)

def maps(out, stack, dest):
    import rasterio
    from rasterio.enums import Resampling
    out=Path(out);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cmap=ListedColormap(CROP_COLORS);norm=BoundaryNorm([.5,1.5,2.5,3.5,4.5],4);cmap.set_bad('#f1f1f1')
    with rasterio.open(stack) as src:
        idx=list(src.descriptions).index('label')+1
        for n in ORDER:
            p=out/'maps'/f'{n}.tif'
            if not p.exists():continue
            with rasterio.open(p) as r:
                assert r.crs==src.crs and r.transform==src.transform and (r.width,r.height)==(src.width,src.height),'Raster grid mismatch'
                z=r.read(masked=True);ref=src.read(idx,masked=True);ref=np.ma.masked_where(~np.isin(ref,[1,2,3,4]),ref);ext=[v/1000 for v in (r.bounds.left,r.bounds.right,r.bounds.bottom,r.bounds.top)]
            fig,axs=plt.subplots(2,2,figsize=(10,9),layout='constrained');a=axs.ravel();a[0].imshow(ref,cmap=cmap,norm=norm,extent=ext,interpolation='nearest');a[1].imshow(z[0],cmap=cmap,norm=norm,extent=ext,interpolation='nearest');im=a[2].imshow(z[1],cmap='viridis',vmin=.25,vmax=1,extent=ext,interpolation='nearest');err=ListedColormap(['#009E73','#D55E00']);err.set_bad('#f1f1f1');a[3].imshow(z[2],cmap=err,vmin=0,vmax=1,extent=ext,interpolation='nearest');
            for ax,t in zip(a,['(a) CDL reference','(b) Conditional prediction','(c) Maximum model probability','(d) Held-out block agreement']):
                ax.set_title(t,loc='left',fontsize=11);ax.set_aspect('equal');ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4));ax.ticklabel_format(style='plain',useOffset=False);ax.set(xlabel='Easting (km)',ylabel='Northing (km)');ax.set_facecolor('#f1f1f1')
            # Scale bar in projected kilometres.
            x=ext[0]+.06*(ext[1]-ext[0]); y=ext[2]+.07*(ext[3]-ext[2]);length=2 if ext[1]-ext[0]>5 else 1;a[0].plot([x,x+length],[y,y],color='black',lw=3);a[0].text(x+length/2,y+.02*(ext[3]-ext[2]),f'{length} km',ha='center',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.8))
            a[0].legend(handles=[Patch(color=c,label=l) for c,l in zip(CROP_COLORS,CROPS)],loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=9);a[3].legend(handles=[Patch(color='#009E73',label='Match'),Patch(color='#D55E00',label='Mismatch'),Patch(color='#f1f1f1',label='Not evaluated')],loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=9);fig.colorbar(im,ax=a[2],shrink=.75,label='Uncalibrated probability');fig.suptitle(n.replace('_',' ')+' | Filer demonstration area, 2024\nCDL-conditioned predictions · EPSG:5070',fontsize=15,fontweight='bold');save(fig,dest,'map_'+n)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--dest',required=True);p.add_argument('--stack');a=p.parse_args();plots(a.results,a.dest)
    if a.stack:maps(a.results,a.stack,a.dest)
