"""Windowed raster prediction. Errors are restricted to held-out blocks; map domain is CDL-conditioned."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import json

def run(stack,results):
    out=Path(results); dest=out/'maps';dest.mkdir(exist_ok=True)
    qc=json.loads((out/'qc.json').read_text());bp=qc['block_m']//10
    splits=pd.read_csv(out/'split.csv');test=splits[splits.split=='test'];testblocks=set(zip(test.col//bp,test.row//bp))
    with rasterio.open(stack) as src:
        names=list(src.descriptions)
        if any(n is None for n in names):raise ValueError('GeoTIFF must retain Earth Engine band descriptions. Do not rename or merge without preserving them.')
        ix={n:i+1 for i,n in enumerate(names)}
        profile=src.profile.copy();profile.update(count=3,dtype='float32',nodata=-9999,compress='deflate')
        for path in sorted((out/'models').glob('*.joblib')):
            obj=joblib.load(path);model=obj['model'];features=obj['features'];name=path.stem
            with rasterio.open(dest/f'{name}.tif','w',**profile) as dst:
                dst.descriptions=('crop_class','max_probability','heldout_error')
                for _,win in src.block_windows(1):
                    x=src.read([ix[n] for n in features],window=win); lab,col,row=src.read([ix[n] for n in ['label','col','row']],window=win)
                    valid=np.isin(lab,[1,2,3,4]) & np.isfinite(x).all(axis=0)&(x!=-9999).all(axis=0)&(col!=-9999)&(row!=-9999)
                    z=np.full((3,*lab.shape),-9999,dtype='float32')
                    if valid.any():
                        f=x[:,valid].T;p=model.predict(f)+1;z[0,valid]=p;z[1,valid]=model.predict_proba(f).max(axis=1)
                        cb=np.floor_divide(col[valid].astype(int),bp);rb=np.floor_divide(row[valid].astype(int),bp)
                        hold=np.array([(a,b) in testblocks for a,b in zip(cb,rb)])
                        z[2,valid]=np.where(hold,(p!=lab[valid]).astype(float),-9999)
                    dst.write(z,window=win)
            with rasterio.open(dest/f'{name}.tif') as r:
                h,w=r.height,r.width;shape=(min(h,1200),min(w,1200));z=r.read(out_shape=(3,*shape),masked=True);extent=(r.bounds.left,r.bounds.right,r.bounds.bottom,r.bounds.top)
                ref=src.read(ix['label'],out_shape=shape,masked=True);ref=np.ma.masked_where(~np.isin(ref,[1,2,3,4]),ref)
                cmap=ListedColormap(['#ffd700','#ff6347','#d2b48c','#228b22']);norm=BoundaryNorm([.5,1.5,2.5,3.5,4.5],4)
                fig,axs=plt.subplots(2,2,figsize=(12,10));axs[0,0].imshow(ref,cmap=cmap,norm=norm,extent=extent);axs[0,0].set_title('CDL reference');axs[0,1].imshow(z[0],cmap=cmap,norm=norm,extent=extent);axs[0,1].set_title('Conditional crop prediction');im=axs[1,0].imshow(z[1],vmin=.25,vmax=1,extent=extent);fig.colorbar(im,ax=axs[1,0],shrink=.7);axs[1,0].set_title('Maximum model probability');axs[1,1].imshow(z[2],cmap=ListedColormap(['#69ad82','#d34f4f']),vmin=0,vmax=1,extent=extent);axs[1,1].set_title('Held-out blocks only: green match, red mismatch')
                for ax in axs.flat:ax.set_xlabel('Easting (m)');ax.set_ylabel('Northing (m)');ax.ticklabel_format(style='plain',useOffset=False)
                fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(cmap.colors,['Corn','Potato','Winter wheat','Alfalfa'])],loc='lower center',ncol=4);fig.suptitle(name+' | 2024 | CDL-conditioned demo');fig.tight_layout(rect=(0,.04,1,.96));fig.savefig(dest/f'{name}.png',dpi=160);plt.close(fig)
            print('Mapped',name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stack',required=True);p.add_argument('--results',required=True);a=p.parse_args();run(a.stack,a.results)
