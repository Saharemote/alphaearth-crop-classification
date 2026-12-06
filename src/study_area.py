"""Four-panel study area and separate CDL map; uses exported pixel indices."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import requests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely.geometry import box

CRS='EPSG:5070'
CROPS={1:'Corn',2:'Potato',3:'Winter wheat',4:'Alfalfa'}
COLORS={1:'#E6B422',2:'#D55E00',3:'#CCB9A2',4:'#007F5F'}
OTHER='#E8E8E8'
BASE='https://www2.census.gov/geo/tiger/GENZ2018/shp/'

def read_boundary(folder, name):
    p=folder/name
    if not p.exists():
        r=requests.get(BASE+name,timeout=180); r.raise_for_status()
        p.write_bytes(r.content)
    return gpd.read_file(p).to_crs(CRS)

def coordinates(src):
    assert src.crs.to_epsg()==5070 and np.allclose(src.res,(10,10)) and src.count==106
    names=list(src.descriptions)
    col=src.read(names.index('col')+1,masked=True).astype('float64').filled(np.nan)
    row=src.read(names.index('row')+1,masked=True).astype('float64').filled(np.nan)
    rr,cc=np.where(np.isfinite(col)&np.isfinite(row)&(col!=-9999)&(row!=-9999))
    assert len(rr)>1,'No valid coordinate pixels'
    ids=np.random.default_rng(42).choice(len(rr),min(5000,len(rr)),replace=False)
    r,c=rr[ids],cc[ids]; x,y=rasterio.transform.xy(src.transform,r,c,offset='center')
    # Verified for the 2024 export: positive row direction, not GeoTIFF row direction.
    ex=10*col[r,c]-5; ey=10*row[r,c]+5
    errors=np.max(np.abs(ex-np.asarray(x).ravel())),np.max(np.abs(ey-np.asarray(y).ravel()))
    assert max(errors)<.1, f'Coordinate reconstruction failed: {errors}'
    print('Coordinate reconstruction PASSED; maximum errors (m):',errors)

def zoom(ax,gdf,margin=.07):
    x,y,X,Y=gdf.total_bounds; dx=(X-x)*margin;dy=(Y-y)*margin
    ax.set(xlim=(x-dx,X+dx),ylim=(y-dy,Y+dy),aspect='equal')

def format_map(ax,km):
    ax.set(xlabel='Easting (km)',ylabel='Northing (km)',aspect='equal')
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda x,p:f'{x/1000:.0f}'));axis.set_major_locator(MaxNLocator(5))
    ax.annotate('',xy=(.94,.92),xytext=(.94,.80),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',color='black',lw=1.5))
    ax.text(.94,.94,'GN',transform=ax.transAxes,ha='center',weight='bold')
    bar=AnchoredSizeBar(ax.transData,km*1000,f'{km} km','lower right',pad=.5,color='black',frameon=True,size_vertical=(ax.get_ylim()[1]-ax.get_ylim()[0])*.006)
    bar.patch.set_facecolor('white');bar.patch.set_edgecolor('none');ax.add_artist(bar)

def save(fig,dest,name):
    for ext in ('png','pdf'):fig.savefig(dest/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)

def run(csv,stack,dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);bd=dest/'boundaries';bd.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':11,'axes.titleweight':'bold','pdf.fonttype':42,'savefig.facecolor':'white'})
    states=read_boundary(bd,'cb_2018_us_state_500k.zip');counties=read_boundary(bd,'cb_2018_us_county_500k.zip')
    usa=states[~states.STUSPS.isin(['AK','HI','PR','VI','GU','AS','MP'])];idaho=states[states.STATEFP=='16'];ic=counties[counties.STATEFP=='16'];county=ic[ic.NAME=='Twin Falls'];assert len(county)==1
    with rasterio.open(stack) as src:
        coordinates(src);bounds=src.bounds;lab=src.read(list(src.descriptions).index('label')+1,masked=True).astype('float64').filled(np.nan)
    extent=gpd.GeoDataFrame({'name':['Raster prediction extent']},geometry=[box(*bounds)],crs=CRS)
    df=pd.read_csv(csv);df=df[df.label.isin(CROPS)&np.isfinite(df.col)&np.isfinite(df.row)].copy();assert len(df)>0
    df['x']=10*df.col-5;df['y']=10*df.row+5;df['crop']=df.label.map(CROPS)
    pts=gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df.x,df.y),crs=CRS)
    inside=pts.geometry.within(county.geometry.iloc[0].buffer(1000)).mean();assert inside>.98,f'County location check failed: {inside:.2%}'
    print('Samples inside buffered Census boundary:',f'{inside:.2%}');print(pts.crop.value_counts())
    lab=np.ma.masked_where(~np.isin(lab,[0,1,2,3,4]),lab);cmap=ListedColormap([OTHER,*COLORS.values()]);cmap.set_bad('white');norm=BoundaryNorm(np.arange(-.5,5.5),5)
    ex=[bounds.left,bounds.right,bounds.bottom,bounds.top]
    fig,axs=plt.subplots(2,2,figsize=(13,12));a,b,c,d=axs.flat
    usa.plot(ax=a,color='#E5E5E5',edgecolor='#AAAAAA',linewidth=.4);idaho.plot(ax=a,color='#80B1D3',edgecolor='black');zoom(a,usa);a.set_axis_off();a.set_title('(a) Contiguous United States',loc='left')
    ip=idaho.geometry.representative_point().iloc[0];a.annotate('Idaho',(ip.x,ip.y),xytext=(.08,.88),textcoords='axes fraction',arrowprops={'arrowstyle':'-'})
    ic.plot(ax=b,color='#EEEEEE',edgecolor='#888888',linewidth=.55);county.plot(ax=b,color='#B2182B',edgecolor='black');zoom(b,idaho);b.set_axis_off();b.set_title('(b) Idaho',loc='left');cp=county.geometry.representative_point().iloc[0];b.annotate('Twin Falls County',(cp.x,cp.y),xytext=(.03,.06),textcoords='axes fraction',arrowprops={'arrowstyle':'-'})
    county.plot(ax=c,color='#F2F2F2',edgecolor='black');q=pts.sample(frac=1,random_state=42);c.scatter(q.x,q.y,c=q.label.map(COLORS),s=4,alpha=.75,linewidths=0,rasterized=True);extent.boundary.plot(ax=c,color='#2166AC',linestyle='--',linewidth=1.8);zoom(c,county);format_map(c,20);c.set_title('(c) Crop sample distribution',loc='left')
    d.imshow(lab,cmap=cmap,norm=norm,extent=ex,origin='upper',interpolation='nearest',rasterized=True);format_map(d,2);d.set_title('(d) USDA CDL reference — 2024',loc='left')
    handles=[Patch(color=COLORS[i],label=f'{n} (n={(pts.label==i).sum():,})') for i,n in CROPS.items()]+[Patch(color=OTHER,label='Other land cover'),Patch(facecolor='none',edgecolor='black',label='County boundary'),Line2D([0],[0],color='#2166AC',ls='--',label='Raster prediction extent')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.045),ncol=4,frameon=False);fig.suptitle('Study Area and Crop Sampling Distribution',fontsize=20,weight='bold',y=.98);fig.text(.5,.945,f'Twin Falls County, Idaho | 2024 | 10 m grid | {len(pts):,} samples',ha='center');fig.text(.5,.018,'Sources: US Census Bureau (2018), USDA CDL (2024), Google Earth Engine. GN = grid north.',ha='center',fontsize=9);fig.subplots_adjust(top=.90,bottom=.14,wspace=.25,hspace=.30);save(fig,dest,'00_Study_Area')
    fig,ax=plt.subplots(figsize=(8,8));ax.imshow(lab,cmap=cmap,norm=norm,extent=ex,interpolation='nearest',origin='upper',rasterized=True);format_map(ax,2);ax.set_title('USDA CDL reference — 2024');ax.legend(handles=[Patch(color=COLORS[i],label=n) for i,n in CROPS.items()]+[Patch(color=OTHER,label='Other land cover')],loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3,frameon=False);save(fig,dest,'00b_CDL_Reference_Map')
    pts[['label','crop','col','row','x','y','geometry']].to_file(dest/'study_area_crop_samples.gpkg',layer='crop_samples',driver='GPKG');county.to_file(dest/'Twin_Falls_County.gpkg',layer='study_area',driver='GPKG');extent.to_file(dest/'Raster_Prediction_Extent.gpkg',layer='prediction_extent',driver='GPKG')
    print('Study area figures saved to',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--stack',required=True);p.add_argument('--dest',required=True);a=p.parse_args();run(a.csv,a.stack,a.dest)
