# Provenance copy of the script as run for the paper. Input and output locations are replaced by FITS_DIR, LOG_DIR and WORK_DIR.
import sys,os,glob,numpy as np,pandas as pd
sys.path.insert(0,".")
from fitsio_min import read_fits
from measure import pick,background,SCALE,CX,CY
from scipy.ndimage import gaussian_filter
import measure
DEF=np.array([(3675,1673),(2893,159),(4640,3035),(1516,1923),(2933,2624),(4682,1664),(1211,101),(415,2490)],float)  # fixed hot pixels (camera)
_c=measure.cands
def cands(a):
    c=_c(a)
    if c.empty: return c
    d=np.min(np.hypot(c.x.values[:,None]-DEF[:,0],c.y.values[:,None]-DEF[:,1]),axis=1)
    return c[d>8].reset_index(drop=True)
P=sys.argv[1]; BASE="FITS_DIR"
D=glob.glob(f"{BASE}/{P}_*")[0]; files=sorted(glob.glob(D+"/*.fit"))
M=pd.read_csv("WORK_DIR/fits_manifest_261030.csv",encoding="utf-8-sig")
rows=[];prev=None;imgs={}
for f in files:
    h,a=read_fits(f); c=cands(a); p=pick(c,prev)
    r=dict(file=os.path.basename(f),dir=os.path.basename(D),dateobs=h["DATE-OBS"],objra=h.get("OBJCTRA"),objdec=h.get("OBJCTDEC"))
    if p is not None:
        r.update(x=p.x,y=p.y,snr=p.snr,elong=p.elong,size=p["size"]); prev=(p.x,p.y)
    rows.append(r)
d=pd.DataFrame(rows).merge(M[["file","alt","az","status","illum","poserr_arcsec"]],on="file",how="left")
d["t"]=pd.to_datetime(d.dateobs)+pd.Timedelta(hours=9)
ts=(d.t-d.t.iloc[0]).dt.total_seconds().values
good=((d.snr>=15)&(d.elong<1.5)).fillna(False)
for it in range(3):
    g=d[good]; mx=g.x.rolling(5,center=True,min_periods=1).median(); my=g.y.rolling(5,center=True,min_periods=1).median()
    thr=40+4*np.median(np.diff(ts)) if len(ts)>1 else 40
    bad=np.hypot(g.x-mx,g.y-my)>thr; good[g.index[bad]]=False
g=d[good]; tg=ts[good.values]
def pred(t,v):
    if len(tg)==0: return np.nan
    if t<tg[0]: k=min(5,len(tg)); c=np.polyfit(tg[:k],v[:k],1) if k>1 else [0,v[0]]; return np.polyval(c,t)
    if t>tg[-1]: k=min(5,len(tg)); c=np.polyfit(tg[-k:],v[-k:],1) if k>1 else [0,v[-1]]; return np.polyval(c,t)
    return np.interp(t,tg,v)
d["xp"]=[pred(t,g.x.values) for t in ts]; d["yp"]=[pred(t,g.y.values) for t in ts]
out=[]
for i,row in d.iterrows():
    if np.isnan(row.xp): out.append(dict(fx=np.nan,fy=np.nan,fsnr=np.nan));continue
    h,a=read_fits(f"{D}/{row.file}")
    xp,yp=int(round(row.xp)),int(round(row.yp)); R=60
    xp=min(max(xp,0),a.shape[1]-1); yp=min(max(yp,0),a.shape[0]-1)
    y0,y1,x0,x1=max(yp-R,0),min(yp+R+1,a.shape[0]),max(xp-R,0),min(xp+R+1,a.shape[1])
    sub=a[max(y0-200,0):y1+200,max(x0-200,0):x1+200].astype(float)
    gg=gaussian_filter(sub-np.median(sub),4.0)
    oy,ox=y0-max(y0-200,0),x0-max(x0-200,0)
    for dx_,dy_ in DEF:
        yy,xx=int(dy_)-(y0-oy),int(dx_)-(x0-ox)
        if -10<=yy<gg.shape[0]+10 and -10<=xx<gg.shape[1]+10: gg[max(yy-10,0):yy+11,max(xx-10,0):xx+11]=np.median(gg)
    w=gg[oy:oy+(y1-y0),ox:ox+(x1-x0)]
    med=np.median(gg); mad=1.4826*np.median(np.abs(gg-med)) or np.std(gg) or 1
    j=np.unravel_index(np.argmax(w),w.shape)
    out.append(dict(fx=x0+j[1],fy=y0+j[0],fsnr=(w[j]-med)/mad))
d=pd.concat([d,pd.DataFrame(out)],axis=1)
d["det"]=np.where(d.fsnr>=5,"yes","no")
d["fdx"]=(d.fx-CX)*SCALE/60; d["fdy"]=(d.fy-CY)*SCALE/60; d["fdist"]=np.hypot(d.fdx,d.fdy)
d["in_fov"]=(d.fx>5)&(d.fx<4779)&(d.fy>5)&(d.fy<3185)
d["jump"]=np.hypot(d.x-d.xp,d.y-d.yp)
d.to_csv(f"d1030/meas_{P}_final.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_rows",400)
d["n"]=d.file.str.extract(r"-(\d+)\.fit")
print(d[["n","t","alt","az","status","illum","x","y","snr","elong","fx","fy","fsnr","det","fdx","fdy","fdist"]].round(2).to_string())
y=d[d.det=="yes"]; print("det",len(y),"/",len(d),"fdist med %.2f min %.2f max %.2f"%(y.fdist.median(),y.fdist.min(),y.fdist.max()))
