# Provenance copy of the script as run for the paper. Input and output locations are replaced by FITS_DIR, LOG_DIR and WORK_DIR.
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,".")
from fitsio_min import read_fits
from measure import background, SCALE, CX, CY
from scipy.ndimage import gaussian_filter
P=sys.argv[1]; base="FITS_DIR/by_pass"
d=pd.read_csv(f"d1016/meas_{P}_rev.csv"); d["t"]=pd.to_datetime(d.t)
ts=(d.t-d.t.iloc[0]).dt.total_seconds().values
good=(d.snr>=15)&(d.elong<1.5)
# robust track: reject jumps vs running median, then interpolate; linear extrapolation from 5 end points
for it in range(3):
    g=d[good]; mx=g.x.rolling(5,center=True,min_periods=1).median(); my=g.y.rolling(5,center=True,min_periods=1).median()
    bad=np.hypot(g.x-mx,g.y-my)>40; good[g.index[bad]]=False
g=d[good]; tg=ts[good.values]
def pred(t,v):
    if t<tg[0]:
        k=min(5,len(tg)); c=np.polyfit(tg[:k],v[:k],1) if k>1 else [0,v[0]]; return np.polyval(c,t)
    if t>tg[-1]:
        k=min(5,len(tg)); c=np.polyfit(tg[-k:],v[-k:],1) if k>1 else [0,v[-1]]; return np.polyval(c,t)
    return np.interp(t,tg,v)
d["xp"]=[pred(t,g.x.values) for t in ts]; d["yp"]=[pred(t,g.y.values) for t in ts]
out=[]
for i,row in d.iterrows():
    h,a=read_fits(f"{base}/{row.dir}/{row.file}")
    xp,yp=int(round(row.xp)),int(round(row.yp)); R=60
    y0,y1,x0,x1=max(yp-R,0),min(yp+R+1,a.shape[0]),max(xp-R,0),min(xp+R+1,a.shape[1])
    sub=a[max(y0-200,0):y1+200,max(x0-200,0):x1+200].astype(float)
    g=gaussian_filter(sub-np.median(sub),4.0)
    oy,ox=y0-max(y0-200,0),x0-max(x0-200,0)
    w=g[oy:oy+(y1-y0),ox:ox+(x1-x0)]
    ring=g.copy(); med=np.median(ring); mad=1.4826*np.median(np.abs(ring-med)) or np.std(ring) or 1
    j=np.unravel_index(np.argmax(w),w.shape); snr=(w[j]-med)/mad
    fy,fx=y0+j[0],x0+j[1]
    out.append(dict(fx=fx,fy=fy,fsnr=snr))
F=pd.DataFrame(out); d=pd.concat([d,F],axis=1)
d["det"]=np.where(d.fsnr>=5,"yes","no")
d["fdx"]=(d.fx-CX)*SCALE/60; d["fdy"]=(d.fy-CY)*SCALE/60; d["fdist"]=np.hypot(d.fdx,d.fdy)
d["in_fov"]=(d.fx>5)&(d.fx<4779)&(d.fy>5)&(d.fy<3185)
d.to_csv(f"d1016/meas_{P}_final.csv",index=False)
pd.set_option("display.width",200); pd.set_option("display.max_rows",400)
print(d[["file","alt","snr","fsnr","det","fx","fy","fdist"]].round(2).to_string())
