import sys, glob, os; sys.path.insert(0,".")
from fitsio_min import read_fits
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, median_filter, zoom, maximum_filter
SCALE=206.265*7.52/2032  # arcsec/px
CX,CY=(4784-1)/2,(3190-1)/2
def background(a,step=32,size=5):
    ny,nx=a.shape; s=a[:ny//step*step,:nx//step*step].reshape(ny//step,step,nx//step,step)
    b=median_filter(np.median(s,axis=(1,3)),size=size)
    return zoom(b,(ny/b.shape[0],nx/b.shape[1]),order=1)[:ny,:nx]
def cands(a):
    r=a-background(a)
    g=gaussian_filter(r,4.0)
    sub=g[::4,::4]; med=np.median(sub); mad=1.4826*np.median(np.abs(sub-med))
    if mad<=0: mad=np.std(sub[sub!=0]) if (sub!=0).any() else 1.0
    pk=(g==maximum_filter(g,41))&(g>med+5*mad)
    ys,xs=np.nonzero(pk); o=np.argsort(-g[ys,xs])[:300]; out=[]
    for y,x in zip(ys[o],xs[o]):
        y0,y1,x0,x1=max(y-30,0),min(y+31,a.shape[0]),max(x-30,0),min(x+31,a.shape[1])
        c=r[y0:y1,x0:x1].copy(); c-=np.median(c); c[c<0]=0
        yy,xx=np.mgrid[y0:y1,x0:x1]; w=c.sum()
        if w<=0: continue
        cy,cx=(c*yy).sum()/w,(c*xx).sum()/w
        myy=(c*(yy-cy)**2).sum()/w; mxx=(c*(xx-cx)**2).sum()/w; mxy=(c*(xx-cx)*(yy-cy)).sum()/w
        tr=mxx+myy; dd=np.sqrt(max(tr*tr/4-(mxx*myy-mxy**2),0)); l1,l2=tr/2+dd,max(tr/2-dd,1e-3)
        out.append(dict(x=cx,y=cy,snr=(g[y,x]-med)/mad,elong=np.sqrt(l1/l2),size=2.355*np.sqrt(l2)))
    return pd.DataFrame(out)
def pick(c,prev=None):
    if c.empty: return None
    ok=c[(c.elong<2.0)&(c["size"]>3)&(c["size"]<120)]
    if ok.empty: return None
    if prev is not None:
        near=ok[np.hypot(ok.x-prev[0],ok.y-prev[1])<300]
        if not near.empty and near.snr.max()>=0.3*ok.snr.max(): return near.sort_values("snr").iloc[-1]
    return ok.sort_values("snr").iloc[-1]
if __name__=="__main__":
    files=sys.argv[1:]; rows=[]; prev=None
    for f in files:
        h,a=read_fits(f); c=cands(a); p=pick(c,prev)
        r=dict(file=os.path.basename(f),dir=os.path.basename(os.path.dirname(f)),dateobs=h.get("DATE-OBS"),objra=h.get("OBJCTRA"),objdec=h.get("OBJCTDEC"))
        if p is not None:
            dx,dy=p.x-CX,p.y-CY
            r.update(x=round(p.x,1),y=round(p.y,1),snr=round(p.snr,1),elong=round(p.elong,2),size=round(p["size"],1),
                     dx_arcmin=round(dx*SCALE/60,2),dy_arcmin=round(dy*SCALE/60,2),dist_arcmin=round(np.hypot(dx,dy)*SCALE/60,2),
                     ncand=len(c),in_fov=bool((5<p.x<4779)&(5<p.y<3185)))
            prev=(p.x,p.y)
        rows.append(r); print(r,flush=True)
    pd.DataFrame(rows).to_csv(os.environ.get("OUT","meas.csv"),mode="a",index=False,header=not os.path.exists(os.environ.get("OUT","meas.csv")))
