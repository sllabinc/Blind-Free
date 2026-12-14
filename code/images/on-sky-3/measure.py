# On-sky test 3 (11/03) measurement: method of test 1 with the changes made for test 2. 2x2 binning.
import sys,os,numpy as np,pandas as pd
sys.path.insert(0,'.')
from fitsio_min import read_fits
from scipy.ndimage import gaussian_filter,median_filter,zoom,maximum_filter
SCALE=206.265*7.52/2032; NX,NY=4784,3190; CX,CY=(NX-1)/2,(NY-1)/2
HOT=np.array([(3675,1673),(2893,159),(4640,3035),(1516,1923),(2933,2624),(4682,1664),(1211,101),(415,2490)],float)
def background(a,step=32,size=5):
    ny,nx=a.shape; s=a[:ny//step*step,:nx//step*step].reshape(ny//step,step,nx//step,step)
    b=median_filter(np.median(s,axis=(1,3)),size=size); return zoom(b,(ny/b.shape[0],nx/b.shape[1]),order=1)[:ny,:nx]
def prep(a):
    r=a-background(a); g=gaussian_filter(r,4.0); sub=g[::4,::4]; med=np.median(sub); mad=1.4826*np.median(np.abs(sub-med)) or 1.0
    return r,g,med,mad
def cands(r,g,med,mad):
    pk=(g==maximum_filter(g,41))&(g>med+5*mad); ys,xs=np.nonzero(pk); o=np.argsort(-g[ys,xs])[:300]; out=[]
    for y,x in zip(ys[o],xs[o]):
        if len(HOT) and np.min(np.hypot(HOT[:,0]-x,HOT[:,1]-y))<8: continue
        y0,y1,x0,x1=max(y-30,0),min(y+31,r.shape[0]),max(x-30,0),min(x+31,r.shape[1])
        c=r[y0:y1,x0:x1].copy(); c-=np.median(c); c[c<0]=0; yy,xx=np.mgrid[y0:y1,x0:x1]; w=c.sum()
        if w<=0: continue
        cy,cx=(c*yy).sum()/w,(c*xx).sum()/w; myy=(c*(yy-cy)**2).sum()/w; mxx=(c*(xx-cx)**2).sum()/w; mxy=(c*(xx-cx)*(yy-cy)).sum()/w
        tr=mxx+myy; dd=np.sqrt(max(tr*tr/4-(mxx*myy-mxy**2),0)); l1,l2=tr/2+dd,max(tr/2-dd,1e-3)
        out.append(dict(x=cx,y=cy,snr=(g[y,x]-med)/mad,elong=np.sqrt(l1/l2),size=2.355*np.sqrt(l2)))
    return pd.DataFrame(out)
def pick(c,prev=None):
    if c.empty: return None
    ok=c[(c.elong<float(os.environ.get('PICK_EL',2.0)))&(c['size']>3)&(c['size']<120)]
    if ok.empty: return None
    if prev is not None:
        near=ok[np.hypot(ok.x-prev[0],ok.y-prev[1])<float(os.environ.get('PREV',300))]
        if not near.empty and near.snr.max()>=0.3*ok.snr.max(): return near.sort_values('snr').iloc[-1]
    return ok.sort_values('snr').iloc[-1]
def forced(g,med,mad,xp,yp,R=60):
    xp,yp=int(round(xp)),int(round(yp))
    if not(-R<xp<NX+R and -R<yp<NY+R): return np.nan,np.nan,np.nan
    y0,y1,x0,x1=max(yp-R,0),min(yp+R+1,NY),max(xp-R,0),min(xp+R+1,NX)
    if y1<=y0 or x1<=x0: return np.nan,np.nan,np.nan
    w=g[y0:y1,x0:x1].copy()
    for hx,hy in HOT:
        if x0-10<=hx<x1+10 and y0-10<=hy<y1+10: w[max(int(hy)-10-y0,0):max(int(hy)+11-y0,0),max(int(hx)-10-x0,0):max(int(hx)+11-x0,0)]=-np.inf
    j=np.unravel_index(np.argmax(w),w.shape); return x0+j[1],y0+j[0],(w[j]-med)/mad
def run(P,files,meta):
    """files: paths in time order. meta: manifest rows (DataFrame, indexed by file)"""
    rows=[];prev=None;cache={}
    for f in files:
        h,a=read_fits(f); r,g,med,mad=prep(a); c=cands(r,g,med,mad); p=pick(c,prev); fn=os.path.basename(f)
        d=dict(file=fn,dateobs=h['DATE-OBS'][:22],objra=h.get('OBJCTRA'),objdec=h.get('OBJCTDEC'),ncand=len(c))
        if p is not None: d.update(x=p.x,y=p.y,snr=p.snr,elong=p.elong,size=p['size']); prev=(p.x,p.y)
        rows.append(d); cache[fn]=(g,med,mad)
    d=pd.DataFrame(rows).merge(meta[['file','num','alt','az','illum','status']],on='file',how='left')
    d['t']=pd.to_datetime(d.dateobs)+pd.Timedelta(hours=9,seconds=0.5); ts=(d.t-d.t.iloc[0]).dt.total_seconds().values
    dtm=np.median(np.diff(ts)) if len(ts)>1 else 4; thr=float(os.environ.get('THR',40+4*dtm))
    for k in ['x','y','snr','elong','size']:
        if k not in d: d[k]=np.nan
    good=(d.snr>=15)&(d.elong<float(os.environ.get('ELMAX',1.5)))&~((d.illum=='shadow')&(d.snr<12))
    for it in range(3):
        gg=d[good]; mx=gg.x.rolling(5,center=True,min_periods=1).median(); my=gg.y.rolling(5,center=True,min_periods=1).median()
        bad=np.hypot(gg.x-mx,gg.y-my)>thr; good[gg.index[bad]]=False
    gg=d[good]; tg=ts[good.values]
    def pred(t,v):
        if len(tg)==0: return CX if v is None else np.nan
        if len(tg)==1: return v[0]
        if t<tg[0]: k=min(5,len(tg)); return np.polyval(np.polyfit(tg[:k],v[:k],1),t)
        if t>tg[-1]: k=min(5,len(tg)); return np.polyval(np.polyfit(tg[-k:],v[-k:],1),t)
        return np.interp(t,tg,v)
    d['xp']=[pred(t,gg.x.values) for t in ts]; d['yp']=[pred(t,gg.y.values) for t in ts]
    F=[forced(*cache[fn],xp,yp) for fn,xp,yp in zip(d.file,d.xp,d.yp)]
    d['fx']=[q[0] for q in F]; d['fy']=[q[1] for q in F]; d['fsnr']=[q[2] for q in F]
    shadow_low=(d.illum=='shadow')&(d.fsnr<12)
    d['det']=np.where((d.fsnr>=5)&~shadow_low,'yes','no'); d['reliable']=good.values
    ux=np.where(d.det=='yes',d.fx,d.xp); uy=np.where(d.det=='yes',d.fy,d.yp)
    d['dx_arcmin']=(ux-CX)*SCALE/60; d['dy_arcmin']=(uy-CY)*SCALE/60; d['dist_arcmin']=np.hypot(d.dx_arcmin,d.dy_arcmin)
    d['in_fov']=(np.abs(d.dx_arcmin)<=NX/2*SCALE/60)&(np.abs(d.dy_arcmin)<=NY/2*SCALE/60)
    d.insert(0,'P',P); return d
