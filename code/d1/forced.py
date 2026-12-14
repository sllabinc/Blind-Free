# Provenance copy of the script as run for the paper. Input location replaced by FITS_DIR.
import numpy as np, pandas as pd, sys
sys.argv=['x']; sys.path.insert(0,'tool'); import trail_scan as TS
from astropy.io import fits
from scipy import ndimage as nd
exec(open('ident.py').read().split("rows=[]")[0])
ROT={20:np.radians(57.72),30:np.radians(47.91),40:np.radians(40.93)}; SC=2.156
PERP={20:(-260,60),30:(-110,90),40:(-110,90)}
M=pd.read_csv('forced_targets.csv'); FB=pd.read_csv('frames_blocks.csv')
def star_mask(res,sg):
    sm=nd.gaussian_filter(res/sg,1.2); lab,n=nd.label(sm>4)
    out=np.zeros(res.shape,bool)
    for i,sl in enumerate(nd.find_objects(lab)):
        yy,xx=np.nonzero(lab[sl]==i+1)
        if len(yy)<3: continue
        if len(yy)>2:
            C=np.cov(np.vstack([xx,yy])); ev=np.linalg.eigvalsh(C)
            if ev[1]>0 and np.sqrt(ev[1]/max(ev[0],1e-3))>3 and np.sqrt(12*ev[1])>20: continue   # elongated -> keep (trail)
        out[sl][lab[sl]==i+1]=True
    return nd.binary_dilation(out,iterations=4)
def search(res,sg,mask,A,v,hw,prange,dts=np.arange(-1.0,3.01,0.1)):
    ny,nx=res.shape; sp=abs(v); u=v/sp; n=u*1j
    Y,X=np.mgrid[0:ny,0:nx]; Z=X+1j*Y-A
    tp=(Z*np.conj(u)).real; pp=(Z*np.conj(n)).real
    tmin,tmax=sp*dts[0]-2,sp*(dts[-1]+1)+2
    sel=(pp>=prange[0]-hw-1)&(pp<=prange[1]+hw+1)&(tp>=tmin)&(tp<=tmax)&~mask
    if sel.sum()<100: return None
    pb=np.arange(prange[0]-hw-1,prange[1]+hw+2,1.0); tb=np.arange(tmin,tmax+1,1.0)
    S,_,_=np.histogram2d(pp[sel],tp[sel],[pb,tb],weights=res[sel]); V,_,_=np.histogram2d(pp[sel],tp[sel],[pb,tb],weights=sg[sel]**2)
    k=int(round(2*hw+1)); ker=np.ones(k)
    Sb=np.apply_along_axis(lambda c:np.convolve(c,ker,'same'),0,S); Vb=np.apply_along_axis(lambda c:np.convolve(c,ker,'same'),0,V)
    cS=np.concatenate([np.zeros((Sb.shape[0],1)),np.cumsum(Sb,1)],1); cV=np.concatenate([np.zeros((Vb.shape[0],1)),np.cumsum(Vb,1)],1)
    pc=0.5*(pb[1:]+pb[:-1]); best=(-1e9,None,None,0)
    okp=(pc>=prange[0])&(pc<=prange[1])
    for dt in dts:
        i0=int(np.clip((sp*dt-tmin),0,len(tb)-1)); i1=int(np.clip((sp*(dt+1)-tmin),0,len(tb)-1))
        if i1-i0<10: continue
        s=cS[:,i1]-cS[:,i0]; vv=cV[:,i1]-cV[:,i0]; snr=np.where(vv>0,s/np.sqrt(np.maximum(vv,1e-9)),0); snr[~okp]=-1e9
        j=np.argmax(snr)
        if snr[j]>best[0]: best=(snr[j],pc[j],dt,i1-i0)
    return best
rows=[]
for _,m in M.iterrows():
    fr=FB[FB.file==m.file].iloc[0]
    img=fits.getdata('FITS_DIR/'+m.file).astype(np.float32)
    bg,sg=TS.bg_and_noise(img); res=img-bg; mask=star_mask(res,sg)
    fwhm=fr.fwhm_px if np.isfinite(fr.fwhm_px) else 4.0; hw=max(2.0,fwhm)
    si=int(np.nonzero(names==m.sat)[0][0]); tt=fr.t+np.array([0.,1.])
    c=center_enu(fr.ra,fr.dec,tt).mean(0); c/=np.linalg.norm(c); u,rg,lit,e=sat_enu(tt)
    Xa,Ya,_=tangent(u[si],c); k=np.exp(1j*ROT[m.alt])/(SC/60)
    A=1197+797j+k*(Xa[0]+1j*Ya[0]); v=k*((Xa[1]-Xa[0])+1j*(Ya[1]-Ya[0]))
    b=search(res,sg,mask,A,v,hw,PERP[m.alt])
    nb=[search(res,sg,mask,A,v*np.exp(1j*a),hw,PERP[m.alt]) for a in (np.pi/2,-np.pi/2,np.pi/4)]
    nmax=max([x[0] for x in nb if x]) if any(nb) else np.nan
    rows.append(dict(alt=m.alt,blk=m.blk,sat=m.sat,detected=m.detected,file=m.file,sep=m.sepmin,fwhm=round(fwhm,2),range_km=round(rg[si].mean()),
        snr_best=round(b[0],1) if b else None,perp=b[1] if b else None,dt=round(b[2],1) if b else None,len_px=b[3] if b else None,null_max=round(nmax,1),bg=fr.bg_median))
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('forced_results.csv',index=False)
