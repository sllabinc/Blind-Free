import numpy as np, pandas as pd
from sgp4.api import Satrec,SatrecArray,jday
from skyfield.api import load,wgs84
from astropy.time import Time
F=pd.read_csv('scan/frames.csv'); T=pd.read_csv('scan/trails.csv')
ts=load.timescale(); site=wgs84.latlon(37.320278,127.250028,104)
L=open('tle1126/SatTLEsLEO.txt').read().splitlines(); names=[];sats=[];norad=[]
for i in range(0,len(L)-2,3):
    s=Satrec.twoline2rv(L[i+1],L[i+2]); names.append(L[i][2:].strip()); sats.append(s); norad.append(s.satnum)
arr=SatrecArray(sats); names=np.array(names)
la,lo=np.radians(37.320278),np.radians(127.250028);a_e,f=6378.137,1/298.257223563;e2=f*(2-f);N=a_e/np.sqrt(1-e2*np.sin(la)**2);H=.104
obs=np.array([(N+H)*np.cos(la)*np.cos(lo),(N+H)*np.cos(la)*np.sin(lo),(N*(1-e2)+H)*np.sin(la)])
E=np.array([-np.sin(lo),np.cos(lo),0]);Nn=np.array([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)]);U=np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)])
PIX=2.156/60  # arcmin/px
def parse_ra(s): h,m,x=[float(v) for v in s.split()]; return (h+m/60+x/3600)*15
def parse_dec(s): sg=-1 if s.strip()[0]=='-' else 1; d,m,x=[abs(float(v)) for v in s.split()]; return sg*(d+m/60+x/3600)
def sat_enu(tunix):
    jd=np.array([2440587.5+tt/86400 for tt in tunix]); jd0=np.floor(jd-0.5)+0.5; fr=jd-jd0
    e,r,_=arr.sgp4(jd0,fr); Tt=(jd-2451545.0)/36525; g=67310.54841+(876600*3600+8640184.812866)*Tt+0.093104*Tt**2; th=np.radians((g%86400)/240)
    x=r[...,0]*np.cos(th)+r[...,1]*np.sin(th); y=-r[...,0]*np.sin(th)+r[...,1]*np.cos(th)
    d=np.stack([x,y,r[...,2]],-1)-obs; en=np.stack([d@E,d@Nn,d@U],-1); rg=np.linalg.norm(en,axis=-1)
    n=jd-2451545.0; Lm=np.radians((280.460+0.9856474*n)%360); gg=np.radians((357.528+0.9856003*n)%360); lam=Lm+np.radians(1.915)*np.sin(gg); eps=np.radians(23.439)
    sv=np.stack([np.cos(lam),np.cos(eps)*np.sin(lam),np.sin(eps)*np.sin(lam)],-1)
    proj=(r*sv[None]).sum(-1); perp=np.linalg.norm(r-proj[...,None]*sv[None],axis=-1); lit=~((proj<0)&(perp<6378.137))
    return en/rg[...,None], rg, lit, e
def center_enu(ra,dec,tunix):
    tt=ts.from_astropy(Time(tunix,format='unix'))
    v=np.array([np.cos(np.radians(dec))*np.cos(np.radians(ra)),np.cos(np.radians(dec))*np.sin(np.radians(ra)),np.sin(np.radians(dec))])
    v=tt[0].M.T@v   # JNow -> ICRS
    c=np.einsum('ij...,j->...i',site.rotation_at(tt),v); return np.stack([c[:,1],c[:,0],c[:,2]],-1)
def tangent(u,c):
    # basis: up-projection (alt dir) and horizontal (az dir) at center
    z=np.array([0,0,1.]); ex=np.cross(z,c); ex/=np.linalg.norm(ex); ey=np.cross(c,ex)
    w=(u*c).sum(-1); return np.degrees((u@ex)/w)*60, np.degrees((u@ey)/w)*60, w
F['t']=Time(list(F.date_obs),format='isot',scale='utc').unix
F['ra']=F.objctra.map(parse_ra); F['dec']=F.objctdec.map(parse_dec)
T=T.merge(F[['file','t','ra','dec']],on='file')
rows=[]
for fn,g in T.groupby('file'):
    t0=g.t.iloc[0]; tt=t0+np.linspace(0,1,11)
    c=center_enu(g.ra.iloc[0],g.dec.iloc[0],tt)
    u,rg,lit,e=sat_enu(tt)
    altc=np.degrees(np.arcsin(c[5,2])); azc=np.degrees(np.arctan2(c[5,0],c[5,1]))%360
    # candidates: within 80' anytime
    dots=(u*c[None]).sum(-1); near=np.nonzero((np.degrees(np.arccos(np.clip(dots.max(1),-1,1)))*60<80)&(e==0).all(1))[0]
    cands=[]
    for si in near:
        X,Y,_=tangent(u[si],c[5])
        p0=np.array([X[0],Y[0]]); p1=np.array([X[-1],Y[-1]]); dvec=p1-p0; rate=np.linalg.norm(dvec)  # arcmin/s
        nrm=np.array([-dvec[1],dvec[0]])/max(rate,1e-9); dperp=abs(p0@nrm)
        cands.append((si,dperp,rate,lit[si,5],rg[si,5]))
    nfile=len(g)
    for _,tr in g.iterrows():
        x0,y0,x1,y1=tr.x_start-1197,tr.y_start-797,tr.x_end-1197,tr.y_end-797
        d=np.array([x1-x0,y1-y0]); Lp=np.linalg.norm(d); nrm=np.array([-d[1],d[0]])/Lp
        dobs=abs(np.array([x0,y0])@nrm)*PIX; Lam=Lp*PIX
        best=None
        for si,dp,rate,lt,r in cands:
            s=abs(dp-dobs)/4.0 + max(0,(Lam-rate*1.05))/5.0   # trail can't be longer than 1 s motion
            if best is None or s<best[0]: best=(s,si,dp,rate,lt,r)
        rows.append(dict(file=fn,date_obs=tr.date_obs,alt_c=round(altc,1),az_c=round(azc,1),ntr_in_frame=nfile,len_px=tr.length_px,len_am=round(Lam,1),
          dperp_obs=round(dobs,1),snr=tr.snr_box,width=tr.width_fwhm_px,edge=tr.touches_edge,
          cand=names[best[1]] if best else '',dperp_pred=round(best[2],1) if best else None,rate_am_s=round(best[3],1) if best else None,
          lit=bool(best[4]) if best else None,range_km=round(best[5]) if best else None,score=round(best[0],2) if best else None,ncand=len(cands)))
R=pd.DataFrame(rows); R.to_csv('ident_v1.csv',index=False)
pd.set_option('display.width',250); print(R.to_string())
