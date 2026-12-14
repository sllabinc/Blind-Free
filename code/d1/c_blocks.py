"""Usage: python c_blocks.py AZ out_prefix YYYY-MM-DD SatTLEsLEO.txt HH:MM
Sidereal-tracking blocks: fixed RA/Dec field that is at (alt, az) at the block mid-time; predicted passes within each block."""
import sys, numpy as np
from sgp4.api import Satrec, SatrecArray, jday
from skyfield.api import load, wgs84
AZ=float(sys.argv[1]); OUT=sys.argv[2]; YMD=[int(x) for x in sys.argv[3].split('-')]; TLE=sys.argv[4]
hh,mm=[int(x) for x in sys.argv[5].split(':')]   # start of the first block (KST)
BLK=10*60; START_KST=(hh,mm); NCYC=4; ALTS=[20,30,40]; DT=0.5
R_IN=np.radians(28.7/60); R_EQ=np.radians(39.6/60)
ts=load.timescale(); site=wgs84.latlon(37.320278,127.250028,104)
L=open(TLE).read().splitlines(); names=[];sats=[]
for i in range(0,len(L)-2,3):
    s=Satrec.twoline2rv(L[i+1],L[i+2]); a=(398600.4418/(s.no_kozai/60)**2)**(1/3)
    if a*(1+s.ecco)-6378.137<=2000: names.append(L[i][2:].strip()); sats.append(s)
arr=SatrecArray(sats); norad=[s.satnum for s in sats]
la,lo=np.radians(37.320278),np.radians(127.250028); a_e,f=6378.137,1/298.257223563; e2=f*(2-f)
N=a_e/np.sqrt(1-e2*np.sin(la)**2); H=0.104
obs=np.array([(N+H)*np.cos(la)*np.cos(lo),(N+H)*np.cos(la)*np.sin(lo),(N*(1-e2)+H)*np.sin(la)])
E=np.array([-np.sin(lo),np.cos(lo),0]); Nn=np.array([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)]); U=np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)])
def gmst(jd):
    T=(jd-2451545.0)/36525; g=67310.54841+(876600*3600+8640184.812866)*T+0.093104*T**2-6.2e-6*T**3
    return np.radians((g%86400)/240.0)
def sun_v(jd):
    n=jd-2451545.0; Lm=np.radians((280.460+0.9856474*n)%360); g=np.radians((357.528+0.9856003*n)%360)
    lam=Lm+np.radians(1.915)*np.sin(g)+np.radians(0.020)*np.sin(2*g); eps=np.radians(23.439-4e-7*n)
    return np.stack([np.cos(lam),np.cos(eps)*np.sin(lam),np.sin(eps)*np.sin(lam)],-1)
rows=[]; plist=[]
b=0
for cyc in range(NCYC):
  for A in ALTS:
    t0s=(START_KST[0]-9)*3600+START_KST[1]*60+b*BLK   # UTC seconds
    tmid=ts.utc(YMD[0],YMD[1],YMD[2],0,0,t0s+BLK/2)
    pos=site.at(tmid).from_altaz(alt_degrees=A,az_degrees=AZ)
    ra,dec,_=pos.radec(); raN,decN,_=pos.radec(epoch=tmid)
    tt=ts.utc(YMD[0],YMD[1],YMD[2],0,0,t0s+np.arange(0,BLK,DT))
    from skyfield.positionlib import position_of_radec
    # alt/az of the field centre with time (no refraction)
    alt_c,az_c,_=site.at(tt).observe if False else (None,None,None)
    from skyfield.api import Star
    st=Star(ra_hours=ra.hours,dec_degrees=dec.degrees)
    # star direction for a geocentric observer (aberration negligible) -> simple rotation
    ap=site.at(tt).from_altaz  # unused
    vec=np.array([np.cos(dec.radians)*np.cos(ra.radians),np.cos(dec.radians)*np.sin(ra.radians),np.sin(dec.radians)])
    # ICRS -> site ENU with the skyfield rotation matrix
    R=site.rotation_at(tt) if hasattr(site,'rotation_at') else None
    enu_c=np.einsum('ij...,j->...i',R,vec)   # (nt,3) N,E? check below
    # skyfield rotation_at gives (north? ) -> verify with altaz
    altc=np.degrees(np.arcsin(enu_c[:,2])); azc=np.degrees(np.arctan2(enu_c[:,1],enu_c[:,0]))%360
    pc=np.stack([np.cos(np.radians(altc))*np.sin(np.radians(azc)),np.cos(np.radians(altc))*np.cos(np.radians(azc)),np.sin(np.radians(altc))],-1)
    jd0,fr0=jday(YMD[0],YMD[1],YMD[2],0,0,0); nt=len(tt)
    ns=len(sats); dots=np.zeros((ns,nt),np.float32); inside=np.zeros((ns,nt),bool); u=np.zeros((ns,nt,3),np.float32); rg=np.zeros((ns,nt),np.float32)
    for k0 in range(0,nt,200):
        kk=np.arange(k0,min(k0+200,nt))
        fr=fr0+(t0s+kk*DT)/86400; jd=np.full_like(fr,jd0)
        e,r,v=arr.sgp4(jd,fr); th=gmst(jd+fr); c,s=np.cos(th),np.sin(th)
        x=r[...,0]*c+r[...,1]*s; y=-r[...,0]*s+r[...,1]*c; z=r[...,2]
        d=np.stack([x,y,z],-1)-obs; en=np.stack([d@E,d@Nn,d@U],-1); rr=np.linalg.norm(en,axis=-1); uu=en/rr[...,None]
        sv=sun_v(jd+fr); proj=(r*sv[None]).sum(-1); perp=np.linalg.norm(r-proj[...,None]*sv[None],axis=-1)
        lit=~((proj<0)&(perp<6378.137))
        dd=(uu*pc[kk][None]).sum(-1)
        dots[:,kk]=dd; inside[:,kk]=(dd>np.cos(R_EQ))&lit&(e==0); u[:,kk]=uu; rg[:,kk]=rr
    npass=0; nin=0
    for si in np.nonzero(inside.any(1))[0]:
        ti=np.nonzero(inside[si])[0]
        # continuous intervals
        segs=np.split(ti,np.nonzero(np.diff(ti)>1)[0]+1)
        for g in segs:
            j=g[np.argmax(dots[si,g])]; dmin=np.degrees(np.arccos(min(1,dots[si,j])))
            # angular rate
            j2=min(j+1,len(tt)-1); j1=j2-1; om=np.degrees(np.arccos(min(1,(u[si,j1]*u[si,j2]).sum())))/DT
            tk=t0s+j*DT+9*3600
            plist.append(dict(block=b+1,alt=A,kst=f"{int(tk//3600):02d}:{int(tk%3600//60):02d}:{tk%60:04.1f}",norad=norad[si],name=names[si],dmin_arcmin=round(dmin*60,1),inner=dmin<np.degrees(R_IN),omega_dps=round(om,3),range_km=round(rg[si,j],0),alt_sat=round(np.degrees(np.arcsin(u[si,j,2])),2)))
            npass+=1; nin+= dmin<np.degrees(R_IN)
    tk0=t0s+9*3600; tk1=tk0+BLK
    rows.append(dict(block=b+1,cycle=cyc+1,alt_nom=A,az_nom=AZ,start_kst=f"{tk0//3600:02d}:{tk0%3600//60:02d}",end_kst=f"{tk1//3600:02d}:{tk1%3600//60:02d}",
        ra_j2000=ra.hstr(places=0),dec_j2000=dec.dstr(places=0),ra_jnow=raN.hstr(places=0),dec_jnow=decN.dstr(places=0),
        alt_start=round(altc[0],1),alt_end=round(altc[-1],1),az_start=round(azc[0],1),az_end=round(azc[-1],1),n_pred=npass,n_inner=nin))
    b+=1
import csv
with open(OUT+'_blocks.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,rows[0].keys()); w.writeheader(); w.writerows(rows)
with open(OUT+'_passes.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,plist[0].keys()); w.writeheader(); w.writerows(sorted(plist,key=lambda p:(p['block'],p['kst'])))
for r_ in rows: print(r_)
