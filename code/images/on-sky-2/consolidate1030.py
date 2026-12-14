# Provenance copy of the script as run for the paper. Input and output locations are replaced by FITS_DIR, LOG_DIR and WORK_DIR.
import math,glob,datetime as dt,numpy as np,pandas as pd
from sgp4.api import Satrec,jday
U='LOG_DIR/'
P=[]; exec(open('passes.py').read())
PP={p[0][-3:]:p for p in P}
PP['P02']=('B2-P02','b02',None,None,'ONEWEB-0429',50500,"1 50500U 21132AH  26302.71653090 -.00001645  00000-0 -42060-2 0  9995","2 50500  87.9107 308.7022 0001091  96.3263 263.7994 13.18696076239311")
lat,lon,h=math.radians(37.32019),math.radians(127.25),0.1093
a_=6378.137;f_=1/298.257223563;e2=f_*(2-f_);N=a_/math.sqrt(1-e2*math.sin(lat)**2)
S=((N+h)*math.cos(lat)*math.cos(lon),(N+h)*math.cos(lat)*math.sin(lon),(N*(1-e2)+h)*math.sin(lat))
def gmst(ts):
    jd=ts/86400+2440587.5;T=(jd-2451545)/36525
    return math.radians((280.46061837+360.98564736629*(jd-2451545)+0.000387933*T*T)%360)
def altaz(sat,ts):
    t=dt.datetime.fromtimestamp(ts,dt.timezone.utc); jd,fr=jday(t.year,t.month,t.day,t.hour,t.minute,t.second+t.microsecond/1e6)
    e,r,v=sat.sgp4(jd,fr); th=gmst(ts); c,s=math.cos(th),math.sin(th)
    x,y,z=c*r[0]+s*r[1],-s*r[0]+c*r[1],r[2]; dx,dy,dz=x-S[0],y-S[1],z-S[2]
    E=-math.sin(lon)*dx+math.cos(lon)*dy; Nn=-math.sin(lat)*math.cos(lon)*dx-math.sin(lat)*math.sin(lon)*dy+math.cos(lat)*dz
    Uu=math.cos(lat)*math.cos(lon)*dx+math.cos(lat)*math.sin(lon)*dy+math.sin(lat)*dz; rr=math.sqrt(E*E+Nn*Nn+Uu*Uu)
    return math.degrees(math.asin(Uu/rr)),math.degrees(math.atan2(E,Nn))%360
M=pd.read_csv('WORK_DIR/fits_manifest_261030.csv',encoding='utf-8-sig')
rows=[]
for p in ['P%02d'%i for i in range(1,15)]:
    d=pd.read_csv(f'd1030/meas_{p}_final.csv')
    sat=Satrec.twoline2rv(PP[p][6],PP[p][7]); nor=PP[p][5]
    s=pd.read_csv(U+f'SatTrackLogs/{nor:06d}_SatTrackingInfo.csv'); s.columns=[c.strip() for c in s.columns]
    s=s[s.SlewingToSat.astype(str).str.strip()=='False']
    ts=(s.JulDay.values-2440587.5)*86400; o=np.argsort(ts); ts=ts[o]
    a=np.radians(s.ScopeAltitudeDegs.values[o]); z=np.radians(s.ScopeAzimuthDegs.values[o])
    v=np.c_[np.cos(a)*np.sin(z),np.cos(a)*np.cos(z),np.sin(a)]; k=8
    w=np.degrees(np.arccos(np.clip((v[k:]*v[:-k]).sum(1),-1,1)))/(ts[k:]-ts[:-k]); tm=(ts[k:]+ts[:-k])/2
    tmid=pd.to_datetime(d.dateobs).map(lambda t:t.replace(tzinfo=dt.timezone.utc).timestamp()).values+0.5
    aa=[altaz(sat,t) for t in tmid]; d['alt_deg']=[x[0] for x in aa]; d['az_deg']=[x[1] for x in aa]
    d['rate_dps']=np.where((tmid>=tm[0])&(tmid<=tm[-1]),np.interp(tmid,tm,w),np.nan)
    d['pass']='B2-'+p; d['norad']=nor; d['name']=PP[p][4]
    n=M[M.P==p].shape[0]; d['sampling']='every 10th+key' if n>=100 else 'every 3rd+key' if n>=50 else 'all'
    det=d.det=='yes'
    shadow_weak=(d.illum=='shadow')&(d.fsnr<12)
    st=np.where(det&~shadow_weak,'detected','not detected')
    d['log_status']=d.status; d=d.drop(columns=['status']); d['status_meas']=st
    rows.append(d)
D=pd.concat(rows,ignore_index=True)
D['time_kst']=(pd.to_datetime(D.dateobs)+pd.Timedelta(hours=9)).dt.strftime('%Y-%m-%d %H:%M:%S.%f').str[:-4]
D['frame_no']=D.file.str.extract(r'-(\d+)\.fit').astype(int); D['zd']=90-D.alt_deg
for c in ['fdx','fdy','fdist','fx','fy']: D.loc[D.status_meas!='detected',c]=np.nan
out=D.rename(columns={'fx':'x_px','fy':'y_px','fdx':'dx_arcmin','fdy':'dy_arcmin','fdist':'offset_arcmin','fsnr':'snr','poserr_arcsec':'log_poserr_arcsec','status_meas':'status'})
cols=['pass','norad','name','sampling','dir','file','frame_no','time_kst','alt_deg','az_deg','zd','rate_dps','illum','log_status','x_px','y_px','dx_arcmin','dy_arcmin','offset_arcmin','snr','status','log_poserr_arcsec','objra','objdec']
out=out[cols]
out.to_csv('final/fits_positions_all_261030.csv',index=False,float_format='%.4f',encoding='utf-8-sig')
print(out.status.value_counts()); print(len(out))
