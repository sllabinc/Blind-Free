# Provenance copy of the script as run for the paper. Input and output locations are replaced by FITS_DIR, LOG_DIR and WORK_DIR.
import sys,glob;sys.path.insert(0,'.')
from passes import *
W=pd.read_csv('WORK_DIR/pass_windows_261103.csv',parse_dates=['log0','log1'])
def uv(ra,de): ra,de=np.radians(ra),np.radians(de); return np.c_[np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)]
ALL=[];SUM=[]
for f in sorted(glob.glob('WORK_DIR/meas_by_pass/meas_P*_final.csv')):
    d=pd.read_csv(f);P_=d.P.iloc[0];w=W[W.pid==P_].iloc[0];s,_=sat(int(w.norad))
    d['t']=pd.to_datetime(d.dateobs)+pd.Timedelta(hours=9,seconds=0.5)
    L=[look(s,t) for t in d.t];d['alt']=[x[0] for x in L];d['az']=[x[1] for x in L];d['range_km']=[x[2] for x in L];d['illum']=['lit' if x[3] else 'shadow' for x in L]
    # target angular rate from SGP4 (+-1 s)
    om=[]
    for t in d.t:
        a=look(s,t-pd.Timedelta(seconds=1));b=look(s,t+pd.Timedelta(seconds=1));om.append(np.degrees(np.arccos(np.clip((uv(a[4],a[5])@uv(b[4],b[5]).T).item(),-1,1)))/2)
    d['omega_dps']=om
    # command vs TLE along-track offset from tracking log
    cmd=[np.nan]*len(d);se1=[np.nan]*len(d);se2=[np.nan]*len(d)
    if pd.notna(w.log0):
        g=rdlog(f'{D}LogActionFiles/LogTrackingInfo__2026_11_03_{w.tag}.csv');g=g[(g.t>=w.log0)&(g.t<=w.log1)]
        for i,t in enumerate(d.t):
            m=(g.t>=t-pd.Timedelta(seconds=0.5))&(g.t<=t+pd.Timedelta(seconds=0.5))
            if m.sum()==0: continue
            gg=g[m];x=look(s,t);x2=look(s,t+pd.Timedelta(seconds=1));U=uv(x[4],x[5]);T=uv(x2[4],x2[5])-U;T/=np.linalg.norm(T)
            V=uv(gg.RtAscHours.values*15,gg.DecDegs.values).mean(0);cmd[i]=float(np.degrees((V-U[0])@T[0]))
            se1[i]=gg.ServoErrorASecsPri.abs().max();se2[i]=gg.ServoErrorASecsSec.abs().max()
    d['cmd_along_deg']=cmd;d['servo1_max']=se1;d['servo2_max']=se2
    def why(r):
        if r.det=='yes': return ''
        if r.illum=='shadow': return 'shadow'
        if pd.notna(r.cmd_along_deg) and abs(r.cmd_along_deg)>0.05 and P_ in('P08','P10'): return 'fwdrev_adjust'
        if not r.in_fov: return 'out_of_fov'
        if P_ in('P07','P11') and r.alt<45 and r.az<150 and r.t>d.t.iloc[len(d)//2]: return 'building'
        if r.alt<=32: return 'low_alt_faint'
        return 'other'
    d['nodet_reason']=d.apply(why,axis=1)
    ALL.append(d)
    y=d[d.det=='yes']
    r=dict(P=P_,name=w['name'],frames=len(d),det=len(y),dist_med=y.dist_arcmin.median(),dist_min=y.dist_arcmin.min(),dist_max=y.dist_arcmin.max(),
           dist_med_alt25=y[y.alt>=25].dist_arcmin.median(),alt_max=d.alt.max(),omega_max=d.omega_dps.max(),
           nodet=';'.join(f'{k}:{v}' for k,v in d[d.det=='no'].nodet_reason.value_counts().items()))
    yy=y[y.alt>=25]
    if P_ not in('P08','P10') and len(yy)>=5:
        c=np.polyfit(yy.omega_dps,yy.dist_arcmin,1);r.update(fit_icpt=c[1],fit_slope=c[0],tau_s=c[0]/60)
    SUM.append(r)
A=pd.concat(ALL);A.to_csv('WORK_DIR/fits_positions_all_261103.csv',index=False)
S=pd.DataFrame(SUM);S.to_csv('WORK_DIR/pass_summary_261103_fits.csv',index=False)
pd.set_option('display.width',250);print(S.round(2).to_string(index=False))
# altitude bins excluding tau-dominated & Starlink & Fwd/Rev
ex=set(S[(S.tau_s.abs()>=0.3)].P)|{'P01','P05','P08','P10'}
B=A[(A.det=='yes')&~A.P.isin(ex)].copy();B['bin']=pd.cut(B.alt,[0,15,25,45,65,80,86,90])
print('excluded',sorted(ex));print(B.groupby('bin',observed=True).dist_arcmin.agg(['count','median',lambda x:x.quantile(0.95),'max']).round(2))
print(A[A.det=='no'].groupby(['P','nodet_reason']).size())
