import pandas as pd,numpy as np
T0=pd.Timestamp("2026-10-16 00:00:00"); E=(T0-pd.Timestamp("1970-01-01")).total_seconds()
codes={"P02":"011132","P03":"062976","P04":"006265","P05":"062974","P06":"019906","P07":"058153","P08":"059703","P09":"058167","P10":"004320","P11":"065617","P12":"000162","P13":"022282"}
step={"P03":3,"P06":3,"P07":3,"P09":3,"P10":3,"P11":3}
m=pd.read_csv("d1016/fits_manifest.csv",encoding="utf-8-sig")
rows=[]
for P,c in codes.items():
    s=pd.read_csv(f"d1016/{c}_proc.csv"); s=s[~s.Slew.astype(bool)]
    ts=(s.JulDay.values-2440587.5)*86400+9*3600-E; o=np.argsort(ts); ts=ts[o]
    a=np.radians(s.alt.values[o]); z=np.radians(s.az.values[o])
    v=np.c_[np.cos(a)*np.sin(z),np.cos(a)*np.cos(z),np.sin(a)]
    k=8; w=np.degrees(np.arccos(np.clip((v[k:]*v[:-k]).sum(1),-1,1)))/(ts[k:]-ts[:-k]); tm=(ts[k:]+ts[:-k])/2
    d=pd.read_csv(f"d1016/meas_{P}_final.csv"); d["t"]=pd.to_datetime(d.t); tf=(d.t-T0).dt.total_seconds().values
    inlog=(tf>=ts[0])&(tf<=ts[-1])
    d["rate_dps"]=np.where(inlog,np.interp(tf,tm,w),np.nan)
    d["pass"]=P; d["norad"]=int(c); d["name"]=m[m.P==P].name.iloc[0]
    d["sampling"]="every 3rd" if P in step else "all"
    d["sync"]="before" if P<="P06" else "after"
    d["in_log"]=inlog
    # status
    st=np.where(d.det=="yes","detected","not detected")
    st=np.where(~inlog,"excluded (before log start)",st)
    st=np.where(d.slewing.astype(str)=="True","excluded (slewing)",st)
    d["status"]=st
    rows.append(d)
D=pd.concat(rows,ignore_index=True)
for c in ["fx","fy","fdx","fdy","fdist"]: D[c]=D[c].astype(float)
# P07 -0329: 1st-stage detection accepted
i=D.index[(D["pass"]=="P07")&D.file.str.contains("-0329")]
D.loc[i,["fx","fy"]]=D.loc[i,["x","y"]].values; D.loc[i,"fdx"]=D.loc[i,"dx_arcmin"]; D.loc[i,"fdy"]=D.loc[i,"dy_arcmin"]; D.loc[i,"fdist"]=D.loc[i,"dist_arcmin"]; D.loc[i,"status"]="detected (1st-stage)"
for c in ["fdx","fdy","fdist"]: D.loc[~D.status.str.startswith("detected"),c]=np.nan
D["frame_no"]=D.file.str.extract(r"-(\d+)\.fit").astype(int)
D["zd"]=90-D.alt
out=D.rename(columns={"t":"time_kst","alt":"alt_deg","az":"az_deg","fx":"x_px","fy":"y_px","fdx":"dx_arcmin","fdy":"dy_arcmin","fdist":"offset_arcmin","fsnr":"snr","poserr_arcsec":"log_poserr_arcsec"})
cols=["pass","norad","name","sync","sampling","dir","file","frame_no","time_kst","alt_deg","az_deg","zd","rate_dps","x_px","y_px","dx_arcmin","dy_arcmin","offset_arcmin","snr","status","log_poserr_arcsec"]
out=out.loc[:, [c for c in cols if c in out.columns or c=="zd"]]
out["zd"]=D.zd
out.to_csv("final/fits_positions_all_261016.csv",index=False,float_format="%.4f",encoding="utf-8-sig")
print(out.status.value_counts()); print(len(out))
