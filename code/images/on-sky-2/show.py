import sys,pandas as pd
d=pd.read_csv(f"d1030/meas_{sys.argv[1]}_final.csv")
d["n"]=d.file.str.extract(r"-(\d+)\.fit"); d["tt"]=d.t.str[11:19]
print(d[["n","tt","alt","az","status","illum","x","y","snr","xp","yp","fsnr","det","fdx","fdy","fdist"]].round(1).to_string(index=False))
y=d[d.det=="yes"]; print("det %d/%d  fdist med %.2f min %.2f max %.2f"%(len(y),len(d),y.fdist.median(),y.fdist.min(),y.fdist.max()))
