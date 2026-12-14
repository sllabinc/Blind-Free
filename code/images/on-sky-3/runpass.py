# Provenance copy of the script as run for the paper. Input and output locations are replaced by FITS_DIR, LOG_DIR and WORK_DIR.
import sys,glob,os;sys.path.insert(0,'.')
from measure import *
P=sys.argv[1]; S=pd.read_csv('WORK_DIR/sample_261103.csv'); s=S[S.P==P].sort_values('num')
base='FITS_DIR/'
files=[base+f for f in s.file]; miss=[f for f in files if not os.path.exists(f)]
if miss: print('missing',len(miss),miss[:3]); sys.exit(1)
d=run(P,files,s); os.makedirs('WORK_DIR/meas_by_pass',exist_ok=True)
d.to_csv(f'WORK_DIR/meas_by_pass/meas_{P}_final.csv',index=False)
pd.set_option('display.width',250);pd.set_option('display.max_rows',200)
print(d[['num','dateobs','alt','illum','x','y','snr','elong','xp','yp','fx','fy','fsnr','det','reliable','dist_arcmin','in_fov']].round(1).to_string(index=False))
print(P,'det',(d.det=='yes').sum(),'/',len(d),'dist med %.2f min %.2f max %.2f'%(d[d.det=='yes'].dist_arcmin.median(),d[d.det=='yes'].dist_arcmin.min(),d[d.det=='yes'].dist_arcmin.max()))
