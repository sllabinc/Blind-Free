# -*- coding: utf-8 -*-
"""recalc_b1.py - on-sky test 1 (2026-10-16): image offsets recomputed for a given plate scale
Input: fits_positions_all_261016.csv (x_px, y_px in 2x2-binned pixels)
Output: pass summary, offset by altitude, tau fit and field check for scales 0.763 (check against the earlier draft) and 1.078 (measured)"""
import sys, numpy as np, pandas as pd
F = sys.argv[1]; CX, CY, NX, NY = 2391.5, 1594.5, 4784, 3190
a = pd.read_csv(F, header=None, skiprows=1)
a.columns = ['pass','norad','name','sync','sampling','dir','file','frame_no','time','alt','az','zd','rate','x','y','dx1','dx2','dy1','dy2','off','snr_det','snr','status','pe']
STAR = {'P07', 'P08', 'P09'}; ANALYSIS = ['P05','P06','P07','P08','P09','P10','P11','P12','P13']
def run(scale):
    d = a.copy(); d['dx'] = (d.x-CX)*scale/60; d['dy'] = (d.y-CY)*scale/60; d['off'] = np.hypot(d.dx, d.dy)
    det = d[d.status == 'detected']; R = {}
    hx, hy = NX/2*scale/60, NY/2*scale/60
    R['fov'] = (NX*scale/60, NY*scale/60, hx, hy)
    an = det[det['pass'].isin(ANALYSIS)]
    R['out_of_fov'] = int(((an.dx.abs() > hx) | (an.dy.abs() > hy)).sum())
    i = an.dx.abs().idxmax(); j = an.dy.abs().idxmax()
    R['max_dx'] = (an.loc[i, 'pass'], round(abs(an.loc[i, 'dx']), 2)); R['max_dy'] = (an.loc[j, 'pass'], round(abs(an.loc[j, 'dy']), 2))
    rows = []
    for p, g in det.groupby('pass'):
        ge = g[g.alt >= 25]; w = g.rate.values; o = g.off.values
        tau0 = (o*w).sum()/(w*w).sum()/60          # proportional fit through the origin: off['] = 60 tau omega
        A = np.c_[np.ones_like(w), w*60]; c = np.linalg.lstsq(A, o, rcond=None)[0]
        rows.append(dict(pass_=p, name=g.name.iloc[0], sync=g.sync.iloc[0], n=len(g), off_med=g.off.median(), off_min=g.off.min(), off_max=g.off.max(),
                         off_med_ge25=ge.off.median(), off_max_ge25=ge.off.max(), tau_origin_s=tau0, fit_intercept=c[0], fit_tau_s=c[1],
                         ratio_off_over_w_med=np.median(o/(60*w))))
    R['pass'] = pd.DataFrame(rows)
    t9 = det[det['pass'].isin(['P05','P06','P10','P11','P12','P13'])].copy()
    t9['b'] = pd.cut(t9.alt, [-90, 15, 25, 45, 65, 80, 86, 90.1], right=False, labels=['<15','15–25','25–45','45–65','65–80','80–86','86–90'])
    R['t9'] = t9.groupby(['b', 'sync'], observed=False).off.agg(['size', 'median', 'max']).unstack('sync')
    aft = t9[t9.sync == 'after']; bef = t9[t9.sync == 'before']
    R['t9_txt'] = dict(after_med=aft.off.median(), after_max=aft.off.max(), after_ge86_max=aft[aft.alt >= 86].off.max(), before_med=bef.off.median())
    p13 = det[det['pass'] == 'P13']
    R['p13'] = dict(ge25_max=p13[p13.alt >= 25].off.max(), zen4=(p13[p13.alt >= 86].off.min(), p13[p13.alt >= 86].off.max()),
                    b1525=(p13[(p13.alt >= 15) & (p13.alt < 25)].off.median(), p13[(p13.alt >= 15) & (p13.alt < 25)].off.max()),
                    lt15=(p13[p13.alt < 15].off.median(), p13[p13.alt < 15].off.max()), all=(p13.off.min(), p13.off.max()))
    nsl_after = det[(~det['pass'].isin(STAR)) & (det.sync == 'after') & (det.alt >= 25) & det['pass'].isin(ANALYSIS)]
    nsl_before = det[(~det['pass'].isin(STAR)) & (det.sync == 'before') & (det.alt >= 25)]
    R['ge25'] = dict(before=(nsl_before.off.min(), nsl_before.off.max()), after=(nsl_after.off.min(), nsl_after.off.max()), after_med=nsl_after.off.median())
    return R, d
for s in (0.763, 1.078):
    R, d = run(s); print(f'\n===== scale {s} ″/px =====')
    print('FOV ′', [round(v, 1) for v in R['fov']], ' out_of_fov', R['out_of_fov'], ' max', R['max_dx'], R['max_dy'])
    print(R['pass'].round(3).to_string()); print(R['t9'].round(2).to_string()); print({k: round(v, 2) for k, v in R['t9_txt'].items()})
    print('P13', {k: np.round(v, 2) for k, v in R['p13'].items()}); print('ge25 non-Starlink', {k: np.round(v, 2) for k, v in R['ge25'].items()})
    R['pass'].to_csv(f'pass_summary_261016_fits_scale{s}.csv', index=False, float_format='%.3f', encoding='utf-8-sig')
    R['t9'].to_csv(f'table9_scale{s}.csv', float_format='%.3f', encoding='utf-8-sig')
    if s == 1.078:
        d[['pass','name','file','time','alt','az','rate','x','y','dx','dy','off','snr','status']].to_csv('fits_positions_all_261016_scale1078.csv', index=False, float_format='%.4f', encoding='utf-8-sig')
