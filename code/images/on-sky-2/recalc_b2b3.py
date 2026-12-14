# -*- coding: utf-8 -*-
"""recalc_b2b3.py - on-sky tests 2 (10/30) and 3 (11/03): image offsets recomputed for a given plate scale
Test 2: x_px, y_px / test 3: fx, fy (integer forced-measurement coordinates used for the offsets). 2x2 binning, image centre (2391.5, 1594.5).
The field check is done in pixels and does not depend on the plate scale."""
import sys, numpy as np, pandas as pd
B = sys.argv[1]; CX, CY = 2391.5, 1594.5
def stats(det, key, ex=()):
    rows = []
    for p, g in det.groupby(key):
        w = g.rate.values; o = g.off.values; ok = np.isfinite(w) & (w > 0)
        tau0 = (o[ok]*w[ok]).sum()/(w[ok]**2).sum()/60 if ok.any() else np.nan
        c = np.linalg.lstsq(np.c_[np.ones(ok.sum()), w[ok]*60], o[ok], rcond=None)[0] if ok.sum() > 2 else [np.nan, np.nan]
        ge = g[g.alt >= 25]
        rows.append(dict(pass_=p, n=len(g), off_med=g.off.median(), off_min=g.off.min(), off_max=g.off.max(), off_med_ge25=ge.off.median(), off_max_ge25=ge.off.max(),
                         max_abs_dx=g.dx.abs().max(), max_abs_dy=g.dy.abs().max(), tau_origin_s=tau0, fit_intercept=c[0], fit_tau_s=c[1]))
    return pd.DataFrame(rows)
def bins(d):
    b = pd.cut(d.alt, [-90, 15, 25, 45, 65, 80, 86, 90.1], right=False, labels=['<15','15–25','25–45','45–65','65–80','80–86','86–90'])
    return d.groupby(b, observed=False).off.agg(n='size', med='median', p95=lambda s: s.quantile(.95) if len(s) else np.nan, max='max')
for s in (0.76335, 1.078):
    print(f'\n######## scale {s}')
    b = pd.read_csv(B+'20261030_B2/04_Results/fits_positions_all_261030.csv').rename(columns={'alt_deg': 'alt', 'rate_dps': 'rate'})
    b['dx'] = (b.x_px-CX)*s/60; b['dy'] = (b.y_px-CY)*s/60; b['off'] = np.hypot(b.dx, b.dy)
    det = b[b.status == 'detected']
    P2 = stats(det, 'pass'); print(P2.round(3).to_string())
    ex2 = ['B2-P02', 'B2-P05', 'B2-P06', 'B2-P08']
    print('B2 bins (excl. tau and Starlink)'); print(bins(det[~det['pass'].isin(ex2)]).round(2).to_string())
    print('B2 gap frames', b[b.file.str.contains('-0400|-0401|-0855')][['pass', 'file', 'off']].round(2).to_string())
    p5 = det[(det['pass'] == 'B2-P05')]; t = pd.to_datetime(p5.time_kst)
    print('B2-P05 neighbours of gap', p5[(t > '2026-10-30 19:13:20') & (t < '2026-10-30 19:14:05')][['file', 'off']].round(2).values.tolist())
    print('B2 ≥86 off max', det[det.alt >= 86].off.max().round(2))
    c = pd.read_csv(B+'20261103_B3/04_Results/fits_positions_all_261103.csv').rename(columns={'P': 'pass', 'omega_dps': 'rate'})
    c['dx'] = (c.fx-CX)*s/60; c['dy'] = (c.fy-CY)*s/60; c['off'] = np.hypot(c.dx, c.dy)
    detc = c[c.det == 'yes']
    P3 = stats(detc, 'pass'); print(P3.round(3).to_string())
    acc = detc[detc['pass'].isin(['P04', 'P06', 'P07', 'P11', 'P12'])]
    print('B3 TLE-accurate 5 max', acc.off.max().round(2)); print(bins(acc).round(2).to_string())
    for p in ['P05', 'P08', 'P10', 'P01']:
        g = detc[detc['pass'] == p].sort_values('t'); print(p, 'first/last/min/max', g.off.iloc[0].round(2), g.off.iloc[-1].round(2), g.off.min().round(2), g.off.max().round(2))
    if s == 1.078:
        P2.to_csv('pass_summary_261030_fits_scale1.078.csv', index=False, float_format='%.3f', encoding='utf-8-sig')
        P3.to_csv('pass_summary_261103_fits_scale1.078.csv', index=False, float_format='%.3f', encoding='utf-8-sig')
        b.to_csv('fits_positions_all_261030_scale1078.csv', index=False, float_format='%.4f', encoding='utf-8-sig')
        c.to_csv('fits_positions_all_261103_scale1078.csv', index=False, float_format='%.4f', encoding='utf-8-sig')
        bins(det[~det['pass'].isin(ex2)]).to_csv('altbins_261030_scale1.078.csv', float_format='%.3f', encoding='utf-8-sig')
        bins(acc).to_csv('altbins_261103_acc5_scale1.078.csv', float_format='%.3f', encoding='utf-8-sig')
