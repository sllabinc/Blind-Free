# -*- coding: utf-8 -*-
"""leo_detect_zenith.py — scenario B (unknown satellite): tracking-interruption ratio after first acquisition in a zenith-centred search field of radius R
Acquisition time = first time the zenith distance falls to R or below (R = 60 deg: acquisition when the altitude first exceeds 30 deg). Judged from acquisition until the altitude falls below 15 deg.
Interruption = the required axis rate (Alt-Az azimuth axis, equatorial polar axis, AADD axis 1) exceeds the limit L in that interval.
Usage: python leo_detect_zenith.py TLE_FILE --days 3 --out ."""
import argparse, os, math, numpy as np, pandas as pd
from multiprocessing import Pool
from sgp4.api import Satrec, SatrecArray, jday
import leo_pass_stats as M
RADII = (5, 10, 20, 30, 45, 60); LIMS = (5, 10, 20, 50); CUT = 15.0

def one(args):
    l1, l2, jd0, t0, t1, site = args
    sat = Satrec.twoline2rv(l1, l2)
    def prop(ts):
        day = np.floor(ts/86400.0); fr = ts/86400.0 - day
        e, r, v = sat.sgp4_array(jd0+day, fr)
        if np.any(e != 0): return None
        return site.enu(r, v, jd0+day, fr)
    ts = np.arange(t0-60, t1+61, 0.5); o = prop(ts)
    if o is None: return None
    el, az, ha, t1r, w, m, rng = M.rates(o[0], o[1], site)
    k = int(np.argmax(el)); zmin = 90-el[k]
    if zmin > max(RADII) or not (0 <= ts[k] < T_END): return None
    out = dict(tca=ts[k], zmin=zmin)
    end = k + int(np.argmax(el[k:] < CUT)) if (el[k:] < CUT).any() else len(ts)-1
    for R in RADII:
        if zmin > R:
            out[f'det{R}'] = 0; continue
        i0 = int(np.argmax(90-el <= R)); out[f'det{R}'] = 1
        seg = slice(i0, end+1)
        for nm, arr in (('az', az), ('ha', ha), ('t1', t1r)):
            a = np.abs(arr[seg]); j = i0 + int(np.argmax(a)); best = a.max()
            of = prop(ts[j] + np.arange(-0.5, 0.5001, 0.01))
            if of is not None:
                e2, a2, h2, d2 = M.rates(of[0], of[1], site)[:4]
                f = {'az': a2, 'ha': h2, 't1': d2}[nm]; tt = ts[j] + np.arange(-0.5, 0.5001, 0.01)
                ok = (tt >= ts[i0]) & (e2 >= CUT); best = max(best, np.abs(f[ok]).max() if ok.any() else 0)
            out[f'{nm}_{R}'] = float(best)
        out[f'trk_{R}'] = float(ts[end]-ts[i0])
    return out

def main():
    global T_END
    ap = argparse.ArgumentParser(); ap.add_argument('tle'); ap.add_argument('--lat', type=float, default=37.32); ap.add_argument('--lon', type=float, default=127.25)
    ap.add_argument('--date', default='2026-11-23'); ap.add_argument('--days', type=int, default=3); ap.add_argument('--out', default='.'); ap.add_argument('--proc', type=int, default=2)
    a = ap.parse_args(); T_END = 86400.0*a.days
    y, mo, d = map(int, a.date.split('-')); jd0 = jday(y, mo, d, 0, 0, 0)[0]
    site = M.Site(a.lat, a.lon); cat = M.load_tle(a.tle)
    arr = SatrecArray([Satrec.twoline2rv(s['l1'], s['l2']) for s in cat])
    tg = np.arange(-900, T_END+901, 20.0); elc = np.empty((len(cat), len(tg)), np.float32); bad = np.zeros(len(cat), bool)
    for i in range(0, len(tg), 120):
        tt = tg[i:i+120]; day = np.floor(tt/86400.0); fr = tt/86400.0-day
        e, r, _ = arr.sgp4(jd0+day, fr); bad |= (e != 0).any(1); p, _ = site.enu(r, None, (jd0+day)[None, :], fr[None, :])
        elc[:, i:i+120] = np.arcsin(p[..., 2]/np.linalg.norm(p, axis=-1))/M.D2R
    jobs, own = [], []
    for i, s in enumerate(cat):
        if bad[i]: continue   # objects with an SGP4 propagation error within the period (e.g. just before re-entry) are excluded, as in leo_pass_stats.py
        up = elc[i] > CUT-4
        if not (elc[i] > 90-max(RADII)-5).any(): continue
        dd = np.diff(np.concatenate([[0], up.view(np.int8), [0]])); st = np.where(dd == 1)[0]; en = np.where(dd == -1)[0]-1
        for b, e_ in zip(st, en):
            if elc[i, b:e_+1].max() > 90-max(RADII)-5: jobs.append((s['l1'], s['l2'], jd0, tg[b], tg[e_], site)); own.append(i)
    print('candidate passes', len(jobs), 'excluded objects (propagation error)', int(bad.sum()), flush=True)
    with Pool(a.proc, initializer=_init, initargs=(T_END,)) as P: res = P.map(one, jobs, chunksize=100)
    rows = [dict(starlink=int(cat[i]['starlink']), **o) for i, o in zip(own, res) if o is not None]
    df = pd.DataFrame(rows); fn = os.path.join(a.out, f'detect_zenith_lat{a.lat:+06.2f}_{a.date}_{a.days}d.csv'); df.to_csv(fn, index=False, float_format='%.5g')
    S = []
    for sn, g in (('all', df), ('excl. Starlink', df[df.starlink == 0])):
        for R in RADII:
            h = g[g[f'det{R}'] == 1]
            for mount, nm in (('Alt-Az', 'az'), ('Equatorial', 'ha'), ('AADD', 't1')):
                S.append(dict(set=sn, fov_radius=R, N_detected=len(h), mount=mount, **{f'pct_lost_{L}': 100*(h[f'{nm}_{R}'] > L).mean() for L in LIMS},
                              max_rate=h[f'{nm}_{R}'].max()))
    S = pd.DataFrame(S); S.to_csv(os.path.join(a.out, f'metrics_detect_zenith_lat{a.lat:+06.2f}_{a.date}_{a.days}d.csv'), index=False, float_format='%.3f', encoding='utf-8-sig')
    pd.set_option('display.width', 250); print(S.round(2).to_string())

def _init(t):
    global T_END; T_END = t
if __name__ == '__main__': main()
