# -*- coding: utf-8 -*-
"""
leo_pass_stats.py — per-pass tracking-interruption statistics by mount configuration from a public TLE catalogue (Section 6)
Usage: python leo_pass_stats.py TLE_FILE --lat 37.32 --lon 127.25 --date 2026-11-23 --days 3 --out OUT_DIR
Criteria (per pass, tracking interval = altitude >= cut):
  Alt-Az      A1: max|dA/dt| > L          A2: crossing of the north meridian (azimuth 0/360 deg)
  Equatorial  E1: max|dHA/dt| > L (polar-axis rate in the Earth-fixed frame)
              E2: crossing of the lower meridian (HA = 12 h, fork)   E3: meridian crossing (upper or lower) = German flip
  AADD        D1: max|dtheta1/dt| > L (axis 1 horizontal, north-south)
Axis rates are computed analytically from the SGP4 position and velocity (Earth rotation included); the maxima are resampled at 0.02 s.
"""
import argparse, math, os, sys, time
import numpy as np
from multiprocessing import Pool
from sgp4.api import Satrec, SatrecArray, jday

MU = 398600.4418; RE = 6378.137; F = 1/298.257223563; WE = 7.292115e-5
LIMS = (5.0, 10.0, 20.0, 50.0); GEM_TOL = (0.0, 15.0, 30.0)
D2R = math.pi/180

def gmst(jd, fr):
    t = ((jd - 2451545.0) + fr)/36525.0
    g = 67310.54841 + (876600*3600 + 8640184.812866)*t + 0.093104*t*t - 6.2e-6*t**3
    return np.mod(g*D2R/240.0, 2*math.pi)

def sun_vec(jd, fr):
    t = ((jd - 2451545.0) + fr)/36525.0
    lam = (280.460 + 36000.771*t) % 360
    M = ((357.5291092 + 35999.05034*t) % 360)*D2R
    lec = (lam + 1.914666471*np.sin(M) + 0.019994643*np.sin(2*M))*D2R
    eps = (23.439291 - 0.0130042*t)*D2R
    return np.stack([np.cos(lec), np.cos(eps)*np.sin(lec), np.sin(eps)*np.sin(lec)], -1)

class Site:
    def __init__(s, lat, lon, h=0.0):
        s.lat, s.lon = lat*D2R, lon*D2R
        e2 = F*(2-F); sl, cl = math.sin(s.lat), math.cos(s.lat)
        N = RE/math.sqrt(1-e2*sl*sl)
        s.r = np.array([(N+h)*cl*math.cos(s.lon), (N+h)*cl*math.sin(s.lon), (N*(1-e2)+h)*sl])
        so, co = math.sin(s.lon), math.cos(s.lon)
        s.R = np.array([[-so, co, 0], [-sl*co, -sl*so, cl], [cl*co, cl*so, sl]])  # ECEF->ENU
    def enu(s, r, v, jd, fr):
        th = gmst(jd, fr); c, sn = np.cos(th), np.sin(th)
        x = c*r[..., 0] + sn*r[..., 1]; y = -sn*r[..., 0] + c*r[..., 1]; z = r[..., 2]
        p = np.stack([x, y, z], -1) - s.r
        if v is None: return p @ s.R.T, None
        vx = c*v[..., 0] + sn*v[..., 1] + WE*y; vy = -sn*v[..., 0] + c*v[..., 1] - WE*x
        return p @ s.R.T, np.stack([vx, vy, v[..., 2]], -1) @ s.R.T

def load_tle(path, hmax=2000.0):
    L = [l.rstrip('\r\n') for l in open(path) if l.strip()]
    sats = []; i = 0
    while i < len(L):
        if L[i][:2] == '1 ' and i+1 < len(L) and L[i+1][:2] == '2 ': name = ''; l1, l2 = L[i], L[i+1]; i += 2
        else: name = L[i][2:] if L[i][:2] == '0 ' else L[i]; l1, l2 = L[i+1], L[i+2]; i += 3
        n = float(l2[52:63])*2*math.pi/86400; e = float('0.'+l2[26:33].strip())
        a = (MU/n**2)**(1/3)
        if a*(1+e) - RE > hmax: continue
        sats.append(dict(l1=l1, l2=l2, starlink=name.strip().upper().startswith('STARLINK'),
                         hmean=a-RE, inc=float(l2[8:16])))
    return sats

def rates(p, v, site):
    """Altitude, signed axis rates (azimuth, hour angle, AADD axis 1; deg/s), apparent angular rate, m, range"""
    E, N, U = p[..., 0], p[..., 1], p[..., 2]; dE, dN, dU = v[..., 0], v[..., 1], v[..., 2]
    rng = np.sqrt(E*E+N*N+U*U)
    el = np.arcsin(U/rng)/D2R
    with np.errstate(divide='ignore', invalid='ignore'):
        az_r = (N*dE - E*dN)/(E*E+N*N)/D2R
        sl, cl = math.sin(site.lat), math.cos(site.lat)
        m = -sl*N + cl*U; dm = -sl*dN + cl*dU          # component toward the upper meridian (celestial equator)
        ha_r = -(m*dE - E*dm)/(E*E+m*m)/D2R
        t1_r = (U*dE - E*dU)/(E*E+U*U)/D2R
    w = np.sqrt(np.maximum((v*v).sum(-1) - ((p*v).sum(-1)/rng)**2, 0))/rng/D2R
    return el, az_r, ha_r, t1_r, w, m, rng

def lag_outage(t, a, r, L, wt):
    """Lag model: when the required rate exceeds L, the axis follows at L; the interval until it catches up is the interruption.
    Returns: interruption time (s), integral of 1/R^2 over the interruption"""
    n = len(t); i = 0; tout = 0.0; wout = 0.0; dt = t[1]-t[0]; ar = np.abs(r)
    while i < n-1:
        idx = np.nonzero(ar[i:] > L)[0]
        if not len(idx): break
        i1 = i+idx[0]; s = 1.0 if r[i1] > 0 else -1.0
        d = s*(a[i1:]-a[i1]) - L*(t[i1:]-t[i1])
        k = np.nonzero(d[1:] <= 0)[0]
        i2 = i1+1+k[0] if len(k) else n-1
        tout += t[i2]-t[i1]; wout += wt[i1:i2].sum()*dt
        if not len(k): break
        i = i2+1
    return tout, wout

def one_pass(args):
    l1, l2, jd0, t0, t1, site, CUTS, OUT = args
    sat = Satrec.twoline2rv(l1, l2)
    def prop(ts):
        day = np.floor(ts/86400.0); fr = ts/86400.0 - day
        e, r, v = sat.sgp4_array(jd0+day, fr)
        if np.any(e != 0): return None
        p, pv = site.enu(r, v, jd0+day, fr)
        return p, pv, r, jd0+day, fr
    ts = np.arange(t0-60, t1+61, 1.0)
    o = prop(ts)
    if o is None: return None
    p, pv, r, jd, fr = o
    el, az_r, ha_r, t1_r, w, m, rng = rates(p, pv, site)
    if el.max() < CUTS[0]: return None
    k = int(np.argmax(el)); tca = ts[k]
    arc = el >= CUTS[0]
    ex = [(el, np.abs(az_r), np.abs(ha_r), np.abs(t1_r))]
    for arr in (np.abs(az_r), np.abs(ha_r), np.abs(t1_r), -np.cos(el*D2R)):   # resample around the maxima at 0.02 s
        j = int(np.argmax(np.where(arc, arr, -np.inf)))
        of = prop(ts[j] + np.arange(-1.0, 1.0001, 0.02))
        if of is None: continue
        e2, a2, h2, d2 = rates(of[0], of[1], site)[:4]
        ex.append((e2, np.abs(a2), np.abs(h2), np.abs(d2)))
    xel, xaz, xha, xt1 = (np.concatenate(c) for c in zip(*ex))
    # illumination: sunlit fraction of the tracking interval (cylindrical shadow), solar altitude at the site at TCA
    s = sun_vec(jd, fr); dd = (r*s).sum(-1)
    lit = ~((dd < 0) & (np.linalg.norm(r - dd[:, None]*s, axis=1) < RE))
    th = gmst(jd[k], fr[k]); c, sn = math.cos(th), math.sin(th); sk = s[k]
    sun_alt = math.asin((site.R @ np.array([c*sk[0]+sn*sk[1], -sn*sk[0]+c*sk[1], sk[2]]))[2])/D2R
    E = p[:, 0]; N = p[:, 1]
    ha = np.unwrap(np.arctan2(-E, m))/D2R
    out = dict(tca=tca, elmax=float(xel.max()), w_tca=float(w[k]), rng_min=float(rng.min()),
               sunlit=float(lit[arc].mean()), sun_alt=sun_alt)
    for cut in CUTS:
        mk = xel >= cut; a1 = el >= cut; c = int(cut)
        out[f'dur_{c}'] = int(a1.sum())
        if not a1.any():
            for nm in ('az', 'ha', 't1'): out[f'{nm}max_{c}'] = np.nan
            for nm in ('xN', 'xS', 'xUp', 'xLo'): out[f'{nm}_{c}'] = 0
            for g in GEM_TOL: out[f'flip{int(g)}_{c}'] = 0
            continue
        out[f'azmax_{c}'] = float(xaz[mk].max()); out[f'hamax_{c}'] = float(xha[mk].max()); out[f't1max_{c}'] = float(xt1[mk].max())
        pair = a1[:-1] & a1[1:] & (E[:-1]*E[1:] < 0)
        Nm = 0.5*(N[:-1]+N[1:]); mm = 0.5*(m[:-1]+m[1:])
        out[f'xN_{c}'] = int((pair & (Nm > 0)).any()); out[f'xS_{c}'] = int((pair & (Nm < 0)).any())
        out[f'xUp_{c}'] = int((pair & (mm > 0)).any()); out[f'xLo_{c}'] = int((pair & (mm < 0)).any())
        h = ha[a1]; lo, hi = h.min(), h.max()
        for g in GEM_TOL:   # no flip needed if the pass stays within g deg past the meridian
            kk = math.floor((lo+g)/180.0)
            out[f'flip{int(g)}_{c}'] = int(not (lo >= kk*180-g and hi <= (kk+1)*180+g))
    if OUT:   # interruption time and link-weighted (1/R^2) loss, for the first altitude cut
        c = int(CUTS[0]); a1 = el >= CUTS[0]
        out['W_arc'] = float((1.0/rng[a1]**2).sum())
        for L in LIMS:
            for nm in ('az', 'ha'): out[f'out_{nm}_{L:g}'] = 0.0; out[f'wl_{nm}_{L:g}'] = 0.0
        if max(out[f'azmax_{c}'], out[f'hamax_{c}']) > min(LIMS):
            ia = np.nonzero(a1)[0]; tf = np.arange(ts[ia[0]], ts[ia[-1]]+1e-9, 0.05)
            of = prop(tf)
            if of is not None:
                pf = of[0]; e2, a2, h2, _, _, m2, r2 = rates(pf, of[1], site)
                az = np.unwrap(np.arctan2(pf[:, 0], pf[:, 1]))/D2R; hh = np.unwrap(np.arctan2(-pf[:, 0], m2))/D2R
                wt = 1.0/r2**2
                for L in LIMS:
                    if out[f'azmax_{c}'] > L: out[f'out_az_{L:g}'], out[f'wl_az_{L:g}'] = lag_outage(tf, az, a2, L, wt)
                    if out[f'hamax_{c}'] > L: out[f'out_ha_{L:g}'], out[f'wl_ha_{L:g}'] = lag_outage(tf, hh, h2, L, wt)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tle'); ap.add_argument('--lat', type=float, default=37.32); ap.add_argument('--lon', type=float, default=127.25)
    ap.add_argument('--date', default='2026-11-23'); ap.add_argument('--days', type=int, default=1)
    ap.add_argument('--cuts', default='15,20'); ap.add_argument('--no-outage', action='store_true')
    ap.add_argument('--out', default='.'); ap.add_argument('--tag', default='')
    ap.add_argument('--hmax', type=float, default=2000.0); ap.add_argument('--proc', type=int, default=2)
    a = ap.parse_args()
    CUTS = tuple(float(x) for x in a.cuts.split(','))
    y, mo, d = map(int, a.date.split('-')); jd0, _ = jday(y, mo, d, 0, 0, 0); T = 86400.0*a.days
    site = Site(a.lat, a.lon); cat = load_tle(a.tle, a.hmax)
    arr = SatrecArray([Satrec.twoline2rv(s['l1'], s['l2']) for s in cat])
    # 1) coarse search (20 s, altitude > first cut - 4 deg)
    step = 20.0; tg = np.arange(-900, T+900+1, step); elc = np.empty((len(cat), len(tg)), np.float32); bad = np.zeros(len(cat), bool)
    for i in range(0, len(tg), 120):
        tt = tg[i:i+120]; day = np.floor(tt/86400.0); fr = tt/86400.0 - day
        e, r, _ = arr.sgp4(jd0+day, fr)
        bad |= (e != 0).any(1)
        p, _ = site.enu(r, None, (jd0+day)[None, :], fr[None, :])
        elc[:, i:i+120] = np.arcsin(p[..., 2]/np.linalg.norm(p, axis=-1))/D2R
    jobs = []; owner = []
    for i, s in enumerate(cat):
        if bad[i]: continue
        up = elc[i] > CUTS[0]-4.0
        if not up.any(): continue
        dd = np.diff(np.concatenate([[0], up.view(np.int8), [0]])); st = np.where(dd == 1)[0]; en = np.where(dd == -1)[0]-1
        for b, e_ in zip(st, en):
            jobs.append((s['l1'], s['l2'], jd0, tg[b], tg[e_], site, CUTS, not a.no_outage)); owner.append(i)
    print(f'objects {len(cat)} (propagation error {bad.sum()}), candidate passes {len(jobs)}', flush=True)
    with Pool(a.proc) as P: res = P.map(one_pass, jobs, chunksize=200)
    import csv
    # obj: anonymous serial number (catalogue numbers and names are not written to the output)
    perm = np.random.default_rng(0).permutation(len(cat)); rows = []
    for i, o in zip(owner, res):
        if o is None or not (0 <= o['tca'] < T): continue
        o = dict(obj=int(perm[i]), **o, starlink=int(cat[i]['starlink']), hmean=round(cat[i]['hmean'], 1), inc=cat[i]['inc']); rows.append(o)
    tag = a.tag or f"lat{a.lat:+06.2f}_{a.date}_{a.days}d"
    fn = os.path.join(a.out, f'passes_{tag}.csv')
    with open(fn, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader()
        for o in rows: wr.writerow({k: (float(f'{v:.6g}') if isinstance(v, float) else v) for k, v in o.items()})
    print(f'passes {len(rows)} from {len({o["obj"] for o in rows})} objects (catalog {len(cat)-bad.sum()}) -> {fn}')

if __name__ == '__main__':
    main()
