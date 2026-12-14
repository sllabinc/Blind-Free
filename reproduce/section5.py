"""Values of Sections 5.1-5.3 and 6.5 and Tables 7-9 that are derived from the axis logs.

Run reproduce/table_A1.py first (it writes results/table_A1_reproduced.csv).
Axis reversals and PCA: aadd.rates.reversals over the whole recorded interval; a reversal of axis 2 is a PCA,
north or south from the azimuth of the target at that time.
Equatorial equivalent: omega(pmin)/pmin at the minimum polar distance (as Eq. 3 with the pole), and crossing of the lower meridian (HA = 12 h).
Usage: python reproduce/section5.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep, LAT_SITE
from aadd.rates import deriv, kinematic_axes, reversals
from aadd.util import rnd

D = os.path.join(ROOT, 'data')
ix = pd.read_csv(os.path.join(D, 'axis_logs', 'index.csv')); ix = ix[ix.use == 'Table A1'].reset_index(drop=True)
A1 = pd.read_csv(os.path.join(D, 'tables', 'TableA1_per_pass_results.csv'), dtype=str).fillna('')
R = pd.read_csv(os.path.join(ROOT, 'results', 'table_A1_reproduced.csv'), dtype=str).fillna('')
P = {}
for k, (r, a) in enumerate(zip(ix.itertuples(index=False), A1.itertuples(index=False))):
    lat = float(a.latitude_deg_N); kin = r.test == 'virtual-4' or (r.test == 'virtual-5' and r[1] != 'Z1')
    s, tt, V, h, Az = prep(os.path.join(D, 'axis_logs', r.file), lat if kin else LAT_SITE)
    p, q = kinematic_axes(V) if kin else (s.AxisAngleMotPri.values, s.AxisAngleMotSec.values)
    tu, dA = deriv(np.c_[p, q], tt); _, dV = deriv(V, tt); w = np.degrees(np.linalg.norm(dV, axis=1))
    ha = s.HrAng.values * 15.0; hau = np.mod(ha, 360)
    Lr = np.radians(lat if kin else LAT_SITE); pdist = np.degrees(np.arccos(np.clip(V @ np.array([0, np.cos(Lr), np.sin(Lr)]), -1, 1)))
    jp = int(np.argmin(pdist)); eqv = w[np.argmin(np.abs(tu - tt[jp]))] / np.radians(pdist[jp])   # equatorial equivalent rate
    P[(r.test, r[1])] = dict(lat=lat, s=s, tt=tt, h=h, Az=Az, p=p, q=q, tu=tu, dA=dA, w=w, sat=a.satellite,
                             rev1=reversals(p, tt), rev2=reversals(q, tt), hadot=eqv,
                             lower=bool((((hau[:-1] - 180) * (hau[1:] - 180) < 0) & (np.abs(np.diff(hau)) < 90)).any()), dec=s.DecDegs.values,
                             row=R.iloc[k])
f = lambda x: float(x) if x not in ('', '…') else np.nan
for v in P.values():
    v['zmin'] = 90 - v['h'].max(); v['aa'] = f(v['row'].altaz_equiv_az_rate_deg_s)
    v['t1'] = np.abs(v['dA'][:, 0]).max(); v['t2'] = np.abs(v['dA'][:, 1]).max(); v['wmax'] = v['w'].max()
    v['pca'] = [('N' if np.cos(np.radians(v['Az'][i])) > 0 else 'S', v['h'][i], 90 - abs(v['q'][i])) for i in v['rev2']]

def rho_at_t1max(v):    # rho = 90 - |theta2| at the time of the primary-axis rate maximum (Section 5.1)
    i = int(np.argmax(np.abs(v['dA'][:, 0]))); return rnd(90 - abs(np.interp(v['tu'][i], v['tt'], v['q'])), 0)


def at(v, t):    # rates at time t (s)
    i = int(np.argmin(np.abs(v['tu'] - t))); return np.abs(v['dA'][i]), v['w'][i]

ON = [k for k in P if k[0].startswith('on-sky')]; VI = [k for k in P if k[0].startswith('virtual')]
print('Tables 7 and 8 (per test): passes, max-altitude range, zmin<1 count, min zmin (Alt-Az equiv), omega max, '
      'theta1/theta2 max, PCA N/S')
for t in dict.fromkeys(k[0] for k in P):
    g = [P[k] for k in P if k[0] == t]; j = int(np.argmin([v['zmin'] for v in g]))
    lats = sorted({v['lat'] for v in g})
    print(f'  {t}: lat {lats}, n {len(g)} ({", ".join(str(sum(v["lat"] == L for v in g)) for L in lats)}), '
          f'{rnd(min(90 - v["zmin"] for v in g), 1)}-{rnd(max(90 - v["zmin"] for v in g), 2)}, '
          f'{sum(v["zmin"] < 1 for v in g)}, {rnd(g[j]["zmin"], 2)} ({g[j]["row"].altaz_equiv_az_rate_deg_s}), '
          f'{rnd(max(v["wmax"] for v in g), 2)}, {rnd(max(v["t1"] for v in g), 2)} / {rnd(max(v["t2"] for v in g), 2)}, '
          f'{sum(e[0] == "N" for v in g for e in v["pca"])} / {sum(e[0] == "S" for v in g for e in v["pca"])}')
n1 = sum(len(v['rev1']) for v in P.values())
print(f'Axis-1 reversals: {n1}; axis-2 reversals: {sum(len(v["pca"]) for v in P.values())}')
z1 = [k for k in P if P[k]['zmin'] < 1]
bad = [k for k in z1 if any(P[k]['h'][i] >= 80 for i in P[k]['rev1'] + P[k]['rev2'])]
print(f'Passes within 1 deg of the zenith: {len(z1)} (on-sky {sum(k[0].startswith("on") for k in z1)}); reversals above 80 deg: {len(bad)}')

# Section 5.1
k = max(ON, key=lambda k: max(P[k]['t1'], P[k]['t2'])); v = P[k]
print(f'\n5.1 maximum axis rate {rnd(max(v["t1"], v["t2"]), 2)} deg/s ({k}, axis {1 if v["t1"] > v["t2"] else 2}); '
      f'{rnd(100 * max(v["t1"], v["t2"]) / 5, 0)} % of 5 deg/s')
le = [k for k in ON if max(float(P[k]['row'].theta1_dot_max_deg_s), float(P[k]['row'].theta2_dot_max_deg_s)) <= float(P[k]['row'].omega_max_deg_s)]
print(f'5.1 passes with both axis maxima <= target maximum: {len(le)}; exceptions:')
for k in ON:
    if k in le: continue
    v = P[k]; r = v['row']
    print(f'    {k}: theta1 {r.theta1_dot_max_deg_s}, omega {r.omega_max_deg_s} deg/s, PCA rho '
          f'{", ".join(rnd(e[2], 0) for e in v["pca"])} deg, PCA altitude {", ".join(rnd(e[1], 1) for e in v["pca"])} deg; '
          f'rho at the theta1 maximum {rho_at_t1max(v)} deg (value quoted in Section 5.1)')
print('5.1 zmin < 1 deg (Alt-Az equivalent):', ', '.join(f'{k[0]} {k[1]} {P[k]["row"].altaz_equiv_az_rate_deg_s}' for k in ON if P[k]['zmin'] < 1))
v = P[('on-sky-2', 'P01')]
L = np.radians(LAT_SITE); H = np.radians(v['s'].HrAng.values * 15); dd = np.radians(v['dec'])
pdist = 90 - v['dec']; j = int(np.argmin(pdist)); (a1, a2), wz = at(v, v['tt'][j])
print(f'5.1 on-sky-2 P01: minimum polar distance {rnd(pdist[j], 2)} deg; axis rates {rnd(a1, 3)} / {rnd(a2, 2)} deg/s, target '
      f'{rnd(wz, 2)} deg/s; equatorial polar-axis equivalent omega/p = {rnd(wz / np.radians(pdist[j]), 0)} deg/s')
v = P[('on-sky-1', 'P13')]; jz = int(np.argmax(v['h'])); (a1, a2), wz = at(v, v['tt'][jz])
late = v['tu'] > v['tt'][jz]
print(f'5.1 on-sky-1 P13: altitude {rnd(v["h"][0], 1)} -> zmin {rnd(v["zmin"], 2)} -> {rnd(v["h"][-1], 1)} deg, '
      f'{rnd(v["tt"][-1] - v["tt"][0], 0)} s; at the zenith theta2 {rnd(a2, 2)}, theta1 {rnd(a1, 2)} deg/s, '
      f'Alt-Az {v["row"].altaz_equiv_az_rate_deg_s} deg/s; later theta1 max {rnd(np.abs(v["dA"][late, 0]).max(), 2)} deg/s')
print(f'5.1 on-sky-1 P10: tracked down to {rnd(P[("on-sky-1", "P10")]["h"][-1], 1)} deg')

# Section 5.2
v = P[('virtual-2', 'P15')]; jz = int(np.argmax(v['h'])); (a1, a2), wz = at(v, v['tt'][jz])
print(f'\n5.2 {v["sat"]} (virtual-2 P15): zmin {rnd(v["zmin"], 2)} deg, at closest approach theta1 {rnd(a1, 2)}, theta2 '
      f'{rnd(a2, 2)}, target {rnd(wz, 2)} deg/s, Alt-Az {v["row"].altaz_equiv_az_rate_deg_s} deg/s')
for grp, ks in (('1-3', [k for k in VI if k[0] in ('virtual-1', 'virtual-2', 'virtual-3')]), ('4', [k for k in VI if k[0] == 'virtual-4']), ('5', [k for k in VI if k[0] == 'virtual-5'])):
    k = max(ks, key=lambda k: max(P[k]['t1'], P[k]['t2'])); v = P[k]
    pc = [e for kk in ks for e in P[kk]['pca']]
    print(f'5.2 virtual {grp}: max axis rate {rnd(max(v["t1"], v["t2"]), 2)} deg/s ({k}, axis {1 if v["t1"] > v["t2"] else 2}); '
          f'passes with an axis-2 reversal {sum(bool(P[kk]["pca"]) for kk in ks)}, PCA altitudes '
          f'{rnd(min(e[1] for e in pc), 1) if pc else "-"}-{rnd(max(e[1] for e in pc), 1) if pc else "-"} deg')
cmp = [k for k in VI if (k[0] == 'virtual-4') or (k[0] == 'virtual-5' and k[1] != 'Z1')]
for k in sorted(cmp, key=lambda k: (k[1][1], k[1][0])):
    v = P[k]
    print(f'    {k[0]} {k[1]} lat {v["lat"]}: zmin {rnd(v["zmin"], 2)} (Alt-Az {v["row"].altaz_equiv_az_rate_deg_s}), axes {rnd(v["t1"], 2)}/{rnd(v["t2"], 2)}, '
          f'PCA {[(e[0], rnd(e[1], 1)) for e in v["pca"]]}')
v = P[('virtual-5', 'Z1')]
print(f'5.2 virtual-5 Z1 ({v["sat"]}): zmin {rnd(v["zmin"], 2)} deg, Alt-Az {v["row"].altaz_equiv_az_rate_deg_s} deg/s, axes '
      f'{rnd(v["t1"], 2)} / {rnd(v["t2"], 2)} deg/s, reversals {len(v["rev1"]) + len(v["rev2"])}')

# Section 6.5 and figure categories
for nm, ks in (('all', list(P)), ('on-sky', ON), ('virtual 1-3', [k for k in VI if k[0] in ('virtual-1', 'virtual-2', 'virtual-3')])):
    a5 = [k for k in ks if P[k]['aa'] > 5]; a50 = [k for k in ks if P[k]['aa'] > 50]
    eq = [k for k in ks if P[k]['hadot'] > 5 or P[k]['lower']]
    print(f'\n6.5/{nm}: Alt-Az equivalent > 5 deg/s: {len(a5)}, > 50: {len(a50)}; equatorial (lower meridian or equatorial equivalent > 5): {len(eq)}', end='')
    if nm == 'all':
        print(f'; axis maxima in the > 5 group: theta1 {rnd(max(float(P[k]["row"].theta1_dot_max_deg_s) for k in a5), 2)}, '
              f'theta2 {rnd(max(float(P[k]["row"].theta2_dot_max_deg_s) for k in a5), 2)} deg/s', end='')
print()

# Section 7.2: required azimuth acceleration of the Alt-Az mount, (3 sqrt3 / 8) omega^2 / zmin^2, and zmin / omega
for p in ('P08', 'P12', 'P13'):
    v = P[('on-sky-1', p)]; jz = int(np.argmax(v['h'])); _, wz = at(v, v['tt'][jz]); z = np.radians(v['zmin'])
    print(f'7.2 on-sky-1 {p}: {rnd(np.degrees(3 * np.sqrt(3) / 8 * np.radians(wz) ** 2 / z ** 2), 0)} deg/s^2, zmin/omega {rnd(z / np.radians(wz), 1)} s')

# Figure 2 and 5 colour categories (exclusive, in this order: Alt-Az > 5 deg/s; lower meridian or equatorial equivalent > 5 deg/s)
for nm, ks in (('Figure 2 (on-sky)', ON), ('Figure 5 (virtual 1-3)', [k for k in VI if k[0] in ('virtual-1', 'virtual-2', 'virtual-3')])):
    a5 = {k for k in ks if P[k]['aa'] > 5}
    eq = {k for k in ks if P[k]['lower'] or P[k]['hadot'] > 5}
    print(f'{nm}: Alt-Az > 5 deg/s {len(a5)}; lower meridian or equatorial equivalent > 5 deg/s {len(eq)} '
          f'({len(eq - a5)} not in the Alt-Az group)')
