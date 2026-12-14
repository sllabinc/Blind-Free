"""Reproduce Table A1 (per-pass results) from the axis logs and compare with data/tables/TableA1_per_pass_results.csv.

Paper: Appendix A, Table A1; aggregated in Tables 7 and 8 and Sections 5.1-5.3.
Input : data/axis_logs/index.csv and the axis logs
Output: results/table_A1_reproduced.csv; prints the cells that differ from the archived table.

Method (Section 4.4, Table A1 caption):
  - pre-processing aadd.logs.prep (slew and stationary intervals removed);
  - max altitude / min zenith distance over the recorded interval;
  - target rate omega and axis rates from aadd.rates.deriv (0.1 s interpolation, 4.1 s linear fit,
    first 4 s and last 1.5 s excluded);
  - Alt-Az equivalent azimuth rate = omega(t_zmin) / zmin  (Eq. 3), shown only for zmin < 10 deg;
  - virtual-latitude runs (virtual-4, and virtual-5 except Z1): axis angles from the recorded altitude/azimuth
    with Eq. (7), because the motor angles are not those of the simulated latitude.
Usage: python reproduce/table_A1.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep, LAT_SITE
from aadd.rates import deriv, kinematic_axes

D = os.path.join(ROOT, 'data')
ix = pd.read_csv(os.path.join(D, 'axis_logs', 'index.csv'))
ix = ix[ix.use == 'Table A1'].reset_index(drop=True)      # the 76 passes of Table A1
ref = pd.read_csv(os.path.join(D, 'tables', 'TableA1_per_pass_results.csv'), dtype=str).fillna('')
rows = []
for r, a in zip(ix.itertuples(index=False), ref.itertuples(index=False)):
    assert (r.test, str(r['pass'] if False else r[1])) == (a.test, a[1])
    lat = float(a.latitude_deg_N)
    kin = r.test == 'virtual-4' or (r.test == 'virtual-5' and r[1] != 'Z1')
    s, tt, V, h, A = prep(os.path.join(D, 'axis_logs', r.file), lat if kin else LAT_SITE)
    if kin:
        p, q = kinematic_axes(V)
    else:
        p, q = s.AxisAngleMotPri.values, s.AxisAngleMotSec.values
    tu, dA = deriv(np.c_[p, q], tt)
    _, dV = deriv(V, tt); w = np.degrees(np.linalg.norm(dV, axis=1))
    jz = int(np.argmax(h)); zmin = 90 - h[jz]
    wz = w[np.argmin(np.abs(tu - tt[jz]))]; aa = wz / np.radians(zmin)
    m = (tt > tt[0] + 4) & (tt < tt[-1] - 1.5)
    t0 = s.t[np.argmax(m)]
    rows.append(dict(test=r.test, **{'pass': r[1]},
                     start_KST_2026=t0.strftime('%m/%d %H:%M:%S'),
                     tracking_s='%d' % round(tt[m][-1] - tt[m][0]),
                     max_altitude_deg='%.2f' % h.max(), min_zenith_distance_deg='%.2f' % zmin,
                     altaz_equiv_az_rate_deg_s=('' if zmin >= 10 else ('%.1f' % aa if aa < 10 else '%.0f' % aa)),
                     omega_max_deg_s='%.2f' % w.max(),
                     theta1_dot_max_deg_s='%.2f' % np.abs(dA[:, 0]).max(),
                     theta2_dot_max_deg_s='%.2f' % np.abs(dA[:, 1]).max()))
out = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
out.to_csv(os.path.join(ROOT, 'results', 'table_A1_reproduced.csv'), index=False)
n = 0
for i, r in out.iterrows():
    a = ref.iloc[i]; d = {c: (a[c], r[c]) for c in out.columns[2:] if a[c] != r[c]}
    if a.altaz_equiv_flag == 'lower_bound':
        d.pop('altaz_equiv_az_rate_deg_s', None)   # 260 is the lower bound of 260-780 deg/s (table note b)
    if d:
        n += 1; print(r.test, r['pass'], d)
print('%d rows, %d with differences' % (len(out), n))
