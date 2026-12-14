"""Servo-following error of the on-sky passes (Sections 5.1 and 7.2, Table 13).

Servo-following error = commanded minus encoder angle as written by the control software (ServoErrorASecsPri/Sec).
Samples from 3 s after the start of tracking (aadd.logs.prep, same interval as Table A1) are used.

Outputs
  results/servo_error_by_pass.csv  RMS and |max| per pass and axis (archived copy: data/tables/servo_error_by_pass.csv)
  printed: Section 7.2 axis-1 RMS grouped by the maximum target rate (Table A1 omega_max), maximum RMS of the
           29 passes, on-sky-1 P13, Table 13 (altitude >= 80 deg, passes with minimum zenith distance < 1 deg),
           and Section 4.3 (on-sky-3 P05, excluded from the analysis: the target left the field because of the
           TLE error while the mount kept following the command).
Usage: python reproduce/servo_error.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep, read_axis_log
from aadd.util import rnd

D = os.path.join(ROOT, 'data')
ix = pd.read_csv(os.path.join(D, 'axis_logs', 'index.csv'))
A1 = pd.read_csv(os.path.join(D, 'tables', 'TableA1_per_pass_results.csv'), dtype=str)
BEARING_DATE = pd.Timestamp('2026-10-29')      # axis-2 bearing replacement


def stats(x):
    o = {}
    for a, c in (('axis1', 'ServoErrorASecsPri'), ('axis2', 'ServoErrorASecsSec')):
        q = x[c].astype(float); i = q.abs().idxmax()
        o[f'servo_rms_{a}_arcsec'] = round(float(np.sqrt((q ** 2).mean())), 3)
        o[f'servo_max_{a}_arcsec'] = round(float(q.abs().max()), 2)
        o[f'time_max_{a}_kst'] = x.t[i].strftime('%H:%M:%S')
    return o



def pass_rms(f):
    s, tt, V, h, A = prep(f)
    x = s[s.t > s.t[0] + pd.Timedelta(seconds=3)]
    return [np.sqrt((x[c].astype(float) ** 2).mean()) for c in ('ServoErrorASecsPri', 'ServoErrorASecsSec')]


rows, zen = [], []
for r in ix[ix.test.str.startswith('on-sky') & (ix.use == 'Table A1')].itertuples(index=False):
    f = os.path.join(D, 'axis_logs', r.file)
    s, tt, V, h, A = prep(f)
    x = s[s.t > s.t[0] + pd.Timedelta(seconds=3)]
    o = dict(test=r.test, **{'pass': r[1]}, axis_log=os.path.basename(f),
             bearing='before_replacement' if s.t[0] < BEARING_DATE else 'after_replacement',
             lead_s=round((s.t[0] - read_axis_log(f).t[0]).total_seconds(), 3),
             duration_s=round(float(tt[-1] - tt[0]), 3), **stats(x))
    rows.append(o)
    if 90 - h.max() < 1.0:
        y = x[h[x.index] >= 80]
        e1, e2 = y.ServoErrorASecsPri.astype(float), y.ServoErrorASecsSec.astype(float)
        zen.append(dict(test=r.test, **{'pass': r[1]}, zmin_deg=rnd(90 - h.max(), 2),
                        interval_s=rnd((y.t.iloc[-1] - y.t.iloc[0]).total_seconds(), 0),
                        axis1=f'{rnd(np.sqrt((e1 ** 2).mean()), 2)} / {rnd(e1.abs().max(), 1)}',
                        axis2=f'{rnd(np.sqrt((e2 ** 2).mean()), 2)} / {rnd(e2.abs().max(), 1)}'))
R = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
R.to_csv(os.path.join(ROOT, 'results', 'servo_error_by_pass.csv'), index=False)

# Section 7.2: axis-1 RMS grouped by the maximum target rate
w = R.merge(A1[['test', 'pass', 'omega_max_deg_s']], on=['test', 'pass'])
w['omega'] = w.omega_max_deg_s.astype(float)
print('Section 7.2, axis-1 RMS by maximum target rate (Table A1 omega_max):')
for lo, hi in ((0.25, 0.45), (0.85, 0.93), (0.16, 0.17), (0.55, 0.68)):
    g = w[(w.omega >= lo) & (w.omega <= hi)].servo_rms_axis1_arcsec
    print(f'  {lo:.2f}-{hi:.2f} deg/s: {len(g):2d} passes, RMS {rnd(g.min(), 2)}-{rnd(g.max(), 2)}", median {rnd(g.median(), 2)}"')
print(f'Maximum RMS of the 29 passes (Section 7.2): axis 1 {rnd(R.servo_rms_axis1_arcsec.max(), 1)}", '
      f'axis 2 {rnd(R.servo_rms_axis2_arcsec.max(), 1)}"')
p13 = R[(R.test == 'on-sky-1') & (R['pass'] == 'P13')].iloc[0]
print(f'on-sky-1 P13 (Section 5.1): axis 1 RMS {rnd(p13.servo_rms_axis1_arcsec, 2)}", axis 2 RMS {rnd(p13.servo_rms_axis2_arcsec, 2)}"')
print('\nTable 13 (altitude >= 80 deg; RMS / max ["]):')
print(pd.DataFrame(zen).to_string(index=False))

ex = ix[ix.use != 'Table A1']
for r in ex.itertuples(index=False):
    a1, a2 = pass_rms(os.path.join(D, 'axis_logs', r.file))
    print(f'\n{r.use}: {r.test} {r[1]} servo RMS axis 1 {rnd(a1, 1)}", axis 2 {rnd(a2, 1)}"')
