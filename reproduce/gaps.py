"""Recording gaps in the axis logs (Sections 4.4, 5.1, 5.2; Table 9 note a).

A recording gap is an interval between consecutive axis-log samples, slews excluded (same pre-processing as
Table A1, aadd.logs.prep). Gaps longer than 1 s are listed separately and classified by the axis motion across
the gap: if the axis angle change across the gap matches continuous tracking over the gap duration, only the
records are missing; if it matches a single normal interval, the control software delayed the records and wrote
the backlog at once.

Output: results/gaps_by_pass.csv; prints the maximum interval per test (gaps > 1 s excluded) and the gaps > 1 s.
Usage: python reproduce/gaps.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep, LAT_SITE

D = os.path.join(ROOT, 'data', 'axis_logs')
ix = pd.read_csv(os.path.join(D, 'index.csv'))
ix = ix[ix.use == 'Table A1'].reset_index(drop=True)      # the 76 passes of Table A1
rec, big = [], []
for r in ix.itertuples(index=False):
    s, tt, V, h, A = prep(os.path.join(D, r.file), LAT_SITE)
    dt = np.diff(tt)
    ax = np.hypot(np.diff(s.AxisAngleMotPri.values), np.diff(s.AxisAngleMotSec.values))
    rate = np.median(ax / np.maximum(dt, 1e-3))          # typical combined axis rate of the pass
    for i in np.where(dt > 1.0)[0]:
        nb = np.r_[ax[max(i - 20, 0):i], ax[i + 1:i + 21]]
        big.append(dict(test=r.test, pass_=r[1], file=os.path.basename(r.file),
                        time=s.t[i].strftime('%H:%M:%S'), gap_s=round(float(dt[i]), 2), alt_deg=round(float(h[i]), 1),
                        change_vs_normal_interval=round(float(ax[i] / np.median(nb)), 1),
                        change_vs_continuous_tracking=round(float(ax[i] / (rate * dt[i])), 2)))
    rec.append(dict(test=r.test, pass_=r[1], file=os.path.basename(r.file), samples=len(tt),
                    median_interval_s=round(float(np.median(dt)), 3),
                    max_interval_s=round(float(dt[dt <= 1.0].max()), 2), gaps_over_1s=int((dt > 1.0).sum())))
out = pd.DataFrame(rec).rename(columns={'pass_': 'pass'})
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
out.to_csv(os.path.join(ROOT, 'results', 'gaps_by_pass.csv'), index=False)
print('Maximum recording interval per test (gaps > 1 s excluded):')
for t, g in out.groupby('test', sort=False):
    print(f'  {t:10s} {g.max_interval_s.max():.2f} s  ({len(g)} passes)')
print(f'  median interval, all passes: {np.median(out.median_interval_s):.3f} s')
print('\nGaps > 1 s:')
print(pd.DataFrame(big).rename(columns={'pass_': 'pass'}).to_string(index=False))
