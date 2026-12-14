"""Section 6 values from the archived catalogue results (data/ch6), no TLEs needed.

The archived files are the outputs of code/ch6/leo_pass_stats.py, leo_pass_metrics.py and leo_detect_zenith.py
run on the Space-Track TLEs of 2026-11-23 (see the main README). This script prints
  Table 10 and the Section 6.2 values (acquisition-altitude scenario),
  Table 11 and the Section 6.4 values (scheduled tracking),
  the Section 6.1 pass statistics.
Rounding is decimal half-up, as in the paper.
Usage: python reproduce/ch6.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.util import rnd

C = os.path.join(ROOT, 'data', 'ch6'); TAG = 'lat+37.32_2026-11-23_3d'
LIMS = (5, 10, 20, 50)
Z = pd.read_csv(os.path.join(C, f'metrics_detect_zenith_{TAG}.csv'))
Z['acq_alt'] = 90 - Z.fov_radius
print('Table 10: acquisition altitude, acquired passes, Alt-Az / Equatorial (5/10/20/50 deg/s), AADD')
for el in (30, 45, 60, 70, 80, 85):
    g = Z[(Z.set == 'all') & (Z.acq_alt == el)].set_index('mount')
    f = lambda m: ' / '.join(rnd(g.loc[m, f'pct_lost_{L}'], 1) for L in LIMS)
    aadd = max(g.loc['AADD', f'pct_lost_{L}'] for L in LIMS)
    print(f'  {el} deg | {int(g.N_detected.iloc[0]):,} | {f("Alt-Az")} | {f("Equatorial")} | {rnd(aadd, 0)}')
for sn in ('all', 'excl. Starlink'):
    g = Z[Z.set == sn]
    v = lambda m, el: rnd(g[(g.mount == m) & (g.acq_alt == el)].pct_lost_5.iloc[0], 1)
    print(f'Section 6.2 ({sn}, 5 deg/s): Alt-Az 30 deg {v("Alt-Az", 30)} %, 80 deg {v("Alt-Az", 80)} %, 85 deg {v("Alt-Az", 85)} %; '
          f'Equatorial 30 deg {v("Equatorial", 30)} %, 45-85 deg {", ".join(v("Equatorial", e) for e in (45, 60, 70, 80, 85))} %, 80 deg {v("Equatorial", 80)} %')
print(f'Section 6.2: AADD maximum axis-1 rate after acquisition at >= 30 deg: '
      f'{rnd(Z[(Z.set == "all") & (Z.mount == "AADD")].max_rate.max(), 2)} deg/s')

M = pd.read_csv(os.path.join(C, f'metrics_pass_{TAG}.csv'))
O = pd.read_csv(os.path.join(C, f'metrics_B_object_{TAG}.csv'))
def q(df, sset, mount, col, nd):
    g = df[(df.set == sset) & (df['mount'] == mount)].sort_values('limit')
    return ' / '.join(rnd(v, nd) for v in g[col])
print('\nTable 11 (Alt-Az | Equatorial | AADD):')
for lab, df, col, nd, sset in (('Interrupted passes (%)', M, 'pct_pass', 1, 'all'),
                               ('Objects interrupted at least once in 3 days (%)', O, 'pct_obj_any_blocked', 1, 'all'),
                               ('Median interruption time (s)', M, 'outage_med_s', 1, 'all'),
                               ('Median link loss of interrupted passes (%)', M, 'link_loss_per_blocked_pass_med_pct', 1, 'all'),
                               ('Total link loss (%)', M, 'link_loss_aggregate_pct', 2, 'all'),
                               ('Interrupted passes, excl. Starlink (%)', M, 'pct_pass', 1, 'excl. Starlink')):
    print(f'  {lab}: {q(df, sset, "Alt-Az", col, nd)} | {q(df, sset, "Equatorial", col, nd)} | {q(df, sset, "AADD", col, 0)}')
print(f'Section 6.4: objects with all passes interrupted (5 deg/s): Alt-Az '
      f'{rnd(O[(O.set == "all") & (O.mount == "Alt-Az") & (O.limit == 5)].pct_obj_all_blocked.iloc[0], 3)} %, Equatorial '
      f'{rnd(O[(O.set == "all") & (O.mount == "Equatorial") & (O.limit == 5)].pct_obj_all_blocked.iloc[0], 3)} %')

P = pd.read_csv(os.path.join(C, f'passes_{TAG}.csv.gz'))
print(f'\nSection 6.1: {len(P):,} passes of {P.obj.nunique():,} objects; Starlink {rnd(100 * P.starlink.mean(), 1)} % of passes')
j = P.t1max_15.idxmax()
print(f'Section 6.1: AADD maximum axis-1 rate {rnd(P.t1max_15.max(), 2)} deg/s (mean orbital altitude {rnd(P.hmean[j], 0)} km, '
      f'maximum altitude {rnd(P.elmax[j], 1)} deg, Starlink {bool(P.starlink[j])})')
blk = P.out_az_5 > 0
for a, b in ((0, 70), (80, 85), (85, 88), (88, 90.01)):
    g = P[(P.elmax >= a) & (P.elmax < b)]; k = (g.out_az_5 > 0)
    print(f'Section 6.4: Alt-Az 5 deg/s, maximum altitude {a}-{b:g} deg: {int(k.sum())} of {len(g):,} interrupted ({100 * k.mean():.3f} %)')
g = P[(P.elmax >= 30) & (P.elmax < 45)]
print(f'Section 6.4: Equatorial 5 deg/s, maximum altitude 30-45 deg: {rnd(100 * (g.out_ha_5 > 0).mean(), 1)} %')
ob = P[blk].obj.unique(); top = P.loc[P.groupby('obj').elmax.idxmax()].set_index('obj')
print(f'Section 6.4: objects with an interrupted pass {len(ob):,}; of these, objects whose highest pass is interrupted '
      f'{int((top.loc[ob].out_az_5 > 0).sum()):,}')
