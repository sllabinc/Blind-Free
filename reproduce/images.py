"""Satellite positions in the on-sky images (Sections 5.1 and 7.3, Tables 7, 9 and 12).

Input : data/images/image_positions_on-sky-{1,2,3}.csv (analysed passes only)
Output: printed values
  - measured / detected images per test (Table 7, Table 9 note b, Section 5.1);
  - maximum offsets (Section 5.1, 7.3);
  - offset by altitude for on-sky-1 P10-P13 (Table 12) and on-sky-3 (Section 7.3);
  - on-sky-1 P13: images, duration, largest gap between images, lowest altitude of a detection (Section 5.1).
Usage: python reproduce/images.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.util import rnd

I = os.path.join(ROOT, 'data', 'images')
T = {k: pd.read_csv(os.path.join(I, f'image_positions_{k}.csv')) for k in ('on-sky-1', 'on-sky-2', 'on-sky-3')}
for g in T.values():
    g['det'] = g.status.str.startswith('detected')
    g['t'] = pd.to_datetime(g.time_kst)

n_all = k_all = 0
print('Measured / detected images and maximum offset of detected images:')
for name, g in T.items():
    n, k = len(g), int(g.det.sum()); n_all += n; k_all += k
    h = g[g.det]; i = h.offset_arcmin.idxmax()
    print(f'  {name}: {k} / {n}; max offset {rnd(h.offset_arcmin.max(), 1)}\' ({h.loc[i, "pass"]}, '
          f'dx {rnd(h.loc[i, "dx_arcmin"], 1)}\', dy {rnd(h.loc[i, "dy_arcmin"], 1)}\'); '
          f'max |dx| {rnd(h.dx_arcmin.abs().max(), 1)}\', max |dy| {rnd(h.dy_arcmin.abs().max(), 1)}\'')
print(f'  total: {k_all:,} / {n_all:,} ({rnd(100 * k_all / n_all, 1)} %), not detected {n_all - k_all}')

# Table 12: on-sky-1, non-Starlink passes after the Sync (P10-P13), detected images
g = T['on-sky-1']; g = g[g['pass'].isin(['P10', 'P11', 'P12', 'P13']) & g.det]
print('\nTable 12 (on-sky-1 P10-P13): altitude bin, n, median, max [arcmin]')
for a, b, lab in ((0, 15, '< 15'), (15, 25, '15-25'), (25, 45, '25-45'), (45, 65, '45-65'), (65, 80, '65-80'),
                  (80, 86, '80-86'), (86, 90.1, '86-90')):
    x = g[(g.alt_deg >= a) & (g.alt_deg < b)].offset_arcmin
    print(f'  {lab:6s} {len(x):3d} {rnd(x.median(), 2)} {rnd(x.max(), 2)}')
print(f'  all: median {rnd(g.offset_arcmin.median(), 2)}\', max {rnd(g.offset_arcmin.max(), 2)}\'')

c = T['on-sky-3']; c = c[c.det]
st = c.satellite.str.upper().str.startswith('STARLINK')
print(f'\nSection 7.3, on-sky-3: max offset, 5 non-Starlink passes {rnd(c[~st].offset_arcmin.max(), 2)}\', '
      f'Starlink pass {rnd(c[st].offset_arcmin.max(), 2)}\'')

p = T['on-sky-1']; p = p[p['pass'] == 'P13'].sort_values('t')
dt = p.t.diff().dt.total_seconds()
print(f'\nSection 5.1, on-sky-1 P13: {len(p)} images over {rnd((p.t.iloc[-1] - p.t.iloc[0]).total_seconds(), 0)} s, '
      f'largest gap between images {rnd(dt.max(), 1)} s, lowest detected altitude {rnd(p[p.det].alt_deg.iloc[-1], 1)} deg')
q = T['on-sky-1']; q = q[(q['pass'] == 'P10') & q.det].sort_values('t')
print(f'Section 5.1, on-sky-1 P10: lowest detected altitude at the end {rnd(q.alt_deg.iloc[-1], 1)} deg')

F = ['Autosave Image %s.fit' % n for n in ('-0777', '-0819', '-0835', '-0840', '-0845', '-0873', '-0923', '-0967')]
f4 = T['on-sky-1']; f4 = f4[(f4['pass'] == 'P13') & f4.file.isin(F)]
print(f'Figure 4 (on-sky-1 P13, 8 frames): offset {rnd(f4.offset_arcmin.min(), 2)}-{rnd(f4.offset_arcmin.max(), 2)}\', '
      f'altitudes {", ".join(rnd(x, 1) for x in f4.alt_deg)} deg')
