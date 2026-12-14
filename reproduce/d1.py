"""Sidereal-tracking detection test (Section 6.2, Figure 10).

Input : data/d1/fig_d1_snr_data.csv - one row per object that crossed within 28.7' of the field centre during an
        exposure: field altitude, name, type (payload, R/B, DEB), trail SNR (matched filter, 1 s; detected trail or
        forced measurement at the predicted position), null value (maximum of the same measurement elsewhere in the
        frame) and the detection flag (SNR >= 25 and above the null value).
Usage: python reproduce/d1.py [repository root]
"""
import os, sys
import pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.util import rnd

D = pd.read_csv(os.path.join(ROOT, 'data', 'd1', 'fig_d1_snr_data.csv'))
p = D[D.type == 'payload']
print(f'Payloads: {int(p.det.sum())} of {len(p)} detected; by altitude: ' +
      ', '.join(f'{a} deg {int(g.det.sum())}/{len(g)}' for a, g in p.groupby('alt')))
for n in ('GEESAT 6-03', 'COSMOS 1782'):
    print(f'  {n}: SNR {rnd(D[D.name == n].snr.iloc[0], 0)}')
s = p[(p.alt == 30) & p.name.str.startswith('STARLINK') & p.det]
print(f'  Starlink at 30 deg: {len(s)} detected, SNR {rnd(s.snr.min(), 0)}-{rnd(s.snr.max(), 0)}')
d = p[p.det]
for a, g in d.groupby('alt'):
    print(f'  detected payloads at {a} deg: SNR {rnd(g.snr.min(), 0)}-{rnd(g.snr.max(), 0)} (ratio {g.snr.max() / g.snr.min():.0f})')
r = D[D.type == 'R/B']
print(f'Rocket bodies: {int(r.det.sum())} of {len(r)} detected, SNR {rnd(r[r.det].snr.min(), 0)}-{rnd(r[r.det].snr.max(), 0)}')
b = D[D.type == 'DEB']
print(f'Debris: {int(b.det.sum())} of {len(b)} detected; maximum SNR {rnd(b.snr.max(), 1)}')
