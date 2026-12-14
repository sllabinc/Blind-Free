"""Servo-following error of the SLLAB 1.0 m RC fork-equatorial telescope during sidereal tracking (Section 7.2).

Input : data/reference_1m/LogTrackingInfo__2024_03_28_1M_stable_30min.csv (same eight columns as the axis logs)
Output: peak-to-valley and RMS per axis, record length.
Usage: python reproduce/servo_1m.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.util import rnd

o = pd.read_csv(os.path.join(ROOT, 'data', 'reference_1m', 'LogTrackingInfo__2024_03_28_1M_stable_30min.csv'))
t = pd.to_datetime(o.DateTime, format='%Y/%m/%d-%H:%M:%S:%f')
print(f'record: {t.iloc[0]} - {t.iloc[-1]} ({(t.iloc[-1] - t.iloc[0]).total_seconds() / 60:.1f} min, {len(o)} samples)')
for lab, c in (('axis 1 (RA)', 'ServoErrorASecsPri'), ('axis 2 (Dec)', 'ServoErrorASecsSec')):
    x = o[c].astype(float)
    print(f'{lab}: PV {rnd(x.max() - x.min(), 2)}", RMS {rnd(np.sqrt(np.mean(x ** 2)), 2)}"')
