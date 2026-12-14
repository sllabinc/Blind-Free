"""Commanded axis angles of virtual-tracking test 1 against Eq. (7) (Section 5.2, Table 9 note e).

In virtual-tracking 1 the command contains no pointing-model terms, so the commanded axis angles can be compared
with Eq. (7) directly.
  commanded RA/Dec (log) -> altitude/azimuth -> + Bennett (1982) refraction -> Eq. (7) theta1, theta2
  reconstructed commanded axis angle = motor angle + servo-following error
  recorded axis 1 = 180 deg - theta1 + offset
Offsets fixed at 180 deg and 0 deg; altitude >= 25 deg; RMS per pass.
Usage: python reproduce/kinematic_virtual1.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import read_axis_log, altaz, LAT_SITE
from aadd.util import rnd

D = os.path.join(ROOT, 'data', 'axis_logs')
ix = pd.read_csv(os.path.join(D, 'index.csv'))
ix = ix[(ix.test == 'virtual-1') & (ix.use == 'Table A1')]


def bennett(h):
    """Refraction [deg] for apparent altitude h [deg] (Bennett 1982)."""
    return 1 / np.tan(np.radians(h + 7.31 / (h + 4.4))) / 60


rows = []
for r in ix.itertuples(index=False):
    s = read_axis_log(os.path.join(D, r.file))
    h, A = altaz(s.HrAng.values, s.DecDegs.values, LAT_SITE)
    hd = np.degrees(h)
    out = {'pass': r[1]}
    for refr in (True, False):
        hr = np.radians(hd + (bennett(hd) if refr else 0))
        t2 = np.degrees(np.arcsin(np.cos(hr) * np.cos(A)))
        t1 = np.degrees(np.arctan2(np.cos(hr) * np.sin(A), np.sin(hr)))
        p = s.AxisAngleMotPri.values + s.ServoErrorASecsPri.values / 3600
        q = s.AxisAngleMotSec.values + s.ServoErrorASecsSec.values / 3600
        m = hd >= 25
        r1, r2 = (p - (180 - t1))[m], (q - t2)[m]
        k = '' if refr else '_no_refraction'
        out['rms_axis1' + k] = np.sqrt(np.mean(r1 ** 2)) * 3600
        out['rms_axis2' + k] = np.sqrt(np.mean(r2 ** 2)) * 3600
        if refr:
            out['offset_axis1_deg'] = 180 + np.median(r1); out['offset_axis2_deg'] = np.median(r2)
    rows.append(out)
R = pd.DataFrame(rows)
print(R.round(4).to_string(index=False))
print(f'\nSection 5.2: axis 1 {rnd(R.rms_axis1.min(), 1)}-{rnd(R.rms_axis1.max(), 1)}", '
      f'axis 2 {rnd(R.rms_axis2.min(), 1)}-{rnd(R.rms_axis2.max(), 1)}" (RMS, altitude >= 25 deg)')
nr = np.r_[R.rms_axis1_no_refraction, R.rms_axis2_no_refraction]
print(f'without refraction: up to {rnd(nr.max(), 0)}"')
print(f'offsets: axis 1 {R.offset_axis1_deg.mean():.4f} +/- {R.offset_axis1_deg.std(ddof=0):.4f} deg, '
      f'axis 2 {R.offset_axis2_deg.mean():.4f} +/- {R.offset_axis2_deg.std(ddof=0):.4f} deg')
