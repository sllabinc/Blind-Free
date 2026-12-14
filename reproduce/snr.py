"""SNR by altitude and trail-equivalent SNR (Section 6.2, Eq. 10, Figure 8).

SNR_trail = SNR * sqrt(FWHM / (omega t + FWHM)), FWHM 5.5 arcsec, t = 1 s, omega = per-frame target rate.
Detected frames; medians per altitude bin.
COSMOS 2226 frames above about 50 deg (rising) and 64 deg (setting) are saturated (Section 6.2); the 30-40 and
15-20 deg bins used here are below that.
Usage: python reproduce/snr.py [repository root]
"""
import os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.util import rnd

I = os.path.join(ROOT, 'data', 'images')
FWHM, T_EXP = 5.5, 1.0
for test, p, label in (('on-sky-1', 'P13', 'COSMOS 2226'), ('on-sky-2', 'P04', 'GLOBALSTAR M082'), ('on-sky-1', 'P06', 'COSMOS 2012')):
    g = pd.read_csv(os.path.join(I, f'image_positions_{test}.csv'))
    g = g[(g['pass'] == p) & (g.status == 'detected')].copy()
    g['trail'] = g.snr * np.sqrt(FWHM / (g.rate_deg_s * 3600 * T_EXP + FWHM))
    out = []
    for lo, hi in ((30, 40), (15, 20), (80, 91)):
        h = g[(g.alt_deg >= lo) & (g.alt_deg < hi)]
        out.append(f'{lo}-{hi} deg: n {len(h)}, SNR {rnd(h.snr.median(), 0)}, trail {rnd(h.trail.median(), 1)}' if len(h) else f'{lo}-{hi} deg: none')
    print(f'{label} ({test} {p}): ' + ' | '.join(out))
