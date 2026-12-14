"""Figure 9: examples of the sidereal-tracking detection test (1 s exposures, binning 4): (a) 20 deg GEESAT 6-03,
(b) 20 deg COSMOS 1782, (c) 30 deg STARLINK-32764, (d) 40 deg STARLINK-36611, (e) 30 deg CZ-8A R/B, (f) 30 deg SL-8 R/B.
Cut-outs of 560 x 560 pixels centred on the trail (trails.csv; GEESAT 6-03, which was found only by the forced
measurement, at its predicted position). Background-subtracted, noise-normalised, arcsinh stretch. Plate scale 2.103"/pixel.
Panel SNRs as in data/d1/fig_d1_snr_data.csv (Section 6.2).
Inputs: data/d1/fits/*.fit, data/d1/trails.csv; background model from code/d1/trail_scan.py
Output: figures/out/Fig09_d1_examples.(png|pdf)
Usage: python figures/fig09_d1_examples.py [repository root]
"""
import sys, os, numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'code', 'd1')); import trail_scan as TS
from astropy.io import fits
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
FITS = os.path.join(ROOT, 'data', 'd1', 'fits'); OUT = os.path.join(ROOT, 'figures', 'out', 'Fig09_d1_examples.png')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
SCALE = 2.103
T = pd.read_csv(os.path.join(ROOT, 'data', 'd1', 'trails.csv'), encoding='utf-8-sig')
pan = [('D1_20261126_KST191634_Alt20_Az330_PAY.fit', '(a) 20°  GEESAT 6-03  SNR 36'),
       ('D1_20261126_KST191441_Alt20_Az330_PAY.fit', '(b) 20°  COSMOS 1782  SNR 826'),
       ('D1_20261126_KST185940_Alt30_Az330_PAY.fit', '(c) 30°  STARLINK-32764  SNR 275'),
       ('D1_20261126_KST190212_Alt40_Az330_PAY.fit', '(d) 40°  STARLINK-36611  SNR 514'),
       ('D1_20261126_KST185507_Alt30_Az330_RB.fit', '(e) 30°  CZ-8A R/B  SNR 957'),
       ('D1_20261126_KST192823_Alt30_Az330_RB.fit', '(f) 30°  SL-8 R/B  SNR 42')]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
for ax, (f, ttl) in zip(axs.ravel(), pan):
    img = fits.getdata(os.path.join(FITS, f)).astype(float)
    bg, sg = TS.bg_and_noise(img.astype(np.float32)); s = (img - bg) / sg
    t = T[T.file == f]
    if len(t):
        r = t.iloc[0]; cx = (r.x_start + r.x_end) / 2; cy = (r.y_start + r.y_end) / 2
    else:   # GEESAT 6-03: forced-measurement position
        cx, cy = 1420, 470
    h = 280
    x0 = int(max(0, min(img.shape[1] - 2 * h, cx - h))); y0 = int(max(0, min(img.shape[0] - 2 * h, cy - h)))
    c = s[y0:y0 + 2 * h, x0:x0 + 2 * h]
    ax.imshow(np.arcsinh(np.clip(c, -3, 400) / 1.5), cmap='gray_r', vmin=-0.5, vmax=np.arcsinh(20 / 1.5), origin='upper')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=8, loc='left', pad=2)
    L = 5 * 60 / SCALE; ax.plot([20, 20 + L], [2 * h - 25] * 2, 'k-', lw=1.5); ax.text(20 + L / 2, 2 * h - 35, "5'", ha='center', fontsize=7)
plt.tight_layout(h_pad=2.2); plt.savefig(OUT, dpi=300); plt.savefig(OUT.replace('.png', '.pdf'))
print('->', OUT)
