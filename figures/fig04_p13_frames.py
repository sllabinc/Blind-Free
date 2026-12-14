"""Figure 4: eight frames of on-sky-1 P13 (COSMOS 2226), central 43.0' x 28.7' of the 86.0' x 57.3' field
(1.078"/pixel, 2x2 binning, 4784 x 3190 pixels, 1 s exposures). Display: 4 x 4 max-binning, arcsinh stretch.
Blue ticks at the edges mark the frame centre; circles mark the measured satellite position (image_positions_on-sky-1.csv).
Inputs: data/images/fits/on-sky-1_P13/*.fit, data/images/image_positions_on-sky-1.csv
Output: figures/out/Fig04_P13_frames.png
Usage: python figures/fig04_p13_frames.py [repository root]
"""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OD = os.path.join(ROOT, 'figures', 'out'); os.makedirs(OD, exist_ok=True)
FD = os.path.join(ROOT, 'data', 'images', 'fits', 'on-sky-1_P13')
SCALE = 1.078                      # arcsec / pixel
NX, NY = 4784, 3190; CX, CY = (NX - 1) / 2, (NY - 1) / 2
K = 2                              # crop = 1/K of the field in each axis
BIN = 4                            # display binning
FILES = ['-0777', '-0819', '-0835', '-0840', '-0845', '-0873', '-0923', '-0967']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
D = pd.read_csv(os.path.join(ROOT, 'data', 'images', 'image_positions_on-sky-1.csv'))
g = D[D['pass'] == 'P13'].set_index('file')
am = lambda px: px * SCALE / 60.0                       # pixel -> arcmin
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.35))
W, H = am(NX) / 2 / K, am(NY) / 2 / K
hx, hy = int(round(NX / 2 / K)), int(round(NY / 2 / K))
for ax, n in zip(axs.flat, FILES):
    fn = f'Autosave Image {n}.fit'
    a = fits.getdata(os.path.join(FD, fn)).astype(np.float32)
    a = a[int(CY) - hy:int(CY) + hy, int(CX) - hx:int(CX) + hx]
    ny, nx = (a.shape[0] // BIN) * BIN, (a.shape[1] // BIN) * BIN
    c = a[:ny, :nx].reshape(ny // BIN, BIN, nx // BIN, BIN).max((1, 3))      # max-binning keeps the point-like satellite visible
    bg = np.median(c); s = 1.4826 * np.median(np.abs(c - bg))
    im = np.arcsinh(np.clip((c - bg) / s, 0, None) / 3)
    ax.imshow(im, cmap='gray_r', origin='lower', extent=[-W, W, -H, H], interpolation='bilinear', vmin=1.2, vmax=np.arcsinh(60 / 3))
    for (x0, y0, x1, y1) in ((-W, 0, -W + 6 / K, 0), (W - 6 / K, 0, W, 0), (0, -H, 0, -H + 6 / K), (0, H - 6 / K, 0, H)):
        ax.plot([x0, x1], [y0, y1], color='#2a78d6', lw=0.9)
    r = g.loc[fn]; x, y = am(r.x_px - CX), am(r.y_px - CY)
    ax.add_patch(plt.Circle((x, y), 3.2 / K, fill=False, color='#eb6834', lw=0.9))
    ax.set_xlim(-W, W); ax.set_ylim(-H, H); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'{r.time_kst[11:19]}  alt {r.alt_deg:.1f}°  az {r.az_deg:.0f}°', fontsize=6.5, pad=2)
    ax.text(-W + 1.5 / K, -H + 1.5 / K, f'offset {r.offset_arcmin:.2f}′', fontsize=6.5, va='bottom', bbox=dict(fc='white', ec='none', pad=0.8, alpha=0.85))
    print(fn, r.time_kst[11:19], 'alt %.2f offset %.3f′' % (r.alt_deg, r.offset_arcmin))
ax = axs.flat[-1]                                       # 10' scale bar on the last panel
SB = 10; m = 2 / K
ax.plot([W - SB - m, W - m], [-H + 3 / K, -H + 3 / K], color='k', lw=1.2); ax.text(W - SB / 2 - m, -H + 4 / K, "%d′" % SB, ha='center', va='bottom', fontsize=6.5)
fig.tight_layout(pad=0.3, w_pad=0.25, h_pad=0.5)
out = os.path.join(OD, 'Fig04_P13_frames.png'); fig.savefig(out, dpi=300, bbox_inches='tight'); print('->', out)
