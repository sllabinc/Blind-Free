"""Figure 10: trail SNR (matched filter, 1 s) of the objects that crossed the field in the sidereal-tracking detection
test (Section 6.2). Filled = detected; open = not detected, plotted at max(SNR, null value) as an upper limit.
Circle payload, square rocket body, triangle debris; symbols at the same altitude are spread horizontally.
Output: figures/out/Fig10_d1_trail_snr.(png|pdf)
Usage: python figures/fig10_d1_trail_snr.py [repository root]
"""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
os.makedirs(os.path.join(ROOT, 'figures', 'out'), exist_ok=True)
D = pd.read_csv(os.path.join(ROOT, 'data', 'd1', 'fig_d1_snr_data.csv')); OUT = os.path.join(ROOT, 'figures', 'out', 'Fig10_d1_trail_snr.png')
D['val'] = np.where(D.det, D.snr, np.maximum(D.snr, D['null']))
ST = {'payload': ('o', '#1f77b4', -2.4, 'Satellite'), 'R/B': ('s', '#d62728', -0.3, 'Rocket body'), 'DEB': ('v', '0.4', 1.3, 'Debris')}
f, ax = plt.subplots(figsize=(5.0, 3.0)); done = set()
for (alt, typ), g in D.groupby(['alt', 'type'], sort=False):
    mk, c, x0, lab = ST[typ]; g = g.sort_values('val', ascending=False).reset_index(drop=True)
    for i, r in g.iterrows():
        x = alt + x0 + 0.27*(i % 6) + 0.1*(i // 6)
        key = (typ, bool(r.det)); l = None if key in done else lab + (' (detected)' if r.det else ' (not detected, upper limit)'); done.add(key)
        ax.scatter(x, r.val, marker=mk, s=22, facecolor=c if r.det else 'white', edgecolor=c if r.det else c, linewidth=0.9 if not r.det else 0.5, label=l, zorder=3)
ax.set_yscale('log'); ax.set_ylim(1, 2.5e4); ax.set_xlim(15, 46); ax.set_xticks([20, 30, 40])
ax.axhline(20, color='k', ls=':', lw=0.9); ax.axhline(7, color='k', ls='-.', lw=0.9)
ax.text(45.8, 21, 'SNR 20', ha='right', va='bottom', fontsize=7.5); ax.text(45.8, 7.4, 'SNR 7', ha='right', va='bottom', fontsize=7.5)
ax.set_xlabel('Altitude (°)'); ax.set_ylabel('Trail SNR (matched filter, 1 s)')
h, l = ax.get_legend_handles_labels(); order = sorted(range(len(l)), key=lambda k: ('Satellite' not in l[k], 'Rocket' not in l[k], 'not' in l[k]))
ax.legend([h[k] for k in order], [l[k] for k in order], fontsize=7, ncol=2, loc='upper left', frameon=False, handletextpad=0.2, columnspacing=0.8)
print('n', len(D), 'det', D.det.sum()); f.tight_layout(); f.savefig(OUT, dpi=600); f.savefig(OUT[:-4] + '.pdf'); print('->', OUT)
