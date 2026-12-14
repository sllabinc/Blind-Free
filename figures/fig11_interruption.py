"""Figure 11: fraction of acquired passes whose tracking is interrupted after acquisition, against the acquisition
altitude (Section 6.2, Table 10), for Alt-Az, equatorial and AADD mounts and axis-rate limits 5 (thick), 10, 20, 50 deg/s.
Input: data/ch6/metrics_detect_zenith_lat+37.32_2026-11-23_3d.csv
Output: figures/out/Fig11_interruption_by_acquisition.(png|pdf)
Usage: python figures/fig11_interruption.py [repository root]
"""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
os.makedirs(os.path.join(ROOT, 'figures', 'out'), exist_ok=True)
S = pd.read_csv(os.path.join(ROOT, 'data', 'ch6', 'metrics_detect_zenith_lat+37.32_2026-11-23_3d.csv')); S['det_el'] = 90 - S.fov_radius
col = {'Alt-Az': '#c0392b', 'Equatorial': '#1f618d', 'AADD': '#1e8449'}; mkr = {'Alt-Az': 'o', 'Equatorial': 's', 'AADD': '^'}
STY = ((5, '-', 2.2), (10, '-.', 0.9), (20, '--', 0.9), (50, ':', 0.9))
fig, ax = plt.subplots(figsize=(5.9, 3.8)); g = S[S.set == 'all'].sort_values('det_el')
for m in col:
    h = g[g.mount == m]
    for L, ls, lw in STY:
        ax.plot(h.det_el, h[f'pct_lost_{L}'], ls, lw=lw, marker=mkr[m], ms=4.2 if L == 5 else 2.8, color=col[m], zorder=3 if L == 5 else 2)
ax.set_xlabel('Acquisition altitude (°)'); ax.set_ylabel('Interrupted passes (%)')
ax.set_xticks([30, 45, 60, 70, 80, 85]); ax.set_ylim(-2, 100); ax.grid(alpha=0.3)
l1 = ax.legend(handles=[Line2D([], [], color=c, lw=2.2, marker=mkr[m], ms=4.2, label=m) for m, c in col.items()], fontsize=8, loc='upper left', title='Mount', title_fontsize=8)
ax.add_artist(l1)
ax.legend(handles=[Line2D([], [], color='0.25', ls=ls, lw=lw, label=('%d°/s (precision tracking)' % L) if L == 5 else '%d°/s' % L) for L, ls, lw in STY],
          fontsize=8, loc='upper left', bbox_to_anchor=(0.22, 1.0), title='Axis-rate criterion', title_fontsize=8)
fig.tight_layout(); out = os.path.join(ROOT, 'figures', 'out', 'Fig11_interruption_by_acquisition.png'); fig.savefig(out, dpi=600); fig.savefig(out[:-4] + '.pdf'); print('->', out)
print(g.pivot_table(index='det_el', columns='mount', values='pct_lost_5').round(1).sort_index().to_string())
