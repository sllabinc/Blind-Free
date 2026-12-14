"""Figure 6: virtual-2 P15 (STARLINK-2435), the pass closest to the zenith in virtual tests 1-3 (0.07 deg):
(a) altitude, (b) axis angles (encoder record with the sign of Eq. (7), theta1 = 180 deg - axis-1 record), (c) target
rate and axis rates (0.1 s interpolation, 4.1 s linear fit, first 4 s and last 1.5 s excluded).
Output: figures/out/Fig06_zenith_pass.(png|pdf)
Usage: python figures/fig06_zenith_pass.py [repository root]
"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep
OUT = os.path.join(ROOT, 'figures', 'out'); os.makedirs(OUT, exist_ok=True)
IX = pd.read_csv(os.path.join(ROOT, 'data', 'axis_logs', 'index.csv'))
LOG = os.path.join(ROOT, 'data', 'axis_logs', IX[(IX.test == 'virtual-2') & (IX['pass'] == 'P15')].file.iloc[0])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "savefig.dpi": 600,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#E4E2DC", "grid.linewidth": 0.6, "axes.edgecolor": "#444444",
                     "xtick.color": "#444444", "ytick.color": "#444444"})
C1, C2 = "#1FA97A", "#8A5BD1"          # axis 1 green, axis 2 purple (as in Figure 3c)
s, tt, V, h, A = prep(LOG); t = tt-tt[0]
p = 180.0 - s.AxisAngleMotPri.values       # theta1 with the sign of Eq. (7) (0 at the zenith, east positive)
q = s.AxisAngleMotSec.values               # theta2, north positive
m = (t > 4) & (t < t[-1]-1.5); tu = np.arange(t[m][0], t[m][-1], 0.1)
d = lambda x: savgol_filter(np.interp(tu, t, x), 41, 1, deriv=1, delta=0.1)
d1, d2 = d(p), d(q); w = np.degrees(np.sqrt(sum(d(V[:, i])**2 for i in range(3))))
j = int(np.argmax(h)); k = int(np.argmin(abs(tu-t[j]))); zmin = 90-h[j]; az_eq = w[k]/np.radians(zmin)
print('zmin %.3f | at closest: th1 %.2f th2 %.2f deg, rate1 %.3f rate2 %.3f w %.3f | max |rate1| %.3f |rate2| %.3f w %.3f | Alt-Az eq %.0f deg/s'
      % (zmin, p[j], q[j], d1[k], d2[k], w[k], abs(d1).max(), abs(d2).max(), w.max(), az_eq))
print('theta1 range %.1f .. %.1f, theta2 range %.1f .. %.1f, start %s' % (p.min(), p.max(), q.min(), q.max(), s.t[0].strftime('%H:%M:%S')))
f, ax = plt.subplots(3, 1, figsize=(5.4, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1]))
ax[0].plot(t, h, 'k', lw=1.3); ax[0].set_ylabel('Altitude (°)'); ax[0].set_ylim(0, 95)
ax[0].text(t[j]+38, 70, 'closest approach to zenith\n(z = %.2f°)' % zmin, fontsize=7.5, va='center', color='#444444')
ax[1].axhline(0, color='#444444', lw=0.6)
ax[1].plot(t, p, color=C1, lw=1.3, label='θ₁ axis 1'); ax[1].plot(t, q, color=C2, lw=1.3, ls=(0, (4, 2)), label='θ₂ axis 2')
ax[1].set_ylabel('Axis angle (°)'); ax[1].set_ylim(-95, 95); ax[1].set_yticks([-90, -45, 0, 45, 90])
ax[1].legend(frameon=False, fontsize=7.5, loc='upper left', ncol=2)
ax[2].plot(tu, w, 'k', lw=1.3, label='target ω'); ax[2].plot(tu, abs(d1), color=C1, lw=1.3, label='|θ̇₁| axis 1'); ax[2].plot(tu, abs(d2), color=C2, lw=1.3, ls=(0, (4, 2)), label='|θ̇₂| axis 2')
ax[2].set_ylabel('Angular rate (°/s)'); ax[2].set_ylim(0, 1.15); ax[2].legend(frameon=False, fontsize=7.5, loc='upper left', ncol=3)
ax[2].text(0.99, 0.60, 'same path on Alt-Az:\nazimuth axis about %d °/s at zenith' % (round(az_eq/10)*10), transform=ax[2].transAxes, ha='right', va='center', fontsize=7.5, color='#444444')
ax[2].set_xlabel('Time since start of track (s)  (STARLINK-2435, %s KST)' % s.t[0].strftime('%H:%M:%S'))
for a, lab in zip(ax, 'abc'):
    a.axvline(t[j], color='#444444', lw=0.8, ls=':'); a.text(-0.135, 0.98, '(%s)' % lab, transform=a.transAxes, fontsize=9, va='top')
f.tight_layout(); f.savefig(f'{OUT}/Fig06_zenith_pass.png'); f.savefig(f'{OUT}/Fig06_zenith_pass.pdf'); plt.close(f); print('-> Fig06_zenith_pass')
