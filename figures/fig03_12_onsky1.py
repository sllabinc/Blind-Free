"""Figure 3 (on-sky-1 P13, COSMOS 2226: altitude, offset from the frame centre, angular rates) and
Figure 12 (on-sky-1 Starlink passes: offset against target rate).

Inputs: data/images/image_positions_on-sky-1.csv, the axis log of on-sky-1 P13.
Axis rates: 0.1 s interpolation and 4.1 s linear fit (as in Table A1), first 4 s and last 1.5 s excluded.
Figure 12: proportional fit through the origin, offset = 60 tau omega (offset in arcmin, omega in deg/s).
Outputs: figures/out/Fig03_P13_timeseries.(png|pdf), figures/out/Fig12_starlink_offset_vs_rate.(png|pdf)
Usage: python figures/fig03_12_onsky1.py [repository root]
"""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep

OUT = os.path.join(ROOT, 'figures', 'out'); os.makedirs(OUT, exist_ok=True)
IX = pd.read_csv(os.path.join(ROOT, 'data', 'axis_logs', 'index.csv'))
LOG = os.path.join(ROOT, 'data', 'axis_logs', IX[(IX.test == 'on-sky-1') & (IX['pass'] == 'P13')].file.iloc[0])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 600, "lines.linewidth": 1.4})
C = {"before": "#2a78d6", "after": "#eb6834"}; SL = {"P07": "#1baf7a", "P08": "#eda100", "P09": "#e87ba4"}; INK2 = "#52514e"
D = pd.read_csv(os.path.join(ROOT, 'data', 'images', 'image_positions_on-sky-1.csv'))
D = D.rename(columns={'time_kst': 'time', 'alt_deg': 'alt', 'dx_arcmin': 'dx', 'dy_arcmin': 'dy', 'offset_arcmin': 'off', 'rate_deg_s': 'rate', 'satellite': 'name'})
D["time"] = pd.to_datetime(D.time); det = D[D.status.str.startswith("detected")]
def save(f, n): f.savefig(f"{OUT}/{n}.png", bbox_inches="tight"); f.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight"); plt.close(f); print("->", n)

# Figure 3
g = D[D["pass"] == "P13"].reset_index(drop=True); t0 = g.time.iloc[0]; tt = (g.time - t0).dt.total_seconds(); ok = g.status.str.startswith("detected"); tz = tt[g.alt.idxmax()]
s, tl, V, h, A = prep(LOG); tl0 = (s.t[0] - t0).total_seconds(); m = (tl > tl[0] + 4) & (tl < tl[-1] - 1.5)
tu = np.arange(tl[m][0], tl[m][-1], 0.1)
d1 = np.abs(savgol_filter(np.interp(tu, tl, s.AxisAngleMotPri.values), 41, 1, deriv=1, delta=0.1))
d2 = np.abs(savgol_filter(np.interp(tu, tl, s.AxisAngleMotSec.values), 41, 1, deriv=1, delta=0.1)); tu = tu + tl0
jz = int(np.argmax(h)); wz = g.rate[ok].iloc[np.argmin(np.abs(tt[ok].values - (tl[jz] + tl0)))]
print("P13: |th1| max %.3f, |th2| max %.3f, omega max %.3f, frames %d, detected %d, span %.0f s, max alt %.2f" % (d1.max(), d2.max(), g.rate[ok].max(), len(g), ok.sum(), tt.iloc[-1], g.alt.max()))
f, ax = plt.subplots(3, 1, figsize=(5.9, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3, 1.0]))
ax[0].plot(tt, g.alt, color="#0b0b0b", lw=1.3); ax[0].set_ylabel("Altitude (°)"); ax[0].set_ylim(0, 92)
ax[1].plot(tt[ok], g.dx[ok], color=C["before"], lw=0, marker="o", ms=2.4, label="Δx (axis 1 direction)"); ax[1].plot(tt[ok], g.dy[ok], color=C["after"], lw=0, marker="s", ms=2.4, label="Δy (axis 2 direction)")
ax[1].axhline(0, color=INK2, lw=0.8); ax[1].set_ylabel("Offset from\nframe center (′)"); ax[1].legend(frameon=False, ncol=2, loc="upper left")
ax[1].scatter(tt[~ok], np.zeros((~ok).sum()), marker="x", color="#0b0b0b", s=12, zorder=3); ax[1].text(tt[~ok].iloc[0] - 5, -0.35, "not detected (×)", fontsize=7.5, ha="right", va="top")
ax[2].plot(tt[ok], g.rate[ok], color="#0b0b0b", lw=1.2, label="target ω"); ax[2].plot(tu, d1, color="#1baf7a", lw=1.2, label="|θ̇₁| axis 1"); ax[2].plot(tu, d2, color="#8a5cd1", lw=1.2, ls=(0, (4, 2)), label="|θ̇₂| axis 2")
ax[2].set_ylabel("Angular rate\n(°/s)"); ax[2].set_ylim(0, 0.40); ax[2].legend(frameon=False, ncol=3, loc="upper left")
ax[2].text(tt.iloc[-1], 0.30, "same path on Alt-Az:\nazimuth axis 36.5 °/s at zenith", fontsize=7.5, color=INK2, va="top", ha="right")
ax[2].set_xlabel("Time since first frame (s)  (COSMOS 2226, %s KST)" % t0.strftime('%H:%M:%S'))
for a, lab in zip(ax, "abc"): a.axvline(tz, color=INK2, lw=0.8, ls=":"); a.text(-0.125, 1.0, f"({lab})", transform=a.transAxes, fontsize=9, va="top")
ax[0].text(tz + 40, 88, "max alt %.1f°" % g.alt.max(), fontsize=7.5, color=INK2, va="top")
save(f, "Fig03_P13_timeseries")

# Figure 12
f, ax = plt.subplots(figsize=(3.4, 2.7)); xx = np.linspace(0, 1, 50)
for P in ["P07", "P08", "P09"]:
    q = det[det["pass"] == P]; tau = np.sum(q.off * q.rate) / np.sum(q.rate ** 2) / 60; print(P, len(q), "tau %.3f s" % tau)
    ax.scatter(q.rate, q.off, s=10, color=SL[P], marker={"P07": "o", "P08": "s", "P09": "^"}[P], label=f"{P} {q.name.iloc[0]}  " + (f"τ = {tau:.2f} s" if P != "P09" else "not ∝ ω"), zorder=3)
    if P != "P09": ax.plot(xx, tau * 60 * xx, color=SL[P], lw=0.9, ls="-" if P == "P08" else (0, (4, 2)))
ax.set_xlim(0, 1); ax.set_ylim(0, 45); ax.set_xlabel("Target angular rate ω (°/s)"); ax.set_ylabel("Offset from frame center (′)")
ax.legend(frameon=False, fontsize=6.8, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
save(f, "Fig12_starlink_offset_vs_rate")
# Section 7.3: rate-proportional component of the non-Starlink passes (linear fit with intercept, offset = c + 60 tau omega)
for P in ["P05", "P06", "P10", "P11", "P12", "P13"]:
    q = det[det["pass"] == P]; c = np.linalg.lstsq(np.c_[np.ones(len(q)), q.rate.values * 60], q.off.values, rcond=None)[0]
    print(P, "tau %.3f s (intercept %.2f')" % (c[1], c[0]))
