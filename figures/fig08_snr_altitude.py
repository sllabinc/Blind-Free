"""Figure 8: SNR against altitude of three on-sky passes (a) as tracked and (b) converted to a sidereal-tracking trail,
SNR_trail = SNR sqrt(FWHM / (omega t + FWHM)) (Eq. 10), FWHM 5.5 arcsec, t = 1 s. Detected frames; x = SNR >= 1000.
Output: figures/out/Fig08_snr_altitude.(png|pdf)
Usage: python figures/fig08_snr_altitude.py [repository root]
"""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
os.makedirs(os.path.join(ROOT, 'figures', 'out'), exist_ok=True); OUT = os.path.join(ROOT, 'figures', 'out', 'Fig08_snr_altitude.png')
rd = lambda k: pd.read_csv(os.path.join(ROOT, 'data', 'images', f'image_positions_{k}.csv')).rename(
    columns={'alt_deg': 'alt', 'rate_deg_s': 'rate', 'time_kst': 'time'})
a, b = rd('on-sky-1'), rd('on-sky-2'); FAC = []
FWHM, TEXP, SAT = 5.5, 1.0, 1000.0
SEL = [(a, 'P13', 'COSMOS 2226', '#1f4e79', 'o'), (b, 'P04', 'GLOBALSTAR M082', '#c0392b', 's'), (a, 'P06', 'COSMOS 2012', '#1e8449', '^')]
fig, axs = plt.subplots(1, 2, figsize=(5.9, 3.3), sharex=True, sharey=True)
for df, p, lab, c, mk in SEL:
    g = df[(df['pass'] == p) & (df.status == 'detected')].copy(); g['time'] = pd.to_datetime(g.time); g = g.sort_values('time')
    g['snr_streak'] = g.snr*np.sqrt(FWHM/(g.rate*3600*TEXP + FWHM)); FAC.extend(np.sqrt(FWHM/(g.rate*3600*TEXP + FWHM)))
    t0 = g.loc[g.alt.idxmax(), 'time']
    for side, ls in (('rising', '-'), ('setting', '--')):
        h = g[(g.time <= t0) if side == 'rising' else (g.time >= t0)]
        if len(h) < 5: continue
        me = max(1, len(h)//6); kw = dict(color=c, lw=0.8, marker=mk, ms=3.2, mfc='white', mew=0.8, markevery=me)
        axs[0].plot(h.alt, h.snr, ls, label=f'{lab}, {side}', **kw)
        axs[1].plot(h.alt, h.snr_streak, ls, **kw)
        hs = h[h.snr >= SAT]
        axs[0].plot(hs.alt, hs.snr, 'x', color=c, ms=2.5, lw=0, mew=0.7); axs[1].plot(hs.alt, hs.snr_streak, 'x', color=c, ms=2.5, lw=0, mew=0.7)
for ax, t in zip(axs, ('(a) tracked', '(b) converted to sidereal tracking')):
    ax.set_yscale('log'); ax.set_ylim(0.8, 6000); ax.axvline(30, color='k', ls=':', lw=1); ax.set_xlim(5, 90); ax.grid(alpha=0.3, which='both')
    ax.axhline(7, color='gray', ls='-.', lw=1); ax.text(6, 7.8, 'SNR = 7', fontsize=7, color='0.35')
    ax.set_xlabel('Altitude (°)'); ax.set_title(t, fontsize=8, loc='left')
axs[0].plot([], [], 'kx', ms=3, label='SNR ≥ 1000 (possibly saturated)')
axs[0].set_ylabel('SNR (1 s exposure)')
fig.tight_layout(rect=(0, 0.16, 1, 1)); hh, ll = axs[0].get_legend_handles_labels(); fig.legend(hh, ll, loc='lower center', ncol=3, fontsize=7.5, frameon=False, handlelength=2.8, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0)); fig.savefig(OUT, dpi=600); fig.savefig(OUT.replace('.png', '.pdf')); print('->', OUT)
print('trail conversion factor sqrt(FWHM/(omega t + FWHM)): %.3f-%.3f' % (min(FAC), max(FAC)))
