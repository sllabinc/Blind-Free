"""Figures 2, 5 and 7: all-sky tracks of the on-sky passes, of the virtual-tracking runs at the site latitude, and of
the virtual-latitude comparison (Section 5).

Track colour and line style = which singularity of the conventional mounts the pass challenges (exclusive, in order):
  orange solid      Alt-Az equivalent azimuth rate omega(zmin)/zmin > 5 deg/s
  green dash-dot    crosses the lower meridian (HA 12 h) or equatorial equivalent rate omega(pmin)/pmin > 5 deg/s
  blue dashed       crosses the north meridian (azimuth limit of an Alt-Az mount without cable wrap)
  grey dotted       other
Shaded circles: no-tracking zones of Alt-Az (10 deg) and equatorial (6.4 deg) mounts for a 500 km satellite at 5 deg/s.
Stars: PCA (axis-2 reversal, aadd.rates.reversals, whole recorded interval). Red diamonds: AADD singularities.
Tracks are drawn without the first 4 s and last 1.5 s (tracking settling), as in Table A1.
Outputs: figures/out/Fig02_sky_on-sky.(png|pdf), Fig05_sky_virtual_site.(png|pdf), Fig07_sky_virtual_latitude.(png|pdf),
         figures/out/sky_categories.csv
Usage: python figures/fig02_05_07_skypaths.py [repository root]
"""
import sys, os
import numpy as np, pandas as pd, matplotlib
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep, LAT_SITE
from aadd.rates import deriv, kinematic_axes, reversals

LAT_REAL = LAT_SITE
RATE_LIM = 5.0                                        # precision-tracking criterion [deg/s]
ZEN_R = 10.0                                          # Alt-Az no-tracking radius at 5 deg/s, 500 km (Table 3: 9.9 deg)
POLE_R = 6.4                                          # equatorial no-tracking radius at 5 deg/s, 500 km, pole at 37.3 deg
AZ0 = {'inst1': 3.52, 'inst2': 1.24, 'A123': 3.5}     # azimuth of axis 1 (AADD singularities)
IX = pd.read_csv(os.path.join(ROOT, 'data', 'axis_logs', 'index.csv')); IX = IX[IX.use == 'Table A1']
A1T = pd.read_csv(os.path.join(ROOT, 'data', 'tables', 'TableA1_per_pass_results.csv'), dtype=str)


def logfile(test, pas):
    return os.path.join(ROOT, 'data', 'axis_logs', IX[(IX.test == test) & (IX['pass'] == pas)].file.iloc[0])


def load(test, pas, lat=LAT_REAL):
    """Track of one pass: altitude/azimuth, PCA indices, events, equivalent rates."""
    kin = test == 'virtual-4' or (test == 'virtual-5' and pas != 'Z1')
    s, tt, V, h, A = prep(logfile(test, pas), lat if kin else LAT_REAL)
    q = kinematic_axes(V)[1] if kin else s.AxisAngleMotSec.values
    rev_all = reversals(q, tt)
    m = (tt > tt[0] + 4) & (tt < tt[-1] - 1.5); idx = np.where(m)[0]
    rev = [int(np.argmin(np.abs(idx - i))) for i in rev_all]
    hd, Ad = h[m], np.mod(A[m], 360); Hh = np.mod(s.HrAng.values[m], 24)
    ncross = np.where((np.abs(np.diff(Ad)) > 180) & (hd[1:] > 0))[0]                       # north meridian
    lmc = np.where((np.abs(np.diff(Hh)) < 1) & (np.sign(Hh[:-1] - 12) != np.sign(Hh[1:] - 12)))[0]   # HA = 12 h
    tu, dV = deriv(V, tt); w = np.degrees(np.linalg.norm(dV, axis=1))
    jz = int(np.argmax(h)); zmin = 90 - h[jz]
    Lr = np.radians(lat); pdist = np.degrees(np.arccos(np.clip(V @ np.array([0, np.cos(Lr), np.sin(Lr)]), -1, 1)))
    jp = int(np.argmin(pdist))
    q_ = dict(zmin=zmin, altaz=w[np.argmin(np.abs(tu - tt[jz]))] / np.radians(zmin), pmin=pdist[jp],
              eq=w[np.argmin(np.abs(tu - tt[jp]))] / np.radians(pdist[jp]))
    return dict(h=hd, A=Ad, rev=rev, zmin=zmin, ncross=ncross, lmc=lmc, ncp=pdist.min(), q=q_, name=f'{test} {pas}')


matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

C_Z, C_EQ, C_N, C_O = '#e66101', '#1a9850', '#2166ac', '#9a9a9a'
LSC = {'Z': '-', 'EQ': (0, (6, 1.8, 1.2, 1.8)), 'N': (0, (3.5, 1.8)), 'O': (0, (1, 1.4))}
FS = 8
MODE = 'C'

def xy(h, A):
    z = 90 - np.asarray(h); return -z*np.sin(np.radians(A)), z*np.cos(np.radians(A))

def frame(ax, lat, zones=True, small=False):
    th = np.linspace(0, 2*np.pi, 361)
    for r in (30, 60): ax.plot(r*np.cos(th), r*np.sin(th), color='0.8', lw=0.6, ls='--', zorder=0)
    ax.plot(90*np.cos(th), 90*np.sin(th), color='0.3', lw=1, zorder=1)
    for lab, (x, y) in {'N': (0, 97), 'E': (-99, 0), 'S': (0, -99), 'W': (98, 0)}.items():
        ax.text(x, y, lab, ha='center', va='center', fontsize=FS+1, fontweight='bold')
    ax.text(2, -57, '30°', fontsize=7, color='0.4'); ax.text(2, -27, '60°', fontsize=7, color='0.4')
    # Alt-Az: north meridian azimuth limit (zenith -> N horizon) and zenith
    ax.plot([0, 0], [0, 90], color='0.25', lw=1.1, ls=(0, (4, 3)), zorder=2)
    ax.plot(0, 0, 'X', color='0.15', ms=6 if small else 8, mec='w', mew=0.6, zorder=7)
    # Equatorial: pole and lower meridian (pole -> N horizon)
    zp = 90 - lat
    ax.plot([0, 0], [zp, 90], color=C_EQ, lw=4, alpha=0.35, solid_capstyle='butt', zorder=2)
    ax.plot(0, zp, 'o', ms=6 if small else 8, mfc='white', mec=C_EQ, mew=1.6, zorder=7)
    # v4: no-tracking zones at the precision-tracking criterion (500 km); not drawn on the A4 figures
    if zones: ax.fill(ZEN_R*np.cos(th), ZEN_R*np.sin(th), color=C_Z, alpha=0.13, lw=0, zorder=1)
    if zones: ax.plot(ZEN_R*np.cos(th), ZEN_R*np.sin(th), color=C_Z, lw=0.8, alpha=0.7, zorder=1)
    if zones: ax.fill(POLE_R*np.cos(th), zp + POLE_R*np.sin(th), color=C_EQ, alpha=0.13, lw=0, zorder=1)
    if zones: ax.plot(POLE_R*np.cos(th), zp + POLE_R*np.sin(th), color=C_EQ, lw=0.8, alpha=0.7, zorder=1)
    ax.set_aspect('equal'); ax.set_xlim(-106, 106); ax.set_ylim(-106, 106); ax.axis('off')

def aadd(ax, az0, ms=7):
    for a in (az0, az0 + 180):
        ax.plot(-90*np.sin(np.radians(a)), 90*np.cos(np.radians(a)), 'D', color='red', ms=ms, mec='k', mew=0.6, zorder=8)

def track(ax, r, col, lw=1.0, ls='-', alpha=0.9, pca=True, sms=3.4, pms=9):
    x, y = xy(r['h'], r['A'])
    ax.plot(x, y, color=col, lw=lw, ls=ls, alpha=alpha, zorder=4)
    ax.plot(x[0], y[0], 'o', ms=sms, mfc='white', mec=col, mew=1.0, zorder=5)
    j = max(0, len(x) - 25)
    ax.annotate('', xy=(x[-1], y[-1]), xytext=(x[j], y[j]), zorder=5,
                arrowprops=dict(arrowstyle='-|>,head_length=0.5,head_width=0.25', color=col, lw=lw, shrinkA=0, shrinkB=0))
    if pca:
        for i in r['rev']: ax.plot(x[i], y[i], '*', color='k', ms=pms, mec='w', mew=0.5, zorder=9)

def category(r):
    if MODE == 'A':
        if r['zmin'] < ZEN_R: return 'Z'
        if len(r['lmc']) or r['ncp'] < POLE_R: return 'EQ'
    else:
        if r['q']['altaz'] > RATE_LIM: return 'Z'
        if len(r['lmc']) or r['q']['eq'] > RATE_LIM: return 'EQ'
    if len(r['ncross']): return 'N'
    return 'O'
CCOL = {'Z': C_Z, 'EQ': C_EQ, 'N': C_N, 'O': C_O}

def site_panel(ax, groups, title, letter):
    frame(ax, LAT_REAL); cnt = dict(Z=0, EQ=0, N=0, O=0, PCA=0, n=0)
    rs = []
    for test, az0 in groups:
        for pas in IX[IX.test == test]['pass']:
            r = load(test, pas); c = category(r)
            rs.append((c, r)); cnt[c] += 1; cnt['PCA'] += len(r['rev']); cnt['n'] += 1
            ROWS.append([test, pas, c, r['q']['zmin'], r['q']['altaz'], r['q']['pmin'], r['q']['eq'], len(r['lmc']) > 0, len(r['ncross']) > 0, len(r['rev'])])
    for pri in ('O', 'N', 'EQ', 'Z'):                       # grey first, highlights on top
        for c, r in rs:
            if c == pri: track(ax, r, CCOL[c], lw=1.0 if c == 'O' else 1.2, ls=LSC[c], alpha=0.9 if c == 'O' else 0.95)
    for az0 in sorted({g[1] for g in groups}): aadd(ax, az0)
    zl, el = (('zenith ≤ %.0f°' % ZEN_R, 'HA 12h / pole ≤ %.1f°' % POLE_R) if MODE == 'A'
              else ('Alt-Az rate > %.0f°/s' % RATE_LIM, 'HA 12h / EQ rate > %.0f°/s' % RATE_LIM))
    txt = ('passes: %d\n' % cnt['n'] +
           '%s: %d\n' % (zl, cnt['Z']) +
           '%s: %d\n' % (el, cnt['EQ']) +
           'north meridian (other): %d\n' % cnt['N'] +
           'PCA: %d' % cnt['PCA'])
    ax.text(-106, -96, txt, fontsize=FS-0.5, va='bottom', ha='left', family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.8'))
    return cnt

def a4_panel(ax, S, pairs, lat_v, title, letter):
    frame(ax, LAT_REAL, zones=False, small=True)
    zp = 90 - lat_v; ax.plot(0, zp, 'o', ms=4.5, mfc='white', mec=C_EQ, mew=1.1, zorder=7)
    ax.annotate('pole, %.0f°N' % lat_v, (0, zp), (6, zp - 3), fontsize=7, color=C_EQ, ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85), zorder=10)
    ax.annotate('pole, 37.3°N', (0, 90 - LAT_REAL), (6, 90 - LAT_REAL + 3), fontsize=7, color=C_EQ, ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85), zorder=10)
    cols = ['#5e3c99', '#b2182b', '#01665e']; lat = {'i': LAT_REAL, 'j': 42.0, 'k': 45.0}; npca = 0
    hs = []
    for (n, suf), col in zip(pairs, cols):
        ri = load(*S[n + 'i'], lat['i'])
        rv = load(*S[n + suf], lat[suf])
        for nm, rr in ((n + 'i', ri), (n + suf, rv)):
            for i in rr['rev']: print('  PCA %s alt %.1f' % (nm, rr['h'][i]))
        track(ax, ri, col, lw=0.9, ls=(0, (3, 2)), alpha=0.8, sms=2.6, pms=7); track(ax, rv, col, lw=1.3, sms=2.6, pms=7)
        for rr, dash in ((ri, True), (rv, False)):      # satellite number at the start of each track (not colour alone)
            x0, y0 = xy(rr['h'][:1], rr['A'][:1]); u = np.array([x0[0], y0[0]]); u = u / max(np.hypot(*u), 1e-6)
            ax.text(x0[0] + 7*u[0], y0[0] + 7*u[1], n, fontsize=7, color=col, ha='center', va='center', fontweight='bold',
                    fontstyle='italic' if dash else 'normal', zorder=10)
        npca += len(ri['rev']) + len(rv['rev'])
        hs.append(Line2D([], [], color=col, lw=1.5, label='satellite %s' % n))
    aadd(ax, AZ0['inst2'], ms=5)
    hs += [Line2D([], [], color='0.3', lw=1.0, ls=(0, (3, 2)), label='lat 37.32° (site)'),
           Line2D([], [], color='0.3', lw=1.5, label='lat %.1f° (virtual)' % lat_v)]
    return npca, hs


SING = [Line2D([], [], marker='X', ls='', color='0.15', ms=7, label='Alt-Az singularity (zenith)'),
        Line2D([], [], color='0.25', lw=1.1, ls=(0, (4, 3)), label='Alt-Az azimuth limit (north meridian)'),
        Line2D([], [], marker='o', ls='', mfc='white', mec=C_EQ, mew=2, ms=8, label='Equatorial singularity (pole)'),
        Line2D([], [], color=C_EQ, lw=4, alpha=0.35, label='Equatorial lower meridian (HA 12h)'),
        Line2D([], [], marker='D', ls='', color='red', mec='k', ms=7, label='AADD singularity (N/S horizon)'),
        Line2D([], [], marker='*', ls='', color='k', ms=10, label='PCA (θ₂ extremum)'),
        Line2D([], [], marker='o', ls='', mfc='white', mec='0.3', ms=5, label='start of track (arrow: end)')]
ZONES = [Patch(fc=C_Z, alpha=0.25, ec=C_Z, label='Alt-Az > 5°/s zone (500 km, %.0f°)' % ZEN_R),
         Patch(fc=C_EQ, alpha=0.25, ec=C_EQ, label='equatorial > 5°/s zone (500 km, %.1f°)' % POLE_R)]
def cat_handles():
    if MODE == 'A':
        a, b = 'within %.0f° of zenith' % ZEN_R, 'through HA 12h or within %.1f° of pole' % POLE_R
    else:
        a, b = 'Alt-Az equivalent rate > %.0f°/s' % RATE_LIM, 'through HA 12h or equatorial rate > %.0f°/s' % RATE_LIM
    return [Line2D([], [], color=C_Z, lw=1.4, ls=LSC['Z'], label=a), Line2D([], [], color=C_EQ, lw=1.4, ls=LSC['EQ'], label=b)] + CAT
CAT = [
       Line2D([], [], color=C_N, lw=1.4, ls=LSC['N'], label='across north meridian'),
       Line2D([], [], color=C_O, lw=1.4, ls=LSC['O'], label='other')]

def save(fig, ax, handles, out):
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FS, frameon=False,
              handlelength=2.8, columnspacing=1.2)
    fig.savefig(out, bbox_inches='tight', dpi=DPI); fig.savefig(out[:-4] + '.pdf', bbox_inches='tight'); plt.close(fig); print('->', out)

DPI = 600
if __name__ == '__main__':
    od = os.path.join(ROOT, 'figures', 'out'); os.makedirs(od, exist_ok=True); ROWS = []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS})
    def new(): return plt.subplots(figsize=(5.9, 5.9))
    fig, ax = new()
    print('Figure 2', site_panel(ax, [('on-sky-1', AZ0['inst1']), ('on-sky-2', AZ0['inst2']), ('on-sky-3', AZ0['inst2'])], '', 'a'))
    save(fig, ax, cat_handles() + SING + ZONES, os.path.join(od, 'Fig02_sky_on-sky.png'))
    fig, ax = new()
    print('Figure 5', site_panel(ax, [('virtual-1', AZ0['A123']), ('virtual-2', AZ0['A123']), ('virtual-3', AZ0['A123'])], '', 'b'))
    save(fig, ax, cat_handles() + SING + ZONES, os.path.join(od, 'Fig05_sky_virtual_site.png'))
    # virtual-latitude pairs: satellite n tracked at 37.32 (n+i) and at 42.0 (n+j) or 45.0 (n+k)
    S = {p: ('virtual-4', p) for p in IX[IX.test == 'virtual-4']['pass']}
    S.update({p: ('virtual-5', p) for p in ('1i', '2i', '2j')})
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.35)); fig.subplots_adjust(wspace=0.04)
    n1, h1 = a4_panel(axs[0], S, [('1', 'j'), ('2', 'j'), ('3', 'j')], 42.0, '', 'a'); print('Figure 7(a) PCA', n1)
    n2, h2 = a4_panel(axs[1], S, [('4', 'k'), ('5', 'k'), ('6', 'k')], 45.0, '', 'b'); print('Figure 7(b) PCA', n2)
    for a_, l_ in zip(axs, 'ab'): a_.text(-106, 104, '(%s)' % l_, fontsize=FS+1, va='top', ha='left')
    axs[0].text(0, -118, 'virtual latitude 42.0°N', fontsize=FS, ha='center'); axs[1].text(0, -118, 'virtual latitude 45.0°N', fontsize=FS, ha='center')
    LEG = [Line2D([], [], color='0.3', lw=0.9, ls=(0, (3, 2)), label='site latitude 37.32°N (italic number)'),
           Line2D([], [], color='0.3', lw=1.3, label='virtual latitude (upright number), same TLE and time')] + SING
    fig.legend(handles=LEG, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=FS, frameon=False, handlelength=2.8, columnspacing=1.2)
    out = os.path.join(od, 'Fig07_sky_virtual_latitude.png')
    fig.savefig(out, bbox_inches='tight', dpi=DPI); fig.savefig(out[:-4] + '.pdf', bbox_inches='tight'); plt.close(fig); print('->', out)
    pd.DataFrame(ROWS, columns=['test', 'pass', 'category', 'zmin_deg', 'altaz_equiv_deg_s', 'pmin_deg', 'eq_equiv_deg_s',
                                'lower_meridian', 'north_meridian', 'pca']).to_csv(os.path.join(od, 'sky_categories.csv'), index=False, float_format='%.3f')
