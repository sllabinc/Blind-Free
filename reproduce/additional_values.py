"""Values of the paper that the other reproduce/ scripts do not print.

Usage: python reproduce/additional_values.py [repository root]

Prints
  A. Table 3, row "this mount": rho_blind with the altitude-dependent target rate, sin(rho) = omega(alt = rho) / L
     (Sections 2.2, 7.2, 7.4, 7.5; 200 km value of Section 7.2; omega at 2 deg altitude)
  B. Section 6.4: interrupted passes and objects for axis-rate limits of 1, 2 and 3 deg/s
  C. Section 4.4: motor axis-2 angle minus the angle computed from the recorded altitude/azimuth (Eq. 7) in the
     latitude-comparison runs, and encoder-based maximum axis rates of the six site-latitude runs
  D. Section 7.4: closest approach to the singularity in all tests (rho = 90 deg - |axis-2 motor angle|)
  E. Table 7 note a: recorded zenith distances around closest approach of on-sky-2 P09
  F. Section 5.1: on-sky-2 P01 axis-2 and target rates at the closest approach to the celestial pole (3 decimals)
  G. Section 4.3: along-track offset of a 0.16 s time correction
  H. Sections 2.1 and 7.2: time for a sidereal target to cross a zenith avoidance zone (ESO NTT, 5 deg; WHT, 0.21 deg)
"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.optimize import brentq
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
from aadd.logs import prep, LAT_SITE
from aadd.rates import deriv, kinematic_axes
D = os.path.join(ROOT, 'data')
MU, RE = 398600.4418, 6378.137
d, r_ = np.degrees, np.radians
def w_el(el, h):                                   # target rate [rad/s] at altitude el [rad], circular orbit
    rng = -RE * np.sin(el) + np.sqrt((RE * np.sin(el)) ** 2 + 2 * RE * h + h * h)
    return np.sqrt(MU / (RE + h)) / rng

print('A. Table 3, this mount (500 km): limit [deg/s] -> rho_blind upward from the singularity / along the horizon [deg]')
for L in (1, 2, 3, 5, 10, 20):
    up = d(brentq(lambda r: w_el(r, 500) / np.sin(r) - r_(L), r_(0.05), r_(89)))
    print(f'   {L:>2}: {up:5.2f} / {d(np.arcsin(w_el(0, 500) / r_(L))):5.2f}')
print(f'   200 km, 5 deg/s: {d(brentq(lambda r: w_el(r, 200) / np.sin(r) - r_(5), r_(0.05), r_(89))):.2f} deg')
print(f'   omega(500 km): horizon {d(w_el(0, 500)):.3f}, altitude 2 deg {d(w_el(r_(2), 500)):.3f} deg/s')

C6 = os.path.join(D, 'ch6'); TAG = 'lat+37.32_2026-11-23_3d'
P = pd.read_csv(os.path.join(C6, f'passes_{TAG}.csv.gz'))
print('\nB. Section 6.4, all passes above 15 deg (Alt-Az / Equatorial / this mount)')
ob = P.groupby('obj').agg(az=('azmax_15', 'max'), ha=('hamax_15', 'max'), t1=('t1max_15', 'max'))
for L in (1, 2, 3, 5):
    print(f'   limit {L} deg/s: passes {100 * (P.azmax_15 > L).mean():.1f} / {100 * (P.hamax_15 > L).mean():.1f} / '
          f'{100 * (P.t1max_15 > L).mean():.3f} % ({int((P.t1max_15 > L).sum())} passes); objects interrupted at least once '
          f'{100 * (ob.az > L).mean():.1f} / {100 * (ob.ha > L).mean():.1f} / {100 * (ob.t1 > L).mean():.1f} %')
print(f'   passes with target rate at closest approach > 1 deg/s: {100 * (P.w_tca > 1).mean():.1f} %')

ix = pd.read_csv(os.path.join(D, 'axis_logs', 'index.csv')); ix = ix[ix.use == 'Table A1'].reset_index(drop=True)
ref = pd.read_csv(os.path.join(D, 'tables', 'TableA1_per_pass_results.csv'), dtype=str).fillna('')
rows = []
print('\nC. Section 4.4, latitude-comparison runs: motor - computed axis-2 angle [deg]; max axis-1 rate motor / computed [deg/s]')
for r, a in zip(ix.itertuples(index=False), ref.itertuples(index=False)):
    lat = float(a.latitude_deg_N); kin = r.test == 'virtual-4' or (r.test == 'virtual-5' and r[1] != 'Z1')
    s, tt, V, h, A = prep(os.path.join(D, 'axis_logs', r.file), lat if kin else LAT_SITE)
    p, q = s.AxisAngleMotPri.values, s.AxisAngleMotSec.values
    tu, dM = deriv(np.c_[p, q], tt); _, dV = deriv(V, tt); w = d(np.linalg.norm(dV, axis=1))
    m = (tt > tt[0] + 4) & (tt < tt[-1] - 1.5)
    if kin:
        kp, kq = kinematic_axes(V); _, dK = deriv(np.c_[kp, kq], tt)
        print(f'   {r.test} {r[1]:>2} lat {lat:5.2f}: d_theta2 median {np.median(q - kq):5.2f}, max {np.abs(q - kq)[m].max():4.2f}; '
              f'theta1_dot max {np.abs(dM[:, 0]).max():.3f} / {np.abs(dK[:, 0]).max():.3f}')
    rho = 90 - np.abs(q); j = int(np.argmin(np.where(m, rho, 999))); ju = int(np.argmin(np.abs(tu - tt[j])))
    rows.append((r.test, r[1], lat, rho[j], h[j], A[j] % 360, abs(dM[ju, 0]), w[ju], np.abs(dM[:, 0]).max()))
R = pd.DataFrame(rows, columns='test pass lat rho_min alt az theta1_dot omega theta1_dot_max'.split())
print(f'   encoder-based maximum axis-1 rate, runs at the site latitude: {R[R.lat < 38].theta1_dot_max.max():.2f} deg/s')

print('\nD. Section 7.4, closest approach to the singularity (five smallest rho_min; then on-sky only)')
print(R.sort_values('rho_min').head(5).round(2).to_string(index=False))
print(R[R.test.str.startswith('on-sky')].sort_values('rho_min').head(2).round(2).to_string(index=False))

s, tt, V, h, A = prep(os.path.join(D, 'axis_logs', 'on-sky-2_20261030', 'LogTrackingInfo__2026_10_30_b09.csv'))
j = int(np.argmax(h)); k = slice(j - 15, j + 16); tf = np.linspace(tt[k][0], tt[k][-1], 20001)
F = np.c_[[np.polyval(np.polyfit(tt[k] - tt[j], V[k, i], 3), tf - tt[j]) for i in range(3)]].T
F /= np.linalg.norm(F, axis=1)[:, None]
print(f'\nE. on-sky-2 P09: recorded zenith distances around closest approach {np.round(90 - h[j - 1:j + 2], 3)} deg, '
      f'sample intervals {np.round(np.diff(tt[j - 2:j + 3]), 3)} s, interpolated minimum {d(np.arccos(F[:, 2])).min():.3f} deg')

s, tt, V, h, A = prep(os.path.join(D, 'axis_logs', 'on-sky-2_20261030', 'LogTrackingInfo__2026_10_30_b01.csv'))
pole = np.array([0, np.cos(r_(LAT_SITE)), np.sin(r_(LAT_SITE))]); pdist = d(np.arccos(V @ pole)); j = int(np.argmin(pdist))
tu, dM = deriv(np.c_[s.AxisAngleMotPri.values, s.AxisAngleMotSec.values], tt); _, dV = deriv(V, tt)
w = d(np.linalg.norm(dV, axis=1)); ju = int(np.argmin(np.abs(tu - tt[j])))
print(f'\nF. on-sky-2 P01 at {pdist[j]:.3f} deg from the pole: theta1_dot {abs(dM[ju, 0]):.4f}, theta2_dot {abs(dM[ju, 1]):.4f}, '
      f'omega {w[ju]:.4f} deg/s')
print(f'\nG. 0.16 s x 0.872 deg/s = {0.16 * 0.872 * 60:.1f} arcmin')
for name, lat, zr in (('ESO NTT (within 5 deg of the zenith)', 29.2567, 5.0), ('WHT (0.21 deg)', 28.76, 0.21)):
    om = 15.041 / 3600 * np.cos(r_(lat)); print(f'H. {name}: sidereal rate at the zenith {om:.5f} deg/s, crossing time through the centre {2 * zr / om / 60:.1f} min')
