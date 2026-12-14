"""Analytic values of Sections 2, 3.3, 7.2 and 7.5 (no data needed).

Circular orbit, spherical Earth, Earth rotation neglected. At closest approach the satellite velocity is
perpendicular to the line of sight, so omega = v / range(z).
  Alt-Az: required azimuth rate at minimum zenith distance z, A_dot = omega(z) / sin z (spherical geometry, Table 3
          note); plane approximation A_dot = omega / z (Eq. 3).
  This mount: rho_blind = arcsin(omega_h / theta1_dot_lim) (Eq. 9), omega_h = omega at the horizon (z = 90 deg).
          This is the extent along the horizon (Table 3 note). The extent upward from the singularity, with the
          altitude-dependent omega, is the value in the body of Table 3 and in Section 7.2 (4.2 deg at 200 km);
          it is computed in reproduce/additional_values.py.
  Equatorial: rho = arcsin(omega_p / L) with omega_p the rate in the direction of the pole (altitude = latitude).
Usage: python reproduce/analytic.py
"""
import numpy as np
from scipy.optimize import brentq

MU, RE = 398600.4418, 6378.137          # Earth GM [km^3/s^2], equatorial radius [km]
MU_M, R_M = 4902.800, 1737.4            # Moon
LAT = 37.320278
d, r_ = np.degrees, np.radians


def v_orb(h, mu=MU, R=RE): return np.sqrt(mu / (R + h))
def rng(z, h, R=RE): return np.sqrt((R + h) ** 2 - (R * np.sin(z)) ** 2) - R * np.cos(z)
def w(z, h): return v_orb(h) / rng(z, h)                                   # rad/s
def zblind(L, h): return d(brentq(lambda z: w(z, h) / np.sin(z) - r_(L), 1e-4, r_(89)))
def rhoblind(L, h): return d(np.arcsin(w(r_(90), h) / r_(L)))


om = w(0, 500)
print(f'Section 2.1  v(500 km) = {v_orb(500):.2f} km/s, omega(zenith) = {d(om):.3f} deg/s')
Z = (10, 5, 2, 1, 0.5, 0.1)
print('Table 2  A_dot_max = omega/zmin [deg/s]:', [f'{d(om / r_(z)):.1f}' for z in Z])
print('Table 2  A_ddot_max = (3 sqrt3/8) omega^2/zmin^2 [deg/s^2]:', [f'{d(3 * np.sqrt(3) / 8 * om ** 2 / r_(z) ** 2):.2f}' for z in Z])
L = (1, 2, 3, 5, 10, 20)
print('Table 3  Alt-Az z_blind [deg]:', [f'{zblind(x, 500):.2f}' for x in L])
print(f'Table 3 note  this mount rho_blind along the horizon [deg] (omega_h = {d(w(r_(90), 500)):.4f} deg/s):', [f'{rhoblind(x, 500):.2f}' for x in L])
wp = w(r_(90 - LAT), 500)
print(f'Section 2.2  equatorial, around the pole at {LAT:.2f} N: omega_p = {d(wp):.2f} deg/s, radius {d(np.arcsin(wp / r_(5))):.1f} deg (5 deg/s)')
print(f'Section 2.2  parallax of the 458 mm offset at 500 km: {0.458 / 500e3 * 206265:.2f} arcsec')
ws = 15 / 3600 * np.cos(r_(28.8))
print(f'Section 2.1  WHT: omega = {ws:.4f} deg/s, A_dot_lim = omega / 0.21 deg = {ws / r_(0.21):.2f} deg/s')
print(f'Section 3.3  zenith pass, 500 km: both axes <= {d(om):.2f} deg/s')
print(f'Section 7.2  200 km: Alt-Az z_blind {zblind(5, 200):.1f} deg, this mount rho_blind along the horizon {rhoblind(5, 200):.1f} deg '
      '(Section 7.2 quotes the upward extent, 4.2 deg: see additional_values.py)')
z = r_(90 - 89.2)
print(f'Section 7.2  Lafon et al. pass (790 km, max altitude 89.2 deg): omega/z = {d(w(z, 790) / z):.0f} deg/s')
vm = v_orb(100, MU_M, R_M)
print(f'Section 7.5  Moon, 100 km orbit: v = {vm:.2f} km/s, omega(zenith) = {d(vm / 100):.2f} deg/s')
