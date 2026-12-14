"""Usage: python c_predict_fov.py SatTLEsLEO.txt out.npz YYYY-MM-DD
Detection test: passes through fixed altitude/azimuth fields for the night.
SGP4 (TEME) -> GMST rotation -> site ENU. Illumination: cylindrical shadow.
Output: hits.npz (satellite, time, field, range) and a summary CSV.
"""
import sys, numpy as np
from sgp4.api import Satrec, SatrecArray, jday

TLE = sys.argv[1]
OUT = sys.argv[2]
YMD = [int(x) for x in sys.argv[3].split('-')]   # test date (KST)

LAT, LON, H = 37.320278, 127.250028, 0.104
T0 = (YMD[0], YMD[1], YMD[2], 8, 0, 0)      # UTC = 17:00 KST
DUR = 5.5 * 3600
DT = 0.5
R_FOV = np.radians(39.6 / 60)     # circle with the same area as 86'x57.3'
ALTS = [20, 30, 40]
AZS = [330, 345, 0, 15, 150, 165, 180, 195]   # open azimuths: 330-20 deg, 150-200 deg

# --- TLE
names, sats = [], []
L = open(TLE).read().splitlines()
for i in range(0, len(L) - 2, 3):
    if L[i].startswith('0 ') and L[i+1].startswith('1 ') and L[i+2].startswith('2 '):
        s = Satrec.twoline2rv(L[i+1], L[i+2])
        # apogee <= 2000 km
        a = (398600.4418 / (s.no_kozai / 60) ** 2) ** (1 / 3)
        if a * (1 + s.ecco) - 6378.137 > 2000:
            continue
        names.append(L[i][2:].strip()); sats.append(s)
arr = SatrecArray(sats)
norad = np.array([s.satnum for s in sats])
print('sats', len(sats))

# --- site ECEF
a_e, f = 6378.137, 1 / 298.257223563
e2 = f * (2 - f)
la, lo = np.radians(LAT), np.radians(LON)
N = a_e / np.sqrt(1 - e2 * np.sin(la) ** 2)
obs = np.array([(N + H) * np.cos(la) * np.cos(lo), (N + H) * np.cos(la) * np.sin(lo), (N * (1 - e2) + H) * np.sin(la)])
E = np.array([-np.sin(lo), np.cos(lo), 0])
Nn = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
U = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

def gmst(jd):  # IAU 1982, rad
    T = (jd - 2451545.0) / 36525
    g = 67310.54841 + (876600 * 3600 + 8640184.812866) * T + 0.093104 * T**2 - 6.2e-6 * T**3
    return np.radians((g % 86400) / 240.0)

def sun_teme(jd):  # low-precision solar direction (mean-equator approximation)
    n = jd - 2451545.0
    Lm = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = Lm + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    return np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], -1)

# field-centre ENU unit vectors
P = []
for al in ALTS:
    for az in AZS:
        A, Z = np.radians(al), np.radians(az)
        P.append([np.cos(A) * np.sin(Z), np.cos(A) * np.cos(Z), np.sin(A)])
P = np.array(P)  # (72,3)
cosR = np.cos(R_FOV)

jd0, fr0 = jday(*T0)
nT = int(DUR / DT)
CH = 240
hits = []   # sat, tidx, pidx, dist_deg, alt, az
sunalt = np.zeros(nT)
for c0 in range(0, nT, CH):
    idx = np.arange(c0, min(c0 + CH, nT))
    fr = fr0 + idx * DT / 86400
    jd = np.full_like(fr, jd0)
    e, r, v = arr.sgp4(jd, fr)          # (ns, nt, 3)
    th = gmst(jd + fr)
    c, s = np.cos(th), np.sin(th)
    x = r[..., 0] * c + r[..., 1] * s
    y = -r[..., 0] * s + r[..., 1] * c
    z = r[..., 2]
    d = np.stack([x, y, z], -1) - obs
    en = np.stack([d @ E, d @ Nn, d @ U], -1)
    rng = np.linalg.norm(en, axis=-1)
    u = en / rng[..., None]
    alt = np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1)))
    # Sun
    sv = sun_teme(jd + fr)               # (nt,3) TEME~ECI
    sx = sv[:, 0] * c + sv[:, 1] * s; sy = -sv[:, 0] * s + sv[:, 1] * c; sz = sv[:, 2]
    sunalt[idx] = np.degrees(np.arcsin(sx * U[0] + sy * U[1] + sz * U[2]))
    proj = (r * sv[None]).sum(-1)
    perp = np.linalg.norm(r - proj[..., None] * sv[None], axis=-1)
    lit = ~((proj < 0) & (perp < 6378.137))
    ok = (e == 0) & lit & (alt > 15) & (alt < 45)
    si, ti = np.nonzero(ok)
    if len(si) == 0: continue
    uu = u[si, ti]                       # (k,3)
    dots = uu @ P.T                      # (k,72)
    kk, pp = np.nonzero(dots > cosR)
    for k, p in zip(kk, pp):
        hits.append((si[k], idx[ti[k]], p, np.degrees(np.arccos(min(1, dots[k, p]))), alt[si[k], ti[k]],
                     np.degrees(np.arctan2(uu[k, 0], uu[k, 1])) % 360, rng[si[k], ti[k]]))
    if c0 % (CH * 20) == 0: print(c0 * DT / 3600, 'h', len(hits))
hits = np.array(hits)
np.savez(OUT, hits=hits, sunalt=sunalt, norad=norad, names=np.array(names), P=P,
         alts=np.repeat(ALTS, len(AZS)), azs=np.tile(AZS, len(ALTS)), DT=DT, T0=np.array(T0))
print('done', len(hits))
