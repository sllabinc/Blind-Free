"""check_tle.py — Section 6.1 catalogue numbers from the TLE file (requires the Space-Track TLEs; see the main README).

Prints: number of objects, objects with apogee <= 2,000 km, fraction of epochs within 2 days before retrieval
(2026-11-23), objects with an SGP4 propagation error on the same coarse grid as leo_pass_stats.py
(-900 s ... 72 h + 900 s, 20 s).
Usage: python check_tle.py SatTLEsLEO.txt
"""
import sys, math
import numpy as np, pandas as pd
from sgp4.api import Satrec, SatrecArray, jday

MU, RE = 398600.4418, 6378.137
L = [l.rstrip('\r\n') for l in open(sys.argv[1]) if l.strip()]
recs = []; i = 0
while i < len(L):
    l1, l2 = L[i + 1], L[i + 2]; i += 3
    n = float(l2[52:63]); e = float('0.' + l2[26:33].strip()); a = (MU / (n * 2 * math.pi / 86400) ** 2) ** (1 / 3)
    recs.append(dict(l1=l1, l2=l2, n=n, apo=a * (1 + e) - RE, yy=int(l1[18:20]), doy=float(l1[20:32])))
T = pd.DataFrame(recs)
print(f'objects {len(T):,}; mean motion >= 11.25 rev/day {(T.n >= 11.25).sum():,}; apogee <= 2,000 km {(T.apo <= 2000).sum():,}')
DOY0 = 327.0                                    # 2026-11-23 00:00 UT
for d0 in (DOY0, DOY0 + 0.5, DOY0 + 1.0):
    print(f'epoch within 2 days before day {d0:.1f}: {100 * ((T.yy == 26) & (T.doy >= d0 - 2)).mean():.1f} %')
C = T[T.apo <= 2000]
arr = SatrecArray([Satrec.twoline2rv(a, b) for a, b in zip(C.l1, C.l2)])
jd0, _ = jday(2026, 11, 23, 0, 0, 0); tg = np.arange(-900, 3 * 86400 + 900 + 1, 20.0); bad = np.zeros(len(C), bool)
for k in range(0, len(tg), 240):
    tt = tg[k:k + 240]; day = np.floor(tt / 86400.0); fr = tt / 86400.0 - day
    e, r, v = arr.sgp4(jd0 + day, fr); bad |= (e != 0).any(1)
print(f'SGP4 propagation error {bad.sum()}, remaining {len(C) - bad.sum():,}')
