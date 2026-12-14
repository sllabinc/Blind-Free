"""Axis-log (LogTrackingInfo) reading and pass preparation.

prep() reproduces the pre-processing used for Table A1 and all log-based values in the paper:
  1. read the 8-column axis log and apply the per-log time windows (TMIN/TMAX);
  2. drop duplicated time stamps (< 0.05 s);
  3. keep the longest run between slews (combined axis rate > 2 deg/s; the catch-up sample after a
     recording gap > 1 s is not a slew);
  4. drop the stationary interval and acquisition slew at the start (start_index);
  5. convert the commanded HA/Dec to topocentric altitude/azimuth.
"""
import os
import numpy as np
import pandas as pd

LAT_SITE = 37.320278          # observatory latitude [deg N]
SLEW_RATE = 2.0               # combined axis rate above which a sample is treated as slewing [deg/s]

# Per-log analysis windows (control-PC time).
# b05: the log starts with the end of the preceding pass; c01: re-acquisition after a lost target.
TMIN = {'b05': '2026-10-30 19:13:30', 'c01': '2026-11-03 18:10:53'}
# b02: the log continues after tracking stopped (slew to the next target).
TMAX = {'b02': '2026-10-30 18:52:53.572'}


def read_axis_log(path):
    s = pd.read_csv(path, dtype=str)
    s['t'] = pd.to_datetime(s.DateTime, format='%Y/%m/%d-%H:%M:%S:%f')
    for c in s.columns:
        if c not in ('DateTime', 't'):
            s[c] = pd.to_numeric(s[c], errors='coerce')
    tag = os.path.basename(path)[-7:-4]
    if tag in TMIN:
        s = s[s.t >= pd.Timestamp(TMIN[tag])]
    if tag in TMAX:
        s = s[s.t <= pd.Timestamp(TMAX[tag])]
    return s.reset_index(drop=True)


def start_index(s):
    """First sample of tracking: skips a stationary interval at the start of the log (combined rate < 0.003 deg/s,
    longer than 1 s, within the first 120 s) and a recording gap > 0.8 s within the first 6 samples or within 2 s
    after that interval (acquisition slew)."""
    tt = (s.t - s.t[0]).dt.total_seconds().values
    p, q = s.AxisAngleMotPri.values, s.AxisAngleMotSec.values
    r = np.r_[np.inf, np.hypot(np.diff(p), np.diff(q)) / np.maximum(np.diff(tt), 1e-3)]
    dt = np.r_[0, np.diff(tt)]
    i0, j = 0, 1
    while j < len(tt) - 1 and r[j] < 0.003 and tt[j] < 120:
        j += 1
    if tt[j - 1] > 1.0:
        i0 = j
    for j in np.where(dt > 0.8)[0]:
        if j < 6 or (i0 and 0 <= tt[j] - tt[i0 - 1] < 2.0):
            i0 = max(i0, j)
    return int(i0)


def altaz(ha_h, dec_deg, lat_deg):
    L = np.radians(lat_deg); H = np.radians(ha_h * 15); d = np.radians(dec_deg)
    h = np.arcsin(np.clip(np.sin(L) * np.sin(d) + np.cos(L) * np.cos(d) * np.cos(H), -1, 1))
    A = np.arctan2(-np.cos(d) * np.sin(H), np.cos(L) * np.sin(d) - np.sin(L) * np.cos(d) * np.cos(H))
    return h, A


def prep(path, lat=LAT_SITE):
    """Return (log, t [s from start], unit vectors ENU (n,3), altitude [deg], azimuth [deg])."""
    s = read_axis_log(path)
    tt = (s.t - s.t[0]).dt.total_seconds().values
    k = np.r_[True, np.diff(tt) > 0.05]
    s = s[k].reset_index(drop=True); tt = tt[k]
    p, q = s.AxisAngleMotPri.values, s.AxisAngleMotSec.values
    r = np.r_[0, np.hypot(np.diff(p), np.diff(q)) / np.maximum(np.diff(tt), 1e-3)]
    # The first sample after a recording gap > 1 s catches up with the axis position (on-sky-3 P01, 1.54 s gap);
    # it is part of the tracking, not a slew.
    g = np.where(np.diff(tt) > 1.0)[0] + 2
    r[g[g < len(r)]] = 0.0
    e = np.r_[0, np.where(r > SLEW_RATE)[0], len(s)]
    a, b = max(zip(e[:-1], e[1:]), key=lambda x: x[1] - x[0])
    s = s.iloc[a:b].reset_index(drop=True); tt = tt[a:b]
    i0 = start_index(s)
    s = s.iloc[i0:].reset_index(drop=True); tt = tt[i0:]
    h, A = altaz(s.HrAng.values, s.DecDegs.values, lat)
    V = np.c_[np.cos(h) * np.sin(A), np.cos(h) * np.cos(A), np.sin(h)]
    return s, tt, V, np.degrees(h), np.degrees(A)
