"""Angular rates from sampled logs.

deriv(): split at recording gaps > 1 s, drop the first 4 s and last 1.5 s of the pass (tracking settling),
interpolate to 0.1 s and take the slope of a 4.1 s linear Savitzky-Golay fit (41 points, first order).
"""
import numpy as np
from scipy.signal import savgol_filter

T_HEAD, T_TAIL, GAP = 4.0, 1.5, 1.0


def deriv(X, tt):
    """X: (n, k) samples, tt: time [s]. Returns (t_uniform, dX/dt (n', k))."""
    m = (tt > tt[0] + T_HEAD) & (tt < tt[-1] - T_TAIL)
    seg = np.r_[0, np.cumsum(np.diff(tt) > GAP)]
    T, D = [], []
    for g in np.unique(seg):
        j = (seg == g) & m
        if j.sum() < 60 or tt[j][-1] - tt[j][0] < 15:
            continue
        tu = np.arange(tt[j][0], tt[j][-1], 0.1)
        D.append(np.c_[[savgol_filter(np.interp(tu, tt[j], X[j, i]), 41, 1, deriv=1, delta=0.1, mode='interp')
                        for i in range(X.shape[1])]].T)
        T.append(tu)
    return np.concatenate(T), np.concatenate(D)


def target_rate(V, tt):
    """Angular rate of the commanded direction [deg/s] from unit vectors V."""
    tu, dV = deriv(V, tt)
    return tu, np.degrees(np.linalg.norm(dV, axis=1))


AZ0_INST2 = 1.24   # azimuth of axis 1 for installation 2 and the virtual-latitude runs [deg]


def kinematic_axes(V, az0_deg=AZ0_INST2):
    """Axis angles of the offset-axis Alt-Alt geometry (Eq. 7) from unit vectors: theta1, theta2 [deg]."""
    az0 = np.radians(az0_deg)
    ax1 = np.array([np.sin(az0), np.cos(az0), 0.0])
    e1 = np.array([np.cos(az0), -np.sin(az0), 0.0])
    t2 = np.degrees(np.arcsin(np.clip(V @ ax1, -1, 1)))
    t1 = np.degrees(np.unwrap(np.arctan2(V @ e1, V[:, 2])))
    return t1, t2


def reversals(X, tt, skip_s=5.0, prominence=0.01):
    """Indices (into tt) where an axis angle X [deg] reverses its direction of rotation.

    The series is interpolated to 0.1 s and smoothed with a 2.1 s running mean; local extrema with a prominence of at
    least `prominence` deg are reversals. The first `skip_s` seconds (end of the acquisition slew) are ignored.
    The whole recorded interval is used, as for the PCA column of Table A1."""
    import pandas as pd
    from scipy.signal import find_peaks
    tu = np.arange(tt[0], tt[-1], 0.1)
    x = pd.Series(np.interp(tu, tt, X)).rolling(21, center=True, min_periods=1).mean().values
    out = []
    for sgn in (1, -1):
        pk, _ = find_peaks(sgn * x, prominence=prominence)
        out += [int(np.argmin(np.abs(tt - tu[i]))) for i in pk if tu[i] - tt[0] > skip_s]
    return sorted(out)
