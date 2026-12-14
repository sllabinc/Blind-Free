r"""
forced_all.py - detection test (D1): forced SNR at the predicted positions of all objects that crossed the field (payloads, rocket bodies, debris)

Steps
  predict : for each frame in D1_frames_blocks.csv, find sunlit objects that passed within RIN (28.7') of the field centre
            during the exposure (DATE-OBS to +1 s); for each pass (block, NORAD) keep the frame closest to the centre.
  measure : search around the predicted trail in that frame for the maximum box matched-filter SNR.
            Null value: maximum over 8 bands shifted +/-200-400 px perpendicular to and parallel with the predicted trail.

Field model (header centre + rotation from trail directions): plate scale 2.156"/px, rotation 57.72 deg (20), 47.91 deg (30), 40.93 deg (40).
Search range: perpendicular -110 to +90 px at 30/40 deg, -260 to +60 px at 20 deg; time -1 to +3 s (from DATE-OBS).

Examples
  python forced_all.py predict --tle SatTLEsCustom_20261126.txt --frames D1_frames_blocks.csv --out forced_targets_all.csv
  python forced_all.py measure --tle SatTLEsCustom_20261126.txt --frames D1_frames_blocks.csv \
         --targets forced_targets_all.csv --fits FITS_DIR --out D1_forced_all.csv
Requires: numpy, pandas, scipy, astropy, sgp4, skyfield, trail_scan.py (same folder)
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sgp4.api import Satrec, SatrecArray
from skyfield.api import load, wgs84
from astropy.time import Time
from astropy.io import fits
from scipy import ndimage as nd

LAT, LON, HGT = 37.320278, 127.250028, 104.0
SC = 2.156 / 60.0                          # arcmin / px
ROT = {20: np.radians(57.72), 30: np.radians(47.91), 40: np.radians(40.93)}
PERP = {20: (-260, 60), 30: (-110, 90), 40: (-110, 90)}
RIN = 28.7
CX, CY = 1197, 797

ts = load.timescale()
site = wgs84.latlon(LAT, LON, HGT)
_la, _lo = np.radians(LAT), np.radians(LON)
_a, _f = 6378.137, 1 / 298.257223563
_e2 = _f * (2 - _f)
_N = _a / np.sqrt(1 - _e2 * np.sin(_la) ** 2)
OBS = np.array([(_N + HGT / 1000) * np.cos(_la) * np.cos(_lo), (_N + HGT / 1000) * np.cos(_la) * np.sin(_lo),
                (_N * (1 - _e2) + HGT / 1000) * np.sin(_la)])
E = np.array([-np.sin(_lo), np.cos(_lo), 0])
NN = np.array([-np.sin(_la) * np.cos(_lo), -np.sin(_la) * np.sin(_lo), np.cos(_la)])
U = np.array([np.cos(_la) * np.cos(_lo), np.cos(_la) * np.sin(_lo), np.sin(_la)])


def load_tle(path):
    L = open(path, encoding='utf-8', errors='ignore').read().splitlines()
    names, sats = [], []
    for i in range(0, len(L) - 2, 3):
        if L[i + 1].startswith('1 ') and L[i + 2].startswith('2 '):
            names.append(L[i][2:].strip() if L[i].startswith('0 ') else L[i].strip())
            sats.append(Satrec.twoline2rv(L[i + 1], L[i + 2]))
    return np.array(names), sats, SatrecArray(sats), np.array([s.satnum for s in sats])


def sat_enu(arr, tunix):
    jd = 2440587.5 + np.asarray(tunix) / 86400
    jd0 = np.floor(jd - 0.5) + 0.5
    e, r, _ = arr.sgp4(jd0, jd - jd0)
    T = (jd - 2451545.0) / 36525
    th = np.radians(((67310.54841 + (876600 * 3600 + 8640184.812866) * T + 0.093104 * T ** 2) % 86400) / 240)
    x = r[..., 0] * np.cos(th) + r[..., 1] * np.sin(th)
    y = -r[..., 0] * np.sin(th) + r[..., 1] * np.cos(th)
    d = np.stack([x, y, r[..., 2]], -1) - OBS
    en = np.stack([d @ E, d @ NN, d @ U], -1)
    rg = np.linalg.norm(en, axis=-1)
    n = jd - 2451545.0
    Lm = np.radians((280.460 + 0.9856474 * n) % 360); g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = Lm + np.radians(1.915) * np.sin(g); eps = np.radians(23.439)
    sv = np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], -1)
    proj = (r * sv[None]).sum(-1)
    perp = np.linalg.norm(r - proj[..., None] * sv[None], axis=-1)
    lit = ~((proj < 0) & (perp < 6378.137))
    return en / rg[..., None], rg, lit, e


def center_enu(ra, dec, tunix):
    tt = ts.from_astropy(Time(np.atleast_1d(tunix), format='unix'))
    v = np.array([np.cos(np.radians(dec)) * np.cos(np.radians(ra)),
                  np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))])
    v = tt[0].M.T @ v                                   # JNow -> ICRS
    c = np.einsum('ij...,j->...i', site.rotation_at(tt), v)
    return np.stack([c[:, 1], c[:, 0], c[:, 2]], -1)    # E, N, U


def tangent(u, c):
    z = np.array([0, 0, 1.]); ex = np.cross(z, c); ex /= np.linalg.norm(ex); ey = np.cross(c, ex)
    w = (u * c).sum(-1)
    return np.degrees((u @ ex) / w) * 60, np.degrees((u @ ey) / w) * 60


def obj_type(name):
    return 'R/B' if 'R/B' in name else ('DEB' if 'DEB' in name else 'payload')


def predict(a):
    names, sats, arr, norad = load_tle(a.tle)
    F = pd.read_csv(a.frames)
    F = F[F.use].copy()
    F['t'] = Time(list(F.date_obs), format='isot', scale='utc').unix
    F['ra'] = [sum(float(x) / 60 ** i for i, x in enumerate(s.split())) * 15 for s in F.objctra]
    F['dec'] = [(-1 if s.strip()[0] == '-' else 1) * sum(abs(float(x)) / 60 ** i for i, x in enumerate(s.split()))
                for s in F.objctdec]
    rows = []
    for k, (_, r) in enumerate(F.iterrows()):
        tt = r.t + np.linspace(0, 1, 6)
        c = center_enu(r.ra, r.dec, tt)
        u, rg, lit, e = sat_enu(arr, tt)
        sep = np.degrees(np.arccos(np.clip(np.einsum('stk,tk->st', u, c), -1, 1))) * 60
        ok = (e == 0).all(1) & lit.any(1) & (rg.min(1) < 40000) & (sep.min(1) < RIN)
        for si in np.nonzero(ok)[0]:
            rows.append(dict(file=r.file, blk=r.blk, alt=r.alt_nom, norad=norad[si], name=names[si],
                             type=obj_type(names[si]), sep=round(sep[si].min(), 2), range_km=round(rg[si].min())))
        if k % 200 == 0:
            print('predict', k, len(F), flush=True)
    P = pd.DataFrame(rows)
    P = P.sort_values('sep').drop_duplicates(['blk', 'norad'])     # per pass, the frame closest to the centre
    P.sort_values(['alt', 'blk', 'type', 'sep']).to_csv(a.out, index=False)
    print(P.groupby(['alt', 'type']).size())


def star_mask(res, sg):
    sm = nd.gaussian_filter(res / sg, 1.2)
    lab, n = nd.label(sm > 4)
    out = np.zeros(res.shape, bool)
    for i, sl in enumerate(nd.find_objects(lab)):
        yy, xx = np.nonzero(lab[sl] == i + 1)
        if len(yy) < 3:
            continue
        C = np.cov(np.vstack([xx, yy])); ev = np.linalg.eigvalsh(C)
        if ev[1] > 0 and np.sqrt(ev[1] / max(ev[0], 1e-3)) > 3 and np.sqrt(12 * ev[1]) > 20:
            continue                                     # keep elongated sources (trails)
        out[sl][lab[sl] == i + 1] = True
    return nd.binary_dilation(out, iterations=4)


def search(res, sg, mask, A, v, hw, prange, dts=np.arange(-1.0, 3.01, 0.1)):
    """Maximum box matched-filter SNR around the line A + v t (perpendicular offsets prange, times dts)."""
    ny, nx = res.shape
    sp = abs(v); u = v / sp; n = u * 1j
    Y, X = np.mgrid[0:ny, 0:nx]
    Z = X + 1j * Y - A
    tp = (Z * np.conj(u)).real; pp = (Z * np.conj(n)).real
    tmin, tmax = sp * dts[0] - 2, sp * (dts[-1] + 1) + 2
    sel = (pp >= prange[0] - hw - 1) & (pp <= prange[1] + hw + 1) & (tp >= tmin) & (tp <= tmax) & ~mask
    if sel.sum() < 100:
        return None
    pb = np.arange(prange[0] - hw - 1, prange[1] + hw + 2, 1.0); tb = np.arange(tmin, tmax + 1, 1.0)
    S, _, _ = np.histogram2d(pp[sel], tp[sel], [pb, tb], weights=res[sel])
    V, _, _ = np.histogram2d(pp[sel], tp[sel], [pb, tb], weights=sg[sel] ** 2)
    ker = np.ones(int(round(2 * hw + 1)))
    Sb = np.apply_along_axis(lambda c: np.convolve(c, ker, 'same'), 0, S)
    Vb = np.apply_along_axis(lambda c: np.convolve(c, ker, 'same'), 0, V)
    cS = np.concatenate([np.zeros((Sb.shape[0], 1)), np.cumsum(Sb, 1)], 1)
    cV = np.concatenate([np.zeros((Vb.shape[0], 1)), np.cumsum(Vb, 1)], 1)
    pc = 0.5 * (pb[1:] + pb[:-1]); okp = (pc >= prange[0]) & (pc <= prange[1])
    best = (-1e9, None, None, 0)
    for dt in dts:
        i0 = int(np.clip(sp * dt - tmin, 0, len(tb) - 1)); i1 = int(np.clip(sp * (dt + 1) - tmin, 0, len(tb) - 1))
        if i1 - i0 < 10:
            continue
        s = cS[:, i1] - cS[:, i0]; vv = cV[:, i1] - cV[:, i0]
        snr = np.where(vv > 0, s / np.sqrt(np.maximum(vv, 1e-9)), 0); snr[~okp] = -1e9
        j = int(np.argmax(snr))
        if snr[j] > best[0]:
            best = (float(snr[j]), float(pc[j]), float(dt), i1 - i0)
    return best


def measure(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import trail_scan as TS
    names, sats, arr, norad = load_tle(a.tle)
    F = pd.read_csv(a.frames)
    F['t'] = Time(list(F.date_obs), format='isot', scale='utc').unix
    F['ra'] = [sum(float(x) / 60 ** i for i, x in enumerate(s.split())) * 15 for s in F.objctra]
    F['dec'] = [(-1 if s.strip()[0] == '-' else 1) * sum(abs(float(x)) / 60 ** i for i, x in enumerate(s.split()))
                for s in F.objctdec]
    P = pd.read_csv(a.targets)
    out = []
    cache = {}
    for _, p in P.iterrows():
        fr = F[F.file == p.file].iloc[0]
        path = os.path.join(a.fits, p.file)
        if not os.path.exists(path):
            continue
        if p.file not in cache:
            img = fits.getdata(path).astype(np.float32)
            bg, sg = TS.bg_and_noise(img); res = img - bg
            cache = {p.file: (res, sg, star_mask(res, sg))}
        res, sg, mask = cache[p.file]
        fw = fr.fwhm_px if np.isfinite(fr.fwhm_px) else 4.0
        hw = max(2.0, fw)
        si = int(np.nonzero(norad == p.norad)[0][0])
        tt = fr.t + np.array([0., 1.])
        c = center_enu(fr.ra, fr.dec, tt).mean(0); c /= np.linalg.norm(c)
        u, rg, lit, e = sat_enu(SatrecArray([sats[si]]), tt)
        X, Y = tangent(u[0], c)
        k = np.exp(1j * ROT[p.alt]) / SC
        A = CX + 1j * CY + k * (X[0] + 1j * Y[0])
        v = k * ((X[1] - X[0]) + 1j * (Y[1] - Y[0]))
        b = search(res, sg, mask, A, v, hw, PERP[p.alt])
        nul = []
        for off in (-400, -300, -200, 200, 300, 400):
            q = search(res, sg, mask, A + v / abs(v) * 1j * off, v, hw, PERP[p.alt])
            if q:
                nul.append(q[0])
        out.append(dict(alt=p.alt, blk=p.blk, norad=p.norad, name=p['name'], type=p.type, file=p.file,
                        sep=p.sep, range_km=p.range_km, rate_px_s=round(abs(v)), fwhm_px=round(fw, 2),
                        snr=round(b[0], 1) if b else np.nan, dt=round(b[2], 1) if b else np.nan,
                        perp_px=round(b[1], 1) if b else np.nan, len_px=b[3] if b else np.nan,
                        null_max=round(max(nul), 1) if nul else np.nan,
                        null_med=round(float(np.median(nul)), 1) if nul else np.nan))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(a.out, index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['predict', 'measure'])
    ap.add_argument('--tle', required=True)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--targets')
    ap.add_argument('--fits')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    predict(a) if a.step == 'predict' else measure(a)
