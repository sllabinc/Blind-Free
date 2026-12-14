r"""
trail_scan.py - batch processing of the detection-test (D1) images

What it does
  1) header table of all FITS: file, DATE-OBS, EXPTIME, binning, OBJCTRA/DEC, background, noise, star FWHM, star count
  2) automatic detection of linear trails: end points, length, direction, width, box matched-filter SNR, saturation
  3) cut-out PNGs of frames with trails (for inspection)

The FITS files are only read, never modified.

Examples
  python trail_scan.py FITS_DIR
  python trail_scan.py FITS_DIR --limit 20        (first 20 frames only)
  python trail_scan.py FITS_DIR --files D1_20261126_KST182259_Alt30_Az330_PAY.fit

Output (default): <FITS folder name>_scan next to the FITS folder
  frames.csv   per-frame table
  trails.csv   trails (several rows per frame possible)
  png\         trail cut-outs
  scan_log.txt run log

Requires: numpy, scipy, astropy, matplotlib
"""
import argparse, csv, glob, os, sys, time
import numpy as np
from scipy import ndimage as nd
from astropy.io import fits
from scipy.optimize import curve_fit


def _g2(XY, a, x0, y0, s, b):
    x, y = XY
    return (a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s * s)) + b).ravel()

VERSION = "2026-11-26 v1"
SAT_ADU = 65000.0


# ---------------------------------------------------------------- background and noise
def bg_and_noise(img, tile=32):
    """Background and noise maps from tile medians and MAD (handles vignetting)."""
    ny, nx = img.shape
    ty, tx = ny // tile, nx // tile
    a = img[:ty * tile, :tx * tile].reshape(ty, tile, tx, tile).transpose(0, 2, 1, 3).reshape(ty, tx, -1)
    med = np.median(a, axis=2)
    mad = 1.4826 * np.median(np.abs(a - med[..., None]), axis=2)
    med = nd.median_filter(med, size=5, mode='nearest')     # remove stars and trails
    mad = nd.median_filter(mad, size=5, mode='nearest')
    zy, zx = ny / ty, nx / tx
    bg = nd.zoom(med, (zy, zx), order=1, mode='nearest')[:ny, :nx]
    sg = nd.zoom(mad, (zy, zx), order=1, mode='nearest')[:ny, :nx]
    if bg.shape != img.shape:                               # zoom rounding
        bg = np.pad(bg, ((0, ny - bg.shape[0]), (0, nx - bg.shape[1])), mode='edge')
        sg = np.pad(sg, ((0, ny - sg.shape[0]), (0, nx - sg.shape[1])), mode='edge')
    sg = np.maximum(sg, 1.0)
    return bg, sg


# ---------------------------------------------------------------- star FWHM
def star_fwhm(res, snr, sat_mask, nmax=40):
    sm = nd.gaussian_filter(snr, 1.0)
    pk = (sm == nd.maximum_filter(sm, 11)) & (sm > 25)
    ys, xs = np.nonzero(pk)
    order = np.argsort(-sm[ys, xs])
    out = []
    ny, nx = res.shape
    Y, X = np.mgrid[-6:7, -6:7]
    for i in order:
        y, x = ys[i], xs[i]
        if y < 8 or x < 8 or y > ny - 9 or x > nx - 9:
            continue
        if sat_mask[y - 6:y + 7, x - 6:x + 7].any():
            continue
        c = res[y - 6:y + 7, x - 6:x + 7].astype(float)
        try:
            p, _ = curve_fit(_g2, (X, Y), c.ravel(), p0=[c.max(), 0, 0, 1.5, 0], maxfev=400)
        except Exception:
            continue
        if not (0.5 < abs(p[3]) < 6 and abs(p[1]) < 3 and abs(p[2]) < 3):
            continue
        out.append(2.3548 * abs(p[3]))
        if len(out) >= nmax:
            break
    n = len(out)
    return (float(np.median(out)) if n else np.nan), n


# ---------------------------------------------------------------- trail detection
def find_trails(res, sg, fwhm_px, min_len=25.0, min_ratio=5.0, thr=3.0):
    snr = res / sg
    sm = nd.gaussian_filter(snr, 1.5)
    s_sm = 1.4826 * np.median(np.abs(sm - np.median(sm)))
    mask = sm > thr * s_sm
    B = 10                                   # exclude noisy edge rows and columns
    mask[:B, :] = mask[-B:, :] = False
    mask[:, :B] = mask[:, -B:] = False
    lab, n = nd.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return [], snr
    objs = nd.find_objects(lab)
    segs = []
    for i, sl in enumerate(objs):
        yy, xx = np.nonzero(lab[sl] == i + 1)
        if len(yy) < 15:
            continue
        yy = yy + sl[0].start
        xx = xx + sl[1].start
        w = np.clip(snr[yy, xx], 0, None) + 1e-3
        cx, cy = np.average(xx, weights=w), np.average(yy, weights=w)
        C = np.cov(np.vstack([xx - cx, yy - cy]), aweights=w)
        ev, evec = np.linalg.eigh(C)
        if ev[1] <= 0:
            continue
        L = np.sqrt(12 * ev[1])
        W = np.sqrt(12 * max(ev[0], 1e-6))
        if L < min_len or L / W < min_ratio:
            continue
        d = evec[:, 1]
        segs.append(dict(cx=cx, cy=cy, dx=d[0], dy=d[1], xx=xx, yy=yy))
    # merge segments on the same line
    m = len(segs)
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a in range(m):
        for b in range(a + 1, m):
            A, B = segs[a], segs[b]
            cosang = abs(A['dx'] * B['dx'] + A['dy'] * B['dy'])
            if cosang < np.cos(np.radians(3)):
                continue
            vx, vy = B['cx'] - A['cx'], B['cy'] - A['cy']
            if abs(-A['dy'] * vx + A['dx'] * vy) < 4:
                parent[find(a)] = find(b)
    groups = {}
    for a in range(m):
        groups.setdefault(find(a), []).append(a)
    trails = []
    for g in groups.values():
        xx = np.concatenate([segs[k]['xx'] for k in g])
        yy = np.concatenate([segs[k]['yy'] for k in g])
        w = np.clip(snr[yy, xx], 0, None) + 1e-3
        cx, cy = np.average(xx, weights=w), np.average(yy, weights=w)
        C = np.cov(np.vstack([xx - cx, yy - cy]), aweights=w)
        ev, evec = np.linalg.eigh(C)
        dx, dy = evec[:, 1]
        t = (xx - cx) * dx + (yy - cy) * dy
        t0, t1 = t.min(), t.max()
        trails.append(dict(cx=cx, cy=cy, dx=dx, dy=dy, t0=t0, t1=t1, nseg=len(g)))
    return trails, snr


def measure(trail, res, sg, sat, fwhm_px):
    """Box matched filter: sum within +/-hw of the trail axis and between t0 and t1 along it."""
    ny, nx = res.shape
    cx, cy, dx, dy, t0, t1 = (trail[k] for k in ('cx', 'cy', 'dx', 'dy', 't0', 't1'))
    hw = max(2.0, 1.0 * (fwhm_px if np.isfinite(fwhm_px) else 3.0))
    x0 = int(max(0, np.floor(min(cx + t0 * dx, cx + t1 * dx) - hw - 2)))
    x1 = int(min(nx, np.ceil(max(cx + t0 * dx, cx + t1 * dx) + hw + 3)))
    y0 = int(max(0, np.floor(min(cy + t0 * dy, cy + t1 * dy) - hw - 2)))
    y1 = int(min(ny, np.ceil(max(cy + t0 * dy, cy + t1 * dy) + hw + 3)))
    Y, X = np.mgrid[y0:y1, x0:x1]
    t = (X - cx) * dx + (Y - cy) * dy
    p = -(X - cx) * dy + (Y - cy) * dx
    inn = (t >= t0) & (t <= t1) & (np.abs(p) <= hw)
    sig = res[y0:y1, x0:x1][inn].sum()
    noise = np.sqrt((sg[y0:y1, x0:x1][inn] ** 2).sum())
    # profile width (FWHM): mean cross-section perpendicular to the axis
    prof_bins = np.arange(-8, 8.5, 0.5)
    band = (t >= t0) & (t <= t1) & (np.abs(p) <= 8)
    pv, pr = p[band], res[y0:y1, x0:x1][band]
    idx = np.digitize(pv, prof_bins)
    prof = np.array([pr[idx == k].mean() if np.any(idx == k) else 0 for k in range(1, len(prof_bins))])
    pc = 0.5 * (prof_bins[1:] + prof_bins[:-1])
    pp = np.clip(prof, 0, None)
    width = np.nan
    if pp.sum() > 0:
        mu = (pp * pc).sum() / pp.sum()
        width = 2.3548 * np.sqrt(max((pp * (pc - mu) ** 2).sum() / pp.sum(), 1e-6))
    satn = int(sat[y0:y1, x0:x1][inn].sum())
    L = t1 - t0
    return dict(
        x_start=round(cx + t0 * dx, 1), y_start=round(cy + t0 * dy, 1),
        x_end=round(cx + t1 * dx, 1), y_end=round(cy + t1 * dy, 1),
        length_px=round(L, 1), angle_deg=round(np.degrees(np.arctan2(dy, dx)) % 180, 2),
        width_fwhm_px=round(width, 2), box_halfwidth_px=round(hw, 2),
        flux_adu=round(sig, 0), snr_box=round(sig / noise, 1) if noise > 0 else np.nan,
        flux_per_px=round(sig / max(L, 1), 1), sat_px=satn,
        touches_edge=int(min(cx + t0 * dx, cx + t1 * dx) < 6 or max(cx + t0 * dx, cx + t1 * dx) > nx - 7 or
                         min(cy + t0 * dy, cy + t1 * dy) < 6 or max(cy + t0 * dy, cy + t1 * dy) > ny - 7))


def save_png(path, img, bg, sg, tr, m):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ny, nx = img.shape
    xs = [m['x_start'], m['x_end']]
    ys = [m['y_start'], m['y_end']]
    pad = 60
    x0, x1 = int(max(0, min(xs) - pad)), int(min(nx, max(xs) + pad))
    y0, y1 = int(max(0, min(ys) - pad)), int(min(ny, max(ys) + pad))
    c = (img[y0:y1, x0:x1] - bg[y0:y1, x0:x1]) / sg[y0:y1, x0:x1]
    v = np.arcsinh(np.clip(c, -3, 200) / 2)
    fig, ax = plt.subplots(figsize=(6, 6 * (y1 - y0) / max(x1 - x0, 1) + 0.6), dpi=110)
    ax.imshow(v, origin='upper', cmap='gray', vmin=-1, vmax=np.percentile(v, 99.8),
              extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
    ax.plot(xs, ys, 'r-', lw=0.6, alpha=0.5)
    ax.set_title(os.path.basename(path).replace('.png', '') + f"  L={m['length_px']} SNR={m['snr_box']}", fontsize=8)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--out', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--files', nargs='*', default=None)
    ap.add_argument('--min_len', type=float, default=25.0)
    ap.add_argument('--thr', type=float, default=3.0)
    ap.add_argument('--no_png', action='store_true')
    a = ap.parse_args()

    folder = os.path.abspath(a.folder)
    out = a.out or folder.rstrip('\\/') + '_scan'
    os.makedirs(os.path.join(out, 'png'), exist_ok=True)
    if a.files:
        files = [os.path.join(folder, f) for f in a.files]
    else:
        files = sorted(glob.glob(os.path.join(folder, '*.fit')) + glob.glob(os.path.join(folder, '*.fits')))
    if a.limit:
        files = files[:a.limit]
    log = open(os.path.join(out, 'scan_log.txt'), 'a', encoding='utf-8')
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} trail_scan {VERSION}  folder={folder}  n={len(files)} "
              f"min_len={a.min_len} thr={a.thr}\n")

    fcols = ['file', 'date_obs', 'exptime', 'xbin', 'objctra', 'objctdec', 'ccd_temp',
             'bg_median', 'noise_median', 'fwhm_px', 'n_fwhm_stars', 'n_trails', 'error']
    tcols = ['file', 'date_obs', 'trail_id', 'x_start', 'y_start', 'x_end', 'y_end', 'length_px', 'angle_deg',
             'width_fwhm_px', 'box_halfwidth_px', 'flux_adu', 'snr_box', 'flux_per_px', 'sat_px', 'touches_edge', 'nseg']
    fpath, tpath = os.path.join(out, 'frames.csv'), os.path.join(out, 'trails.csv')
    fw = open(fpath, 'w', newline='', encoding='utf-8-sig')
    tw = open(tpath, 'w', newline='', encoding='utf-8-sig')
    fcsv, tcsv = csv.DictWriter(fw, fcols), csv.DictWriter(tw, tcols)
    fcsv.writeheader(); tcsv.writeheader()

    t_start = time.time()
    ntr_all = 0
    for i, f in enumerate(files):
        name = os.path.basename(f)
        row = dict(file=name)
        try:
            with fits.open(f, memmap=False) as hd:
                h = hd[0].header
                img = hd[0].data.astype(np.float32)
            row.update(date_obs=h.get('DATE-OBS', ''), exptime=h.get('EXPTIME', ''), xbin=h.get('XBINNING', ''),
                       objctra=h.get('OBJCTRA', ''), objctdec=h.get('OBJCTDEC', ''), ccd_temp=h.get('CCD-TEMP', ''))
            bg, sg = bg_and_noise(img)
            res = img - bg
            sat = img >= SAT_ADU
            fwhm, nst = star_fwhm(res, res / sg, nd.binary_dilation(sat, iterations=3))
            trails, _ = find_trails(res, sg, fwhm, a.min_len, thr=a.thr)
            row.update(bg_median=round(float(np.median(bg)), 1), noise_median=round(float(np.median(sg)), 2),
                       fwhm_px=round(fwhm, 2) if np.isfinite(fwhm) else '', n_fwhm_stars=nst, n_trails=len(trails))
            for k, tr in enumerate(trails):
                m = measure(tr, res, sg, sat, fwhm)
                tcsv.writerow(dict(file=name, date_obs=row['date_obs'], trail_id=k + 1, nseg=tr['nseg'], **m))
                ntr_all += 1
                if not a.no_png:
                    save_png(os.path.join(out, 'png', name.replace('.fit', f'_t{k + 1}.png')), img, bg, sg, tr, m)
        except Exception as ex:
            row['error'] = repr(ex)[:200]
        fcsv.writerow(row)
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            fw.flush(); tw.flush()
            el = time.time() - t_start
            msg = f"{i + 1}/{len(files)}  trails={ntr_all}  {el:.0f}s  (ETA {el / (i + 1) * (len(files) - i - 1):.0f}s)"
            print(msg); log.write(msg + '\n'); log.flush()
    fw.close(); tw.close()
    log.write('done\n'); log.close()
    print('output:', out)


if __name__ == '__main__':
    main()
