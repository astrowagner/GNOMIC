#!/usr/bin/env python3
"""Measure the star in every coadd of a finished reduction, with its place in the visit to a nod position.

Usage
-----
    python3 star_quality.py REDUCTION OUT_CSV [WORKERS]

REDUCTION is a ``reduce-gnomic`` output folder that still has its ``work`` folder (cuts and states). Coadds are only read.

Writes OUT_CSV, one row per coadd and aperture with a star at a main position:

side, nod, idx, t_s
    Aperture, nod position ("A" is the smaller X), coadd, and mid-time in seconds.
visit, since_s, until_s
    Visit to the nod position, counted from 0, and the seconds from its first coadd and to its last one.
x, y, dx, dy
    Star position in the frame, px, and its offset from the visit's median.
flux, peak, core, corr, width
    Light within 40 px, smoothed peak, share of that light within 13 px, correlation with the nod's median PSF within 40 px after
    centering, and rms radius of the light within 40 px, px.
sigma, used
    Noise of the subtracted coadd, ADU, and whether the products hold the coadd.
"""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

HALF, GAP_S = 60, 20.0


def measure(args):
    """Measure one block of coadds of one aperture.

    Parameters
    ----------
    args : tuple
        ``(path, n, r, idx)``: the cut memmap, its number of coadds, the half size of a cut in px, and the coadds.

    Returns
    -------
    rows : list of tuple
        Coadd, center x and y in the cut, flux, peak, core share and rms radius.
    stamps : ndarray, shape (len(idx), 81, 81)
        The images centered, float32.
    """
    path, n, r, idx = args
    mm = np.memmap(path, np.float32, "r", shape=(n, 2 * r, 2 * r))
    g = np.arange(-40, 41, dtype=float)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    rr = np.hypot(yy, xx)
    rows, stamps = [], []
    for i in idx:
        im = np.array(mm[i, r - HALF:r + HALF, r - HALF:r + HALF], float)
        ok = np.isfinite(im)
        if ok.mean() < 0.9:
            continue
        im = np.where(ok, im, np.median(im[ok]))
        sm = gaussian_filter(im, 4)
        cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
        for _ in range(6):
            y0, x0 = max(int(round(cy)) - 15, 0), max(int(round(cx)) - 15, 0)
            b = np.clip(sm[y0:y0 + 31, x0:x0 + 31] - 0.3 * sm.max(), 0, None)
            if b.sum() <= 0:
                break
            q, p = np.indices(b.shape)
            cy, cx = y0 + (q * b).sum() / b.sum(), x0 + (p * b).sum() / b.sum()
        s = map_coordinates(im, [cy + yy, cx + xx], order=1, mode="nearest")
        s = s - np.median(s[(rr > 36) & (rr <= 40)])
        d = rr <= 40
        flux = s[d].sum()
        rows.append((int(i), cx + r - HALF, cy + r - HALF, flux, gaussian_filter(s, 2)[40, 40], s[rr <= 13].sum() / flux,
                     np.sqrt(max((np.clip(s, 0, None) * rr ** 2)[d].sum() / np.clip(s, 0, None)[d].sum(), 0))))
        stamps.append(s.astype(np.float32))
    return rows, np.array(stamps, np.float32).reshape(-1, 81, 81)


def main():
    """Measure both apertures and write the table."""
    red, out, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2
    with open(os.path.join(red, "coadds.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    with open(os.path.join(red, "summary.json")) as fh:
        summ = json.load(fh)
    with open(os.path.join(red, "work", "state_background.json")) as fh:
        diag = json.load(fh)["diag"]
    n, t = len(rows), np.array([float(q["t_mid_s"]) for q in rows])
    stars, why, sig = ([json.loads(q[c]) for q in rows] for c in ("stars", "why", "resid_sigma"))
    yy, xx = np.meshgrid(np.arange(-40, 41), np.arange(-40, 41), indexing="ij")
    disk = np.hypot(yy, xx) <= 40
    with open(out, "x", newline="") as fh, ProcessPoolExecutor(workers) as ex:
        w = csv.writer(fh)
        w.writerow("side nod idx t_s visit since_s until_s x y dx dy flux peak core corr width sigma used".split())
        for k, side in enumerate(("SX", "DX")):
            path = os.path.join(red, "work", f"cut_{side}.f32")
            r = int(round(np.sqrt(os.path.getsize(path) / 4 / n) / 2))
            ok = [i for i in range(n) if why[i][k] == "ok" and diag[i]["status_sides"][k] == "ok"]
            split = 0.5 * (min(m[0] for m in summ["main_positions"][k]) + max(m[0] for m in summ["main_positions"][k]))
            nod = {i: "A" if stars[i][k][0] < split else "B" for i in ok}
            visit, v = {}, -1
            for a, i in enumerate(ok):
                if a == 0 or nod[i] != nod[ok[a - 1]] or t[i] - t[ok[a - 1]] > GAP_S:
                    v += 1
                visit[i] = v
            used = set()
            for name, s in summ["sides"].items():
                if name.startswith(side):
                    used |= set(s["kept_coadds"])
            res, st = [], []
            for a, b in ex.map(measure, [(path, n, r, ok[j:j + 100]) for j in range(0, len(ok), 100)]):
                res += a
                st.append(b)
            st = np.concatenate(st)
            nods = np.array([nod[q[0]] for q in res])
            corr = np.zeros(len(res))
            for m in "AB":
                ref = np.median(st[nods == m] / np.array([q[3] for q in res])[nods == m][:, None, None], axis=0)[disk]
                corr[nods == m] = [np.corrcoef(ref, s[disk])[0, 1] for s in st[nods == m]]
            byv = {}
            for a, q in enumerate(res):
                byv.setdefault(visit[q[0]], []).append(a)
            for v, aa in byv.items():
                ii = [res[a][0] for a in aa]
                fx = np.array([diag[res[a][0]]["cut0"][k][0] + res[a][1] for a in aa])
                fy = np.array([diag[res[a][0]]["cut0"][k][1] + res[a][2] for a in aa])
                members = [i for i in ok if visit[i] == v]
                for a, i, x, y in zip(aa, ii, fx, fy):
                    q = res[a]
                    w.writerow([side, nod[i], i, t[i], v, round(t[i] - t[members[0]], 2), round(t[members[-1]] - t[i], 2), round(x, 3), round(y, 3),
                                round(x - np.median(fx), 3), round(y - np.median(fy), 3), round(q[3], 1), round(q[4], 3), round(q[5], 5),
                                round(corr[a], 6), round(q[6], 3), sig[i][k], int(i in used)])
            print(side, len(ok), "measured", len(res), "visits", v + 1, flush=True)


if __name__ == "__main__":
    main()
