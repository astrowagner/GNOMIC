#!/usr/bin/env python3
"""Measure fake companions injected by ``inject`` in one or more GNOMIC reductions.

For each reduction and aperture, the clean binned cube (``<dataset>_<side>_cube1_align_cen_clean_bin.fits``,
peak 1) and its angles are processed by classical ADI (median subtraction) and by full-frame
KLIP (``--klip``, default 10 and 20 modes, leave-one-out, over 20-195 px), derotated and median
combined. The derotation sign is the one that brings the companions together (it is chosen per
reduction and printed). Each injected companion (``work/inject.json``) is then measured at its
position at parallactic angle 0:

- ``flux``: sum within 0.5 FWHM, minus the median of a ring 1-2 FWHM around it, divided by the
  same sum on the reduction's clean median PSF (peak 1) times the injected contrast: the
  throughput (1 = all kept).
- ``snr``: that sum over the robust spread (1.4826 MAD) of the same sum in apertures spaced one
  FWHM around the ring at the same separation, leaving out the companion's own and the two next
  to it on each side.

Writes ``injection_recovery.csv`` (one row per reduction, aperture, method and companion) and
``injection_recovery.png`` to ``--out``.

Usage
-----
    python3 measure_injection.py /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219_inj \\
        /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219_inj_pca10 --out DIR [--klip 10 20]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce.inject import offsets  # noqa: E402

FWHM_DEFAULT = 26.5


def derotate(cube: np.ndarray, ang: np.ndarray, sign: float) -> np.ndarray:
    """Rotate each frame by sign x its angle (deg) about the center, NaN kept as NaN.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        Frames.
    ang : ndarray, shape (n,)
        Parallactic angles, deg.
    sign : float
        +1 or -1.

    Returns
    -------
    out : ndarray of float32, shape (n, ny, nx)
        Rotated frames (``scipy.ndimage.rotate``, linear, no reshape); pixels that take any
        NaN or fall outside are NaN.
    """
    from scipy.ndimage import rotate
    out = np.empty(cube.shape, np.float32)
    for q in range(cube.shape[0]):
        f = np.nan_to_num(cube[q], nan=0.0)
        m = ~np.isfinite(cube[q])
        r = rotate(f, sign * ang[q], reshape=False, order=1, cval=0.0)
        rm = rotate(m.astype(np.float32), sign * ang[q], reshape=False, order=1, cval=1.0) > 0.01
        r[rm] = np.nan
        out[q] = r
    return out


def klip(cube: np.ndarray, k: int, rin: float = 20.0, rout: float = 195.0) -> np.ndarray:
    """Full-frame KLIP residuals, each frame against all others.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        Frames.
    k : int
        KL modes.
    rin, rout : float, default 20, 195
        Annulus processed, px from the center.

    Returns
    -------
    res : ndarray of float32, shape (n, ny, nx)
        Residuals in the annulus (pixels finite in every frame), NaN elsewhere.
    """
    n, ny, nx = cube.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - nx // 2, yy - ny // 2)
    zone = (rr >= rin) & (rr < rout)
    X = cube[:, zone].astype(np.float64)
    good = np.all(np.isfinite(X), axis=0)
    Xg = X[:, good] - X[:, good].mean(1, keepdims=True)
    res = np.full(cube.shape, np.nan, np.float32)
    zi = np.flatnonzero(zone.ravel())[good]
    for q in range(n):
        ref = np.delete(Xg, q, axis=0)
        _, _, Vt = np.linalg.svd(ref, full_matrices=False)
        Z = Vt[:k]
        t = Xg[q]
        fr = np.full(ny * nx, np.nan, np.float32)
        fr[zi] = t - (t @ Z.T) @ Z
        res[q] = fr.reshape(ny, nx)
    return res


def ap_sum(img: np.ndarray, x: float, y: float, fwhm: float) -> float:
    """Sum within 0.5 FWHM of (x, y) minus the ring median (1-2 FWHM) times the pixel count.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image.
    x, y : float
        Center, px.
    fwhm : float
        FWHM, px.

    Returns
    -------
    s : float
        Background-subtracted sum; NaN when fewer than half the aperture pixels are finite.
    """
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - x, yy - y)
    ap = r < 0.5 * fwhm
    ring = (r >= fwhm) & (r < 2 * fwhm) & np.isfinite(img)
    v = img[ap]
    if np.isfinite(v).sum() < 0.5 * v.size or ring.sum() < 10:
        return float("nan")
    return float(np.nansum(v - np.median(img[ring])) * v.size / np.isfinite(v).sum())


def measure(img: np.ndarray, psf: np.ndarray, sources, fwhm: float) -> List[Dict]:
    """Throughput and S/N of each source in a derotated image (``ap_sum``, module docstring).

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Derotated, combined image, star at the center.
    psf : ndarray, shape (ny, nx)
        Median PSF, peak 1, at the center.
    sources : sequence of (sep, pa, contrast)
        Injected companions.
    fwhm : float
        FWHM, px.

    Returns
    -------
    rows : list of dict
        Per source: ``sep``, ``pa``, ``contrast``, ``throughput``, ``snr``.
    """
    ny, nx = img.shape
    cx, cy = nx // 2, ny // 2
    ref = ap_sum(psf, cx, cy, fwhm)
    out = []
    for (sep, pa, c), (dx, dy, _) in zip(sources, offsets(sources, 0.0)):
        f = ap_sum(img, cx + dx, cy + dy, fwhm)
        th0 = np.arctan2(dy, dx)
        nap = int(np.floor(2 * np.pi * sep / fwhm))
        noise = []
        for q in range(3, nap - 2):
            th = th0 + 2 * np.pi * q / nap
            noise.append(ap_sum(img, cx + sep * np.cos(th), cy + sep * np.sin(th), fwhm))
        noise = np.array([v for v in noise if np.isfinite(v)])
        sig = 1.4826 * np.median(np.abs(noise - np.median(noise))) if noise.size > 4 else float("nan")
        out.append({"sep": sep, "pa": pa, "contrast": c, "throughput": f / (ref * c),
                    "snr": f / sig if sig > 0 else float("nan")})
    return out


def main(argv: List[str]) -> int:
    """Measure every reduction given and write the table and figure.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 when an output exists or a reduction lacks its files.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reductions", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--klip", type=int, nargs="*", default=[10, 20])
    ap.add_argument("--fwhm", type=float, default=FWHM_DEFAULT)
    a = ap.parse_args(argv)
    from astropy.io import fits
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN pixels outside the processed annulus
    os.makedirs(a.out, exist_ok=True)
    names = [os.path.join(a.out, f) for f in ("injection_recovery.csv", "injection_recovery.png")]
    if any(os.path.exists(p) for p in names):
        print("outputs exist in --out; nothing written", file=sys.stderr)
        return 2
    rows = []
    for red in a.reductions:
        label = os.path.basename(os.path.normpath(red))
        inj = os.path.join(red, "work", "inject.json")
        if not os.path.exists(inj):
            settings = sorted(f for f in os.listdir(red) if f.startswith("settings_"))
            st = json.load(open(os.path.join(red, settings[-1])))
            inj = os.path.join(st["out_root"], st["dataset"] + st.get("seed_from", ""), "work", "inject.json")
        sources = json.load(open(inj))["sources"]
        summ = json.load(open(os.path.join(red, "summary.json")))
        ds = summ["dataset"]
        for side in summ["sides"]:
            cube = fits.getdata(os.path.join(red, f"{ds}_{side}_cube1_align_cen_clean_bin.fits")).astype(np.float32)
            ang = np.asarray(fits.getdata(os.path.join(red, f"{ds}_{side}_angles1_clean_bin.fits")), float).ravel()
            psf = np.asarray(fits.getdata(os.path.join(red, f"{ds}_{side}_cube1_align_cen_clean_median_PSF.fits")), float)
            methods = [("cADI", cube - np.nanmedian(cube, 0))] + [(f"KLIP{k}", klip(cube, k)) for k in a.klip]
            sign = None
            for name, res in methods:
                if sign is None:
                    best = []
                    for s in (+1.0, -1.0):
                        img = np.nanmedian(derotate(res, ang, s), 0)
                        best.append((np.nansum([m["throughput"] for m in measure(img, psf, sources, a.fwhm)]), s, img))
                    best.sort(key=lambda t: -t[0])
                    sign, img = best[0][1], best[0][2]
                    print(f"{label} {side}: derotation sign {sign:+.0f} (throughput sums {best[0][0]:.2f} vs {best[1][0]:.2f})")
                else:
                    img = np.nanmedian(derotate(res, ang, sign), 0)
                for m in measure(img, psf, sources, a.fwhm):
                    rows.append(dict(m, reduction=label, side=side, method=name, frames=cube.shape[0]))
    with open(names[0], "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["reduction", "side", "method", "frames", "sep", "pa", "contrast", "throughput", "snr"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['reduction']:>32} {r['side']} {r['method']:>7}  sep {r['sep']:5.0f}  contrast {r['contrast']:.1e}  "
              f"throughput {r['throughput']:.2f}  S/N {r['snr']:6.1f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reds = list(dict.fromkeys(r["reduction"] for r in rows))
    meths = list(dict.fromkeys(r["method"] for r in rows))
    sides = list(dict.fromkeys(r["side"] for r in rows))
    cm = plt.get_cmap("viridis")
    fig, axs = plt.subplots(2, len(sides), figsize=(7.2, 5.6), constrained_layout=True, squeeze=False)
    for j, side in enumerate(sides):
        for i, key in enumerate(("throughput", "snr")):
            ax = axs[i, j]
            for q, red in enumerate(reds):
                for m, meth in enumerate(meths):
                    rr = sorted([r for r in rows if r["reduction"] == red and r["side"] == side and r["method"] == meth],
                                key=lambda r: r["sep"])
                    ax.plot([r["sep"] for r in rr], [r[key] for r in rr], ("o-", "s--", "^:")[q % 3],
                            color=cm(0.1 + 0.8 * m / max(len(meths) - 1, 1)), ms=3, lw=1,
                            label=f"{meth}, {red}")
            ax.set_xlabel("Separation (px)")
            ax.set_ylabel("Throughput" if key == "throughput" else "S/N")
            ax.set_title(f"{side}: {'Throughput' if key == 'throughput' else 'S/N'}", loc="left")
            for s in ax.spines.values():
                s.set_visible(True)
    axs[0, 0].legend(fontsize=5, loc="best")
    fig.suptitle("Injected Companions: Throughput and S/N by Background", fontsize=9)
    fig.savefig(names[1], dpi=200)
    plt.close(fig)
    print(f"wrote {names[0]} and {names[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
