#!/usr/bin/env python3
"""Make a bad-pixel mask for low gain from sky and dark files.

In low gain good pixels read zero in the dark, so a dark shows only the stuck ones, and the zero level and response of the others
come from the sky. Each pixel's level is fitted with a straight line against the level of its neighborhood, over sky files of several
exposure times. The neighborhood takes the place of the exposure time, so clouds between or during the files do no harm. The slope and the scatter are then
compared with the median of the good pixels around, so the edge of a field stop, also one that moved between the files, is not taken for
a line of bad pixels.

Usage
-----
    python3 make_lowgain_badpix.py --sky DIR --darks DIR --out DIR --tag UT20261231 [--workers 4] [--compare MASK.fits]

``--sky`` and ``--darks`` are folders of GNOMIC files with one subframe. ``--compare`` is an earlier DETECTOR_XY mask. The run stops if
the mask exists already.

Outputs (in ``--out``)
----------------------
gnomic_badpix_<tag>.fits
    Bit mask, uint16, shape (2048, 2048), detector X/Y, 0 = good, with the bits of ``gnomic_reduce.badpix``: 4 HIGH_DARK (dark above
    ``--dark-adu``), 16 NOISY (noise between neighboring images of the calmest sky file above ``--nsig`` robust sigma), 32 LOW_RESP,
    64 HIGH_RESP (slope of the fit over that of the pixels around), 128 UNSTABLE (scatter about the fit above ``--nsig`` robust sigma and
    ``--rms-ratio`` times that of the pixels around). Zero outside the subframe. Where the sky level varies by less than ``--min-range``,
    and in the border of ``--margin`` px around the rest, pixels are judged by the dark alone.
lowgain_response_<tag>.fits
    float32, shape (3, 2048, 2048): slope over that of the pixels around, intercept (ADU) and rms scatter about the fit (ADU); NaN where not measured.
badpix_<tag>.png, badpix_<tag>.json
    Figure and numbers: shares per flag and quadrant, thresholds, files, comparison.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
QUADS = (1, 2, 5, 6)


def read_file(args: Tuple[str, int]) -> Dict:
    """Average a file's images in blocks and measure the noise between neighboring images (worker).

    Parameters
    ----------
    args : tuple
        ``(path, block)``: the file and the images per block, 0 for one block of all images. A last block under half that size is left out.

    Returns
    -------
    r : dict
        ``means`` (float32, shape (blocks, ny, nx), ADU), ``var`` (float32, shape (ny, nx), ADU^2: half the mean squared difference of
        neighboring images, each less its median over the frame), ``origin`` (x0, y0), ``exptime`` (s) and ``name``.
    """
    from gnomic_reduce.fitsio import iter_frames, read_layout
    path, block = args
    lay = read_layout(path)
    block = block or lay.nframes
    means, acc, n, last, dv, nd = [], None, 0, None, 0.0, 0
    for i, f in iter_frames(lay):
        acc = f.astype(np.float64) if acc is None else acc + f
        n += 1
        if last is not None:
            d = f - last
            d -= np.median(d[::8, ::8])
            dv = dv + d.astype(np.float64) ** 2
            nd += 1
        last = f
        if n == block or (i == lay.nframes - 1 and 2 * n >= block):
            means.append((acc / n).astype(np.float32))
            acc, n = None, 0
    return {"means": np.array(means), "var": (dv / (2 * max(nd, 1))).astype(np.float32), "origin": (lay.x0, lay.y0),
            "exptime": float(lay.card("EXPTIME")), "name": os.path.basename(path)}


def neighborhood(img: np.ndarray, good: np.ndarray, quad: np.ndarray, sigma: float) -> np.ndarray:
    """Weighted mean of the good pixels around every pixel, within its quadrant.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image, ADU.
    good : ndarray of bool, shape (ny, nx)
        Pixels to use.
    quad : ndarray of int, shape (ny, nx)
        Readout quadrant; the gain steps between quadrants.
    sigma : float
        Sigma of the Gaussian weight, px.

    Returns
    -------
    m : ndarray, shape (ny, nx)
        NaN where the good pixels hold under 5% of the weight.
    """
    out = np.full(img.shape, np.nan)
    for q in np.unique(quad):
        s = quad == q
        w = ndimage.gaussian_filter((good & s).astype(np.float64), sigma, mode="constant")
        v = ndimage.gaussian_filter(np.where(good & s, img, 0.0).astype(np.float64), sigma, mode="constant")
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s] = np.where(w > 0.05, v / w, np.nan)[s]
    return out


def fit(y: np.ndarray, x: np.ndarray, use: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a straight line to every pixel.

    Parameters
    ----------
    y, x : ndarray, shape (n, ny, nx)
        Level of the pixel and of its neighborhood, ADU.
    use : ndarray of bool, shape (n, ny, nx)
        Points to use.

    Returns
    -------
    slope, zero, rms : ndarray, shape (ny, nx)
        Slope, intercept (ADU) and rms residual (ADU). NaN with fewer than 5 points.
    """
    n = use.sum(0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = np.where(use, x, 0).sum(0) / n, np.where(use, y, 0).sum(0) / n
        sxx = np.where(use, (x - mx) ** 2, 0).sum(0)
        sxy = np.where(use, (x - mx) * (y - my), 0).sum(0)
        slope = sxy / sxx
        zero = my - slope * mx
        rms = np.sqrt(np.where(use, (y - zero - slope * x) ** 2, 0).sum(0) / (n - 2))
    for a in (slope, zero, rms):
        a[n < 5] = np.nan
    return slope, zero, rms


def local_median(v: np.ndarray, good: np.ndarray, half: int) -> np.ndarray:
    """Median of the good pixels in a square around every pixel.

    Parameters
    ----------
    v : ndarray, shape (ny, nx)
        Values.
    good : ndarray of bool, shape (ny, nx)
        Pixels to use.
    half : int
        Half width of the square, px; it is ``2 * half + 1`` wide.

    Returns
    -------
    m : ndarray, shape (ny, nx)
        NaN where the square holds no good pixel.
    """
    w = 2 * half + 1
    a = np.pad(np.where(good, v, np.nan).astype(np.float32), half, constant_values=np.nan)
    view = np.lib.stride_tricks.sliding_window_view(a, (w, w))
    out = np.empty(v.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(0, len(out), 16):
            out[i:i + 16] = np.nanmedian(view[i:i + 16].reshape(-1, v.shape[1], w * w), axis=2)
    return out


def cut(v: np.ndarray, sel: np.ndarray, nsig: float) -> float:
    """Median plus ``nsig`` robust sigma (1.4826 times the median absolute deviation) of ``v`` over ``sel``."""
    m = float(np.median(v[sel]))
    return m + nsig * 1.4826 * float(np.median(np.abs(v[sel] - m)))


def main(argv: Sequence[str]) -> int:
    """Make the mask.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when done.
    """
    from astropy.io import fits
    from gnomic_reduce import badpix
    from gnomic_reduce.layout import quadrant_map
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sky", required=True)
    ap.add_argument("--darks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compare")
    ap.add_argument("--block", type=int, default=25, help="images averaged per point of the fits")
    ap.add_argument("--sigma", type=float, default=8.0, help="neighborhood, px")
    ap.add_argument("--dark-adu", type=float, default=500.0, help="a pixel above this in the dark is bad; good ones read 0")
    ap.add_argument("--low-resp", type=float, default=0.7)
    ap.add_argument("--high-resp", type=float, default=1.4)
    ap.add_argument("--nsig", type=float, default=7.0)
    ap.add_argument("--top", type=float, default=0.8, help="highest neighborhood level fitted, share of the quadrant's saturation level")
    ap.add_argument("--min-range", type=float, default=800.0, help="least range of the neighborhood level for a fit, ADU")
    ap.add_argument("--margin", type=int, default=15, help="border of that area judged by the dark alone, px")
    ap.add_argument("--rms-ratio", type=float, default=3.0, help="UNSTABLE needs this many times the scatter of the pixels around")
    ap.add_argument("--half", type=int, default=4, help="half width of the square of pixels around, px")
    a = ap.parse_args(argv)
    target = os.path.join(a.out, f"gnomic_badpix_{a.tag}.fits")
    if os.path.exists(target):
        raise FileExistsError(target)
    os.makedirs(a.out, exist_ok=True)
    skies, darks = (sorted(glob.glob(os.path.join(d, "GNOMIC_*.fits"))) for d in (a.sky, a.darks))
    if len(skies) < 3 or not darks:
        raise SystemExit(f"{len(skies)} sky and {len(darks)} dark files; need 3 and 1")
    with ProcessPoolExecutor(a.workers) as ex:
        S, D = list(ex.map(read_file, [(p, a.block) for p in skies])), list(ex.map(read_file, [(p, 0) for p in darks]))
    x0, y0 = S[0]["origin"]
    shape = S[0]["means"].shape[1:]
    if any(r["origin"] != (x0, y0) or r["means"].shape[1:] != shape for r in S + D):
        raise SystemExit("the files have different subframes")
    sl = (slice(y0, y0 + shape[0]), slice(x0, x0 + shape[1]))
    quad = quadrant_map()[sl]
    dark = np.median([r["means"][0] for r in D], axis=0)
    y = np.concatenate([r["means"] for r in S])
    bits = np.zeros(shape, np.uint16)
    bits[dark > a.dark_adu] |= badpix.BITS["HIGH_DARK"]
    sat = {q: float(np.percentile(dark[(quad == q) & (dark > a.dark_adu)], 90)) for q in QUADS}      # where stuck pixels sit
    limit = np.zeros(shape)
    for q in QUADS:
        limit[quad == q] = a.top * sat[q]
    info: Dict = {"saturation_adu": sat, "points": int(len(y)), "thresholds": {k: getattr(a, k) for k in
                  ("dark_adu", "low_resp", "high_resp", "nsig", "sigma", "top", "min_range", "margin", "rms_ratio", "half", "block")}, "cuts": {}}
    calm = min(S, key=lambda r: float(np.median(r["var"][bits == 0])))       # moving clouds look like noise
    info["noise_from"] = calm["name"]
    good = bits == 0
    for turn in range(3):                                           # neighborhoods from good pixels only, so repeat with the new flags
        x = np.array([neighborhood(im, good, quad, a.sigma) for im in y])
        use = np.isfinite(x) & (x < limit) & (x > 100)               # not where good pixels clip at zero
        span = np.where(use, x, -np.inf).max(0) - np.where(use, x, np.inf).min(0)
        field = ndimage.binary_opening(span >= a.min_range, iterations=5)
        lit = ndimage.binary_erosion(field, iterations=a.margin)      # the squares are one-sided at the border
        slope, zero, rms = fit(y, x, use)
        slope /= np.where(field, local_median(slope, good & field, a.half), np.nan)
        around = local_median(rms, good & field, a.half)
        noise = np.sqrt(calm["var"])
        bits &= badpix.BITS["HIGH_DARK"]
        ok = lit & np.isfinite(slope)
        bits[lit & ~np.isfinite(slope)] |= badpix.BITS["LOW_RESP"]
        bits[ok & (slope < a.low_resp)] |= badpix.BITS["LOW_RESP"]
        bits[ok & (slope > a.high_resp)] |= badpix.BITS["HIGH_RESP"]
        for q in QUADS:
            sel = ok & (quad == q) & (bits == 0)
            for name, v in (("UNSTABLE", rms), ("NOISY", noise)):
                c = cut(v, sel, a.nsig)
                info["cuts"][f"{name}_Q{q}"] = c
                bad = ok & (quad == q) & (v > c)
                bits[bad & (v > a.rms_ratio * around) if name == "UNSTABLE" else bad] |= badpix.BITS[name]
        good = bits == 0
        print(f"pass {turn + 1}: {100 * (~good[lit]).mean():.2f}% of the lit field is bad", flush=True)
    full = np.zeros((2048, 2048), np.uint16)
    full[sl] = bits
    info["lit_share_of_subframe"] = float(lit.mean())
    info["bad_share_of_lit_field"] = {**{f"Q{q}": float((bits[lit & (quad == q)] != 0).mean()) for q in QUADS}, "all": float((bits[lit] != 0).mean())}
    info["flags_share_of_lit_field"] = {k: float(((bits[lit] & b) != 0).mean()) for k, b in badpix.BITS.items()}
    info["zero_adu"] = {f"Q{q}": float(np.median(zero[lit & good & (quad == q)])) for q in QUADS}
    if a.compare:
        old = (fits.getdata(a.compare)[sl].astype(int) & 65534) != 0
        o, m = old[lit], bits[lit] != 0
        info["compare"] = {"file": os.path.basename(a.compare), "bad_both": float((o & m).mean()), "bad_new_only": float((m & ~o).mean()),
                           "bad_old_only": float((o & ~m).mean())}
    info["files"] = [r["name"] for r in S + D]
    h = fits.Header()
    h["ARRANGE"] = "DETECTOR_XY"
    h["PIXGAIN"] = "LOW"
    for k, b in badpix.BITS.items():
        h[f"BIT{b}"] = k
    r = np.full((3, 2048, 2048), np.nan, np.float32)
    r[(slice(None),) + sl] = np.where(lit, np.array([slope, zero, rms]), np.nan)
    hr = fits.Header([("ARRANGE", "DETECTOR_XY"), ("PLANE1", "slope"), ("PLANE2", "intercept, ADU"), ("PLANE3", "rms, ADU")])
    fits.PrimaryHDU(r, header=hr).writeto(os.path.join(a.out, f"lowgain_response_{a.tag}.fits"), overwrite=True)
    fits.PrimaryHDU(full, header=h).writeto(target)
    with open(os.path.join(a.out, f"badpix_{a.tag}.json"), "w") as fh:
        json.dump(info, fh, indent=1)

    import csv
    rows = badpix.counts(full)
    with open(os.path.join(a.out, f"badpix_counts_{a.tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for p, v, t, lo, hi in ((ax[0], np.where(lit, slope, np.nan), "Response", 0.6, 1.5), (ax[1], np.where(lit, rms, np.nan), "Scatter About the Fit (ADU)", 0, 40),
                            (ax[2], bits != 0, "Bad Pixels", 0, 1)):
        i = p.imshow(v, origin="lower", cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
        p.set(title=t, xlabel="X in the Subframe (px)", ylabel="Y in the Subframe (px)")
        fig.colorbar(i, ax=p, shrink=0.8)
    fig.savefig(os.path.join(a.out, f"badpix_{a.tag}.png"), dpi=110)
    print(json.dumps({k: v for k, v in info.items() if k != "files"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
