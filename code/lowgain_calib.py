#!/usr/bin/env python3
"""Measure gain, read noise, zero level and saturation of GNOMIC in low gain from sky exposures.

Usage
-----
    python3 lowgain_calib.py --data PATTERN --steps STEPS.json --badpix MASK.fits [MASK.fits ...] --region MASK.npz --out DIR

``PATTERN`` holds a format field for the file number, such as ``raw/GNOMIC_UT20261227_{:05d}.fits``. ``STEPS.json`` lists the steps:
``[{"set": "in", "files": [a, b], "use": true}, ...]`` with ``set`` for the state of the field stops and ``use`` false for a step
that is only looked at, not fitted (saturated ones). The low-gain darks clip at zero, so the zero level of each pixel comes from a
straight line of level against exposure time.

Outputs
-------
lowgain_calib.npz
    ``quadrant`` (1, 2, 5, 6), ``gain`` (e-/ADU), ``read_noise`` (e-) and their errors ``gain_err`` and ``read_err``, ``zero``
    (shape (2048, 2048), ADU, NaN where not measured) and ``rate`` (shape (sets, 2048, 2048), ADU/s).
lowgain_calib.json
    Every number printed: steps, photon transfer, zero levels, drift between repeated steps, linearity and saturation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
QUADS = (1, 2, 5, 6)


def read_step(args: Tuple[List[str], np.ndarray]) -> Dict:
    """Read one step: mean level and variance between neighboring images of every pixel (worker).

    Parameters
    ----------
    args : tuple
        ``(paths, quad)`` with ``quad`` the readout quadrant of each detector pixel, shape (2048, 2048), 0 for pixels to ignore.

    Returns
    -------
    r : dict
        ``mean`` and ``var`` (shape (2048, 2048), ADU and ADU^2 of a single frame; NaN outside the subframe; ``var`` is scaled so
        that its median over equal pixels is right), ``images``,
        ``coadd``, ``exptime`` (s), ``period`` (s) and ``track`` (median level of each file, ADU).

    Notes
    -----
    The median difference of each quadrant is subtracted from every difference image first, so that steps shared by a whole
    quadrant and the drift of the sky do not count as noise.
    """
    from gnomic_reduce.fitsio import iter_frames, place, read_layout
    paths, quad = args
    total = sq = None
    n = m = 0
    track = []
    for p in paths:
        lay = read_layout(p)
        coadd = max(1, int(lay.card("GCOADD", 1) or 1))
        last = None
        here = []
        for _, f in iter_frames(lay):
            f = f.astype(np.float32)
            if total is None:
                total, sq = np.zeros(f.shape), np.zeros(f.shape)
                q = quad[lay.y0:lay.y0 + f.shape[0], lay.x0:lay.x0 + f.shape[1]]
                groups = [q == k for k in QUADS]
            total += f
            n += 1
            here.append(float(np.median(f[q > 0][::50])))
            if last is not None:
                d = f - last
                for g in groups:
                    if g.any():
                        d[g] -= np.median(d[g][::7])
                sq += d ** 2
                m += 1
            last = f
        track.append(float(np.median(here)))
    mean, var = place((total / n).astype(np.float32), lay), place((sq / m / 2 * coadd).astype(np.float32), lay)
    # images are stored in steps of BSCALE, which adds a little variance to each image
    var = var - lay.bscale ** 2 / 12 * coadd
    # medians over pixels are taken later: scale so that the median, not the mean, of the scattered variances is right. m differences
    # of neighbors, each image used twice, scatter like 2 m / 3 independent ones
    var = var / (1 - 2 / (9 * (2 * m / 3))) ** 3
    return dict(mean=mean, var=var, images=n, coadd=coadd, exptime=float(lay.card("EXPTIME")), period=float(lay.card("FRAMETIM")), track=track)


def line(t: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit v = zero + rate t in every pixel, weighting each step by 1/t^2 (the sky's drift is proportional to the light).

    Parameters
    ----------
    t : ndarray, shape (m,)
        Exposure times, s.
    v : ndarray, shape (m, ...)
        Levels, ADU.

    Returns
    -------
    zero, rate : ndarray, shape (...)
        ADU and ADU/s.
    """
    w = 1 / t ** 2
    tm = (w * t).sum() / w.sum()
    vm = np.tensordot(w, v, 1) / w.sum()
    rate = np.tensordot(w * (t - tm), v - vm, 1) / (w * (t - tm) ** 2).sum()
    return vm - rate * tm, rate


def transfer(sig: np.ndarray, var: np.ndarray) -> Tuple[float, float, List[List[float]]]:
    """Fit variance = signal / gain + read variance through medians in bins of signal.

    Parameters
    ----------
    sig, var : ndarray, shape (n,)
        Signal above the zero level (ADU) and variance of one frame (ADU^2) of all pixels and steps.

    Returns
    -------
    gain : float
        e-/ADU.
    read : float
        Read noise, e-; negative when the fitted read variance is.
    bins : list of list of float
        Median signal, median variance and number of pixels per bin.
    """
    e = np.percentile(sig, np.linspace(0.5, 99.5, 31))
    rows = []
    for a, b in zip(e[:-1], e[1:]):
        k = (sig >= a) & (sig < b)
        if k.sum() > 300:
            rows.append([float(np.median(sig[k])), float(np.median(var[k])), int(k.sum())])
    x, y, _ = np.array(rows).T
    w = 1 / y                                        # equal relative errors
    A = np.c_[x, np.ones(len(x))] * w[:, None]
    slope, off = np.linalg.lstsq(A, y * w, rcond=None)[0]
    return float(1 / slope), float(np.sign(off) * np.sqrt(abs(off)) / slope), rows


def main(argv: Sequence[str]) -> int:
    """Read the steps, fit, print and write.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 when done.
    """
    from astropy.io import fits
    from gnomic_reduce.layout import quadrant_map
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="path of the files with a format field for the number")
    ap.add_argument("--steps", required=True, help="JSON list of steps")
    ap.add_argument("--badpix", nargs="+", required=True, help="bad-pixel masks; LOW_CLIP (bit 1) is not used, those pixels work in light")
    ap.add_argument("--region", required=True, help="region mask, .npz with 'full'")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top", type=float, default=16300.0, help="mean level above which a pixel counts as clipped at the top, ADU")
    ap.add_argument("--linear", type=float, default=13000.0, help="highest mean level used in the fits, ADU")
    a = ap.parse_args(argv)
    with open(a.steps) as fh:
        steps = json.load(fh)
    quad = np.asarray(quadrant_map()).astype(int)
    ok = np.load(a.region)["full"] == 0
    for m in a.badpix:
        ok &= (fits.getdata(m).astype(np.uint32) & ~np.uint32(1)) == 0
    quad = np.where(ok, quad, 0)
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, 24))) as ex:
        R = list(ex.map(read_step, [([a.data.format(i) for i in range(s["files"][0], s["files"][1] + 1)], quad) for s in steps]))
    info: Dict = dict(steps=[], sets={}, transfer={}, saturation={})
    med = lambda v: {str(q): float(np.nanmedian(v[quad == q])) for q in QUADS}
    for s, r in zip(steps, R):
        k = quad > 0
        info["steps"].append(dict(**s, exptime_ms=round(r["exptime"] * 1e3, 2), period_ms=round(r["period"] * 1e3, 2), images=r["images"], coadd=r["coadd"], level=med(r["mean"]),
                                  first_file=r["track"][0], last_file=r["track"][-1], clipped_top_percent=float(100 * (r["mean"][k] > a.top).mean()),
                                  near_zero_percent=float(100 * (r["mean"][k] < 20).mean())))
        print(info["steps"][-1], flush=True)
    names = list(dict.fromkeys(s["set"] for s in steps))
    zeros, rates, fits_ = {}, {}, {}
    for n in names:
        i = [j for j, s in enumerate(steps) if s["set"] == n and s.get("use", True)]
        t, v = np.array([R[j]["exptime"] for j in i]), np.array([R[j]["mean"] for j in i], np.float64)
        v[:, ~np.all((v > 20) & (v < a.linear), axis=0)] = np.nan
        zeros[n], rates[n] = line(t, v)
        left = v - (zeros[n] + rates[n] * t[:, None, None])
        fits_[n] = (i, t, v)
        info["sets"][n] = dict(steps_ms=[round(q * 1e3, 1) for q in t], zero=med(zeros[n]), rate=med(rates[n]), pixels=int(np.isfinite(zeros[n][quad > 0]).sum()),
                               residual_percent_of_light=[round(float(100 * np.nanmedian((left[j] / (rates[n] * t[j]))[quad > 0])), 3) for j in range(len(t))])
        print(n, info["sets"][n], flush=True)
    if len(names) > 1:
        d = (zeros[names[1]] - zeros[names[0]])
        info["zero_difference"] = dict(median=med(d), scatter=float(1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d[quad > 0]))[quad > 0])))
        print("zero,", names[1], "minus", names[0], info["zero_difference"], flush=True)
    z = np.nanmean(np.stack([np.where(quad > 0, zeros[n], np.nan) for n in names]), axis=0)
    gain, read, gerr, rerr = [], [], [], []
    for q in QUADS:
        each = {}
        for label, use in [("all", names)] + [(n, [n]) for n in names]:
            sig, var = [], []
            for n in use:
                i, t, v = fits_[n]
                for j in i:
                    k = (quad == q) & np.isfinite(z) & np.isfinite(R[j]["var"]) & (R[j]["mean"] < a.linear) & (R[j]["mean"] > 100)
                    sig.append((R[j]["mean"] - z)[k])
                    var.append(R[j]["var"][k])
            each[label] = transfer(np.concatenate(sig), np.concatenate(var))
        gain.append(each["all"][0])
        read.append(each["all"][1])
        gerr.append(float(np.ptp([each[n][0] for n in names]) / 2))
        rerr.append(float(np.ptp([each[n][1] for n in names]) / 2))
        info["transfer"][str(q)] = {k: dict(gain=round(v[0], 1), read_noise=round(v[1], 1)) for k, v in each.items()}
        info["transfer"][str(q)]["bins"] = each["all"][2]
        print(f"Q{q}:", {k: v for k, v in info["transfer"][str(q)].items() if k != "bins"}, flush=True)
    # saturation: measured level against the one expected from the line, in the brightest step
    j = int(np.argmax([np.nanmedian(r["mean"][quad > 0]) for r in R]))
    n = steps[j]["set"]
    want = zeros[n] + rates[n] * R[j]["exptime"]
    for q in QUADS:
        k = (quad == q) & np.isfinite(want)
        rows = []
        for lo in range(6000, 22000, 1000):
            m = k & (want >= lo) & (want < lo + 1000)
            if m.sum() > 200:
                rows.append([lo + 500, float(np.median(R[j]["mean"][m])), float(np.median(R[j]["mean"][m] / want[m])), float(np.median(R[j]["var"][m])), int(m.sum())])
        top = R[j]["mean"][k & (want > 18000)]
        info["saturation"][str(q)] = dict(step=j, expected_measured_ratio_variance_pixels=rows, plateau_percentiles_5_50_95=np.percentile(top, [5, 50, 95]).round(0).tolist() if top.size > 200 else None)
        print(f"Q{q} saturation:", json.dumps(info["saturation"][str(q)]), flush=True)
    np.savez_compressed(os.path.join(a.out, "lowgain_calib.npz"), quadrant=np.array(QUADS), gain=np.array(gain), read_noise=np.array(read), gain_err=np.array(gerr), read_err=np.array(rerr),
                        zero=z.astype(np.float32), rate=np.stack([rates[n] for n in names]).astype(np.float32), sets=np.array(names))
    with open(os.path.join(a.out, "lowgain_calib.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
