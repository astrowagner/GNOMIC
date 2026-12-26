#!/usr/bin/env python3
"""Describe the slow drift of GNOMIC's darks: its shape on the detector, its spectrum and its steadiness.

Usage
-----
    python3 dark_drift.py [--samples DIR] [--out FILE.json] [--badpix FILE.fits ...]

The samples are those of ``noise_vs_frames.py`` (``pixels.npz`` and ``samples_dark.npz``), which are only read.
Pixels that read zero in the dark (LOW_CLIP) are left out. Results are printed and written as JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_vs_frames as nvf  # noqa: E402


def blocks(r: np.ndarray, k: int) -> np.ndarray:
    """Average each k consecutive images of a run.

    Parameters
    ----------
    r : ndarray, shape (n, npix)
        Images of one run, ADU.
    k : int
        Images per block.

    Returns
    -------
    b : ndarray, shape (n // k, npix)
        Block means, ADU.
    """
    return np.stack([r[i * k:(i + 1) * k].mean(0, dtype=np.float64) for i in range(len(r) // k)])


def flatten(d: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Subtract each quadrant's median from every row.

    Parameters
    ----------
    d : ndarray, shape (m, npix)
        Values, ADU.
    quad : ndarray of int, shape (npix,)
        Readout quadrant of each pixel.

    Returns
    -------
    e : ndarray, shape (m, npix)
        Values without the quadrant offsets, ADU.
    """
    e = np.array(d, np.float64)
    for q in np.unique(quad):
        e[:, quad == q] -= np.median(e[:, quad == q], axis=1, keepdims=True)
    return e


def shared(e: np.ndarray, line: np.ndarray, quad: np.ndarray) -> float:
    """Correlation of the drift of pixels on the same row or column of a quadrant.

    Parameters
    ----------
    e : ndarray, shape (m, npix)
        Block differences from ``flatten``, ADU; clipped here at 5 times their robust scatter.
    line : ndarray of int, shape (npix,)
        Row or column of each pixel.
    quad : ndarray of int, shape (npix,)
        Readout quadrant of each pixel.

    Returns
    -------
    rho : float
        Mean product of all pairs over the variance: the share of the variance that the line has in common.
    """
    inv = np.unique(quad.astype(np.int64) * 4096 + line, return_inverse=True)[1]
    n = np.bincount(inv)
    out = []
    for r, s in zip(e, nvf.robust(e)):
        c = np.clip(r, -5 * s, 5 * s)
        c = c - c.mean()
        pairs = (np.bincount(inv, c) ** 2 - np.bincount(inv, c ** 2)).sum() / (n * (n - 1)).sum()
        out.append(pairs / np.mean(c ** 2))
    return float(np.mean(out))


def spectrum(runs: List[np.ndarray], quad: np.ndarray, dt: float) -> Dict[str, List[float]]:
    """Power spectrum of a typical pixel, without the quadrant offsets.

    Parameters
    ----------
    runs : list of ndarray, shape (n, npix)
        Runs without gaps, ADU; the length of the shortest is used.
    quad : ndarray of int, shape (npix,)
        Readout quadrant of each pixel.
    dt : float
        Time between images, s.

    Returns
    -------
    spec : dict
        ``hz`` and ``adu2_per_hz``: median over the pixels of the mean over the runs (Hann window), corrected to a mean.
    """
    n = min(len(r) for r in runs)
    h = np.hanning(n)[:, None]
    p = 0.0
    for r in runs:
        v = flatten(r[:n], quad)
        p = p + np.abs(np.fft.rfft((v - v.mean(0)) * h, axis=0)) ** 2 * 2 * dt / (h ** 2).sum() / len(runs)
    k = 2 * len(runs)                              # the median of a chi-square variable of k degrees of freedom is below its mean
    bias = np.median(np.random.default_rng(0).chisquare(k, 200000)) / k
    return dict(hz=np.fft.rfftfreq(n, dt)[2:].tolist(), adu2_per_hz=(np.median(p, axis=1)[2:] / bias).tolist())


def measure(v: np.ndarray, runs: List[np.ndarray], xy: np.ndarray, quad: np.ndarray, dt: float) -> Dict:
    """Measure the drift.

    Parameters
    ----------
    v : ndarray, shape (images, npix)
        All images, ADU.
    runs : list of ndarray, shape (n, npix)
        The same images cut into runs without gaps.
    xy : ndarray of int, shape (npix, 2)
        Detector X, Y.
    quad : ndarray of int, shape (npix,)
        Readout quadrant of each pixel.
    dt : float
        Time between images, s.

    Returns
    -------
    res : dict
        ``by_time`` (noise, whole-array offset, and row and column shares), ``spectrum`` with ``slopes``, ``pixels``
        (spread, share of the worst, repeatability) and ``by_minute`` (noise of each pair of 60 s blocks per run), ADU.
    """
    res: Dict = dict(pixels_used=int(len(xy)), runs_s=[len(r) * dt for r in runs], by_time={})
    for sec in (2.4, 20, 60, 180):
        k = int(round(sec / dt))
        d = np.concatenate([np.diff(blocks(r, k), axis=0) for r in runs]) / np.sqrt(2)
        e = flatten(d, quad)
        res["by_time"][str(sec)] = dict(
            pairs=len(d), noise=float(np.sqrt(np.mean(nvf.robust(d) ** 2))),
            noise_without_quadrant_offsets=float(np.sqrt(np.mean(nvf.robust(e) ** 2))),
            whole_array_offset_rms=float(np.sqrt(np.mean(np.median(d, axis=1) ** 2))),
            row_share=shared(e, xy[:, 1], quad), column_share=shared(e, xy[:, 0], quad))
        if sec == 60:
            var = e ** 2
    s = spectrum(runs, quad, dt)
    f, p = np.array(s["hz"]), np.array(s["adu2_per_hz"])
    s["slopes"] = {f"{a}-{b} Hz": float(np.polyfit(np.log(f[(f > a) & (f < b)]), np.log(p[(f > a) & (f < b)]), 1)[0])
                   for a, b in ((0.003, 0.03), (0.01, 0.1), (0.03, 0.2))}
    res["spectrum"] = s
    rms, worst = np.sqrt(var.mean(0)), np.sort(var.mean(0))[::-1]
    half = len(var) // 2
    rank = lambda a: np.argsort(np.argsort(a))     # noqa: E731
    res["pixels"] = dict(
        rms_percentiles={str(q): float(np.percentile(rms, q)) for q in (1, 10, 50, 90, 99)},
        variance_share_of_worst_percent={str(q): float(worst[:len(worst) * q // 100].sum() / worst.sum()) for q in (1, 5, 10)},
        rank_correlation_first_and_second_half=float(np.corrcoef(rank(var[:half].mean(0)), rank(var[half:].mean(0)))[0, 1]),
        rank_correlation_with_dark_level=float(np.corrcoef(rank(rms), rank(np.median(v, axis=0)))[0, 1]))
    k = int(round(60 / dt))
    res["by_minute"] = [(nvf.robust(np.diff(blocks(r, k), axis=0)) / np.sqrt(2)).round(3).tolist() for r in runs]
    return res


def main() -> None:
    """Read the samples, measure the drift, print it and write it as JSON."""
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--samples", default=nvf.CONFIG["out"], help="folder of noise_vs_frames.py")
    a.add_argument("--out", default="", help="JSON file; default dark_drift.json in the folder of the samples")
    a.add_argument("--badpix", nargs="+", default=nvf.CONFIG["badpix"], help="bad-pixel masks with LOW_CLIP")
    o = a.parse_args()
    cfg = {**nvf.CONFIG, "badpix": o.badpix}
    pix = dict(np.load(os.path.join(o.samples, "pixels.npz")))
    z = dict(np.load(os.path.join(o.samples, "samples_dark.npz")))
    keep = nvf.unclipped(cfg, pix["xy"])
    z["v"], xy, quad = z["v"][:, keep], pix["xy"][keep], pix["quad"][keep]
    res = measure(z["v"], nvf.split_runs(z, cfg["sets"]["dark"], cfg, xy[:, 1]), xy, quad, float(z["dt"]))
    out = o.out or os.path.join(o.samples, "dark_drift.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({**res, "spectrum": res["spectrum"]["slopes"]}, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
