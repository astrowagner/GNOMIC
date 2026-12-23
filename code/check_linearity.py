#!/usr/bin/env python3
"""Check a bright star for saturation and nonlinearity, against a fainter star of the same setup.

Two finished reductions of one night (same exposure time and detector settings) are compared, per
aperture and nod position, so that both stars fall on nearly the same pixels of one detector quadrant:

1. **Well margin:** the dark-subtracted level (sky plus star) in the star's core, as a share of the
   quadrant's saturation plateau (``PLATEAU``).
2. **Core over ring:** the bright star's azimuthal profile over the faint star's, in the core
   (r < 12 px) divided by the same ratio on the first Airy ring (40-52 px). A core compressed by
   nonlinearity gives a value below 1; the ring adds almost nothing to the sky level.
3. **Flux stability:** the flux within 28 px, from the azimuthal medians, so that bad pixels do not matter.

Each star image is a coadd minus the mean of the 4 coadds nearest in time from the other nod position.

Usage
-----
    python3 check_linearity.py BRIGHT FAINT [--n 16] [--after-min 0 40] [--out table.csv]

``BRIGHT`` and ``FAINT`` are ``reduce-gnomic`` output folders with their ``work`` folder and a finished
stars stage. ``--after-min`` leaves out each one's first minutes (a nod pattern still being set up).
They are only read.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import ndimage

#: Saturation plateau of each quadrant, dark-subtracted ADU (cold test of 2026-12-16).
PLATEAU = {"Q1": 13895.0, "Q2": 13917.0, "Q5": 11631.0, "Q6": 12159.0}
HALF = 110
EDGES = np.arange(0, 101, 4.0)


def quadrant(x: float, y: float) -> str:
    """Readout quadrant of a detector position.

    Parameters
    ----------
    x, y : float
        Position in the detector picture D, px.

    Returns
    -------
    q : str
        "Q1", "Q2", "Q5" or "Q6".
    """
    return ("Q5" if y >= 1024 else "Q6") if x < 1024 else ("Q1" if y >= 1024 else "Q2")


def center(d: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    """Center of a star image by an iterated centroid within 16 px.

    Parameters
    ----------
    d : ndarray, shape (ny, nx)
        Background-subtracted cut, NaN at bad pixels.
    x, y : float
        First guess, px.

    Returns
    -------
    cx, cy : float
        Center, px.
    """
    ok = np.isfinite(d)
    s = ndimage.gaussian_filter(np.where(ok, d, 0), 4) / np.maximum(ndimage.gaussian_filter(ok * 1.0, 4), 1e-3)
    yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    for _ in range(12):
        w = np.where(np.hypot(xx - x, yy - y) < 16, np.clip(s, 0, None), 0)
        x, y = float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())
    return x, y


def measure(folder: str, n_pick: int, after_min: float) -> Dict[str, Dict]:
    """Profiles, core levels and fluxes of one reduction's star.

    Parameters
    ----------
    folder : str
        ``reduce-gnomic`` output folder.
    n_pick : int
        Coadds measured per aperture and nod position, evenly spread over those with a good star image.
    after_min : float
        Coadds before this time, minutes from the start, are left out.

    Returns
    -------
    res : dict of str to dict
        Per ``<side>_<L or R>`` (L: X < 1024): ``profile`` (ndarray, shape (n, n_bins), ADU), ``level``
        (median dark-subtracted core level of each coadd, ADU), ``near`` (share of good core pixels above
        95% of the plateau), ``flux`` (ADU within 28 px), ``good`` (share of core pixels that are good),
        ``t_min`` and ``quadrant``.
    """
    work = os.path.join(folder, "work")
    with open(os.path.join(work, "state_stars.json")) as fh:
        state = json.load(fh)
    stars, why = state["stars"], state["why"]
    with open(os.path.join(work, "state_inventory.json")) as fh:
        json.load(fh)                                  # the folder must be a run of reduce-gnomic
    n = len(stars)
    mm = np.memmap(os.path.join(work, "coadds.f32"), np.float32, "r", shape=(n, 2048, 2048))
    bad = np.load(os.path.join(work, "bad_frame.npy"), mmap_mode="r")
    t = coadd_times(folder, n)
    yy, xx = np.mgrid[0:2 * HALF, 0:2 * HALF]
    area = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
    res = {}
    for k, side in enumerate(("SX", "DX")):
        ok = [i for i in range(n) if len(stars[i]) > k and why[i][k] == "ok" and t[i] >= after_min]
        nods = {"L": [i for i in ok if stars[i][k][0] < 1024], "R": [i for i in ok if stars[i][k][0] >= 1024]}
        for nod, other in (("L", "R"), ("R", "L")):
            if len(nods[nod]) < n_pick or len(nods[other]) < 4:
                continue
            pick = [nods[nod][j] for j in np.linspace(0, len(nods[nod]) - 1, n_pick).astype(int)]
            x0, y0 = (int(np.median([stars[i][k][a] for i in pick])) - HALF for a in (0, 1))
            sl = (slice(y0, y0 + 2 * HALF), slice(x0, x0 + 2 * HALF))
            b = np.array(bad[sl], bool)
            q = quadrant(x0 + HALF, y0 + HALF)
            prof, level, near, good = [], [], [], []
            for i in pick:
                on = np.array(mm[i][sl], float)
                bg = np.mean([mm[j][sl] for j in sorted(nods[other], key=lambda j: abs(t[j] - t[i]))[:4]], axis=0)
                d = np.where(b, np.nan, on - bg)
                cx, cy = center(d, stars[i][k][0] - x0, stars[i][k][1] - y0)
                r = np.hypot(xx - cx, yy - cy)
                sky = np.nanmedian(d[(r > 88) & (r < 105)])
                prof.append([np.nanmedian(d[(r >= lo) & (r < hi)]) - sky for lo, hi in zip(EDGES[:-1], EDGES[1:])])
                core = r < 8
                level.append(np.median(on[core & ~b]))
                near.append(np.mean(on[core & ~b] > 0.95 * PLATEAU[q]))
                good.append(np.mean(~b[core]))
            prof = np.array(prof)
            res[f"{side}_{nod}"] = {"profile": prof, "level": np.array(level), "near": float(np.mean(near)),
                                    "good": float(np.mean(good)), "flux": (prof * area)[:, :7].sum(axis=1),
                                    "t_min": t[pick], "quadrant": q}
    return res


def coadd_times(folder: str, n: int) -> np.ndarray:
    """Mid times of a run's coadds.

    Parameters
    ----------
    folder : str
        ``reduce-gnomic`` output folder.
    n : int
        Number of coadds expected.

    Returns
    -------
    t : ndarray, shape (n,)
        Minutes from the run's start, from ``work/state_coadd.json``.
    """
    with open(os.path.join(folder, "work", "state_coadd.json")) as fh:
        rows = json.load(fh)["rows"]
    if len(rows) != n:
        raise ValueError(f"{folder}: {len(rows)} coadd rows, {n} coadds in the stars stage")
    return np.array([float(r["t_mid_s"]) for r in rows]) / 60.0


def core_over_ring(bright: np.ndarray, faint: np.ndarray) -> float:
    """Bright-over-faint profile ratio in the core, over the same ratio on the first Airy ring.

    Parameters
    ----------
    bright, faint : ndarray, shape (n, n_bins)
        Profiles.

    Returns
    -------
    c : float
        1 for a linear detector, below 1 when the bright core is compressed.
    """
    p, w = bright.mean(axis=0), faint.mean(axis=0)
    return float((p[0:3].sum() / w[0:3].sum()) / (p[10:13].sum() / w[10:13].sum()))


def main(argv: Sequence[str]) -> int:
    """Run the check and print its table.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when at least one aperture and nod position was compared, 1 otherwise.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bright")
    ap.add_argument("faint")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--after-min", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.out and os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    warnings.simplefilter("ignore", RuntimeWarning)
    b, f = measure(a.bright, a.n, a.after_min[0]), measure(a.faint, a.n, a.after_min[1])
    rng = np.random.default_rng(2)
    rows: List[Dict] = []
    for key in [k for k in b if k in f]:
        p, e, lim = b[key]["profile"], f[key]["profile"], PLATEAU[b[key]["quadrant"]]
        boot = [core_over_ring(p[rng.integers(0, len(p), len(p))], e[rng.integers(0, len(e), len(e))]) for _ in range(2000)]
        fb = b[key]["flux"]
        rows.append({"case": key, "quadrant": b[key]["quadrant"],
                     "bright_core_pct_of_plateau_max": round(100 * float(b[key]["level"].max()) / lim, 1),
                     "faint_core_pct_of_plateau_max": round(100 * float(f[key]["level"].max()) / lim, 1),
                     "bright_core_px_above_95pct": round(b[key]["near"], 4),
                     "good_core_px": round(b[key]["good"], 2),
                     "flux_ratio": round(float(np.median(fb) / np.median(f[key]["flux"])), 2),
                     "core_over_ring": round(core_over_ring(p, e), 3), "core_over_ring_err": round(float(np.std(boot)), 3),
                     "bright_flux_mad_pct": round(148.26 * float(np.median(np.abs(fb / np.median(fb) - 1))), 1),
                     "bright_flux_min_over_median": round(float(fb.min() / np.median(fb)), 2)})
        print(rows[-1])
    if rows and a.out:
        with open(a.out, "x", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
