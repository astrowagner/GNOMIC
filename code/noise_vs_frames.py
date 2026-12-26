#!/usr/bin/env python3
"""Measure GNOMIC's noise against the number of frames averaged, on sky and in the dark.

Usage
-----
    python3 noise_vs_frames.py [--out DIR] [--workers 12] [--config FILE.json] [--comparison FILE.csv]
                               [--expected FILE.csv] [--require-minutes 3] [--plot-only]

Raw data are only read. The samples of each file set are kept in ``--out``, so a stopped run continues
and a finished one is only plotted again.

Method
------
- **Pixels:** the same good, lit pixels for every file set, away from the star's nod positions and from
  the crossed field stops between the apertures.
- **Clipped pixels:** pixels that read zero in the dark (LOW_CLIP in a mask) work on sky, but show no noise
  in darks. They are left out of every curve when the curves are measured.
- **Noise:** each run without gaps is cut into consecutive blocks of N frames. The noise at N is the
  scatter over the pixels of one block's mean minus the next one's, divided by sqrt(2). Block pairs are
  combined in quadrature. It is what remains after an ideal background subtraction from the neighboring
  N frames, so drift slower than about 2N frames does not enter.
- **Scatter:** 1.4826 times the median absolute deviation, which also removes a common offset. The
  standard deviation of the values within 5 of these sigmas is written beside it as a check.
- **Storage steps:** a uniform dither of one storage step (0.25 ADU in coadded files, 1 ADU in single frames)
  is added to the samples. Without it, the steps bias the median by up to 5% in 50-frame dark coadds. It
  raises their noise by less than 1%.
- **Model:** photon noise of each pixel's measured level above the dark, plus read noise, with the gain
  and read noise of the cold test of UT 2026 Dec 17 (photon transfer, no sky data).

Output files (in ``--out``)
---------------------------
pixels.npz, samples_*.npz
    Pixels used; their values in every image of a file set.
noise_vs_frames.csv
    Per file set and N: frames, time, noise, 16th and 84th percentiles over block pairs, clipped
    standard deviation, block pairs, model noise and noise over model.
summary.json
    Runs, levels, model noise of a single frame, and noise over model at chosen N.
noise_vs_frames.png
    The figure.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = "/Volumes/RAID64TB/GNOMIC"
#: Default file sets and calibration; ``--config`` replaces entries. Positions and rows are in detector X, Y.
CONFIG: Dict = {
    "data": ROOT + "/data",
    "out": ROOT + "/reduction/noise_vs_frames_UT20261225",
    "npix": 20000,
    "badpix": [ROOT + "/reduction/calib_UT20261225/gnomic_badpix_UT20261225.fits",
               ROOT + "/reduction/calib_UT20261219/gnomic_badpix_UT20261219.fits"],
    "badpix_bits": 65534,
    "clip_bit": 1,
    "stars": [[730, 587], [1272, 617], [740, 1151], [1280, 1179],
              [1237, 578], [801, 580], [1256, 1170], [819, 1172]],
    "star_r": 150,
    "exclude_y": [700, 1015],
    "edge": 40,
    "split_y": 885,
    "gain": {"1": 11.3, "2": 11.4, "5": 13.8, "6": 13.3},
    "read_noise": {"1": 71.0, "2": 70.0, "5": 75.0, "6": 74.0},
    "nods": ROOT + "/reduction/nod_strategy_Merak_UT20261225/nods.csv",
    "sets": {
        "single": {"label": "Procyon, Single Frames", "pattern": "UT20261218/GNOMIC_SCIENCE_Procyon_UT20261219_{:05d}.fits",
                   "files": [1484, 1700], "pick": 12, "join": False,
                   "dark": ROOT + "/reduction/calib_UT20261219/gnomic_master_dark_UT20261219.fits"},
        "stare": {"label": "Merak, No Nods", "pattern": "Merak_UT20261225/raw/GNOMIC_UT20261225_{:05d}.fits",
                  "files": [431, 561], "join": True,
                  "dark": ROOT + "/reduction/calib_UT20261225/gnomic_master_dark_UT20261225.fits"},
        "sky": {"label": "Off Source, No Nods", "pattern": "Merak_UT20261225/raw/GNOMIC_UT20261225_{:05d}.fits",
                "files": [375, 401], "join": True,   # the telescope was still slewing to zenith in 374
                "dark": ROOT + "/reduction/calib_UT20261225/gnomic_master_dark_UT20261225.fits"},
        "nod": {"label": "Merak, Within One Nod Position", "pattern": "Merak_UT20261225/raw/GNOMIC_UT20261225_{:05d}.fits",
                "files": [562, 1928], "join": True, "by_nod": True,
                "dark": ROOT + "/reduction/calib_UT20261225/gnomic_master_dark_UT20261225.fits"},
        "dark": {"label": "Dark", "pattern": "Darks_UT20261225/GNOMIC_UT20261225_{:05d}.fits",
                 "files": [1935, 2334], "join": True,
                 "dark": ROOT + "/reduction/calib_UT20261225/gnomic_master_dark_UT20261225.fits"},
    },
}
#: Fewest block pairs of a point in the figure.
MIN_PAIRS = 3
REPORT_N = (1, 50, 200, 1000, 1700, 5000, 15000)


def robust(d: np.ndarray) -> np.ndarray:
    """Scatter of each row from its median absolute deviation.

    Parameters
    ----------
    d : ndarray, shape (m, npix)
        Values, one row per block pair.

    Returns
    -------
    sigma : ndarray, shape (m,)
        1.4826 times the median absolute deviation about the row's median.
    """
    return 1.4826 * np.median(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=1)


def clipped_std(d: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Standard deviation of each row without its outliers.

    Parameters
    ----------
    d : ndarray, shape (m, npix)
        Values, one row per block pair.
    sigma : ndarray, shape (m,)
        Robust scatter of each row; values beyond 5 of it are left out.

    Returns
    -------
    std : ndarray, shape (m,)
        Clipped standard deviation.
    """
    q = d - np.median(d, axis=1, keepdims=True)
    return np.array([np.std(r[np.abs(r) <= 5 * s]) if s > 0 else np.std(r) for r, s in zip(q, sigma)])


def block_noise(v: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Noise of the mean of k images, from neighboring blocks of one run.

    Parameters
    ----------
    v : ndarray, shape (n, npix)
        Pixel values of n consecutive images, ADU.
    k : int
        Images per block; the run must hold at least 2k.

    Returns
    -------
    sigma, std : ndarray, shape (n // k - 1,)
        Robust scatter and clipped standard deviation of each block difference over sqrt(2), ADU.
    """
    m = len(v) // k
    b = np.stack([v[i * k:(i + 1) * k].mean(0, dtype=np.float64) for i in range(m)])
    d = np.diff(b, axis=0)
    s = robust(d)
    return s / np.sqrt(2), clipped_std(d, s) / np.sqrt(2)


def block_sizes(nmax: int) -> List[int]:
    """Block sizes with about 12 per decade.

    Parameters
    ----------
    nmax : int
        Largest size.

    Returns
    -------
    sizes : list of int
        Increasing sizes from 1 to ``nmax``.
    """
    if nmax < 1:
        return []
    g = np.unique(np.round(10 ** np.arange(0, np.log10(nmax) + 1e-9, 1 / 12)).astype(int))
    return sorted({int(x) for x in g} | {int(nmax)})


def curve(runs: Sequence[np.ndarray], coadd: int) -> List[Dict]:
    """Noise against frames averaged, over all runs of a file set.

    Parameters
    ----------
    runs : sequence of ndarray, shape (n, npix)
        Runs without gaps, ADU.
    coadd : int
        Raw frames averaged in each image.

    Returns
    -------
    rows : list of dict
        Per N: ``frames``, ``noise`` (quadratic mean over block pairs, ADU), ``p16``, ``p84``, ``noise_std``
        (from clipped standard deviations) and ``pairs``.
    """
    rows = []
    for k in block_sizes(max(len(r) for r in runs) // 2):
        q = [block_noise(r, k) for r in runs if len(r) >= 2 * k]
        s, t = (np.concatenate([x[i] for x in q]) for i in (0, 1))
        lo, hi = np.percentile(s, [16, 84])
        rows.append(dict(frames=k * coadd, noise=float(np.sqrt(np.mean(s ** 2))), p16=float(lo), p84=float(hi),
                         noise_std=float(np.sqrt(np.mean(t ** 2))), pairs=len(s)))
    return rows


def model_noise(level: np.ndarray, quad: np.ndarray, cfg: Dict) -> float:
    """Photon and read noise of a single frame, as the robust scatter measures it.

    Parameters
    ----------
    level : ndarray, shape (npix,)
        Signal above the dark, ADU.
    quad : ndarray of int, shape (npix,)
        Readout quadrant of each pixel.
    cfg : dict
        ``gain`` (e-/ADU) and ``read_noise`` (e-) by quadrant.

    Returns
    -------
    sigma : float
        Robust scatter of 200 random draws per pixel with each pixel's own noise, ADU.
    """
    g = np.array([cfg["gain"][str(q)] for q in quad])
    r = np.array([cfg["read_noise"][str(q)] for q in quad])
    s = np.sqrt(np.clip(level, 0, None) / g + (r / g) ** 2)
    rng = np.random.default_rng(3)
    return float(np.mean([robust((rng.standard_normal(s.size) * s)[None])[0] for _ in range(200)]))


def file_list(cfg: Dict, s: Dict) -> List[str]:
    """Paths of a file set.

    Parameters
    ----------
    cfg : dict
        Configuration (``data``).
    s : dict
        File set: ``pattern``, ``files`` (first and last number) and optional ``pick`` (this many, evenly).

    Returns
    -------
    paths : list of str
        Files that exist, by number, plain or ``.gz``.
    """
    found = []
    for n in range(s["files"][0], s["files"][1] + 1):
        p = os.path.join(cfg["data"], s["pattern"].format(n))
        p = p if os.path.exists(p) else p + ".gz"
        if os.path.exists(p):
            found.append(p)
    if s.get("pick") and len(found) > s["pick"]:
        found = [found[i] for i in np.linspace(0, len(found) - 1, s["pick"]).round().astype(int)]
    return found


def read_file(args: Tuple[str, np.ndarray]) -> Dict:
    """Read the chosen pixels of every image in a file (worker).

    Parameters
    ----------
    args : tuple
        ``(path, xy)`` with ``xy`` an integer array of detector X and Y, shape (npix, 2).

    Returns
    -------
    res : dict
        ``v`` (float32, shape (images, npix), ADU, dithered by one storage step), ``t0`` (DATE-OBS), ``dt`` (time per image, s), ``coadd``,
        ``lost`` (frames lost in streaming) and ``exptime`` (s).
    """
    from gnomic_reduce.fitsio import iter_frames, read_layout
    path, xy = args
    lay = read_layout(path)
    x, y = xy[:, 0] - lay.x0, xy[:, 1] - lay.y0
    v = np.array([f[y, x] for _, f in iter_frames(lay)], np.float32)
    seed = zlib.crc32(os.path.basename(path).encode())
    v += (np.random.default_rng(seed).random(v.shape, np.float32) - 0.5) * abs(lay.bscale)
    c = lay.card
    coadd = max(1, int(c("GCOADD", 1) or 1))
    return dict(v=v, t0=str(c("DATE-OBS")), dt=float(c("FRAMETIM")) * coadd, coadd=coadd,
                lost=int(c("GSTRLOST", 0) or 0), exptime=float(c("EXPTIME")))


def first_image(path: str) -> np.ndarray:
    """First image of a file on the full detector.

    Parameters
    ----------
    path : str
        GNOMIC FITS file.

    Returns
    -------
    img : ndarray of float32, shape (2048, 2048)
        ADU, NaN outside a subframe.
    """
    from gnomic_reduce.fitsio import iter_frames, place, read_layout
    lay = read_layout(path)
    return place(next(iter_frames(lay, 0, 1))[1], lay)


def choose_pixels(cfg: Dict) -> Dict[str, np.ndarray]:
    """Draw the pixels used for every file set.

    Parameters
    ----------
    cfg : dict
        Configuration.

    Returns
    -------
    p : dict
        ``xy`` (detector X, Y, shape (npix, 2)) and ``quad`` (readout quadrant). A pixel is good in every
        mask, lit in every set with a sky (smoothed level above 0.7 of the lit median, ``edge`` px inside
        its border), farther than ``star_r`` from each star position and outside the rows ``exclude_y``.
    """
    from astropy.io import fits
    from scipy import ndimage
    from gnomic_reduce.layout import quadrant_map
    ok = np.ones((2048, 2048), bool)
    for m in cfg["badpix"]:
        ok &= (fits.getdata(m).astype(np.uint32) & int(cfg["badpix_bits"])) == 0
    good = ok.copy()
    for name, s in cfg["sets"].items():
        dark = fits.getdata(s["dark"]).astype(np.float32)
        ok &= np.isfinite(dark)
        if name == "dark":
            continue
        img = first_image(file_list(cfg, s)[0]) - dark
        use = good & np.isfinite(img)
        w = ndimage.uniform_filter(use.astype(np.float32), 31)
        sm = ndimage.uniform_filter(np.where(use, img, 0).astype(np.float32), 31) / np.maximum(w, 0.05)
        lit = sm > 0.7 * np.median(sm[sm > 0.3 * np.percentile(sm, 99)])
        ok &= use & (ndimage.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1] > cfg["edge"])
    yy, xx = np.mgrid[:2048, :2048]
    for x, y in cfg["stars"]:
        ok &= np.hypot(xx - x, yy - y) > cfg["star_r"]
    ok[cfg["exclude_y"][0]:cfg["exclude_y"][1] + 1] = False
    cand = np.flatnonzero(ok)
    if cand.size < 1000:
        raise SystemExit(f"only {cand.size} usable pixels; check the masks and the star positions")
    px = np.sort(np.random.default_rng(1).choice(cand, min(cfg["npix"], cand.size), replace=False))
    y, x = np.divmod(px, 2048)
    print(f"pixels: {px.size} drawn from {cand.size}", flush=True)
    return dict(xy=np.stack([x, y], 1), quad=quadrant_map()[y, x])


def unclipped(cfg: Dict, xy: np.ndarray) -> np.ndarray:
    """Tell which pixels do not read zero in the dark.

    Parameters
    ----------
    cfg : dict
        ``badpix`` (masks) and ``clip_bit`` (LOW_CLIP).
    xy : ndarray of int, shape (npix, 2)
        Detector X, Y.

    Returns
    -------
    ok : ndarray of bool, shape (npix,)
        True where no mask has the bit.
    """
    from astropy.io import fits
    ok = np.ones(len(xy), bool)
    for m in cfg["badpix"]:
        ok &= (fits.getdata(m)[xy[:, 1], xy[:, 0]].astype(np.uint32) & int(cfg["clip_bit"])) == 0
    return ok


def extract(cfg: Dict, name: str, pix: Dict, out: str, workers: int) -> str:
    """Read one file set's samples, or find them already read.

    Parameters
    ----------
    cfg : dict
        Configuration.
    name : str
        File set.
    pix : dict
        From ``choose_pixels``.
    out : str
        Output folder.
    workers : int
        Worker processes.

    Returns
    -------
    path : str
        ``samples_<name>.npz``: ``v`` (float32, shape (images, npix), ADU), ``t`` (mid-image time after ``start``,
        s), ``file_index`` (index of each image's file), ``start``, ``dt``, ``coadd``, ``lost``, ``exptime`` and ``names``.
    """
    from gnomic_reduce.inventory import parse_time
    p = os.path.join(out, f"samples_{name}.npz")
    if os.path.exists(p):
        return p
    paths = file_list(cfg, cfg["sets"][name])
    if not paths:
        raise SystemExit(f"{name}: no files found")
    parts = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, 24)), mp_context=mp.get_context("spawn")) as ex:
        for i, r in enumerate(ex.map(read_file, [(q, pix["xy"]) for q in paths])):
            parts.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(paths):
                print(f"{name}: {i + 1} of {len(paths)} files", flush=True)
    kinds = {(r["coadd"], round(r["dt"], 6), round(r["exptime"], 6)) for r in parts}
    if len(kinds) > 1:
        raise SystemExit(f"{name}: files with different coadds or timing: {sorted(kinds)}")
    ts = [parse_time(r["t0"]) for r in parts]
    start = min(ts)
    n = [len(r["v"]) for r in parts]
    t = np.concatenate([(a - start).total_seconds() + (np.arange(k) + 0.5) * r["dt"] for a, k, r in zip(ts, n, parts)])
    with open(p + ".part", "wb") as fh:
        np.savez(fh, v=np.concatenate([r["v"] for r in parts]), t=t, file_index=np.repeat(np.arange(len(n)), n), start=str(start),
                 dt=parts[0]["dt"], coadd=parts[0]["coadd"], lost=sum(r["lost"] for r in parts), exptime=parts[0]["exptime"],
                 names=[os.path.basename(q) for q in paths])
    os.replace(p + ".part", p)
    return p


def split_runs(z: Dict, s: Dict, cfg: Dict, y: np.ndarray) -> List[np.ndarray]:
    """Cut a file set into runs without gaps or nods.

    Parameters
    ----------
    z : dict
        Samples (``extract``).
    s : dict
        File set: ``join`` (files that follow each other form one run) and optional ``by_nod``.
    cfg : dict
        ``nods`` (table of ``nod_strategy.py``: side, t_first, t_last in s after its first file) and ``split_y``.
    y : ndarray, shape (npix,)
        Detector Y of the pixels.

    Returns
    -------
    runs : list of ndarray, shape (n, npix)
        Images of each run, ADU. With ``by_nod``, each aperture's pixels are cut at its own nods, without
        the first and last settled image.
    """
    v, t, dt = z["v"], z["t"], float(z["dt"])
    new = np.abs(np.diff(t) - dt) > 0.25 * dt
    if not s["join"]:
        new |= np.diff(z["file_index"]) != 0
    edges = [0] + (np.flatnonzero(new) + 1).tolist() + [len(t)]
    spans = list(zip(edges[:-1], edges[1:]))
    if not s.get("by_nod"):
        return [v[a:b] for a, b in spans if b - a >= 2]
    side = {"SX": y < cfg["split_y"], "DX": y >= cfg["split_y"]}
    runs = []
    with open(cfg["nods"], newline="") as fh:
        for r in csv.DictReader(fh):
            i = np.flatnonzero((t >= float(r["t_first"]) + 0.5 * dt) & (t <= float(r["t_last"]) - 0.5 * dt))
            for a, b in spans:
                j = i[(i >= a) & (i < b)]
                if j.size >= 20:
                    runs.append(v[j[0]:j[-1] + 1][:, side[r["side"]]])
    return runs


def at(rows: Sequence[Dict], n: float, key: str) -> Optional[float]:
    """Value of a curve at N frames, interpolated in log N and log value.

    Parameters
    ----------
    rows : sequence of dict
        From ``curve``.
    n : float
        Frames.
    key : str
        Column.

    Returns
    -------
    value : float or None
        None outside the curve.
    """
    f = np.array([r["frames"] for r in rows], float)
    if not f[0] <= n <= f[-1]:
        return None
    return float(np.exp(np.interp(np.log(n), np.log(f), np.log([r[key] for r in rows]))))


def measure(cfg: Dict, out: str, workers: int) -> Tuple[Dict, Dict]:
    """Read every file set and measure its curve.

    Parameters
    ----------
    cfg : dict
        Configuration.
    out : str
        Output folder; ``noise_vs_frames.csv`` and ``summary.json`` are written there.
    workers : int
        Worker processes.

    Returns
    -------
    curves : dict of list of dict
        Rows of the table by file set.
    info : dict
        Contents of ``summary.json``.
    """
    from astropy.io import fits
    pf = os.path.join(out, "pixels.npz")
    if not os.path.exists(pf):
        p = choose_pixels(cfg)
        np.savez(pf, **p)
    pix = dict(np.load(pf))
    keep = unclipped(cfg, pix["xy"])
    print(f"pixels: {keep.sum()} of {keep.size} used; the others are clipped at zero in the dark", flush=True)
    x, y = pix["xy"][keep].T
    quad = pix["quad"][keep]
    curves, info = {}, {}
    for name, s in cfg["sets"].items():
        z = dict(np.load(extract(cfg, name, pix, out, workers)))
        wanted = {os.path.basename(q) for q in file_list(cfg, s)}
        use = np.array([str(q) in wanted for q in z["names"]])       # samples may hold more files than now asked for
        if use.sum() != len(wanted):
            raise SystemExit(f"{name}: samples_{name}.npz lacks files that are now asked for; move it away to read them")
        img = use[z["file_index"]]
        z.update(v=z["v"][img][:, keep], t=z["t"][img], file_index=z["file_index"][img], names=z["names"][use])
        level = z["v"].mean(0, dtype=np.float64) - fits.getdata(s["dark"]).astype(np.float64)[y, x]
        one = model_noise(level, quad, cfg)
        runs = split_runs(z, s, cfg, y)
        if not runs:
            raise SystemExit(f"{name}: no run without gaps")
        rows = curve(runs, int(z["coadd"]))
        ft = float(z["dt"]) / int(z["coadd"])
        for r in rows:
            m = one / np.sqrt(r["frames"])
            r.update(set=name, seconds=r["frames"] * ft, model=m, ratio=r["noise"] / m)
        curves[name] = rows
        info[name] = dict(label=s["label"], files=[str(z["names"][0]), str(z["names"][-1])], n_files=len(z["names"]),
                          images=len(z["t"]), pixels=int(keep.sum()), pixels_clipped=int((~keep).sum()), coadd=int(z["coadd"]), frame_s=ft, exptime_s=float(z["exptime"]),
                          lost_frames=int(z["lost"]), runs=len(runs), longest_run_frames=max(len(r) for r in runs) * int(z["coadd"]),
                          median_level_adu=float(np.median(level)), model_single_frame_adu=one,
                          noise_over_model={str(n): at(rows, n, "ratio") for n in REPORT_N},
                          noise_adu={str(n): at(rows, n, "noise") for n in REPORT_N},
                          std_over_robust_max=float(max(r["noise_std"] / r["noise"] for r in rows)))
        print(f"{name}: {len(runs)} runs, level {np.median(level):.0f} ADU, model {one:.2f} ADU per frame", flush=True)
        for n in REPORT_N:
            q = at(rows, n, "noise")
            if q is not None:
                print(f"    N = {n:6d} ({n * ft:7.1f} s): {q:7.3f} ADU, {at(rows, n, 'ratio'):5.2f} x model", flush=True)
    cols = ["set", "frames", "seconds", "noise", "p16", "p84", "noise_std", "pairs", "model", "ratio"]
    with open(os.path.join(out, "noise_vs_frames.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for rows in curves.values():
            w.writerows(rows)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return curves, info


def figure(path: str, curves: Dict, info: Dict, minutes: float, comparison: Optional[str],
           expected: Optional[str] = None) -> None:
    """Draw noise against frames averaged.

    Parameters
    ----------
    path : str
        PNG file, replaced if there.
    curves, info : dict
        From ``measure``.
    minutes : float
        Stability requirement, minutes.
    comparison : str, optional
        CSV of another detector's curve with columns ``frames`` and ``noise``, for example AQUARIUS. It is
        scaled to the same single-frame noise.
    expected : str, optional
        CSV of the noise expected of GeoSnap with 1/f noise, with the same columns and scaling.

    Notes
    -----
    Points with fewer than ``MIN_PAIRS`` block pairs are in the table but not drawn.
    """
    from gnomic_reduce.figures import style
    plt = style()
    fig, ax = plt.subplots(figsize=(7.2, 4.7), constrained_layout=True)
    ref = info["stare"]["model_single_frame_adu"]
    ft = info["stare"]["frame_s"]
    scale = ref / info["single"]["model_single_frame_adu"]
    get = lambda n, k: np.array([r[k] for r in curves[n] if float(r["pairs"]) >= MIN_PAIRS], float)
    ideal_at = 1700

    def times(name: str) -> str:
        """Noise over model at 1,700 frames, for the legend (``name`` a file set)."""
        return f"{info[name]['noise_over_model'][str(ideal_at)]:.2f}x Ideal"

    first = get("single", "noise")[0] * scale
    nmax = max(2 * minutes * 60 / ft, get("dark", "frames")[-1])
    n = np.array([1.0, nmax])
    blue, light = "#1F5FC4", "#5B9BD5"
    ax.plot(n, ref / np.sqrt(n), color="#8B1A1A", lw=1.8, label="Poisson + Read Noise Model (Ideal)", zorder=3)
    ax.plot(n, first / np.sqrt(n), color="#9B30C8", lw=1.3, ls=(0, (4, 3)), label="sqrt(N) Scaling of One Frame", zorder=4)
    for path_csv, text, look in ((comparison, "AQUARIUS, Scaled to One Frame", dict(color="black", lw=1.6)),
                                 (expected, "GeoSnap Expected, with 1/f Noise", dict(color="#1B9E77", lw=1.8))):
        if path_csv:
            c = np.genfromtxt(path_csv, delimiter=",", names=True, comments="#")
            q = np.exp(np.interp(np.log(ideal_at), np.log(c["frames"]), np.log(c["noise"]))) * np.sqrt(ideal_at) / c["noise"][0]
            ax.plot(c["frames"], c["noise"] * ref / c["noise"][0], label=f"{text} ({q:.1f}x Ideal)", zorder=4, **look)
    ax.plot(get("single", "frames"), get("single", "noise") * scale, color=blue, ls="none", marker="o", ms=3,
            label="GeoSnap, Single Frames (Procyon, Scaled)", zorder=5)
    ax.fill_between(get("nod", "frames"), get("nod", "p16"), get("nod", "p84"), color=blue, alpha=0.18, lw=0, zorder=1)
    ax.plot(get("nod", "frames"), get("nod", "noise"), color=blue, lw=2.2, label=f"GeoSnap, Within One Nod (Merak, {times('nod')})", zorder=6)
    ax.plot(get("stare", "frames"), get("stare", "noise"), color=blue, lw=1.3, ls="--", label=f"GeoSnap, No Nods (Merak, {times('stare')})", zorder=5)
    ax.plot(get("sky", "frames"), get("sky", "noise"), color=light, lw=1.2, ls=":", label=f"GeoSnap, No Nods (Off Source, {times('sky')})", zorder=5)
    ax.plot(get("dark", "frames"), get("dark", "noise"), color="#6B6B6B", lw=1.3, ls="-.", label="GeoSnap, Dark (Detector Only)", zorder=2)
    need = minutes * 60 / ft
    ax.axvline(need, color="red", lw=1.8, zorder=2)
    ax.set(title="GeoSnap Noise on Sky Against Frames Averaged", xscale="log", yscale="log", xlim=(0.7, nmax * 1.4), xlabel="Number of Frames Averaged", ylabel="Total Noise [DN]")
    lo = 0.7 * min(ref / np.sqrt(nmax), min(get(k, "noise").min() for k in curves))
    ax.set_ylim(lo, ref * 1.7)
    ax.text(need * 0.88, ref * 1.35, f"Stability Requirement:\n{minutes:g} Minutes, or {need:,.0f} Frames", color="#C00000", ha="right", va="top", fontsize=8)
    ax.tick_params(which="both", right=True)
    top = ax.secondary_xaxis("top", functions=(lambda q: q * ft, lambda q: q / ft))
    top.set_xlabel("GeoSnap Time Averaged [s]")
    for s in ax.spines.values():
        s.set_visible(True)
    ax.legend(loc="lower left", fontsize=7, title=f"\"x Ideal\" at {ideal_at:,} Frames", title_fontsize=7, alignment="left")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv: Sequence[str]) -> int:
    """Run the measurement and draw the figure.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when done.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--workers", type=int, default=12, help="worker processes, at most 24")
    ap.add_argument("--config", help="JSON file whose entries replace those of CONFIG")
    ap.add_argument("--comparison", help="CSV with columns frames, noise of another detector")
    ap.add_argument("--expected", help="CSV with columns frames, noise expected of GeoSnap")
    ap.add_argument("--require-minutes", type=float, default=3.0, help="stability requirement drawn in the figure")
    ap.add_argument("--plot-only", action="store_true", help="draw again from noise_vs_frames.csv and summary.json")
    a = ap.parse_args(argv)
    cfg = dict(CONFIG)
    if a.config:
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    out = a.out or cfg["out"]
    extra = []
    for given, name in ((a.comparison, "aquarius_trace.csv"), (a.expected, "geosnap_expected_trace.csv")):
        found = os.path.join(out, name)
        extra.append(given or (found if os.path.exists(found) else None))
    if a.plot_only:
        with open(os.path.join(out, "summary.json")) as fh:
            info = json.load(fh)
        curves: Dict = {k: [] for k in info}
        with open(os.path.join(out, "noise_vs_frames.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                curves[r["set"]].append(r)
    else:
        os.makedirs(out, exist_ok=True)
        curves, info = measure(cfg, out, a.workers)
    figure(os.path.join(out, "noise_vs_frames.png"), curves, info, a.require_minutes, *extra)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
