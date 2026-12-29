#!/usr/bin/env python3
"""Measure noise against the time averaged for GeoSnap (GNOMIC) and AQUARIUS (NOMIC) in the same way.

Usage
-----
    python3 noise_vs_time.py find     [--workers 8]   # search the NOMIC archive for long runs without offsets
    python3 noise_vs_time.py measure  [--workers 8]   # read the samples, measure every curve, draw the figure
    python3 noise_vs_time.py aquarius                 # measure only AQUARIUS again, from its samples
    python3 noise_vs_time.py masked                   # GeoSnap without the pixels that drift most in the dark
    python3 noise_vs_time.py lowgain  [--workers 8]   # GeoSnap in low gain, UT 2026 Dec 27
    python3 noise_vs_time.py plot                     # draw again from the tables
    python3 noise_vs_time.py all      [--workers 8]   # find, then measure
        Options: --out DIR, --config FILE.json

Raw data are only read. ``find`` and the samples are kept in ``--out``, so a stopped run continues.
``noise_vs_frames.py`` must have run before: its GeoSnap samples of UT 2026 Dec 19 and 25 are used again.

Method
------
- **Noise at a time T:** each run at one pointing is cut into neighboring blocks of T seconds. The noise is the
  scatter over star-free pixels of one block's mean minus the next one's, divided by sqrt(2), as in
  ``noise_vs_frames.py``. Blocks are started at four phases; ``pairs`` counts only pairs that do not overlap.
- **Pauses between files:** the RAFA data of UT 2026 Dec 19 hold about a fifth of the frames. Their excess over
  the photon and read noise of the frames read is measured, and the noise of all the frames that fit in T is added
  back in quadrature. Drift faster than the pauses is not averaged down, so these curves are upper limits.
- **Ideal:** for GeoSnap, photon and read noise from the cold-test gains. For AQUARIUS, whose gain is not measured
  here, the measured noise between frames two apart, over sqrt(N). Excess low-frequency noise may already be in that
  value, so the AQUARIUS ratios are lower limits.
- **Region mask:** the warm patch, the edges of the field stops and the edge of the field are left out of every GeoSnap curve,
  and every GeoSnap curve is measured one aperture at a time. Pairs of blocks are counted per aperture.
- **AQUARIUS quadrants:** one quadrant (x half 1, y half 0) is many times noisier than the others in most runs, with less noise
  in single frames. It is left out, and AQUARIUS is measured one quadrant at a time, as GeoSnap is one aperture at a time.
- **Outliers:** a run (one aperture or quadrant) whose noise near 60 s is over 5 times the median of its curve is left out of the
  curve and named in the output. ``runs_measured.csv`` keeps it, with ``kept`` 0.
- **Low gain:** the pixels are those of the high-gain curves, less the surroundings of the star's positions of that night. The
  ideal is the photon and read noise from gains, read noise and zero levels measured on sky (``lowgain_calib.py``), as in high
  gain. Without that file it is the measured noise of neighboring images, a lower limit for the ratios, as for AQUARIUS.
- **Chopping:** NOMIC changed its chop position with every frame, also in the sky blocks, and no card says so. So
  neighboring frames are never compared, and every AQUARIUS block holds an even number of frames, in which the two
  positions balance. The curves are the noise without chop subtraction.
- **Runs left out:** the cards do not show every move. A run is left out when more than ``aq_most_jumps`` of its
  neighboring 1.1 s averages differ by over 1.6 times the median difference.
- **AQUARIUS runs:** those of ``AQ_SKY`` (Merak in N', UT 2024 Apr 25 and 26), the 2021 test set, and the longest
  runs that ``find`` lists. A run ends where an offset changes by more than 0.3 or more than 5 s are missing.

Output files (in ``--out``)
---------------------------
nomic_runs.csv
    Runs found: folder, first and last file, frames, seconds, date, target, filters, altitude.
samples_*.npz
    Pixel values per run.
noise_vs_time.csv, runs_measured.csv, summary.json
    Curves (seconds, noise, percentiles, pairs, ratio to ideal); every run used; the main numbers.
noise_vs_time_masked.csv
    From ``masked``: Merak's nods and the darks for each percentage of pixels left out.
noise_vs_time_lowgain.csv, lowgain_runs.csv
    From ``lowgain``: the curves in low gain, as in noise_vs_time.csv, and every run with its jumps.
run_curves.csv, run_curves_masked.csv, run_curves_lowgain.csv
    The curve of each run by itself.
noise_vs_time_fixed.csv
    The curves that are drawn: the same runs with the same weights at every block length (``fixed_sets``). In
    noise_vs_time.csv and the tables like it, the runs change along a curve, which can put steps into it.
noise_vs_time_high_combined.csv
    The one high-gain curve of the simplified figure (``combined_high``).
spatially_filtered/
    Tables of the same measurement with ``"tile_arcsec": 0.69`` in the config (another ``out``): the median of each tile of that
    side is taken out of every difference of blocks. ``plot`` draws them dashed in the simplified figure and writes
    noise_vs_time_filtered.csv.
noise_vs_time.png, noise_two_panels.png, noise_two_panels_simple.png, aquarius_runs.png
    Noise over ideal against time; the same below the noise in DN against the number of frames; that with few
    curves; each AQUARIUS run by itself.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_vs_frames as nvf  # noqa: E402

ROOT = "/Volumes/RAID64TB"
CONFIG: Dict = {
    "nomic": ROOT + "/NOMIC",
    "reduction": ROOT + "/GNOMIC/reduction",
    "geosnap_samples": ROOT + "/GNOMIC/reduction/noise_vs_frames_UT20261225",
    "out": ROOT + "/GNOMIC/reduction/noise_vs_time_UT20261227",
    "earlier": [ROOT + "/GNOMIC/reduction/noise_vs_time_UT20261226"],
    "region_mask": ROOT + "/GNOMIC/reduction/noise_vs_time_UT20261227/gnomic_region_mask.npz",
    "lowgain_calib": ROOT + "/GNOMIC/reduction/noise_vs_time_UT20261227/lowgain_calib.npz",
    "least_pixels": 500,
    "nomic_badpix": ROOT + "/NOMIC/calib/master_badmap_2022.fits",
    "aq_sky": ["BetaUma_11/skys1", "BetaUma_11/skys2", "BetaUma_11/skys3", "BetaUma_11/skys4", "BetaUma_11/skys5",
               "BetaUma_10/skys1", "BetaUma_10/skys2", "BetaUma_10/skys3", "BetaUma_10/skys4", "BetaUma_10/skys5",
               "BetaUma_10/skys6"],
    "aq_2021": ["elfntest2/raw-bl3"],
    "aq_long_most": 10,
    "aq_long_least_s": 380.0,
    "aq_long_max_frames": 6600,
    "aq_most_jumps": 5,
    "aq_npix": 8000,
    "aq_bad_quadrants": [[1, 0]],
    "outlier": 5.0,
    "mask_percent": [0, 10],
    "mask_drawn": 10,
    "lowgain_data": nvf.ROOT + "/data/UT20261227/raw/GNOMIC_UT20261227_{:05d}.fits",
    "lowgain_stars": [[764, 577], [740, 577], [1308, 609], [764, 1121], [740, 1121], [1308, 1153], [588, 673], [588, 1105]],
    "lowgain_trim_s": 4.0,
    "lowgain": {
        "low_200": {"label": "GeoSnap Low Gain, 200 ms (Merak)",
                    "files": [[328, 526], [537, 591], [602, 636], [647, 682], [692, 727], [737, 771], [781, 820], [833, 885], [895, 931], [941, 976],
                              [1002, 1043], [1053, 1088], [1098, 1134], [1144, 1178], [1188, 1224], [1234, 1269], [1278, 1313], [1323, 1359], [1368, 1404],
                              [1415, 1449], [1458, 1494], [1504, 1538], [1550, 1584], [1596, 1629], [1640, 1674], [1685, 1729], [2745, 2775]]},
    },
    "aq_dark_adu": 3500.0,
    "aq_sat_adu": 28000.0,
    "gapped": ["EpsEri_UT20261219", "Procyon_UT20261219"],
    "gapped_least_s": 120.0,
    "star_r": 130,
}
FRAME_AQ = 0.109838                       # NOMIC ACQTIME of the standard mode (two coadds), s
CARDS = ("DATE-OBS", "TIME-OBS", "OBJNAME", "LOFFSETX", "LOFFSETY", "ROFFSETX", "ROFFSETY", "ACQTIME", "NCOADDS", "DETMODE",
         "NAXIS1", "NOMICFW1", "NOMICFW2", "LBT_ALT", "LLOOPON", "RLOOPON")
REPORT_S = (2.4, 10, 20, 30, 60, 120, 180)
APART = 0.2                               # two blocks count when their mean times differ by the block length within this fraction
MIN_PAIRS = 3                             # independent pairs of blocks a drawn point needs
SIMPLE_TO_S = 180.0                       # where every curve of the simplified figure ends, s
GEOSNAP_SCALE, AQUARIUS_SCALE = 0.01074, 0.0179   # arcsec per pixel
LONG_FROM_S = 5.0                         # the curves of the longest runs alone are drawn from here on, s


def cards(path: str) -> Dict[str, str]:
    """Read the header cards a run search needs.

    Parameters
    ----------
    path : str
        NOMIC FITS file.

    Returns
    -------
    h : dict of str
        Values of ``CARDS`` that are present; empty when the file cannot be read.
    """
    try:
        with open(path, "rb") as fh:
            b = fh.read(2880 * 9)
    except OSError:
        return {}
    h: Dict[str, str] = {}
    for i in range(0, len(b), 80):
        c = b[i:i + 80]
        if c[:8] == b"END     ":
            break
        if c[8:10] == b"= ":
            k = c[:8].decode("ascii", "replace").strip()
            if k in CARDS and k not in h:
                h[k] = c[10:].decode("ascii", "replace").split(" /")[0].strip().strip("'").strip()
    return h


def when(h: Dict[str, str]) -> float:
    """Start time of a NOMIC frame.

    Parameters
    ----------
    h : dict of str
        From ``cards``.

    Returns
    -------
    t : float
        Seconds since 2000-01-01, or NaN.
    """
    try:
        return (dt.datetime.fromisoformat(h["DATE-OBS"][:10] + "T" + h["TIME-OBS"]) - dt.datetime(2000, 1, 1)).total_seconds()
    except (KeyError, ValueError):
        return float("nan")


def offsets(h: Dict[str, str]) -> np.ndarray:
    """Offsets of both telescope sides.

    Parameters
    ----------
    h : dict of str
        From ``cards``.

    Returns
    -------
    o : ndarray, shape (4,)
        LOFFSETX, LOFFSETY, ROFFSETX, ROFFSETY; NaN where missing or a placeholder.
    """
    out = []
    for k in ("LOFFSETX", "LOFFSETY", "ROFFSETX", "ROFFSETY"):
        try:
            v = float(h.get(k, "nan"))
        except ValueError:
            v = float("nan")
        out.append(v if abs(v) < 900 else float("nan"))
    return np.array(out)


def standard(h: Dict[str, str]) -> bool:
    """Tell whether a frame has the standard NOMIC setup (512 x 512, two coadds, high gain, 109.8 ms).

    Parameters
    ----------
    h : dict of str
        From ``cards``.

    Returns
    -------
    ok : bool
        True for the standard setup.
    """
    try:
        return (h["NAXIS1"] == "512" and h["NCOADDS"] == "2" and h.get("DETMODE", "0") == "0" and abs(float(h["ACQTIME"]) - FRAME_AQ) < 1e-4)
    except (KeyError, ValueError):
        return False


def breaks(t: np.ndarray, off: np.ndarray, expected: np.ndarray, ok: np.ndarray, slack: float) -> List[int]:
    """Where a series of frames stops being one run.

    Parameters
    ----------
    t : ndarray, shape (n,)
        Start times, s.
    off : ndarray, shape (n, 4)
        From ``offsets``.
    expected : ndarray, shape (n - 1,)
        Time expected between neighbors, s.
    ok : ndarray of bool, shape (n,)
        Standard setup.
    slack : float
        Largest missing time, s.

    Returns
    -------
    cuts : list of int
        Indices at which a new run starts.
    """
    d = np.diff(t)
    jump = np.nanmax(np.concatenate([np.abs(np.diff(off, axis=0)), np.zeros((len(d), 1))], axis=1), axis=1)
    bad = ~np.isfinite(d) | (np.abs(d - expected) > slack) | (jump > 0.3) | (ok[1:] != ok[:-1])
    return (np.flatnonzero(bad) + 1).tolist()


def _scan(args) -> List[Dict]:
    """Search one folder for long runs, from every 50th header (worker).

    Parameters
    ----------
    args : tuple
        ``(folder, least_s)``.

    Returns
    -------
    rows : list of dict
        Runs of at least ``least_s`` seconds (columns of ``nomic_runs.csv``).
    """
    folder, least = args
    fs = sorted(f for f in os.listdir(folder) if f.endswith(".fits"))
    if len(fs) * FRAME_AQ < least:
        return []
    i = np.unique(np.append(np.arange(0, len(fs), 50), len(fs) - 1))
    H = [cards(os.path.join(folder, fs[k])) for k in i]
    t, off, ok = np.array([when(h) for h in H]), np.array([offsets(h) for h in H]), np.array([standard(h) for h in H])
    # headers that never carry precise offsets (2021 and early 2022) cannot show a nod
    precise = np.array(["e" in h.get("LOFFSETX", "") for h in H])
    e = [0] + breaks(t, off, np.diff(i) * FRAME_AQ, ok & precise, 5.0) + [len(i)]
    rows = []
    for a, b in zip(e[:-1], e[1:]):
        n = int(i[b - 1] - i[a])
        if ok[a] and precise[a] and n * FRAME_AQ >= least:
            h = H[(a + b) // 2]
            rows.append(dict(folder=folder, first=fs[i[a]], last=fs[i[b - 1]], frames=n, seconds=round(n * FRAME_AQ, 1), date=h.get("DATE-OBS", ""),
                             time=h.get("TIME-OBS", ""), target=h.get("OBJNAME", ""), fw1=h.get("NOMICFW1", ""), fw2=h.get("NOMICFW2", ""),
                             alt=h.get("LBT_ALT", ""), loops=h.get("LLOOPON", "") + "/" + h.get("RLOOPON", "")))
    return rows


def find(cfg: Dict, out: str, workers: int) -> List[Dict]:
    """Search the NOMIC archive for long runs without offsets.

    Parameters
    ----------
    cfg : dict
        Configuration.
    out : str
        Output folder; ``nomic_runs.csv`` is written there.
    workers : int
        Worker processes.

    Returns
    -------
    rows : list of dict
        Runs, longest first.
    """
    p = os.path.join(out, "nomic_runs.csv")
    if os.path.exists(p):
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))
    folders = []
    for a in sorted(os.listdir(cfg["nomic"])):
        q = os.path.join(cfg["nomic"], a)
        if os.path.isdir(q) and not a.startswith(("_", ".", "calib", "injected", "darks", "ptsrc", "Linearity")):
            folders += [os.path.join(q, b) for b in sorted(os.listdir(q)) if b.startswith(("raw", "skys", "extra", "first_skys")) and
                        os.path.isdir(os.path.join(q, b))]
    print(f"find: {len(folders)} folders", flush=True)
    rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, 24)), mp_context=mp.get_context("spawn")) as ex:
        for k, r in enumerate(ex.map(_scan, [(f, cfg["aq_long_least_s"]) for f in folders])):
            rows += r
            print(f"find: {k + 1} of {len(folders)} {os.path.relpath(folders[k], cfg['nomic'])}: {len(r)} runs", flush=True)
    rows.sort(key=lambda r: -r["seconds"])
    cols = ["folder", "first", "last", "frames", "seconds", "date", "time", "target", "fw1", "fw2", "alt", "loops"]
    with open(p + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(p + ".part", p)
    print(f"find: {len(rows)} runs of {cfg['aq_long_least_s']:.0f} s or more", flush=True)
    return rows


def _headers(paths: Sequence[str]) -> List[Tuple[float, List[float], bool]]:
    """Time, offsets and setup of a few files (worker); ``paths`` as in ``read_nomic``."""
    r = []
    for q in paths:
        h = cards(q)
        r.append((when(h), offsets(h).tolist(), standard(h)))
    return r


def _pixels(args) -> np.ndarray:
    """Read chosen pixels of a few NOMIC frames (worker).

    Parameters
    ----------
    args : tuple
        ``(paths, px)`` with ``px`` flat pixel indices, or None for whole frames.

    Returns
    -------
    v : ndarray of float32, shape (n, npix) or (n, 512, 512)
        ADU, summed over the two coadds.
    """
    from gnomic_reduce.fitsio import iter_frames, read_layout
    paths, px = args
    out = []
    for q in paths:
        f = next(iter_frames(read_layout(q)))[1]
        out.append(f if px is None else f.ravel()[px])
    return np.array(out, np.float32)


def nomic_pixels(imgs: np.ndarray, badmap: np.ndarray, cfg: Dict, seed: int) -> Optional[np.ndarray]:
    """Choose lit, good, star-free pixels of one NOMIC run.

    Parameters
    ----------
    imgs : ndarray, shape (m, 512, 512)
        Frames spread over the run, ADU.
    badmap : ndarray of bool, shape (512, 512)
        Bad pixels.
    cfg : dict
        ``aq_dark_adu``, ``aq_sat_adu``, ``aq_npix``.
    seed : int
        Seed of the draw.

    Returns
    -------
    px : ndarray of int or None
        Flat indices; None when the frames are dark or too few pixels qualify.
    """
    from scipy import ndimage
    med = np.median(imgs, axis=0)
    sig = med - cfg["aq_dark_adu"]
    good = ~badmap & (med < cfg["aq_sat_adu"])
    if np.median(sig[good]) < 0.3 * cfg["aq_dark_adu"]:
        return None
    w = ndimage.uniform_filter(good.astype(float), 15)
    sm = ndimage.uniform_filter(np.where(good, sig, 0), 15) / np.maximum(w, 0.05)
    lit = sm > 0.7 * np.median(sm[sm > 0.3 * np.percentile(sm, 99)])
    lit = ndimage.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1] > 12
    # anything star-like, still or moving: in the median image and in its largest excursions
    keep = lit & good
    for im in (med, imgs.max(0) - med, med - imgs.min(0)):
        f = np.where(keep, im, np.nan)
        base = np.nanmedian(f)
        s3 = ndimage.gaussian_filter(np.where(keep, im - base, 0), 3) / np.maximum(ndimage.gaussian_filter(keep.astype(float), 3), 0.05)
        s25 = ndimage.gaussian_filter(np.where(keep, im - base, 0), 25) / np.maximum(ndimage.gaussian_filter(keep.astype(float), 25), 0.05)
        d = s3 - s25
        q = d[keep]
        hot = keep & (np.abs(d - np.median(q)) > 6 * 1.4826 * np.median(np.abs(q - np.median(q))))
        big = ndimage.binary_opening(hot, iterations=2)
        if big.any():
            lit = lit & (ndimage.distance_transform_edt(~big) > 20)
    keep = lit & good
    tn = 1.4826 * np.median(np.abs(np.diff(imgs, axis=0)), axis=0)
    mt = np.median(tn[keep]) if keep.any() else 0
    keep &= (tn < 3 * mt) & (tn > 0.3 * mt)
    c = np.flatnonzero(keep)
    if c.size < 2000:
        return None
    return np.sort(np.random.default_rng(seed).choice(c, min(cfg["aq_npix"], c.size), replace=False))


def read_nomic(cfg: Dict, out: str, name: str, paths: Sequence[str], workers: int) -> List[Dict]:
    """Read one folder's or run's frames and split them into runs.

    Parameters
    ----------
    cfg : dict
        Configuration.
    out : str
        Output folder.
    name : str
        Name of the samples file.
    paths : sequence of str or callable
        Files in order, or a function that lists them, called only when the samples are not there yet.
    workers : int
        Worker processes.

    Returns
    -------
    runs : list of dict
        ``v`` (shape (n, npix), ADU), ``t`` (mid-frame time, s), ``px`` (flat pixel indices of the 512 x 512 frame), ``frames``
        (per image, 1), ``dt`` (s), ``name``. Runs shorter
        than 60 s, dark ones and ones without enough pixels are left out.
    """
    p = found(cfg, out, f"samples_{name}.npz")
    if not os.path.exists(p):
        from astropy.io import fits
        paths = paths() if callable(paths) else paths
        size = 100
        part = [list(paths[k:k + size]) for k in range(0, len(paths), size)]
        keep: Dict[str, np.ndarray] = {}
        with ProcessPoolExecutor(max_workers=max(1, min(workers, 24)), mp_context=mp.get_context("spawn")) as ex:
            H = [q for r in ex.map(_headers, part) for q in r]
            t, off, ok = np.array([q[0] for q in H]), np.array([q[1] for q in H]), np.array([q[2] for q in H])
            e = [0] + breaks(t, off, np.full(len(t) - 1, FRAME_AQ), ok, 5.0) + [len(t)]
            bm = fits.getdata(cfg["nomic_badpix"]).squeeze() != 0
            bm = ~bm if bm.mean() > 0.5 else bm            # the rarer value marks bad pixels
            m = 0
            for a, b in zip(e[:-1], e[1:]):
                if not ok[a] or (b - a) * FRAME_AQ < 60:
                    continue
                pick = np.linspace(a, b - 1, 41).round().astype(int)
                imgs = np.concatenate(list(ex.map(_pixels, [([paths[i]], None) for i in pick])))
                px = nomic_pixels(imgs, bm, cfg, zlib.crc32(name.encode()) + m)
                if px is None:
                    print(f"{name}: files {a}-{b - 1} left out (dark, or too few star-free pixels)", flush=True)
                    continue
                sub = [list(paths[k:min(k + size, b)]) for k in range(a, b, size)]
                v = np.concatenate(list(ex.map(_pixels, [(s, px) for s in sub])))
                v += np.random.default_rng(m).random(v.shape, np.float32) - 0.5
                keep[f"v{m}"], keep[f"t{m}"], keep[f"px{m}"] = v, t[a:b] + 0.5 * FRAME_AQ, px
                keep[f"f{m}"] = np.array([os.path.basename(paths[a]), os.path.basename(paths[b - 1])])
                m += 1
                print(f"{name}: run {m}, {b - a} frames, {px.size} pixels, level {np.median(v):.0f} ADU", flush=True)
        with open(p + ".part", "wb") as fh:
            np.savez(fh, n=m, **keep)
        os.replace(p + ".part", p)
    z = np.load(p)
    return [dict(v=z[f"v{k}"], t=z[f"t{k}"], px=z[f"px{k}"], frames=1, dt=FRAME_AQ, name=f"{name}: {z[f'f{k}'][0]} to {z[f'f{k}'][1]}") for k in range(int(z["n"]))]


def read_gapped(cfg: Dict, out: str, name: str, pix: Dict) -> List[Dict]:
    """Take the nods of a reduction with pauses between its files, from its saved coadds.

    Parameters
    ----------
    cfg : dict
        ``reduction``, ``gapped_least_s`` and ``star_r``.
    out : str
        Output folder.
    name : str
        Reduction (``EpsEri_UT20261219``); its ``coadds.csv`` and ``work/coadds.f32`` (dark-subtracted, detector X, Y) are read.
    pix : dict
        ``xy``, ``quad`` and ``use`` (False for pixels to leave out) of the GeoSnap pixels.

    Returns
    -------
    runs : list of dict
        One per aperture and visit to a nod position of ``gapped_least_s`` or more: ``v``, ``t``, ``frames`` (raw frames per
        coadd), ``dt`` (time the frames of one coadd take, s), ``quad`` and ``name``.
    """
    folder = os.path.join(cfg["reduction"], name)
    with open(os.path.join(folder, "coadds.csv"), newline="") as fh:
        L = list(csv.DictReader(fh))
    stack = os.path.join(folder, "work", "coadds.f32")
    size = os.path.getsize(stack) // (4 * len(L))
    side = int(round(size ** 0.5))
    if side * side != size:
        raise SystemExit(f"{stack}: size does not fit {len(L)} square coadds")
    x, y = pix["xy"].T
    p = found(cfg, out, f"samples_{name}.npy")
    if not os.path.exists(p):
        m = np.memmap(stack, np.float32, "r", shape=(len(L), side, side))
        v = np.empty((len(L), len(x)), np.float32)
        for i in range(len(L)):
            v[i] = m[i][y, x]
            if (i + 1) % 200 == 0 or i + 1 == len(L):
                print(f"{name}: {i + 1} of {len(L)} coadds", flush=True)
        with open(p + ".part", "wb") as fh:
            np.save(fh, v)
        os.replace(p + ".part", p)
    v = np.load(p, mmap_mode="r")
    split = nvf.CONFIG["split_y"]
    runs = []
    n0 = int(np.median([int(r["n"]) for r in L]))
    for k, nm in enumerate(("SX", "DX")):
        vis: List[Dict] = []
        for i, r in enumerate(L):
            s, why = json.loads(r["stars"]), json.loads(r["why"])
            if len(s) < 2 or why[k] != "ok" or int(r["n"]) != n0 or r["status"].find("ok") < 0:
                continue
            t, xs, ys = float(r["t_mid_s"]), s[k][0], s[k][1]
            q = vis[-1] if vis else None
            if q and abs(xs - q["x"]) < 15 and abs(ys - q["y"]) < 15 and t - q["t"][-1] < 60:
                q["i"].append(i)
                q["t"].append(t)
                q["other"].append(s[1 - k][:2])
            else:
                vis.append(dict(x=xs, y=ys, i=[i], t=[t], other=[s[1 - k][:2]]))
        for q in vis:
            if q["t"][-1] - q["t"][0] < cfg["gapped_least_s"]:
                continue
            use = (y < split) if nm == "SX" else (y >= split)
            use = use & pix["use"] & (np.hypot(x - q["x"], y - q["y"]) > cfg["star_r"])
            a = np.array(v[q["i"][0]:q["i"][-1] + 1][np.array(q["i"]) - q["i"][0]][:, use])
            good = np.isfinite(a).all(0)
            if good.sum() < cfg["least_pixels"]:
                continue
            runs.append(dict(v=a[:, good], t=np.array(q["t"]), frames=n0, dt=n0 * 0.012, quad=pix["quad"][use][good],
                             **tiles(cfg, x[use][good], y[use][good], pix["quad"][use][good], GEOSNAP_SCALE),
                             name=f"{name} {nm} {L[q['i'][0]]['num']}-{L[q['i'][-1]]['num']}"))
    return runs


def found(cfg: Dict, out: str, name: str) -> str:
    """Path of a file of samples, new or from an earlier run.

    Parameters
    ----------
    cfg : dict
        ``earlier`` (folders of earlier runs, only read).
    out : str
        Output folder.
    name : str
        File name.

    Returns
    -------
    path : str
        The file in ``out``, or the first one in ``earlier`` where ``out`` has none; the path in ``out`` when there is none at all.
    """
    for folder in [out] + list(cfg.get("earlier", [])):
        if os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return os.path.join(out, name)


def outside(cfg: Dict, xy: np.ndarray) -> np.ndarray:
    """Tell which pixels the region mask leaves.

    Parameters
    ----------
    cfg : dict
        ``region_mask``: .npz file whose ``full`` (detector X, Y) is 0 in the usable field, or empty for no mask.
    xy : ndarray of int, shape (npix, 2)
        Detector X, Y.

    Returns
    -------
    ok : ndarray of bool, shape (npix,)
        True outside the warm patch, the edges of the field stops and the edge of the field.
    """
    if not cfg.get("region_mask"):
        return np.ones(len(xy), bool)
    return np.load(cfg["region_mask"])["full"][xy[:, 1], xy[:, 0]] == 0


def apertures(cfg: Dict, runs: Sequence[Dict]) -> List[Dict]:
    """Split runs into one run per aperture.

    Parameters
    ----------
    cfg : dict
        ``least_pixels`` (an aperture with fewer is left out).
    runs : sequence of dict
        Runs with ``v`` (shape (n, npix)) and ``upper`` (True for the pixels of the upper aperture, shape (npix,)).

    Returns
    -------
    parts : list of dict
        The runs of the lower and the upper aperture, with every array of npix values cut to match.
    """
    parts = []
    for i, r in enumerate(runs):
        for name, side in (("lower", ~r["upper"]), ("upper", r["upper"])):
            if side.sum() >= cfg["least_pixels"]:
                cut = {k: q[side] for k, q in r.items() if isinstance(q, np.ndarray) and k != "t" and q.shape == side.shape}
                parts.append({**r, **cut, "v": r["v"][:, side], "name": f"{r['name']}, {name} aperture", "whole": f"{i} {r['name']}"})
    return parts


def typical(ratios: Sequence[float], most: float) -> List[bool]:
    """Tell which runs of a curve have a noise near that of the others.

    Parameters
    ----------
    ratios : sequence of float
        Noise over ideal of each run, near 60 s.
    most : float
        Largest ratio kept, as a multiple of the median of ``ratios``.

    Returns
    -------
    keep : list of bool
        False for the runs above ``most`` times the median.
    """
    return [bool(r <= most * np.median(ratios)) for r in ratios]


def quadrants(cfg: Dict, runs: Sequence[Dict]) -> List[Dict]:
    """Split AQUARIUS runs into one run per detector quadrant, without the bad ones.

    Parameters
    ----------
    cfg : dict
        ``aq_bad_quadrants`` (quadrants to leave out, as [x half, y half], 0 or 1 each) and ``least_pixels``.
    runs : sequence of dict
        From ``read_nomic``.

    Returns
    -------
    parts : list of dict
        Runs with the pixels of one quadrant each.
    """
    parts = []
    for n, r in enumerate(runs):
        y, x = np.divmod(r["px"], 512)
        for i in (0, 1):
            for j in (0, 1):
                k = (x // 256 == i) & (y // 256 == j)
                if [i, j] not in cfg["aq_bad_quadrants"] and k.sum() >= cfg["least_pixels"]:
                    parts.append({**r, "v": r["v"][:, k], "px": r["px"][k], "name": f"{r['name']}, quadrant x{i} y{j}", "whole": f"{n} {r['name']}",
                                  **tiles(cfg, x[k], y[k], np.zeros(k.sum(), int), AQUARIUS_SCALE)})
    return parts


def tiles(cfg: Dict, x: np.ndarray, y: np.ndarray, quad: np.ndarray, scale: float) -> Dict[str, np.ndarray]:
    """Number the square tiles that pixels fall into, for the spatial filter.

    Parameters
    ----------
    cfg : dict
        ``tile_arcsec``: side of the tiles, arcsec; missing or 0 for no filter.
    x, y : ndarray of int, shape (npix,)
        Pixel positions.
    quad : ndarray of int, shape (npix,)
        Readout quadrant; tiles do not cross quadrants.
    scale : float
        Pixel scale, arcsec per pixel.

    Returns
    -------
    label : dict
        ``tile`` (ndarray of int64, shape (npix,)), or empty without a filter.
    """
    if not cfg.get("tile_arcsec"):
        return {}
    n = max(1, int(round(float(cfg["tile_arcsec"]) / scale)))
    return {"tile": np.asarray(quad, np.int64) * 10 ** 8 + np.asarray(y, np.int64) // n * 10 ** 4 + np.asarray(x, np.int64) // n}


def tile_filter(tile: np.ndarray, least: int = 8):
    """Make the function that takes the median of its tile out of each pixel.

    Parameters
    ----------
    tile : ndarray of int, shape (npix,)
        Tile of each pixel.
    least : int, default 8
        Fewest pixels of a tile; smaller tiles are left out.

    Returns
    -------
    flat : callable
        Takes an array of shape (npix,) and returns the filtered values of the pixels in large enough tiles, divided by the
        scatter that the same filter leaves of white noise of unit scatter, so that white noise keeps its size.
    """
    order = np.argsort(tile, kind="stable")
    cut = np.r_[0, np.flatnonzero(np.diff(tile[order])) + 1, len(tile)]
    groups = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if b - a >= least]
    if not groups:
        raise SystemExit(f"no tile has {least} pixels; make the tiles larger")
    n = np.array([len(g) for g in groups])
    index = np.zeros((len(groups), n.max()), np.int64)
    there = np.arange(n.max()) < n[:, None]
    index[there] = np.concatenate(groups)
    rows = np.arange(len(groups))

    def raw(d: np.ndarray) -> np.ndarray:
        """Values without the tile medians."""
        a = np.where(there, d[index], np.inf)
        q = np.sort(a, axis=1)
        return (a - 0.5 * (q[rows, (n - 1) // 2] + q[rows, n // 2])[:, None])[there]

    rng = np.random.default_rng(5)
    left = float(np.sqrt(np.mean([nvf.robust(raw(rng.normal(size=len(tile)))[None])[0] ** 2 for _ in range(60)])))
    return lambda d: raw(d) / left


def time_curve(run: Dict, one: float, frame_s: float, times: Sequence[float]) -> List[Dict]:
    """Noise against block length for one run.

    Parameters
    ----------
    run : dict
        ``v`` (shape (n, npix)), ``t`` (mid-times, s), ``frames`` (per image) and ``dt`` (time the frames of an image take, s).
        With ``tile`` (from ``tiles``), the median of each tile is taken out of every difference of blocks first (spatial filter);
        ``flat``, where present, is a filter to use in its place (as ``tile_filter`` returns);
        then at most 40 pairs per start time are measured, spread over the run.
    one : float
        Photon and read noise of one frame, ADU, taken out of the frames read and put back for all frames.
    frame_s : float
        Frame period, s.
    times : sequence of float
        Block lengths, s.

    Returns
    -------
    rows : list of dict
        Per block length: ``seconds``, ``sq`` (squared noise with every frame read, ADU^2, per pair), ``sq_std`` (the same from clipped
        standard deviations), ``sq_all`` (from plain ones, outliers included), ``raw_sq`` (as measured) and ``pairs`` (pairs that do
        not overlap).

    Notes
    -----
    With pauses, the images of two neighboring blocks can lie much closer together than the blocks (two halves of one file) or
    farther apart. Pairs whose mean times do not differ by the block length within ``APART`` are left out, so lengths between
    those of a file and of a file with its pause have no value.
    """
    v, t, dt_i = run["v"], run["t"], run["dt"]
    t0, t1 = t[0] - 0.5 * dt_i, t[-1] + 0.5 * dt_i
    fill = len(t) * dt_i / (t1 - t0)
    rows = []
    flat = run["flat"] if "flat" in run else tile_filter(run["tile"]) if "tile" in run else None
    cs = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v - v.mean(0, dtype=np.float64), axis=0, dtype=np.float64)])
    for T in times:
        if t1 - t0 < 2 * T * (1 - 1e-6) or T < 0.999 * dt_i:
            continue
        sq, ss, sa, raw, n_ind = [], [], [], [], 0
        for ph in ((0.0, 0.25, 0.5, 0.75) if T > 3.9 * dt_i else (0.0,)):
            e = np.arange(t0 + ph * T, t1 + 1e-3 * dt_i, T)
            if len(e) < 3:
                continue
            k = np.searchsorted(t, e - 1e-6)
            n = np.diff(k)
            full = n * dt_i >= 0.6 * min(fill, 1.0) * T
            m = [(cs[b] - cs[a]) / (b - a) if q else None for a, b, q in zip(k[:-1], k[1:], full)]
            mid = [t[a:b].mean() if q else np.nan for a, b, q in zip(k[:-1], k[1:], full)]
            js = [j for j in range(len(m) - 1) if m[j] is not None and m[j + 1] is not None and abs(mid[j + 1] - mid[j] - T) <= APART * T]
            n_ind += len(js) * (ph == 0.0)
            if flat is not None and len(js) > 40:
                js = [js[i] for i in np.linspace(0, len(js) - 1, 40).astype(int)]
            for j in js:
                d = m[j + 1] - m[j]
                d = (flat(d) if flat is not None else d)[None]
                s = nvf.robust(d)
                c = nvf.clipped_std(d, s)
                white = one ** 2 / run["frames"] * (1 / n[j] + 1 / n[j + 1])
                back = one ** 2 * frame_s / T
                raw.append(float(s[0] ** 2 / 2))
                sq.append(raw[-1] - white / 2 + back)
                ss.append(float(c[0] ** 2 / 2) - white / 2 + back)
                sa.append(float(np.var(d)) / 2 - white / 2 + back)
        if sq:
            rows.append(dict(seconds=float(T), sq=sq, sq_std=ss, sq_all=sa, raw_sq=raw, pairs=max(n_ind, 1)))
    return rows


def combine(curves: Sequence[Tuple[List[Dict], float]], frame_s: float) -> List[Dict]:
    """Join the runs of one kind, each relative to its own ideal.

    Parameters
    ----------
    curves : sequence of tuple
        ``(rows, ideal)`` per run: rows of ``time_curve`` and the ideal noise of one frame, ADU.
    frame_s : float
        Frame period, s.

    Returns
    -------
    rows : list of dict
        Per block length: ``seconds``, ``frames``, ``ratio`` (noise over ideal, quadratic mean over runs weighted by their pairs),
        ``p16``, ``p84`` (over block pairs), ``ratio_std`` (clipped), ``ratio_all`` (outliers included), ``pairs`` and ``runs``.
    """
    out = []
    for T in sorted({r["seconds"] for c, _ in curves for r in c}):
        num, nus, nua, wt, allq, runs = 0.0, 0.0, 0.0, 0, [], 0
        for c, ideal in curves:
            for r in c:
                if r["seconds"] == T:
                    f = 1 / (ideal ** 2 * frame_s / T)
                    num += r["pairs"] * np.mean(r["sq"]) * f
                    nus += r["pairs"] * np.mean(r["sq_std"]) * f
                    nua += r["pairs"] * np.mean(r["sq_all"]) * f
                    wt += r["pairs"]
                    allq += [q * f for q in r["sq"]]
                    runs += 1
        lo, hi = np.percentile(allq, [16, 84])
        root = lambda q: float(np.sqrt(max(q, 0)))
        out.append(dict(seconds=T, frames=T / frame_s, ratio=root(num / wt), p16=root(lo), p84=root(hi), ratio_std=root(nus / wt),
                        ratio_all=root(nua / wt), pairs=wt, runs=runs))
    return out


def run_rows(kind: str, runs: Sequence[Tuple[str, str, List[Dict]]]) -> List[Dict]:
    """Rows of a table with the curve of each run.

    Parameters
    ----------
    kind : str
        Curve that the runs belong to.
    runs : sequence of tuple
        Per run: name, name of the exposure sequence it is a part of (the same for its apertures or quadrants), and its rows of
        ``combine``.

    Returns
    -------
    rows : list of dict
        ``kind``, ``number`` (of the run in its curve), ``run``, ``whole``, ``seconds``, ``frames``, ``ratio`` and ``pairs``.
    """
    return [dict(kind=kind, number=i, run=name, whole=whole, **{c: q[c] for c in ("seconds", "frames", "ratio", "pairs")})
            for i, (name, whole, own) in enumerate(runs) for q in own]


def write_rows(path: str, rows: Sequence[Dict]) -> None:
    """Write ``rows`` (with the same keys) to the CSV file ``path``."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fixed_sets(rows: Sequence[Dict]) -> Dict[str, List[Dict]]:
    """Join runs into curves in which the same runs count at every block length.

    Blocks of a given length fit only into runs of at least twice that length. A mean over all runs that hold a block
    therefore changes its runs along the curve, and steps where noisier or quieter runs end.

    Parameters
    ----------
    rows : sequence of dict
        Rows of ``run_rows`` of one kind.

    Returns
    -------
    curves : dict of list of dict
        ``main``: the runs that reach the longest block that at least half of all runs reach. ``long``: the runs that reach
        3 minutes, where the main curve does not (else empty). Per block length: ``seconds``, ``frames``, ``ratio`` (quadratic mean,
        each run weighted by its pairs at the shortest length), ``pairs``, ``runs`` and ``independent`` (pairs of one aperture or
        quadrant only, summed over the exposure sequences).

    Notes
    -----
    A block length is kept if at least 90% of the runs of the set have it (pauses can leave a run without pairs).
    """
    each: Dict[int, Dict[float, Dict]] = {}
    for q in rows:
        each.setdefault(int(q["number"]), {})[float(q["seconds"])] = q
    if not each:
        return {"main": [], "long": []}
    ends = np.array([max(r) for r in each.values()])

    def join(least: float) -> List[Dict]:
        """Curve of the runs that reach ``least`` seconds."""
        use = [r for r, e in zip(each.values(), ends) if e >= least * 0.999]
        weight = [float(r[min(r)]["pairs"]) for r in use]
        wholes = len({next(iter(r.values()))["whole"] for r in use})
        out = []
        for T in sorted({t for r in use for t in r}):
            has = [(w, r[T]) for w, r in zip(weight, use) if T in r]
            if len(has) < 0.9 * len(use):
                continue
            pairs = sum(float(q["pairs"]) for _, q in has)
            out.append(dict(seconds=T, frames=float(has[0][1]["frames"]), ratio=float(np.sqrt(sum(w * float(q["ratio"]) ** 2 for w, q in has) / sum(w for w, _ in has))),
                            pairs=int(pairs), runs=len(has), independent=round(pairs * wholes / len(use), 1)))
        return out

    end = max(T for T in {t for r in each.values() for t in r} if (ends >= T * 0.999).mean() >= 0.5)
    return {"main": join(end), "long": join(180 * 0.98) if end < 180 * 0.98 and (ends >= 180 * 0.98).any() else []}


def grid(dt_i: float, longest: float) -> List[float]:
    """Block lengths: whole images, about 10 per decade, and the report times.

    Parameters
    ----------
    dt_i : float
        Shortest length, s.
    longest : float
        Longest length, s.

    Returns
    -------
    times : list of float
        Increasing lengths, s, rounded to whole multiples of ``dt_i``.
    """
    g = 10 ** np.arange(np.log10(dt_i), np.log10(max(longest, dt_i)) + 1e-9, 0.1)
    k = {int(round(x / dt_i)) for x in list(g) + [q for q in REPORT_S if dt_i <= q <= longest]}
    return [round(q * dt_i, 9) for q in sorted(k) if q >= 1]


def geosnap_runs(cfg: Dict, pix: Dict, keep: np.ndarray,
                 names: Sequence[str] = ("single", "nod", "stare", "dark")) -> Dict[str, List[Dict]]:
    """GeoSnap runs without pauses, from the samples of ``noise_vs_frames.py``.

    Parameters
    ----------
    cfg : dict
        ``geosnap_samples``.
    pix : dict
        Pixels.
    keep : ndarray of bool
        Pixels to use.
    names : sequence of str, default all four
        File sets to read.

    Returns
    -------
    kinds : dict of list of dict
        Runs of ``single``, ``nod``, ``stare`` and ``dark``, as in ``read_nomic`` with ``quad``, ``level`` (above the dark, ADU) and
        ``upper`` (True in the upper aperture).
    """
    from astropy.io import fits
    c = nvf.CONFIG if "geosnap_config" not in cfg else {**nvf.CONFIG, **cfg["geosnap_config"]}
    x, y = pix["xy"][keep].T
    quad = pix["quad"][keep]
    out: Dict[str, List[Dict]] = {}
    for name in names:
        z = dict(np.load(os.path.join(cfg["geosnap_samples"], f"samples_{name}.npz")))
        v = z["v"][:, keep]
        level = v.mean(0, dtype=np.float64) - fits.getdata(c["sets"][name]["dark"]).astype(float)[y, x]
        co, di = int(z["coadd"]), float(z["dt"])
        n = len(x)                                  # image number and pixel in one integer, to see what each run took
        code = np.arange(len(v), dtype=np.int64)[:, None] * n + np.arange(n, dtype=np.int64)
        for r in nvf.split_runs({**z, "v": code}, c["sets"][name], c, y):
            i, px = r[:, 0] // n, r[0] % n
            out.setdefault(name, []).append(dict(v=v[i][:, px], t=i * di, frames=co, dt=di, quad=quad[px], level=level[px], upper=y[px] >= c["split_y"],
                                                 name=f"{name} image {i[0]}-{i[-1]}", **tiles(cfg, x[px], y[px], quad[px], GEOSNAP_SCALE)))
        del code
    return out


def chop_noise(v: np.ndarray, most: int = 400) -> float:
    """Noise of one AQUARIUS frame from frames in the same chop position.

    Parameters
    ----------
    v : ndarray, shape (n, npix)
        Consecutive frames, ADU.
    most : int, default 400
        Pairs used, spread over the run.

    Returns
    -------
    sigma : float
        Quadratic mean of the robust scatter of frames two apart, over sqrt(2), ADU.
    """
    i = np.unique(np.linspace(0, len(v) - 3, most).astype(int))
    return float(np.sqrt(np.mean([nvf.robust((v[k + 2] - v[k])[None])[0] ** 2 / 2 for k in i])))


def jumps(v: np.ndarray) -> int:
    """Count sudden changes of the background pattern of an AQUARIUS run.

    Parameters
    ----------
    v : ndarray, shape (n, npix)
        Consecutive frames, ADU.

    Returns
    -------
    n_jumps : int
        Neighboring averages of 10 frames whose difference scatters by more than 1.6 times the median difference.
    """
    m = len(v) // 10
    b = v[:m * 10].reshape(m, 10, -1).mean(1)
    d = nvf.robust(np.diff(b, axis=0))
    return int((d > 1.6 * np.median(d)).sum())


def measure(cfg: Dict, out: str, workers: int, geosnap: bool = True) -> Tuple[Dict, Dict]:
    """Measure every curve and write the tables.

    Parameters
    ----------
    cfg : dict
        Configuration.
    out : str
        Output folder.
    workers : int
        Worker processes.
    geosnap : bool, default True
        Measure GeoSnap too; else its rows are taken from the tables of an earlier run.

    Returns
    -------
    curves : dict of list of dict
        Rows of ``combine`` by kind.
    info : dict
        Contents of ``summary.json``.
    """
    kinds: Dict[str, Dict] = {}
    used: List[Dict] = []
    each_run: List[Dict] = []

    def add(kind: str, label: str, runs: List[Dict], frame_s: float, ideal_of) -> None:
        """Measure ``runs`` and keep their joint curve as ``kind``; ``ideal_of`` gives a run's ideal noise of one frame."""
        cs, near60 = [], []
        for r in runs:
            one = ideal_of(r)
            span = r["t"][-1] - r["t"][0] + r["dt"]
            c = time_curve(r, one, frame_s, grid(2 * frame_s if kind.startswith("aq") else frame_s if r["frames"] == 1 else r["dt"], span / 2))
            if c:
                cs.append((c, one))
                own = combine([(c, one)], frame_s)
                near = min(own, key=lambda q: abs(np.log(q["seconds"] / 60)))
                used.append(dict(kind=kind, run=r["name"], images=len(r["t"]), seconds=round(span, 1), pixels=r["v"].shape[1], one_frame_adu=round(one, 3),
                                 ratio_near_60s=round(near["ratio"], 3), at_s=round(near["seconds"], 1)))
                r["own"] = own
                near60.append(near["ratio"])
        if cs:
            keep = typical(near60, cfg["outlier"])
            for q, k in zip(used[-len(cs):], keep):
                q["kept"] = int(k)
                if not k:
                    print(f"left out of {kind}, over {cfg['outlier']:g} times the median: {q['run']}, {q['ratio_near_60s']} x ideal", flush=True)
            cs = [c for c, k in zip(cs, keep) if k]
            each_run.extend(run_rows(kind, [(r["name"], r.get("whole", r["name"].replace(" SX ", " ").replace(" DX ", " ")), r["own"])
                                            for r, k in zip([r for r in runs if "own" in r], keep) if k]))
            kinds[kind] = dict(label=label, rows=combine(cs, frame_s), runs=len(cs), frame_s=frame_s)
            print(f"{kind}: {len(cs)} runs", flush=True)
            for T in REPORT_S:
                v = value(kinds[kind]["rows"], T)
                if v:
                    print(f"    {T:6.1f} s: {v[0]:6.2f} x ideal ({v[1]} pairs)", flush=True)

    if geosnap:
        model = {"gain": nvf.CONFIG["gain"], "read_noise": nvf.CONFIG["read_noise"]}
        g = {**nvf.CONFIG, **cfg.get("geosnap_config", {})}
        pix = dict(np.load(os.path.join(cfg["geosnap_samples"], "pixels.npz")))
        lit = nvf.unclipped(g, pix["xy"])
        keep = lit & outside(cfg, pix["xy"])
        print(f"GeoSnap pixels: {lit.sum()} not clipped, {keep.sum()} of them outside the region mask", flush=True)
        geo = lambda r: nvf.model_noise(r["level"], r["quad"], model)
        G = {k: apertures(cfg, q) for k, q in geosnap_runs(cfg, pix, keep).items()}
        add("geo_single", "GeoSnap, Single Frames (Procyon)", G["single"], 0.012, geo)
        add("geo_nod", "GeoSnap, One Nod (Merak, UT Dec 25)", G["nod"], 0.012, geo)
        add("geo_stare", "GeoSnap, No Nods (Merak, UT Dec 25)", G["stare"], 0.012, geo)
        sky = geo(G["nod"][0])
        add("geo_dark", "GeoSnap, Dark, Relative to Merak's Ideal", G["dark"], 0.012, lambda r: sky)
        if "geo_dark" in kinds:                       # no photon noise is in the darks, so nothing is taken out or put back (no pauses)
            kinds["geo_dark"]["label"] = "GeoSnap, Dark (Over Merak's Ideal)"
        pk = dict(xy=pix["xy"][lit], quad=pix["quad"][lit], use=keep[lit])
        for name in cfg["gapped"]:
            runs = read_gapped(cfg, out, name, pk)
            add("geo_" + name.split("_")[0].lower(), f"GeoSnap, One Nod ({'Eps Eri' if name.startswith('Eps') else name.split('_')[0]}, UT Dec 19)", runs, 0.012,
                lambda r: nvf.model_noise(r["v"].mean(0, dtype=np.float64), r["quad"], model))
    else:
        with open(os.path.join(out, "summary.json")) as fh:
            before = json.load(fh)
        with open(os.path.join(out, "noise_vs_time.csv"), newline="") as fh:
            for q in csv.DictReader(fh):
                if q["kind"].startswith("geo"):
                    b = before[q["kind"]]
                    kinds.setdefault(q["kind"], dict(label=b["label"], rows=[], runs=b["runs"], frame_s=b["frame_s"]))["rows"].append(
                        {c: float(v) for c, v in q.items() if c != "kind"})
        with open(os.path.join(out, "runs_measured.csv"), newline="") as fh:
            used += [{"kept": 1, **q} for q in csv.DictReader(fh) if q["kind"].startswith("geo")]
        with open(os.path.join(out, "run_curves.csv"), newline="") as fh:
            each_run += [q for q in csv.DictReader(fh) if q["kind"].startswith("geo")]
    aq = lambda r: chop_noise(r["v"])
    each: List[Dict] = []
    done = set()

    def folder(name: str) -> List[Dict]:
        """Runs of one NOMIC folder (relative to the archive)."""
        q = os.path.join(cfg["nomic"], name)
        done.add(q)
        return steady(read_nomic(cfg, out, "aq_" + name.replace("/", "_"), lambda: [os.path.join(q, f) for f in sorted(os.listdir(q)) if f.endswith(".fits")],
                                 workers))

    def steady(runs: List[Dict]) -> List[Dict]:
        """Drop the ``runs`` that move although their offsets are constant."""
        keep_ = []
        for r in runs:
            n = jumps(r["v"])
            if n > int(cfg["aq_most_jumps"]):
                print(f"left out: {r['name']}: {n} jumps", flush=True)
            else:
                keep_.append(r)
        return keep_

    sky_runs = [r for n in cfg["aq_sky"] for r in folder(n)]
    long_runs = []
    p = found(cfg, out, "nomic_runs.csv")
    if os.path.exists(p):
        with open(p, newline="") as fh:
            L = [r for r in csv.DictReader(fh) if r["folder"] not in done]
        for r in L[:int(cfg["aq_long_most"])]:
            tag = os.path.relpath(r["folder"], cfg["nomic"]).replace("/", "_") + "_" + r["first"].split(".")[0].split("_")[-1]
            names = lambda r=r: [os.path.join(r["folder"], f) for f in sorted(os.listdir(r["folder"])) if f.endswith(".fits") and
                                 r["first"] <= f <= r["last"]][:int(cfg["aq_long_max_frames"])]
            long_runs += steady(read_nomic(cfg, out, "aqlong_" + tag, names, workers))
    else:
        print("nomic_runs.csv is missing: run 'find' for more long AQUARIUS runs", flush=True)
    if sky_runs:
        sky_runs = quadrants(cfg, sky_runs)
        add("aq_sky", "AQUARIUS (Merak, 2024)", sky_runs, FRAME_AQ, aq)
    if long_runs:
        long_runs = quadrants(cfg, long_runs)
        add("aq_long", "AQUARIUS (Other Long Runs)", long_runs, FRAME_AQ, aq)
    old = [r for n in cfg["aq_2021"] for r in folder(n)]
    if old:
        old = quadrants(cfg, old)
        add("aq_2021", "AQUARIUS (Test of UT 2021 Mar 1)", old, FRAME_AQ, aq)
    for r in sky_runs + long_runs + old:
        each.append(dict(name=r["name"], rows=r.get("own", [])))

    curves = {k: q["rows"] for k, q in kinds.items()}
    info = {k: dict(label=q["label"], runs=q["runs"], frame_s=q["frame_s"],
                    over_ideal={str(T): value(q["rows"], T) for T in REPORT_S}) for k, q in kinds.items()}
    with open(os.path.join(out, "noise_vs_time.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["kind", "seconds", "frames", "ratio", "p16", "p84", "ratio_std", "ratio_all", "pairs", "runs"])
        w.writeheader()
        for k, rows in curves.items():
            w.writerows([dict(kind=k, **r) for r in rows])
    with open(os.path.join(out, "runs_measured.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["kind", "run", "images", "seconds", "pixels", "one_frame_adu", "ratio_near_60s", "at_s", "kept"])
        w.writeheader()
        w.writerows(used)
    write_rows(os.path.join(out, "run_curves.csv"), each_run)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    with open(os.path.join(out, "aquarius_runs.json"), "w") as fh:
        json.dump(each, fh)
    return curves, info


def dark_scatter(runs: Sequence[Dict], seconds: float = 60.0) -> np.ndarray:
    """Slow drift of each pixel in the dark.

    Parameters
    ----------
    runs : sequence of dict
        Dark runs of ``geosnap_runs``, all with the same pixels.
    seconds : float, default 60
        Block length, s; half the shortest run where that is less.

    Returns
    -------
    rms : ndarray, shape (npix,)
        Quadratic mean of the differences of neighboring blocks over sqrt(2), without each quadrant's median, ADU.
    """
    seconds = min([seconds] + [len(r["v"]) // 2 * r["dt"] for r in runs])
    total, m = 0.0, 0
    for r in runs:
        k = int(round(seconds / r["dt"]))
        b = np.stack([r["v"][i * k:(i + 1) * k].mean(0, dtype=np.float64) for i in range(len(r["v"]) // k)])
        d = np.diff(b, axis=0) / np.sqrt(2)
        for q in np.unique(r["quad"]):
            d[:, r["quad"] == q] -= np.median(d[:, r["quad"] == q], axis=1, keepdims=True)
        total, m = total + (d ** 2).sum(0), m + len(d)
    return np.sqrt(total / m)


def masked(cfg: Dict, out: str) -> None:
    """Measure GeoSnap's curves without the pixels that drift most in the dark.

    Parameters
    ----------
    cfg : dict
        ``geosnap_samples`` and ``mask_percent`` (percentages of pixels left out).
    out : str
        Output folder; ``noise_vs_time_masked.csv`` is written there.

    Notes
    -----
    On sky, the pixels are chosen from all darks. The dark curve is measured in the two dark runs that did not choose
    them, in turn, since a choice made and tested on the same data looks better than it is.
    """
    g = {**nvf.CONFIG, **cfg.get("geosnap_config", {})}
    model = {"gain": nvf.CONFIG["gain"], "read_noise": nvf.CONFIG["read_noise"]}
    pix = dict(np.load(os.path.join(cfg["geosnap_samples"], "pixels.npz")))
    keep = nvf.unclipped(g, pix["xy"]) & outside(cfg, pix["xy"])
    G = geosnap_runs(cfg, pix, keep, ("nod", "dark"))
    y = pix["xy"][keep][:, 1]
    side = {n: (y < g["split_y"]) == (n == "SX") for n in ("SX", "DX")}
    if len(G["dark"]) == 1:                           # cut a single run in the middle
        r, m = G["dark"][0], len(G["dark"][0]["v"]) // 2
        G["dark"] = [{**r, "v": r["v"][q], "t": r["t"][q]} for q in (slice(0, m), slice(m, None))]
    halves = (G["dark"][:len(G["dark"]) // 2], G["dark"][len(G["dark"]) // 2:])
    rows: List[Dict] = []

    def cut(r: Dict, ok: np.ndarray) -> Dict:
        """Run ``r`` with the pixels ``ok`` alone."""
        return {**r, "v": r["v"][:, ok], "quad": r["quad"][ok], "level": r["level"][ok], "upper": r["upper"][ok]}

    def measure_kind(kind: str, pct: float, runs: Sequence[Dict], ideal: Optional[float] = None) -> None:
        """Add the joint curve of ``runs`` to the table; ``ideal`` replaces each run's own noise of one frame, ADU."""
        cs, own = [], []
        for r in apertures(cfg, runs):
            one = ideal or nvf.model_noise(r["level"], r["quad"], model)
            c = time_curve(r, one, 0.012, grid(r["dt"], (r["t"][-1] - r["t"][0] + r["dt"]) / 2))
            if c:
                cs.append((c, one))
                own.append((r["name"], r["whole"], combine([(c, one)], 0.012)))
        if kind == "geo_nod" and pct == float(cfg["mask_drawn"]):
            write_rows(os.path.join(out, "run_curves_masked.csv"), run_rows("geo_nod_masked", own))
        joint = combine(cs, 0.012)
        rows.extend(dict(kind=kind, masked_percent=pct, **q) for q in joint)
        for T in (2.4, 20.0, 60.0, 120.0, 180.0):
            v = value(joint, T)
            if v:
                j = min(joint, key=lambda q: abs(np.log(q["seconds"] / T)))
                print(f"{kind} {pct:5.1f}% masked {T:6.1f} s: {v[0]:.3f} x ideal, clipped {j['ratio_std']:.3f}, all {j['ratio_all']:.3f} ({v[1]} pairs)", flush=True)

    drift = dark_scatter(G["dark"])
    if side["SX"].sum() == side["DX"].sum():
        raise SystemExit("both apertures have the same number of pixels: runs can't be told apart")
    sky = nvf.model_noise(G["nod"][0]["level"], G["nod"][0]["quad"], model)
    for pct in cfg["mask_percent"]:
        ok = drift <= np.percentile(drift, 100 - pct)
        measure_kind("geo_nod", pct, [cut(r, ok[side["SX" if r["v"].shape[1] == side["SX"].sum() else "DX"]]) for r in G["nod"]])
        held = []
        for a, b in (halves, halves[::-1]):
            q = dark_scatter(a)
            held += [cut(r, q <= np.percentile(q, 100 - pct)) for r in b]
        measure_kind("geo_dark", pct, held, sky)
    with open(os.path.join(out, "noise_vs_time_masked.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written to {out}")


def read_lowgain(cfg: Dict, out: str, name: str, workers: int) -> List[Dict]:
    """Samples of the low-gain runs of one frame time.

    Parameters
    ----------
    cfg : dict
        ``lowgain``, ``lowgain_data``, ``lowgain_stars``, ``lowgain_trim_s``, ``geosnap_samples`` and ``geosnap_config``.
    out : str
        Output folder; ``samples_<name>_<first file>.npz`` are kept there and read again.
    name : str
        Key of ``lowgain``.
    workers : int
        Worker processes.

    Returns
    -------
    runs : list of dict
        Runs at one pointing with both loops closed: ``v`` (shape (n, npix), ADU), ``t`` (mid-times, s), ``frames`` (per image),
        ``dt`` (time per image, s), ``frame_s`` (frame period, s), ``quad``, ``xy``, ``upper`` (True in the upper aperture) and
        ``name``, without the pixels of the region mask.
    """
    g = {**nvf.CONFIG, **cfg.get("geosnap_config", {})}
    pix = dict(np.load(os.path.join(cfg["geosnap_samples"], "pixels.npz")))
    ok = nvf.unclipped(g, pix["xy"])
    for x, y in cfg["lowgain_stars"]:
        ok &= np.hypot(pix["xy"][:, 0] - x, pix["xy"][:, 1] - y) > g["star_r"]
    runs = []
    for a, b in cfg["lowgain"][name]["files"]:
        p = found(cfg, out, f"samples_{name}_{a:05d}.npz")
        if not os.path.exists(p):
            from gnomic_reduce.inventory import parse_time
            with ProcessPoolExecutor(max_workers=max(1, min(workers, 24)), mp_context=mp.get_context("spawn")) as ex:
                parts = list(ex.map(nvf.read_file, [(cfg["lowgain_data"].format(i), pix["xy"][ok]) for i in range(a, b + 1)]))
            kinds = {(r["coadd"], round(r["dt"], 6)) for r in parts}
            if len(kinds) > 1:
                raise SystemExit(f"{name}, files {a}-{b}: different coadds or timing: {sorted(kinds)}")
            t0 = parse_time(parts[0]["t0"])
            t = np.concatenate([(parse_time(r["t0"]) - t0).total_seconds() + (np.arange(len(r["v"])) + 0.5) * r["dt"] for r in parts])
            with open(p + ".part", "wb") as fh:
                np.savez(fh, v=np.concatenate([r["v"] for r in parts]), t=t, dt=parts[0]["dt"], coadd=parts[0]["coadd"], quad=pix["quad"][ok],
                         lost=sum(r["lost"] for r in parts))
            os.replace(p + ".part", p)
            print(f"{name}: read files {a}-{b}", flush=True)
        z = dict(np.load(p))
        i = (z["t"] >= z["t"][0] + cfg["lowgain_trim_s"]) & (z["t"] <= z["t"][-1] - cfg["lowgain_trim_s"])
        use = outside(cfg, pix["xy"][ok])
        runs.append(dict(v=z["v"][i][:, use], t=z["t"][i], frames=int(z["coadd"]), dt=float(z["dt"]), frame_s=float(z["dt"]) / int(z["coadd"]),
                         quad=z["quad"][use], xy=pix["xy"][ok][use], upper=pix["xy"][ok][use][:, 1] >= g["split_y"], name=f"{name} files {a}-{b}"))
    return runs


def neighbor_noise(r: Dict) -> float:
    """Noise of one frame from the differences of neighboring images.

    Parameters
    ----------
    r : dict
        Run: ``v`` (shape (n, npix), ADU) and ``frames`` (averaged in each image).

    Returns
    -------
    sigma : float
        Quadratic mean of the robust scatter of the differences over sqrt(2), times the root of ``frames``, ADU.
    """
    s = np.concatenate([nvf.robust(np.diff(r["v"][k:k + 51], axis=0)) for k in range(0, len(r["v"]) - 1, 50)])
    return float(np.sqrt(np.mean(s ** 2) / 2 * r["frames"]))


def lowgain(cfg: Dict, out: str, workers: int) -> None:
    """Measure the noise of GeoSnap in low gain against time.

    Parameters
    ----------
    cfg : dict
        As for ``read_lowgain``, and ``lowgain_calib``: file of ``lowgain_calib.py`` with the ``gain`` (e-/ADU) and ``read_noise``
        (e-) of quadrants 1, 2, 5 and 6 and the ``zero`` level of each pixel (ADU). Without it, the ideal is each run's own noise
        between neighboring images.
    out : str
        Output folder; ``noise_vs_time_lowgain.csv`` (without the runs of more than ``aq_most_jumps`` jumps) and
        ``lowgain_runs.csv`` (all runs) are written there.
    workers : int
        Worker processes.
    """
    rows, used, each_run, cal = [], [], [], None
    if cfg.get("lowgain_calib") and os.path.exists(cfg["lowgain_calib"]):
        cal = dict(np.load(cfg["lowgain_calib"]))
        model = {k: {str(q): float(v) for q, v in zip((1, 2, 5, 6), cal[k])} for k in ("gain", "read_noise")}
    print("ideal: " + ("photon and read noise from the measured gains" if cal else "noise between neighboring images"), flush=True)
    for name in cfg["lowgain"]:
        cs, kept = [], []
        for whole in read_lowgain(cfg, out, name, workers):
            n_jumps = jumps(whole["v"])
            if n_jumps > int(cfg["aq_most_jumps"]):
                print(f"left out: {whole['name']}: {n_jumps} jumps", flush=True)
            if cal:
                whole["level"] = whole["v"].mean(0, dtype=np.float64) - cal["zero"][whole["xy"][:, 1], whole["xy"][:, 0]]
                ok = np.isfinite(whole["level"])
                whole = {**whole, "v": whole["v"][:, ok], "xy": whole["xy"][ok], **{k: whole[k][ok] for k in ("quad", "level", "upper")}}
            if "xy" in whole:
                whole = {**whole, **tiles(cfg, whole["xy"][:, 0], whole["xy"][:, 1], whole["quad"], GEOSNAP_SCALE)}
            for r in apertures(cfg, [whole]):
                own_noise, span = neighbor_noise(r), r["t"][-1] - r["t"][0] + r["dt"]
                one = nvf.model_noise(r["level"], r["quad"], model) if cal else own_noise
                c = time_curve(r, one, r["frame_s"], grid(r["dt"], span / 2))
                if not c:
                    continue
                own = combine([(c, one)], r["frame_s"])
                used.append(dict(kind=name, run=r["name"], images=len(r["t"]), seconds=round(float(span), 1), pixels=r["v"].shape[1],
                                 level_adu=round(float(np.median(r["v"])), 1), one_frame_adu=round(one, 3), neighbor_noise_adu=round(own_noise, 3), jumps=n_jumps,
                                 **{f"ratio_{T:g}s": round(v[0], 3) if (v := value(own, T)) else "" for T in (20.0, 60.0, 120.0, 180.0)}))
                print(" ".join(str(q) for q in used[-1].values()), flush=True)
                if n_jumps <= int(cfg["aq_most_jumps"]):
                    cs.append((c, one))
                    kept.append((r["name"], whole["name"], own))
        if not cs:
            continue
        each_run += run_rows(name, kept)
        joint = combine(cs, whole["frame_s"])
        rows += [dict(kind=name, **c) for c in joint]
        for T in (2.0, 10.0, 20.0, 60.0, 120.0, 180.0):
            v = value(joint, T)
            if v:
                j = min(joint, key=lambda c: abs(np.log(c["seconds"] / T)))
                print(f"{name} {T:6.1f} s: {v[0]:.3f} x ideal, clipped {j['ratio_std']:.3f}, all {j['ratio_all']:.3f} ({v[1]} pairs)", flush=True)
    for f, table in (("noise_vs_time_lowgain.csv", rows), ("lowgain_runs.csv", used), ("run_curves_lowgain.csv", each_run)):
        write_rows(os.path.join(out, f), table)
    print(f"written to {out}")


def value(rows: Sequence[Dict], T: float) -> Optional[Tuple[float, int]]:
    """Ratio to ideal at a time, interpolated in the logarithms.

    Parameters
    ----------
    rows : sequence of dict
        From ``combine``.
    T : float
        Time, s.

    Returns
    -------
    value : tuple or None
        Ratio, and the pairs of the nearest block length; None outside the curve.
    """
    s = np.array([float(r["seconds"]) for r in rows])
    if not s[0] * 0.98 <= T <= s[-1] * 1.02:
        return None
    q = np.array([float(r["ratio"]) for r in rows])
    j = int(np.argmin(np.abs(np.log(s / T))))
    return float(np.exp(np.interp(np.log(T), np.log(s), np.log(np.maximum(q, 1e-6))))), int(float(rows[j]["pairs"]))


def drawn(curves: Dict, kind: str, part: str, least_s: float = LONG_FROM_S) -> List[Dict]:
    """Return the rows of a curve that are drawn.

    Parameters
    ----------
    curves : dict
        Curves of ``fixed_sets`` by kind.
    kind, part : str
        Curve and its part, "main" or "long".
    least_s : float, default LONG_FROM_S
        Shortest time of the long part, s.

    Returns
    -------
    rows : list of dict
        Rows with at least ``MIN_PAIRS`` independent pairs; of the long part, only those from ``least_s`` on.
    """
    return [q for q in curves.get(kind, {}).get(part, []) if q["independent"] >= MIN_PAIRS and (part == "main" or q["seconds"] >= least_s)]


def spaced(rows: List[Dict], least: float = 1.05) -> List[Dict]:
    """Drop each row whose block length is within a factor ``least`` of the next one's, so that a line has no small steps."""
    return [q for q, r in zip(rows, rows[1:] + [None]) if r is None or r["seconds"] >= least * q["seconds"]]


def combined_high(curves: Dict) -> List[Dict]:
    """Join the high-gain curves of GeoSnap on sky into one from one frame to 3 minutes.

    Single frames (``geo_single``) are used below the shortest block of the longest streamed run on Merak (``geo_nod``), that run
    up to the first block length at which Procyon has pairs across its pauses (``geo_procyon``), and Procyon's longest runs
    beyond the end of the Merak run. Where both have values, the squared ratios are averaged with a weight that moves from
    Merak to Procyon in proportion to the logarithm of time, so that neither end has a step.

    Parameters
    ----------
    curves : dict
        Curves of ``fixed_sets`` by kind.

    Returns
    -------
    rows : list of dict
        ``seconds``, ``frames``, ``ratio``, ``independent`` and ``procyon`` (weight of Procyon, 0 to 1); empty when a curve is
        missing or the two do not overlap.
    """
    one, m, p = drawn(curves, "geo_single", "main"), drawn(curves, "geo_nod", "long", 0.0), drawn(curves, "geo_procyon", "long", 0.0)
    if not (one and m and p):
        return []
    gap = [i for i in range(1, len(p)) if p[i]["seconds"] > 3 * p[i - 1]["seconds"]]
    p = p[gap[-1]:] if gap else p
    a, b = p[0]["seconds"], m[-1]["seconds"]
    if a >= b:
        return []

    def at(rows: List[Dict], T: float) -> float:
        """Squared ratio of a curve at ``T`` seconds, interpolated in the logarithm of time."""
        return float(np.interp(np.log(T), np.log([q["seconds"] for q in rows]), [q["ratio"] ** 2 for q in rows]))

    out = [dict(q, procyon=0.0) for q in one if q["seconds"] < m[0]["seconds"]] + [dict(q, procyon=0.0) for q in m if q["seconds"] <= a]
    for q in m:
        T = q["seconds"]
        if T > a:
            w = float(np.log(T / a) / np.log(b / a))
            out.append(dict(q, ratio=float(np.sqrt((1 - w) * at(m, T) + w * at(p, T))), procyon=round(w, 3)))
    out += [dict(q, procyon=1.0) for q in p if q["seconds"] > b]
    return [{k: q[k] for k in ("seconds", "frames", "ratio", "independent", "procyon")} for q in out]


def figure(out: str, curves: Dict, info: Dict, trace: Optional[str]) -> None:
    """Draw noise over ideal against time averaged, and the AQUARIUS runs one by one.

    Parameters
    ----------
    out : str
        Output folder; ``noise_vs_time.png`` and ``aquarius_runs.png`` are replaced if there.
    curves, info : dict
        Curves of ``fixed_sets`` by kind, and ``summary.json`` of ``measure``.
    trace : str, optional
        CSV of the AQUARIUS curve of the original figure (``frames``, ``noise``), drawn at 109.8 ms per frame.
    """
    from gnomic_reduce.figures import style
    plt = style()
    fig, ax = plt.subplots(figsize=(7.2, 4.7), constrained_layout=True)
    looks = {
        "geo_single": dict(color="#1F5FC4", ls="none", marker="o", ms=3, zorder=5),
        "geo_nod": dict(color="#1F5FC4", lw=2.2, zorder=6),
        "geo_epseri": dict(color="#1B9E77", lw=1.8, zorder=6),
        "geo_procyon": dict(color="#7570B3", lw=1.8, zorder=6),
        "geo_dark": dict(color="#6B6B6B", lw=1.3, ls="-.", zorder=3),
        "aq_sky": dict(color="black", lw=2.2, zorder=6),
        "aq_long": dict(color="black", lw=1.5, ls="--", zorder=5),
        "aq_2021": dict(color="black", lw=1.2, ls=":", zorder=5),
    }
    top = 1.0
    for k, look in looks.items():
        for part in ("main", "long"):
            r = drawn(curves, k, part)
            if r:
                s, v = (np.array([q[c] for q in r]) for c in ("seconds", "ratio"))
                ax.plot(s, v, **{**look, **({"label": info[k]["label"]} if part == "main" else {"lw": 0.9})})
                top = max(top, float(v.max()))
    if trace and os.path.exists(trace):
        c = np.genfromtxt(trace, delimiter=",", names=True)
        v = c["noise"] / c["noise"][0] * np.sqrt(c["frames"])
        ax.plot(c["frames"] * FRAME_AQ, v, color="#B8860B", lw=1.2, label="AQUARIUS, Traced from the Original Figure", zorder=4)
        top = max(top, float(v.max()))
    ax.axhline(1, color="#8B1A1A", lw=1.5, zorder=2)
    ax.axvline(180, color="red", lw=1.8, zorder=2)
    ax.set(xscale="log", yscale="log", xlim=(0.009, 700), ylim=(0.8, top * 1.5), xlabel="Time Averaged [s]", ylabel="Noise / Ideal")
    ticks = [q for q in (1, 2, 5, 10, 20, 50) if q < top * 1.5]
    ax.set_yticks(ticks, [str(q) for q in ticks])
    ax.set_yticks([], minor=True)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.text(0.011, 1.03, "Ideal", color="#8B1A1A", fontsize=8, va="bottom")
    ax.text(160, 0.84, "Stability Requirement: 3 Minutes", color="#C00000", ha="right", va="bottom", fontsize=8, zorder=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.tick_params(which="both", right=True)
    ax.grid(axis="y", color="#E0E0E0", lw=0.6, zorder=0)
    t = ax.secondary_xaxis("top", functions=(lambda q: q / 0.012, lambda q: q * 0.012))
    t.set_xlabel("Number of GeoSnap Frames (12 ms)")
    ax.legend(loc="upper left", fontsize=7, frameon=True, facecolor="white", edgecolor="none", framealpha=1).set_zorder(2.5)
    fig.savefig(os.path.join(out, "noise_vs_time.png"), dpi=300)
    plt.close(fig)
    p = os.path.join(out, "aquarius_runs.json")
    if os.path.exists(p):
        with open(p) as fh:
            each = [e for e in json.load(fh) if e["rows"]]
        if each:
            fig, ax = plt.subplots(figsize=(7.2, 4.7), constrained_layout=True)
            cm = plt.get_cmap("viridis")
            for i, e in enumerate(each):
                ax.plot([r["seconds"] for r in e["rows"]], [r["ratio"] for r in e["rows"]], color=cm(0.9 * i / max(1, len(each) - 1)), lw=1,
                        ls=("-", "--", ":")[i % 3], label=e["name"].split(":")[0] + e["name"].split(" to ")[0][-12:-5])
            ax.set(title="AQUARIUS, Run by Run", xscale="log", yscale="log", xlabel="Time Averaged [s]", ylabel="Noise / Ideal")
            ax.tick_params(which="both", top=True, right=True)
            fig.legend(loc="outside right upper", fontsize=5)
            fig.savefig(os.path.join(out, "aquarius_runs.png"), dpi=200)
            plt.close(fig)


def end_at(seconds: np.ndarray, frames: np.ndarray, ratio: np.ndarray, end_s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """End a curve of noise over ideal exactly at a given time.

    Parameters
    ----------
    seconds : ndarray, shape (m,)
        Time averaged, increasing, in s.
    frames : ndarray, shape (m,)
        Frames averaged.
    ratio : ndarray, shape (m,)
        Noise over ideal.
    end_s : float
        Time at which the curve ends, in s. The last point is interpolated linearly in the logarithms of time, frames and
        ratio; a curve that stops earlier is returned as it is.

    Returns
    -------
    seconds, frames, ratio : ndarray, shape (k,)
        The points before ``end_s`` and the one at ``end_s``.
    """
    if seconds[-1] < end_s * (1 - 1e-9):
        return seconds, frames, ratio
    k = seconds < end_s * (1 - 1e-9)
    f, v = (float(np.exp(np.interp(np.log(end_s), np.log(seconds), np.log(q)))) for q in (frames, ratio))
    return np.append(seconds[k], end_s), np.append(frames[k], f), np.append(ratio[k], v)


def two_panels(out: str, samples: str, curves: Dict, mask_drawn: float = 10, simple: bool = False,
               filtered: Optional[Dict] = None, by_time: bool = False, own_scale: bool = False) -> None:
    """Draw noise in DN against frames averaged above noise over ideal against time averaged.

    Parameters
    ----------
    out : str
        Output folder; ``noise_two_panels.png``, or ``noise_two_panels_simple.png``, is replaced if there.
    samples : str
        Folder of ``noise_vs_frames.py``: ``summary.json`` gives the ideal noise of one GeoSnap frame on Merak, and
        ``aquarius_trace.csv`` and ``geosnap_expected_trace.csv``, where present, the curves of the original figure.
    curves : dict
        Curves of ``fixed_sets`` by kind, with ``geo_nod_masked`` (Merak without its worst pixels) and ``low_200`` and
        ``low_100`` (low gain) where those were measured.
    mask_drawn : float, default 10
        Percentage of pixels left out of ``geo_nod_masked``, for the legend.
    filtered : dict, optional
        For the simplified figure: spatially filtered curves (``tile_arcsec``) of the same runs, drawn dashed.
    simple : bool, default False
        Whether to draw only the ideal, the sqrt(N) scaling, the MIRAC curve, the six long AQUARIUS runs, GeoSnap in high gain
        (``combined_high``) and its longest run in low gain (Merak). Every
        curve then ends at ``SIMPLE_TO_S``, where its ratio is printed (not for the ideal and the sqrt(N) scaling), and the
        ratio axis is logarithmic instead of linear.

    by_time : bool, default False
        For the simplified figure, a test: whether the upper panel is against time averaged too, drawn as
        ``noise_two_panels_simple_time.png``. Every curve is then its ratio times the ideal noise of high gain at the same time, so
        that all share one ideal line; detectors with longer frames start at longer times.
    own_scale : bool, default False
        With ``by_time``, a second test, drawn as ``noise_two_panels_simple_own.png``: whether to divide each curve by its own lowest
        ratio, which puts its white noise at 1 whatever the calibration of its ideal. One line, the sqrt(N) scaling of that noise,
        then replaces the ideal and the scaling of one frame. Errors of the ideals no longer show.

    Notes
    -----
    Every curve is in both panels. The MIRAC curve is put at 100 ms per frame
    (Ertel et al. 2022, Proc. SPIE 12183, 1218302, Figure 5). In the upper panel every curve is scaled to Merak's ideal
    noise of one GeoSnap frame, as in the original figure.
    Every line keeps the same runs over its whole length; thin lines are the runs of a kind that reach 3 minutes.
    Points with fewer than ``MIN_PAIRS`` independent pairs are not drawn. A dotted line bridges lengths without a value.
    """
    from gnomic_reduce.figures import style
    plt = style()
    with open(os.path.join(samples, "summary.json")) as fh:
        ref = json.load(fh)["nod"]["model_single_frame_adu"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 8.6 if simple else 9.0), constrained_layout=True)
    blue, ideal = "#1F5FC4", "#8B1A1A"
    looks = {
        "geo_single": ("High Gain, Single Frames (Procyon)", dict(color=blue, ls="none", marker="o", ms=2.6, zorder=5)),
        "geo_nod": ("GeoSnap High Gain (Merak)", dict(color=blue, lw=2.2, zorder=6)),
        "geo_nod_masked": (f"Same, Worst {mask_drawn:g}% of Pixels Masked", dict(color="#00A6D6", lw=1.6, ls=(0, (3, 1.2)), zorder=7)),
        "geo_epseri": ("GeoSnap High Gain (Eps Eri)", dict(color="#1B9E77", lw=1.6, zorder=6)),
        "geo_procyon": ("GeoSnap High Gain (Procyon)", dict(color="#7570B3", lw=1.6, zorder=6)),
        "geo_dark": ("GeoSnap High Gain, Dark", dict(color="#6B6B6B", lw=1.2, ls="-.", zorder=3)),
        "low_200": ("GeoSnap Low Gain, 200 ms (Merak)", dict(color="#D6247F", lw=2.4, zorder=8)),
        "low_100": ("GeoSnap Low Gain, 100 ms (Merak)", dict(color="#D6247F", lw=1.4, ls=(0, (5, 1.5)), zorder=8)),
        "aq_sky": ("AQUARIUS (Merak)", dict(color="black", lw=2.2, zorder=6)),
        "aq_long": ("AQUARIUS (Six Other Runs)", dict(color="black", lw=1.4, ls="--", zorder=5)),
        "aq_2021": ("AQUARIUS (Test of 2021)", dict(color="black", lw=1.3, ls=":", zorder=5)),
    }
    if simple:
        curves = {**curves, "high": {"main": combined_high(curves), "long": []}}
        filtered = {**filtered, "high": {"main": combined_high(filtered), "long": []}} if filtered else {}
        looks = {
            "aq_long": ("AQUARIUS (Six Runs, 2023)", dict(color="black", lw=2.0, zorder=6)),
            "high": ("GeoSnap High Gain (Merak, Procyon)", dict(color=blue, lw=2.0, zorder=7)),
            "low_200": ("GeoSnap Low Gain (Merak)", dict(color="#D6247F", lw=2.0, zorder=8)),
        }
    ends = []                                     # curve, kind, last time, last ratio, color

    def ended(rows: List[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Thin a curve (``spaced``) and end it at ``SIMPLE_TO_S`` (``end_at``).

        Parameters
        ----------
        rows : list of dict
            Points of one curve with ``seconds``, ``frames`` and ``ratio``.

        Returns
        -------
        seconds, frames, ratio : ndarray, shape (k,)
            The curve as drawn.
        """
        t, f, v = end_at(*(np.array([q[c] for q in rows], float) for c in ("seconds", "frames", "ratio")), SIMPLE_TO_S)
        keep = {q["seconds"] for q in spaced([q for q in rows if q["seconds"] <= SIMPLE_TO_S])}
        k = np.array([q in keep for q in t])
        k[-1] = True
        return t[k], f[k], v[k] / (v[k].min() if own_scale else 1.0)

    by_time = simple and by_time
    own_scale = by_time and own_scale
    if own_scale:                                 # keep high gain at its measured DN
        ref *= min((q["ratio"] for q in curves["high"]["main"] if q["seconds"] <= SIMPLE_TO_S), default=1.0)

    def upper(t, f, v):
        """Upper-panel coordinates of times ``t`` (s), frames ``f`` and ratios ``v``: time or frames, and noise in high-gain DN."""
        return (t, v * ref * np.sqrt(0.012 / t)) if by_time else (f, v * ref / np.sqrt(f))

    n = np.array([1.0, SIMPLE_TO_S / 0.012 if simple else 3e4])
    whole = (0.001, SIMPLE_TO_S if simple else 1e4)       # extent of the lines of constant ratio, s
    a.plot(*upper(n * 0.012, n, 1.0), color=ideal, lw=1.6, label="sqrt(N) Scaling of Short-Time Noise" if own_scale else "Poisson + Read Noise (Ideal)", zorder=4)
    b.plot(whole, (1, 1), color=ideal, lw=1.6, zorder=2)
    one = curves["geo_single"]["main"][0]["ratio"] * ref
    if not own_scale:
        a.plot(*upper(n * 0.012, n, one / ref), color="#9B30C8", lw=1.1, ls=(0, (4, 3)), label="sqrt(N) Scaling of One Frame", zorder=5)
    if not own_scale:
        b.plot(whole, (one / ref,) * 2, color="#9B30C8", lw=1.1, ls=(0, (4, 3)), zorder=3)
    high = 1.0
    for k, (label, look) in looks.items():
        for part in ("main", "long"):
            r = drawn(curves, k, part, *((0.0,) if simple else ()))
            if not r or simple and part == "main" and curves[k]["long"]:
                continue
            t, f, v = (np.array([q[c] for q in r]) for c in ("seconds", "frames", "ratio"))
            if simple:
                t, f, v = ended(r)
                ends.append((k, "total", t[-1], v[-1], look["color"]))
            thin = {} if part == "main" or simple else {"lw": 1.0, "zorder": look["zorder"] - 0.5}
            both = ((b, t, v, label if part == "main" or simple else None), (a, *upper(t, f, v), None))
            for ax, u, w, name in both:
                cut = np.flatnonzero(t[1:] > 3 * t[:-1]) + 1
                ax.plot(np.insert(u, cut, np.nan), np.insert(w, cut, np.nan), label=name, **{**look, **thin})
                for i in cut:                         # no blocks of these lengths (pauses between files)
                    ax.plot(u[i - 1:i + 1], w[i - 1:i + 1], **{**look, **thin, "ls": ":", "lw": 1.2})
            high = max(high, float(v.max()))
        if simple and k in filtered:
            t, f, v = ended(drawn(filtered, k, "long" if filtered[k]["long"] else "main", 0.0))
            ends.append((k, "filtered", t[-1], v[-1], look["color"]))
            dash = {**look, "ls": (0, (4, 1.6)), "lw": 1.6}
            b.plot(t, v, **dash)
            a.plot(*upper(t, f, v), **dash)
    if simple and filtered:
        b.plot([], [], color="black", ls=(0, (4, 1.6)), lw=1.6, label="Dashed: Spatially Filtered")
    if not simple:
        b.plot([], [], color="black", lw=1.0, label="Thin: Longest Runs Alone")
    for name, label, look, frame_s in (("aquarius_trace.csv", "AQUARIUS, Original Figure", dict(color="#B8860B", lw=1.3), FRAME_AQ),
                                       ("geosnap_expected_trace.csv", "GeoSnap (MIRAC), Original Figure", dict(color="#E07B39", lw=1.5), 0.1)):
        p = os.path.join(samples, name)
        if simple:
            if name.startswith("aquarius"):
                continue
            label, look = "GeoSnap (MIRAC, Lab)", {**look, "lw": 2.0}
        if os.path.exists(p):
            c = np.genfromtxt(p, delimiter=",", names=True)
            f, v = c["frames"], c["noise"] / c["noise"][0] * np.sqrt(c["frames"])
            t = f * frame_s
            if simple:
                t, f, v = end_at(t, f, v / (v.min() if own_scale else 1.0), SIMPLE_TO_S)
                ends.append(("mirac", "total", t[-1], v[-1], "#A8501A"))      # darker than its line, to be readable
            a.plot(*upper(t, f, v), label=label, zorder=4, **look)
            b.plot(t, v, zorder=4, **look)
            high = max(high, float(v.max())) if simple else high
    a.set(title="Total Noise Against Frames", xscale="log", yscale="log", xlim=(0.7, 4.5e4), ylim=(0.13, ref * 1.8),
          xlabel="Number of Frames Averaged", ylabel="Total Noise [DN]")
    marks = [(180 / FRAME_AQ, "3 min, AQUARIUS"), (180 / 0.012, "3 min, High Gain")]
    if curves.get("low_200"):
        marks.append((180 / 0.2, "3 min, Low Gain"))
    dashed = (0, (5, 3)) if simple else "-"
    if by_time:
        a.set(title="Total Noise Against Time", xlim=(0.008, 700), xlabel="Time Averaged [s]", ylabel="Total Noise [High-Gain DN]")
        marks = [(180, "3 min")]
    for x, text in marks:
        a.axvline(x, color="red", lw=1.5, ls=dashed, zorder=2)
        a.text(x * 0.88, ref * 1.55, text, color="#C00000", rotation=90, ha="right", va="top", fontsize=7)
    b.set(title="Noise Relative to Ideal Against Time", xscale="log", xlim=(0.008, 700), ylim=(0, high * 1.08),
          xlabel="Time Averaged [s]", ylabel="Noise / Ideal")
    if own_scale:
        b.set(title="Noise Relative to Short-Time Noise Against Time", ylabel="Noise / Short-Time Noise")
    b.axvline(180, color="red", lw=1.5, ls=dashed, zorder=2)
    b.text(180 * 0.86, 10 if simple else high * 1.04, "3 min", color="#C00000", rotation=90, ha="right", va="top", fontsize=7)
    b.set_yticks(range(0, int(high * 1.08) + 1, 2))
    if simple:
        b.set(yscale="log", ylim=(0.9, 11))
        b.set_yticks([1, 2, 3, 5, 10])
        at = {}                                   # heights of the printed values, at least a line of text apart
        for v_end in sorted(q[3] for q in ends):
            low = max(at.values(), default=0.0)
            if v_end < 1.08 * low:                # move the last two apart by the same factor
                shift = np.sqrt(1.08 * low / v_end)
                last = max(at)
                at[last], v_new = at[last] / shift, v_end * shift
            else:
                v_new = v_end
            at[v_end] = v_new
        for k, kind, t_end, v_end, color in ends:
            print(f"at {t_end:g} s: {k} ({kind}) {v_end:.3f} times ideal")
            if t_end == SIMPLE_TO_S:
                b.text(SIMPLE_TO_S * 1.08, at[v_end], f"{v_end:.1f}", color=color, ha="left", va="center", fontsize=7)
        b.yaxis.set_major_formatter("{x:g}")
        b.yaxis.set_minor_formatter(plt.NullFormatter())
    b.minorticks_on()
    b.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    a.set_yticks([1, 10], ["1", "10"])
    if by_time:
        a.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    else:
        a.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
    for ax, letter in ((a, "a"), (b, "b")):
        ax.tick_params(which="both", top=True, right=True)
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.text(-0.075, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
    h, t = [sum(q, []) for q in zip(*(ax.get_legend_handles_labels() for ax in (a, b)))]
    fig.legend(h, t, loc="outside lower center", ncols=3, fontsize=7)
    fig.savefig(os.path.join(out, "noise_two_panels_simple_own.png" if own_scale else "noise_two_panels_simple_time.png" if by_time else "noise_two_panels_simple.png" if simple else "noise_two_panels.png"), dpi=300)
    plt.close(fig)


def main(argv: Sequence[str]) -> int:
    """Run the search, the measurement or the plot.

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
    ap.add_argument("what", choices=("find", "measure", "aquarius", "masked", "lowgain", "plot", "all"))
    ap.add_argument("--workers", type=int, default=8, help="worker processes, at most 24")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--config", help="JSON file whose entries replace those of CONFIG")
    a = ap.parse_args(argv)
    cfg = dict(CONFIG)
    if a.config:
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    out = a.out or cfg["out"]
    os.makedirs(out, exist_ok=True)
    if a.what in ("find", "all"):
        find(cfg, out, a.workers)
        if a.what == "find":
            return 0
    if a.what == "masked":
        masked(cfg, out)
        return 0
    if a.what == "lowgain":
        lowgain(cfg, out, a.workers)
        return 0
    if a.what == "plot":
        with open(os.path.join(out, "summary.json")) as fh:
            info = json.load(fh)
    else:
        info = measure(cfg, out, a.workers, geosnap=a.what != "aquarius")[1]
    by_kind: Dict[str, List[Dict]] = {}
    for f in ("run_curves.csv", "run_curves_masked.csv", "run_curves_lowgain.csv"):
        if os.path.exists(os.path.join(out, f)):
            with open(os.path.join(out, f), newline="") as fh:
                for r in csv.DictReader(fh):
                    by_kind.setdefault(r["kind"], []).append(r)
    curves = {k: fixed_sets(r) for k, r in by_kind.items()}
    write_rows(os.path.join(out, "noise_vs_time_fixed.csv"), [dict(kind=k, part=n, **q) for k, c in curves.items() for n, r in c.items() for q in r])
    figure(out, curves, info, os.path.join(cfg["geosnap_samples"], "aquarius_trace.csv"))
    if curves.get("geo_single"):
        two_panels(out, cfg["geosnap_samples"], curves, cfg["mask_drawn"])
        near = cfg.get("filtered", os.path.join(out, "spatially_filtered"))
        kept: Dict[str, List[Dict]] = {}
        plain = {(k, q["run"]) for k, r in by_kind.items() for q in r}
        for f in ("run_curves.csv", "run_curves_lowgain.csv"):
            if os.path.exists(os.path.join(near, f)):
                with open(os.path.join(near, f), newline="") as fh:
                    for r in csv.DictReader(fh):          # the same runs as without the filter
                        if (r["kind"], r["run"]) in plain:
                            kept.setdefault(r["kind"], []).append(r)
        dashed = {k: fixed_sets(r) for k, r in kept.items()}
        two_panels(out, cfg["geosnap_samples"], curves, simple=True, filtered=dashed)
        two_panels(out, cfg["geosnap_samples"], curves, simple=True, filtered=dashed, by_time=True)
        two_panels(out, cfg["geosnap_samples"], curves, simple=True, filtered=dashed, by_time=True, own_scale=True)
        if dashed:
            dashed["high_combined"] = {"main": combined_high(dashed), "long": []}
            write_rows(os.path.join(out, "noise_vs_time_filtered.csv"),
                       [dict(kind=k, part=n, **{c: q[c] for c in ("seconds", "frames", "ratio", "independent")}) for k, c in dashed.items() for n, r in c.items() for q in r])
        high = combined_high(curves)
        if high:
            write_rows(os.path.join(out, "noise_vs_time_high_combined.csv"), high)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
