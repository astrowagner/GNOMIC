"""Fake companions added to every coadd of a reduction, to measure what a background method keeps.

``build`` writes a copy of a finished run's coadd stack with point sources added near each
aperture's star in every coadd. Each source is the base run's clean median PSF of that aperture
(peak 1), cut to a box of half size ``half`` with its edge level removed and tapered to zero,
scaled to ``contrast`` x the aperture's median star peak in ADU (from the base run's background-
subtracted cuts), and placed with ``scipy.ndimage.shift`` at the star's position in that coadd
plus the offset

    dx = -sep sin(theta), dy = sep cos(theta), theta = pa - angle,

where ``angle`` is the coadd's parallactic angle (deg) from the base run, so the sources stay
fixed on the sky as the field rotates (``pa`` is the position angle at parallactic angle 0,
measured from detector +Y toward -X). The reduction is then run again on the copy
(``pipeline.seed_from_base``) and the products compared with the base run's.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np

_G: Dict = {}


def psf_stamp(psf: np.ndarray, half: int = 60, taper: int = 15) -> np.ndarray:
    """A PSF box for injection: centered, edge level removed, tapered to zero.

    Parameters
    ----------
    psf : ndarray, shape (ny, nx)
        Median PSF with its peak at the center pixel (ny // 2, nx // 2) and peak value 1.
    half : int, default 60
        Half size of the box, px.
    taper : int, default 15
        Width of the cosine taper at the box edge, px.

    Returns
    -------
    stamp : ndarray of float64, shape (2 half + 1, 2 half + 1)
        The PSF minus the median of its outermost ring, times a window that is 1 inside
        ``half - taper`` and falls to 0 at ``half``, renormalized to peak 1.
    """
    cy, cx = psf.shape[0] // 2, psf.shape[1] // 2
    box = np.array(psf[cy - half:cy + half + 1, cx - half:cx + half + 1], dtype=np.float64)
    box = np.nan_to_num(box, nan=0.0)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    r = np.hypot(xx, yy)
    box -= np.median(box[(r >= half - 2) & (r <= half)])
    w = np.clip((half - r) / taper, 0.0, 1.0)
    box *= 0.5 - 0.5 * np.cos(np.pi * w)
    return box / box[half, half]


def offsets(sources: Sequence[Sequence[float]], angle: float) -> List[Tuple[float, float, float]]:
    """Detector offsets of the sources at one parallactic angle.

    Parameters
    ----------
    sources : sequence of (sep, pa, contrast)
        Separation (px), position angle at parallactic angle 0 (deg, from +Y toward -X) and
        contrast to the star's peak.
    angle : float
        Parallactic angle of the coadd, deg.

    Returns
    -------
    offs : list of (dx, dy, contrast)
        Offsets from the star, px.
    """
    out = []
    for sep, pa, c in sources:
        th = np.deg2rad(float(pa) - float(angle))
        out.append((-float(sep) * np.sin(th), float(sep) * np.cos(th), float(c)))
    return out


def _init(src: str, dst: str, shape, stamps, peaks, stars, angles, sources):
    """Worker setup: open the stacks and keep the stamps and tables (module ``_G``)."""
    _G.update(src=np.memmap(src, np.float32, "r", shape=tuple(shape)),
              dst=np.memmap(dst, np.float32, "r+", shape=tuple(shape)),
              stamps=stamps, peaks=peaks, stars=stars, angles=angles, sources=sources)


def _do(js: Sequence[int]) -> int:
    """Copy and inject a chunk of coadds (worker); returns the number written."""
    from scipy.ndimage import shift
    src, dst = _G["src"], _G["dst"]
    ny, nx = src.shape[1:]
    for j in js:
        img = np.array(src[j], dtype=np.float64)
        for k, st in enumerate(_G["stars"][j]):
            if k >= len(_G["stamps"]):
                break
            stamp = _G["stamps"][k]
            h = stamp.shape[0] // 2
            for dx, dy, c in offsets(_G["sources"], _G["angles"][j]):
                x, y = st[0] + dx, st[1] + dy
                ix, iy = int(np.floor(x)), int(np.floor(y))
                sub = shift(stamp, (y - iy, x - ix), order=3, mode="constant", cval=0.0)
                ya, yb, xa, xb = iy - h, iy + h + 1, ix - h, ix + h + 1
                ca, cb, da, db = max(0, -ya), stamp.shape[0] - max(0, yb - ny), max(0, -xa), stamp.shape[1] - max(0, xb - nx)
                if ca >= cb or da >= db:
                    continue
                img[max(ya, 0):min(yb, ny), max(xa, 0):min(xb, nx)] += c * _G["peaks"][k] * sub[ca:cb, da:db]
        dst[j] = img.astype(np.float32)
    dst.flush()
    return len(js)


def build(base: str, out_work: str, dataset: str, sides: Sequence[str], sources: Sequence[Sequence[float]],
          workers: int = 1, log=print) -> Dict:
    """Write an injected copy of a finished run's coadd stack.

    Parameters
    ----------
    base : str
        Output folder of the finished run (it must hold its median PSFs, ``work/coadds.f32``,
        ``work/cut_<side>.f32`` and the coadd, stars and angles states).
    out_work : str
        Work folder of the new run; ``coadds.f32`` is written there (it must not exist).
    dataset : str
        Dataset name (the PSF files' prefix).
    sides : sequence of str
        Aperture names, in star order (e.g. SX, DX).
    sources : sequence of (sep, pa, contrast)
        Fake companions (``offsets``).
    workers : int, default 1
        Processes.
    log : callable, default print
        Progress output.

    Returns
    -------
    info : dict
        ``sources``, ``peaks_adu`` (median star peak per aperture, ADU) and ``stamp_half``;
        also written to ``<out_work>/inject.json``.
    """
    bw = os.path.join(base, "work")
    rows = json.load(open(os.path.join(bw, "state_coadd.json")))
    ss = json.load(open(os.path.join(bw, "state_stars.json")))
    ang = json.load(open(os.path.join(bw, "state_angles.json")))["angles"]
    n = len(rows)
    first = json.load(open(os.path.join(bw, "state_inventory.json")))[0]
    shape = (n, 2048, 2048) if first["full"] else (n, first["ny"], first["nx"])
    from astropy.io import fits
    stamps, peaks = [], []
    for k, side in enumerate(sides):
        psf = fits.getdata(os.path.join(base, f"{dataset}_{side}_cube1_align_cen_clean_median_PSF.fits"))
        stamps.append(psf_stamp(np.asarray(psf, dtype=np.float64)))
        cp = os.path.join(bw, f"cut_{side}.f32")
        r2 = int(round(np.sqrt(os.path.getsize(cp) / 4 / n)))
        cut = np.memmap(cp, np.float32, "r", shape=(n, r2, r2))
        good = [j for j in range(n) if ss["why"][j][k] == "ok"]
        c = r2 // 2
        pk = [float(np.nanmax(cut[j, c - 3:c + 4, c - 3:c + 4])) for j in good[::max(1, len(good) // 200)]]
        peaks.append(float(np.nanmedian(pk)))
    angles = [float(a[0]) for a in ang]
    dst = os.path.join(out_work, "coadds.f32")
    if os.path.exists(dst):
        raise FileExistsError(dst)
    np.memmap(dst, np.float32, "w+", shape=shape).flush()
    chunks = [list(range(a, min(a + 8, n))) for a in range(0, n, 8)]
    args = (os.path.join(bw, "coadds.f32"), dst, shape, stamps, peaks, ss["stars"], angles, [list(s) for s in sources])
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=args) as ex:
        for k, m in enumerate(ex.map(_do, chunks), 1):
            done += m
            if k % 25 == 0 or done == n:
                log(f"  inject: {done}/{n} coadds")
    info = {"sources": [list(s) for s in sources], "peaks_adu": dict(zip(sides, peaks)),
            "stamp_half": int(stamps[0].shape[0] // 2), "base": base}
    with open(os.path.join(out_work, "inject.json"), "x") as fh:
        json.dump(info, fh, indent=1)
    log(f"inject: {len(sources)} sources per aperture; star peaks (ADU) {info['peaks_adu']}")
    return info
