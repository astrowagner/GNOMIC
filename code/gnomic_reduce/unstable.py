"""Unstable detector areas: where the background-subtracted signal varies at the scale of the PSF.

Scratches, defect clusters and the rows next to the crossed field stops change with time, so the other nod does not cancel
them, and the bad-pixel mask holds only their worst pixels. Each keeps its place on the detector, so in a derotated image
it makes arcs of star-sized spots.

The map: coadds of opposite nods, 20 to 240 s apart (nearest to 90 s), are subtracted in pairs. In each difference the star
images, the bad pixels, the unlit field and the crossed field stops are masked, the median and a Gaussian blur (sigma
30 px) are taken off, and the rest is smoothed to about the PSF (sigma 7 px), all by normalized convolution. Within ``unstable_star_r`` of
either nod's star the halo hides the detector, and nothing is flagged. With
``sky_flat`` the coadds are leveled as in the background step (``skyflat``), and with ``unstable_norm`` each difference is divided by its own
robust scatter, so that the few pairs taken through clouds do not set the map. The rms over
the pairs divided by its median over the field is the map; areas above ``unstable_ratio``, grown by ``unstable_grow``
pixels, and the strip within ``unstable_edge`` pixels of the unlit detector are set to NaN in the cuts when the products are made (``mask_cuts``).
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from .background import level_rows, lobe_rows
from .skyflat import SLOPE, open_stack

STEP = 2          # the map is kept at every STEP-th pixel
BIG, SMALL = 30.0, 7.0
MIN_PAIRS = 12    # the rms of 12 differences is good to 20%


def choose_pairs(t_s: np.ndarray, stars: Sequence[List], why: Sequence[List[str]], n_pairs: int, min_sep: float) -> List[Tuple[int, int]]:
    """Pair coadds of opposite nods.

    Parameters
    ----------
    t_s : ndarray, shape (n,)
        Mid-time of every coadd, seconds.
    stars : sequence of list
        Star images of every coadd.
    why : sequence of list of str
        ``stars.aperture_good``'s verdicts; both apertures must be "ok".
    n_pairs : int
        Pairs wanted, evenly spread over the usable coadds.
    min_sep : float
        Least distance of each aperture's two star images, pixels.

    Returns
    -------
    pairs : list of (int, int)
        Coadd indices; the second is 20 to 240 s from the first, as near to 90 s as there is.
    """
    ok = np.array([i for i in range(len(t_s)) if all(w == "ok" for w in why[i])], int)
    if ok.size < 2:
        return []
    pos = np.array([[s[:2] for s in stars[i]] for i in ok], float)
    pairs = []
    for a in np.unique(np.linspace(0, ok.size - 1, min(n_pairs, ok.size)).astype(int)):
        dt = np.abs(t_s[ok] - t_s[ok[a]])
        far = np.hypot(*(pos - pos[a]).transpose(2, 0, 1)).min(axis=1) > min_sep
        q = np.nonzero(far & (dt > 20) & (dt < 240))[0]
        if q.size:
            pairs.append((int(ok[a]), int(ok[q[np.argmin(np.abs(dt[q] - 90))]])))
    return pairs


def _pair_block(args) -> Tuple[np.ndarray, np.ndarray]:
    """Sum the squared smoothed differences of some pairs (worker).

    Parameters
    ----------
    args : tuple
        ``(stack_path, shape, masked_path, pairs, stars, rad, quads_path, st, flat_dir)``: coadd memmap and shape, the boolean map of pixels never
        used, the pairs, the star images of the coadds in them, the star mask's radius, pixels, the quadrant map with which each
        aperture's rows are leveled as in the coadds (``background.level_rows``), or "", the settings, and the folder of the
        sky flat (``skyflat.open_stack``), or "".

    Returns
    -------
    ss : ndarray of float64
        Sum of squares at every ``STEP``-th pixel.
    nn : ndarray of int32
        Pairs that measured it.
    """
    stack_path, shape, masked_path, pairs, stars, rad, quads_path, st, flat_dir = args
    quads = np.load(quads_path) if quads_path else None
    mm = open_stack(stack_path, shape, flat_dir)
    base = np.load(masked_path)
    yy, xx = np.mgrid[:shape[1], :shape[2]]
    ss, nn = None, None
    for i, j in pairs:
        near = np.zeros(base.shape, bool)
        for q in (i, j):
            for s in stars[q]:
                if s[2] > 0:
                    near |= (xx - s[0]) ** 2 + (yy - s[1]) ** 2 < rad * rad
        m = base | near
        d = mm[i].astype(np.float32) - mm[j]
        if quads is not None:
            raw, d = d, np.full(d.shape, np.nan, np.float32)
            raw[base] = np.nan
            for s in stars[i]:
                use = lobe_rows(shape[1], s[1], st)[:, None] & ~base
                d = np.where(use, level_rows(raw.copy(), near, quads, use, st), d)
            m = m | ~np.isfinite(d)
        g = (~m).astype(np.float32)
        d = np.where(m, 0, d - np.median(d[~m]))
        d = (d - ndimage.gaussian_filter(d, BIG) / np.maximum(ndimage.gaussian_filter(g, BIG), 0.05)) * g
        w = ndimage.gaussian_filter(g, SMALL)
        v = np.where((w > 0.15) & ~near, ndimage.gaussian_filter(d, SMALL) / np.maximum(w, 0.15), np.nan)[::STEP, ::STEP]
        ok = np.isfinite(v)
        if st.get("unstable_norm"):
            v = v / max(1.4826 * float(np.median(np.abs(v[ok]))), 1e-9)
        if ss is None:
            ss, nn = np.zeros(v.shape), np.zeros(v.shape, np.int32)
        ss += np.where(ok, v, 0).astype(float) ** 2
        nn += ok
    return ss, nn


def build(stack_path: str, shape: Sequence[int], t_s: np.ndarray, stars: Sequence[List], why: Sequence[List[str]],
          bad: Optional[np.ndarray], lit: Optional[np.ndarray], st: Dict, work: str, log=print) -> str:
    """Make the map of unstable areas from a run's coadds.

    Parameters
    ----------
    stack_path : str
        Coadd memmap, float32.
    shape : sequence of int
        Its shape (n, ny, nx).
    t_s : ndarray, shape (n,)
        Mid-time of every coadd, seconds.
    stars : sequence of list
        Star images of every coadd.
    why : sequence of list of str
        ``stars.aperture_good``'s verdicts.
    bad : ndarray of bool, shape (ny, nx), or None
        Bad pixels.
    lit : ndarray of bool, shape (ny, nx), or None
        Lit field (``background.lit_field``).
    st : dict
        Settings ``unstable_ratio``, ``unstable_grow``, ``unstable_edge``, ``unstable_pairs``, ``unstable_star_r``,
        ``unstable_norm``, ``sky_flat``, ``cut_field_margin``, ``bg_exclude_y``, ``destripe_axes`` (with "y" the differences are leveled as the coadds are)
        and ``workers``.
    work : str
        Work folder.
    log : callable, default print
        Progress output.

    Returns
    -------
    path : str
        ``<work>/unstable.npy``, a boolean map of shape (ny, nx), True where unstable. ``unstable_ratio.npy`` beside it
        holds the rms over its median, float32, at every ``STEP``-th pixel; NaN where fewer than ``MIN_PAIRS`` pairs measured it.

    Raises
    ------
    RuntimeError
        With fewer than ``MIN_PAIRS`` pairs of coadds.
    """
    ny, nx = int(shape[1]), int(shape[2])
    masked = np.zeros((ny, nx), bool)
    if bad is not None:
        masked |= bad
    if lit is not None:
        masked |= ~lit
    if st.get("bg_exclude_y"):
        lo, hi = st["bg_exclude_y"]
        masked[max(int(lo), 0):max(int(hi), 0)] = True
    rad = float(st["unstable_star_r"])
    pairs = choose_pairs(np.asarray(t_s, float), stars, why, int(st["unstable_pairs"]), 2 * rad)
    if len(pairs) < MIN_PAIRS:
        raise RuntimeError(f"unstable areas: only {len(pairs)} pairs of opposite nods; set unstable_ratio to null")
    mpath = os.path.join(work, "unstable_input.npy")
    np.save(mpath, masked)
    qpath = os.path.join(work, "quads.npy")
    qpath = qpath if "y" in (st.get("destripe_axes") or "") and os.path.exists(qpath) else ""
    flat = work if st.get("sky_flat") and os.path.exists(os.path.join(work, SLOPE)) else ""
    nw = max(1, min(int(st["workers"]), len(pairs) // 4))
    blocks = [pairs[k::nw] for k in range(nw)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
        res = list(ex.map(_pair_block, [(stack_path, tuple(shape), mpath, b, {q: stars[q] for p in b for q in p}, rad, qpath, st, flat)
                                        for b in blocks]))
    ss, nn = sum(r[0] for r in res), sum(r[1] for r in res)
    ok = nn >= MIN_PAIRS
    rms = np.where(ok, np.sqrt(ss / np.maximum(nn, 1)), np.nan)
    ratio = (rms / np.nanmedian(rms)).astype(np.float32)
    np.save(os.path.join(work, "unstable_ratio.npy"), ratio)
    hot = np.kron(np.nan_to_num(ratio) > float(st["unstable_ratio"]), np.ones((STEP, STEP), bool))[:ny, :nx]
    grow = float(st["unstable_grow"])
    if hot.any() and grow > 0:
        hot = ndimage.distance_transform_edt(~hot) <= grow
    edge = float(st.get("unstable_edge") or 0.0) - float(st.get("cut_field_margin") or 0.0)
    if lit is not None and edge > 0:
        rim = ndimage.distance_transform_edt(ndimage.binary_closing(np.pad(lit, 20), iterations=15)[20:-20, 20:-20]) <= edge
        hot |= rim & lit
    path = os.path.join(work, "unstable.npy")
    np.save(path, hot)
    field = lit if lit is not None else ~masked
    log(f"unstable areas: {len(pairs)} pairs of opposite nods; {100 * hot[field].mean():.1f}% of the lit field is above "
        f"{st['unstable_ratio']} times the typical rms at the PSF's scale, grown by {grow:g} px, or at the field's edge")
    return path


def add_boxes(path: str, boxes: Sequence[Sequence[int]], shape: Sequence[int], work: str, log=print) -> str:
    """Add rectangular detector regions to the map of unstable areas.

    Parameters
    ----------
    path : str
        Map of ``build``; "" starts from an empty one.
    boxes : sequence of (int, int, int, int)
        Regions (x0, x1, y0, y1), frame pixels, ends excluded.
    shape : sequence of int
        Shape of the coadd stack (n, ny, nx).
    work : str
        Work folder.
    log : callable, default print
        Progress output.

    Returns
    -------
    path : str
        ``<work>/unstable_boxes.npy``, a boolean map of shape (ny, nx), True where unstable or in a box.
    """
    hot = np.load(path) if path else np.zeros((int(shape[1]), int(shape[2])), bool)
    for x0, x1, y0, y1 in boxes:
        hot[max(int(y0), 0):max(int(y1), 0), max(int(x0), 0):max(int(x1), 0)] = True
    out = os.path.join(work, "unstable_boxes.npy")
    np.save(out, hot)
    log(f"unstable areas: {len(boxes)} regions added (mask_boxes)")
    return out


def mask_cuts(cube: np.ndarray, cut0: Sequence[Sequence[int]], xy: Sequence[Sequence[float]], hot: np.ndarray, keep_r: float) -> np.ndarray:
    """Set the unstable areas of a block of cuts to NaN.

    Parameters
    ----------
    cube : ndarray, shape (m, 2 r, 2 r)
        Cuts; changed in place.
    cut0 : sequence of (int, int)
        Frame X and Y of each cut's first pixel (``background``'s ``cut0``).
    xy : sequence of (float, float)
        The star image in each coadd, frame pixels.
    hot : ndarray of bool, shape (ny, nx)
        Unstable areas.
    keep_r : float
        Pixels within this distance of the star are kept, for the alignment and the PSF.

    Returns
    -------
    cube : ndarray
        The same array.
    """
    ny, nx = hot.shape
    n = cube.shape[1]
    for f, (x0, y0), (x, y) in zip(cube, cut0, xy):
        yy, xx = np.arange(y0, y0 + n), np.arange(x0, x0 + n)
        iy, ix = (yy >= 0) & (yy < ny), (xx >= 0) & (xx < nx)
        m = np.zeros((n, n), bool)
        m[np.ix_(iy, ix)] = hot[np.ix_(yy[iy], xx[ix])]
        m &= (yy[:, None] - y) ** 2 + (xx[None, :] - x) ** 2 > keep_r * keep_r
        f[m] = np.nan
    return cube
