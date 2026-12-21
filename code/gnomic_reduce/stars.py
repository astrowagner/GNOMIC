"""Star images in each coadd, their apertures, and the nod positions.

A coadd is high-passed (minus a Gaussian blur of sigma ``star_hp_sigma``) and smoothed
(``star_smooth_sigma``), both by normalized convolution so that bad pixels (NaN) neither count
nor spread. The search is limited to the lit field (``allowed_region``): the field stop's sharp
edge is the strongest high-pass feature in a frame, so pixels within ``field_margin`` of an unlit
region or of the frame's edge are never searched, and with ``star_guess`` only disks of
``star_search_r`` around the given positions are. The brightest peaks at least ``star_min_sep`` apart, up to ``n_stars``, whose peak
is at least ``star_snr_min`` times the smoothed image's robust noise, are the star images. They
are ordered by detector X, so with both LBT apertures side by side s1 is the image at smaller X
in every coadd, whatever the nod.

Nod positions: coadds whose s1 lies within ``nod_tol`` pixels of a running cluster center
belong to that position. Positions with fewer than ``nod_min_coadds`` coadds are strays and
are left out. Where the headers carry telescope offsets, each position's most common rounded
offset is reported with the share of its coadds that agree.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import ndimage

from .badpix import robust_sigma


def nblur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur by normalized convolution, ignoring NaN pixels.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image with NaN for pixels to ignore.
    sigma : float
        Gaussian sigma, pixels.

    Returns
    -------
    out : ndarray of float32, shape (ny, nx)
        Blur of the finite pixels weighted by the blur of their footprint; NaN where that
        footprint is below 1e-3.
    """
    w = np.isfinite(img).astype(np.float32)
    a = np.where(w > 0, img, 0).astype(np.float32)
    num = ndimage.gaussian_filter(a, sigma, mode="constant")
    den = ndimage.gaussian_filter(w, sigma, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < 1e-3] = np.nan
    return out


def allowed_region(med: np.ndarray, st: Dict) -> np.ndarray:
    """Where star images are searched for.

    Parameters
    ----------
    med : ndarray, shape (ny, nx)
        Median of several coadds, NaN at bad pixels.
    st : dict
        Settings ``field_frac``, ``field_margin``, ``star_guess``, ``star_search_r``.

    Returns
    -------
    allowed : ndarray of bool, shape (ny, nx)
        The lit field (the median smoothed by a Gaussian of sigma 4 px, NaN-aware, above
        ``field_frac`` of the way from its 5th to its 95th percentile), less ``field_margin``
        pixels next to any unlit pixel or the frame's edge; with ``star_guess`` (a list of [x, y]), only its part within
        ``star_search_r`` of a guess.
    """
    ny, nx = med.shape
    sm = nblur(med, 4.0)
    v = sm[np.isfinite(sm)]
    lo, hi = np.percentile(v, [5, 95]) if v.size else (0.0, 0.0)
    lit = np.isfinite(sm) & (sm >= lo + float(st["field_frac"]) * (hi - lo))
    if lit.mean() > 0.9 or hi <= lo:       # no field stop in view: the whole frame
        lit = np.ones(med.shape, bool)
    dist = ndimage.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    allowed = dist > float(st["field_margin"])
    if st.get("star_guess"):
        yy, xx = np.mgrid[0:ny, 0:nx]
        near = np.zeros(med.shape, bool)
        for gx, gy in st["star_guess"]:
            near |= (xx - gx) ** 2 + (yy - gy) ** 2 <= float(st["star_search_r"]) ** 2
        allowed &= near
    return allowed


def find_stars(img: np.ndarray, st: Dict, allowed: np.ndarray = None) -> List[Tuple[float, float, float, float]]:
    """Find the star images in one coadd.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Coadd in D, NaN at bad pixels.
    st : dict
        Settings ``n_stars``, ``star_hp_sigma``, ``star_smooth_sigma``, ``star_min_sep``,
        ``star_snr_min``.
    allowed : ndarray of bool, shape (ny, nx), optional
        Where peaks may be (``allowed_region``); default everywhere. The noise is measured
        there too.

    Returns
    -------
    stars : list of (x, y, snr, peak)
        Up to ``n_stars`` images ordered by x: position in the coadd's pixels (the 3 x 3
        intensity-weighted centroid of the smoothed peak), peak S/N and peak value of the
        smoothed high-passed image.
    """
    hp = img - nblur(img, float(st["star_hp_sigma"]))
    s = nblur(hp, float(st["star_smooth_sigma"]))
    if allowed is not None:
        s = np.where(allowed, s, np.nan)
    sub = s[::4, ::4]
    noise = robust_sigma(sub[np.isfinite(sub)])
    work = np.where(np.isfinite(s), s, -np.inf)
    ny, nx = s.shape
    out = []
    for _ in range(int(st["n_stars"])):
        k = int(np.argmax(work))
        y, x = divmod(k, nx)
        pk = float(work[y, x])
        if not np.isfinite(pk) or not noise > 0 or pk < float(st["star_snr_min"]) * noise:
            break
        y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, ny), max(x - 1, 0), min(x + 2, nx)
        box = np.clip(np.nan_to_num(s[y0:y1, x0:x1]), 0, None)
        by, bx = np.mgrid[y0:y1, x0:x1]
        tot = box.sum()
        cx = float((box * bx).sum() / tot) if tot > 0 else float(x)
        cy = float((box * by).sum() / tot) if tot > 0 else float(y)
        out.append((cx, cy, pk / noise, pk))
        r = float(st["star_min_sep"])
        ya, yb, xa, xb = max(int(y - r), 0), min(int(y + r) + 1, ny), max(int(x - r), 0), min(int(x + r) + 1, nx)
        dy, dx = np.mgrid[ya:yb, xa:xb]
        disk = (dy - y) ** 2 + (dx - x) ** 2 <= r * r
        work[ya:yb, xa:xb][disk] = -np.inf
    return sorted(out, key=lambda t: t[0])


def _stars_task(args) -> List[Tuple[int, List]]:
    """Find the stars in a block of coadds (worker).

    Parameters
    ----------
    args : tuple
        ``(idxs, stack_path, shape, bad_path, allowed_path, st)``.

    Returns
    -------
    res : list of (int, list)
        Coadd index and its ``find_stars`` result.
    """
    idxs, stack_path, shape, bad_path, allowed_path, st = args
    mm = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    bad = np.load(bad_path) if bad_path else None
    allowed = np.load(allowed_path)
    res = []
    for i in idxs:
        img = np.array(mm[i], dtype=np.float32)
        if bad is not None:
            img[bad] = np.nan
        res.append((int(i), find_stars(img, st, allowed)))
    return res


def run(stack_path: str, shape: Tuple[int, int, int], bad_path: str, st: Dict, log=print) -> List[List]:
    """Find the stars in every coadd.

    Parameters
    ----------
    stack_path : str
        Coadd memmap.
    shape : tuple of int
        Its shape (n, ny, nx).
    bad_path : str
        Boolean bad-pixel map (``.npy``), or "".
    st : dict
        Settings (``find_stars``) and ``workers``.
    log : callable, default print
        Progress output.

    Returns
    -------
    stars : list of list
        Per coadd, its ``find_stars`` result. ``allowed.npy`` (the search region) is written
        beside the stack.
    """
    import os
    import warnings
    n = shape[0]
    mm = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    pick = np.unique(np.linspace(0, n - 1, min(n, 16)).astype(int))
    bad = np.load(bad_path) if bad_path else None
    frames = []
    for i in pick:
        f = np.array(mm[i], dtype=np.float32)
        if bad is not None:
            f[bad] = np.nan
        frames.append(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.stack(frames), axis=0)
    del mm
    allowed = allowed_region(med, st)
    allowed_path = os.path.join(os.path.dirname(stack_path), "allowed.npy")
    np.save(allowed_path, allowed)
    log(f"  stars: search region {100 * allowed.mean():.1f}% of the frame"
        + (f" (around {len(st['star_guess'])} guesses)" if st.get("star_guess") else ""))
    blocks = [list(range(i, min(i + 16, n))) for i in range(0, n, 16)]
    out: List[List] = [[] for _ in range(n)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(st["workers"], len(blocks))), mp_context=ctx) as ex:
        for j, res in enumerate(ex.map(_stars_task, [(b, stack_path, shape, bad_path or None, allowed_path, st)
                                                     for b in blocks]), 1):
            for i, s in res:
                out[i] = s
            if j % 10 == 0 or j == len(blocks):
                log(f"  stars: {min(j * 16, n)}/{n} coadds")
    return out


def nod_positions(stars: Sequence[List], rows: Sequence[Dict], st: Dict) -> Tuple[List[int], List[Dict]]:
    """Group coadds into nod positions by the position of their first star image.

    Parameters
    ----------
    stars : sequence of list
        Per coadd, its star images (``find_stars``).
    rows : sequence of dict
        Coadd rows (``coadd.plan``), in time order, with ``offsets``.
    st : dict
        Settings ``n_stars``, ``nod_tol``, ``nod_min_coadds``.

    Returns
    -------
    nod : list of int
        Per coadd, its nod position (0, 1, ...), or -1 when it is a stray or has fewer than
        ``n_stars`` star images.
    table : list of dict
        Per nod position: ``nod``, ``n_coadds``, ``s1`` (median x, y of s1) and, with two
        images, ``s2``, ``first_t_s`` and ``last_t_s``, ``offsets`` (the most common rounded
        offsets as JSON) and ``offsets_agree`` (share of its coadds with those offsets).
    """
    tol = float(st["nod_tol"])
    centers: List[np.ndarray] = []
    members: List[List[int]] = []
    label = [-1] * len(stars)
    for i, s in enumerate(stars):
        if len(s) < int(st["n_stars"]):
            continue
        p = np.array(s[0][:2])
        d = [np.hypot(*(p - c)) for c in centers]
        if d and min(d) <= tol:
            j = int(np.argmin(d))
            members[j].append(i)
            centers[j] = np.median(np.array([stars[m][0][:2] for m in members[j]]), axis=0)
        else:
            centers.append(p)
            members.append([i])
    keep = [j for j, m in enumerate(members) if len(m) >= int(st["nod_min_coadds"])]
    keep.sort(key=lambda j: members[j][0])
    table = []
    for new, j in enumerate(keep):
        for i in members[j]:
            label[i] = new
        m = members[j]
        offs = Counter(json.dumps({k: round(v, 2) + 0.0 for k, v in sorted(rows[i]["offsets"].items())}) for i in m)
        mode, cnt = offs.most_common(1)[0]
        row = {"nod": new, "n_coadds": len(m),
               "s1": np.median([stars[i][0][:2] for i in m], axis=0).round(2).tolist(),
               "first_t_s": rows[m[0]]["t_mid_s"], "last_t_s": rows[m[-1]]["t_mid_s"],
               "offsets": mode, "offsets_agree": round(cnt / len(m), 3)}
        if int(st["n_stars"]) > 1:
            row["s2"] = np.median([stars[i][1][:2] for i in m], axis=0).round(2).tolist()
        table.append(row)
    return label, table
