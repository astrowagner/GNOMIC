"""Background subtraction from the other nod position, then destriping, bad-pixel fill and cut.

This stage replaces reduce_nomic's chop subtraction and sky rounds. It works per aperture: an
aperture's image is reduced only where it is good (``stars.aperture_good``), and its background
is chosen from where that aperture's star is, whatever the other aperture is doing. For each
coadd and good aperture:

1. **Background.** ``bg_mode = "nod"``. Background coadds (``choose_background``) are those in
   which this aperture's image is good and lies more than 2 x ``star_mask_radius`` from its image
   here, with no image of theirs that close to it, at least ``bg_min_gap`` files away: every one
   within ``bg_window_min`` minutes, and if those hold fewer than ``bg_min_frames`` raw frames,
   the nearest in time until they do, however far. ``bg_balance`` takes equal frames before
   and after the coadd where both sides have some. Each background coadd's own star images are
   masked (NaN) within ``star_mask_radius``. The model (``bg_model``) is their per-pixel median
   (``bg_fit = "median"``); or a x median + b (``"scale"``); or a x their mean + b plus their
   first ``bg_pca_k`` principal components (``"pca"``), the last two fitted to this coadd over
   the aperture's cut, beyond ``bg_fit_rin`` from its star images, inside the lit field
   away from its edges (``fit_region``) and on the aperture's own side of the crossed field
   stops (``bg_exclude_y``, ``lobe_rows``). A median model is shared by
   the apertures that get the same background coadds. ``bg_mode = "spatial"`` (no nods): the coadd blurred with a Gaussian of
   sigma ``bg_spatial_sigma``, its stars masked, by normalized convolution.
   With ``sky_flat`` every coadd is first brought to one sky level with each pixel's own response
   (``skyflat``), so that a change of level between a coadd and its background leaves no pattern.
2. **Destriping** (``destripe``): a detector X column within one quadrant is one row as read
   (``layout``), so each column of each quadrant has its median subtracted, over good pixels
   outside every star image of this coadd and of its background coadds.
3. **Bad pixels** become NaN, then are filled with reduce_nomic's ``FixPix`` (``fixpix``),
   whose neighbor lists are built once per run for the dataset's bad-pixel map.
4. **Cut**: a square of 2 x ``radius`` pixels around each star image (s1, s2, ...), rounded to
   whole pixels, NaN outside the frame, into one memory-mapped cube per aperture. Pixels that
   hold no sky are NaN too (``cut_mask``): the rows past the crossed field stops
   (``cut_mask_band``), the unlit detector and ``cut_field_margin`` pixels inside its edge, and
   ``cut_other_star_r`` pixels around the star's place in the background coadds (its negative image).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import skyflat
from .badpix import robust_sigma
from .skyflat import open_stack
from .stars import nblur

_G: Dict = {}


def choose_background(i: int, k: int, t_s: np.ndarray, file_k: np.ndarray, good: Sequence[Sequence[bool]],
                      stars: Sequence[List], st: Dict, nfr: Optional[np.ndarray] = None) -> List[int]:
    """Choose the background coadds of one coadd's aperture.

    Parameters
    ----------
    i : int
        Coadd index.
    k : int
        Aperture index (0 = SX, 1 = DX with the aperture split).
    t_s : ndarray, shape (n,)
        Mid-time of every coadd, seconds.
    file_k : ndarray of int, shape (n,)
        Index of every coadd's file, in time order.
    good : sequence of sequence of bool
        Per coadd and aperture, whether the image is good (``stars.aperture_good``).
    stars : sequence of list
        Star images of every coadd.
    st : dict
        Settings ``bg_window_min``, ``bg_min_frames``, ``bg_balance``, ``bg_n``, ``bg_min_gap``,
        ``star_mask_radius``.
    nfr : ndarray of int, shape (n,), optional
        Raw frames in each coadd (default 1 each).

    Returns
    -------
    js : list of int
        Coadd indices, nearest in time first. They qualify when their aperture-k image is good
        and more than 2 x ``star_mask_radius`` from this one's, with no image of theirs that
        close to it, at least ``bg_min_gap`` files away. All those within ``bg_window_min``
        minutes are taken; then, while they hold fewer than ``bg_min_frames`` raw frames, the
        next nearest. With ``bg_balance`` the window's side with more frames is trimmed (its
        farthest coadds first) to no more frames than the other side, where both sides have
        some, and the minimum is filled from the two sides in turn. ``bg_n`` > 0 keeps only the
        nearest that many. Empty when this image is not good or none qualifies.
    """
    if not good[i][k]:
        return []
    nfr = np.ones(len(t_s), int) if nfr is None else np.asarray(nfr)
    sep = 2.0 * float(st["star_mask_radius"])
    dt = np.abs(t_s - t_s[i])
    order = np.argsort(dt, kind="stable")
    mine = np.array(stars[i][k][:2], float)
    qual = []
    for j in order:
        if j == i or not good[j][k] or abs(int(file_k[j]) - int(file_k[i])) < int(st["bg_min_gap"]):
            continue
        theirs = np.array([s[:2] for s in stars[j]], float)
        if np.hypot(theirs[:, 0] - mine[0], theirs[:, 1] - mine[1]).min() <= sep:
            continue
        qual.append(int(j))
    win = 60.0 * float(st["bg_window_min"])
    need = int(st["bg_min_frames"])
    if not st.get("bg_balance"):
        out = [j for j in qual if dt[j] <= win]
        rest = [j for j in qual if dt[j] > win]
        while rest and sum(int(nfr[j]) for j in out) < need:
            out.append(rest.pop(0))
    else:
        sides = [[j for j in qual if t_s[j] < t_s[i]], [j for j in qual if t_s[j] >= t_s[i]]]
        inw = [[j for j in sd if dt[j] <= win] for sd in sides]
        rest = [[j for j in sd if dt[j] > win] for sd in sides]
        if inw[0] and inw[1]:
            cap = min(sum(int(nfr[j]) for j in w) for w in inw)
            for w in inw:
                while sum(int(nfr[j]) for j in w) > cap and len(w) > 1:
                    w.pop()
        out = inw[0] + inw[1]
        turn = 0
        while (rest[0] or rest[1]) and sum(int(nfr[j]) for j in out) < need:
            sd = turn if rest[turn] else 1 - turn
            out.append(rest[sd].pop(0))
            turn = 1 - turn
        out.sort(key=lambda j: dt[j])
    if int(st.get("bg_n") or 0) > 0:
        out = out[:int(st["bg_n"])]
    return out


def share_backgrounds(bgs: List[List[List[int]]], k: int, t_s: np.ndarray, stars: Sequence[List], share_s: float) -> None:
    """Give neighboring coadds of one nod the same background coadds.

    Parameters
    ----------
    bgs : list of list of list of int
        Background coadds per coadd and aperture (``choose_background``). Changed in place.
    k : int
        Aperture.
    t_s : ndarray, shape (n,)
        Mid-times, seconds.
    stars : sequence of list
        Star images of every coadd.
    share_s : float
        Longest time from the first to the last coadd of a group, seconds.

    Returns
    -------
    None
        Coadds with a background, in time order, are grouped while the star stays within 20 px and the group within
        ``share_s``; each group takes the coadds chosen for its middle member.
    """
    use = sorted((i for i in range(len(bgs)) if bgs[i][k]), key=lambda i: t_s[i])
    a = 0
    while a < len(use):
        b = a + 1
        x, y = stars[use[a]][k][:2]
        while b < len(use) and t_s[use[b]] - t_s[use[a]] <= share_s and np.hypot(stars[use[b]][k][0] - x, stars[use[b]][k][1] - y) < 20:
            b += 1
        js = bgs[use[(a + b - 1) // 2]][k]
        for i in use[a:b]:
            bgs[i][k] = js
        a = b


def disk_mask(shape: Tuple[int, int], centers: Sequence[Tuple[float, float]], r: float) -> np.ndarray:
    """Pixels within a radius of any of several centers.

    Parameters
    ----------
    shape : tuple of int
        (ny, nx).
    centers : sequence of (x, y)
        Disk centers, pixels.
    r : float
        Radius, pixels.

    Returns
    -------
    m : ndarray of bool, shape (ny, nx)
        True inside any disk.
    """
    m = np.zeros(shape, bool)
    ny, nx = shape
    for x, y in centers:
        ya, yb = max(int(y - r), 0), min(int(y + r) + 2, ny)
        xa, xb = max(int(x - r), 0), min(int(x + r) + 2, nx)
        if ya >= yb or xa >= xb:
            continue
        dy, dx = np.mgrid[ya:yb, xa:xb]
        m[ya:yb, xa:xb] |= (dx - x) ** 2 + (dy - y) ** 2 <= r * r
    return m


def clipped_mean(v: np.ndarray, clip: float) -> np.ndarray:
    """Average values along the first axis after leaving out those far from their median.

    Parameters
    ----------
    v : ndarray, shape (m, ...)
        Values. NaN counts as no data.
    clip : float
        Values more than this many sigma from the median are left out, sigma being half the range from the 16th to the 84th
        percentile. 0 returns the median.

    Returns
    -------
    out : ndarray of float32, shape (...)
        For normal noise its variance is close to the mean's, 1.57 times less than the median's. NaN where there is no data.
    """
    v = np.asarray(v, np.float32)
    shape, w = v.shape[1:], v.reshape(v.shape[0], -1).T.copy()
    m = w.shape[1]
    out = np.full(w.shape[0], np.nan, np.float32)
    full = np.isfinite(w.sum(axis=1))
    k = sorted({int(0.16 * (m - 1)), (m - 1) // 2, m // 2, int(np.ceil(0.84 * (m - 1)))})
    if full.any():
        p = np.partition(w[full], k, axis=1)
        med = 0.5 * (p[:, (m - 1) // 2] + p[:, m // 2])
        if clip > 0:
            s = np.maximum(0.5 * (p[:, k[-1]] - p[:, k[0]]), 1e-6)
            ok = np.abs(p - med[:, None]) <= clip * s[:, None]
            med = np.where(ok, p, 0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
        out[full] = med
    if (~full).any():
        p = w[~full]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, med, hi = np.nanpercentile(p, [16, 50, 84], axis=1)
            if clip > 0:
                s = np.maximum(0.5 * (hi - lo), 1e-6)
                med = np.nanmean(np.where(np.abs(p - med[:, None]) <= clip * s[:, None], p, np.nan), axis=1)
        out[~full] = med
    return out.reshape(shape)


def median_background(js: Sequence[int], stars: Sequence[List], rad: float, stack, rows_per: int = 128,
                      clip: float = 0.0) -> np.ndarray:
    """Per-pixel median, or clipped mean, of background coadds with their own star images masked.

    Parameters
    ----------
    js : sequence of int
        Background coadds.
    stars : sequence of list
        Star images of every coadd.
    rad : float
        Mask radius around each background coadd's star images, pixels.
    stack : ndarray, shape (n, ny, nx)
        Coadds (memory map).
    rows_per : int, default 128
        Rows taken at a time, to bound memory with many background coadds.
    clip : float, default 0
        Above 0, the mean without values this many sigma from the median (``clipped_mean``) takes the median's place.

    Returns
    -------
    med : ndarray of float32, shape (ny, nx)
        NaN-ignoring median or clipped mean over ``js``; NaN where every background coadd is masked.
    """
    ny, nx = stack.shape[1:]
    med = np.empty((ny, nx), np.float32)
    if len(js) == 1:
        med[:] = stack[js[0]]
        med[disk_mask((ny, nx), [s[:2] for s in stars[js[0]]], rad)] = np.nan
        return med
    masks = {j: disk_mask((ny, nx), [s[:2] for s in stars[j]], rad) for j in js}
    hidden = np.logical_or.reduce(list(masks.values()))
    m = len(js)
    kth = (m - 1) // 2, m // 2
    rows_per = max(1, min(rows_per, 32))
    if clip > 0:
        for y0 in range(0, ny, rows_per):
            y1 = min(y0 + rows_per, ny)
            blk = np.empty((m, y1 - y0, nx), np.float32)
            for q, j in enumerate(js):
                blk[q] = stack[j, y0:y1]
                blk[q][masks[j][y0:y1]] = np.nan
            med[y0:y1] = clipped_mean(blk, clip)
        return med
    for y0 in range(0, ny, rows_per):
        y1 = min(y0 + rows_per, ny)
        blk = np.empty((m, y1 - y0, nx), np.float32)
        for q, j in enumerate(js):
            blk[q] = stack[j, y0:y1]
        some = hidden[y0:y1]                   # pixels that a mask touches, or that hold NaN, take the slow way
        some = some | ~np.isfinite(blk.sum(axis=0))
        part = None
        if some.any():
            part = blk[:, some]
            for q, j in enumerate(js):
                part[q][masks[j][y0:y1][some]] = np.nan
            blk[:, some] = 0.0
        v = np.partition(blk.reshape(m, -1).T.copy(), kth, axis=1)
        out = (0.5 * (v[:, kth[0]] + v[:, kth[1]])).reshape(y1 - y0, nx)
        if part is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[some] = np.nanmedian(part, axis=0)
        med[y0:y1] = out
    return med


def linear_background(i: int, js: Sequence[int], t_s: np.ndarray, stars: Sequence[List], st: Dict, stack, cache: Dict) -> np.ndarray:
    """Interpolate the background in time between the coadds before and after one coadd.

    Parameters
    ----------
    i : int
        Coadd index.
    js : sequence of int
        Its background coadds (``choose_background``).
    t_s : ndarray, shape (n,)
        Mid-time of every coadd, seconds.
    stars : sequence of list
        Star images of every coadd.
    st : dict
        Settings ``star_mask_radius``, ``bg_linear_min`` and ``bg_clip``.
    stack : ndarray, shape (n, ny, nx)
        Coadds.
    cache : dict
        The last few medians, changed in place, for coadds that share them.

    Returns
    -------
    bg : ndarray of float32, shape (ny, nx)
        The medians (``median_background``) of the background coadds before and after coadd i, weighted to its time. The median of
        all of them where either side has fewer than ``bg_linear_min`` coadds, and either one alone where the other is masked.
    """
    def median(jj):
        """``median_background``, kept for the next coadds."""
        key = tuple(jj)
        if key not in cache:
            while len(cache) >= 6:
                cache.pop(next(iter(cache)))
            cache[key] = median_background(jj, stars, float(st["star_mask_radius"]), stack, clip=float(st["bg_clip"]))
        return cache[key]
    a, b = [j for j in js if t_s[j] < t_s[i]], [j for j in js if t_s[j] >= t_s[i]]
    if min(len(a), len(b)) < int(st["bg_linear_min"]):
        return median(js)
    ta, tb = float(np.mean(t_s[a])), float(np.mean(t_s[b]))
    w = (t_s[i] - ta) / (tb - ta)
    A, B = median(a), median(b)
    out = (1 - w) * A + w * B
    return np.where(np.isfinite(out), out, np.where(np.isfinite(A), A, B)).astype(np.float32)


def _fit_region(shape: Tuple[int, int], x: float, y: float, r: int, centers, rin: float) -> Tuple[slice, slice, np.ndarray]:
    """The cut box around an image and which of its pixels are far from every star image.

    Parameters
    ----------
    shape : tuple of int
        Frame (ny, nx).
    x, y : float
        The aperture's image, pixels.
    r : int
        Half size of the box, pixels.
    centers : sequence of (x, y)
        Star images to stay away from (the coadd's own).
    rin : float
        Distance to keep from them, pixels.

    Returns
    -------
    sy, sx : slice
        The box, clipped to the frame.
    far : ndarray of bool, shape of the box
        Pixels farther than ``rin`` from every center.
    """
    ny, nx = shape
    sy = slice(max(int(round(y)) - r, 0), min(int(round(y)) + r, ny))
    sx = slice(max(int(round(x)) - r, 0), min(int(round(x)) + r, nx))
    far = ~disk_mask((ny, nx), centers, rin)[sy, sx]
    return sy, sx, far


def lobe_rows(ny: int, y: float, st: Dict) -> np.ndarray:
    """Rows that an aperture's background may use: its own side of the crossed field stops.

    Parameters
    ----------
    ny : int
        Rows in the frame.
    y : float
        The aperture's star image, row (coadd-frame Y), px.
    st : dict
        Setting ``bg_exclude_y``: [lo, hi], the rows of the crossed field stops between the
        apertures, or None.

    Returns
    -------
    rows : ndarray of bool, shape (ny,)
        Rows below ``lo`` for a star below the band, above ``hi`` for a star above it; with no
        band, or a star inside it, every row outside the band (all rows when None).
    """
    rows = np.ones(ny, bool)
    band = st.get("bg_exclude_y")
    if not band:
        return rows
    lo, hi = int(band[0]), int(band[1])
    yy = np.arange(ny)
    rows &= (yy < lo) | (yy > hi)
    if y < lo:
        rows &= yy < lo
    elif y > hi:
        rows &= yy > hi
    return rows


def fit_region(stack, st: Dict, nsample: int = 21) -> np.ndarray:
    """Where the background fit may look: the lit field, away from the field stop's edges.

    Parameters
    ----------
    stack : ndarray, shape (n, ny, nx)
        Coadds (memory map).
    st : dict
        Settings ``field_frac`` and ``field_margin`` (``stars.allowed_region``) and
        ``bg_exclude_y`` (``lobe_rows``).
    nsample : int, default 21
        Coadds, evenly spaced over the sequence, whose median shows the field.

    Returns
    -------
    region : ndarray of bool, shape (ny, nx)
        ``stars.allowed_region`` of their median, without ``star_guess``, less the rows of the
        crossed field stops (``bg_exclude_y``), which are lit but carry no sky.
    """
    from .stars import allowed_region
    n = stack.shape[0]
    idx = np.unique(np.linspace(0, n - 1, min(nsample, n)).astype(int))
    med = median_background(list(idx), [[] for _ in range(n)], 0.0, stack)
    region = allowed_region(med, dict(st, star_guess=None))
    band = st.get("bg_exclude_y")
    if band:
        region &= lobe_rows(region.shape[0], 0.5 * (band[0] + band[1]), st)[:, None]    # every row outside the band
    return region


def bg_model(i: int, js: Sequence[int], k: int, stars: Sequence[List], st: Dict, stack,
             bad: Optional[np.ndarray] = None, med: Optional[np.ndarray] = None,
             region: Optional[np.ndarray] = None, pcab=None) -> Tuple[np.ndarray, Dict]:
    """Background model of one coadd's aperture from its background coadds.

    Parameters
    ----------
    i : int
        Coadd index.
    js : sequence of int
        Its background coadds (``choose_background``).
    k : int
        Aperture index; the fit (``scale``, ``pca``) uses this aperture's cut box.
    stars : sequence of list
        Star images of every coadd.
    st : dict
        Settings ``bg_fit``, ``bg_pca_k``, ``bg_fit_rin``, ``star_mask_radius``, ``radius``.
    stack : ndarray, shape (n, ny, nx)
        Coadds (memory map).
    bad : ndarray of bool, shape (ny, nx), optional
        Bad pixels, left out of the fit.
    med : ndarray, shape (ny, nx), optional
        ``median_background`` of ``js``, if already made.
    region : ndarray of bool, shape (ny, nx), optional
        Pixels the fit may use (``fit_region``: the lit field away from its edges); default
        all.
    pcab : pcabox.PcaBox, optional
        The libraries for ``bg_fit`` "pcabox".

    Returns
    -------
    model : ndarray of float32, shape (ny, nx)
        "median": the median. "linear": ``med`` as given (``linear_background``). "scale": a x median + b, with a and b fitted by least squares
        (one 3-sigma clip) to this coadd over the box of half size ``radius`` around the
        aperture's image, beyond ``bg_fit_rin`` from its star images, on good pixels, inside
        ``region`` and on the aperture's own side of the crossed field stops (``lobe_rows``).
        "pca": a x (the background coadds' mean) + b + their first ``bg_pca_k`` principal
        components, all fitted together by least squares over the same pixels (masked pixels
        of a background coadd take the median's value); over the whole frame the model is the
        matching weighted sum of the background coadds plus b. "pcabox": the median, with the
        box around the aperture's nod position replaced by ``pcab``'s model
        (``pcabox.PcaBox.model``, with ``bg_pca_window_min`` and ``bg_pca_k``); the median
        alone where the coadd has no library or too few library coadds (``fallback``).
    info : dict
        ``fit``, ``a`` and ``b``, and for "pca" ``k`` (components used); for "pcabox",
        ``PcaBox.model``'s info.
    """
    rad = float(st["star_mask_radius"])
    if med is None:
        med = median_background(js, stars, rad, stack)
    mode = st.get("bg_fit", "median")
    if mode in ("median", "linear") or not js:
        return med, {"fit": mode}
    img = np.asarray(stack[i], dtype=np.float32)
    if mode == "pcabox":
        from .pcabox import paste
        if pcab is None:
            raise ValueError('bg_fit "pcabox" needs the libraries (pcabox.build)')
        box, info = pcab.model(i, k, img, float(st.get("bg_pca_window_min") or 0.0), int(st["bg_pca_k"]))
        model = np.array(med, dtype=np.float32, copy=True)
        if box is None:
            return model, dict(info, fallback="median")
        paste(model, box, info["center"], info["half"])
        return model, info
    x, y = stars[i][k][:2]
    sy, sx, far = _fit_region(img.shape, x, y, int(st["radius"]), [s[:2] for s in stars[i]], float(st["bg_fit_rin"]))
    t = img[sy, sx]
    m = far & np.isfinite(t) & np.isfinite(med[sy, sx])
    if bad is not None:
        m &= ~bad[sy, sx]
    if region is not None:
        m &= region[sy, sx]
    m &= lobe_rows(img.shape[0], y, st)[sy][:, None]
    if mode == "scale":
        a, b = 1.0, 0.0
        if m.sum() > 100:
            keep = m.copy()
            for _ in range(2):
                A = np.stack([med[sy, sx][keep], np.ones(int(keep.sum()))], 1)
                (a, b), *_ = np.linalg.lstsq(A, t[keep], rcond=None)
                r_ = t - (a * med[sy, sx] + b)
                sig = robust_sigma(r_[keep])
                keep = m & (np.abs(r_) <= 3 * sig) if np.isfinite(sig) and sig > 0 else m
        return (a * med + b).astype(np.float32), {"fit": "scale", "a": float(a), "b": float(b)}
    if mode != "pca":
        raise ValueError(f"bg_fit {mode!r}: use median, scale, pca or pcabox")
    nb = len(js)
    B = np.empty((nb, int(m.sum())), np.float64)
    for q, j in enumerate(js):
        f = np.array(stack[j, sy, sx], dtype=np.float32)
        f[disk_mask(img.shape, [s[:2] for s in stars[j]], rad)[sy, sx]] = np.nan
        f = np.where(np.isfinite(f), f, med[sy, sx])
        B[q] = f[m]
    mu = B.mean(0)
    D = B - mu
    kk = max(0, min(int(st["bg_pca_k"]), nb - 1))
    w = np.full(nb, 1.0 / nb)
    b0, a0 = 0.0, 1.0
    used = 0
    if m.sum() > 100:
        lam, E = np.linalg.eigh(D @ D.T)
        lam, E = lam[::-1], E[:, ::-1]
        ok = lam > 1e-9 * max(lam[0], 1e-30)
        kk = min(kk, int(ok.sum()))
        U = (E[:, :kk].T @ D) / np.sqrt(lam[:kk])[:, None] if kk else np.zeros((0, D.shape[1]))
        A = np.vstack([mu, np.ones_like(mu), U]).T          # a x mean + b + components
        coef, *_ = np.linalg.lstsq(A, t[m], rcond=None)
        a0, b0, c = float(coef[0]), float(coef[1]), coef[2:]
        alpha = E[:, :kk] @ (c / np.sqrt(lam[:kk])) if kk else np.zeros(nb)
        w = a0 / nb + alpha - alpha.sum() / nb
        used = kk
    ny, nx = img.shape
    model = np.zeros((ny, nx), np.float32)
    masks = {j: disk_mask((ny, nx), [s[:2] for s in stars[j]], rad) for j in js}
    for y0 in range(0, ny, 128):
        y1 = min(y0 + 128, ny)
        acc = np.zeros((y1 - y0, nx), np.float64)
        for q, j in enumerate(js):
            f = np.array(stack[j, y0:y1], dtype=np.float32)
            f = np.where(masks[j][y0:y1] | ~np.isfinite(f), med[y0:y1], f)
            acc += w[q] * f
        model[y0:y1] = acc + b0
    return model, {"fit": "pca", "k": used, "a": a0, "b": b0}


def destripe(img: np.ndarray, exclude: np.ndarray, quads: np.ndarray, use: Optional[np.ndarray] = None,
             axes: str = "x", min_px: int = 0) -> np.ndarray:
    """Subtract the median of each detector column, row, or both, per quadrant.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Background-subtracted coadd in D, NaN at bad pixels. Changed in place.
    exclude : ndarray of bool, shape (ny, nx)
        Pixels left out of the medians (star images).
    quads : ndarray of int, shape (ny, nx)
        Readout quadrant of each pixel (``layout.quadrant_map``, cut to the frame).
    use : ndarray of bool, shape (ny, nx), optional
        Pixels the medians may use, such as one aperture's lit field; None allows all.
    axes : str, default "x"
        "x" subtracts the median of each detector X column (one row as read), "y" that of each detector Y row (one column as read,
        with its own amplifier), and "xy" the first and then the second.
    min_px : int, default 0
        A median over fewer pixels is not subtracted.

    Returns
    -------
    img : ndarray
        The same array.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for ax in axes:
            a = {"x": 0, "y": 1}[ax]
            for q in np.unique(quads):
                inq = quads == q
                ys = np.nonzero(inq.any(axis=1))[0]
                xs = np.nonzero(inq.any(axis=0))[0]
                sl = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
                block = img[sl]
                off = exclude[sl] | ~inq[sl]
                if use is not None:
                    off = off | ~use[sl]
                v = np.where(off, np.nan, block)
                med = np.nanmedian(v, axis=a)
                med = np.where(np.isfinite(med) & (np.isfinite(v).sum(axis=a) >= min_px), med, 0.0)
                block -= np.where(inq[sl], np.expand_dims(med, a), 0.0).astype(block.dtype)
    return img


def _blocks(v: np.ndarray, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Median and number of finite values in square blocks of ``size`` px; a last partial row or column of blocks is left out."""
    ny, nx = v.shape[0] // size, v.shape[1] // size
    z = v[:ny * size, :nx * size].reshape(ny, size, nx, size).transpose(0, 2, 1, 3).reshape(ny, nx, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(z, axis=2), np.isfinite(z).sum(axis=2)


def flatten_quadrants(img: np.ndarray, exclude: np.ndarray, quads: np.ndarray, use: np.ndarray, degree: int = 3, size: int = 16) -> np.ndarray:
    """Subtract a smooth surface from each quadrant.

    ``destripe`` sets every row's median to zero in each quadrant by itself, so a slope left in the background becomes a step where
    two quadrants meet, which ADI turns into an arc. This takes the slope out first.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Background-subtracted coadd, NaN at bad pixels. Changed in place.
    exclude : ndarray of bool, shape (ny, nx)
        Pixels left out of the fit (star images).
    quads : ndarray of int, shape (ny, nx)
        Readout quadrant of each pixel.
    use : ndarray of bool, shape (ny, nx)
        Pixels the fit may use. Only quadrants that hold some are changed.
    degree : int, default 3
        Largest total degree of the polynomial in X and Y. Along an axis with n blocks it is at most n // 4.
    size : int, default 16
        Side of the blocks whose medians are fitted, px.

    Returns
    -------
    img : ndarray
        The same array. A quadrant with fewer than 3 blocks per coefficient keeps its values.
    """
    for q in np.unique(quads[use]):
        inq = quads == q
        good = inq & use
        ys, xs = np.nonzero(good.any(axis=1))[0], np.nonzero(good.any(axis=0))[0]
        sl = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
        med, n = _blocks(np.where(good[sl] & ~exclude[sl], img[sl], np.nan), size)
        ok = (n >= 0.25 * size * size) & np.isfinite(med)
        by, bx = np.nonzero(ok)
        if not by.size:
            continue
        lim = [min(degree, (np.ptp(b) + 1) // 4) for b in (bx, by)]
        terms = [(a, b) for a in range(lim[0] + 1) for b in range(lim[1] + 1) if a + b <= degree]
        if by.size < 3 * len(terms):
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        u, v = (np.arange(w) - w / 2) / (w / 2), (np.arange(h) - h / 2) / (h / 2)
        cu, cv = (bx * size + (size - 1) / 2 - w / 2) / (w / 2), (by * size + (size - 1) / 2 - h / 2) / (h / 2)
        A, z = np.stack([cu ** a * cv ** b for a, b in terms], 1), med[ok].astype(float)
        keep = np.ones(z.size, bool)
        for _ in range(3):
            c = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
            r = z - A @ c
            s = 1.4826 * np.median(np.abs(r[keep]))
            keep = np.abs(r) <= 3 * s if s > 0 else keep
        surface = sum(k * np.outer(v ** b, u ** a) for k, (a, b) in zip(c, terms))
        img[sl] -= np.where(inq[sl], surface, 0.0).astype(img.dtype)
    return img


def match_quadrants(img: np.ndarray, exclude: np.ndarray, quads: np.ndarray, use: np.ndarray, width: int = 60, smooth: int = 81) -> np.ndarray:
    """Take out the step in level where two quadrants meet side by side.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Coadd after ``destripe``, NaN at bad pixels. Changed in place.
    exclude, quads, use
        As for ``flatten_quadrants``.
    width : int, default 60
        Columns on each side of the boundary whose medians are compared, px.
    smooth : int, default 81
        The step is averaged over this many rows.

    Returns
    -------
    img : ndarray
        The same array, half the step added on one side and subtracted on the other. Rows with fewer than 10 good pixels on either side
        take the average of their neighbors.
    """
    top = quads[np.argmax(use.any(axis=1))]
    edges = np.nonzero(np.diff(top))[0] + 1
    if edges.size != 1 or not width < edges[0] < img.shape[1] - width:
        return img
    e = int(edges[0])
    v = np.where(use & ~exclude, img, np.nan)
    left, right = v[:, e - width:e], v[:, e:e + width]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        step = np.nanmedian(right, axis=1) - np.nanmedian(left, axis=1)
    ok = np.isfinite(step) & (np.isfinite(left).sum(axis=1) >= 10) & (np.isfinite(right).sum(axis=1) >= 10)
    if not ok.any():
        return img
    box = np.ones(smooth)
    num, den = np.convolve(np.where(ok, step, 0.0), box, "same"), np.convolve(ok.astype(float), box, "same")
    half = (np.where(den > 0, num / np.maximum(den, 1), 0.0) / 2).astype(img.dtype)
    img[:, :e] += half[:, None]
    img[:, e:] -= half[:, None]
    return img


def level_rows(img: np.ndarray, exclude: np.ndarray, quads: np.ndarray, use: np.ndarray, st: Dict) -> np.ndarray:
    """Take row stripes, slopes and quadrant steps out of one aperture's part of a background-subtracted image.

    Runs ``flatten_quadrants``, ``destripe`` and ``match_quadrants``.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Background-subtracted coadd or difference of coadds, NaN at bad pixels. Changed in place.
    exclude : ndarray of bool, shape (ny, nx)
        Star images.
    quads : ndarray of int, shape (ny, nx)
        Readout quadrant of each pixel.
    use : ndarray of bool, shape (ny, nx)
        The aperture's own lit field.
    st : dict
        Settings ``destripe_axes``, ``destripe_min_px`` and ``flatten_degree``.

    Returns
    -------
    img : ndarray
        The same array. Only the pixels in ``use`` are meant to be used.
    """
    axes = st["destripe_axes"]
    if int(st.get("flatten_degree") or 0) > 0:
        flatten_quadrants(img, exclude, quads, use, int(st["flatten_degree"]))
    destripe(img, exclude, quads, use, axes, int(st["destripe_min_px"]))
    if "y" in axes:
        match_quadrants(img, exclude, quads, use)
    return img


def cut(img: np.ndarray, x: float, y: float, r: int) -> Tuple[np.ndarray, int, int]:
    """Cut a 2r x 2r square around a position, NaN outside the image.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image.
    x, y : float
        Center, pixels.
    r : int
        Half size.

    Returns
    -------
    out : ndarray of float32, shape (2r, 2r)
        The square; out[r, r] is img[round(y), round(x)].
    x0, y0 : int
        Image position of out[0, 0].
    """
    ny, nx = img.shape
    x0, y0 = int(round(x)) - r, int(round(y)) - r
    out = np.full((2 * r, 2 * r), np.nan, np.float32)
    ya, yb = max(y0, 0), min(y0 + 2 * r, ny)
    xa, xb = max(x0, 0), min(x0 + 2 * r, nx)
    if ya < yb and xa < xb:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out, x0, y0


def cut_mask(shape: Tuple[int, int], x: float, y: float, others: Sequence[Sequence[float]], st: Dict,
             lit: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels around one star image that hold sky, for its cut.

    Parameters
    ----------
    shape : tuple of int
        Frame shape (ny, nx).
    x, y : float
        The star image, coadd-frame px.
    others : sequence of (float, float)
        This aperture's star images in the background coadds, px.
    st : dict
        Settings ``radius``, ``cut_mask_band``, ``bg_exclude_y`` and ``cut_other_star_r``.
    lit : ndarray of bool, shape (ny, nx), optional
        Lit field less its margin (``lit_field``); None masks no unlit detector.

    Returns
    -------
    keep : ndarray of bool, shape (2 radius, 2 radius)
        True where the cut holds sky; False past the crossed field stops, outside ``lit``, within
        ``cut_other_star_r`` of any of ``others`` and outside the frame.
    """
    r = int(st["radius"])
    x0, y0 = int(round(x)) - r, int(round(y)) - r
    yy, xx = np.arange(y0, y0 + 2 * r), np.arange(x0, x0 + 2 * r)
    iny, inx = (yy >= 0) & (yy < shape[0]), (xx >= 0) & (xx < shape[1])
    keep = iny[:, None] & inx[None, :]
    if st.get("cut_mask_band", True) and st.get("bg_exclude_y"):
        side = np.zeros(2 * r, bool)
        side[iny] = lobe_rows(shape[0], y, st)[yy[iny]]
        keep &= side[:, None]
    if lit is not None:
        keep[np.ix_(iny, inx)] &= lit[np.ix_(yy[iny], xx[inx])]
    ro = float(st.get("cut_other_star_r") or 0.0)
    if ro > 0:
        for ox, oy in {(round(float(a)), round(float(b))) for a, b in others}:
            keep &= (yy[:, None] - oy) ** 2 + (xx[None, :] - ox) ** 2 > ro * ro
    return keep


def lit_field(stack, st: Dict, nsample: int = 21) -> np.ndarray:
    """The lit field less ``cut_field_margin`` pixels inside its edge.

    Parameters
    ----------
    stack : ndarray, shape (n, ny, nx)
        Coadds (memory map).
    st : dict
        Settings ``field_frac`` (``stars.allowed_region``) and ``cut_field_margin``.
    nsample : int, default 21
        Coadds, evenly spaced over the sequence, whose median shows the field.

    Returns
    -------
    lit : ndarray of bool, shape (ny, nx)
        ``stars.allowed_region`` of their median with that margin; the crossed field stops are
        not left out here.
    """
    from .stars import allowed_region
    n = stack.shape[0]
    idx = np.unique(np.linspace(0, n - 1, min(nsample, n)).astype(int))
    med = median_background(list(idx), [[] for _ in range(n)], 0.0, stack)
    return allowed_region(med, dict(st, star_guess=None, bg_exclude_y=None, field_margin=float(st["cut_field_margin"])))


def _init(stack_path, shape, bad_path, quads_path, fixpix_path, cut_paths, st, region_path="", pcab_args=None,
          lit_path="", t_s=None, flat_dir=""):
    """Open the shared inputs once per worker process.

    Parameters
    ----------
    stack_path : str
        Coadd memmap.
    shape : tuple of int
        Its shape (n, ny, nx).
    bad_path, quads_path, fixpix_path : str
        Bad-pixel map (``.npy``, or ""), quadrant map (``.npy``) and pickled FixPix (or "").
    cut_paths : list of str
        One cut memmap per aperture, each float32 (n, 2 radius, 2 radius).
    st : dict
        Settings.
    region_path : str, default ""
        ``fit_region`` map (``.npy``), or "" for none.
    pcab_args : tuple, optional
        ``(folder, t_s)`` for ``pcabox.PcaBox`` (``bg_fit`` "pcabox").
    lit_path : str, default ""
        ``lit_field`` map (``.npy``), or "" for none.
    t_s : ndarray, shape (n,), optional
        Mid-time of every coadd, seconds (``bg_fit`` "linear").
    flat_dir : str, default ""
        Folder of the sky flat (``skyflat.open_stack``), or "" for none.

    Returns
    -------
    None
        Fills the module's ``_G``.
    """
    r = int(st["radius"])
    _G["lit"] = np.load(lit_path) if lit_path else None
    _G["region"] = np.load(region_path) if region_path else None
    if pcab_args:
        from .pcabox import PcaBox
        _G["pcab"] = PcaBox(*pcab_args)
    _G["stack"] = open_stack(stack_path, shape, flat_dir)
    _G["bad"] = np.load(bad_path) if bad_path else None
    _G["quads"] = np.load(quads_path)
    _G["fix"] = None
    if fixpix_path:
        with open(fixpix_path, "rb") as fh:
            _G["fix"] = pickle.load(fh)
    _G["cuts"] = [np.memmap(p, np.float32, "r+", shape=(shape[0], 2 * r, 2 * r)) for p in cut_paths]
    _G["st"] = st
    _G["t_s"] = t_s


def subtract_one(i: int, js: Sequence[int], stars: Sequence[List], st: Dict, stack, bad, quads, fix,
                 k: int = 0, med: Optional[np.ndarray] = None, region: Optional[np.ndarray] = None,
                 pcab=None, lit: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict]:
    """Background-subtract, destripe and fill one coadd.

    Parameters
    ----------
    i : int
        Coadd index.
    js : sequence of int
        Its background coadds (``choose_background``); ignored in "spatial" mode.
    stars : sequence of list
        Star images of every coadd.
    st : dict
        Settings.
    stack : ndarray, shape (n, ny, nx)
        Coadds.
    bad : ndarray of bool, shape (ny, nx), or None
        Bad pixels.
    quads : ndarray of int, shape (ny, nx)
        Readout quadrants.
    fix : reduce_nomic.idl.FixPix or None
        Bad-pixel filler for ``bad``.
    k : int, default 0
        Aperture whose cut box the background fit uses (``bg_model``).
    med : ndarray, shape (ny, nx), optional
        ``median_background`` of ``js``, if already made.
    region : ndarray of bool, shape (ny, nx), optional
        Pixels the background fit may use (``bg_model``).
    pcab : pcabox.PcaBox, optional
        Libraries for ``bg_fit`` "pcabox" (``bg_model``).
    lit : ndarray of bool, shape (ny, nx), optional
        Lit field (``lit_field``), to which ``destripe_axes`` keeps the medians.

    Returns
    -------
    sub : ndarray of float32, shape (ny, nx)
        The processed coadd.
    diag : dict
        ``resid_sigma`` (robust sigma of the subtracted coadd outside star images, before the
        fill, ADU), ``n_bg`` and ``bg_fit`` (``bg_model``'s info).
    """
    rad = float(st["star_mask_radius"])
    img = np.array(stack[i], dtype=np.float32)
    shape = img.shape
    centers = [s[:2] for s in stars[i]]
    if st["bg_mode"] == "spatial":
        m = img.copy()
        m[disk_mask(shape, centers, rad)] = np.nan
        if bad is not None:
            m[bad] = np.nan
        sub = img - nblur(m, float(st["bg_spatial_sigma"]))
        others: List = []
        info: Dict = {}
    else:
        others = [s[:2] for j in js for s in stars[j]]
        bg, info = bg_model(i, js, k, stars, st, stack, bad, med, region, pcab)
        sub = img - bg
    if bad is not None:
        sub[bad] = np.nan
    excl = disk_mask(shape, centers + others, rad)
    if st["destripe"]:
        axes = st.get("destripe_axes") or ""
        if axes:
            use = np.broadcast_to(lobe_rows(shape[0], stars[i][k][1], st)[:, None], shape)
            if lit is not None:
                use = use & lit
            wide = disk_mask(shape, centers + others, max(rad, float(st["destripe_star_r"])))
            level_rows(sub, wide, quads, use, st)
        else:
            destripe(sub, excl, quads)
    v = sub[~excl]
    diag = {"resid_sigma": robust_sigma(v[::7]), "n_bg": len(js) if st["bg_mode"] != "spatial" else 0, "bg_fit": info}
    if fix is not None:
        holes = ~np.isfinite(sub) & ~(bad if bad is not None else False)
        sub = fix.apply(sub).astype(np.float32)
        sub[holes] = np.nan          # background holes (masked stars) stay NaN
    return sub, diag


def _task(args) -> List[Dict]:
    """Process a block of coadds (worker).

    Parameters
    ----------
    args : tuple
        ``(items, stars, keep_full)``: (coadd index, [why per aperture], [background indices
        per aperture]) triples, every coadd's star images, and coadd indices whose processed
        frame (first good aperture) is saved whole for the check figure (``.npy`` paths given as
        values).

    Returns
    -------
    rows : list of dict
        Per coadd: ``idx``, ``status`` ("ok" when any aperture was cut, else the first
        aperture's reason), ``status_sides`` (per aperture: "ok", ``stars.aperture_good``'s
        reason, or "no background"), ``bg`` (background indices per aperture), ``resid_sigma``
        (per aperture, ADU, NaN where not cut), ``n_bg`` and ``cut0`` (cut origins (x0, y0) per
        aperture, None where not cut).
    """
    items, stars, keep_full = args
    st = _G["st"]
    r = int(st["radius"])
    out = []
    for i, why, jss in items:
        row = {"idx": i, "bg": [list(js) for js in jss], "status_sides": [], "cut0": [],
               "resid_sigma_sides": [], "n_bg": [len(js) for js in jss]}
        done: Dict = {}
        meds = _G.setdefault("meds", {})            # the last few medians, for the coadds that share them
        saved = False
        for k, c in enumerate(_G["cuts"]):
            js = jss[k]
            if why[k] != "ok" or (st["bg_mode"] != "spatial" and not js):
                row["status_sides"].append(why[k] if why[k] != "ok" else "no background")
                row["cut0"].append(None)
                row["resid_sigma_sides"].append(float("nan"))
                c[i] = np.nan
                continue
            key = (tuple(js), k if st.get("bg_fit", "median") != "median" or st.get("destripe_axes") else None)
            if key not in done:
                if st["bg_mode"] != "spatial" and st.get("bg_fit") == "linear":
                    med = linear_background(i, js, _G["t_s"], stars, st, _G["stack"], _G.setdefault("halves", {}))
                elif st["bg_mode"] != "spatial" and tuple(js) not in meds:
                    while len(meds) >= 4:
                        meds.pop(next(iter(meds)))
                    meds[tuple(js)] = median_background(js, stars, float(st["star_mask_radius"]), _G["stack"],
                                                        clip=float(st["bg_clip"]))
                done[key] = subtract_one(i, js, stars, st, _G["stack"], _G["bad"], _G["quads"], _G["fix"],
                                         k=k, med=med if st.get("bg_fit") == "linear" else meds.get(tuple(js)),
                                         region=_G.get("region"), pcab=_G.get("pcab"), lit=_G.get("lit"))
            sub, diag = done[key]
            x, y = stars[i][k][:2]
            c[i], x0, y0 = cut(sub, x, y, r)
            keep = cut_mask(sub.shape, x, y, [stars[j][k][:2] for j in js], st, _G.get("lit"))
            c[i] = np.where(keep, c[i], np.nan)
            row["status_sides"].append("ok")
            row["cut0"].append([x0, y0])
            row["resid_sigma_sides"].append(diag["resid_sigma"])
            if i in keep_full and not saved:
                np.save(keep_full[i], sub)
                saved = True
        ok = [v for v in row["status_sides"] if v == "ok"]
        row["status"] = "ok" if ok else row["status_sides"][0]
        fin = [v for v in row["resid_sigma_sides"] if np.isfinite(v)]
        row["resid_sigma"] = float(np.median(fin)) if fin else float("nan")
        out.append(row)
    for c in _G["cuts"]:
        c.flush()
    return out


def run(stack_path: str, shape: Tuple[int, int, int], rows: List[Dict], stars: Sequence[List], why: Sequence[List[str]],
        bad: Optional[np.ndarray], quads: np.ndarray, st: Dict, work: str, log=print,
        mains: Optional[Sequence[List]] = None) -> Tuple[List[str], List[Dict]]:
    """Run the stage over every coadd.

    Parameters
    ----------
    stack_path : str
        Coadd memmap.
    shape : tuple of int
        Its shape (n, ny, nx).
    rows : list of dict
        Coadd rows (``coadd.plan``).
    stars : sequence of list
        Star images per coadd.
    why : sequence of list of str
        Per coadd and aperture, ``stars.aperture_good``'s verdict ("ok" = good).
    bad : ndarray of bool, shape (ny, nx), or None
        Bad pixels.
    quads : ndarray of int, shape (ny, nx)
        Readout quadrants of the frame.
    st : dict
        Settings, ``sides`` and ``workers`` among them.
    work : str
        Work folder: ``cut_<side>.f32`` memmaps, ``fixpix.pkl``, ``check_sub_<idx>.npy``;
        with a fitted background, ``fit_region.npy``; with ``sky_flat``, ``skyflat.build``'s files.
    log : callable, default print
        Progress output.
    mains : sequence of list, optional
        Per aperture, its main positions (``stars.aperture_good``); needed for ``bg_fit``
        "pcabox", whose libraries go to ``pcalib_<UTC>/`` in ``work``.

    Returns
    -------
    cut_paths : list of str
        The per-aperture cut memmaps, float32 (n, 2 radius, 2 radius).
    diag : list of dict
        Per coadd, ``_task``'s row.
    """
    n = shape[0]
    r = int(st["radius"])
    cut_paths = [os.path.join(work, f"cut_{s}.f32") for s in st["sides"][:int(st["n_stars"])]]
    for p in cut_paths:
        np.memmap(p, np.float32, "w+", shape=(n, 2 * r, 2 * r)).flush()
    bad_path = ""
    fixpix_path = ""
    if bad is not None:
        bad_path = os.path.join(work, "bad_frame.npy")
        if not os.path.exists(bad_path):
            np.save(bad_path, bad)
        if st["fixpix"]:
            from reduce_nomic.idl import FixPix
            log(f"  background: building FixPix for {int(bad.sum())} bad pixels")
            fixpix_path = os.path.join(work, "fixpix.pkl")
            with open(fixpix_path, "wb") as fh:
                pickle.dump(FixPix((~bad).astype(np.uint8)), fh, protocol=pickle.HIGHEST_PROTOCOL)
    quads_path = os.path.join(work, "quads.npy")
    np.save(quads_path, quads)
    region_path = ""
    if st["bg_mode"] != "spatial" and st.get("bg_fit", "median") not in ("median", "linear"):
        region_path = os.path.join(work, "fit_region.npy")
        reg = fit_region(np.memmap(stack_path, np.float32, "r", shape=tuple(shape)), st)
        np.save(region_path, reg)
        log(f"  background: fit region (lit field away from its edges) {100 * reg.mean():.1f}% of the frame")
    lit_path = ""
    if st.get("cut_field_margin") is not None:
        lit_path = os.path.join(work, "lit_field.npy")
        lit = lit_field(np.memmap(stack_path, np.float32, "r", shape=tuple(shape)), st)
        np.save(lit_path, lit)
        log(f"  background: cuts keep the lit field, {100 * lit.mean():.1f}% of the frame")
    flat_dir = ""
    if st.get("sky_flat"):
        if st.get("bg_fit") == "pcabox":
            raise ValueError('sky_flat does not go with bg_fit "pcabox", which reads the coadds itself')
        flat_dir = skyflat.build(stack_path, shape, np.array([rw["t_mid_s"] for rw in rows]), stars, why, bad,
                                 lit if lit_path else None, st, work, log)
    pcab_args = None
    if st["bg_mode"] != "spatial" and st.get("bg_fit") == "pcabox":
        import time
        from . import pcabox
        if mains is None:
            raise ValueError('bg_fit "pcabox" needs the main positions (mains)')
        folder = os.path.join(work, "pcalib_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime()))
        libs = pcabox.plan(stars, why, mains, st, shape[1:])
        pcabox.build(stack_path, shape, libs, reg, bad, st, folder, int(st["workers"]), log)
        pcab_args = (folder, np.array([rw["t_mid_s"] for rw in rows]))
        log(f"  background: pcabox, {st['bg_pca_k']} components, library window "
            f"{'the whole sequence' if not st.get('bg_pca_window_min') else str(st['bg_pca_window_min']) + ' min'}")
    t_s = np.array([rw["t_mid_s"] for rw in rows])
    file_k = np.array([rw["file"] for rw in rows])
    nk = int(st["n_stars"])
    good = [[w == "ok" for w in why[i]] for i in range(n)]
    nfr = np.array([int(rw.get("n_read") or rw.get("n") or 1) for rw in rows])
    bgs = [[choose_background(i, k, t_s, file_k, good, stars, st, nfr) if st["bg_mode"] != "spatial" else []
            for k in range(nk)] for i in range(n)]
    share = float(st.get("bg_share_s") or 0) if st["bg_mode"] != "spatial" and st.get("bg_fit", "median") in ("median", "linear") else 0.0
    if share > 0:
        for k in range(nk):
            share_backgrounds(bgs, k, t_s, stars, share)
        log(f"  background: coadds of a nod within {share:g} s share their background")
    for k in range(nk):
        nb = sum(1 for i in range(n) if good[i][k] and not bgs[i][k] and st["bg_mode"] != "spatial")
        sel = [bgs[i][k] for i in range(n) if bgs[i][k]]
        if sel:
            fr = [sum(int(nfr[j]) for j in js) for js in sel]
            dtm = [float(np.max(np.abs(t_s[bgs[i][k]] - t_s[i]))) / 60 for i in range(n) if bgs[i][k]]
            log(f"  background: {st['sides'][k]}: {sum(g[k] for g in good)} good images, {nb} without a background; "
                f"background coadds per image median {int(np.median([len(js) for js in sel]))} "
                f"({int(np.median(fr))} frames), farthest median {np.median(dtm):.1f} min, fit {st.get('bg_fit', 'median')}")
        else:
            log(f"  background: {st['sides'][k]}: {sum(g[k] for g in good)} good images, {nb} without a background")
    anyg = [i for i in range(n) if any(good[i])]
    keep_full = {i: os.path.join(work, f"check_sub_{i:05d}.npy") for i in (anyg[:1] + anyg[len(anyg) // 2:len(anyg) // 2 + 1])}
    size = 40 if share > 0 and n >= 40 * int(st["workers"]) else 8
    blocks = [list(range(a, min(a + size, n))) for a in range(0, n, size)]
    tasks = [([(i, list(why[i]), bgs[i]) for i in b], stars, {i: keep_full[i] for i in b if i in keep_full}) for b in blocks]
    diag: List[Dict] = [None] * n
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(st["workers"], len(tasks))), mp_context=ctx,
                             initializer=_init,
                             initargs=(stack_path, shape, bad_path, quads_path, fixpix_path, cut_paths, st, region_path,
                                       pcab_args, lit_path, t_s, flat_dir)) as ex:
        for j, res in enumerate(ex.map(_task, tasks), 1):
            for d in res:
                diag[d["idx"]] = d
            if j % 10 == 0 or j == len(tasks):
                log(f"  background: {min(j * size, n)}/{n} coadds")
    return cut_paths, diag
