"""Star images in each coadd, their apertures, and the nod positions.

Before the search, the median of ``star_bg_n`` coadds drawn at random over the whole sequence is
subtracted from each coadd, scaled to its sky level in the lit field. What stays put through the
sequence (the field stop, its edges, fixed patterns) cancels; a star that moves (seeing, drift,
nods) stays. A star that never moves by more than its width cancels too, and with two nod
positions of nearly equal weight the median may hold part of the star: set ``star_bg_n`` to 0 for
the plain search. The difference is then high-passed (minus a Gaussian blur of sigma
``star_hp_sigma``) and smoothed
(``star_smooth_sigma``), both by normalized convolution so that bad pixels (NaN) neither count
nor spread. The search is limited to the lit field (``allowed_region``): the field stop's sharp
edge is the strongest high-pass feature in a frame, so pixels within ``field_margin`` of an unlit
region or of the frame's edge are never searched, and with ``star_guess`` only disks of
``star_search_r`` around the given positions are. The brightest peaks at least ``star_min_sep`` apart, up to ``n_stars``, whose peak
is at least ``star_snr_min`` times the smoothed image's robust noise, are the star images.

Apertures: GNOMIC's cold field stops put SX below DX on the detector (smaller detector Y), so
with ``n_stars`` = 2 the frame is split at ``aperture_split_y`` and each half is searched for one
image: s1 = SX (below the split), s2 = DX (above it). By default the split is found from the data:
the midpoint of the two groups (two-means) of the Y positions of the two brightest images in up to
24 coadds spread over the sequence. An aperture whose image is not found holds ``NO_IMAGE``, and
the other aperture's image is kept. With another
``n_stars`` the images are ordered by detector X.

Each image's FWHM is measured (``image_fwhm``) on the background-subtracted coadd.

Good images (``aperture_good``), per aperture: an image is good when it was
found, it lies more than ``split_margin`` from the SX/DX split, its peak S/N is at least ``star_snr_frac`` of
the aperture's median, its FWHM is at most
``fwhm_max_ratio`` times the aperture's median, and it lies within ``pos_tol`` of one of the
aperture's main positions (running clusters of ``nod_tol``, over the images that pass the first
tests, that hold at least ``main_pos_frac`` of them). A cluster of 3 or more images whose
positions scatter by less than ``static_px`` (standard deviation in x or y) and whose median
peak S/N is below ``static_snr_frac`` of the aperture's is a fixed field feature, not the star:
its images are left out and it is no main position. So an aperture whose AO loop opened (a broad, wandering image) is left out while
the other aperture is kept; the background stage works per aperture on the good images.

Nod positions (``nod_positions``, for the log and tables): coadds whose star images all lie
within ``nod_tol`` pixels of a running cluster center (each image of its own aperture's) belong
to that position, so the two sides nodding at different times make positions of their own. Positions with fewer than ``nod_min_coadds`` coadds are strays and
are left out. Where the headers carry telescope offsets, each position's most common rounded
offset is reported with the share of its coadds that agree.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from .badpix import robust_sigma


NO_IMAGE = (-1.0e5, -1.0e5, 0.0, 0.0)
"""tuple : stands for an aperture's image that was not found (x, y, snr, peak): far outside any frame, S/N 0."""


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
        Settings ``field_frac``, ``field_margin``, ``star_guess``, ``star_search_r``, ``bg_exclude_y``.

    Returns
    -------
    allowed : ndarray of bool, shape (ny, nx)
        The lit field (the median smoothed by a Gaussian of sigma 4 px, NaN-aware, above
        ``field_frac`` of the way from its 5th to its 95th percentile), less ``field_margin``
        pixels next to any unlit pixel or the frame's edge; with ``star_guess`` (a list of [x, y]), only its part within
        ``star_search_r`` of a guess. The rows ``bg_exclude_y`` (the crossed field stops) are
        left out: their edges move, and leave residuals brighter than a star.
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
    if st.get("bg_exclude_y"):
        lo_y, hi_y = st["bg_exclude_y"]
        allowed[max(int(lo_y), 0):max(int(hi_y), 0)] = False
    return allowed


def sub_background(img: np.ndarray, bg: np.ndarray, region: np.ndarray = None) -> np.ndarray:
    """Subtract a median-of-coadds background, scaled to the coadd's sky level.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Coadd, NaN at bad pixels.
    bg : ndarray, shape (ny, nx)
        Median of many coadds (``run``), NaN where unknown.
    region : ndarray of bool, shape (ny, nx), optional
        Where the scale is measured (the search region); default everywhere.

    Returns
    -------
    diff : ndarray of float32, shape (ny, nx)
        ``img - a * bg``, with ``a`` the ratio of the medians of ``img`` and ``bg`` over the
        finite pixels of ``region`` (1 where that is undefined).
    """
    ok = np.isfinite(img) & np.isfinite(bg)
    if region is not None:
        ok &= region
    a = 1.0
    if ok.sum() > 100:
        mb = float(np.median(bg[ok]))
        if mb != 0:
            a = float(np.median(img[ok])) / mb
    return (img - a * bg).astype(np.float32)


def find_stars(img: np.ndarray, st: Dict, allowed: np.ndarray = None) -> List[Tuple[float, float, float, float]]:
    """Find the star images in one coadd.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Coadd in D, NaN at bad pixels.
    st : dict
        Settings ``n_stars``, ``star_hp_sigma``, ``star_smooth_sigma``, ``star_min_sep``,
        ``star_snr_min``, ``star_fwhm_min``.
    allowed : ndarray of bool, shape (ny, nx), optional
        Where peaks may be (``allowed_region``); default everywhere. The noise is measured
        there too.

    Returns
    -------
    stars : list of (x, y, snr, peak)
        Up to ``n_stars`` images ordered by x (``run`` adds each image's FWHM as a fifth value): position in the coadd's pixels (the 3 x 3
        intensity-weighted centroid of the smoothed peak), peak S/N and peak value of the
        smoothed high-passed image. A peak whose FWHM (``image_fwhm``) is below
        ``star_fwhm_min`` is a hot pixel and is passed over.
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
    fmin = float(st.get("star_fwhm_min") or 0.0)
    for _ in range(int(st["n_stars"]) + 50):               # 50: most hot pixels passed over
        if len(out) == int(st["n_stars"]):
            break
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
        r = float(st["star_min_sep"])
        f = image_fwhm(img, cx, cy) if fmin > 0 else float("nan")
        if np.isfinite(f) and f < fmin:                    # sharper than diffraction allows: a hot pixel
            r = 3.0 * float(st["star_smooth_sigma"]) + 2.0
        else:
            out.append((cx, cy, pk / noise, pk))
        ya, yb, xa, xb = max(int(y - r), 0), min(int(y + r) + 1, ny), max(int(x - r), 0), min(int(x + r) + 1, nx)
        dy, dx = np.mgrid[ya:yb, xa:xb]
        disk = (dy - y) ** 2 + (dx - x) ** 2 <= r * r
        work[ya:yb, xa:xb][disk] = -np.inf
    return sorted(out, key=lambda t: t[0])


def find_apertures(img: np.ndarray, st: Dict, allowed: np.ndarray, split_y: float) -> List[Tuple[float, float, float, float]]:
    """Find one star image below and one above a detector Y (SX, then DX).

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Coadd in D (after any background subtraction), NaN at bad pixels.
    st : dict
        Settings of ``find_stars``.
    allowed : ndarray of bool, shape (ny, nx)
        Search region (``allowed_region``).
    split_y : float
        Detector Y, in the coadd's pixels, between the two apertures.

    Returns
    -------
    stars : list of (x, y, snr, peak)
        ``[SX, DX]`` as ``find_stars`` gives them, with ``NO_IMAGE`` for one that is missing; an empty list when both
        are.
    """
    yy = np.arange(img.shape[0])[:, None]
    one = dict(st, n_stars=1)
    out = []
    for half in (yy < split_y, yy >= split_y):
        f = find_stars(img, one, allowed & half)
        out.append(f[0] if f else NO_IMAGE)
    return out if any(q[2] > 0 for q in out) else []


def aperture_split(ys: Sequence[float], min_gap: float) -> float:
    """Detector Y between two groups of star-image Y positions.

    Parameters
    ----------
    ys : sequence of float
        Y positions of star images, pixels.
    min_gap : float
        Least distance between the two groups' centers, pixels.

    Returns
    -------
    split : float
        Midpoint of the two group centers (two-means, started at the 10th and 90th
        percentiles); NaN when there are fewer than 4 positions or the groups are closer than
        ``min_gap``.
    """
    y = np.asarray(ys, float)
    y = y[np.isfinite(y)]
    if y.size < 4:
        return float("nan")
    lo, hi = np.percentile(y, [10, 90])
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        a, b = y[y < mid], y[y >= mid]
        if not a.size or not b.size:
            return float("nan")
        nlo, nhi = float(np.median(a)), float(np.median(b))
        if nlo == lo and nhi == hi:
            break
        lo, hi = nlo, nhi
    return 0.5 * (lo + hi) if hi - lo >= min_gap else float("nan")


def image_fwhm(img: np.ndarray, x: float, y: float, half: int = 30) -> float:
    """FWHM of the star image at one position of a background-subtracted coadd.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Coadd after ``sub_background``, NaN at bad pixels.
    x, y : float
        Image position, pixels.
    half : int, default 30
        Half size of the square cut around it, pixels.

    Returns
    -------
    fwhm : float
        ``products.measure_fwhm`` of the cut minus its NaN-ignoring median, pixels; NaN when it
        cannot be measured.
        A width under 8 px is measured again on the 3 x 3 median of the cut, and that one is taken when it shows a
        star (a peak within 10 px, over 15 times the noise, 8 px or wider), so that a bad pixel on a star does not
        make it a hot pixel.
    """
    from .products import measure_fwhm
    ny, nx = img.shape
    xi, yi = int(round(x)), int(round(y))
    c = img[max(yi - half, 0):min(yi + half + 1, ny), max(xi - half, 0):min(xi + half + 1, nx)].astype(float)
    if not np.isfinite(c).any():
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c = c - np.nanmedian(c)
    f = measure_fwhm(c, r_max=half)
    if f is None or f < 8.0:                   # one bad pixel on a star looks like this: look again without single pixels
        d = np.nan_to_num(c, nan=0.0)
        n = np.isfinite(c).astype(float)
        d = ndimage.median_filter(np.where(n > 0, d, nblur(c, 2.0)), size=3)
        q = int(np.nanargmax(d))
        qy, qx = divmod(q, d.shape[1])
        noise = robust_sigma(np.diff(d, axis=1)[np.isfinite(np.diff(d, axis=1))])
        if np.hypot(qx - (xi - max(xi - half, 0)), qy - (yi - max(yi - half, 0))) < 10 and d[qy, qx] > 15 * noise:
            g = measure_fwhm(d, r_max=half)
            if g is not None and g >= 8.0:
                f = g
    return float("nan") if f is None else float(f)


def nod_groups_of(main: Sequence[Sequence[float]], pos_tol: float) -> List[int]:
    """Number an aperture's main positions by nod position.

    Parameters
    ----------
    main : sequence of (float, float, ...)
        Main positions, px.
    pos_tol : float
        Positions within twice this distance, px, are one nod position whose pointing changed.

    Returns
    -------
    group : list of int
        One number per main position, the same for positions that belong together.
    """
    group = list(range(len(main)))
    for a in range(len(main)):
        for b in range(a):
            if np.hypot(main[a][0] - main[b][0], main[a][1] - main[b][1]) <= 2 * pos_tol:
                old, new = group[a], group[b]
                group = [new if g == old else g for g in group]
    return group


def _refine_task(args) -> List[Tuple[int, float, float, float]]:
    """Measure the star of one aperture at one nod position in a block of time (worker).

    Parameters
    ----------
    args : tuple
        ``(stack_path, shape, bad_path, idx, bg, center, half, reach)``: the coadds, those for the background, the nod position (x, y),
        the half size of the box and how far from its center the star is searched, px.

    Returns
    -------
    res : list of (int, float, float, float)
        Coadd, x, y and peak, in the frame's px and ADU.
    """
    stack_path, shape, bad_path, idx, bg, center, half, reach = args
    mm = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    x0, y0 = max(int(center[0]) - half, 0), max(int(center[1]) - half, 0)
    box = (slice(y0, min(y0 + 2 * half, shape[1])), slice(x0, min(x0 + 2 * half, shape[2])))
    ref = np.median(np.stack([mm[(j,) + box] for j in bg]), axis=0)
    ok = np.isfinite(ref)
    if bad_path:
        ok &= ~np.load(bad_path, mmap_mode="r")[box]
    yy, xx = np.indices(ref.shape)
    near = np.hypot(yy + y0 - center[1], xx + x0 - center[0]) <= reach
    blur = lambda v, s: ndimage.gaussian_filter(v.astype(np.float32), s)          # noqa: E731
    wide, narrow = np.maximum(blur(ok, 6), 0.05), np.maximum(blur(ok, 3), 0.05)
    res = []
    for i in idx:
        d = np.where(ok, mm[(i,) + box] - ref, 0.0)
        d = np.where(ok, d - np.median(d[ok]), 0.0)
        s6, s3 = blur(d, 6) / wide, blur(d, 3) / narrow
        cy, cx = np.unravel_index(np.argmax(np.where(near, s6, -np.inf)), s6.shape)
        for _ in range(8):
            w = np.clip(s6 - 0.4 * s6[int(round(cy)), int(round(cx))], 0, None) * (np.hypot(yy - cy, xx - cx) <= 20)
            if w.sum() <= 0:
                break
            cy, cx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
        res.append((int(i), cx + x0, cy + y0, float(ndimage.map_coordinates(s3, [[cy], [cx]], order=1)[0])))
    return res


def refine(stack_path: str, shape: Tuple[int, int, int], bad_path: str, stars: Sequence[List], t_s: Sequence[float], st: Dict,
           split_y: Optional[float] = None, log=print) -> List[List]:
    """Measure the stars' positions and peaks again, over the background of the opposite nod.

    The first search subtracts one median of the whole sequence, which holds part of the star at every nod position, so its positions
    can be off by 10 px and its peaks too low.

    Parameters
    ----------
    stack_path, shape, bad_path
        As for ``run``.
    stars : sequence of list
        ``run``'s result.
    t_s : sequence of float
        Mid-time of every coadd, seconds.
    st : dict
        Settings of ``aperture_good``, ``star_search_r`` and ``workers``.
    split_y : float, optional
        Detector Y of the SX/DX split.
    log : callable, default print
        Progress output.

    Returns
    -------
    out : list of list
        A copy of ``stars`` with new x, y and peak wherever an image was found within ``star_search_r`` of a nod position. The background
        is the median of up to 40 coadds of the other nod positions, those nearest in time to each 5-minute block.
    """
    _, _, mains = aperture_good(stars, dict(st, loop_peak_min=None), split_y)
    out = [[tuple(q) for q in s] for s in stars]
    t = np.asarray(t_s, float)
    reach, tasks, which = float(st["star_search_r"]), [], []
    for k, main in enumerate(mains):
        group = nod_groups_of(main, float(st["pos_tol"]))
        centers = {}
        for g in set(group):
            m = np.array([c for c, q in zip(main, group) if q == g], float)
            centers[g] = tuple(np.average(m[:, :2], axis=0, weights=m[:, 2]))
        if len(centers) < 2:
            continue
        near = {g: [] for g in centers}
        for i, s in enumerate(stars):
            if len(s) > k and s[k][2] > 0:
                d = {g: np.hypot(s[k][0] - c[0], s[k][1] - c[1]) for g, c in centers.items()}
                g = min(d, key=d.get)
                if d[g] <= reach:
                    near[g].append(i)
        for g, c in centers.items():
            other = np.array(sorted(i for q in near if q != g for i in near[q]))
            mine = np.array(near[g])
            if not mine.size or other.size < 5:
                continue
            for b in np.unique(t[mine] // 300):
                idx = mine[t[mine] // 300 == b]
                bg = other[np.argsort(np.abs(t[other] - t[idx].mean()))[:40]]
                tasks.append((stack_path, tuple(shape), bad_path, idx.tolist(), bg.tolist(), c, int(reach) + 40, reach))
                which.append(k)
    moved = []
    with ProcessPoolExecutor(max_workers=max(1, min(int(st["workers"]), max(len(tasks), 1))), mp_context=mp.get_context("spawn")) as ex:
        for k, res in zip(which, ex.map(_refine_task, tasks)):
            for i, x, y, peak in res:
                q = list(out[i][k])
                moved.append(np.hypot(q[0] - x, q[1] - y))
                q[0], q[1], q[3] = x, y, peak
                out[i][k] = tuple(q)
    if moved:
        log(f"  stars: {len(moved)} images measured again over the opposite nod's background; moved by {np.median(moved):.1f} px "
            f"(median), {np.percentile(moved, 95):.1f} px (95%)")
    return out


def open_loop(t_s: Sequence[float], x: Sequence[float], y: Sequence[float], peak: Sequence[float], st: Dict) -> np.ndarray:
    """Find the images of one aperture at one nod position that were taken with the adaptive optics loop open.

    Before each nod the loop opens, the image broadens and the star drifts by 10 px or more, for about 10 s. After the nod it takes
    about 3 s to close.

    Parameters
    ----------
    t_s : sequence of float
        Mid-times, seconds, in order.
    x, y : sequence of float
        Star positions, px.
    peak : sequence of float
        Star peaks (``find_stars``), ADU.
    st : dict
        Settings ``loop_peak_min``, ``loop_offset_max``, ``loop_window_min``, ``loop_guard`` and ``bin_max_gap_s``.

    Returns
    -------
    bad : ndarray of bool, shape (n,)
        True where the peak is under ``loop_peak_min`` of the median within ``loop_window_min`` minutes, or the star is more than
        ``loop_offset_max`` px from the median position of its visit, and for the ``loop_guard`` images on each side of those in
        the same visit. A visit ends at a pause longer than ``bin_max_gap_s``. The medians hold as long as the loop is closed
        most of the time; where it is open for most of a visit, only the peak shows it.
    """
    t, x, y, peak = (np.asarray(v, float) for v in (t_s, x, y, peak))
    bad = np.zeros(t.size, bool)
    if not t.size:
        return bad
    win = 60.0 * float(st["loop_window_min"])
    for i in range(t.size):
        bad[i] = peak[i] < float(st["loop_peak_min"]) * np.median(peak[np.abs(t - t[i]) <= win])
    guard = int(st["loop_guard"])
    for v in np.split(np.arange(t.size), np.nonzero(np.diff(t) > float(st["bin_max_gap_s"]))[0] + 1):
        ref = v[~bad[v]] if (~bad[v]).any() else v
        bad[v] |= np.hypot(x[v] - np.median(x[ref]), y[v] - np.median(y[ref])) > float(st["loop_offset_max"])
        seen, core = bad[v].copy(), bad[v].copy()
        for g in range(1, guard + 1):
            core[g:] |= seen[:-g]
            core[:-g] |= seen[g:]
        bad[v] = core
    return bad


def aperture_good(stars: Sequence[List], st: Dict, split_y: float = None,
                  t_s: Optional[Sequence[float]] = None) -> Tuple[List[List[bool]], List[List[str]], List[List]]:
    """Decide which aperture images are good enough to reduce.

    Parameters
    ----------
    stars : sequence of list
        Per coadd, its star images (``run``): (x, y, snr, peak[, fwhm]).
    st : dict
        Settings ``n_stars``, ``nod_tol``, ``pos_tol``, ``main_pos_frac``, ``fwhm_max_ratio``,
        ``split_margin``, ``static_px``, ``static_snr_frac``, ``star_snr_frac``.
    split_y : float, optional
        Detector Y of the SX/DX split; None skips the split test.
    t_s : sequence of float, optional
        Mid-time of every coadd, seconds, for the open-loop test (``open_loop``); None skips it.

    Returns
    -------
    good : list of list of bool
        Per coadd, one flag per aperture.
    why : list of list of str
        Per coadd and aperture: "ok", "missing", "split" (at the split line), "fwhm" (broader
        than allowed), "faint" (peak S/N under ``star_snr_frac`` of the aperture's median: a noise peak in a coadd
        without the star), "fixed" (a field feature that does not move), "position" (away from
        every main position) or "loop" (``open_loop``). The first failing test is named, in that order.
    mains : list of list
        Per aperture, its main positions as [x, y, n_images]: running clusters (``nod_tol``) of
        the images that pass the split and FWHM tests, holding at least ``main_pos_frac`` of them.
    """
    nst = int(st["n_stars"])
    n = len(stars)
    why = [["missing"] * nst for _ in range(n)]
    mains: List[List] = []
    for k in range(nst):
        idx = [i for i in range(n) if len(stars[i]) >= nst and stars[i][k][2] > 0]      # S/N 0: NO_IMAGE
        pos = {i: np.array(stars[i][k][:2], float) for i in idx}
        fw = {i: (float(stars[i][k][4]) if len(stars[i][k]) > 4 and stars[i][k][4] is not None else float("nan"))
              for i in idx}
        finite = [v for v in fw.values() if np.isfinite(v)]
        fmed = float(np.median(finite)) if finite else float("nan")
        smed = float(np.median([stars[i][k][2] for i in idx])) if idx else 0.0
        for i in idx:
            if split_y is not None and abs(pos[i][1] - float(split_y)) <= float(st["split_margin"]):
                why[i][k] = "split"
            elif np.isfinite(fmed) and not (fw[i] <= float(st["fwhm_max_ratio"]) * fmed):
                why[i][k] = "fwhm"
            elif stars[i][k][2] < float(st.get("star_snr_frac") or 0.0) * smed:
                why[i][k] = "faint"
            else:
                why[i][k] = "ok"
        sharp = [i for i in idx if why[i][k] == "ok"]      # main positions from sharp images only
        centers, members = [], []
        for i in sharp:
            d = [float(np.hypot(*(pos[i] - c))) for c in centers]
            if d and min(d) <= float(st["nod_tol"]):
                j = int(np.argmin(d))
                members[j].append(i)
                centers[j] = np.median([pos[m] for m in members[j]], axis=0)
            else:
                centers.append(pos[i].copy())
                members.append([i])
        need = float(st["main_pos_frac"]) * max(len(sharp), 1)
        snr_med = float(np.median([stars[i][k][2] for i in sharp])) if sharp else 0.0
        main, static = [], []
        for j, m in enumerate(members):
            spread = float(np.max(np.std([pos[q] for q in m], axis=0))) if len(m) > 1 else 0.0
            faint = float(np.median([stars[q][k][2] for q in m])) < float(st["static_snr_frac"]) * snr_med
            if len(m) >= 3 and spread < float(st["static_px"]) and faint:
                static.append(j)              # a field feature: it does not move and is fainter than the star
            elif len(m) >= need:
                main.append((centers[j], len(m)))
        mains.append([[round(float(c[0]), 2), round(float(c[1]), 2), m] for c, m in main])
        for j in static:
            for i in members[j]:
                why[i][k] = "fixed"
        for i in sharp:
            if why[i][k] == "ok" and not any(np.hypot(*(pos[i] - c)) <= float(st["pos_tol"]) for c, _ in main):
                why[i][k] = "position"
        if t_s is not None and st.get("loop_peak_min") and main:
            group = nod_groups_of([c for c, _ in main], float(st["pos_tol"]))
            near = {i: group[int(np.argmin([np.hypot(*(pos[i] - c)) for c, _ in main]))] for i in sharp if why[i][k] == "ok"}
            for j in sorted(set(group)):
                ii = [i for i in sorted(near) if near[i] == j]
                for i, b in zip(ii, open_loop([t_s[i] for i in ii], [pos[i][0] for i in ii], [pos[i][1] for i in ii],
                                              [stars[i][k][3] for i in ii], st)):
                    if b:
                        why[i][k] = "loop"
    good = [[w == "ok" for w in row] for row in why]
    return good, why, mains


def _stars_task(args) -> List[Tuple[int, List]]:
    """Find the stars in a block of coadds (worker).

    Parameters
    ----------
    args : tuple
        ``(idxs, stack_path, shape, bad_path, allowed_path, bg_path, split_y, st)``;
        ``bg_path`` is "" for no background subtraction, ``split_y`` None for no aperture split.

    Returns
    -------
    res : list of (int, list)
        Coadd index and its ``find_stars`` result.
    """
    idxs, stack_path, shape, bad_path, allowed_path, bg_path, split_y, st = args
    mm = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    bad = np.load(bad_path) if bad_path else None
    allowed = np.load(allowed_path)
    bg = np.load(bg_path) if bg_path else None
    res = []
    for i in idxs:
        img = np.array(mm[i], dtype=np.float32)
        if bad is not None:
            img[bad] = np.nan
        if bg is not None:
            img = sub_background(img, bg, allowed)
        found = find_stars(img, st, allowed) if split_y is None else find_apertures(img, st, allowed, split_y)
        res.append((int(i), [tuple(f) + (image_fwhm(img, f[0], f[1]) if f[2] > 0 else float("nan"),) for f in found]))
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
        Settings (``find_stars``, ``allowed_region``), ``star_bg_n``, ``star_bg_seed``,
        ``aperture_split_y`` and ``workers``.
    log : callable, default print
        Progress output.

    Returns
    -------
    stars : list of list
        Per coadd, its ``find_stars`` result. ``allowed.npy`` (the search region) and, with
        ``star_bg_n`` > 0, ``star_bg.npy`` (the subtracted median) are written beside the stack,
        and with ``n_stars`` = 2 ``aperture_split.json`` (the split's Y and how it was set).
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
    allowed = allowed_region(med, st)
    allowed_path = os.path.join(os.path.dirname(stack_path), "allowed.npy")
    np.save(allowed_path, allowed)
    log(f"  stars: search region {100 * allowed.mean():.1f}% of the frame"
        + (f" (around {len(st['star_guess'])} guesses)" if st.get("star_guess") else ""))
    bg_path = ""
    nbg = min(int(st.get("star_bg_n") or 0), n)
    if nbg >= 3:
        rng = np.random.default_rng(int(st.get("star_bg_seed", 1)))
        draw = np.sort(rng.choice(n, nbg, replace=False))
        bgs = np.empty((nbg,) + tuple(shape[1:]), np.float32)
        for k, i in enumerate(draw):
            bgs[k] = mm[i]
            if bad is not None:
                bgs[k][bad] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bg = np.nanmedian(bgs, axis=0).astype(np.float32)
        del bgs
        bg_path = os.path.join(os.path.dirname(stack_path), "star_bg.npy")
        np.save(bg_path, bg)
        log(f"  stars: subtracting the median of {nbg} coadds drawn at random from {n}")
    else:
        log("  stars: no background subtraction (star_bg_n < 3 or too few coadds)")
    split_y = None
    if int(st["n_stars"]) == 2:
        how = "set"
        split_y = st.get("aperture_split_y")
        if split_y is None:
            bgm = np.load(bg_path) if bg_path else None
            ys = []
            for i in np.unique(np.linspace(0, n - 1, min(n, 24)).astype(int)):
                f = np.array(mm[i], dtype=np.float32)
                if bad is not None:
                    f[bad] = np.nan
                if bgm is not None:
                    f = sub_background(f, bgm, allowed)
                ys += [p[1] for p in find_stars(f, st, allowed)]
            split_y = aperture_split(ys, 2 * float(st["star_min_sep"]))
            how = f"from {len(ys)} images in {min(n, 24)} coadds"
        if not np.isfinite(split_y):
            del mm
            raise RuntimeError("stars: the star images do not fall in two groups in detector Y, so SX and DX "
                               "cannot be told apart; give --set aperture_split_y=<Y between them>, "
                               "or --set n_stars=1")
        split_y = float(split_y)
        with open(os.path.join(os.path.dirname(stack_path), "aperture_split.json"), "w") as fh:
            json.dump({"split_y": split_y, "how": how}, fh)
        log(f"  stars: SX below detector Y {split_y:.1f}, DX above ({how})")
    del mm
    blocks = [list(range(i, min(i + 16, n))) for i in range(0, n, 16)]
    out: List[List] = [[] for _ in range(n)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(st["workers"], len(blocks))), mp_context=ctx) as ex:
        for j, res in enumerate(ex.map(_stars_task, [(b, stack_path, shape, bad_path or None, allowed_path,
                                                      bg_path, split_y, st)
                                                     for b in blocks]), 1):
            for i, s in res:
                out[i] = s
            if j % 10 == 0 or j == len(blocks):
                log(f"  stars: {min(j * 16, n)}/{n} coadds")
    return out


def nod_positions(stars: Sequence[List], rows: Sequence[Dict], st: Dict) -> Tuple[List[int], List[Dict]]:
    """Group coadds into nod positions by the positions of all their star images.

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
        ``n_stars`` star images. A coadd joins a position when every one of its images is within
        ``nod_tol`` of that position's median image of the same aperture.
    table : list of dict
        Per nod position: ``nod``, ``n_coadds``, ``s1`` (median x, y of s1; SX with the
        aperture split) and, with two images, ``s2`` (DX), ``first_t_s`` and ``last_t_s``, ``offsets`` (the most common rounded
        offsets as JSON) and ``offsets_agree`` (share of its coadds with those offsets).
    """
    tol = float(st["nod_tol"])
    centers: List[np.ndarray] = []
    members: List[List[int]] = []
    label = [-1] * len(stars)
    for i, s in enumerate(stars):
        if len(s) < int(st["n_stars"]) or any(q[2] <= 0 for q in s[:int(st["n_stars"])]):
            continue
        nst = int(st["n_stars"])
        p = np.array([q[:2] for q in s[:nst]])
        d = [float(np.hypot(*(p - c).T).max()) for c in centers]
        if d and min(d) <= tol:
            j = int(np.argmin(d))
            members[j].append(i)
            centers[j] = np.median(np.array([[q[:2] for q in stars[m][:nst]] for m in members[j]]), axis=0)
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
