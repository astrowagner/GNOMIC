"""Align, center, pre-clean, bin, clean and write each aperture's products with reduce_nomic.

The cut cubes (``background``) are split into chunks of ``chunk`` coadds in time order, as
reduce_nomic splits a night into chunks of ``frame_limit`` frames. Each chunk is aligned on a
Gaussian reference with the measured FWHM (``geometry.align_cube``), centered on its median
(``geometry.center_cube``), pre-cleaned, peak-scaled and pre-binned
(``pipeline.preclean_and_bin``). The chunks' results go to reduce_nomic's
``pipeline.write_cube_products``, which fills small NaN holes (``fill_small_holes``; the masked
parts of a cut stay NaN), runs the clean and writes every product under reduce_nomic's names with
``<dataset>_<side>`` as the prefix and cube number 1, or 1 and 2 for nods A and B (``split_nods``).
"""
from __future__ import annotations

import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from reduce_nomic import binning, geometry, idl
from reduce_nomic.idl import FixPix
from reduce_nomic.pipeline import preclean_and_bin, write_cube_products

from .background import clipped_mean
from .unstable import mask_cuts

KEEP_R = 60.0
"""float : unstable areas are kept within this many pixels of the star, for the alignment and the PSF."""


def measure_fwhm(img: np.ndarray, r_max: int = 60) -> Optional[float]:
    """FWHM of a star image from its azimuthal profile.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image with the star near its brightest pixel, background near 0.
    r_max : int, default 60
        Largest radius of the profile, pixels.

    Returns
    -------
    fwhm : float or None
        Twice the radius where the 1-px-bin azimuthal median falls to half the peak bin's,
        interpolated linearly; None when it never does within ``r_max``.
    """
    a = np.where(np.isfinite(img), img, np.nan)
    k = int(np.nanargmax(a))
    y, x = divmod(k, a.shape[1])
    yy, xx = np.indices(a.shape)
    rr = np.hypot(xx - x, yy - y)
    prof = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for r in range(r_max):
            sel = (rr >= r) & (rr < r + 1)
            prof.append(np.nanmedian(a[sel]))
    prof = np.array(prof)
    half = prof[0] / 2.0
    below = np.nonzero(prof < half)[0]
    if not below.size or below[0] == 0:
        return None
    j = below[0]
    f = (prof[j - 1] - half) / (prof[j - 1] - prof[j])
    return float(2.0 * (j - 1 + f + 0.5))


def star_fwhm(med: np.ndarray, floor: float) -> Optional[float]:
    """FWHM of the star at the center of a median cut, whatever bad pixels the cut holds.

    Parameters
    ----------
    med : ndarray, shape (2 r, 2 r)
        Median of some of an aperture's cuts.
    floor : float
        Smallest width that a star can have, pixels (``star_fwhm_min``).

    Returns
    -------
    fwhm : float or None
        ``measure_fwhm`` of the cut. When that is None, under ``floor`` or over 10% off the width of the 3 x 3 median of the central
        120 x 120 px, a bad or noisy pixel stands above the star: that width is then taken, None if it is under ``floor`` too.
    """
    f = measure_fwhm(med)
    r = med.shape[0] // 2
    h = min(60, r)
    c = med[r - h:r + h, r - h:r + h]
    ok = np.isfinite(c)
    g = measure_fwhm(np.where(ok, ndimage.median_filter(np.where(ok, c, 0.0), size=3), np.nan), r_max=h)
    if g is not None and g < floor:
        g = None
    if f is None or f < floor or (g is not None and abs(f - g) > 0.1 * g):
        f = g
    return f


def reference(radius: int, fwhm: float) -> np.ndarray:
    """Gaussian align reference with its maximum at (radius, radius).

    Parameters
    ----------
    radius : int
        Half size of the cut.
    fwhm : float
        FWHM, pixels.

    Returns
    -------
    ref : ndarray, shape (2 radius, 2 radius)
        ``idl.psf_gaussian`` centered on pixel (radius, radius), as reduce_nomic's
        ``gaussian_reference`` puts its maximum.
    """
    return idl.psf_gaussian(2 * radius, fwhm, centroid=(radius, radius))


def bin_groups(t: Sequence[float], n: int, max_gap: float) -> List[np.ndarray]:
    """Group a chunk's coadds for binning without bridging a pause.

    Parameters
    ----------
    t : sequence of float
        Mid-times, seconds, in order.
    n : int
        Coadds per bin (``prebin``).
    max_gap : float
        A longer step in time, seconds, starts a new bin.

    Returns
    -------
    groups : list of ndarray of int
        Positions in ``t``. Each stretch without such a pause is split into round(length / n) bins, at
        least one, of sizes that differ by at most one.
    """
    t = np.asarray(t, float)
    out = []
    for seg in np.split(np.arange(t.size), np.nonzero(np.diff(t) > max_gap)[0] + 1):
        if seg.size:
            out += np.array_split(seg, max(1, int(round(seg.size / n))))
    return out


@contextmanager
def bins_without_gaps(t_mid: Optional[Sequence[float]], max_gap: Optional[float], min_share: float = 0.0):
    """Make reduce_nomic's pre-binning keep to ``bin_groups``, inside a ``with`` block.

    Parameters
    ----------
    t_mid : sequence of float or None
        Mid-time of every coadd of the chunk, seconds.
    max_gap : float or None
        ``bin_max_gap_s``. With either None, reduce_nomic's own bins are kept.
    min_share : float, default 0
        ``bin_min_share``: a binned pixel with sky in a smaller share of its coadds becomes NaN. Masked areas keep their
        place on the detector while the star moves, and the background level differs from coadd to coadd, so a median
        over changing subsets has steps along their edges.

    Yields
    ------
    None
        Within the block ``reduce_nomic.binning.prebin`` bins each group by itself, with its own median,
        angle and exposure sums.
    """
    if t_mid is None or max_gap is None:
        yield
        return
    old = binning.prebin

    def prebin(cube, angles, exptimes, st, index=None):
        """``binning.prebin`` over ``bin_groups``."""
        idx = np.arange(cube.shape[0]) if index is None else np.asarray(index, dtype=int)
        n = int(round(st["prebin"]))
        if n <= 1:
            return old(cube, angles, exptimes, st, index)
        a, e = np.asarray(angles, float), np.asarray(exptimes, float)
        res = []
        for g in bin_groups(np.asarray(t_mid, float)[idx], n, float(max_gap)):
            clip = st["prebin_type"] == "clip"
            b = old(cube, a[g], e[g], {**st, "prebin": max(2, g.size), "prebin_type": "mean" if clip else st["prebin_type"]}, index=idx[g])
            if clip and g.size > 2:
                b[0][0] = clipped_mean(cube[idx[g]], float(st["prebin_clip"]))
            if min_share > 0:
                have = np.zeros(cube.shape[1:], int)
                for i in idx[g]:
                    have += np.isfinite(cube[i])
                b[0][0][have < min_share * g.size] = np.nan
            res.append(b)
        return tuple(np.concatenate([r[q] for r in res]) for q in range(3))

    binning.prebin = prebin
    try:
        yield
    finally:
        binning.prebin = old


def _chunk(args) -> Dict:
    """Align, center, pre-clean and pre-bin one chunk of one aperture (worker).

    Parameters
    ----------
    args : tuple
        ``(c, cut_path, n_all, rows_idx, ang, exp, coa, ref, st, cn)``: chunk index, cut memmap and
        its length, the chunk's coadd indices, their angles (degrees), exposures (seconds) and
        frame counts, the align reference, the settings and the cube number.

    Returns
    -------
    res : dict
        The chunk result that ``write_cube_products`` takes (as reduce_nomic's
        ``_chunk_task``), plus ``shifts``.
    """
    c, cut_path, n_all, rows_idx, ang, exp, coa, ref, st, cn = args
    r = int(st["radius"])
    mm = np.memmap(cut_path, np.float32, "r", shape=(n_all, 2 * r, 2 * r))
    cube = np.array(mm[np.asarray(rows_idx)], dtype=np.float32)
    del mm
    if st.get("_unstable"):
        path, cut0, xy = st["_unstable"]
        cube = mask_cuts(cube, cut0, xy, np.load(path), KEEP_R)
    aligned, shifts = geometry.align_cube(cube, st, ref=ref)
    rng = np.random.default_rng([int(st["seed"]), c, 1])
    diag: Dict = {}
    base = {"chunk": c, "cn": cn, "shifts": shifts.tolist()}
    try:
        centered, center = geometry.center_cube(aligned, st, rng, diag=diag)
    except geometry.CenterFailed as err:
        return dict(base, n_in=int(aligned.shape[0]), bad=list(range(aligned.shape[0])), center=None,
                    center_idl=None, center_gauss=None, center_used=None, dropped=str(err), corrs=[],
                    noises=[], peaks=[], binned=None, angles=[], exptimes=[], coadds=[])
    with bins_without_gaps(st.get("_t_mid"), st.get("bin_max_gap_s"), float(st.get("bin_min_share") or 0.0)):
        out = preclean_and_bin(centered, np.asarray(ang), np.asarray(exp), np.asarray(coa), st, cn)
    res = dict(base, n_in=out["n_in"], bad=out["bad"], center=list(center), center_idl=diag.get("center_idl"),
               center_gauss=diag.get("center_gauss"), center_used=diag.get("center_used"), dropped=None,
               corrs=out["corrs"], noises=out["noises"], peaks=out["peaks"])
    res.update(binned=out["binned"], angles=out["angles"], exptimes=out["exptimes"], coadds=out["coadds"])
    return res


def fill_small_holes(frame: np.ndarray, max_px: int = 100) -> np.ndarray:
    """Fill a binned frame's small NaN holes and leave its masked regions NaN.

    Parameters
    ----------
    frame : ndarray, shape (ny, nx)
        Binned frame.
    max_px : int, default 100
        Largest connected NaN region that counts as a hole, px. A larger one was masked on purpose
        (``background.cut_mask``) and holds no sky.

    Returns
    -------
    out : ndarray, shape (ny, nx)
        A copy, the holes filled with reduce_nomic's ``FixPix`` from the pixels around them.
    """
    out = np.array(frame, copy=True)
    lab, n = ndimage.label(~np.isfinite(out))
    if n == 0:
        return out
    size = np.bincount(lab.ravel())
    for j, box in enumerate(ndimage.find_objects(lab), 1):
        if size[j] > max_px:
            continue
        win = tuple(slice(max(b.start - 12, 0), b.stop + 12) for b in box)
        sub = frame[win]
        ok = np.isfinite(sub)
        if not ok.any():
            continue
        hole = lab[win] == j
        out[win][hole] = FixPix(ok.astype(np.uint8)).apply(np.array(sub, copy=True))[hole]
    return out


@contextmanager
def small_holes_only():
    """Make reduce_nomic's product writer fill small holes only, inside a ``with`` block.

    Yields
    ------
    None
        Within the block ``reduce_nomic.binning.replace_interior_nans`` is ``fill_small_holes``.
        reduce_nomic's own version fills every NaN inside the outermost good rows and columns,
        which would put interpolated values into the masked parts of a cut.
    """
    from reduce_nomic import binning
    old = binning.replace_interior_nans
    binning.replace_interior_nans = fill_small_holes
    try:
        yield
    finally:
        binning.replace_interior_nans = old


def split_chunks(use: Sequence[int], k: int) -> List[List[int]]:
    """Cut a list of coadds into chunks.

    Parameters
    ----------
    use : sequence of int
        Coadd indices, in time order.
    k : int
        Coadds per chunk (``chunk``).

    Returns
    -------
    chunks : list of list of int
        Consecutive pieces of ``use``, each coadd in exactly one. A last piece shorter than ``k // 4`` is joined to the
        one before it.

    Raises
    ------
    RuntimeError
        When the pieces do not add up to ``use``.
    """
    # Before 2026-12-26 this was ``chunks[-2] += chunks.pop()``, which writes the joined chunk over the third-last one:
    # with 3 or more chunks and a short last one, k coadds were lost and the last ones used twice.
    chunks = [list(use[i:i + k]) for i in range(0, len(use), k)]
    if len(chunks) > 1 and len(chunks[-1]) < k // 4:
        tail = chunks.pop()
        chunks[-1].extend(tail)
    if [i for c in chunks for i in c] != list(use):
        raise RuntimeError("split_chunks: the chunks do not add up to the coadds")
    return chunks


def run_side(side: str, cut_path: str, n_all: int, use: Sequence[int], rows: Sequence[Dict], st: Dict,
             out_dir: str, prefix: str, log=print, cn: int = 1, unstable: Optional[Tuple] = None) -> Dict:
    """Make one aperture's products.

    Parameters
    ----------
    side : str
        Aperture name (s1, s2, ...).
    cut_path : str
        Its cut memmap, float32 (n_all, 2 radius, 2 radius).
    n_all : int
        Rows in the memmap (all coadds).
    use : sequence of int
        Coadds to reduce, in time order (processed, with a finite angle).
    rows : sequence of dict
        Coadd rows with ``angle``, ``exptime_s`` and ``n``.
    st : dict
        Settings (reduce_nomic's and ``chunk``, ``fwhm_px``, ``workers``).
    out_dir : str
        Output folder.
    prefix : str
        Product prefix, ``<dataset>_<side>``.
    log : callable, default print
        Progress output.
    cn : int, default 1
        Cube number in the product names: 1, or with ``split_nods`` 1 for nod A and 2 for nod B.
    unstable : tuple, optional
        ``(path, cut0, xy)``: the map of unstable areas (``unstable.build``) and, per coadd of the run, the cut's origin
        and the star's position; those areas become NaN, except within ``KEEP_R`` of the star.

    Returns
    -------
    summary : dict
        ``write_cube_products``' summary, plus ``fwhm_px`` (used), ``fwhm_measured``, ``chunks``
        (first and last coadd of each) and ``kept_coadds`` (the coadds the pre-clean kept, in the
        order they were binned, by ``bin_groups`` within each chunk).
    """
    if cn != 1:                                  # reduce_nomic keeps thresholds per cube; both nods use cube 1's
        st = {**st, **{q[:-1] + str(cn): v for q, v in st.items() if q.endswith("_1")}}
    r = int(st["radius"])
    mm = np.memmap(cut_path, np.float32, "r", shape=(n_all, 2 * r, 2 * r))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.asarray(mm[np.asarray(use[:min(len(use), 50)])]), axis=0)
    del mm
    fwhm_m = star_fwhm(med, float(st.get("star_fwhm_min") or 0.0))
    if fwhm_m is None and not st["fwhm_px"]:
        raise RuntimeError(f"{side}: the star's FWHM cannot be measured in the median of the first coadds; set fwhm_px")
    fwhm = float(st["fwhm_px"] or fwhm_m)
    log(f"  {side}: FWHM measured {fwhm_m if fwhm_m is None else round(fwhm_m, 2)} px, used {fwhm:.2f} px")
    ref = reference(r, fwhm)
    k = int(st["chunk"])
    chunks = split_chunks(use, k)
    tasks = [(c, cut_path, n_all, ch, [rows[i]["angle"] for i in ch], [rows[i]["exptime_s"] for i in ch],
              [rows[i]["n"] for i in ch], ref, dict(st, _t_mid=[rows[i]["t_mid_s"] for i in ch],
                                                 _unstable=unstable and (unstable[0], [unstable[1][i] for i in ch], [unstable[2][i] for i in ch])), cn) for c, ch in enumerate(chunks)]
    ctx = mp.get_context("spawn")
    res: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max(1, min(st["workers"], len(tasks))), mp_context=ctx) as ex:
        for j, rr in enumerate(ex.map(_chunk, tasks), 1):
            res.append(rr)
            log(f"  {side}: chunk {j}/{len(tasks)}: {rr['n_in']} coadds, {len(rr['bad'])} pre-clean rejects"
                + (f", dropped: {rr['dropped']}" if rr["dropped"] else ""))
    with small_holes_only():
        summ = write_cube_products(res, cn, st, out_dir, prefix, side)
    by_c = {rr["chunk"]: set(rr["bad"]) for rr in res}
    summ["kept_coadds"] = [int(ch[j]) for c, ch in enumerate(chunks) for j in range(len(ch)) if j not in by_c[c]]
    summ["fwhm_px"] = fwhm
    summ["fwhm_measured"] = fwhm_m
    summ["chunks"] = [[int(ch[0]), int(ch[-1])] for ch in chunks]
    return summ
