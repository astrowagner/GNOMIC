"""Background subtraction from the other nod position, then destriping, bad-pixel fill and cut.

This stage replaces reduce_nomic's chop subtraction and sky rounds. It works per aperture: an
aperture's image is reduced only where it is good (``stars.aperture_good``), and its background
is chosen from where that aperture's star is, whatever the other aperture is doing. For each
coadd and good aperture:

1. **Background.** ``bg_mode = "nod"``: the per-pixel median of the ``bg_n`` coadds nearest in
   time in which this aperture's image is good and lies more than 2 x ``star_mask_radius`` from
   its image here, and no image of theirs lies that close to it, at least ``bg_min_gap`` files
   away and within ``bg_max_dt_min`` minutes, with each background coadd's own star images
   masked (NaN) within ``star_mask_radius``. Where both apertures get the same background
   coadds, the frame is processed once. ``bg_mode = "spatial"`` (no nods): the coadd blurred with a Gaussian of
   sigma ``bg_spatial_sigma``, its stars masked, by normalized convolution.
2. **Destriping** (``destripe``): a detector X column within one quadrant is one row as read
   (``layout``), so each column of each quadrant has its median subtracted, over good pixels
   outside every star image of this coadd and of its background coadds.
3. **Bad pixels** become NaN, then are filled with reduce_nomic's ``FixPix`` (``fixpix``),
   whose neighbor lists are built once per run for the dataset's bad-pixel map.
4. **Cut**: a square of 2 x ``radius`` pixels around each star image (s1, s2, ...), rounded to
   whole pixels, NaN outside the frame, into one memory-mapped cube per aperture.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .badpix import robust_sigma
from .stars import nblur

_G: Dict = {}


def choose_background(i: int, k: int, t_s: np.ndarray, file_k: np.ndarray, good: Sequence[Sequence[bool]],
                      stars: Sequence[List], st: Dict) -> List[int]:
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
        Settings ``bg_n``, ``bg_min_gap``, ``bg_max_dt_min``, ``star_mask_radius``.

    Returns
    -------
    js : list of int
        Up to ``bg_n`` coadd indices, nearest in time first: coadds whose aperture-k image is
        good and more than 2 x ``star_mask_radius`` from this one's, with no image of theirs
        that close to it. Empty when this image is not good or none qualifies.
    """
    if not good[i][k]:
        return []
    sep = 2.0 * float(st["star_mask_radius"])
    dt = np.abs(t_s - t_s[i])
    order = np.argsort(dt, kind="stable")
    mine = np.array(stars[i][k][:2], float)
    out = []
    for j in order:
        if dt[j] > 60.0 * float(st["bg_max_dt_min"]):
            break
        if j == i or not good[j][k] or abs(int(file_k[j]) - int(file_k[i])) < int(st["bg_min_gap"]):
            continue
        theirs = np.array([s[:2] for s in stars[j]], float)
        if np.hypot(theirs[:, 0] - mine[0], theirs[:, 1] - mine[1]).min() <= sep:
            continue
        out.append(int(j))
        if len(out) >= int(st["bg_n"]):
            break
    return out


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


def destripe(img: np.ndarray, exclude: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Subtract each readout row's median, per quadrant.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Background-subtracted coadd in D, NaN at bad pixels. Changed in place.
    exclude : ndarray of bool, shape (ny, nx)
        Pixels left out of the medians (star images).
    quads : ndarray of int, shape (ny, nx)
        Readout quadrant of each pixel (``layout.quadrant_map``, cut to the frame).

    Returns
    -------
    img : ndarray
        The same array: in every quadrant, each detector X column (one row as read) minus its
        NaN-ignoring median over the quadrant's pixels not in ``exclude``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for q in np.unique(quads):
            inq = quads == q
            ys = np.nonzero(inq.any(axis=1))[0]
            xs = np.nonzero(inq.any(axis=0))[0]
            sl = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
            block = img[sl]
            use = np.where(exclude[sl] | ~inq[sl], np.nan, block)
            med = np.nanmedian(use, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            block -= np.where(inq[sl], med[None, :], 0.0).astype(block.dtype)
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


def _init(stack_path, shape, bad_path, quads_path, fixpix_path, cut_paths, st):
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

    Returns
    -------
    None
        Fills the module's ``_G``.
    """
    r = int(st["radius"])
    _G["stack"] = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    _G["bad"] = np.load(bad_path) if bad_path else None
    _G["quads"] = np.load(quads_path)
    _G["fix"] = None
    if fixpix_path:
        with open(fixpix_path, "rb") as fh:
            _G["fix"] = pickle.load(fh)
    _G["cuts"] = [np.memmap(p, np.float32, "r+", shape=(shape[0], 2 * r, 2 * r)) for p in cut_paths]
    _G["st"] = st


def subtract_one(i: int, js: Sequence[int], stars: Sequence[List], st: Dict, stack, bad, quads, fix) -> Tuple[np.ndarray, Dict]:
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

    Returns
    -------
    sub : ndarray of float32, shape (ny, nx)
        The processed coadd.
    diag : dict
        ``resid_sigma`` (robust sigma of the subtracted coadd outside star images, before the
        fill, ADU) and ``n_bg``.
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
    else:
        frames = []
        others = []
        for j in js:
            f = np.array(stack[j], dtype=np.float32)
            cj = [s[:2] for s in stars[j]]
            others += cj
            f[disk_mask(shape, cj, rad)] = np.nan
            frames.append(f)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bg = np.nanmedian(np.stack(frames), axis=0) if len(frames) > 1 else frames[0]
        sub = img - bg
    if bad is not None:
        sub[bad] = np.nan
    excl = disk_mask(shape, centers + others, rad)
    if st["destripe"]:
        destripe(sub, excl, quads)
    v = sub[~excl]
    diag = {"resid_sigma": robust_sigma(v[::7]), "n_bg": len(js) if st["bg_mode"] != "spatial" else 0}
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
        saved = False
        for k, c in enumerate(_G["cuts"]):
            js = jss[k]
            if why[k] != "ok" or (st["bg_mode"] != "spatial" and not js):
                row["status_sides"].append(why[k] if why[k] != "ok" else "no background")
                row["cut0"].append(None)
                row["resid_sigma_sides"].append(float("nan"))
                c[i] = np.nan
                continue
            key = tuple(js)
            if key not in done:
                done[key] = subtract_one(i, js, stars, st, _G["stack"], _G["bad"], _G["quads"], _G["fix"])
            sub, diag = done[key]
            x, y = stars[i][k][:2]
            c[i], x0, y0 = cut(sub, x, y, r)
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
        bad: Optional[np.ndarray], quads: np.ndarray, st: Dict, work: str, log=print) -> Tuple[List[str], List[Dict]]:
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
        Work folder: ``cut_<side>.f32`` memmaps, ``fixpix.pkl``, ``check_sub_<idx>.npy``.
    log : callable, default print
        Progress output.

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
    t_s = np.array([rw["t_mid_s"] for rw in rows])
    file_k = np.array([rw["file"] for rw in rows])
    nk = int(st["n_stars"])
    good = [[w == "ok" for w in why[i]] for i in range(n)]
    bgs = [[choose_background(i, k, t_s, file_k, good, stars, st) if st["bg_mode"] != "spatial" else []
            for k in range(nk)] for i in range(n)]
    for k in range(nk):
        nb = sum(1 for i in range(n) if good[i][k] and not bgs[i][k] and st["bg_mode"] != "spatial")
        log(f"  background: {st['sides'][k]}: {sum(g[k] for g in good)} good images, {nb} without a background")
    anyg = [i for i in range(n) if any(good[i])]
    keep_full = {i: os.path.join(work, f"check_sub_{i:05d}.npy") for i in (anyg[:1] + anyg[len(anyg) // 2:len(anyg) // 2 + 1])}
    blocks = [list(range(a, min(a + 8, n))) for a in range(0, n, 8)]
    tasks = [([(i, list(why[i]), bgs[i]) for i in b], stars, {i: keep_full[i] for i in b if i in keep_full}) for b in blocks]
    diag: List[Dict] = [None] * n
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(st["workers"], len(tasks))), mp_context=ctx,
                             initializer=_init,
                             initargs=(stack_path, shape, bad_path, quads_path, fixpix_path, cut_paths, st)) as ex:
        for j, res in enumerate(ex.map(_task, tasks), 1):
            for d in res:
                diag[d["idx"]] = d
            if j % 10 == 0 or j == len(tasks):
                log(f"  background: {min(j * 8, n)}/{n} coadds")
    return cut_paths, diag
