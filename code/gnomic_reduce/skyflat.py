"""Sky flat from the sequence's own level changes: each pixel's response to the sky, taken off before the background.

The pixels do not answer the sky alike, so when clouds change the level between a coadd and its background, the other nod
leaves the flat's pattern times the change: star-sized blobs, scratches and the rim of the field stop. The response is
measured from the same change: coadds of one nod, close in time but far apart in level, are subtracted in pairs, and the
slope of each pixel's difference against the level's is its response g (about 1). Every coadd is then brought to one level by taking off
g (L - L0), with L its own level and L0 the sequence's median (``LeveledStack``). The two frames of a pair hold the star in
the same place, and each pixel takes its slope from the nod whose stars are farther from it, so a star dimmed by the same clouds does not enter.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SLOPE, LEVEL = "sky_slope.npy", "sky_level.npy"
MIN_PAIRS = 24
ROWS = 100        # rows fitted at a time


class LeveledStack:
    """Coadds brought to one sky level, read like the memmap they come from.

    Parameters
    ----------
    stack : ndarray or memmap, shape (n, ny, nx)
        Coadds.
    slope : ndarray, shape (ny, nx)
        Response of every pixel to the sky level.
    dlev : ndarray, shape (n,)
        Each coadd's level less the common one, ADU; 0 where the level is not known.
    """

    def __init__(self, stack, slope: np.ndarray, dlev: np.ndarray):
        self.stack, self.slope, self.dlev = stack, slope, dlev
        self.shape, self.dtype = stack.shape, np.dtype(np.float32)

    def __getitem__(self, key) -> np.ndarray:
        """Read one coadd or a part of it.

        Parameters
        ----------
        key : int or tuple
            Coadd index, alone or followed by the indices of rows and columns.

        Returns
        -------
        img : ndarray of float32
            The leveled pixels.
        """
        i, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if not isinstance(i, (int, np.integer)):
            raise TypeError("LeveledStack is read one coadd at a time")
        return np.asarray(self.stack[i][rest], np.float32) - self.slope[rest] * np.float32(self.dlev[i])


def open_stack(stack_path: str, shape: Sequence[int], work: str = ""):
    """Open the coadds, leveled when the run holds a sky flat.

    Parameters
    ----------
    stack_path : str
        Coadd memmap, float32.
    shape : sequence of int
        Its shape (n, ny, nx).
    work : str, default ""
        Folder of ``build``'s files; "" opens the coadds as they are.

    Returns
    -------
    stack : memmap or LeveledStack
        The coadds.
    """
    mm = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    if not work:
        return mm
    lev = np.load(os.path.join(work, LEVEL))
    return LeveledStack(mm, np.load(os.path.join(work, SLOPE)), np.nan_to_num(lev - np.nanmedian(lev)))


def _levels(args) -> List[float]:
    """Measure the sky level of some coadds (worker).

    Parameters
    ----------
    args : tuple
        ``(stack_path, shape, ids, use_path)``: coadd memmap and shape, coadd indices, and the boolean map (``.npy``) of pixels to use.

    Returns
    -------
    lev : list of float
        Median over every 5th row and column, ADU.
    """
    stack_path, shape, ids, use_path = args
    mm = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    use = np.load(use_path)[::5, ::5]
    return [float(np.median(mm[i][::5, ::5][use])) for i in ids]


def choose_pairs(t_s: np.ndarray, lev: np.ndarray, ids: np.ndarray, n_pairs: int, max_dt: float) -> List[Tuple[int, int]]:
    """Pair coadds of one nod whose levels differ most.

    Parameters
    ----------
    t_s, lev : ndarray, shape (n,)
        Mid-time, seconds, and sky level, ADU, of every coadd.
    ids : ndarray of int
        Coadds of the nod, in time order.
    n_pairs : int
        Most pairs to return.
    max_dt : float
        Longest time between the two, seconds.

    Returns
    -------
    pairs : list of (int, int)
        Each coadd at most once, largest level change first.
    """
    cand = []
    for a, i in enumerate(ids):
        q = ids[a + 1:][t_s[ids[a + 1:]] - t_s[i] <= max_dt]
        if q.size:
            d = np.abs(lev[q] - lev[i])
            cand += [(float(d[b]), int(i), int(q[b])) for b in np.argsort(-d)[:10]]
    used, pairs = set(), []
    for d, i, j in sorted(cand, reverse=True):
        if i not in used and j not in used and len(pairs) < n_pairs:
            used |= {i, j}
            pairs.append((i, j))
    return pairs


def _fit_rows(args) -> Tuple[np.ndarray, np.ndarray]:
    """Fit the response in a band of rows (worker).

    Parameters
    ----------
    args : tuple
        ``(stack_path, shape, pairs, dl, y0, y1)``: coadd memmap and shape, the pairs, their level differences, ADU, and the rows.

    Returns
    -------
    slope, err : ndarray of float32, shape (y1 - y0, nx)
        Slope of the differences against the level's, through zero, with differences beyond 4 robust sigma left out in
        three rounds, and its standard error.
    """
    stack_path, shape, pairs, dl, y0, y1 = args
    mm = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    d = np.stack([mm[i, y0:y1].astype(np.float32) - mm[j, y0:y1] for i, j in pairs])
    x = np.asarray(dl, np.float32)[:, None, None]
    w = np.ones(d.shape, np.float32)
    for _ in range(4):
        sxx = np.maximum((w * x * x).sum(0), 1e-6)
        slope = (w * x * d).sum(0) / sxx
        r = np.abs(d - slope * x)
        sig = 1.4826 * np.median(r, axis=0) + 1e-6
        w = (r < 4 * sig).astype(np.float32)
    return slope.astype(np.float32), (sig / np.sqrt(sxx)).astype(np.float32)


def build(stack_path: str, shape: Sequence[int], t_s: np.ndarray, stars: Sequence[List], why: Sequence[List[str]],
          bad: Optional[np.ndarray], lit: Optional[np.ndarray], st: Dict, work: str, log=print) -> str:
    """Measure every coadd's sky level and every pixel's response to it.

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
        ``stars.aperture_good``'s verdicts; only coadds good in every aperture are paired.
    bad : ndarray of bool, shape (ny, nx), or None
        Bad pixels, left out of the level.
    lit : ndarray of bool, shape (ny, nx), or None
        Lit field (``background.lit_field``), over which the level is taken.
    st : dict
        Settings ``sky_flat_pairs``, ``sky_flat_min_step``, ``unstable_star_r`` and ``workers``.
    work : str
        Work folder.
    log : callable, default print
        Progress output.

    Returns
    -------
    work : str
        The folder, now with ``sky_level.npy`` (float64, shape (n,), ADU) and ``sky_slope.npy`` (float32, shape (ny, nx)). The slope
        is 0, which changes nothing, where the sky hardly changed: fewer than ``MIN_PAIRS`` pairs of a nod differing by ``sky_flat_min_step``.
    """
    n, ny, nx = (int(v) for v in shape)
    rad = float(st["unstable_star_r"])
    ok = np.array([i for i in range(n) if all(w == "ok" for w in why[i])], int)
    yy, xx = np.mgrid[:ny, :nx]
    # nods: coadds whose stars lie within the star radius of the group's first
    groups: List[List[int]] = []
    for i in ok:
        for g in groups:
            if all(np.hypot(a[0] - b[0], a[1] - b[1]) < rad for a, b in zip(stars[i], stars[g[0]])):
                g.append(int(i))
                break
        else:
            groups.append([int(i)])
    use = np.ones((ny, nx), bool) if lit is None else lit.copy()
    if bad is not None:
        use &= ~bad
    mid = [[(np.median([stars[i][q][0] for i in g]), np.median([stars[i][q][1] for i in g])) for q in range(len(stars[g[0]]))]
           for g in groups]
    for g, pos in zip(groups, mid):
        if len(g) >= 0.05 * ok.size:
            for x, y in pos:
                use &= (xx - x) ** 2 + (yy - y) ** 2 > rad * rad
    upath = os.path.join(work, "sky_level_pixels.npy")
    np.save(upath, use)
    nw = max(1, int(st["workers"]))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
        ids = [list(range(a, min(a + 50, n))) for a in range(0, n, 50)]
        lev = np.array([v for r in ex.map(_levels, [(stack_path, tuple(shape), b, upath) for b in ids]) for v in r])
        best = np.full((ny, nx), -1.0)
        slope, err = np.ones((ny, nx), np.float32), np.full((ny, nx), np.nan, np.float32)
        t_s = np.asarray(t_s, float)
        done = 0
        for g, pos in zip(groups, mid):
            pairs = [p for p in choose_pairs(t_s, lev, np.array(g), int(st["sky_flat_pairs"]), 300.0)
                     if abs(lev[p[0]] - lev[p[1]]) >= float(st["sky_flat_min_step"])]
            if len(pairs) < MIN_PAIRS:
                continue
            dl = [lev[i] - lev[j] for i, j in pairs]
            bands = [(stack_path, tuple(shape), pairs, dl, a, min(a + ROWS, ny)) for a in range(0, ny, ROWS)]
            res = list(ex.map(_fit_rows, bands))
            s, e = np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])
            far = np.min([np.hypot(xx - x, yy - y) for x, y in pos], axis=0)
            m = (far > best) & (far > rad)
            slope[m], err[m], best[m] = s[m], e[m], far[m]
            done += 1
            log(f"sky flat: nod at {[tuple(round(float(v)) for v in p) for p in pos]}: {len(pairs)} pairs, level changes "
                f"{np.min(np.abs(dl)):.0f} to {np.max(np.abs(dl)):.0f} ADU")
    if not done:
        log(f"sky flat: fewer than {MIN_PAIRS} pairs of a nod differ by {st['sky_flat_min_step']} ADU; none made")
        slope[:] = 0.0                                          # the coadds stay as they are
        np.save(os.path.join(work, LEVEL), lev)
        np.save(os.path.join(work, SLOPE), slope)
        return work
    f = use & np.isfinite(err)
    log(f"sky flat: {100 * np.mean(best[use] > 0):.1f}% of the field measured; response scatter {1.4826 * np.median(np.abs(slope[f] - np.median(slope[f]))):.4f}, "
        f"median error {np.median(err[f]):.4f}; sky level {np.nanpercentile(lev[ok], 5):.0f} to {np.nanpercentile(lev[ok], 95):.0f} ADU")
    np.save(os.path.join(work, LEVEL), lev)
    np.save(os.path.join(work, SLOPE), slope)
    return work
