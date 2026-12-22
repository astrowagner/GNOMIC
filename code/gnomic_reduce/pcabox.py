"""PCA background in a box around each nod position, from the opposite nod's coadds.

For each aperture k and each of its main positions p (``stars.aperture_good``'s ``mains``), a
library is cut from every coadd in which aperture k's image is good and no star image comes
near the box: a square of half size ``radius`` + ``pos_tol`` centered on p. Those coadds see
sky where the star sits in the target, so they are the opposite nod's frames (here the whole
sequence; a target uses those within ``bg_pca_window_min`` minutes, or all when it is 0).

The fit uses only the box's pixels that are lit (``background.fit_region``: the lit field away
from its edges, less the crossed field stops), on aperture k's side of the stops
(``background.lobe_rows``), on good pixels and farther than ``bg_fit_rin`` + ``pos_tol`` from
p, so that the target's own star image stays out of the fit wherever it sits within ``pos_tol``
of p. The target's box is modeled as the library's mean, plus an offset b, plus its first
``bg_pca_k`` principal components, fitted by least squares over those pixels, and the model is
then rebuilt over the whole box from the same library: the stars and the unlit or crossed-stop
regions are masked in the fit, not in the model.

Each library's products are written once (``build``) and opened read-only by every worker:
the library box cube, its fit-pixel matrix, their Gram matrix and row sums. With them a target
needs only one product of the fit-pixel matrix with its own fit pixels, an eigendecomposition
of the windowed Gram matrix (at most the library size squared) and one weighted sum of the
library boxes (``PcaBox.model``).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .background import disk_mask, lobe_rows


def plan(stars: Sequence[List], why: Sequence[List[str]], mains: Sequence[List], st: Dict,
         shape: Tuple[int, int]) -> List[Dict]:
    """List the libraries: one per aperture and main position.

    Parameters
    ----------
    stars : sequence of list
        Star images per coadd: (x, y, ...).
    why : sequence of list of str
        Per coadd and aperture, ``stars.aperture_good``'s verdict ("ok" = good).
    mains : sequence of list
        Per aperture, its main positions [x, y, images].
    st : dict
        Settings ``radius``, ``pos_tol`` and ``star_mask_radius``.
    shape : tuple of int
        Frame (ny, nx).

    Returns
    -------
    libs : list of dict
        Per library: ``k`` (aperture), ``p`` (main position index), ``center`` [x, y] (rounded
        main position), ``half`` (box half size, px), ``members`` (coadd indices in time
        order) and ``targets`` (coadds whose aperture-k image is good and nearest this
        position).
    """
    half = int(st["radius"]) + int(round(float(st["pos_tol"])))
    keep_out = half + float(st["star_mask_radius"])
    n = len(stars)
    libs = []
    for k, ms in enumerate(mains):
        cen = [(float(m[0]), float(m[1])) for m in ms]
        for p, (cx, cy) in enumerate(cen):
            cx, cy = int(round(cx)), int(round(cy))
            members, targets = [], []
            for j in range(n):
                if why[j][k] != "ok":
                    continue
                xy = np.array([s[:2] for s in stars[j]], float)
                d = [np.hypot(xy[k, 0] - c[0], xy[k, 1] - c[1]) for c in cen]
                if int(np.argmin(d)) == p:
                    targets.append(j)
                cheb = np.max(np.abs(xy - np.array([cx, cy], float)), axis=1)
                if np.all(cheb > keep_out):
                    members.append(j)
            libs.append({"k": k, "p": p, "center": [cx, cy], "half": half, "members": members, "targets": targets})
    return libs


def _box(img: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    """A 2 half x 2 half box of an image centered on (cx, cy), NaN outside the image.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image.
    cx, cy : int
        Center, px.
    half : int
        Half size, px.

    Returns
    -------
    box : ndarray of float32, shape (2 half, 2 half)
        box[half, half] is img[cy, cx].
    """
    ny, nx = img.shape
    out = np.full((2 * half, 2 * half), np.nan, np.float32)
    y0, x0 = cy - half, cx - half
    ya, yb, xa, xb = max(y0, 0), min(y0 + 2 * half, ny), max(x0, 0), min(x0 + 2 * half, nx)
    if ya < yb and xa < xb:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out


def fit_mask(lib: Dict, region: np.ndarray, bad: Optional[np.ndarray], st: Dict) -> np.ndarray:
    """The box pixels a library's fit uses.

    Parameters
    ----------
    lib : dict
        A library from ``plan``.
    region : ndarray of bool, shape (ny, nx)
        ``background.fit_region``.
    bad : ndarray of bool, shape (ny, nx), or None
        Bad pixels.
    st : dict
        Settings ``bg_fit_rin``, ``pos_tol`` and ``bg_exclude_y``.

    Returns
    -------
    mask : ndarray of bool, shape (2 half, 2 half)
        Lit (``region``), on the aperture's side of the crossed field stops, good, inside the
        frame, and farther than ``bg_fit_rin`` + ``pos_tol`` from the box center.
    """
    cx, cy = lib["center"]
    h = lib["half"]
    ny, nx = region.shape
    reg = _box(region.astype(np.float32), cx, cy, h) > 0.5
    rows = _box(np.repeat(lobe_rows(ny, cy, st)[:, None], nx, 1).astype(np.float32), cx, cy, h) > 0.5
    good = np.ones((2 * h, 2 * h), bool) if bad is None else _box((~bad).astype(np.float32), cx, cy, h) > 0.5
    far = ~disk_mask((2 * h, 2 * h), [(h, h)], float(st["bg_fit_rin"]) + float(st["pos_tol"]))
    return reg & rows & good & far


def _fill(args) -> int:
    """Copy one chunk of coadds into the library box cubes (worker).

    Parameters
    ----------
    args : tuple
        ``(stack_path, shape, folder, libs, js)``: coadd memmap and its shape (n, ny, nx), the
        library folder, the libraries (``plan``) and the coadd indices of this chunk.

    Returns
    -------
    count : int
        Boxes written.
    """
    stack_path, shape, folder, libs, js = args
    stack = np.memmap(stack_path, np.float32, "r", shape=tuple(shape))
    cubes = []
    for q, lib in enumerate(libs):
        h = lib["half"]
        cubes.append(np.memmap(os.path.join(folder, f"lib{q}_box.f32"), np.float32, "r+",
                               shape=(len(lib["members"]), 2 * h, 2 * h)))
    where = [{j: r for r, j in enumerate(lib["members"])} for lib in libs]
    count = 0
    for j in js:
        img = None
        for q, lib in enumerate(libs):
            r = where[q].get(j)
            if r is None:
                continue
            if img is None:
                img = np.asarray(stack[j], dtype=np.float32)
            cubes[q][r] = _box(img, lib["center"][0], lib["center"][1], lib["half"])
            count += 1
    for c in cubes:
        c.flush()
    return count


def build(stack_path: str, shape: Tuple[int, int, int], libs: List[Dict], region: np.ndarray,
          bad: Optional[np.ndarray], st: Dict, folder: str, workers: int = 1, log=print) -> None:
    """Write every library's products to a folder.

    Parameters
    ----------
    stack_path : str
        Coadd memmap.
    shape : tuple of int
        Its shape (n, ny, nx).
    libs : list of dict
        Libraries (``plan``).
    region : ndarray of bool, shape (ny, nx)
        ``background.fit_region``.
    bad : ndarray of bool, shape (ny, nx), or None
        Bad pixels.
    st : dict
        Settings (``fit_mask``).
    folder : str
        Output folder; must not hold libraries yet.
    workers : int, default 1
        Processes that copy the boxes.
    log : callable, default print
        Progress output.

    Returns
    -------
    None
        Writes, per library q: ``lib<q>_box.f32`` (members, 2 half, 2 half; NaN outside the
        frame), ``lib<q>_fit.f32`` (members, fit pixels; NaN set to 0), ``lib<q>_mask.npy``
        (the fit mask), ``lib<q>_gram.npy`` (float64 Gram matrix of the fit pixels),
        ``lib<q>_sum.npy`` (fit-pixel row sums), and ``libs.json`` (``plan``'s list).
    """
    os.makedirs(folder, exist_ok=True)
    if os.path.exists(os.path.join(folder, "libs.json")):
        raise FileExistsError(os.path.join(folder, "libs.json"))
    for q, lib in enumerate(libs):
        h = lib["half"]
        np.memmap(os.path.join(folder, f"lib{q}_box.f32"), np.float32, "w+",
                  shape=(max(len(lib["members"]), 1), 2 * h, 2 * h)).flush()
    n = shape[0]
    chunks = [list(range(a, min(a + 16, n))) for a in range(0, n, 16)]
    tasks = [(stack_path, shape, folder, libs, c) for c in chunks]
    done = 0
    if workers <= 1:
        results = map(_fill, tasks)
        ex = None
    else:
        ex = ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn"))
        results = ex.map(_fill, tasks)
    try:
        for k, c in enumerate(results, 1):
            done += c
            if k % 20 == 0 or k == len(tasks):
                log(f"  pca libraries: {min(k * 16, n)}/{n} coadds read, {done} boxes")
    finally:
        if ex is not None:
            ex.shutdown()
    for q, lib in enumerate(libs):
        h = lib["half"]
        m = len(lib["members"])
        mask = fit_mask(lib, region, bad, st)
        box = np.memmap(os.path.join(folder, f"lib{q}_box.f32"), np.float32, "r", shape=(max(m, 1), 2 * h, 2 * h))
        fit = np.memmap(os.path.join(folder, f"lib{q}_fit.f32"), np.float32, "w+", shape=(max(m, 1), int(mask.sum())))
        for a in range(0, m, 64):
            blk = np.asarray(box[a:a + 64])[:, mask]
            fit[a:a + blk.shape[0]] = np.nan_to_num(blk, nan=0.0)
        fit.flush()
        f64 = np.asarray(fit[:m], dtype=np.float64)
        np.save(os.path.join(folder, f"lib{q}_mask.npy"), mask)
        np.save(os.path.join(folder, f"lib{q}_gram.npy"), f64 @ f64.T)
        np.save(os.path.join(folder, f"lib{q}_sum.npy"), f64.sum(1))
        log(f"  pca library {q}: aperture {lib['k']}, position {lib['center']}: {m} coadds, "
            f"{len(lib['targets'])} targets, {int(mask.sum())} fit pixels")
    with open(os.path.join(folder, "libs.json"), "x") as fh:
        json.dump(libs, fh)


class PcaBox:
    """Read-only access to the libraries of ``build``, and the box model of a coadd.

    Parameters
    ----------
    folder : str
        Folder written by ``build``.
    t_s : ndarray, shape (n,)
        Coadd mid-times, s.
    """

    def __init__(self, folder: str, t_s: np.ndarray):
        self.libs = json.load(open(os.path.join(folder, "libs.json")))
        self.t_s = np.asarray(t_s, float)
        self.of = {}
        for q, lib in enumerate(self.libs):
            for i in lib["targets"]:
                self.of[(i, lib["k"])] = q
        self.folder = folder
        self._cache: Dict[int, Dict] = {}

    def _lib(self, q: int) -> Dict:
        """Open library q's files once (memmaps and small arrays)."""
        if q not in self._cache:
            lib = self.libs[q]
            h, m = lib["half"], len(lib["members"])
            mask = np.load(os.path.join(self.folder, f"lib{q}_mask.npy"))
            self._cache[q] = {
                "box": np.memmap(os.path.join(self.folder, f"lib{q}_box.f32"), np.float32, "r", shape=(max(m, 1), 2 * h, 2 * h)),
                "fit": np.memmap(os.path.join(self.folder, f"lib{q}_fit.f32"), np.float32, "r", shape=(max(m, 1), int(mask.sum()))),
                "mask": mask, "gram": np.load(os.path.join(self.folder, f"lib{q}_gram.npy")),
                "sum": np.load(os.path.join(self.folder, f"lib{q}_sum.npy")),
                "members": np.asarray(lib["members"], int)}
        return self._cache[q]

    def model(self, i: int, k: int, img: np.ndarray, window_min: float, ncomp: int,
              min_lib: int = 10) -> Tuple[Optional[np.ndarray], Dict]:
        """PCA model of coadd i's box for aperture k.

        Parameters
        ----------
        i : int
            Coadd index.
        k : int
            Aperture index.
        img : ndarray, shape (ny, nx)
            The coadd.
        window_min : float
            Library coadds used: those within this many minutes of coadd i; 0 or less = all.
        ncomp : int
            Principal components fitted (at most the library size minus one).
        min_lib : int, default 10
            Fewest library coadds; below it no model is made.

        Returns
        -------
        model : ndarray of float32, shape (2 half, 2 half), or None
            The model over the whole box (NaN where the library has no value), or None when
            coadd i belongs to no library or has too few library coadds in the window.
        info : dict
            ``fit`` ("pcabox"), ``lib`` (library index), ``center`` [x, y] and ``half`` of the
            box, ``n_lib`` (library coadds used), ``k`` (components used), ``b`` (fitted
            offset, ADU) and ``dt_max_min`` (farthest library coadd, minutes).
        """
        q = self.of.get((i, k))
        if q is None:
            return None, {"fit": "pcabox", "lib": None}
        L = self._lib(q)
        lib = self.libs[q]
        mem = L["members"]
        dt = np.abs(self.t_s[mem] - self.t_s[i])
        S = np.flatnonzero(dt <= 60.0 * window_min) if window_min and window_min > 0 else np.arange(mem.size)
        S = S[mem[S] != i]
        info = {"fit": "pcabox", "lib": q, "center": lib["center"], "half": lib["half"], "n_lib": int(S.size)}
        if S.size < min_lib:
            return None, info
        tb = _box(img, lib["center"][0], lib["center"][1], lib["half"])
        t = np.nan_to_num(tb[L["mask"]], nan=0.0).astype(np.float64)
        npx = t.size
        h_all = np.asarray(L["fit"][:mem.size] @ t.astype(np.float32), dtype=np.float64)
        n = S.size
        G = L["gram"][np.ix_(S, S)]
        r = G.sum(1) / n
        s = r.sum() / n
        Gc = G - r[:, None] - r[None, :] + s
        lam, E = np.linalg.eigh(Gc)
        lam, E = lam[::-1], E[:, ::-1]
        kk = int(min(max(ncomp, 0), n - 1, int((lam > 1e-9 * max(lam[0], 1e-30)).sum())))
        h = h_all[S]
        y = h - r - h.mean() + s
        qS = L["sum"][S]
        if kk:
            sl = np.sqrt(lam[:kk])
            ut = (E[:, :kk].T @ y) / sl
            u1 = (E[:, :kk].T @ (qS - qS.mean())) / sl
        else:
            sl = ut = u1 = np.zeros(0)
        A = np.zeros((kk + 1, kk + 1))
        A[:kk, :kk] = np.eye(kk)
        A[:kk, kk] = u1
        A[kk, :kk] = u1
        A[kk, kk] = npx
        rhs = np.concatenate([ut, [t.sum() - qS.mean()]])
        sol = np.linalg.solve(A, rhs)
        c, b = sol[:kk], float(sol[kk])
        alpha = E[:, :kk] @ (c / sl) if kk else np.zeros(n)
        w = 1.0 / n + alpha - alpha.sum() / n
        box = L["box"]
        hb = lib["half"]
        out = np.zeros((2 * hb, 2 * hb), np.float64)
        anynan = np.zeros((2 * hb, 2 * hb), bool)
        for a in range(0, n, 64):
            blk = np.asarray(box[S[a:a + 64]], dtype=np.float32)
            nanb = ~np.isfinite(blk)
            anynan |= nanb.all(0)
            out += np.tensordot(w[a:a + 64], np.where(nanb, 0.0, blk), axes=1)
        model = (out + b).astype(np.float32)
        model[anynan] = np.nan
        info.update(k=kk, b=b, dt_max_min=float(dt[S].max() / 60.0))
        return model, info


def paste(model_full: np.ndarray, box: np.ndarray, center: Sequence[int], half: int) -> None:
    """Put a box model into a full-frame model, where the box is finite and inside the frame.

    Parameters
    ----------
    model_full : ndarray, shape (ny, nx)
        Full-frame model, changed in place.
    box : ndarray, shape (2 half, 2 half)
        Box model (``PcaBox.model``).
    center : sequence of int
        Box center (x, y), px.
    half : int
        Box half size, px.

    Returns
    -------
    None
    """
    ny, nx = model_full.shape
    cx, cy = int(center[0]), int(center[1])
    y0, x0 = cy - half, cx - half
    ya, yb, xa, xb = max(y0, 0), min(y0 + 2 * half, ny), max(x0, 0), min(x0 + 2 * half, nx)
    if ya >= yb or xa >= xb:
        return
    sub = box[ya - y0:yb - y0, xa - x0:xb - x0]
    tgt = model_full[ya:yb, xa:xb]
    ok = np.isfinite(sub)
    tgt[ok] = sub[ok]
