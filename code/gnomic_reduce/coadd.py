"""Dark-subtracted coadds of consecutive frames.

Each file's frames are streamed and summed in blocks of ``coadd`` frames (a file's last block
is kept when it holds at least ``coadd_min_frac`` of them). In files whose images are already
coadds made by gamma (GCOADD raw frames each), whole images are averaged, as many as make up
``coadd`` raw frames, and at least one. A coadd is the mean of its frames
minus the master dark, in ADU per frame, in the detector picture D; it is written into a
memory-mapped stack of shape (n_coadds, ny, nx), where (ny, nx) is the dataset's frame shape in D
(2048 x 2048 for full frames, the subframe's size otherwise). Files run in parallel worker
processes, each writing its own rows.
"""
from __future__ import annotations

import datetime as dt
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fitsio import iter_frames, read_layout
from .inventory import FileInfo


def plan(files: Sequence[FileInfo], st: Dict) -> List[Dict]:
    """Lay out the coadds of a dataset.

    Parameters
    ----------
    files : sequence of FileInfo
        The dataset's files, in time order.
    st : dict
        Settings ``coadd``, ``coadd_min_frac`` and ``coadds_per_file`` (at most this many coadds
        from each file's start; None = all).

    Returns
    -------
    rows : list of dict
        One per coadd, in order: ``idx`` (row in the stack), ``file`` (index in ``files``),
        ``num``, ``name``, ``i0`` and ``planes`` (first image in the file and their number), ``n``
        (raw frames, planes x GCOADD), ``t_mid`` (ISO UTC)
        and ``t_mid_s`` (seconds after the first file's DATE-OBS) at the middle of its frames,
        taken as DATE-OBS + (i0 + planes / 2) x GCOADD x FRAMETIM, ``exptime_s`` (n x EXPTIME) and the file's
        ``pa``, ``pae``, ``date_obs``, ``date_end``, ``offsets``, ``nods`` and ``ao``.
    """
    rows: List[Dict] = []
    t0 = files[0].t_obs
    for k, f in enumerate(files):
        g = max(1, int(f.gcoadd))
        c = max(1, int(round(int(st["coadd"]) / g)))
        starts = list(range(0, f.nframes, c))
        if st.get("coadds_per_file"):
            starts = starts[:int(st["coadds_per_file"])]
        for i0 in starts:
            n = min(c, f.nframes - i0)
            if n < c and n < st["coadd_min_frac"] * c and len(starts) > 1:
                continue
            tm = f.t_obs + dt.timedelta(seconds=(i0 + n / 2.0) * g * f.frametime_s)
            rows.append({"idx": len(rows), "file": k, "num": f.num, "name": f.name, "i0": i0, "planes": n, "n": n * g,
                         "t_mid": tm.isoformat(), "t_mid_s": (tm - t0).total_seconds(),
                         "exptime_s": n * g * f.exptime_s, "pa": f.pa, "pae": f.pae,
                         "date_obs": f.date_obs, "date_end": f.date_end, "offsets": dict(f.offsets),
                         "nods": f.nods, "ao": f.ao})
    return rows


def _file_task(args) -> List[Dict]:
    """Coadd one file's frames (worker).

    Parameters
    ----------
    args : tuple
        ``(path, rows, stack_path, shape, dark_path, bad_path, sat_adu)``: the file, its
        coadd rows (``plan``), the stack memmap path and shape (n, ny, nx), the master dark and
        the boolean bad-pixel map (``.npy``, in the dataset's frame shape, or None).

    Returns
    -------
    diag : list of dict
        Per coadd: ``idx``, ``n_read`` (raw frames), ``sat_px`` (good pixels at or above ``sat_adu`` in any
        frame of the coadd, raw), ``max_raw`` (largest good raw value), ``status``.
    """
    path, rows, stack_path, shape, dark_path, bad_path, sat_adu = args
    lay = read_layout(path)
    dark = np.load(dark_path, mmap_mode="r") if dark_path else None
    good = ~np.load(bad_path, mmap_mode="r") if bad_path else None
    mm = np.memmap(stack_path, np.float32, "r+", shape=tuple(shape))
    out = []
    for r in rows:
        acc = np.zeros(shape[1:], np.float64)
        sat = np.zeros(shape[1:], bool)
        n, mx = 0, -np.inf
        status = "ok"
        try:
            for _, fr in iter_frames(lay, r["i0"], r["i0"] + r["planes"]):
                acc += fr
                hi = fr >= sat_adu
                sat |= hi if good is None else (hi & good)
                m = fr.max() if good is None else fr[good].max()
                mx = max(mx, float(m))
                n += 1
        except EOFError as exc:
            status = f"truncated: {exc}"
        img = (acc / n).astype(np.float32) if n else np.full(shape[1:], np.nan, np.float32)
        if dark is not None and n:
            img -= dark
        mm[r["idx"]] = img
        out.append({"idx": r["idx"], "n_read": n * r["frames_per_image"], "sat_px": int(sat.sum()), "max_raw": mx, "status": status})
    mm.flush()
    return out


def run(files: Sequence[FileInfo], rows: List[Dict], st: Dict, work: str, dark: Optional[np.ndarray],
        bad: Optional[np.ndarray], log=print) -> Tuple[np.memmap, List[Dict]]:
    """Make every coadd of a dataset.

    Parameters
    ----------
    files : sequence of FileInfo
        The dataset's files.
    rows : list of dict
        Coadd rows from ``plan``; each gets ``n_read``, ``sat_px``, ``max_raw`` and ``status``.
    st : dict
        Settings ``workers`` and ``sat_adu``.
    work : str
        Work folder; ``coadds.f32`` is written there.
    dark : ndarray, shape (ny, nx), optional
        Master dark in the dataset's frame shape (D), or None.
    bad : ndarray of bool, shape (ny, nx), optional
        True for bad pixels, or None.
    log : callable, default print
        Progress output.

    Returns
    -------
    stack : numpy.memmap, float32, shape (n_coadds, ny, nx)
        The coadds, read-only.
    rows : list of dict
        The coadd rows with the diagnostics added.
    """
    f0 = files[0]
    shape = (len(rows), 2048, 2048) if f0.full else (len(rows), f0.ny, f0.nx)
    stack_path = os.path.join(work, "coadds.f32")
    np.memmap(stack_path, np.float32, "w+", shape=shape).flush()
    dark_path = bad_path = None
    if dark is not None:
        dark_path = os.path.join(work, "dark_frame.npy")
        np.save(dark_path, dark.astype(np.float32))
    if bad is not None:
        bad_path = os.path.join(work, "bad_frame.npy")
        np.save(bad_path, bad.astype(bool))
    by_file: Dict[int, List[Dict]] = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append({"idx": r["idx"], "i0": r["i0"], "planes": r["planes"],
                                                 "frames_per_image": r["n"] // r["planes"]})
    tasks = [(files[k].path, rr, stack_path, shape, dark_path, bad_path, float(st["sat_adu"]))
             for k, rr in sorted(by_file.items())]
    ctx = mp.get_context("spawn")
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, min(st["workers"], len(tasks))), mp_context=ctx) as ex:
        for diag in ex.map(_file_task, tasks):
            for d in diag:
                rows[d["idx"]].update(d)
            done += 1
            if done % 20 == 0 or done == len(tasks):
                log(f"  coadd: {done}/{len(tasks)} files")
    return np.memmap(stack_path, np.float32, "r", shape=shape), rows
