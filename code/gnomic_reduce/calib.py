"""Per-file statistics of dark (or sky) files, and the master dark made from them.

Each file's frames are streamed once, and its per-pixel mean and temporal standard deviation
(ddof 1) are written to memory-mapped arrays in the detector picture D. The master dark is the
per-pixel median of the files' means; taking the median over files, not over frames, keeps the
memory to one frame per worker and lets a drifting or disturbed file count as one vote.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np

from .fitsio import iter_frames, read_layout

N = 2048


def _stats_task(args) -> Dict:
    """Mean and temporal standard deviation of one file's frames (worker).

    Parameters
    ----------
    args : tuple
        ``(k, path, mean_path, std_path, n_files, max_frames)``: row in the memmaps, file path,
        memmap paths (float32, shape (n_files, 2048, 2048)), their row count, and the most
        frames to use (None = all).

    Returns
    -------
    res : dict
        ``k``, ``n`` (frames used), ``status`` ('ok' or the error), ``max_raw`` (largest value
        read).
    """
    k, path, mean_path, std_path, n_files, max_frames = args
    try:
        lay = read_layout(path)
        s = np.zeros(lay.shape_d, np.float64)
        s2 = np.zeros(lay.shape_d, np.float64)
        n, mx = 0, -np.inf
        for _, fr in iter_frames(lay, 0, max_frames):
            f = fr.astype(np.float64)
            s += f
            s2 += f * f
            n += 1
            mx = max(mx, float(fr.max()))
        mean = s / max(n, 1)
        std = np.sqrt(np.maximum(s2 - s * mean, 0.0) / (n - 1)) if n > 1 else np.full(lay.shape_d, np.nan)
        mm = np.memmap(mean_path, np.float32, "r+", shape=(n_files, N, N))
        sm = np.memmap(std_path, np.float32, "r+", shape=(n_files, N, N))
        mm[k] = np.nan
        sm[k] = np.nan
        mm[k, lay.y0:lay.y0 + mean.shape[0], lay.x0:lay.x0 + mean.shape[1]] = mean
        sm[k, lay.y0:lay.y0 + std.shape[0], lay.x0:lay.x0 + std.shape[1]] = std
        mm.flush()
        sm.flush()
        return {"k": k, "n": n, "status": "ok", "max_raw": mx}
    except (OSError, EOFError, ValueError) as exc:
        return {"k": k, "n": 0, "status": f"{type(exc).__name__}: {exc}", "max_raw": float("nan")}


def file_stats(paths: Sequence[str], work: str, tag: str, workers: int,
               max_frames: Optional[int] = None, log=print) -> Dict:
    """Compute every file's per-pixel mean and temporal standard deviation.

    Parameters
    ----------
    paths : sequence of str
        Files, in time order.
    work : str
        Folder for the memmaps.
    tag : str
        Name stem of the memmaps (``<tag>_mean.f32``, ``<tag>_std.f32``).
    workers : int
        Worker processes.
    max_frames : int, optional
        Most frames per file (None = all).
    log : callable, default print
        Progress output.

    Returns
    -------
    out : dict
        ``mean`` and ``std`` (read-only memmaps, float32, shape (n_files, 2048, 2048), in D,
        NaN outside a subframe or for a file that failed), ``n`` (frames per file), ``status``
        and ``max_raw`` per file.
    """
    n_files = len(paths)
    mean_path = os.path.join(work, f"{tag}_mean.f32")
    std_path = os.path.join(work, f"{tag}_std.f32")
    for p in (mean_path, std_path):
        np.memmap(p, np.float32, "w+", shape=(n_files, N, N)).flush()
    ctx = mp.get_context("spawn")
    res: List[Dict] = [None] * n_files
    tasks = [(k, p, mean_path, std_path, n_files, max_frames) for k, p in enumerate(paths)]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, n_files)), mp_context=ctx) as ex:
        for i, r in enumerate(ex.map(_stats_task, tasks), 1):
            res[r["k"]] = r
            if i % 10 == 0 or i == n_files:
                log(f"  {tag}: {i}/{n_files} files")
    return {"mean": np.memmap(mean_path, np.float32, "r", shape=(n_files, N, N)),
            "std": np.memmap(std_path, np.float32, "r", shape=(n_files, N, N)),
            "n": [r["n"] for r in res], "status": [r["status"] for r in res],
            "max_raw": [r["max_raw"] for r in res]}


def nanmedian_rows(stack: np.ndarray, rows: Sequence[int], block: int = 128) -> np.ndarray:
    """Per-pixel NaN-ignoring median over some rows of a memmapped stack, in row blocks.

    Parameters
    ----------
    stack : ndarray, shape (n, 2048, 2048)
        Stack (memmap).
    rows : sequence of int
        Rows (files) to use.
    block : int, default 128
        Image rows per step, to bound memory at len(rows) x block x 2048 x 4 bytes.

    Returns
    -------
    med : ndarray of float32, shape (2048, 2048)
        The median; NaN where every row is NaN.
    """
    import warnings
    rows = np.asarray(rows, dtype=int)
    out = np.full(stack.shape[1:], np.nan, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for y in range(0, stack.shape[1], block):
            out[y:y + block] = np.nanmedian(np.asarray(stack[rows, y:y + block]), axis=0)
    return out


def nanpercentile_rows(stack: np.ndarray, rows: Sequence[int], q: float, block: int = 128) -> np.ndarray:
    """Per-pixel NaN-ignoring percentile over some rows of a memmapped stack, in row blocks.

    Parameters
    ----------
    stack : ndarray, shape (n, 2048, 2048)
        Stack (memmap).
    rows : sequence of int
        Rows (files) to use.
    q : float
        Percentile, 0-100.
    block : int, default 128
        Image rows per step.

    Returns
    -------
    p : ndarray of float32, shape (2048, 2048)
        The percentile; NaN where every row is NaN. For a sky image from files at several nod
        positions, a low percentile leaves out a star that covers a pixel in fewer than
        (100 - q)% of the files.
    """
    import warnings
    rows = np.asarray(rows, dtype=int)
    out = np.full(stack.shape[1:], np.nan, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for y in range(0, stack.shape[1], block):
            out[y:y + block] = np.nanpercentile(np.asarray(stack[rows, y:y + block]), q, axis=0)
    return out
