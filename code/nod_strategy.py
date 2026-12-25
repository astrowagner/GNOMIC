#!/usr/bin/env python3
"""Measure how well a nodding sequence and its coadds worked, from the images themselves.

Usage
-----
    python3 nod_strategy.py extract DATASET [--out DIR] [--workers 24] [--limit N]
    python3 nod_strategy.py analyze DATASET [--out DIR]

``DATASET`` is a dataset file of ``gnomic_reduce`` with four ``star_guess`` positions, in the order
SX first position, SX second, DX first, DX second (``Merak_UT20261225``). ``extract`` reads every
image once and can be stopped and started again; ``--limit`` ends it after that many files.

Where a star is, is measured in the images; the header's NOD cards are only compared with it.

Method
------
- **Star:** in each saved image, the flux within 14 px of each aperture's two positions, against an annulus
  of 25 to 38 px. The nod position is the brighter one. A nod is settled while the star is within 4 px of
  the nod's median place and has at least 80% of its median peak. The time lost per nod is from the last settled image at one position to
  the first settled image (of three in a row) at the next.
- **Noise against nod time:** the sky's own images, away from the stars, are cut into A and B windows of
  a settled time T, separated by the measured loss. Each window minus the mean of the windows before and
  after it, as the reduction takes its background from both sides, averaged over the sequence with the
  sign of A and B, gives the noise for single pixels and for 16 px blocks. The background that follows the
  telescope's own nod states is fitted (a cubic in time per state) and removed first, so that the real nods do
  not enter the simulated ones. The photon-limited noise comes from differences of neighboring images.
- **Coadds:** star images aligned by each nod's median place are averaged over 1, 2, 5, ... images, and the
  peak is compared with that of single images; coadds that hold unsettled images are counted as lost.

Output files (in ``--out``, default ``<out_root>/nod_strategy_<dataset>``)
--------------------------------------------------------------------------
chunks/*.npz, positions.npz
    Star windows, 16 px block means and sampled pixels per image.
nods.csv, noise.csv, coadds.csv, summary.json, nod_strategy.png
    Every nod; noise against nod time; coadd losses; the main numbers; the figure.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HALF = 40        # half size of a star window, px
BLOCK = 16       # block size of the smooth-background sample, px
NPIX = 20000     # sampled single pixels
R_AP, R_IN, R_OUT = 14.0, 25.0, 38.0    # photometry radii, px


def _read(args) -> Dict:
    """Cut the samples out of one file's images (worker).

    Parameters
    ----------
    args : tuple
        ``(path, positions_file)``.

    Returns
    -------
    res : dict
        ``win`` (int16 steps of 0.25 ADU, shape (n, 4, 80, 80)), ``pix`` (int16, shape (n, NPIX)), ``blk`` (float32 ADU above
        the dark, shape (n, blocks)), ``num``, ``t0`` (DATE-OBS), ``dt_s`` (time per image), ``nods``, ``ao`` and ``lost``.
    """
    from gnomic_reduce.fitsio import iter_frames, read_layout
    path, posf = args
    z = np.load(posf)
    lay = read_layout(path)
    win, pix, blk = [], [], []
    good, dark, use = z["good"], z["dark"], z["use"]
    ny, nx = good.shape
    by, bx = ny // BLOCK, nx // BLOCK
    w = good[:by * BLOCK, :bx * BLOCK].reshape(by, BLOCK, bx, BLOCK).sum((1, 3)).astype(np.float32)
    for _, f in iter_frames(lay):
        win.append([np.round((f[y - HALF:y + HALF, x - HALF:x + HALF] - 8192) * 4) for x, y in z["pos"]])
        pix.append(np.round((f.ravel()[z["px"]] - 8192) * 4))
        s = np.where(good, f - dark, 0)[:by * BLOCK, :bx * BLOCK].reshape(by, BLOCK, bx, BLOCK).sum((1, 3))
        blk.append((s / np.maximum(w, 1)).ravel()[use])
    c = lay.card
    return dict(win=np.array(win, np.int16), pix=np.array(pix, np.int16), blk=np.array(blk, np.float32),
                num=int(os.path.basename(path).split("_")[-1].split(".")[0]), t0=str(c("DATE-OBS")),
                dt_s=float(c("FRAMETIM")) * int(c("GCOADD", 1)), nods=[str(c("NOD_SX", "")), str(c("NOD_DX", ""))],
                ao=[str(c("LSTATUS", "")), str(c("RSTATUS", ""))], lost=int(c("GSTRLOST", 0) or 0))


def extract(a, st: Dict, out: str) -> int:
    """Read a dataset's files into chunks of samples.

    Parameters
    ----------
    a : argparse.Namespace
        ``workers`` and ``limit``.
    st : dict
        The dataset's settings.
    out : str
        Output folder.

    Returns
    -------
    status : int
        0; the chunks still to do are printed.
    """
    from gnomic_reduce import inventory
    from gnomic_reduce.fitsio import read_layout
    from gnomic_reduce.pipeline import calibration
    from scipy import ndimage
    os.makedirs(os.path.join(out, "chunks"), exist_ok=True)
    paths = inventory.select_files(st)
    posf = os.path.join(out, "positions.npz")
    if not os.path.exists(posf):
        f0 = inventory._info(paths[0])
        cal = calibration(st, f0, print)
        good = ~cal["bad"]
        ny, nx = good.shape
        from gnomic_reduce.fitsio import iter_frames
        first = next(iter_frames(read_layout(paths[0])))[1] - cal["dark"]
        sm = ndimage.uniform_filter(np.where(good, first, 0), 31) / np.maximum(ndimage.uniform_filter(good.astype(float), 31), .05)
        lit = sm > 0.7 * np.median(sm[sm > 0.3 * sm.max()])
        lit = ndimage.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1] > 40
        lo, hi = st["bg_exclude_y"]
        lit[lo - 40:hi + 60] = False
        yy, xx = np.mgrid[:ny, :nx]
        pos = np.array(st["star_guess"], int)
        for x, y in pos:
            lit &= np.hypot(xx - x, yy - y) > 110
        rng = np.random.default_rng(1)
        cand = np.flatnonzero(lit & good)
        px = np.sort(rng.choice(cand, min(NPIX, cand.size), replace=False))
        by, bx = ny // BLOCK, nx // BLOCK
        g = (lit & good)[:by * BLOCK, :bx * BLOCK].reshape(by, BLOCK, bx, BLOCK).sum((1, 3))
        np.savez(posf, pos=pos, good=good, dark=cal["dark"], px=px, use=np.flatnonzero(g.ravel() >= 0.4 * BLOCK ** 2))
    size = 40
    todo = [(k, paths[k:k + size]) for k in range(0, len(paths), size)
            if not os.path.exists(os.path.join(out, "chunks", f"c{k:05d}.npz"))]
    left = len(todo)
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, 24)), mp_context=mp.get_context("spawn")) as ex:
        for k, pp in todo:
            if a.limit and done >= a.limit:
                break
            r = list(ex.map(_read, [(p, posf) for p in pp]))
            p = os.path.join(out, "chunks", f"c{k:05d}.npz")
            n = [len(x["win"]) for x in r]
            with open(p + ".part", "wb") as fh:
                np.savez(fh, win=np.concatenate([x["win"] for x in r]), pix=np.concatenate([x["pix"] for x in r]),
                         blk=np.concatenate([x["blk"] for x in r]), n=n, num=[x["num"] for x in r], t0=[x["t0"] for x in r],
                         dt_s=[x["dt_s"] for x in r], nods=[x["nods"] for x in r], ao=[x["ao"] for x in r], lost=[x["lost"] for x in r])
            os.replace(p + ".part", p)
            done += len(pp)
            left -= 1
            print(f"files {k + 1}-{k + len(pp)} of {len(paths)}", flush=True)
    print(f"{left} chunks left" if left else "all files read")
    return 0


def load(out: str) -> Dict[str, np.ndarray]:
    """Join the chunks.

    Parameters
    ----------
    out : str
        Output folder of ``extract``.

    Returns
    -------
    d : dict
        ``win``, ``pix`` and ``blk`` in ADU, and per image ``t`` (s after the first file's DATE-OBS, mid-image), ``num``,
        ``nods``, ``ao`` (as in the file's header), ``plane`` (index in the file), ``dt`` (time per image, s).
    """
    from gnomic_reduce.inventory import parse_time
    parts = [np.load(os.path.join(out, "chunks", f)) for f in sorted(os.listdir(os.path.join(out, "chunks"))) if f.endswith(".npz")]
    n = np.concatenate([p["n"] for p in parts])
    cat = lambda k: np.concatenate([p[k] for p in parts])
    ts = [parse_time(str(t)) for t in cat("t0")]
    t0 = min(ts)
    sec = np.array([(t - t0).total_seconds() for t in ts])
    plane = np.concatenate([np.arange(k) for k in n])
    dt_s = np.repeat(cat("dt_s"), n)
    d = dict(win=cat("win") * np.float32(0.25), pix=cat("pix") * np.float32(0.25), blk=cat("blk"), num=np.repeat(cat("num"), n),
             nods=np.repeat(cat("nods"), n, axis=0), ao=np.repeat(cat("ao"), n, axis=0), plane=plane, dt=float(np.median(dt_s)),
             t=np.repeat(sec, n) + (plane + 0.5) * dt_s, lost=int(cat("lost").sum()), files=len(n), start=str(t0))
    o = np.argsort(d["t"], kind="stable")
    for k in ("win", "pix", "blk", "num", "nods", "ao", "plane", "t"):
        d[k] = d[k][o]
    return d


def photometry(win: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Mean surface brightness in the star's aperture above the annulus.

    Parameters
    ----------
    win : ndarray, shape (n, 80, 80)
        Star window, ADU.
    good : ndarray of bool, shape (80, 80)
        Good pixels.

    Returns
    -------
    f : ndarray, shape (n,)
        ADU per pixel.
    """
    y, x = np.mgrid[-HALF:HALF, -HALF:HALF]
    r = np.hypot(x, y)
    return win[:, (r <= R_AP) & good].mean(1) - np.median(win[:, (r > R_IN) & (r <= R_OUT) & good], axis=1)


def star_track(d: Dict, good: np.ndarray, pos: np.ndarray) -> List[Dict]:
    """Follow the star of each aperture.

    Parameters
    ----------
    d : dict
        From ``load``.
    good : ndarray of bool, shape (4, 80, 80)
        Good pixels of the windows.
    pos : ndarray, shape (4, 2)
        Window centers x, y.

    Returns
    -------
    tracks : list of dict
        Per aperture: ``at`` (0 or 1, the position), ``x``, ``y`` (px from the window's center), ``peak`` (ADU, smoothed by a
        Gaussian of 3 px) and ``img`` (float32, shape (n, 80, 80), star minus background, NaN at bad pixels).
    """
    from scipy import ndimage
    tracks = []
    yy, xx = np.mgrid[-HALF:HALF, -HALF:HALF].astype(np.float32)
    last = None
    for k in range(2):
        f = [photometry(d["win"][:, 2 * k + j], good[2 * k + j]) for j in (0, 1)]
        diff = f[0] - f[1]
        mid = 0.5 * (np.percentile(diff, 10) + np.percentile(diff, 90))
        at = (diff < mid).astype(int)
        n = len(at)
        x, y, pk = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        img = np.full((n, 2 * HALF, 2 * HALF), np.nan, np.float32)
        sep = 0.5 * (np.percentile(diff, 90) - np.percentile(diff, 10))
        for j in (0, 1):
            w, g = d["win"][:, 2 * k + j], good[2 * k + j]
            clear = np.flatnonzero((at != j) & (np.abs(diff - mid) > 0.6 * sep))
            mine = np.flatnonzero(at == j)
            gw = ndimage.gaussian_filter(g.astype(np.float32), 3)
            for i in mine:
                near = clear[np.argsort(np.abs(d["t"][clear] - d["t"][i]))[:100]]
                key = (near[0], near[-1])
                if i == mine[0] or key != last:
                    ref, last = w[near].mean(0), key
                m = w[i] - ref
                m = m - np.median(m[g & (np.hypot(xx, yy) > R_IN)])
                img[i] = np.where(g, m, np.nan)
                s = ndimage.gaussian_filter(np.where(g, m, 0), 3) / np.maximum(gw, 0.05)
                q = int(np.argmax(s))
                qy, qx = divmod(q, 2 * HALF)
                pk[i] = s[qy, qx]
                box = (np.abs(yy + HALF - qy) <= 8) & (np.abs(xx + HALF - qx) <= 8)
                ww = np.clip(s, 0, None) * box
                x[i], y[i] = float((ww * xx).sum() / ww.sum()), float((ww * yy).sum() / ww.sum())
        tracks.append(dict(at=at, x=x, y=y, peak=pk, img=img, depth=np.abs(diff - mid) / sep))
    return tracks


def nods(tr: Dict, t: np.ndarray, dt_img: float) -> Tuple[List[Dict], np.ndarray]:
    """Split one aperture's track into nods and measure the time lost between them.

    Parameters
    ----------
    tr : dict
        From ``star_track``.
    t : ndarray, shape (n,)
        Mid-times, s.
    dt_img : float
        Time per image, s.

    Returns
    -------
    rows : list of dict
        Per nod: ``at``, ``t_first``, ``t_last`` (settled images' mid-times), ``settled_s``, ``x``, ``y``, ``peak``, ``rms_x``,
        ``rms_y`` (px) and ``lost_s`` before it (NaN for the first).
    settled : ndarray of int, shape (n,)
        The settled images' nod number, -1 elsewhere.
    """
    n = len(t)
    settled = np.full(n, -1)
    cuts = [0] + [i for i in range(1, n) if tr["at"][i] != tr["at"][i - 1]] + [n]
    rows: List[Dict] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if (b - a) * dt_img < 6:                       # a flicker between positions, not a nod
            continue
        i = np.arange(a, b)
        core = i[len(i) // 4: max(len(i) // 4 + 5, len(i) - len(i) // 8)]
        mx, my, mp_ = (float(np.nanmedian(tr[k][core])) for k in ("x", "y", "peak"))
        ok = (np.hypot(tr["x"][i] - mx, tr["y"][i] - my) < 4) & (tr["peak"][i] > 0.8 * mp_)
        run = [j for j in range(len(i) - 2) if ok[j] and ok[j + 1] and ok[j + 2]]
        if not run:
            continue
        first, last = i[run[0]], i[run[-1] + 2]
        s = i[ok & (i >= first) & (i <= last)]
        if rows and rows[-1]["at"] == int(tr["at"][a]):    # the same position again: no nod in between
            rows[-1].update(t_last=float(t[last]))
            rows[-1]["settled_s"] += len(s) * dt_img
            settled[s] = len(rows) - 1
            continue
        settled[s] = len(rows)
        rows.append(dict(at=int(tr["at"][a]), t_first=float(t[first]), t_last=float(t[last]), settled_s=len(s) * dt_img, x=mx, y=my,
                         peak=mp_, rms_x=float(np.std(tr["x"][s])), rms_y=float(np.std(tr["y"][s])),
                         lost_s=float(t[first] - rows[-1]["t_last"] - dt_img) if rows else float("nan")))
    return rows, settled


def noise_vs_nod(v: np.ndarray, t: np.ndarray, dt_img: float, times: Sequence[float], gap: float, state: np.ndarray) -> List[Dict]:
    """Noise of the mean A minus B for simulated nods on real sky, each window against both its neighbors.

    Parameters
    ----------
    v : ndarray, shape (n, m)
        Samples (pixels or blocks) per image, ADU.
    t : ndarray, shape (n,)
        Mid-times, s.
    dt_img : float
        Time per image, s.
    times : sequence of float
        Settled times per position, s.
    gap : float
        Time lost per nod, s.
    state : ndarray of int, shape (n,)
        The telescope's nod state, whose background relative to the first state is removed.

    Returns
    -------
    rows : list of dict
        Per settled time: ``settled_s``, ``windows``, ``noise`` (1 sigma of the sequence's mean difference, ADU, robust over the
        samples), ``photon`` (the same if only the noise between neighboring images counted) and ``per_hour`` (noise scaled to
        one hour of clock time), each the median over 6 start times.
    """
    v = v.astype(np.float64)
    u = np.unique(state)
    x = 2 * (t - t[0]) / (t[-1] - t[0]) - 1
    poly = np.stack([x ** q for q in range(4)], 1)
    basis = np.hstack([poly] + [poly * (state == s)[:, None] for s in u[1:]])
    if len(u) > 1:
        v = v - basis[:, 4:] @ np.linalg.lstsq(basis, v, rcond=None)[0][4:]
    rob = lambda q: 1.4826 * np.median(np.abs(q - np.median(q)))
    near = np.flatnonzero(np.diff(t) < 1.5 * dt_img)
    sig1 = np.median([rob(v[i + 1] - v[i]) for i in near[:: max(1, len(near) // 400)]]) / np.sqrt(2)
    end = t[-1]
    cs = np.vstack([np.zeros(v.shape[1]), np.cumsum(v, axis=0)])
    rows = []
    for T in times:
        res = []
        step = T + gap
        if end < 8 * step:
            continue
        for off in np.linspace(0, 2 * step, 6, endpoint=False):
            w = []
            for t0 in np.arange(off, end - T, step):
                a, b = np.searchsorted(t, [t0, t0 + T])
                w.append((cs[b] - cs[a]) / (b - a) if b - a >= 0.9 * T / dt_img else np.full(v.shape[1], np.nan))
            w = np.array(w)
            q = w[1:-1] - 0.5 * (w[:-2] + w[2:])
            q *= np.where(np.arange(len(q)) % 2, -1.0, 1.0)[:, None]
            q = q[np.isfinite(q).all(1)]
            if len(q) >= 6:                       # a window enters as itself and as its neighbors' background
                p = len(q)
                res.append((rob(q.mean(0)), sig1 * 2 / np.sqrt(p * T / dt_img), p, p * step))
        if res:
            r = np.array(res)
            f = np.sqrt(r[:, 3] / 3600)
            rows.append(dict(settled_s=T, windows=int(np.median(r[:, 2])), noise=float(np.median(r[:, 0])), photon=float(np.median(r[:, 1])),
                             per_hour=float(np.median(r[:, 0] * f)), photon_per_hour=float(np.median(r[:, 1] * f))))
    return rows


def coadd_loss(tr: Dict, settled: np.ndarray, sizes: Sequence[int], span: np.ndarray) -> List[Dict]:
    """What longer coadds cost.

    Parameters
    ----------
    tr : dict
        From ``star_track``.
    settled : ndarray of int, shape (n,)
        From ``nods``.
    sizes : sequence of int
        Coadd lengths, images.
    span : ndarray of bool, shape (n,)
        Images of the nodding sequence.

    Returns
    -------
    rows : list of dict
        Per length: ``images``, ``kept_pct`` (share of the settled images that lie in coadds with no unsettled image, the coadds
        counted from the sequence's start as the camera makes them) and ``peak_pct`` (peak of the coadds' mean star image against
        single images, each registered on its own centroid).
    """
    from scipy import ndimage
    idx = np.flatnonzero(span)
    tot = int((settled[idx] >= 0).sum())
    rows = []
    for c in sizes:
        kept, peaks, single = 0, [], []
        for g in range(0, len(idx) - c + 1, c):
            q = idx[g:g + c]
            if settled[q].min() < 0 or settled[q].max() != settled[q].min():
                continue
            kept += c
            if len(peaks) < 300 and g % (3 * c) == 0:
                m = np.nanmean(tr["img"][q], axis=0)
                w = np.isfinite(m).astype(float)
                s = ndimage.gaussian_filter(np.nan_to_num(m), 3) / np.maximum(ndimage.gaussian_filter(w, 3), 0.05)
                peaks.append(s.max())
                single.append(np.mean([_moved_peak(tr, i) for i in q]) if c > 1 else s.max())
        rows.append(dict(images=c, kept_pct=100.0 * kept / max(tot, 1),
                         peak_pct=100.0 * float(np.median(np.array(peaks) / np.array(single))) if peaks else float("nan")))
    return rows


def _moved_peak(tr: Dict, i: int) -> float:
    """Smoothed peak of one image at its own centroid (ADU); ``tr`` as in ``star_track``, ``i`` the image."""
    from scipy import ndimage
    m = tr["img"][i]
    w = np.isfinite(m).astype(float)
    s = ndimage.gaussian_filter(np.nan_to_num(m), 3) / np.maximum(ndimage.gaussian_filter(w, 3), 0.05)
    return float(ndimage.map_coordinates(s, [[tr["y"][i] + HALF], [tr["x"][i] + HALF]], order=1)[0])


def table(path: str, rows: Sequence[Dict]) -> None:
    """Write dicts with the same keys as a CSV file, replacing an earlier one.

    Parameters
    ----------
    path : str
        Output file.
    rows : sequence of dict
        Rows.
    """
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(out: str) -> int:
    """Measure the sequence and write the tables and the figure.

    Parameters
    ----------
    out : str
        Output folder of ``extract``.

    Returns
    -------
    status : int
        0.
    """
    d = load(out)
    z = np.load(os.path.join(out, "positions.npz"))
    pos = z["pos"]
    good = np.array([z["good"][y - HALF:y + HALF, x - HALF:x + HALF] for x, y in pos])
    tracks = star_track(d, good, pos)
    names = ["SX", "DX"]
    nod_rows, settled, info = [], [], {}
    for k, nm in enumerate(names):
        rows, s = nods(tracks[k], d["t"], d["dt"])
        settled.append(s)
        for q, r in enumerate(rows):
            nod_rows.append(dict(side=nm, nod=q, **r))
        lost = np.array([r["lost_s"] for r in rows[1:]])
        cyc = np.diff([r["t_first"] for r in rows])
        first = min(np.flatnonzero(s >= 0))
        span = slice(first, max(np.flatnonzero(s >= 0)) + 1)
        h = d["nods"][:, k]
        ok = (s >= 0) & np.isin(h, ["A", "B"])
        same = (h[ok] == "A") == (tracks[k]["at"][ok] == 0)
        if ok.any() and same.mean() < 0.5:
            same = ~same
        agree = same.mean() if ok.any() else np.nan
        by_nod = np.array([same[s[ok] == q].mean() for q in np.unique(s[ok])]) if ok.any() else np.array([])
        track_sec = d["t"][ok][~same] - np.array([rows[q]["t_first"] for q in s[ok][~same]])
        info[nm] = dict(nods=len(rows), settled_s=[float(v) for v in np.percentile([r["settled_s"] for r in rows], [16, 50, 84])],
                        nod_to_nod_s=[float(v) for v in np.percentile(cyc, [16, 50, 84])] if len(cyc) else [],
                        lost_s=[float(v) for v in np.percentile(lost, [16, 50, 84])] if len(lost) else [], lost_mean_s=float(np.mean(lost)) if len(lost) else None,
                        lost_over_30s=int((lost > 30).sum()), settled_pct=100.0 * float((s[span] >= 0).mean()),
                        rms_x_px=float(np.median([r["rms_x"] for r in rows])), rms_y_px=float(np.median([r["rms_y"] for r in rows])),
                        header_nod_agrees_pct=100.0 * float(agree), header_wrong_nods=int((by_nod < 0.5).sum()),
                        header_wrong_s_after_settling=[float(v) for v in np.percentile(track_sec, [0, 50, 100])] if track_sec.size else [])
    both = (settled[0] >= 0) & (settled[1] >= 0)
    any_ = np.flatnonzero((settled[0] >= 0) | (settled[1] >= 0))
    info["both_settled_pct"] = 100.0 * float(both[any_[0]:any_[-1] + 1].mean())
    gap = float(np.median([r["lost_s"] for r in nod_rows if r["lost_s"] == r["lost_s"]])) if len(nod_rows) > 2 else 10.0
    state = tracks[0]["at"] + 2 * tracks[1]["at"]
    times = [6, 10, 15, 20, 30, 45, 60, 75, 90, 120, 180, 300]
    noise_rows = []
    for nm, v in (("Single Pixels", d["pix"]), ("16 px Blocks", d["blk"])):
        for g in sorted({round(gap, 1), 5.0}):
            noise_rows += [dict(sample=nm, lost_s=g, **r) for r in noise_vs_nod(v, d["t"], d["dt"], times, g, state)]
    sizes = [1, 2, 5, 10, 20, 50]
    co_rows = [dict(side=nm, **r) for k, nm in enumerate(names)
               for r in coadd_loss(tracks[k], settled[k], sizes, np.isin(np.arange(len(d["t"])), np.arange(any_[0], any_[-1] + 1)))]
    # background that follows the telescope's position, and the drift from one nod to the next
    st_info = {}
    for nm, v in (("Single Pixels", d["pix"]), ("16 px Blocks", d["blk"])):
        m = [v[(state == s)].mean(0) for s in np.unique(state) if (state == s).sum() > 100]
        st_info[nm] = float(max(1.4826 * np.median(np.abs((p - q) - np.median(p - q))) for p in m for q in m)) if len(m) > 1 else None
    gaps = np.diff(np.unique(d["t"]))
    summary = dict(files=d["files"], images=len(d["t"]), image_s=d["dt"], start=d["start"], hours=float(d["t"][-1] / 3600), lost_frames=d["lost"],
                   camera_duty_pct=100.0 * len(d["t"]) * d["dt"] / float(d["t"][-1] - d["t"][0] + d["dt"]), pauses_over_5s=int((gaps > 5).sum()),
                   gap_used_s=gap, position_pattern_adu=st_info, **info)
    table(os.path.join(out, "nods.csv"), nod_rows)
    table(os.path.join(out, "noise.csv"), noise_rows)
    table(os.path.join(out, "coadds.csv"), co_rows)
    np.savez(os.path.join(out, "tracks.npz"), t=d["t"], num=d["num"], plane=d["plane"], **{f"{nm}_{q}": tracks[k][q] for k, nm in enumerate(names) for q in ("at", "x", "y", "peak")},
             SX_nod=settled[0], DX_nod=settled[1])
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    figure(os.path.join(out, "nod_strategy.png"), nod_rows, noise_rows, co_rows, d["dt"], gap)
    print(json.dumps(summary, indent=1))
    for r in noise_rows + co_rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return 0


def figure(path: str, nod_rows, noise_rows, co_rows, dt_img: float, gap: float) -> None:
    """Draw the summary figure.

    Parameters
    ----------
    path : str
        PNG file, replaced if there.
    nod_rows, noise_rows, co_rows : list of dict
        Tables of ``analyze``.
    dt_img : float
        Time per image, s.
    gap : float
        Median time lost per nod, s.
    """
    from gnomic_reduce.figures import style
    plt = style()
    cm = plt.get_cmap("viridis")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.8), constrained_layout=True)
    for k, nm in enumerate(("SX", "DX")):
        r = [q for q in nod_rows if q["side"] == nm]
        ax[0, 0].plot([q["t_first"] / 60 for q in r], [q["lost_s"] for q in r], "o^"[k], ms=3.5, color=cm(0.15 + 0.55 * k), label=nm)
        ax[0, 1].plot([q["t_first"] / 60 for q in r], [q["settled_s"] for q in r], "o^"[k], ms=3.5, color=cm(0.15 + 0.55 * k), label=nm)
        c = [q for q in co_rows if q["side"] == nm]
        ax[1, 1].plot([q["images"] * dt_img for q in c], [q["kept_pct"] for q in c], "o^"[k] + "-", ms=4, color=cm(0.15 + 0.55 * k), label=f"{nm}, Settled Time Kept")
        ax[1, 1].plot([q["images"] * dt_img for q in c], [q["peak_pct"] for q in c], "o^"[k] + "--", ms=4, mfc="white", color=cm(0.15 + 0.55 * k), label=f"{nm}, Star Peak Kept")
    for k, nm in enumerate(("Single Pixels", "16 px Blocks")):
        r = [q for q in noise_rows if q["sample"] == nm and abs(q["lost_s"] - round(gap, 1)) < 0.06]
        if r:
            ref = r[0]["photon_per_hour"] * np.sqrt(r[0]["settled_s"] / (r[0]["settled_s"] + gap))      # no time lost, no drift
            ax[1, 0].plot([q["settled_s"] for q in r], [q["per_hour"] / ref for q in r], "o^"[k] + "-", ms=4, color=cm(0.15 + 0.55 * k), label=nm)
            ax[1, 0].plot([q["settled_s"] for q in r], [q["photon_per_hour"] / ref for q in r], ":", color=cm(0.15 + 0.55 * k), label=f"{nm}, Photons Only" if k == 0 else None)
    ax[0, 0].set(title="Time Lost per Nod", xlabel="Time (min)", ylabel="Time Lost (s)", yscale="log")
    ax[0, 1].set(title="Settled Time per Nod", xlabel="Time (min)", ylabel="Settled Time (s)")
    ax[1, 0].set(title=f"Noise per Clock Time, {gap:.1f} s Lost per Nod", xlabel="Settled Time per Position (s)", ylabel="Noise / Photon Limit", xscale="log")
    ax[1, 1].set(title="Cost of Longer Coadds", xlabel="Coadd Length (s)", ylabel="Kept (%)", xscale="log")
    for q in ax.flat:
        q.legend(fontsize=6.5)
        q.tick_params(top=True, right=True, which="both")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv: Sequence[str]) -> int:
    """Run ``extract`` or ``analyze``.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when done.
    """
    from gnomic_reduce.config import dataset_json_path, load_settings
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("extract", "analyze"))
    ap.add_argument("dataset")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE, a setting of gnomic_reduce")
    a = ap.parse_args(argv)
    over = {}
    for s in a.set:
        k, _, v = s.partition("=")
        try:
            over[k] = json.loads(v)
        except ValueError:
            over[k] = v
    js = dataset_json_path(a.dataset)
    if js is None:
        ap.error(f"no dataset file for {a.dataset}")
    st = load_settings(js, over)
    out = a.out or os.path.join(st["out_root"], f"nod_strategy_{a.dataset}")
    return extract(a, st, out) if a.what == "extract" else analyze(out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
