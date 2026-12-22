#!/usr/bin/env python3
"""Test how far away in time the background files should be, on a GNOMIC dataset.

Runs on the work folder of a reduction that has finished its ``stars`` stage
(``reduce-gnomic DATASET --stop-after stars``), reading its coadds, star positions and which
aperture images are good (``stars.aperture_good``); it writes nothing there.

Only coadds with both apertures good take part, as targets and as backgrounds, and a background
coadd qualifies only when none of its star images lies within 2 x ``star_mask_radius`` of any of
the target's (the other nod). Targets are every ``--step``-th such coadd; when there are more
than ``--max-targets``, that many are taken evenly spaced over the sequence. The background is made in two ways, each followed by the reduction's own
bad-pixel masking and destriping (``background.destripe``):

- **Single file, by separation:** a qualifying coadd whose file is exactly s files away (s in
  ``--seps``, default 1 2 3 5 10 20), the nearest in time of those.
- **Nearest N:** the per-pixel median of the N qualifying coadds nearest in time (N in
  ``--nearest``, default 1 3 5 10), at least one file away.
- **Selection rules and fits** (``kind`` "rule"), by the reduction's own
  ``background.choose_background`` and ``background.bg_model``, with frames counted in raw
  frames per coadd (``n_read``):

  - ``frames F``: the nearest coadds holding at least F raw frames, however far (F in
    ``--min-frames``, default 400 1000 2000 4000).
  - ``window W``: every qualifying coadd within W minutes, at least ``--window-min-frames``
    (default 1000) raw frames (W in ``--windows``, default 5 10 20).
  - ``window 10 balanced``: as ``window 10``, equal frames before and after.
  - ``window 10 scale``, ``window 10 pca K`` (K in ``--pca-k``, default 3 10), and
    ``window 10 balanced scale``: the same coadds, with the model fitted to the target per
    aperture (``bg_fit``); each star is scored on its own aperture's model.

- **PCA in a box** (``kind`` "pcabox", ``background.bg_model`` with ``bg_fit`` "pcabox"): the
  median of the nearest 2000 raw frames (within 2.5 min) outside a box of half size ``radius`` +
  ``pos_tol`` around the target's nod position, and inside it K principal components of the
  opposite nod's coadds within W minutes (W in ``--pcabox-windows``, default 10, 30 and 0 = the
  whole sequence; K in ``--pcabox-k``, default 5, 10 and 20), fitted with the stars, the unlit
  field and the crossed field stops masked (``gnomic_reduce.pcabox``). The libraries are written
  once to ``pcalib/`` in ``--out`` (several GB for a full night).

Every variant can be left out with an empty list (``--seps``, ``--nearest`` and so on with no
values). The fit variants' ``n_bg`` and ``dt_min`` describe the coadds, not the fit.

Each result is scored around both star images, with every star image of the target and its
background coadds masked within 1 FWHM except the star scored (FWHM measured on the target):

- ``rms_1_5``: robust sigma in the annulus 1-5 FWHM (near the star), ADU.
- ``rms_5_15``: robust sigma in the annulus 5-15 FWHM, ADU.
- ``rms_field``: robust sigma of the whole frame outside every star image, ADU.
- ``rms_large``: standard deviation of the 32 x 32 px block medians outside the stars (large-
  scale structure), ADU.
- ``rms_cut``: robust sigma from 1 FWHM out to ``radius`` (the cut the products keep), ADU.
- ``flux``: sum within 1 FWHM of the star, ADU; ``flux_rel`` is its ratio to the target's median
  flux over every background tried.
- ``fit_a``, ``fit_b``: the fit's scale and offset (``scale`` and ``pca``; NaN for medians).

The sigmas are measured only in the lit field away from its edges (``background.fit_region``,
of the median of 21 coadds spread over the sequence), and the fits use only those pixels too, as
the reduction does; the map is written to ``fit_region.npy`` in ``--out``. The rows of the
crossed field stops between the apertures (``bg_exclude_y``, ``--exclude-y``) are left out of
both, and each star is scored only on its own side of them. Off the lit field a
fitted offset b would show as residual that says nothing about the sky.

Outputs (in ``--out``, default ``<reduction>/bg_separation``): ``bg_separation_rows.csv`` (one
row per target, star and background), ``bg_separation_summary.csv`` (medians per background,
with the median time between target and background in minutes), and
``bg_separation.png``.

Usage
-----
    python3 test_background_separation.py /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219_f1484-1523 \\
        [--workers 24] [--step 1] [--max-targets 100] [--seps 1 2 3 5 10 20] [--nearest 1 3 5 10]
        [--min-frames 400 1000 2000 4000] [--windows 5 10 20] [--window-min-frames 1000] [--pca-k 3 10]
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce.background import (bg_model, choose_background, destripe, disk_mask, fit_region,  # noqa: E402
                                       lobe_rows, median_background)
from gnomic_reduce.stars import aperture_good  # noqa: E402
from gnomic_reduce.badpix import robust_sigma  # noqa: E402
from gnomic_reduce.config import MAX_WORKERS  # noqa: E402
from gnomic_reduce.layout import quadrant_map  # noqa: E402
from gnomic_reduce.products import measure_fwhm  # noqa: E402

_G: Dict = {}


def _init(work: str, shape, bad_path: str, quads_sl, region_path: str = "", pcab_args=None):
    """Open the coadds and maps once per worker.

    Parameters
    ----------
    work : str
        Reduction work folder.
    shape : tuple of int
        Coadd stack shape (n, ny, nx).
    bad_path : str
        Bad-pixel map (``.npy``) or "".
    quads_sl : tuple
        Slices of the quadrant map that give the frame.
    region_path : str, default ""
        ``background.fit_region`` map (``.npy``) or "".
    pcab_args : tuple, optional
        ``(folder, t_s)`` for ``pcabox.PcaBox``.

    Returns
    -------
    None
        Fills ``_G``.
    """
    _G["stack"] = np.memmap(os.path.join(work, "coadds.f32"), np.float32, "r", shape=tuple(shape))
    _G["bad"] = np.load(bad_path) if bad_path else None
    _G["quads"] = quadrant_map()[quads_sl]
    _G["region"] = np.load(region_path) if region_path else None
    if pcab_args:
        from gnomic_reduce.pcabox import PcaBox
        _G["pcab"] = PcaBox(*pcab_args)


def background_of(js: List[int], stars, rad: float) -> np.ndarray:
    """Median of background coadds with their own stars masked.

    Parameters
    ----------
    js : list of int
        Background coadds.
    stars : list of list
        Star images per coadd.
    rad : float
        Mask radius, pixels.

    Returns
    -------
    bg : ndarray, shape (ny, nx)
        Per-pixel NaN-ignoring median (the coadd itself for one).
    """
    return median_background(js, stars, rad, _G["stack"])


def score(sub: np.ndarray, stars_i, others, fwhm: float, radius: float = 200.0,
          lit: np.ndarray = None, st: Dict = None) -> List[Dict]:
    """Score one background-subtracted coadd around each of its star images.

    Parameters
    ----------
    sub : ndarray, shape (ny, nx)
        Target minus background, bad pixels NaN, destriped.
    stars_i : list
        The target's star images.
    others : list of (x, y)
        The background coadds' star positions.
    fwhm : float
        FWHM, pixels.
    radius : float, default 200
        Cut radius, pixels (``rms_cut``).
    lit : ndarray of bool, shape (ny, nx), optional
        Pixels that the sigmas may use (``background.fit_region``: the lit field away from its
        edges, less the crossed field stops); default all. The flux is summed regardless.
    st : dict, optional
        Settings; with ``bg_exclude_y``, each star's annuli and cut use only its own side of the
        crossed field stops (``background.lobe_rows``).

    Returns
    -------
    rows : list of dict
        Per star: ``star`` (index), ``rms_1_5``, ``rms_5_15``, ``rms_cut``, ``rms_field``,
        ``rms_large``, ``flux``.
    """
    ny, nx = sub.shape
    allstars = [s[:2] for s in stars_i] + list(others)
    out = []
    field_mask = disk_mask(sub.shape, allstars, 5 * fwhm)
    if lit is not None:
        field_mask = field_mask | ~lit
    fv = sub[~field_mask & np.isfinite(sub)]
    rms_field = robust_sigma(fv[::3])
    b = 32
    blk = np.where(field_mask, np.nan, sub)[:ny // b * b, :nx // b * b].reshape(ny // b, b, nx // b, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bm = np.nanmedian(blk.transpose(0, 2, 1, 3).reshape(ny // b, nx // b, -1), axis=2)
    rms_large = float(np.nanstd(bm)) if np.isfinite(bm).sum() > 3 else float("nan")
    for k, s in enumerate(stars_i):
        x, y = s[:2]
        r0 = int(max(15 * fwhm, radius)) + 2
        ya, yb, xa, xb = max(int(y) - r0, 0), min(int(y) + r0 + 1, ny), max(int(x) - r0, 0), min(int(x) + r0 + 1, nx)
        box = sub[ya:yb, xa:xb]
        dy, dx = np.mgrid[ya:yb, xa:xb]
        rr = np.hypot(dx - x, dy - y)
        other = disk_mask(sub.shape, [p for j, p in enumerate(allstars) if j != k], fwhm)[ya:yb, xa:xb]
        ok = np.isfinite(box) & ~other
        if lit is not None:
            ok &= lit[ya:yb, xa:xb]
        if st is not None:
            ok &= lobe_rows(ny, y, st)[ya:yb][:, None]
        a1 = ok & (rr >= fwhm) & (rr < 5 * fwhm)
        a2 = ok & (rr >= 5 * fwhm) & (rr < 15 * fwhm)
        ap = np.isfinite(box) & (rr < fwhm)
        ac = ok & (rr >= fwhm) & (rr < radius)
        out.append({"star": k, "rms_1_5": robust_sigma(box[a1]), "rms_5_15": robust_sigma(box[a2]),
                    "rms_cut": robust_sigma(box[ac]),
                    "rms_field": rms_field, "rms_large": rms_large, "flux": float(np.nansum(box[ap]))})
    return out


def _task(args) -> List[Dict]:
    """Try every background for one target coadd (worker).

    Parameters
    ----------
    args : tuple
        ``(i, variants, stars, t_s, file_k, rad, destr, st)``: target, list of (label, kind,
        value, js, fit), star images per coadd, coadd times (s), file index per coadd, mask
        radius, whether to destripe, and the settings for ``bg_model`` (``fit`` "median",
        "scale", "pca K" or "pcabox W K": K components of the opposite nod's library within W
        minutes, W 0 = the whole sequence).

    Returns
    -------
    rows : list of dict
        One per variant and star.
    """
    i, variants, stars, t_s, file_k, rad, destr, st = args
    img = np.array(_G["stack"][i], dtype=np.float32)
    bad = _G["bad"]
    rows = []
    fwhm = None
    meds: Dict = {}
    for label, kind, value, js, fit in variants:
        key = tuple(js)
        if key not in meds:
            meds[key] = background_of(js, stars, rad)
        if fit == "median":
            models = [(None, meds[key], {})]
        else:
            parts = fit.split()
            if parts[0] == "pcabox":
                sf = dict(st, bg_fit="pcabox", bg_pca_window_min=float(parts[1]), bg_pca_k=int(parts[2]))
            else:
                sf = dict(st, bg_fit=parts[0], bg_pca_k=int(parts[1]) if len(parts) > 1 else 0)
            models = [(k, *bg_model(i, js, k, stars, sf, _G["stack"], bad, meds[key], _G["region"], _G.get("pcab")))
                      for k in range(len(stars[i]))]
        others = [s[:2] for j in js for s in stars[j]]
        for kstar, bg, info in models:
            sub = img - bg
            if bad is not None:
                sub[bad] = np.nan
            if destr:
                destripe(sub, disk_mask(sub.shape, [s[:2] for s in stars[i]] + others, rad), _G["quads"])
            if fwhm is None:
                x, y = stars[i][0][:2]
                r = 40
                cut0 = sub[max(int(y) - r, 0):int(y) + r, max(int(x) - r, 0):int(x) + r]
                fwhm = measure_fwhm(cut0, r_max=r) or 8.0
            for s in score(sub, stars[i], others, fwhm, float(st["radius"]), _G["region"], st):
                if kstar is not None and s["star"] != kstar:
                    continue
                pcb = info.get("fit") == "pcabox"
                rows.append(dict(s, target=i, variant=label, kind=kind, value=value,
                                 n_bg=info.get("n_lib", 0) if pcb else len(js),
                                 dt_min=float(np.median(np.abs(t_s[js] - t_s[i])) / 60.0),
                                 dt_max_min=float(info.get("dt_max_min", np.nan)) if pcb else
                                 float(np.max(np.abs(t_s[js] - t_s[i])) / 60.0),
                                 fallback=bool(info.get("fallback")),
                                 dfile=float(np.median(np.abs(file_k[js] - file_k[i]))), fwhm=fwhm,
                                 fit_a=float(info.get("a", np.nan)), fit_b=float(info.get("b", np.nan))))
    return rows


def main(argv: List[str]) -> int:
    """Run the test.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 when the reduction has no stars stage or the outputs exist.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reduction")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--max-targets", type=int, default=100)
    ap.add_argument("--seps", type=int, nargs="*", default=[1, 2, 3, 5, 10, 20])
    ap.add_argument("--nearest", type=int, nargs="*", default=[1, 3, 5, 10])
    ap.add_argument("--min-frames", type=int, nargs="*", default=[400, 1000, 2000, 4000])
    ap.add_argument("--windows", type=float, nargs="*", default=[5.0, 10.0, 20.0])
    ap.add_argument("--window-min-frames", type=int, default=1000)
    ap.add_argument("--pca-k", type=int, nargs="*", default=[3, 10])
    ap.add_argument("--pcabox-windows", type=float, nargs="*", default=[10.0, 30.0, 0.0],
                    help="library windows (min) for the pcabox variants; 0 = the whole sequence")
    ap.add_argument("--pcabox-k", type=int, nargs="*", default=[5, 10, 20])
    ap.add_argument("--exclude-y", type=int, nargs="*", help="rows lo hi of the crossed field stops (default: the "
                    "reduction's bg_exclude_y, else gnomic_reduce's default); no values = no band")
    a = ap.parse_args(argv)
    work = os.path.join(a.reduction, "work")
    out = a.out or os.path.join(a.reduction, "bg_separation")
    need = [os.path.join(work, f"state_{s}.json") for s in ("inventory", "coadd", "stars")]
    if not all(os.path.exists(p) for p in need):
        print(f"{work}: run reduce-gnomic with --stop-after stars first", file=sys.stderr)
        return 2
    names = ["bg_separation_rows.csv", "bg_separation_summary.csv", "bg_separation.png", "fit_region.npy"]
    os.makedirs(out, exist_ok=True)
    if any(os.path.exists(os.path.join(out, n)) for n in names):
        print(f"outputs exist in {out}; nothing written", file=sys.stderr)
        return 2
    files = json.load(open(need[0]))
    rows = json.load(open(need[1]))
    ss = json.load(open(need[2]))
    settings = sorted(f for f in os.listdir(a.reduction) if f.startswith("settings_"))
    st = json.load(open(os.path.join(a.reduction, settings[-1])))
    stars = ss["stars"]
    if "why" in ss:
        why = ss["why"]
    else:
        sp = os.path.join(work, "aperture_split.json")
        _, why, _ = aperture_good(stars, st, json.load(open(sp))["split_y"] if os.path.exists(sp) else None)
    both = np.array([all(w == "ok" for w in row) for row in why])
    f0 = files[0]
    shape = (len(rows), 2048, 2048) if f0["full"] else (len(rows), f0["ny"], f0["nx"])
    quads_sl = (slice(None), slice(None)) if f0["full"] else (slice(f0["y0"], f0["y0"] + f0["ny"]), slice(f0["x0"], f0["x0"] + f0["nx"]))
    t_s = np.array([r["t_mid_s"] for r in rows])
    file_k = np.array([r["file"] for r in rows])
    rad = float(st["star_mask_radius"])
    sep2 = 2 * rad
    cand = [i for i in range(len(rows)) if both[i]][::a.step]
    if len(cand) > a.max_targets:
        cand = [cand[q] for q in np.unique(np.linspace(0, len(cand) - 1, a.max_targets).astype(int))]
    targets = cand
    nfr = np.array([int(r.get("n_read") or r.get("n") or 1) for r in rows])
    good2 = [[bool(b)] * 2 for b in both]
    base = dict(st, bg_n=0, bg_min_gap=1, bg_balance=False, bg_fit_rin=st.get("bg_fit_rin", 80.0))
    if a.exclude_y is not None:
        base["bg_exclude_y"] = a.exclude_y or None
    elif "bg_exclude_y" not in base:
        from gnomic_reduce.config import GNOMIC_DEFAULTS
        base["bg_exclude_y"] = GNOMIC_DEFAULTS["bg_exclude_y"]
    st = dict(st, bg_exclude_y=base["bg_exclude_y"])
    print(f"crossed field stops left out: rows {base['bg_exclude_y']}", flush=True)

    def rule(i: int, window: float, minf: int, balance: bool = False) -> List[int]:
        """Background coadds for target i by the reduction's rule, both apertures good."""
        return choose_background(i, 0, t_s, file_k, good2, stars, dict(base, bg_window_min=window,
                                 bg_min_frames=minf, bg_balance=balance), nfr)
    pos = [np.array([s[:2] for s in q]) if len(q) else np.zeros((0, 2)) for q in stars]

    def far(i: int, j: int) -> bool:
        """True when no star image of coadd j lies within 2 x star_mask_radius of coadd i's."""
        d = np.hypot(pos[i][:, None, 0] - pos[j][None, :, 0], pos[i][:, None, 1] - pos[j][None, :, 1])
        return bool(d.min() > sep2)

    tasks = []
    for i in targets:
        variants = []
        order = np.argsort(np.abs(t_s - t_s[i]), kind="stable")
        qual = [int(j) for j in order if both[j] and file_k[j] != file_k[i] and far(i, j)]
        for s in a.seps:
            cands = [j for j in qual if abs(file_k[j] - file_k[i]) == s]
            if cands:
                variants.append((f"sep {s}", "separation", s, [cands[0]], "median"))
        for n in a.nearest:
            if qual:
                variants.append((f"nearest {n}", "nearest", n, qual[:n], "median"))
        for f in a.min_frames:
            js = rule(i, 0.0, f)
            if js:
                variants.append((f"frames {f}", "rule", f, js, "median"))
        for w in a.windows:
            js = rule(i, w, a.window_min_frames)
            if js:
                variants.append((f"window {w:g}", "rule", w, js, "median"))
        jw = rule(i, 10.0, a.window_min_frames)
        jb = rule(i, 10.0, a.window_min_frames, True)
        if jb:
            variants.append(("window 10 balanced", "rule", 10, jb, "median"))
            variants.append(("window 10 balanced scale", "rule", 10, jb, "scale"))
        if jw:
            variants.append(("window 10 scale", "rule", 10, jw, "scale"))
            for kk in a.pca_k:
                variants.append((f"window 10 pca {kk}", "rule", 10, jw, f"pca {kk}"))
        j2 = rule(i, 2.5, 2000)
        if j2:
            for w in a.pcabox_windows:
                for kk in a.pcabox_k:
                    variants.append((f"pcabox {'all' if w <= 0 else f'{w:g} min'} k{kk}", "pcabox", w, j2, f"pcabox {w:g} {kk}"))
        if variants:
            tasks.append((i, variants, stars, t_s, file_k, rad, bool(st["destripe"]), base))
    if not tasks:
        from collections import Counter
        nstar = Counter(len(s) for s in stars)
        print("no target coadd has a background at another nod position; nothing written.\n"
              f"  coadds: {len(rows)}; star images per coadd (count: coadds): {dict(sorted(nstar.items()))}; "
              f"n_stars setting: {st['n_stars']}\n"
              f"  coadds with every aperture good: {int(both.sum())}\n"
              "  One position means no nods: reduce with --set bg_mode=spatial. Too few star images per coadd: "
              "check n_stars (1 if one aperture or overlapped beams) and star_snr_min.", file=sys.stderr)
        return 2
    print(f"{len(tasks)} targets, {sum(len(t[1]) for t in tasks)} backgrounds; {a.workers} workers", flush=True)
    bad_path = os.path.join(work, "bad_frame.npy")
    region_path = os.path.join(out, "fit_region.npy")
    reg = fit_region(np.memmap(os.path.join(work, "coadds.f32"), np.float32, "r", shape=shape), st)
    with open(region_path, "xb") as fh:
        np.save(fh, reg)
    print(f"lit field away from its edges (scores and fits): {100 * reg.mean():.1f}% of the frame", flush=True)
    pcab_args = None
    if a.pcabox_windows and a.pcabox_k:
        from gnomic_reduce import pcabox
        folder = os.path.join(out, "pcalib")
        libs = pcabox.plan(stars, why, ss["mains"], dict(base, pos_tol=st.get("pos_tol", 30)), shape[1:])
        bad = np.load(bad_path) if os.path.exists(bad_path) else None
        pcabox.build(os.path.join(work, "coadds.f32"), shape, libs, reg, bad,
                     dict(base, pos_tol=st.get("pos_tol", 30)), folder, min(a.workers, MAX_WORKERS))
        pcab_args = (folder, t_s)
    ctx = mp.get_context("spawn")
    res: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, MAX_WORKERS, len(tasks))), mp_context=ctx,
                             initializer=_init, initargs=(work, shape, bad_path if os.path.exists(bad_path) else "", quads_sl, region_path,
                                       pcab_args)) as ex:
        for k, rr in enumerate(ex.map(_task, tasks), 1):
            res.extend(rr)
            if k % 20 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} targets", flush=True)
    # flux relative to the target's median over all backgrounds, per star
    by = {}
    for r in res:
        by.setdefault((r["target"], r["star"]), []).append(r["flux"])
    for r in res:
        m = np.median(by[(r["target"], r["star"])])
        r["flux_rel"] = r["flux"] / m if m else float("nan")
    cols = ["target", "star", "variant", "kind", "value", "n_bg", "dt_min", "dt_max_min", "fallback", "dfile", "fwhm", "rms_1_5", "rms_5_15",
            "rms_cut", "rms_field", "rms_large", "flux", "flux_rel", "fit_a", "fit_b"]
    with open(os.path.join(out, names[0]), "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(res)
    summ = []
    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN fit_a/fit_b of median variants
    seen = list(dict.fromkeys((r["kind"], r["value"], r["variant"]) for r in res))
    kord = {"separation": 0, "nearest": 1, "rule": 2, "pcabox": 3}
    labels = [v for _, _, v in sorted(seen, key=lambda t: (kord[t[0]], t[1] if t[0] not in ("rule", "pcabox") else 0,
                                                           seen.index(t)))]
    for lab in labels:
        rr = [r for r in res if r["variant"] == lab]
        if not rr:
            continue
        summ.append({"variant": lab, "kind": rr[0]["kind"], "value": rr[0]["value"],
                     "n_targets": len({r["target"] for r in rr}), "n_bg_median": float(np.median([r["n_bg"] for r in rr])),
                     "dt_min_median": float(np.median([r["dt_min"] for r in rr])),
                     "dt_max_min_median": float(np.median([r["dt_max_min"] for r in rr])),
                     "dfile_median": float(np.median([r["dfile"] for r in rr])),
                     **{f"{m}_median": float(np.nanmedian([r[m] for r in rr])) for m in
                        ("rms_1_5", "rms_5_15", "rms_cut", "rms_field", "rms_large", "flux_rel", "fit_a", "fit_b")}})
    with open(os.path.join(out, names[1]), "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    figure(os.path.join(out, names[2]), summ, os.path.basename(os.path.normpath(a.reduction)))
    for s in summ:
        print(f"  {s['variant']:>24}: n={s['n_targets']:4d} {s['n_bg_median']:4.0f} coadds, {s['dt_min_median']:6.2f} min "
              f"(farthest {s['dt_max_min_median']:5.2f})  rms 1-5 FWHM "
              f"{s['rms_1_5_median']:.2f}  5-15 {s['rms_5_15_median']:.2f}  cut {s['rms_cut_median']:.2f}  field {s['rms_field_median']:.2f}  "
              f"large {s['rms_large_median']:.2f}  flux {s['flux_rel_median']:.3f}"
              + (f"  a {s['fit_a_median']:.4f} b {s['fit_b_median']:.1f}" if np.isfinite(s['fit_a_median']) else ""))
    print(f"done: {out}")
    return 0


def figure(path: str, summ: List[Dict], name: str) -> None:
    """Draw the residual against the background's distance and against N.

    Parameters
    ----------
    path : str
        PNG path; must not exist.
    summ : list of dict
        Summary rows.
    name : str
        Dataset name for the title.

    Returns
    -------
    None
        3 x 3 panels at page width. Top row, single background files against their distance
        in files (log axis, ticks at the tested separations): (a) median robust sigma at 1-5
        FWHM, 5-15 FWHM and over the cut, (b) field and 32 px block sigma, (c) median relative flux. Middle row,
        the same metrics for the nearest-N medians against N. Bottom row, the same metrics for
        the selection rules and fits (pcabox variants included), one labeled position per variant. Viridis colors, one
        per metric; circles, squares and triangles, keyed in the top row. A row with no variants is left blank.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gnomic_reduce.figures import style
    plt = style()
    if os.path.exists(path):
        raise FileExistsError(path)
    rows_by = {k: [s for s in summ if s["kind"] == k] for k in ("separation", "nearest")}
    rows_by["rule"] = [s for s in summ if s["kind"] in ("rule", "pcabox")]
    cm = plt.get_cmap("viridis")
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 8.4), constrained_layout=True)
    mets = [([("rms_1_5_median", "1-5 FWHM", "o"), ("rms_5_15_median", "5-15 FWHM", "s"), ("rms_cut_median", "Cut", "^")],
             "Residual Sigma (ADU)", "Near the Star"),
            ([("rms_field_median", "Field", "o"), ("rms_large_median", "32 px Blocks", "s")], "Residual Sigma (ADU)", "Field and Large Scale"),
            ([("flux_rel_median", "Flux Kept", "o")], "Flux / Target Median", "Star Flux")]
    for r, (kind, xlab) in enumerate((("separation", "Distance to Background File (Files)"),
                                      ("nearest", "Nearest N Coadds of the Other Nod"),
                                      ("rule", "Selection Rule and Fit"))):
        data = rows_by[kind]
        for c, (ml, ylab, title) in enumerate(mets):
            ax = axs[r, c]
            if not data:
                ax.set_axis_off()
                continue
            if kind == "rule":
                xs = list(range(len(data)))
                for k, (m, lab, mk) in enumerate(ml):
                    ax.plot(xs, [s[m] for s in data], mk, color=cm(0.15 + 0.35 * k), ms=4, label=lab)
                ax.set_xticks(xs)
                ax.set_xticklabels([s["variant"] for s in data], rotation=60, ha="right", fontsize=6)
            else:
                for k, (m, lab, mk) in enumerate(ml):
                    ax.plot([s["value"] for s in data], [s[m] for s in data], mk + "-", color=cm(0.15 + 0.35 * k), ms=4, label=lab)
                ax.set_xscale("log")
                ticks = [s["value"] for s in data]
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(t) for t in ticks])
            ax.minorticks_off()
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.margins(x=0.1, y=0.15)
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab)
            ax.set_title(f"{title}, {dict(separation='Single File', nearest='Median of N', rule='Rules')[kind]}")
            if len(ml) > 1 and r == 0:          # same metrics in every row: keyed once, in the top row
                ax.legend(fontsize=7)
    fig.suptitle(f"{name}: Background From the Other Nod", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
