#!/usr/bin/env python3
"""Test how far away in time the background files should be, on a GNOMIC dataset.

Runs on the work folder of a reduction that has finished its ``stars`` stage
(``reduce-gnomic DATASET --stop-after stars``), reading its coadds, star positions and which
aperture images are good (``stars.aperture_good``); it writes nothing there.

Only coadds with both apertures good take part, as targets and as backgrounds, and a background
coadd qualifies only when none of its star images lies within 2 x ``star_mask_radius`` of any of
the target's (the other nod). For each target coadd (every ``--step``-th, at most
``--max-targets``), the background is made in two ways, each followed by the reduction's own
bad-pixel masking and destriping (``background.destripe``):

- **Single file, by separation:** a qualifying coadd whose file is exactly s files away (s in
  ``--seps``, default 1 2 3 5 10 20), the nearest in time of those.
- **Nearest N:** the per-pixel median of the N qualifying coadds nearest in time (N in
  ``--nearest``, default 1 3 5 10), at least one file away.

Each result is scored around both star images, with every star image of the target and its
background coadds masked within 1 FWHM except the star scored (FWHM measured on the target):

- ``rms_1_5``: robust sigma in the annulus 1-5 FWHM (near the star), ADU.
- ``rms_5_15``: robust sigma in the annulus 5-15 FWHM, ADU.
- ``rms_field``: robust sigma of the whole frame outside every star image, ADU.
- ``rms_large``: standard deviation of the 32 x 32 px block medians outside the stars (large-
  scale structure), ADU.
- ``flux``: sum within 1 FWHM of the star, ADU; ``flux_rel`` is its ratio to the target's median
  flux over every background tried.

Outputs (in ``--out``, default ``<reduction>/bg_separation``): ``bg_separation_rows.csv`` (one
row per target, star and background), ``bg_separation_summary.csv`` (medians per background,
with the median time between target and background in minutes), and
``bg_separation.png``.

Usage
-----
    python3 test_background_separation.py /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219_f1484-1523 \\
        [--workers 24] [--step 1] [--max-targets 400] [--seps 1 2 3 5 10 20] [--nearest 1 3 5 10]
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
from gnomic_reduce.background import destripe, disk_mask  # noqa: E402
from gnomic_reduce.stars import aperture_good  # noqa: E402
from gnomic_reduce.badpix import robust_sigma  # noqa: E402
from gnomic_reduce.config import MAX_WORKERS  # noqa: E402
from gnomic_reduce.layout import quadrant_map  # noqa: E402
from gnomic_reduce.products import measure_fwhm  # noqa: E402

_G: Dict = {}


def _init(work: str, shape, bad_path: str, quads_sl):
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

    Returns
    -------
    None
        Fills ``_G``.
    """
    _G["stack"] = np.memmap(os.path.join(work, "coadds.f32"), np.float32, "r", shape=tuple(shape))
    _G["bad"] = np.load(bad_path) if bad_path else None
    _G["quads"] = quadrant_map()[quads_sl]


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
    fr = []
    for j in js:
        f = np.array(_G["stack"][j], dtype=np.float32)
        f[disk_mask(f.shape, [s[:2] for s in stars[j]], rad)] = np.nan
        fr.append(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(fr), axis=0) if len(fr) > 1 else fr[0]


def score(sub: np.ndarray, stars_i, others, fwhm: float) -> List[Dict]:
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

    Returns
    -------
    rows : list of dict
        Per star: ``star`` (index), ``rms_1_5``, ``rms_5_15``, ``rms_field``, ``rms_large``,
        ``flux``.
    """
    ny, nx = sub.shape
    allstars = [s[:2] for s in stars_i] + list(others)
    out = []
    field_mask = disk_mask(sub.shape, allstars, 5 * fwhm)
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
        r0 = int(15 * fwhm) + 2
        ya, yb, xa, xb = max(int(y) - r0, 0), min(int(y) + r0 + 1, ny), max(int(x) - r0, 0), min(int(x) + r0 + 1, nx)
        box = sub[ya:yb, xa:xb]
        dy, dx = np.mgrid[ya:yb, xa:xb]
        rr = np.hypot(dx - x, dy - y)
        other = disk_mask(sub.shape, [p for j, p in enumerate(allstars) if j != k], fwhm)[ya:yb, xa:xb]
        ok = np.isfinite(box) & ~other
        a1 = ok & (rr >= fwhm) & (rr < 5 * fwhm)
        a2 = ok & (rr >= 5 * fwhm) & (rr < 15 * fwhm)
        ap = np.isfinite(box) & (rr < fwhm)
        out.append({"star": k, "rms_1_5": robust_sigma(box[a1]), "rms_5_15": robust_sigma(box[a2]),
                    "rms_field": rms_field, "rms_large": rms_large, "flux": float(np.nansum(box[ap]))})
    return out


def _task(args) -> List[Dict]:
    """Try every background for one target coadd (worker).

    Parameters
    ----------
    args : tuple
        ``(i, variants, stars, t_s, file_k, rad, destr)``: target, list of (label, kind,
        value, js), star images per coadd, coadd times (s), file index per coadd, mask radius,
        and whether to destripe.

    Returns
    -------
    rows : list of dict
        One per variant and star.
    """
    i, variants, stars, t_s, file_k, rad, destr = args
    img = np.array(_G["stack"][i], dtype=np.float32)
    bad = _G["bad"]
    cut0 = None
    rows = []
    fwhm = None
    for label, kind, value, js in variants:
        sub = img - background_of(js, stars, rad)
        if bad is not None:
            sub[bad] = np.nan
        others = [s[:2] for j in js for s in stars[j]]
        if destr:
            destripe(sub, disk_mask(sub.shape, [s[:2] for s in stars[i]] + others, rad), _G["quads"])
        if fwhm is None:
            x, y = stars[i][0][:2]
            r = 40
            cut0 = sub[max(int(y) - r, 0):int(y) + r, max(int(x) - r, 0):int(x) + r]
            fwhm = measure_fwhm(cut0, r_max=r) or 8.0
        for s in score(sub, stars[i], others, fwhm):
            rows.append(dict(s, target=i, variant=label, kind=kind, value=value, n_bg=len(js),
                             dt_min=float(np.median(np.abs(t_s[js] - t_s[i])) / 60.0),
                             dfile=float(np.median(np.abs(file_k[js] - file_k[i]))), fwhm=fwhm))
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
    ap.add_argument("--max-targets", type=int, default=400)
    ap.add_argument("--seps", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20])
    ap.add_argument("--nearest", type=int, nargs="+", default=[1, 3, 5, 10])
    a = ap.parse_args(argv)
    work = os.path.join(a.reduction, "work")
    out = a.out or os.path.join(a.reduction, "bg_separation")
    need = [os.path.join(work, f"state_{s}.json") for s in ("inventory", "coadd", "stars")]
    if not all(os.path.exists(p) for p in need):
        print(f"{work}: run reduce-gnomic with --stop-after stars first", file=sys.stderr)
        return 2
    names = ["bg_separation_rows.csv", "bg_separation_summary.csv", "bg_separation.png"]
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
    targets = [i for i in range(len(rows)) if both[i]][::a.step][:a.max_targets]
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
                variants.append((f"sep {s}", "separation", s, [cands[0]]))
        for n in a.nearest:
            if qual:
                variants.append((f"nearest {n}", "nearest", n, qual[:n]))
        if variants:
            tasks.append((i, variants, stars, t_s, file_k, rad, bool(st["destripe"])))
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
    ctx = mp.get_context("spawn")
    res: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, MAX_WORKERS, len(tasks))), mp_context=ctx,
                             initializer=_init, initargs=(work, shape, bad_path if os.path.exists(bad_path) else "", quads_sl)) as ex:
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
    cols = ["target", "star", "variant", "kind", "value", "n_bg", "dt_min", "dfile", "fwhm", "rms_1_5", "rms_5_15",
            "rms_field", "rms_large", "flux", "flux_rel"]
    with open(os.path.join(out, names[0]), "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(res)
    summ = []
    labels = [f"sep {s}" for s in a.seps] + [f"nearest {n}" for n in a.nearest]
    for lab in labels:
        rr = [r for r in res if r["variant"] == lab]
        if not rr:
            continue
        summ.append({"variant": lab, "kind": rr[0]["kind"], "value": rr[0]["value"],
                     "n_targets": len({r["target"] for r in rr}), "dt_min_median": float(np.median([r["dt_min"] for r in rr])),
                     "dfile_median": float(np.median([r["dfile"] for r in rr])),
                     **{f"{m}_median": float(np.nanmedian([r[m] for r in rr])) for m in
                        ("rms_1_5", "rms_5_15", "rms_field", "rms_large", "flux_rel")}})
    with open(os.path.join(out, names[1]), "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    figure(os.path.join(out, names[2]), summ, os.path.basename(os.path.normpath(a.reduction)))
    for s in summ:
        print(f"  {s['variant']:>11}: n={s['n_targets']:4d} {s['dfile_median']:5.1f} files, {s['dt_min_median']:6.2f} min  rms 1-5 FWHM "
              f"{s['rms_1_5_median']:.2f}  5-15 {s['rms_5_15_median']:.2f}  field {s['rms_field_median']:.2f}  "
              f"large {s['rms_large_median']:.2f}  flux {s['flux_rel_median']:.3f}")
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
        2 x 3 panels at page width. Top row, single background files against their distance
        in files (log axis, ticks at the tested separations): (a) median robust sigma at 1-5
        and 5-15 FWHM, (b) field and 32 px block sigma, (c) median relative flux. Bottom row,
        the same metrics for the nearest-N medians against N. Viridis colors, one per metric;
        circles and squares, keyed.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gnomic_reduce.figures import style
    plt = style()
    if os.path.exists(path):
        raise FileExistsError(path)
    rows_by = {"separation": [s for s in summ if s["kind"] == "separation"],
               "nearest": [s for s in summ if s["kind"] == "nearest"]}
    cm = plt.get_cmap("viridis")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    mets = [([("rms_1_5_median", "1-5 FWHM", "o"), ("rms_5_15_median", "5-15 FWHM", "s")], "Residual Sigma (ADU)", "Near the Star"),
            ([("rms_field_median", "Field", "o"), ("rms_large_median", "32 px Blocks", "s")], "Residual Sigma (ADU)", "Field and Large Scale"),
            ([("flux_rel_median", "Flux Kept", "o")], "Flux / Target Median", "Star Flux")]
    for r, (kind, xlab) in enumerate((("separation", "Distance to Background File (Files)"),
                                      ("nearest", "Nearest N Coadds of the Other Nod"))):
        data = rows_by[kind]
        for c, (ml, ylab, title) in enumerate(mets):
            ax = axs[r, c]
            if not data:
                ax.set_axis_off()
                continue
            for k, (m, lab, mk) in enumerate(ml):
                ax.plot([s["value"] for s in data], [s[m] for s in data], mk + "-", color=cm(0.15 + 0.6 * k), ms=4, label=lab)
            ax.set_xscale("log")
            ticks = [s["value"] for s in data]
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(t) for t in ticks])
            ax.minorticks_off()
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.margins(x=0.1, y=0.15)
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab)
            ax.set_title(f"{title}, {'Single File' if kind == 'separation' else 'Median of N'}")
            if len(ml) > 1:
                ax.legend(fontsize=7)
    fig.suptitle(f"{name}: Background From the Other Nod", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
