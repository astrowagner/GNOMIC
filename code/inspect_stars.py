#!/usr/bin/env python3
"""Look at what a reduction's stars stage found, and at its bad-pixel mask.

Reads a reduction folder after ``--stop-after stars`` (or later): its coadds, star images, nod
positions and settings. Writes nothing there except one new figure in ``<reduction>/inspect/``.

Usage
-----
    python3 inspect_stars.py /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219_f1484-1523 [--coadds 0 80 159]

Prints
------
- The bad-pixel mask's share of pixels per bit (from the mask named in the run's settings) and
  in all.
- The share of the frame searched for stars (``work/allowed.npy``, when the run made one).
- For each aperture (s1, s2): the spread of its position over the coadds (median, 1st and 99th
  percentile of X and Y, and standard deviation) and its peak S/N. A spread far below a pixel,
  in data without nods or guiding, points to a fixed feature rather than a star.

Figure ``inspect/inspect_stars_<time>.png``
-------------------------------------------
Top row: three coadds, whole frame in detector X/Y (Y up), Inferno, 1st-99.5th percentile of
the good pixels, bad pixels gray, star images circled (s1 white, s2 cyan), the edge of the
search region drawn in white where the run saved one. Bottom row: 81 x 81 px
around s1 and s2 of the first of them, bad pixels gray; and the positions of s1 and s2 against
time, minus their medians (X filled, Y open; keyed above the panel).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce.badpix import BITS  # noqa: E402
from gnomic_reduce.figures import style  # noqa: E402


def main(argv):
    """Run the inspection.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 when the stars stage has not run.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reduction")
    ap.add_argument("--coadds", type=int, nargs="+")
    a = ap.parse_args(argv)
    work = os.path.join(a.reduction, "work")
    need = [os.path.join(work, f"state_{s}.json") for s in ("inventory", "coadd", "stars")]
    if not all(os.path.exists(p) for p in need):
        print(f"{work}: the stars stage has not run", file=sys.stderr)
        return 2
    files = json.load(open(need[0]))
    rows = json.load(open(need[1]))
    ss = json.load(open(need[2]))
    st = json.load(open(os.path.join(a.reduction, sorted(f for f in os.listdir(a.reduction) if f.startswith("settings_"))[-1])))
    names = list(st.get("sides") or ["s1", "s2"]) + ["s3", "s4"]
    f0 = files[0]
    n = len(rows)
    shape = (n, 2048, 2048) if f0["full"] else (n, f0["ny"], f0["nx"])
    stack = np.memmap(os.path.join(work, "coadds.f32"), np.float32, "r", shape=shape)
    bad = np.load(os.path.join(work, "bad_frame.npy")) if os.path.exists(os.path.join(work, "bad_frame.npy")) else None

    if st.get("badpix"):
        bits = fits.getdata(st["badpix"]).astype(np.uint32)
        print(f"mask {st['badpix']}:")
        for name, b in BITS.items():
            print(f"  {name:10s} (bit {b:3d}): {100 * ((bits & b) != 0).mean():6.2f}%")
        print(f"  any flag         : {100 * (bits != 0).mean():6.2f}%")

    allowed = None
    if os.path.exists(os.path.join(work, "aperture_split.json")):
        sp = json.load(open(os.path.join(work, "aperture_split.json")))
        print(f"apertures: SX below detector Y {sp['split_y']:.1f}, DX above ({sp['how']})")
    if os.path.exists(os.path.join(work, "allowed.npy")):
        allowed = np.load(os.path.join(work, "allowed.npy"))
        print(f"search region: {100 * allowed.mean():.1f}% of the frame")
    stars = ss["stars"]
    for k in range(int(st["n_stars"])):
        p = np.array([s[k][:3] for s in stars if len(s) > k and s[k][2] > 0])
        if not p.size:
            continue
        print(f"{names[k]}: X median {np.median(p[:, 0]):.1f} (1-99%: {np.percentile(p[:, 0], 1):.1f} to "
              f"{np.percentile(p[:, 0], 99):.1f}), Y median {np.median(p[:, 1]):.1f} (1-99%: "
              f"{np.percentile(p[:, 1], 1):.1f} to {np.percentile(p[:, 1], 99):.1f}), peak S/N median "
              f"{np.median(p[:, 2]):.0f}, position spread (std) {np.std(p[:, 0]):.3g} px in X, "
              f"{np.std(p[:, 1]):.3g} px in Y")

    idx = a.coadds or [0, n // 2, n - 1]
    plt = style()
    cm = plt.get_cmap("inferno").copy()
    cm.set_bad("0.6")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.2), constrained_layout=True)
    for ax, i in zip(axs[0], idx):
        img = np.array(stack[i], dtype=np.float32)
        good = np.isfinite(img) & (~bad if bad is not None else True)
        vmin, vmax = np.percentile(img[good], [1, 99.5])
        show = np.where(good, img, np.nan)
        im = ax.imshow(show, cmap=cm, vmin=vmin, vmax=vmax)
        if allowed is not None and 0 < allowed.mean() < 1:
            ax.contour(allowed.astype(float), levels=[0.5], colors="white", linewidths=0.6)
        for k, s in enumerate(stars[i]):
            if s[2] <= 0:
                continue
            ax.plot(s[0], s[1], "o", mfc="none", mec="white" if k == 0 else "cyan", ms=10, mew=1)
        ax.set_title(f"Coadd {i}, File {rows[i]['num']}", fontsize=8)
        ax.set_xlabel("Detector X (px)")
        ax.set_ylabel("Detector Y (px)")
        fig.colorbar(im, ax=ax, shrink=0.6 * min(1.0, show.shape[0] / show.shape[1]) + 0.1, label="ADU")
    i0 = idx[0]
    img = np.array(stack[i0], dtype=np.float32)
    for k, ax in enumerate(axs[1, :2]):
        if len(stars[i0]) <= k or stars[i0][k][2] <= 0:
            ax.set_axis_off()
            continue
        x, y = int(round(stars[i0][k][0])), int(round(stars[i0][k][1]))
        h = 40
        cut = img[max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1].copy()
        if bad is not None:
            cut[bad[max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1]] = np.nan
        v = cut[np.isfinite(cut)]
        im = ax.imshow(cut, cmap=cm, vmin=np.percentile(v, 1), vmax=np.percentile(v, 99.9),
                       extent=(x - h - 0.5, x + h + 0.5, y - h - 0.5, y + h + 0.5))
        fig.colorbar(im, ax=ax, shrink=0.6, label="ADU")
        ax.set_title(f"{names[k]}, Coadd {i0}", fontsize=8)
        ax.set_xlabel("Detector X (px)")
        ax.set_ylabel("Detector Y (px)")
    ax = axs[1, 2]
    t = np.array([r["t_mid_s"] for r in rows]) / 60.0
    vc = plt.get_cmap("viridis")
    for k, (mk, lab) in enumerate(zip(("o", "s"), names)):
        sel = [j for j, s in enumerate(stars) if len(s) > k and s[k][2] > 0]
        if not sel:
            continue
        xs = np.array([stars[j][k][0] for j in sel])
        ys = np.array([stars[j][k][1] for j in sel])
        ax.plot(t[sel], xs - np.median(xs), mk, ms=2, color=vc(0.1 + 0.45 * k), label=f"{lab} X")
        ax.plot(t[sel], ys - np.median(ys), mk, ms=2, mfc="none", color=vc(0.3 + 0.45 * k), label=f"{lab} Y")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Position Minus Median (px)")
    ax.legend(fontsize=7, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    ax.margins(y=0.15)
    fig.suptitle(f"{os.path.basename(os.path.normpath(a.reduction))}: Stars Stage", fontsize=9)
    out = os.path.join(a.reduction, "inspect")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"inspect_stars_{time.strftime('%Y%m%dT%H%M%S')}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"figure: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
