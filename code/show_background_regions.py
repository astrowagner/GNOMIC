#!/usr/bin/env python3
"""Show which pixels make and judge the background of one coadd, on a GNOMIC reduction.

Runs on the work folder of a reduction that has finished its ``stars`` stage, as
``test_background_separation.py`` does, and writes one figure (2 x 2 panels, detector X/Y):

- **(a) Target coadd**, with its star images (circles of ``star_mask_radius``) and the star
  images of its background coadds (crosses).
- **(b) Background**: the per-pixel median of the background coadds that the reduction's rule
  (``background.choose_background``, with ``--window`` and ``--min-frames``) gives the first
  aperture (SX). Gray: no value (every background coadd masked there, within
  ``star_mask_radius`` of its own star images).
- **(c) Fit pixels**: where ``bg_fit`` "scale" or "pca" fits the model to this coadd, per
  aperture: the cut box of half size ``radius``, beyond ``bg_fit_rin`` of the coadd's star
  images, inside ``background.fit_region`` (the lit field away from its edges, less the crossed
  field stops; its edge drawn in black), on the aperture's own side of the stops, on good
  pixels. Every panel marks the stops' rows (``bg_exclude_y``) with dashed lines. A median background (``bg_fit`` "median") fits nothing: every pixel is the median
  of (b).
- **(d) Scoring regions** on the subtracted, destriped coadd, shown only where the scores look
  (``background.fit_region``, gray elsewhere), around each star: the circles at
  1, 5 and 15 FWHM (``rms_1_5`` between the first two, ``rms_5_15`` between the last two), the
  cut radius (``rms_cut``, from 1 FWHM to it) and the 5 FWHM disks around every star image that
  ``rms_field`` and ``rms_large`` leave out (dotted). Gray: bad pixels and unscored pixels;
  each star's rings are scored only on its own side of the stops.

Usage
-----
    python3 show_background_regions.py /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219 \\
        [--target IDX] [--window 10] [--min-frames 1000] [--exclude-y LO HI] [--out FILE.png]

``--target`` defaults to the coadd with both apertures good nearest the middle of the
sequence. The figure goes to ``<reduction>/bg_regions_<idx>.png`` unless ``--out`` is given; an
existing file is not replaced.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce.background import (_fit_region, choose_background, destripe, disk_mask,  # noqa: E402
                                       fit_region, lobe_rows, median_background)
from gnomic_reduce.config import GNOMIC_DEFAULTS  # noqa: E402
from gnomic_reduce.figures import robust_limits, style  # noqa: E402
from gnomic_reduce.layout import quadrant_map  # noqa: E402
from gnomic_reduce.products import measure_fwhm  # noqa: E402


def main(argv: List[str]) -> int:
    """Draw the figure.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 when the reduction has no stars stage, the target has no background
        or the figure exists.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reduction")
    ap.add_argument("--target", type=int)
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--min-frames", type=int, default=1000)
    ap.add_argument("--exclude-y", type=int, nargs="*", help="rows lo hi of the crossed field stops (default: the "
                    "reduction's bg_exclude_y, else gnomic_reduce's default); no values = no band")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    work = os.path.join(a.reduction, "work")
    need = [os.path.join(work, f"state_{s}.json") for s in ("inventory", "coadd", "stars")]
    if not all(os.path.exists(p) for p in need):
        print(f"{work}: run reduce-gnomic with --stop-after stars first", file=sys.stderr)
        return 2
    files = json.load(open(need[0]))
    rows = json.load(open(need[1]))
    ss = json.load(open(need[2]))
    settings = sorted(f for f in os.listdir(a.reduction) if f.startswith("settings_"))
    st = json.load(open(os.path.join(a.reduction, settings[-1])))
    st = dict({"bg_fit_rin": 80.0, "bg_min_gap": 1, "bg_exclude_y": GNOMIC_DEFAULTS["bg_exclude_y"]}, **st)
    if a.exclude_y is not None:
        st["bg_exclude_y"] = a.exclude_y or None
    stars, why = ss["stars"], ss["why"]
    n = len(rows)
    f0 = files[0]
    shape = (n, 2048, 2048) if f0["full"] else (n, f0["ny"], f0["nx"])
    qsl = (slice(None), slice(None)) if f0["full"] else (slice(f0["y0"], f0["y0"] + f0["ny"]), slice(f0["x0"], f0["x0"] + f0["nx"]))
    stack = np.memmap(os.path.join(work, "coadds.f32"), np.float32, "r", shape=shape)
    bad_path = os.path.join(work, "bad_frame.npy")
    bad = np.load(bad_path) if os.path.exists(bad_path) else None
    good = [[w == "ok" for w in row] for row in why]
    both = [i for i in range(n) if all(good[i])]
    if not both:
        print("no coadd has every aperture good", file=sys.stderr)
        return 2
    i = a.target if a.target is not None else both[int(np.argmin(np.abs(np.array(both) - n // 2)))]
    out = a.out or os.path.join(a.reduction, f"bg_regions_{i:05d}.png")
    if os.path.exists(out):
        print(f"{out} exists; nothing written", file=sys.stderr)
        return 2
    t_s = np.array([r["t_mid_s"] for r in rows])
    file_k = np.array([r["file"] for r in rows])
    nfr = np.array([int(r.get("n_read") or r.get("n") or 1) for r in rows])
    rule = dict(st, bg_window_min=a.window, bg_min_frames=a.min_frames, bg_balance=False, bg_n=0)
    js = [choose_background(i, k, t_s, file_k, good, stars, rule, nfr) for k in range(len(stars[i]))]
    if not js[0]:
        print(f"coadd {i}: no background coadd for {st['sides'][0]}", file=sys.stderr)
        return 2
    rad = float(st["star_mask_radius"])
    img = np.array(stack[i], dtype=np.float32)
    med = median_background(js[0], stars, rad, stack)
    region = fit_region(stack, st)
    sub = img - med
    if bad is not None:
        sub[bad] = np.nan
    others = [s[:2] for j in js[0] for s in stars[j]]
    destripe(sub, disk_mask(sub.shape, [s[:2] for s in stars[i]] + others, rad), quadrant_map()[qsl])
    x0, y0 = stars[i][0][:2]
    r = 40
    fwhm = measure_fwhm(sub[max(int(y0) - r, 0):int(y0) + r, max(int(x0) - r, 0):int(x0) + r], r_max=r) or 8.0
    R = int(st["radius"])
    fitpx = np.zeros(img.shape, np.int8)
    nfit = []
    for k in range(len(stars[i])):
        x, y = stars[i][k][:2]
        sy, sx, far = _fit_region(img.shape, x, y, R, [s[:2] for s in stars[i]], float(st["bg_fit_rin"]))
        m = far & np.isfinite(img[sy, sx]) & np.isfinite(med[sy, sx]) & region[sy, sx]
        m &= lobe_rows(img.shape[0], y, st)[sy][:, None]
        if bad is not None:
            m &= ~bad[sy, sx]
        fitpx[sy, sx][m] = k + 1
        nfit.append(int(m.sum()))
    dt = np.abs(t_s[js[0]] - t_s[i]) / 60

    plt = style()
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch, Rectangle
    cm = plt.get_cmap("viridis")
    cols = [cm(0.25), cm(0.85)]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.0), constrained_layout=True)
    vmin, vmax = robust_limits(img, 1, 99.5)
    a0 = axs[0, 0]
    a0.imshow(img, vmin=vmin, vmax=vmax)
    for k, s in enumerate(stars[i]):
        a0.add_patch(Circle(s[:2], rad, fill=False, ec=cols[k], lw=1.0))
    ox = np.array(others)
    a0.plot(ox[:, 0], ox[:, 1], "x", color="white", ms=4, mew=0.8)
    a0.plot([], [], "x", color="black", ms=4, mew=0.8, label="Background Coadds' Stars")
    a0.set_title(f"(a) Target Coadd {i} (File {file_k[i]})")
    a0.legend(loc="lower right", fontsize=7, handletextpad=0.3, frameon=True, facecolor="white", framealpha=0.85)
    a1 = axs[0, 1]
    cmap_b = plt.get_cmap("inferno").copy()
    cmap_b.set_bad("0.6")
    a1.imshow(med, vmin=vmin, vmax=vmax, cmap=cmap_b)
    a1.set_title(f"(b) Background: Median of {len(js[0])} Coadds ({int(nfr[js[0]].sum())} Frames), "
                 f"{dt.min():.1f}-{dt.max():.1f} Min Away", fontsize=8)
    a2 = axs[1, 0]
    a2.imshow(img, vmin=vmin, vmax=vmax, cmap="gray")
    over = np.ma.masked_equal(fitpx, 0)
    a2.imshow(over, cmap=ListedColormap(cols[:len(stars[i])]), vmin=1, vmax=max(len(stars[i]), 2), alpha=0.8)
    a2.contour(region.astype(float), levels=[0.5], colors=["black"], linewidths=0.8)
    for k, s in enumerate(stars[i]):
        a2.add_patch(Rectangle((s[0] - R, s[1] - R), 2 * R, 2 * R, fill=False, ec=cols[k], lw=1.0))
    a2.legend(handles=[Patch(color=cols[k], label=f"{st['sides'][k]}: {nfit[k]} Fit Pixels, Box Outlined")
                       for k in range(len(nfit))] + [Line2D([], [], color="black", lw=0.8, label="Fit Region Edge")],
              loc="lower left", fontsize=7, facecolor="white", framealpha=0.85, frameon=True)
    a2.set_title("(c) Fit Pixels (Scale, PCA) per Aperture; Fit Region Outlined")
    a3 = axs[1, 1]
    sv = robust_limits(sub, 1, 99)
    lim = max(abs(sv[0]), abs(sv[1]))
    cmap_d = plt.get_cmap("viridis").copy()
    cmap_d.set_bad("0.6")
    a3.imshow(np.where(region, sub, np.nan), vmin=-lim, vmax=lim, cmap=cmap_d)
    a3.contour(region.astype(float), levels=[0.5], colors=["black"], linewidths=0.8)
    allc = [s[:2] for s in stars[i]] + others
    for c in allc:
        a3.add_patch(Circle(c, 5 * fwhm, fill=False, ec="white", lw=0.5, ls=":"))
    for k, s in enumerate(stars[i]):
        for rr, ls in ((fwhm, "-"), (5 * fwhm, "-"), (15 * fwhm, "--")):
            a3.add_patch(Circle(s[:2], rr, fill=False, ec=cols[k], lw=0.8, ls=ls))
        a3.add_patch(Circle(s[:2], R, fill=False, ec=cols[k], lw=1.2, ls="-."))
    a3.set_title(f"(d) Scored Pixels; Circles at 1, 5, 15 FWHM ({fwhm:.1f} px) and Cut", fontsize=8)
    band = st.get("bg_exclude_y")
    for ax in axs.flat:
        if band:
            for yb in band:
                ax.axhline(yb, color="white" if ax is not axs[1, 1] else "black", lw=0.6, ls="--")
        ax.set_xlabel("Detector X (px)")
        ax.set_ylabel("Detector Y (px)")
        ax.set_xlim(0, img.shape[1])
        ax.set_ylim(0, img.shape[0])
    fig.suptitle(f"{os.path.basename(os.path.normpath(a.reduction))}: Background Pixels for Coadd {i} "
                 f"(Window {a.window:g} Min, At Least {a.min_frames} Frames)", fontsize=9)
    fig.savefig(out)
    plt.close(fig)
    print(f"coadd {i}: {len(js[0])} background coadds ({int(nfr[js[0]].sum())} frames, {dt.min():.2f}-{dt.max():.2f} min away); "
          f"fit pixels {', '.join(str(st['sides'][k]) + ' ' + str(nfit[k]) for k in range(len(nfit)))}; "
          f"fit region {100 * region.mean():.1f}% of the frame; FWHM {fwhm:.1f} px")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
