#!/usr/bin/env python3
"""Figures and data products of the Q-AGPM throughput write-up (UT 2026 Dec 19, Procyon).

``field`` averages whole detector pictures for the image of the full mask. ``products`` measures
every file with ``qagpm_throughput.MaskSequence`` and writes the figures, the tables, the sky-subtracted
cube and the off-axis PSF library.

Usage
-----
    python3 qagpm_products.py field RAW_FOLDER PATTERN OUT.npz [--workers N]
    python3 qagpm_products.py products FIELD.npz BADPIX.npy OUT_FOLDER CUTS.npz [CUTS.npz ...]

``CUTS.npz`` come from ``qagpm_throughput.py extract`` and ``BADPIX.npy`` is a reduction's
``work/bad_frame.npy``. Existing outputs are refused.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import ndimage

import qagpm_throughput as qt

LOD, SCALE = qt.LOD, qt.SCALE            # lambda/D, px; arcsec per px
FIELD = (2129, 2136)                     # files of the full-mask image
LEFT_GAIN = 0.815                        # signal of the quadrants at X < 1024 over the others'
SEQUENCE = (2120, 2165)                  # files measured one by one
DWELLS = ((2126, 2137), (2138, 2138), (2139, 2141), (2142, 2146), (2147, 2147), (1986, 1986), (2148, 2149),
          (2150, 2152), (2153, 2156), (2157, 2161), (2162, 2163), (1987, 1996), (2207, 2237))
RELIABLE = 1.5                           # lambda/D: offsets beyond it come from the image shape alone
MODEL_MAX = 0.4                          # largest fraction of a throughput that may come from the model
SIGMA = 0.05                             # adopted fractional uncertainty of a throughput
STAMP = 80                               # half size of a PSF stamp, px
VORTICES = ((792, 1182, "DX Left"), (1215, 1175, "DX Right"), (780, 757, "SX Left"), (1205, 755, "SX Right"))
REFERENCE_RADIUS = 2.25 * LOD             # the reference image is shown to here, its second dark ring, px
# Triangle behind both field stops, filled with the background level in the full field: X of its tip and of its open end, then the lower and the
# upper Y at each, px. Read off the picture: the upper edge at half signal is Y = 0.1523 X + 784.8 (1.6 px rms), and
# 8 to 18 px are added for the soft edge. The lower side also covers corrupted rows (Y above 832 at X above 1220).
STOP_WEDGE = ((505, 1505), (868, 812), (868, 1030))
INTERFACE = 35                            # half width of the glowing strips between the four gratings, px
TOP = 1407                                # last detector row shown of the lit field
EDGE = 495                                # radius at which the triangle and the dashed lines end, px
LIT = (995, 990, 508)                     # center X, Y and radius of the lit field, px
EE_RADIUS = 40.0                         # radius of unit encircled energy, px


def _picture(path: str) -> np.ndarray:
    """Mean detector picture of up to 10 frames of a raw file.

    Parameters
    ----------
    path : str
        Raw file.

    Returns
    -------
    img : ndarray, shape (2048, 2048)
        ADU, indexed (Y, X).
    """
    from astropy.io import fits
    from gnomic_reduce.layout import raw_to_detector
    with fits.open(path, memmap=True) as h:
        hd = next(q for q in h if q.header.get("NAXIS", 0) == 3)
        a = hd.section[:min(10, hd.header["NAXIS3"])].astype(np.float32).mean(axis=0)
    return np.array(raw_to_detector(a))


def field(raw: str, pattern: str, out: str, workers: int) -> None:
    """Average whole detector pictures over the files of the full-mask image.

    Parameters
    ----------
    raw, pattern : str
        Folder of raw files and glob pattern of their names.
    out : str
        Output ``.npz``.
    workers : int
        Processes.

    Returns
    -------
    out : file
        ``star``, the mean over ``FIELD``, shape (2048, 2048), float32, ADU.
    """
    files = {int(p[-10:-5]): p for p in glob.glob(os.path.join(raw, pattern))}
    paths = [files[n] for n in range(FIELD[0], FIELD[1] + 1) if n in files]
    with ProcessPoolExecutor(workers) as ex:
        mean = sum(ex.map(_picture, paths)) / len(paths)
    np.savez_compressed(out, star=mean.astype(np.float32))
    print(len(paths), "files ->", out)


def aperture_weights(x: np.ndarray, y: np.ndarray, x0: float, y0: float, r: float) -> np.ndarray:
    """Weights of a circular aperture with a one-pixel linear edge.

    Parameters
    ----------
    x, y : ndarray
        Pixel coordinates.
    x0, y0, r : float
        Center and radius, same units (pixels).

    Returns
    -------
    w : ndarray
        1 inside, 0 outside.
    """
    return np.clip(r + 0.5 - np.hypot(x - x0, y - y0), 0, 1)


def model_curve(offsets: np.ndarray, **stops: float) -> np.ndarray:
    """Throughput within 1 lambda/D of an ideal charge-2 vortex.

    Parameters
    ----------
    offsets : ndarray, shape (n,)
        Offsets, lambda/D, up to 7.9.
    **stops : float
        Pupil and Lyot stop diameters, see ``qagpm_throughput.vortex_model``.

    Returns
    -------
    t : ndarray, shape (n,)
        Flux in the aperture centered on the star, over the same without the vortex.
    """
    v = np.arange(2 * qt.HALF) - qt.HALF + 0.5
    x, y = np.meshgrid(v, v)
    t = []
    for r in offsets:
        cube, plain = qt.vortex_model([r], **stops)
        t.append((cube[0] * aperture_weights(x, y, r * qt.SAMPLING, 0, qt.SAMPLING)).sum())
    return np.array(t) / (plain * aperture_weights(x, y, 0, 0, qt.SAMPLING)).sum()


def measure_files(s: qt.MaskSequence, nums: Sequence[int], f0: float, a0: float) -> Tuple[List[Dict], Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Fit and photometer files one by one.

    Parameters
    ----------
    s : MaskSequence
        The sequence.
    nums : sequence of int
        File numbers.
    f0, a0 : float
        Reference aperture flux and fitted star flux (``MaskSequence.reference``).

    Returns
    -------
    rows : list of dict
        Per file: offsets (px and lambda/D) and throughputs of the shape and flux-fixed fits, the
        fitted flux over the reference, the centroid's offset (px), and the fraction of the flux-fixed
        throughput that comes from saturated pixels, taken from the model.
    images : dict of int to ndarray, shape (NY, BOX_NX)
        Sky- and glow-subtracted images, ADU, NaN where the glow saturates and off the lit field.
    filled : dict of int to ndarray, shape (NY, BOX_NX)
        The same with the saturated pixels taken from the flux-fixed model.
    shown : dict of int to ndarray, shape (NY, BOX_NX)
        The same with the measured value in every pixel, for the figures. Where the glow saturates,
        the star's light is not recorded, and the values are what is left of two saturated signals.
    """
    rows, images, filled, shown = [], {}, {}, {}
    for n in nums:
        i = s.files(n, n)
        if not len(i):
            continue
        p = s.locate(i[0])
        d = s.subtract(i[0], p)
        o = p - s.mask
        starts = [o, 0.6 * o] if np.hypot(*o) > 8 else [(5, 5), (-6, -8), (5, -8), (-5, 6)]
        q, a, g = s.fit(d, starts)
        qf, _, gf = s.fit(d, [q, 0.7 * q, (4, -6), (-4, 6)], a0)
        rows.append(dict(file=int(n), dx_shape_px=q[0], dy_shape_px=q[1], dx_fixed_px=qf[0], dy_fixed_px=qf[1],
                         dx_centroid_px=o[0], dy_centroid_px=o[1], r_shape=np.hypot(*q) / LOD, r_fixed=np.hypot(*qf) / LOD,
                         t_shape=s.aperture(d, q, a, g)[0] / f0, t_fixed=s.aperture(d, qf, a0, gf)[0] / f0, flux=a / a0,
                         modeled=s.aperture(d, qf, a0, gf)[1]))
        measured = d - gf * s.glow
        d = s.repair(d, qf, a0, gf)
        shown[int(n)] = measured - np.median((measured - d)[~s.saturated])     # repair's sky level
        d[(s.y >= 1395) | (s.y <= 1015)] = np.nan
        filled[int(n)] = d.copy()
        d[s.saturated] = np.nan
        images[int(n)] = d
    return rows, images, filled, shown


def combine(rows: Sequence[Dict]) -> List[Dict]:
    """Average the files of each dwell.

    Parameters
    ----------
    rows : sequence of dict
        From ``measure_files``.

    Returns
    -------
    dwells : list of dict
        Mean of every column, the scatter ``sd_t`` of the shape throughput (0 for one file), the
        adopted offset and throughput ``r`` and ``t``, their bounds ``r_lo``, ``r_hi``, ``t_lo`` and
        ``t_hi``, and ``reliable``.
    """
    out = []
    for lo, hi in DWELLS:
        v = [w for w in rows if lo <= w["file"] <= hi]
        m = {k: float(np.mean([w[k] for w in v])) for k in v[0] if k != "file"}
        ok = m["r_shape"] > RELIABLE
        r, t = (m["r_shape"], m["t_shape"]) if ok else (m["r_fixed"], m["t_fixed"])
        both_r, both_t = (m["r_shape"], m["r_fixed"]), (m["t_shape"], m["t_fixed"])
        out.append(dict(m, first=lo, last=hi, n=len(v), sd_t=float(np.std([w["t_shape"] for w in v])), r=r, t=t, reliable=ok,
                        r_lo=min(both_r), r_hi=max(both_r), t_lo=min(min(both_t), t * (1 - SIGMA)), t_hi=max(max(both_t), t * (1 + SIGMA))))
    return out


def crossing(r: Sequence[float], t: Sequence[float], level: float = 0.5) -> float:
    """Offset at which a throughput curve rises through a level.

    Parameters
    ----------
    r, t : sequence of float
        Offsets and throughputs.
    level : float, default 0.5
        The level.

    Returns
    -------
    r0 : float
        Linear interpolation of r at the level, after sorting by r; NaN when the curve never rises through it.
    """
    k = np.argsort(r)
    r, t = np.asarray(r)[k], np.asarray(t)[k]
    up = np.flatnonzero((t[:-1] < level) & (t[1:] >= level))
    if not len(up):
        return float("nan")
    j = int(up[0])
    return float(r[j] + (level - t[j]) / (t[j + 1] - t[j]) * (r[j + 1] - r[j]))


def style() -> None:
    """Set the figures' fonts, ticks and full boxes in matplotlib's rcParams."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                                "legend.fontsize": 7.5, "axes.titlesize": 8, "xtick.direction": "in", "ytick.direction": "in",
                                "xtick.top": True, "ytick.right": True, "axes.linewidth": 0.8, "savefig.dpi": 300,
                                "mathtext.fontset": "dejavusans"})


def clean(img: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Fill isolated bad pixels from their neighbors, for display.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image.
    bad : ndarray of bool, shape (ny, nx)
        Bad pixels.

    Returns
    -------
    out : ndarray, shape (ny, nx)
        Bad pixels replaced by the Gaussian-weighted mean of good ones (sigma 1.5 px), then pixels over
        500 ADU from their 5 x 5 median by that median; NaN where under 5% of the weight is good.
    """
    w = ndimage.gaussian_filter((~bad).astype(np.float32), 1.5)
    f = ndimage.gaussian_filter(np.where(bad, 0, img).astype(np.float32), 1.5) / np.maximum(w, 1e-6)
    out = np.where(bad, f, img)
    med = ndimage.median_filter(out, 5)
    return np.where(bad & (w <= 0.05), np.nan, np.where(np.abs(out - med) > 500, med, out))


def outline(ax, s: qt.MaskSequence, x: np.ndarray, y: np.ndarray) -> None:
    """Draw a dotted line around the pixels that the mask's glow saturates.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    s : MaskSequence
        The sequence, for its ``saturated`` pixels.
    x, y : ndarray, shape (NY, BOX_NX)
        Pixel coordinates in the axes' units.
    """
    level = ndimage.gaussian_filter(s.saturated.astype(float), 1.5)
    ax.contour(x, y, level, levels=[0.5], colors="cyan", linewidths=0.7, linestyles=":")


def fill_patches(img: np.ndarray, good: np.ndarray, r: np.ndarray, theta: np.ndarray, large: int = 400, rim: float = 450) -> np.ndarray:
    """Interpolate over patches of bad pixels in the lit field, for display.

    A small patch takes the Gaussian-weighted mean of the good pixels around it. A large one, or
    one that touches the field's rim, is interpolated linearly in angle at constant radius, so that the
    rim keeps its shape.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Picture, NaN in the patches.
    good : ndarray of bool, shape (ny, nx)
        Pixels to interpolate from.
    r, theta : ndarray, shape (ny, nx)
        Polar coordinates about the field's center: px, rad.
    large : int, default 400
        Size from which a patch counts as large, px.
    rim : float, default 450
        Radius from which a patch counts as on the rim, px.

    Returns
    -------
    out : ndarray, shape (ny, nx)
        The picture with its NaN filled wherever good pixels allow.
    """
    out, hole = img.copy(), np.isnan(img)
    label, n = ndimage.label(hole)
    index = np.arange(1, n + 1)
    big = np.isin(label, index[(ndimage.sum_labels(hole, label, index) >= large) | (ndimage.maximum(r, label, index) > rim)])
    for i in np.unique(np.round(r[big]).astype(int)):
        ring, todo = good & (np.abs(r - i) < 1.5), big & (np.round(r) == i)
        if ring.sum() < 50:
            continue
        o = np.argsort(theta[ring])
        t, v = theta[ring][o], ndimage.uniform_filter1d(img[ring][o], 25, mode="nearest")
        out[todo] = np.interp(theta[todo], t, v, period=2 * np.pi)
    good = good | (big & np.isfinite(out))
    for sigma in (2, 4, 8, 16):
        todo = np.isnan(out)
        w = ndimage.gaussian_filter(good.astype(np.float32), sigma)
        f = ndimage.gaussian_filter(np.where(good, out, 0).astype(np.float32), sigma)
        todo &= w > 0.15
        out[todo] = f[todo] / w[todo]
    return out


def dashed_lines() -> List[Tuple[np.ndarray, np.ndarray]]:
    """Outline the triangle behind the field stops and the strips between the gratings.

    The strips run along the two axes of the vortex grid (``VORTICES``), ``INTERFACE`` px to each side.

    Returns
    -------
    lines : list of (ndarray, ndarray)
        Detector X and Y of each line, px. The strips' edges are NaN beyond ``EDGE``, above ``TOP`` and in the triangle.
    """
    (tip, end), lower, upper = STOP_WEDGE
    x = np.arange(tip, end + 1.0)
    low, up = np.interp(x, (tip, end), lower), np.interp(x, (tip, end), upper)
    a, b = np.hypot(x - LIT[0], low - LIT[1]) < EDGE, np.hypot(x - LIT[0], up - LIT[1]) < EDGE
    ends = [np.arctan2(q[k][-1] - LIT[1], x[k][-1] - LIT[0]) for q, k in ((low, a), (up, b))]
    arc = np.linspace(*ends, 200)
    lines = [(np.r_[x[a][::-1], x[b], (LIT[0] + EDGE * np.cos(arc))[::-1]], np.r_[low[a][::-1], up[b], (LIT[1] + EDGE * np.sin(arc))[::-1]])]
    v = np.array([q[:2] for q in VORTICES], float)
    s = np.arange(-EDGE - 20.0, EDGE + 20)
    for along in (v[1] - v[0] + v[3] - v[2], v[0] - v[2] + v[1] - v[3]):
        along = along / np.hypot(*along)
        for side in (-INTERFACE, INTERFACE):
            px, py = (v.mean(0)[:, None] + along[:, None] * s + side * np.array([[-along[1]], [along[0]]]))
            hide = (np.hypot(px - LIT[0], py - LIT[1]) > EDGE) | (py > TOP)
            hide |= (px > tip) & (py > np.interp(px, (tip, end), lower)) & (py < np.interp(px, (tip, end), upper))
            lines.append((np.where(hide, np.nan, px), py))
    return lines


def plot_field(path: str, badpix: str, close: np.ndarray, out: str, star: Sequence[float], s: qt.MaskSequence) -> None:
    """Draw the full mask with the star off center, and a close-up with the background subtracted.

    The left quadrants are divided by ``LEFT_GAIN``. In the full field, patches of bad pixels are
    interpolated (``fill_patches``), and everything outside the lit field is black. The triangle behind
    both field stops (``STOP_WEDGE``) holds no data: it is filled with the median level of the field.
    Dashed lines mark it and the strips where the four gratings meet (``INTERFACE``). The close-up shows every pixel as measured, with a dotted
    line where the mask's glow saturates.

    Parameters
    ----------
    path : str
        Output of ``field``.
    badpix : str
        Bad-pixel map (``.npy``, True = bad).
    close : ndarray, shape (NY, BOX_NX)
        Background-subtracted image of the same files, ADU.
    out : str
        Output PNG.
    star : sequence of float
        The star (X, Y), px.
    s : MaskSequence
        The sequence, for the mask center and coordinates.

    Returns
    -------
    out : file
        The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    from matplotlib.patches import Circle, Rectangle
    x0, x1, y0, y1 = 470, 1520, 470, 1450
    raw = clean(np.load(path)["star"][y0:y1, x0:x1], np.load(badpix).astype(bool)[y0:y1, x0:x1]) / 1e3
    yy, xx = np.mgrid[y0:y1, x0:x1]
    raw = np.where(xx < 1024, raw / LEFT_GAIN, raw)
    x, lower, upper = STOP_WEDGE
    stops = (xx >= x[0]) & (yy > np.interp(xx, x, lower)) & (yy < np.interp(xx, x, upper))
    r, theta = np.hypot(xx - LIT[0], yy - LIT[1]), np.arctan2(yy - LIT[1], xx - LIT[0])
    field = (r <= LIT[2]) & (yy <= TOP) & ~stops
    raw[field & (r < 500) & (raw < 0.2)] = np.nan                    # dead: far below the dark level
    patch = field & np.isnan(raw)
    raw = np.where(field, fill_patches(np.where(field, raw, 0), field & ~ndimage.binary_dilation(patch, iterations=2), r, theta), np.nan)
    print(f"full field: {patch.sum()} px interpolated ({100 * patch.sum() / field.sum():.1f}% of the field shown), {np.isnan(raw[field]).sum()} px left black")
    fill = np.nanmedian(raw[r < 450])
    raw[stops & (r < EDGE)] = fill
    print(f"full field: triangle filled with {fill:.2f} (10^3 ADU), the median inside 450 px")
    fig = plt.figure(figsize=(7.1, 3.95))
    ax = [fig.add_axes([0.07, 0.235, 0.485, 0.755]), fig.add_axes([0.645, 0.235, 0.345, 0.755])]
    cmap = plt.get_cmap("inferno").with_extremes(bad="k")
    im = ax[0].imshow(raw, origin="lower", extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5), cmap=cmap, vmin=2, vmax=12, interpolation="antialiased")
    for px, py in dashed_lines():
        ax[0].plot(px, py, color="w", lw=0.8, ls=(0, (4, 3)))
    ax[0].set(xlim=(x0 - 0.5, x1 - 0.5), ylim=(y0 - 0.5, y1 - 0.5))
    hx, hy = 88, 108
    box = (s.mask[0] + 26 - hx, s.mask[1] + 38 - hy)
    ax[0].add_patch(Rectangle(box, 2 * hx, 2 * hy, fill=False, ec="cyan", lw=1))
    for x, y, name in VORTICES:
        ax[0].text(x, y - 76, name, color="w", fontsize=8, ha="center", va="top")
    ax[0].annotate("Procyon", star, (890, 1362), color="w", fontsize=8, ha="center", arrowprops=dict(arrowstyle="-", color="w", lw=0.8, shrinkB=7))
    ax[0].plot([1310, 1310 + 2 / SCALE], [500, 500], color="w", lw=1.5)
    ax[0].text(1310 + 1 / SCALE, 510, "2″", color="w", ha="center", va="bottom")
    close = smooth(close, 1)
    jm = ax[1].imshow(np.clip(close, 0, None), origin="lower", cmap=cmap, norm=PowerNorm(0.5, 0, np.nanmax(close[s.r < 110])),
                      extent=(s.x.min() - 0.5, s.x.max() + 0.5, s.y.min() - 0.5, s.y.max() + 0.5), interpolation="antialiased")
    ax[1].set(xlim=(box[0], box[0] + 2 * hx), ylim=(box[1], box[1] + 2 * hy))
    outline(ax[1], s, s.x, s.y)
    ax[1].plot(*s.mask, "+", color="cyan", ms=11, mew=1.5)
    ax[1].annotate("Mask Center", s.mask, (s.mask[0], s.mask[1] - 32), color="cyan", fontsize=8, ha="center")
    ax[1].add_patch(Circle(star, LOD, fill=False, ec="w", lw=1))
    ax[1].text(star[0], star[1] + LOD + 22, "1 λ/D Aperture", color="w", fontsize=8, ha="center", va="bottom")
    ax[1].plot([box[0] + 10, box[0] + 10 + 0.5 / SCALE], [box[1] + 10] * 2, color="w", lw=1.5)
    ax[1].text(box[0] + 10 + 0.25 / SCALE, box[1] + 13, "0.5″", color="w", ha="center", va="bottom")
    for a, m, lab in ((ax[0], im, "Signal, Not Background-Subtracted (10³ ADU)"), (ax[1], jm, "Background-Subtracted (ADU)")):
        a.set_aspect("auto")
        a.set_aspect("equal", adjustable="box")
        a.set_xlabel("Detector X (px)", labelpad=1)
        a.set_ylabel("Detector Y (px)", labelpad=1)
        a.tick_params(color="w")
        fig.canvas.draw()
        q = a.get_position()
        fig.colorbar(m, cax=fig.add_axes([q.x0, 0.105, q.width, 0.022]), orientation="horizontal").set_label(lab, labelpad=1)
    fig.axes[-1].set_xticks([0, 200, 400, 600, 1000])
    for a, t in zip(ax, "ab"):
        a.text(0.03, 0.97, t, transform=a.transAxes, color="w", fontweight="bold", fontsize=11, va="top")
    fig.savefig(out, dpi=250)
    plt.close(fig)


def plot_montage(s: qt.MaskSequence, rows: Sequence[Dict], images: Dict[int, np.ndarray], out: str) -> None:
    """Draw the sequence, one panel per position.

    Parameters
    ----------
    s : MaskSequence
        The sequence.
    rows : sequence of dict
        Per-file measurements.
    images : dict of int to ndarray
        ``shown`` from ``measure_files``, and the reference image (star centered on the mask's
        position; NaN, drawn black, beyond ``REFERENCE_RADIUS``) under 0.
    out : str
        Output PNG.

    Returns
    -------
    out : file
        The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    by = {w["file"]: w for w in rows}
    peak = ndimage.gaussian_filter(np.nan_to_num(images[0]), 1.5)[s.r < 10].max()
    ext = tuple((np.array([s.x.min() - 0.5 - s.mask[0], s.x.max() + 0.5 - s.mask[0], s.y.min() - 0.5 - s.mask[1], s.y.max() + 0.5 - s.mask[1]]) * SCALE).tolist())
    show = [0, 2130, 2138, 2140, 2144, 2147, 2148, 2151, 2154, 2158, 2162, tuple(range(2207, 2238))]
    fig, axes = plt.subplots(3, 4, figsize=(7.1, 5.95), sharex=True, sharey=True, gridspec_kw=dict(left=0.075, right=0.895, bottom=0.075, top=0.945, wspace=0.05, hspace=0.27))
    for a, n in zip(axes.flat, show):
        img = np.mean([images[k] for k in n], axis=0) if isinstance(n, tuple) else images[n]
        img = smooth(img, 1.5)
        a.set_facecolor("k")
        im = a.imshow(np.clip(img / peak, 3e-3, None), origin="lower", extent=ext, cmap="inferno", norm=LogNorm(5e-3, 1), interpolation="nearest")
        a.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), xticks=(-1, 0, 1), yticks=(-1, 0, 1))
        if n == 0:
            a.set_title("2118–2119: Reference\n6.1 λ/D, T ≡ 1, Centered", loc="left", fontsize=7)
            c = (0, 0)
        else:
            w = [by[k] for k in (n if isinstance(n, tuple) else (n,))]
            v = {k: np.mean([u[k] for u in w]) for k in w[0]}
            ok = v["r_shape"] > RELIABLE
            r, t, e, k = (v["r_shape"], v["t_shape"], "=", "shape") if ok else (v["r_fixed"], v["t_fixed"], "≈", "fixed")
            name = f"{n[0]}–{n[-1]}: On the Mask" if isinstance(n, tuple) else str(n)
            t = f", T {e} {t:.2f}" if v["modeled"] <= MODEL_MAX else ""
            a.set_title(f"{name}\n{'' if ok else '~'}{r:.1f} λ/D{t}", loc="left", fontsize=7)
            c = (v[f"dx_{k}_px"] * SCALE, v[f"dy_{k}_px"] * SCALE)
            a.plot(0, 0, "+", color="cyan", ms=8, mew=1.2)
            outline(a, s, (s.x - s.mask[0]) * SCALE, (s.y - s.mask[1]) * SCALE)
        a.add_patch(Circle(c, LOD * SCALE, fill=False, ec="w", lw=0.9))
    fig.colorbar(im, cax=fig.add_axes([0.91, 0.2, 0.018, 0.6]), label="Flux / Unocculted Peak")
    fig.supxlabel("ΔX From Mask Center (arcsec)", fontsize=9, x=0.485, y=0.005)
    fig.supylabel("ΔY From Mask Center (arcsec)", fontsize=9, x=0.005)
    fig.savefig(out)
    plt.close(fig)


def plot_trajectory(rows: Sequence[Dict], out: str) -> None:
    """Draw the star's track relative to the mask.

    Parameters
    ----------
    rows : sequence of dict
        Per-file measurements.
    out : str
        Output PNG.

    Returns
    -------
    out : file
        The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    v = [w for w in rows if SEQUENCE[0] <= w["file"] <= 2163]
    k = ["shape" if w["r_shape"] > RELIABLE else "fixed" for w in v]
    p = np.array([(w[f"dx_{q}_px"], w[f"dy_{q}_px"]) for w, q in zip(v, k)]) * SCALE
    c = np.array([(w["dx_centroid_px"], w["dy_centroid_px"]) for w in v]) * SCALE
    fig, a = plt.subplots(figsize=(3.4, 3.75), layout="constrained")
    for r in (1, 2, 3, 4):
        a.add_patch(Circle((0, 0), r * LOD * SCALE, fill=False, ec="0.75", lw=0.6, ls=":"))
        x = -0.2 if r == 1 else -0.33
        a.text(x, np.sqrt((r * LOD * SCALE) ** 2 - x ** 2), f"{r} λ/D", color="0.45", fontsize=7, ha="center", va="center", bbox=dict(fc="w", ec="none", pad=0.6))
    a.plot(*p.T, "-", color="0.6", lw=0.7, zorder=1)
    a.plot(*c.T, "o", mfc="none", mec="0.45", ms=5.5, mew=0.7, label="Centroid", zorder=2)
    im = a.scatter(*p.T, c=[w["file"] for w in v], cmap="viridis", s=20, zorder=3, label="Vortex-Model Fit")
    a.plot(0, 0, "x", color="r", ms=9, mew=2, label="Mask Center")
    a.set(xlabel="ΔX (arcsec)", ylabel="ΔY (arcsec)", xlim=(-0.5, 0.75), ylim=(-0.12, 1.13), aspect="equal")
    a.legend(loc="lower right", framealpha=1, edgecolor="w", handletextpad=0.3)
    fig.colorbar(im, ax=a, location="top", label="File Number", aspect=30)
    fig.savefig(out)
    plt.close(fig)


def plot_throughput(dwells: Sequence[Dict], grid: np.ndarray, curve: np.ndarray, r_ref: float, out: str) -> None:
    """Draw the throughput against offset, with its ratio to the ideal vortex.

    Parameters
    ----------
    dwells : sequence of dict
        From ``combine``.
    grid, curve : ndarray
        Offsets (lambda/D) and the ideal vortex's throughput on the same reference.
    r_ref : float
        Mean offset of the reference files, lambda/D.
    out : str
        Output PNG.

    Returns
    -------
    out : file
        The figure.
    """
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.1), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=(3, 1)))
    a.plot(grid, curve, color="0.35", lw=1.3, label="Ideal Charge-2 Vortex")
    red = "#C8451B"
    good = [w for w in dwells if w["reliable"]]
    inner = [w for w in dwells if not w["reliable"] and w["modeled"] <= MODEL_MAX]
    m = [np.interp(w["r"], grid, curve) for w in good]
    for w, c, lab in zip(good, m, ["Offset From Image Shape"] + [None] * len(good)):
        f = "s" if w["first"] < 2000 else "o"
        a.errorbar(w["r"], w["t"], SIGMA * w["t"], fmt=f, color=red, ms=4.5, lw=1, label=lab)
        b.errorbar(w["r"], w["t"] / c, SIGMA * w["t"] / c, fmt=f, color=red, ms=4.5, lw=1)
    a.errorbar([w["r"] for w in inner], [w["t"] for w in inner],
               yerr=np.transpose([(w["t"] - w["t_lo"], w["t_hi"] - w["t"]) for w in inner]),
               xerr=np.transpose([(max(w["r"] - w["r_lo"], 0), max(w["r_hi"] - w["r"], 0)) for w in inner]),
               fmt="o", color=red, mfc="w", ms=4.5, lw=1, label="Offset Uncertain")
    a.errorbar([r_ref], [1], [SIGMA], fmt="*", color=red, ms=9, lw=1, label="Reference (T ≡ 1)")
    a.axhline(0.5, color="0.7", lw=0.6, ls=":", zorder=0)
    a.set(ylabel="Throughput Within 1 λ/D", ylim=(0, 1.12), xlim=(0, 7.6))
    a.legend(loc="lower right", frameon=False)
    b.axhline(1, color="0.35", lw=1)
    b.set(xlabel="Offset From Mask Center (λ/D)", ylabel="Data / Ideal", ylim=(0.85, 1.15))
    top = a.secondary_xaxis("top", functions=(lambda r: r * LOD * SCALE, lambda r: r / LOD / SCALE))
    top.set_xlabel("Offset (arcsec)")
    a.tick_params(top=False)
    fig.savefig(out)
    plt.close(fig)


def plot_check(rows: Sequence[Dict], out: str) -> None:
    """Draw the star flux of the shape fit against its offset.

    Parameters
    ----------
    rows : sequence of dict
        Per-file measurements.
    out : str
        Output PNG.

    Returns
    -------
    out : file
        The figure.
    """
    import matplotlib.pyplot as plt
    v = [w for w in rows if SEQUENCE[0] <= w["file"] <= 2163 or w["file"] <= 1996]
    fig, a = plt.subplots(figsize=(3.4, 2.7), layout="constrained")
    first = np.array([w["file"] <= 1996 for w in v])
    r, f = np.array([w["r_shape"] for w in v]), np.array([w["flux"] for w in v])
    a.axvspan(0, RELIABLE, color="0.92", zorder=0)
    a.plot(r[~first], f[~first], "o", color="#C8451B", ms=4, label="Main Sequence")
    a.plot(r[first], f[first], "s", color="#3B6DB3", ms=4, mfc="w", label="Earlier Pass")
    a.axhline(1, color="0.35", lw=0.8)
    a.set(xlabel="Offset From Image Shape (λ/D)", ylabel="Fitted Star Flux / Reference", xlim=(0, 4.2), yscale="log", ylim=(0.8, 6), yticks=(1, 2, 3, 5), yticklabels=("1", "2", "3", "5"))
    a.minorticks_off()
    a.legend(frameon=False)
    fig.savefig(out)
    plt.close(fig)


def stamp(img: np.ndarray, x: float, y: float) -> np.ndarray:
    """Cut an image centered on a position.

    Parameters
    ----------
    img : ndarray, shape (NY, BOX_NX)
        Image, NaN where there is no light.
    x, y : float
        Detector position, px.

    Returns
    -------
    s : ndarray, shape (2 STAMP + 1, 2 STAMP + 1)
        Cubic-spline samples with (x, y) at the central pixel, NaN off the lit field.
    """
    v = np.arange(-STAMP, STAMP + 1)
    dx, dy = np.meshgrid(v, v)
    co = [dy + y - qt.Y0, dx + x - qt.X0]
    out = ndimage.map_coordinates(np.nan_to_num(img), co, order=3, mode="constant", cval=np.nan)
    hole = ndimage.map_coordinates(np.isnan(img).astype(float), co, order=1, mode="constant", cval=1.0)
    return np.where(hole > 0.01, np.nan, out)


def write_csv(path: str, rows: Sequence[Dict]) -> None:
    """Write dicts as a CSV table, floats to 4 decimals.

    Parameters
    ----------
    path : str
        Output file, which must not exist.
    rows : sequence of dict
        Rows with the same keys.
    """
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.4f}" if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)


def radial_profile(img: np.ndarray, x: np.ndarray, y: np.ndarray, center: Sequence[float], scale: float) -> np.ndarray:
    """Median profile of a star in rings, over its core.

    Parameters
    ----------
    img, x, y : ndarray
        Image and its pixel coordinates; NaN is left out.
    center : sequence of float
        The star (x, y).
    scale : float
        One lambda/D in the units of x and y.

    Returns
    -------
    p : ndarray, shape (25,)
        Median in rings 0.1 lambda/D wide from 0, over that of the central 0.15 lambda/D.
    """
    r = np.hypot(x - center[0], y - center[1]) / scale
    return np.array([np.nanmedian(img[(r >= q) & (r < q + 0.1)]) for q in np.arange(25) / 10]) / np.nanmedian(img[r < 0.15])


def products(field_npz: str, badpix: str, out: str, cuts: Sequence[str]) -> None:
    """Measure the sequence and write every figure and data product.

    Parameters
    ----------
    field_npz : str
        Output of ``field``.
    badpix : str
        Bad-pixel map (``.npy``).
    out : str
        Output folder, which must not exist.
    cuts : sequence of str
        Files from ``qagpm_throughput.py extract``.

    Returns
    -------
    out : folder
        Five PNG figures and ``data/`` with the tables, model, cube and PSF library.
    """
    from astropy.io import fits
    os.makedirs(os.path.join(out, "data"))
    s = qt.MaskSequence(cuts)
    ref, pos = [], []
    for num, guess in qt.REFERENCE:
        ref.append(s.reference(num, guess))
        d = s.subtract(int(s.files(num, num)[0]), guess, 75)
        p = qt.center(ndimage.gaussian_filter(d, 2), s.x, s.y, guess, 30)
        pos.append(qt.center(ndimage.gaussian_filter(d, 2), s.x, s.y, p, 18))
    f0, a0 = np.median(ref, axis=0)
    r_ref = np.hypot(*(np.array(pos) - s.mask).T) / LOD
    grid = np.round(np.arange(0, 7.95, 0.05), 2)
    ideal = model_curve(grid)
    at_ref = float(np.median(np.interp(r_ref, grid, ideal)))
    curve = ideal / at_ref
    nums = [*range(1986, 1997), *range(SEQUENCE[0], SEQUENCE[1] + 1), *range(2207, 2238)]
    rows, images, filled, shown = measure_files(s, nums, f0, a0)
    dwells = combine(rows)
    good = [w for w in dwells if w["reliable"]]
    main_ = [w for w in dwells if w["first"] >= 2120 and w["last"] <= 2161]
    # Reference image: files 2118-2119, the star brought to the mask's position.
    psf, whole = [], []
    for (num, _), p in list(zip(qt.REFERENCE, pos))[2:]:
        d = s.subtract(int(s.files(num, num)[0]), p, 75)
        r = np.hypot(s.x - p[0], s.y - p[1])
        d = d - np.median(d[s.lit & (r > 75) & (r < 100)])
        whole.append(_shift(np.where(r < REFERENCE_RADIUS, d, np.nan), p - s.mask))
        d[(s.y >= 1395) | (s.y <= 1015)] = np.nan
        psf.append((d, p))
    shown[0] = np.mean(whole, axis=0)
    v = (np.arange(2 * qt.HALF) - qt.HALF + 0.5) / qt.SAMPLING
    print(f"Lyot stop {qt.LYOT[0]:.2f}-{qt.LYOT[1]:.2f} D. Star without the vortex, first ring (1.2-2.0 lambda/D) over core and level at 0.5-0.6 lambda/D:")
    for name, q in [(f"star at X {p[0]:.0f}", radial_profile(np.where(s.x < p[0] + 40, d, np.nan), s.x, s.y, p, LOD)) for d, p in psf] + [("model", radial_profile(s.plain, *np.meshgrid(v, v), (0, 0), 1))]:
        print(f"  {name}: {100 * q[12:20].max():.2f}%, {q[5]:.3f}")
    star = s.mask + np.mean([(w["dx_shape_px"], w["dy_shape_px"]) for w in rows if FIELD[0] <= w["file"] <= FIELD[1]], axis=0)
    close = np.mean([shown[n] for n in range(FIELD[0], FIELD[1] + 1)], axis=0)
    style()
    plot_field(field_npz, badpix, close, os.path.join(out, "full_mask.png"), star, s)
    plot_montage(s, rows, shown, os.path.join(out, "scan_montage.png"))
    plot_trajectory(rows, os.path.join(out, "trajectory.png"))
    plot_throughput(dwells, grid, curve, float(r_ref.mean()), os.path.join(out, "throughput.png"))
    plot_check(rows, os.path.join(out, "offset_check.png"))
    data = os.path.join(out, "data")
    write_csv(os.path.join(data, "throughput_measured.csv"), [dict(
        first_file=w["first"], last_file=w["last"], n_files=w["n"], offset_lamD=w["r"], offset_arcsec=w["r"] * LOD * SCALE, throughput=w["t"],
        throughput_err=SIGMA * w["t"], offset_from_shape=int(w["reliable"]), offset_lamD_shape=w["r_shape"], throughput_shape=w["t_shape"],
        offset_lamD_fluxfixed=w["r_fixed"], throughput_fluxfixed=w["t_fixed"], fitted_flux_over_reference=w["flux"], fraction_from_model=w["modeled"], sd_throughput=w["sd_t"]) for w in dwells])
    write_csv(os.path.join(data, "throughput_per_file.csv"), rows)
    write_csv(os.path.join(data, "throughput_model.csv"), [dict(offset_lamD=float(r), offset_arcsec=float(r) * LOD * SCALE, throughput=float(c), throughput_absolute=float(t))
                                                           for r, c, t in zip(grid, curve, ideal)])
    lib = [w for w in dwells if w["first"] >= 2000 and w["modeled"] <= MODEL_MAX]
    slices, cube, index = [], [], []
    for w in sorted(lib, key=lambda q: q["r"]):
        ns = [n for n in range(w["first"], w["last"] + 1) if n in images]
        k = "shape" if w["reliable"] else "fixed"
        by = {q["file"]: q for q in rows}
        slices.append(np.mean([stamp(filled[n], s.mask[0] + by[n][f"dx_{k}_px"], s.mask[1] + by[n][f"dy_{k}_px"]) for n in ns], axis=0))
        cube.append(np.mean([images[n] for n in ns], axis=0))
        index.append(dict(slice=len(index), first_file=w["first"], last_file=w["last"], offset_lamD=w["r"], offset_arcsec=w["r"] * LOD * SCALE, throughput=w["t"], offset_from_shape=int(w["reliable"]), fraction_from_model=w["modeled"]))
    slices.append(np.mean([stamp(d, *p) for d, p in psf], axis=0))
    index.append(dict(slice=len(index), first_file=2118, last_file=2119, offset_lamD=float(r_ref[2:].mean()), offset_arcsec=float(r_ref[2:].mean()) * LOD * SCALE, throughput=1.0, offset_from_shape=1, fraction_from_model=0.0))
    v = np.arange(-STAMP, STAMP + 1)
    wgt = aperture_weights(*np.meshgrid(v, v), 0, 0, EE_RADIUS)
    ee = [np.nansum(p * wgt) for p in slices]
    cards = dict(PIXSCALE=(SCALE, "[arcsec/pix], assumed"), LAMBDAD=(LOD, f"[pix] lambda/D at {qt.WAVELENGTH:.2f} um, 8.4 m"), TARGET="Procyon", DATEOBS="2026-12-19", MASK="Q-AGPM, left DX vortex")
    for name, arr, note in (("psf_cube_raw.fits", slices, "ADU, star at central pixel (81,81) FITS"),
                            ("psf_cube_EEnorm.fits", [p / e for p, e in zip(slices, ee)], "unit flux within 40 pix, star at (81,81) FITS"),
                            ("reduced_cube.fits", cube, "ADU, sky and glow subtracted, NaN where the glow saturates")):
        hd = fits.PrimaryHDU(np.array(arr, np.float32))
        for k, c in cards.items():
            hd.header[k] = c
        if name == "reduced_cube.fits":
            hd.header["MASK_X"], hd.header["MASK_Y"] = (s.mask[0] - qt.X0 + 1, "[pix] mask center, FITS"), (s.mask[1] - qt.Y0 + 1, "[pix] mask center, FITS")
        hd.header["COMMENT"] = note + "; slices listed in psf_cube_index.csv."
        hd.writeto(os.path.join(data, name))
    write_csv(os.path.join(data, "psf_cube_index.csv"), index)
    fw = [fwhm(d, p) for d, p in psf]
    ratio = np.array([w["t"] for w in good]) / np.interp([w["r"] for w in good], grid, curve)
    print(f"saturated: {s.saturated.sum()} px, equivalent radius {np.sqrt(s.saturated.sum() / np.pi):.1f} px; fit at r > {s.r[~s.saturated].min():.1f}")
    print(f"mask ({s.mask[0]:.2f}, {s.mask[1]:.2f}); reference offsets {np.round(r_ref, 2)}, flux {f0:.0f} ADU, scatter {100 * np.std([q[0] for q in ref]) / f0:.2f}%, FWHM {np.round(fw, 2)} px")
    left = [s.reference(num, guess, guess[0])[0] for num, guess in qt.REFERENCE]
    print(f"lambda/D {LOD:.2f} px at {qt.WAVELENGTH:.3f} um; reference flux with the background from the star's left side only, over the adopted: {np.round(np.array(left) / [q[0] for q in ref], 4)}")
    print(f"ideal vortex: {at_ref:.3f} at the reference; 50% at {crossing(grid, ideal):.2f} (absolute), {crossing(grid, curve):.2f} (on the reference)")
    print(f"data 50%: shape fit {crossing([w['r_shape'] for w in main_], [w['t_shape'] for w in main_]):.2f}, flux-fixed fit {crossing([w['r_fixed'] for w in main_], [w['t_fixed'] for w in main_]):.2f} lambda/D")
    print(f"data/ideal beyond {RELIABLE}: {np.round(ratio, 3)}, mean {ratio.mean():.3f}, rms about 1 {np.sqrt(np.mean((ratio - 1) ** 2)):.3f}")
    for w in dwells:
        print(w["first"], w["last"], w["n"], *(f"{k} {w[k]:.3f}" for k in ("r_shape", "r_fixed", "t_shape", "t_fixed", "sd_t", "flux", "modeled")),
              f"centroid {np.hypot(w['dx_centroid_px'], w['dy_centroid_px']) / LOD:.2f}")


def smooth(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-smooth an image around missing pixels, for display.

    Parameters
    ----------
    img : ndarray
        Image, NaN where missing.
    sigma : float
        Width, px.

    Returns
    -------
    out : ndarray
        Weighted mean of the valid pixels, NaN where the input is NaN.
    """
    ok = np.isfinite(img)
    w = np.maximum(ndimage.gaussian_filter(ok.astype(float), sigma), 1e-6)
    return np.where(ok, ndimage.gaussian_filter(np.nan_to_num(img), sigma) / w, np.nan)


def _shift(img: np.ndarray, d: Sequence[float]) -> np.ndarray:
    """Move an image by -d, keeping missing data missing.

    Parameters
    ----------
    img : ndarray
        Image, NaN where missing.
    d : sequence of float
        (dx, dy), px.

    Returns
    -------
    out : ndarray
        out(x, y) = img(x + dx, y + dy).
    """
    v = (-d[1], -d[0])
    hole = ndimage.shift(np.isnan(img).astype(float), v, order=1, cval=1.0) > 0.01
    return np.where(hole, np.nan, ndimage.shift(np.nan_to_num(img), v, order=3))


def fwhm(img: np.ndarray, p: Sequence[float]) -> float:
    """Full width at half maximum of the azimuthally averaged profile.

    Parameters
    ----------
    img : ndarray, shape (NY, BOX_NX)
        Image.
    p : sequence of float
        Center (X, Y), px.

    Returns
    -------
    w : float
        FWHM, px.
    """
    yy, xx = np.mgrid[qt.Y0:qt.Y0 + qt.NY, qt.X0:qt.X0 + img.shape[1]]
    r = np.hypot(xx - p[0], yy - p[1])
    prof = np.array([np.nanmean(img[(r >= k - 0.5) & (r < k + 0.5)]) for k in range(1, 30)])
    top = np.nanmean(img[r < 1.5])
    j = int(np.flatnonzero(prof < top / 2)[0])
    return float(2 * (j + (prof[j - 1] - top / 2) / (prof[j - 1] - prof[j])))


def main(argv: Sequence[str]) -> int:
    """Run ``field`` or ``products``.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when done; an existing output is an argument error.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("field")
    for name in ("raw", "pattern", "out"):
        f.add_argument(name)
    f.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("products")
    for name in ("field", "badpix", "out"):
        p.add_argument(name)
    p.add_argument("cuts", nargs="+")
    p.add_argument("--lyot", type=float, nargs=2, metavar=("IN", "OUT"), help="Lyot stop inner and outer diameters, pupil diameters")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    if a.cmd == "field":
        field(a.raw, a.pattern, a.out, a.workers)
    else:
        qt.LYOT[:] = a.lyot or qt.LYOT
        products(a.field, a.badpix, a.out, a.cuts)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
