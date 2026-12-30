#!/usr/bin/env python3
"""Draw the figures of the Merak reduction (UT 2026-12-25) and measure its classical ADI contrast with injected companions.

Usage
-----
    python3 merak_figures.py ROOT [--out FOLDER] [--only NAME ...] [--tpe-run FOLDER] [--filter-sweep CSV]
                             [--reduction NAME] [--star-quality CSV]

``ROOT`` holds ``Merak_UT20261225/`` (raw) and ``reduction/`` (``calib_UT20261225_local/`` and the reduction NAME, default
``Merak_UT20261225_v4``). ``NAME`` is one of
``calibration``, ``unstable``, ``sequence``, ``psf``, ``strip``, ``contrast``, ``history``, ``noise`` (needs ``--star-quality``, star_quality.py's table) and ``tpe`` (drawn only when named; ``--tpe-run`` is the KLIP-TPE run), ``filter`` (when ``--filter-sweep`` gives sweep_filter.py's table). Reads only, apart from the output folder (default
``ROOT/reduction/NAME/figures/``), where files of the same names are replaced.

Outputs
-------
fig_calibration.png
    Raw image, bad pixels and a background-subtracted coadd.
fig_unstable.png
    Scatter of the background between nods over the detector, and the areas left out.
fig_sequence.png
    Star positions, residual noise and parallactic angle against time.
fig_psf.png
    Median PSF of the four partitions and their radial profiles beside an Airy pattern.
fig_strip.png
    Scatter of DX nod B's background in detector pixels, and its classical ADI image with and without the strip beside the field stop.
fig_noise.png
    The star's peak through a nod, and a binned frame destriped by columns, and by rows after a smooth surface per quadrant is subtracted.
fig_history.png
    Classical ADI images of the successive reductions.
fig_adi.png, fig_contrast.png
    Classical ADI images with an S/N map, and 5 sigma contrast against separation.
fig_tpe.png
    Score of every evaluation of a KLIP-TPE run, its running best and the validated winners.
fig_filter.png
    Injected S/N against the width of the high-pass filter in each annulus.
contrast_cadi.csv, psf_profiles.csv, numbers.json
    Values behind the figures and those quoted in the text.

Notes
-----
The contrast is measured apart from ``check_products.py``: other high-pass (box mean), rotation (OpenCV), and throughput from companions
injected at 8 sigma and run through the same steps, which includes the self-subtraction. The 5 sigma values hold the small-sample factor
of Mawet et al. (2014).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce.figures import style  # noqa: E402

PX = 0.01074
"""float : plate scale, arcsec per pixel (scaled from NOMIC's, not measured)."""
LAM, DIAM, OBSC = 11.1e-6, 8.25, 0.11
"""float : wavelength (m), pupil diameter (m) and central obstruction of the Airy pattern."""
PARTS = ("SX_A", "SX_B", "DX_A", "DX_B")
NAMES = {"SX_A": "SX Nod A", "SX_B": "SX Nod B", "DX_A": "DX Nod A", "DX_B": "DX Nod B", "ALL": "All Four"}
COLORS = {"SX_A": "#440154", "SX_B": "#31688e", "DX_A": "#35b779", "DX_B": "#b5a00d", "ALL": "black"}
DASHES = {"SX_A": "-", "SX_B": "--", "DX_A": "-.", "DX_B": ":", "ALL": "-"}
FWHM = 27.0
EDGE = 0
"""int : pixels left out along every edge of the data before the frames are derotated; 14, half a FWHM, does not lower the noise."""


def load(red: str, part: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
    """Read one partition's products.

    Parameters
    ----------
    red : str
        Reduction folder.
    part : str
        Partition, such as ``SX_A``.

    Returns
    -------
    cube : ndarray, shape (n, ny, nx)
        Binned frames, NaN where there is no data.
    angles : ndarray, shape (n,)
        Parallactic angles, degrees.
    psf : ndarray, shape (ny, nx)
        Median PSF.
    noise : ndarray, shape (n,)
        reduce_nomic's noise tag of each frame.
    center : tuple of float
        Star position (x, y), pixels.
    """
    side, cn = part.split("_")[0], 1 if part.endswith("A") else 2
    stem = glob.glob(os.path.join(red, f"*_{side}_cube{cn}_align_cen_bin.fits"))[0][:-len(f"cube{cn}_align_cen_bin.fits")]
    with fits.open(f"{stem}cube{cn}_align_cen_bin.fits", memmap=False) as h:
        cube, hd = h[0].data.astype(np.float32), h[0].header
    ny, nx = cube.shape[1:]
    with open(f"{stem}frametags{cn}_bin.csv", newline="") as fh:
        noise = np.array([float(r["noises"]) for r in csv.DictReader(fh)])
    return (cube, fits.getdata(f"{stem}angles{cn}_bin.fits").astype(float).ravel(),
            fits.getdata(f"{stem}cube{cn}_align_cen_clean_median_PSF.fits").astype(float), noise,
            (float(hd.get("XCEN", (nx - 1) / 2)), float(hd.get("YCEN", (ny - 1) / 2))))


def turn(im: np.ndarray, angle: float, cen: Tuple[float, float]) -> np.ndarray:
    """Rotate an image counterclockwise (Y up) about a point, linear interpolation.

    Parameters
    ----------
    im : ndarray, shape (ny, nx)
        Image without NaN.
    angle : float
        Degrees.
    cen : tuple of float
        Center (x, y), pixels.

    Returns
    -------
    out : ndarray of float32, shape (ny, nx)
        Rotated image, 0 beyond the input.
    """
    import cv2
    m = cv2.getRotationMatrix2D(cen, -angle, 1.0)      # OpenCV counts counterclockwise with Y down
    return cv2.warpAffine(im.astype(np.float32), m, im.shape[::-1], flags=cv2.INTER_LINEAR)


def box_high_pass(d: np.ndarray, width: int = 61) -> np.ndarray:
    """Subtract the mean of a box, ignoring pixels without data.

    Parameters
    ----------
    d : ndarray, shape (ny, nx)
        Image, NaN where there is no data.
    width : int, default 61
        Width of the box, pixels.

    Returns
    -------
    out : ndarray of float32, shape (ny, nx)
        High-passed image, 0 where there is no data.
    """
    import cv2
    ok = np.isfinite(d)
    a = cv2.blur(np.where(ok, d, 0).astype(np.float32), (width, width))
    w = cv2.blur(ok.astype(np.float32), (width, width))
    return np.where(ok, d - a / np.maximum(w, 0.05), 0).astype(np.float32)


def inner(ok: np.ndarray, edge: int) -> np.ndarray:
    """Leave out the pixels within ``edge`` px of one without data, True where data remain."""
    import cv2
    if edge <= 0:
        return ok
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1, 2 * edge + 1))
    return cv2.erode(ok.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def adi(cube: np.ndarray, angles: np.ndarray, cen: Tuple[float, float], edge: int = EDGE) -> Tuple[np.ndarray, np.ndarray]:
    """Classical ADI: subtract the median frame, high-pass, derotate and sum.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        Frames.
    angles : ndarray, shape (n,)
        Parallactic angles, degrees.
    cen : tuple of float
        Star position (x, y), pixels.
    edge : int, default ``EDGE``
        Pixels closer than this to one without data are left out: there the high-pass has data on one side only, and
        slopes in the background become bright or dark rims.

    Returns
    -------
    total, weight : ndarray, shape (ny, nx)
        Sum of the derotated frames, and the number of frames with data.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(cube, axis=0)
    s, w = np.zeros(med.shape), np.zeros(med.shape)
    for f, a in zip(cube, angles):
        d = f - med
        ok = inner(np.isfinite(d), edge)
        s += turn(np.where(ok, box_high_pass(d), 0), a, cen)
        w += turn(ok, a, cen)
    return s, w


def template(psf: np.ndarray, cen: Tuple[float, float], rmax: float = 60.0) -> np.ndarray:
    """Background-subtracted PSF within a radius.

    Parameters
    ----------
    psf : ndarray, shape (ny, nx)
        Median PSF.
    cen : tuple of float
        Star position (x, y), pixels.
    rmax : float, default 60
        Radius kept, pixels.

    Returns
    -------
    t : ndarray, shape (ny, nx)
        Template, 0 beyond ``rmax``.
    """
    yy, xx = np.indices(psf.shape)
    r = np.hypot(xx - cen[0], yy - cen[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.where(r < rmax, np.nan_to_num(psf - np.nanmedian(psf[(r > 80) & (r < 120)])), 0.0)


def add_companions(cube: np.ndarray, angles: np.ndarray, t: np.ndarray, cen: Tuple[float, float],
                   where: Sequence[Tuple[float, float, float]]) -> np.ndarray:
    """Add companions at fixed sky positions.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        Frames.
    angles : ndarray, shape (n,)
        Parallactic angles, degrees.
    t : ndarray, shape (ny, nx)
        Template of the star, at ``cen``.
    cen : tuple of float
        Star position (x, y), pixels.
    where : sequence of (float, float, float)
        Radius (px), angle from +X in the derotated image (degrees, counterclockwise) and contrast.

    Returns
    -------
    out : ndarray, shape (n, ny, nx)
        A copy with the companions.
    """
    import cv2
    out = cube.copy()
    for f, a in zip(out, angles):
        for r, th, c in where:
            q = np.deg2rad(th - a)
            m = np.float32([[1, 0, r * np.cos(q)], [0, 1, r * np.sin(q)]])
            f += c * cv2.warpAffine(t.astype(np.float32), m, t.shape[::-1], flags=cv2.INTER_LINEAR)
    return out


def apertures(im: np.ndarray, r: float, cen: Tuple[float, float], angles: Sequence[float] = ()) -> np.ndarray:
    """Means in apertures one FWHM wide on a circle.

    Parameters
    ----------
    im : ndarray, shape (ny, nx)
        Image, NaN where there is no data.
    r : float
        Radius of the circle, pixels.
    cen : tuple of float
        Center (x, y), pixels.
    angles : sequence of float, optional
        Angles from +X, degrees; default one aperture per FWHM around the circle.

    Returns
    -------
    v : ndarray
        Means; NaN with data in under 90% of an aperture.
    """
    th = np.deg2rad(angles) if len(angles) else np.arange(int(2 * np.pi * r / FWHM)) * 2 * np.pi / int(2 * np.pi * r / FWHM)
    yy, xx = np.indices(im.shape)
    v = []
    for q in th:
        x, y = cen[0] + r * np.cos(q), cen[1] + r * np.sin(q)
        x0, x1, y0, y1 = int(x - 16), int(x + 18), int(y - 16), int(y + 18)
        if min(x0, y0) < 0 or x1 > im.shape[1] or y1 > im.shape[0]:
            v.append(np.nan)
            continue
        b = im[y0:y1, x0:x1][np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y) <= FWHM / 2]
        v.append(np.nanmean(b) if np.isfinite(b).mean() > 0.9 else np.nan)
    return np.array(v)


def smooth(im: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Gaussian blur for display, ignoring pixels without data, which stay NaN."""
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(im)
    return np.where(ok, gaussian_filter(np.where(ok, im, 0), sigma) / np.maximum(gaussian_filter(ok.astype(float), sigma), 0.05), np.nan)


def snr_map(im: np.ndarray, cen: Tuple[float, float]) -> np.ndarray:
    """S/N of a point source at every pixel.

    Parameters
    ----------
    im : ndarray, shape (ny, nx)
        Image, NaN where there is no data.
    cen : tuple of float
        Star position (x, y), pixels.

    Returns
    -------
    snr : ndarray, shape (ny, nx)
        Mean in an aperture of one FWHM less the median of its ring, over 1.4826 times the ring's median absolute deviation. Rings are one
        FWHM wide. NaN within one FWHM of the star and with data in under 90% of the aperture. No small-sample correction.
    """
    import cv2
    ok = np.isfinite(im).astype(np.float32)
    g = np.arange(-14, 15)
    k = (np.hypot(*np.meshgrid(g, g)) <= FWHM / 2).astype(np.float32)
    w = cv2.filter2D(ok, -1, k, borderType=cv2.BORDER_CONSTANT)
    v = cv2.filter2D(np.where(ok > 0, im, 0).astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT) / np.maximum(w, 1)
    v = np.where(w >= 0.9 * k.sum(), v, np.nan)
    yy, xx = np.indices(im.shape)
    r = np.hypot(xx - cen[0], yy - cen[1])
    out = np.full(im.shape, np.nan)
    for a in np.arange(FWHM, r.max(), 4.0):
        ring, here = v[np.abs(r - a) <= FWHM / 2], np.abs(r - a) <= 2
        ring = ring[np.isfinite(ring)]
        if ring.size > 500:
            out[here] = (v[here] - np.median(ring)) / (1.4826 * np.median(np.abs(ring - np.median(ring))))
    return out


def ratio(s: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    """Mean image from ``adi``'s sums, NaN with data in under 40% of n frames."""
    return np.where(w > 0.4 * n, s / np.maximum(w, 1), np.nan)


def settings(red: str) -> Dict:
    """Settings of a reduction's last run."""
    with open(sorted(glob.glob(os.path.join(red, "settings_*.json")))[-1]) as fh:
        return json.load(fh)


def fig_calibration(root: str, red: str, out: str) -> None:
    """Draw ``fig_calibration.png`` (see the module's docstring)."""
    from gnomic_reduce.fitsio import iter_frames, read_layout
    plt = style()
    lay = read_layout(glob.glob(os.path.join(root, "Merak_UT20261225", "raw", "GNOMIC_UT20261225_00700.fits*"))[0])
    raw = next(iter_frames(lay, 0, 1))[1]
    work = os.path.join(red, "work")
    bad, sub = np.load(os.path.join(work, "bad_frame.npy")), np.load(sorted(glob.glob(os.path.join(work, "check_sub_*.npy")))[-1])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.05), layout="constrained", sharey=True)
    lit = np.load(os.path.join(work, "lit_field.npy"))
    ys, xs = np.nonzero(lit.any(1))[0], np.nonzero(lit.any(0))[0]
    b = bad.reshape(300, 5, 300, 5).mean((1, 3))
    m = np.where(bad, np.nan, sub)
    for a, z, title, label, kw in ((ax[0], raw / 1e3, "Raw 0.6 s Image", "Counts (1000 ADU)", dict(vmin=0, vmax=14, cmap="inferno")),
                                   (ax[1], 100 * b, "Bad-Pixel Density", "Bad Pixels (%)", dict(vmin=0, vmax=100, cmap="viridis", extent=(0, 1500, 0, 1500))),
                                   (ax[2], m, "Coadd Minus Background", "Counts (ADU)", dict(vmin=-8, vmax=16, cmap="inferno"))):
        im = a.imshow(z, **kw)
        fig.colorbar(im, ax=a, location="bottom", shrink=0.9, aspect=30, label=label, pad=0.02)
        a.set(title=title, xlabel="X (px)", xlim=(xs[0] - 45, xs[-1] + 45), ylim=(ys[0] - 45, ys[-1] + 45), xticks=(250, 750, 1250), yticks=(250, 500, 750, 1000, 1250))
    if st_boxes := settings(red).get("mask_boxes"):
        for x0, x1, y0, y1 in st_boxes:
            ax[2].add_patch(plt.Rectangle((x0, y0), x1 - x0 - 4, y1 - y0, fill=False, ec="white", lw=0.9, ls="--"))
    for a, letter in zip(ax, "abc"):
        a.text(0.0, 1.03, letter, transform=a.transAxes, fontweight="bold", fontsize=10, ha="left")
    ax[0].set_ylabel("Y (px)")
    fig.savefig(os.path.join(out, "fig_calibration.png"), dpi=300)
    plt.close(fig)


def fig_sequence(red: str, out: str) -> Dict:
    """Draw ``fig_sequence.png`` and return the sequence's numbers."""
    plt = style()
    with open(os.path.join(red, "coadds.csv"), newline="") as fh:
        csv.field_size_limit(1 << 30)
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["t_mid_s"]) for r in rows]) / 60
    why = np.array([json.loads(r["why"]) for r in rows])
    st = [json.loads(r["stars"]) for r in rows]
    x = np.array([[s[k][0] if len(s) > k else np.nan for k in (0, 1)] for s in st])
    fw = np.array([[s[k][4] if len(s) > k and len(s[k]) > 4 else np.nan for k in (0, 1)] for s in st])
    res = np.array([json.loads(r["resid_sigma"].replace("NaN", "null")) for r in rows], dtype=float)
    pa = np.rad2deg(np.unwrap(np.deg2rad([float(r["angle"]) for r in rows])))
    pk = np.array([[s[k][3] if len(s) > k and s[k][2] > 0 else np.nan for k in (0, 1)] for s in st], float)
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 5.0), sharex=True, layout="constrained", height_ratios=(0.8, 1.2, 0.9, 0.8))
    for k, (side, c, mark) in enumerate((("SX", COLORS["SX_B"], "."), ("DX", COLORS["DX_A"], "."))):
        ok = why[:, k] == "ok"
        ax[0].plot(t[ok], np.where(x[ok, k] > 700, 1, 0) + (0.18 if k else -0.18), mark, ms=2, color=c, label=side)
        rel = np.full(len(t), np.nan)
        for nod in (x[:, k] > 700, x[:, k] <= 700):
            a, b = np.flatnonzero(nod & np.isfinite(pk[:, k])), np.flatnonzero(nod & ok)
            rel[a] = [pk[i, k] / np.median(pk[b[np.abs(t[b] - t[i]) < 10], k]) if (np.abs(t[b] - t[i]) < 10).any() else np.nan for i in a]
        lost = (why[:, k] == "loop") | (why[:, k] == "position")
        ax[1].plot(t[lost], rel[lost], "x", ms=2, mew=0.4, color="0.6", zorder=1, label="Left Out" if k else None)
        ax[1].plot(t[ok], rel[ok], ".", ms=1.5, color=c, zorder=2)
        ax[2].plot(t[ok], res[ok, k], ".", ms=1.6, color=c)
    ax[0].set(yticks=(0, 1), yticklabels=("A", "B"), ylabel="Nod", ylim=(-0.5, 1.5))
    ax[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.5), ncols=2, markerscale=4)
    ax[1].set(ylabel="Star Peak", ylim=(0, 1.15), yticks=(0, 0.5, 1))
    ax[1].legend(loc="lower left", markerscale=3)
    ax[2].set(ylabel="Noise (ADU)", ylim=(1.8, 6.4))
    ax[3].plot(t, pa + 360, color="black", lw=1.2)
    ax[3].set(ylabel="PA (deg)", xlabel="Time from 11:55 UT (min)", xlim=(t.min() - 1, t.max() + 1))
    for a, letter in zip(ax, "abcd"):
        a.text(-0.075, 1.0, letter, transform=a.transAxes, va="top", fontweight="bold", fontsize=10)
        a.grid(alpha=0.25, lw=0.5)
    fig.savefig(os.path.join(out, "fig_sequence.png"), dpi=300)
    plt.close(fig)
    q = {"rotation_deg": float(np.ptp(pa)), "minutes": float(np.ptp(t)), "coadds": len(rows)}
    for k, side in enumerate(("SX", "DX")):
        ok = why[:, k] == "ok"
        q[side] = {"good": int(ok.sum()), "residual_noise_median": float(np.nanmedian(res[ok, k])), "x_scatter_within_nod": [
            float(np.nanstd(x[ok & (np.abs(x[:, k] - c) < 80), k])) for c in (435, 975)], "star_fwhm_single": float(np.nanmedian(fw[ok, k]))}
    return q


def airy(r_px: np.ndarray) -> np.ndarray:
    """Airy pattern of an obstructed pupil, peak 1, at radii in pixels, averaged over 9.81-12.41 um."""
    from scipy.special import j1
    tot = np.zeros(np.shape(r_px))
    for lam in np.linspace(9.81e-6, 12.41e-6, 14):
        v = np.pi * DIAM / lam * np.deg2rad(np.maximum(r_px, 1e-6) * PX / 3600)
        e = OBSC
        tot += ((2 * j1(v) / v - e ** 2 * 2 * j1(e * v) / (e * v)) / (1 - e ** 2)) ** 2
    return tot / 14


def fig_psf(red: str, out: str) -> Dict:
    """Draw ``fig_psf.png``, write ``psf_profiles.csv`` and return each partition's width."""
    plt = style()
    fig = plt.figure(figsize=(7.2, 3.2), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1.12, 1))
    gs = left.add_gridspec(2, 2)
    r = np.arange(0, 150, 1.0)
    prof, q = {}, {}
    for k, p in enumerate(PARTS):
        _, _, psf, _, cen = load(red, p)
        yy, xx = np.indices(psf.shape)
        rr = np.hypot(xx - cen[0], yy - cen[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            z = psf - np.nanmedian(psf[(rr > 130) & (rr < 170)])
            z = z / np.nanmean(z[rr < 2])
            prof[p] = np.array([np.nanmedian(z[(rr >= a - 0.5) & (rr < a + 0.5)]) if a else 1.0 for a in r])
        q[p] = {"fwhm_px": float(2 * np.interp(-0.5, -prof[p][:40], r[:40]))}
        c = int(round(cen[0]))
        a = left.add_subplot(gs[k // 2, k % 2])
        im = a.imshow(np.log10(np.clip(z[c - 110:c + 110, c - 110:c + 110], 1e-4, 1)), vmin=-4, vmax=0, cmap="inferno", extent=(-110 * PX, 110 * PX) * 2)
        a.set(xticks=(-1, 0, 1), yticks=(-1, 0, 1))
        a.text(0.04, 0.95, NAMES[p], transform=a.transAxes, va="top", color="white", fontsize=8)
        if k % 2:
            a.set_yticklabels([])
        else:
            a.set_ylabel("ΔY (Arcsec)")
        if k < 2:
            a.set_xticklabels([])
        else:
            a.set_xlabel("ΔX (Arcsec)")
    left.colorbar(im, ax=left.axes, shrink=0.9, label="Log10 (Peak = 1)", pad=0.01)
    a = right.add_subplot()
    for p in PARTS:
        a.semilogy(r * PX, np.where(prof[p] > 0, prof[p], np.nan), DASHES[p], color=COLORS[p], lw=1.4, label=NAMES[p])
    mod = airy(r)
    a.semilogy(r * PX, mod, color="0.55", lw=2.5, alpha=0.6, zorder=0, label="Airy Pattern, 8.25 m")
    a.set(xlabel="Separation (Arcsec)", ylabel="Relative Intensity", xlim=(0, 1.4), ylim=(1e-4, 1.5))
    a.grid(alpha=0.25, lw=0.5)
    a.legend(fontsize=7)
    fig.savefig(os.path.join(out, "fig_psf.png"), dpi=300)
    plt.close(fig)
    q["airy_fwhm_px"] = float(2 * np.interp(-0.5, -mod[:40], r[:40]))
    with open(os.path.join(out, "psf_profiles.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["radius_px"] + list(PARTS) + ["airy"])
        w.writerows([[a] + [prof[p][i] for p in PARTS] + [mod[i]] for i, a in enumerate(r)])
    return q


def fig_unstable(red: str, out: str) -> Dict:
    """Draw ``fig_unstable.png``: the map of the background's scatter between nods, with the areas left out outlined.

    Parameters
    ----------
    red : str
        Reduction folder with its ``work``.
    out : str
        Output folder.

    Returns
    -------
    num : dict
        ``masked_share``, the share of the lit field left out.
    """
    plt = style()
    ratio_map, hot, lit = (np.load(os.path.join(red, "work", f + ".npy")) for f in ("unstable_ratio", "unstable", "lit_field"))
    fig, ax = plt.subplots(figsize=(3.5, 3.1), layout="constrained")
    im = ax.imshow(ratio_map, vmin=0.5, vmax=4, cmap="inferno", extent=(0, lit.shape[1], 0, lit.shape[0]))
    ax.contour(hot & lit, levels=[0.5], colors="cyan", linewidths=0.6)
    ys, xs = np.nonzero(lit.any(1))[0], np.nonzero(lit.any(0))[0]
    ax.set(xlim=(xs[0] - 45, xs[-1] + 45), ylim=(ys[0] - 45, ys[-1] + 45), xlabel="X (px)", ylabel="Y (px)", xticks=(250, 750, 1250), yticks=(250, 500, 750, 1000, 1250))
    fig.colorbar(im, ax=ax, location="bottom", shrink=0.9, aspect=30, pad=0.02, label="Scatter Between Nods (Median = 1)")
    fig.savefig(os.path.join(out, "fig_unstable.png"), dpi=300)
    plt.close(fig)
    return {"masked_share": float(hot[lit].mean())}


def fig_strip(red: str, out: str) -> None:
    """Draw ``fig_strip.png``; needs the products made before ``mask_boxes`` in ``prev_*/``."""
    plt = style()
    work = os.path.join(red, "work")
    with open(os.path.join(work, "state_background.json")) as fh:
        diag = json.load(fh)["diag"]
    with open(os.path.join(work, "state_stars.json")) as fh:
        stars = json.load(fh)["stars"]
    n, r = len(diag), 440
    mm = np.memmap(os.path.join(work, "cut_DX.f32"), np.float32, "r", shape=(n, 2 * r, 2 * r))
    use = [i for i in range(n) if diag[i]["status_sides"][1] == "ok" and 850 < stars[i][1][0] < 1150]
    use = use[::max(1, len(use) // 300)]
    s = np.zeros((3, 375, 375))
    for i in use:
        x0, y0 = diag[i]["cut0"][1]
        f = np.full((1500, 1500), np.nan, np.float32)
        ya, yb, xa, xb = max(y0, 0), min(y0 + 2 * r, 1500), max(x0, 0), min(x0 + 2 * r, 1500)
        f[ya:yb, xa:xb] = mm[i, ya - y0:yb - y0, xa - x0:xb - x0]
        g = f.reshape(375, 4, 375, 4)
        w = np.isfinite(g).sum((1, 3))
        m = np.where(w > 8, np.nansum(g, (1, 3)) / np.maximum(w, 1), np.nan)
        m = m - np.nanmedian(m)
        s += np.where(np.isfinite(m), [np.ones_like(m), np.nan_to_num(m), np.nan_to_num(m) ** 2], 0)
    sd = np.where(s[0] > 60, np.sqrt(np.maximum(s[2] / np.maximum(s[0], 1) - (s[1] / np.maximum(s[0], 1)) ** 2, 0)), np.nan)
    ims = []
    for folder in (sorted(glob.glob(os.path.join(red, "prev_*")))[-1], red):
        cube, ang, psf, noise, cen = load(folder, "DX_B")
        g = noise < 1.3
        t = template(psf, cen)
        ims.append(ratio(*adi(cube[g], ang[g], cen), g.sum()) / t.max())
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
    im = ax[0].imshow(sd / np.nanmedian(sd), vmin=0, vmax=5, cmap="viridis", extent=(0, 1500, 0, 1500))
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="Scatter (Median = 1)")
    ax[0].set(xlim=(500, 1500), ylim=(700, 1300), title="DX Nod B Background", xlabel="X (px)", ylabel="Y (px)", xticks=(500, 1000, 1500))
    ax[0].set_aspect("equal")
    e = 440 * PX
    for a, z, title in zip(ax[1:], ims, ("ADI, Strip Kept", "ADI, Strip Masked")):
        im = a.imshow(1e3 * smooth(z), vmin=-0.5, vmax=0.5, cmap="inferno", extent=(-e, e, -e, e))
        a.set(title=title, xlabel="ΔRA (Arcsec)", xlim=(4.6, -4.6)[::-1], xticks=(-4, -2, 0, 2, 4), yticks=(-4, -2, 0, 2, 4))
        a.set_xticklabels(["4", "2", "0", "−2", "−4"])
    ax[1].set_ylabel("ΔDec (Arcsec)")
    fig.colorbar(im, ax=ax[2], shrink=0.8, label="Contrast (10$^{-3}$)")
    fig.savefig(os.path.join(out, "fig_strip.png"), dpi=300)
    plt.close(fig)


def fig_noise(red: str, table: str, out: str) -> Dict:
    """Draw ``fig_noise.png``: the star's peak through a nod, and one binned background-subtracted frame destriped by
    columns and by rows (``background.level_rows``).

    Parameters
    ----------
    red : str
        Reduction folder with its ``work``.
    table : str
        star_quality.py's table.
    out : str
        Output folder.

    Returns
    -------
    num : dict
        Share of images with a peak under 0.95 of the closed loop's in the first 3 s and last 10 s of a nod and between, and the
        frame's scatter after smoothing to the PSF, ADU, by destriping.
    """
    from gnomic_reduce.background import clipped_mean, destripe, level_rows
    plt = style()
    with open(table, newline="") as fh:
        q = list(csv.DictReader(fh))
    v = {k: np.array([float(r[k]) for r in q]) for k in ("since_s", "until_s", "peak", "t_s")}
    part = np.array([r["side"] + "_" + r["nod"] for r in q])
    rel, mid = np.full(len(q), np.nan), (v["since_s"] > 5) & (v["until_s"] > 15)
    for p in PARTS:
        a, b = np.flatnonzero(part == p), np.flatnonzero((part == p) & mid)
        rel[a] = [v["peak"][i] / np.median(v["peak"][b][np.abs(v["t_s"][b] - v["t_s"][i]) < 600]) for i in a]
    ends = (v["since_s"] < 3) | (v["until_s"] < 10)
    # one bin of DX nod A and the opposite nods around it
    work = os.path.join(red, "work")
    with open(os.path.join(work, "state_stars.json")) as fh:
        s = json.load(fh)
    with open(os.path.join(red, "coadds.csv"), newline="") as fh:
        csv.field_size_limit(1 << 30)
        t = np.array([float(r["t_mid_s"]) for r in csv.DictReader(fh)])
    ok = np.array([w[1] == "ok" for w in s["why"]])
    xs = np.array([w[1][0] if len(w) > 1 else np.nan for w in s["stars"]])
    here, there = np.flatnonzero(ok & (xs < 700)), np.flatnonzero(ok & (xs > 700))
    first = here[np.argmin(np.abs(t[here] - 3000))]
    idx = here[(here >= first) & (t[here] < t[first] + 45)][:33]
    mm = np.memmap(os.path.join(work, "coadds.f32"), np.float32, "r", shape=(len(t), 1500, 1500))
    box = (slice(840, 1290), slice(40, 1470))
    mean = lambda ii: clipped_mean(np.stack([mm[(i,) + box] for i in ii]), 4.0)              # noqa: E731
    t0 = t[idx].mean()
    b0, b1 = there[(t[there] < t0) & (t[there] > t0 - 150)], there[(t[there] > t0) & (t[there] < t0 + 150)]
    w1 = (t0 - t[b0].mean()) / (t[b1].mean() - t[b0].mean())
    im = mean(idx) - (1 - w1) * mean(b0) - w1 * mean(b1)
    bad, lit, quads = (np.load(os.path.join(work, f + ".npy"))[box] for f in ("bad_frame", "lit_field", "quads"))
    im = np.where(bad | ~lit, np.nan, im).astype(np.float32)
    yy, xx = np.indices(im.shape)
    star = np.zeros(im.shape, bool)
    for g in s["mains"][1]:
        star |= np.hypot(xx + 40 - g[0], yy + 840 - g[1]) < 120
    num = {"bad_share_ends": float((rel[ends] < 0.95).mean()), "bad_share_middle": float((rel[~ends] < 0.95).mean())}
    fig = plt.figure(figsize=(7.2, 3.6), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=(0.9, 1.0, 1.0))
    a0, a1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    for a, k, lab in ((a0, "since_s", "Time Since the Nod Began (s)"), (a1, "until_s", "Time Until the Nod Ends (s)")):
        for side, c, dx in (("SX", COLORS["SX_B"], -0.12), ("DX", COLORS["DX_A"], 0.12)):
            m = np.array([p.startswith(side) for p in part]) & (v[k] < 20) & (v["until_s" if k == "since_s" else "since_s"] > 12)
            a.plot(v[k][m] + dx, rel[m], ".", ms=1.6, alpha=0.5, color=c, label=side)
        a.set(xlabel=lab, ylabel="Star Peak", ylim=(0, 1.1), xlim=(-0.7, 20) if k == "since_s" else (20, -0.7))
        a.grid(alpha=0.25, lw=0.5)
    a0.legend(markerscale=5, loc="lower right")
    for row, axes, title in ((0, "x", "Columns Destriped"), (1, "y", "Rows Destriped")):
        z = destripe(im.copy(), star, quads, lit, "x", 100) if axes == "x" else level_rows(im.copy(), star, quads, lit, settings(red))
        h = smooth(np.where(np.isfinite(z), box_high_pass(z), np.nan), 8.0)
        far = np.isfinite(h) & ~star
        num[f"scatter_{axes}_adu"] = float(1.4826 * np.median(np.abs(h[far] - np.median(h[far]))))
        a = fig.add_subplot(gs[row, 1:])
        i = a.imshow(h, vmin=-0.25, vmax=0.25, cmap="inferno", extent=(40, 1470, 840, 1290))
        a.set(title=title, ylabel="Y (px)", yticks=(900, 1050, 1200))
        if row:
            a.set_xlabel("X (px)")
        else:
            a.set_xticklabels([])
        fig.colorbar(i, ax=a, label="Counts (ADU)", shrink=0.9, pad=0.01)
    for a, letter in zip((a0, a1, fig.axes[2], fig.axes[4]), "abcd"):
        a.text(-0.02, 1.03, letter, transform=a.transAxes, fontweight="bold", fontsize=10, ha="right")
    fig.savefig(os.path.join(out, "fig_noise.png"), dpi=300)
    plt.close(fig)
    return num


def fig_history(folders: Sequence[Tuple[str, str]], out: str) -> None:
    """Draw ``fig_history.png``: classical ADI images of several reductions, one per row.

    Parameters
    ----------
    folders : sequence of (str, str)
        Label and folder of each reduction.
    out : str
        Output folder.
    """
    plt = style()
    fig, ax = plt.subplots(len(folders), 5, figsize=(7.2, 1.42 * len(folders) + 0.35), layout="constrained", sharex=True, sharey=True)
    for row, (label, folder) in zip(ax, folders):
        total, weight, n = 0, 0, 0
        for k, p in enumerate(PARTS + ("ALL",)):
            if p != "ALL":
                cube, ang, psf, noise, cen = load(folder, p)
                g = noise < 1.3
                tt = template(psf, cen)
                s, w = adi(cube[g], ang[g], cen, 0)
                s = s / float(np.nanmean(apertures(tt, 0.001, cen, [0.0])))
                total, weight, n = total + s, weight + w, n + int(g.sum())
                z = ratio(s, w, int(g.sum()))
            else:
                z = ratio(total, weight, n)
            e = z.shape[0] / 2 * PX
            h = row[k].imshow(1e3 * smooth(z), vmin=-0.4, vmax=0.4, cmap="inferno", extent=(-e, e, -e, e))
            row[k].set(xlim=(-4.5, 4.5), ylim=(-4.2, 4.2), xticks=(-3, 0, 3), yticks=(-3, 0, 3))
            row[k].set_xticklabels(["3", "0", "−3"])
        row[0].set_ylabel(label + "\nΔDec (Arcsec)", fontsize=8)
    for k, p in enumerate(PARTS + ("ALL",)):
        ax[0, k].set_title(NAMES[p])
        ax[-1, k].set_xlabel("ΔRA (Arcsec)")
    fig.colorbar(h, ax=ax, shrink=0.6, label="Contrast (10$^{-3}$)", pad=0.01)
    fig.savefig(os.path.join(out, "fig_history.png"), dpi=300)
    plt.close(fig)


def contrast(red: str, out: str) -> Dict:
    """Classical ADI of each partition and of all four, with injected companions; draws ``fig_adi.png`` and ``fig_contrast.png``."""
    from scipy.stats import norm, t as student
    plt = style()
    radii = np.array([0.35, 0.5, 0.65, 0.8, 1.0, 1.2, 1.5, 1.85, 2.2, 2.55, 2.9, 3.25, 3.6, 3.95]) / PX
    parts = {}
    for p in PARTS:
        cube, ang, psf, noise, cen = load(red, p)
        g = noise < 1.3
        parts[p] = dict(cube=cube[g], ang=ang[g], t=template(psf, cen), cen=cen, n=int(g.sum()))
        q = parts[p]
        q["peak"] = float(np.nanmean(apertures(q["t"], 0.001, cen, [0.0])))
        q["s"], q["w"] = adi(q["cube"], q["ang"], cen)
        q["s"] /= q["peak"]
    ntot = sum(q["n"] for q in parts.values())
    ims = {p: ratio(q["s"], q["w"], q["n"]) for p, q in parts.items()}
    ims["ALL"] = ratio(sum(q["s"] for q in parts.values()), sum(q["w"] for q in parts.values()), ntot)
    cen = parts["SX_A"]["cen"]
    sd = {p: np.array([np.nanstd(apertures(im, r, cen), ddof=1) if np.isfinite(apertures(im, r, cen)).sum() > 5 else np.nan for r in radii]) for p, im in ims.items()}
    num = {p: np.array([np.isfinite(apertures(im, r, cen)).sum() for r in radii]) for p, im in ims.items()}
    # throughput: every third radius in one pass, three passes at angles 120 deg apart; the difference to the plain reduction
    got = {p: np.full((len(radii), 3), np.nan) for p in ims}
    for go in range(3):
        for first in range(3):
            ks = list(range(first, len(radii), 3))
            th = {k: (40 + 120 * go + 77 * k) % 360 for k in ks}
            c = {k: 8 * (sd["ALL"][k] if np.isfinite(sd["ALL"][k]) else 2e-4) for k in ks}
            s_all, w_all = 0, 0
            for p, q in parts.items():
                s, w = adi(add_companions(q["cube"], q["ang"], q["t"], q["cen"], [(radii[k], th[k], c[k]) for k in ks]), q["ang"], q["cen"])
                s = s / q["peak"]
                d = ratio(s - q["s"], w, q["n"])
                s_all, w_all = s_all + s - q["s"], w_all + w
                for k in ks:
                    got[p][k, go] = apertures(d, radii[k], q["cen"], [th[k]])[0] / c[k]
            d = ratio(s_all, w_all, ntot)
            for k in ks:
                got["ALL"][k, go] = apertures(d, radii[k], cen, [th[k]])[0] / c[k]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        thr = {p: np.nanmean(v, axis=1) for p, v in got.items()}
    five = {}
    for p in ims:
        n2 = np.maximum(num[p], 3)
        tau = student.isf(norm.sf(5), n2 - 2) * np.sqrt(1 + 1 / n2)
        five[p] = tau * sd[p] / thr[p]
    with open(os.path.join(out, "contrast_cadi.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["partition", "sep_arcsec", "apertures", "noise_1sigma_raw", "throughput", "throughput_min", "throughput_max", "contrast_5sigma"])
        for p in ims:
            for k, r in enumerate(radii):
                v = got[p][k][np.isfinite(got[p][k])]
                w.writerow([p, round(r * PX, 3), int(num[p][k]), sd[p][k], thr[p][k], v.min() if v.size else "", v.max() if v.size else "", five[p][k]])
    np.savez_compressed(os.path.join(out, "cadi_images.npz"), **ims)
    e = 440 * PX
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.95), layout="constrained", sharey=True, sharex=True)
    lim = 0.3
    for a, (p, im) in zip(ax.flat, ims.items()):
        h = a.imshow(1e3 * smooth(im), vmin=-lim, vmax=lim, cmap="inferno", extent=(-e, e, -e, e))
        a.set_title(NAMES[p])
    sn = snr_map(ims["ALL"], cen)
    h2 = ax[1, 2].imshow(sn, vmin=-5, vmax=5, cmap="viridis", extent=(-e, e, -e, e))
    ax[1, 2].set_title("All Four, S/N")
    for a in ax.flat:
        a.plot(0, 0, "+", color="cyan", ms=5, mew=0.8)
        a.set(xticks=(-4, -2, 0, 2, 4), yticks=(-4, -2, 0, 2, 4), xlim=(-4.5, 4.5), ylim=(-4.2, 4.2))
        a.set_xticklabels(["4", "2", "0", "−2", "−4"])
    for a in ax[1]:
        a.set_xlabel("ΔRA (Arcsec)")
    for a in ax[:, 0]:
        a.set_ylabel("ΔDec (Arcsec)")
    fig.colorbar(h, ax=ax[0, :], shrink=0.95, label="Contrast (10$^{-3}$)", pad=0.01)
    fig.colorbar(h2, ax=ax[1, :], shrink=0.95, label="S/N", pad=0.01)
    fig.savefig(os.path.join(out, "fig_adi.png"), dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.5, 3.1), layout="constrained")
    for p in ims:
        ax.semilogy(radii * PX, five[p], DASHES[p], color=COLORS[p], lw=2.2 if p == "ALL" else 1.1, marker="o" if p == "ALL" else None, ms=3, label=NAMES[p])
    ax.set(xlabel="Separation (Arcsec)", ylabel="5σ Contrast", xlim=(0.2, 4.1))
    ax.grid(alpha=0.25, lw=0.5, which="both")
    ax.legend(fontsize=7, ncols=2)
    fig.savefig(os.path.join(out, "fig_contrast.png"), dpi=300)
    plt.close(fig)
    return {p: {"frames": parts[p]["n"] if p in parts else ntot, "sep_arcsec": [round(r * PX, 3) for r in radii], "noise_raw": sd[p].tolist(),
                "throughput": thr[p].tolist(), "contrast_5sigma": five[p].tolist()} for p in ims}


def fig_tpe(run: str, out: str) -> Dict:
    """Draw ``fig_tpe.png`` from the finished annuli of a KLIP-TPE run.

    Parameters
    ----------
    run : str
        Run folder, with ``results.jsonl`` and ``annulusNN/validation.json`` and ``final_setup.txt``.
    out : str
        Output folder.

    Returns
    -------
    num : dict
        Per annulus: evaluations, injected contrast, best search score, the winner's median S/N on fresh injections, their scatter and
        the contrast at S/N 5, by scaling.
    """
    plt = style()
    with open(os.path.join(run, "results.jsonl")) as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    # results.jsonl counts annuli from 0, the annulusNN folders from 1.
    done = [k for k in sorted({r["annulus"] + 1 for r in rows}) if os.path.exists(os.path.join(run, f"annulus{k:02d}", "final_setup.txt"))]
    fig, ax = plt.subplots(len(done), 1, figsize=(3.5, 0.55 + 1.75 * len(done)), layout="constrained", squeeze=False)
    num = {}
    for a, k in zip(ax[:, 0], done):
        q = sorted((r for r in rows if r["annulus"] == k - 1 and r["phase"] in ("warmup", "tpe", "explore", "local", "seed")), key=lambda r: r["index"])
        i, v = np.array([r["index"] for r in q]), np.array([r["score"] for r in q], float)
        warm = np.array([r["phase"] == "warmup" for r in q])
        text = dict(x.split(":", 1) for x in open(os.path.join(run, f"annulus{k:02d}", "final_setup.txt")) if ":" in x and not x.startswith("#"))
        text = {a_.strip(): b_.strip() for a_, b_ in text.items()}
        with open(os.path.join(run, f"annulus{k:02d}", "validation.json")) as fh:
            val = json.load(fh)
        c, won = float(q[0]["contrast"]), float(text["median_SNR"])
        cand = [x for x in val if x["eval_index"] == int(text["step"]) - 1]
        if not cand or not np.any(np.isclose(v[i == cand[0]["eval_index"]], cand[0]["search_score"], atol=1e-6)):
            raise ValueError(f"annulus {k}: the winner in final_setup.txt does not match results.jsonl")
        num[f"annulus{k}"] = {"evaluations": len(q), "contrast": c, "best_search": float(v.max()), "validated_snr": won, "partitions": text.get("nights", ""),
                              "election_draws_sd": float(np.std(cand[0]["trials"], ddof=1)), "contrast_snr5": 5 * c / won, "edges_px": text["inrad/outrad"]}
        a.plot(i[warm], v[warm], "o", ms=2.5, mfc="none", mew=0.6, color="0.5", label="Random")
        a.plot(i[~warm], v[~warm], ".", ms=3, color="#31688e", label="Guided")
        a.plot(i, np.maximum.accumulate(v), color="black", lw=1.2, label="Best So Far")
        a.axhline(won, color="#d95f02", lw=1.4, ls="--", label="Winner, Validated")
        e = [float(x) * PX for x in text["inrad/outrad"].replace("px", "").split("/")]
        a.set(title=f"{e[0]:.1f}–{e[1]:.1f}″, Contrast {c * 1e4:.3g}" + r"$\times10^{-4}$", ylabel="Injected S/N", xlim=(-3, i.max() + 4), ylim=(-0.2, v.max() * 1.18))
        a.grid(alpha=0.25, lw=0.5)
    ax[-1, 0].set_xlabel("Evaluation")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.savefig(os.path.join(out, "fig_tpe.png"), dpi=300)
    plt.close(fig)
    return num


def fig_filter(table: str, out: str) -> Dict:
    """Draw ``fig_filter.png`` from sweep_filter.py's table.

    Parameters
    ----------
    table : str
        The CSV file. Annuli in which some width is missing are left out.
    out : str
        Output folder.

    Returns
    -------
    num : dict
        By annulus, the median S/N at each width in px.
    """
    import csv
    plt = style()
    score: Dict = {}
    with open(table, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["setting"] == "winner":
                k = (int(r["annulus"]), float(r["r_in_px"]) * PX, float(r["r_out_px"]) * PX)
                score.setdefault(k, {}).setdefault(int(r["filter_px"]), []).append(float(r["score"]))
    full = max(len(v) for v in score.values())
    fig, ax = plt.subplots(figsize=(3.5, 2.9), layout="constrained")
    num = {}
    for (k, a, b), c, m in zip(sorted(q for q in score if len(score[q]) == full), plt.get_cmap("viridis")(np.linspace(0, 0.85, 4)), "osD^"):
        w = np.array(sorted(x for x in score[(k, a, b)] if x > 0))
        v = [np.array(score[(k, a, b)][x]) for x in w]
        ax.errorbar(w, [np.median(x) for x in v], [np.std(x, ddof=1) / np.sqrt(len(x)) for x in v], color=c, marker=m, ms=4, lw=1.2,
                    capsize=2, label=f"{a:.1f}–{b:.1f}″")
        num[f"annulus{k}"] = {int(x): float(np.median(y)) for x, y in score[(k, a, b)].items()}
    ax.axvline(63, color="0.4", lw=1, ls=":", label="Widest Searched")
    ax.set(xlabel="High-Pass Filter Width (px)", ylabel="Injected S/N", ylim=(0, None))
    ax.grid(alpha=0.25, lw=0.5)
    fig.legend(loc="outside lower center", ncols=3)
    fig.savefig(os.path.join(out, "fig_filter.png"), dpi=300)
    plt.close(fig)
    return num


def main(argv: List[str]) -> int:
    """Run the command.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root")
    ap.add_argument("--out")
    ap.add_argument("--only", nargs="+", choices=("calibration", "unstable", "sequence", "psf", "strip", "contrast", "tpe", "filter", "noise", "history"))
    ap.add_argument("--reduction", default="Merak_UT20261225_v4")
    ap.add_argument("--star-quality")
    ap.add_argument("--tpe-run")
    ap.add_argument("--filter-sweep")
    a = ap.parse_args(argv)
    red = os.path.join(a.root, "reduction", a.reduction)
    out = a.out or os.path.join(red, "figures")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "numbers.json")
    num = {}
    if os.path.exists(path):
        with open(path) as fh:
            num = json.load(fh)
    todo = {"calibration": lambda: fig_calibration(a.root, red, out), "unstable": lambda: fig_unstable(red, out),
            "sequence": lambda: fig_sequence(red, out), "psf": lambda: fig_psf(red, out),
            "contrast": lambda: contrast(red, out)}
    wide = os.path.join(a.root, "reduction", "Merak_UT20261225_wide")
    todo["strip"] = lambda: fig_strip(wide, out)
    todo["history"] = lambda: fig_history([("200 px Cuts", os.path.join(a.root, "reduction", "Merak_UT20261225")),
                                           ("Wide Cuts", sorted(glob.glob(os.path.join(wide, "prev_*")))[-1]),
                                           ("Strip Masked", wide), ("Final", red)], out)
    if a.star_quality:
        todo["noise"] = lambda: fig_noise(red, a.star_quality, out)
    if a.tpe_run:
        todo["tpe"] = lambda: fig_tpe(a.tpe_run, out)
    if a.filter_sweep:
        todo["filter"] = lambda: fig_filter(a.filter_sweep, out)
    for name in a.only or [k for k in todo if k not in ("tpe", "filter")]:
        r = todo[name]()
        if r:
            num[name] = r
        print(name, "done", flush=True)
        with open(path, "w") as fh:
            json.dump(num, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
