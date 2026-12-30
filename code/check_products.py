#!/usr/bin/env python3
"""Check the products of a finished reduction before KLIP-TPE, and measure the noise that its injected contrasts need.

Usage
-----
    python3 check_products.py REDUCTION [--max-noise 1.3] [--pxscale 0.01074] [--snr 8] [--out FOLDER]

For every partition (SX and DX, or ``SX_A`` to ``DX_B`` with ``split_nods``) it prints

- the binned frames, their angles, and the coadds used more than once (must be 0);
- the FWHM that the alignment used, and the width of the median PSF (must agree within about 15%);
- the scatter of the star's center from frame to frame (normally under 0.05 px);
- the noise in rings, from classical ADI with a high-pass, as a contrast to the star.

Then it prints the noise of all partitions averaged, and contrasts at ``--snr`` times that noise for ``--use-contrast`` of
``klip-tpe-gnomic``.

Outputs
-------
products_check.csv
    One row per partition and ring, and the rows of the average (``ALL``).
products_check.png
    PSF and classical ADI image of each partition, and the average.

Both go to ``--out`` (default ``REDUCTION/products_check/``), which must not hold them yet. The reduction is only read. The exit status
is 1 when a check fails.

Notes
-----
Frame differences from the median, minus a normalized Gaussian blur of sigma ``24 px``, are derotated and averaged; pixels with data in
fewer than 40% of the frames are left out. The noise of a ring is the standard deviation of apertures one FWHM wide and one FWHM
apart. Its signal is the star's flux in the same aperture times the share that the high-pass leaves of the PSF. The self-subtraction of
classical ADI is not corrected, so close to the star the real limit is worse. A ring has few apertures: the values are good to 10-20%.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
from astropy.io import fits
from scipy import ndimage

RINGS = (0.5, 1.1, 1.85, 2.55, 3.25, 3.95)
"""tuple of float : ring radii, arcsec: the middles of KLIP-TPE's annuli."""
HP = 24.0


def high_pass(im: np.ndarray) -> np.ndarray:
    """Subtract a blur of sigma ``HP`` pixels, by normalized convolution.

    Parameters
    ----------
    im : ndarray, shape (ny, nx)
        Image, NaN where there is no data.

    Returns
    -------
    out : ndarray, shape (ny, nx)
        The image minus its blur, 0 where there is no data.
    """
    ok = np.isfinite(im)
    a = np.where(ok, im, 0.0)
    w = ndimage.gaussian_filter(ok.astype(float), HP)
    return np.where(ok, a - ndimage.gaussian_filter(a, HP) / np.maximum(w, 0.05), 0.0)


def classical_adi(cube: np.ndarray, angles: np.ndarray, min_share: float = 0.4) -> np.ndarray:
    """Median-subtract, high-pass, derotate and average a cube.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        Aligned, centered frames.
    angles : ndarray, shape (n,)
        Parallactic angles, degrees.
    min_share : float, default 0.4
        Least share of the frames with data in a pixel.

    Returns
    -------
    im : ndarray, shape (ny, nx)
        North up; NaN where too few frames have data.
    """
    med = np.nanmedian(cube, axis=0)
    s, w = np.zeros(med.shape), np.zeros(med.shape)
    for f, a in zip(cube, angles):
        d = f - med
        s += ndimage.rotate(high_pass(d), -a, reshape=False, order=1)
        w += ndimage.rotate(np.isfinite(d).astype(float), -a, reshape=False, order=1)
    return np.where(w > min_share * len(cube), s / np.maximum(w, 1.0), np.nan)


def ring_noise(im: np.ndarray, r_px: float, fwhm: float) -> Tuple[float, int]:
    """Standard deviation of the apertures of one ring.

    Parameters
    ----------
    im : ndarray, shape (2 r, 2 r)
        Image with the star at pixel (r, r).
    r_px : float
        Radius of the ring, pixels.
    fwhm : float
        Diameter and spacing of the apertures, pixels.

    Returns
    -------
    sd : float
        Standard deviation of the aperture sums; NaN with fewer than 6 apertures.
    n : int
        Apertures with data in more than 90% of their pixels.
    """
    c, h = im.shape[0] // 2, int(np.ceil(fwhm / 2)) + 1
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    inside = np.hypot(xx, yy) <= fwhm / 2
    v = []
    for t in np.arange(0, 2 * np.pi, fwhm / r_px):
        y, x = int(round(c + r_px * np.sin(t))), int(round(c + r_px * np.cos(t)))
        if min(y, x) < h or max(y, x) + h >= im.shape[0]:
            continue
        b = im[y - h:y + h + 1, x - h:x + h + 1][inside]
        if np.isfinite(b).mean() > 0.9:
            v.append(np.nanmean(b) * inside.sum())
    return (float(np.std(v)), len(v)) if len(v) > 5 else (float("nan"), len(v))


def psf_numbers(psf: np.ndarray, fwhm: float) -> Tuple[float, float]:
    """Width of the PSF, and its aperture flux after the high-pass.

    Parameters
    ----------
    psf : ndarray, shape (2 r, 2 r)
        Median PSF with the star at pixel (r, r).
    fwhm : float
        Aperture diameter, pixels.

    Returns
    -------
    width : float
        Diameter of a circle with the area above half the peak, within 40 px of the center, pixels.
    flux : float
        Sum over the aperture of the PSF's core (to 2 FWHM) after the high-pass.
    """
    c = psf.shape[0] // 2
    yy, xx = np.indices(psf.shape) - c
    r = np.hypot(xx, yy)
    p = psf - np.nanmedian(psf[(r > 3 * fwhm) & (r < 5 * fwhm)])
    width = 2 * np.sqrt((p[r < 40] > 0.5 * np.nanmedian(p[r < 3])).sum() / np.pi)
    return float(width), float(high_pass(np.where(r < 2 * fwhm, np.nan_to_num(p), 0.0))[r <= fwhm / 2].sum())


def center_scatter(cube: np.ndarray) -> float:
    """Scatter of the star's centroid from frame to frame.

    Parameters
    ----------
    cube : ndarray, shape (n, 2 r, 2 r)
        Centered frames.

    Returns
    -------
    rms : float
        Rms distance from the mean position, pixels, from the part above half the peak within 15 px of the center.
    """
    c = cube.shape[1] // 2
    s = np.nan_to_num(cube[:, c - 15:c + 16, c - 15:c + 16])
    w = np.clip(s - 0.5 * s.max(axis=(1, 2), keepdims=True), 0, None)
    yy, xx = np.mgrid[-15:16, -15:16]
    t = w.sum(axis=(1, 2))
    x, y = (w * xx).sum(axis=(1, 2)) / t, (w * yy).sum(axis=(1, 2)) / t
    return float(np.sqrt(x.var() + y.var()))


def partitions(red: str) -> List[Dict]:
    """List a reduction's partitions with their files.

    Parameters
    ----------
    red : str
        Finished reduction folder.

    Returns
    -------
    parts : list of dict
        ``label``, ``cube``, ``psf``, ``angles`` and ``tags`` (paths) and ``summary`` (its entry in ``summary.json``).
    """
    with open(os.path.join(red, "summary.json")) as fh:
        sides = json.load(fh)["sides"]
    names = os.listdir(red)
    out = []
    for label, summ in sides.items():
        side, cn = label.split("_")[0], 2 if label.endswith("_B") else 1
        end = f"_{side}_cube{cn}_align_cen_bin.fits"
        hit = [n for n in names if n.endswith(end)]
        if len(hit) != 1:
            raise FileNotFoundError(f"{red}: {len(hit)} files *{end}")
        stem = os.path.join(red, hit[0][:-len(f"cube{cn}_align_cen_bin.fits")])
        out.append(dict(label=label, summary=summ, cube=f"{stem}cube{cn}_align_cen_bin.fits", angles=f"{stem}angles{cn}_bin.fits",
                        psf=f"{stem}cube{cn}_align_cen_clean_median_PSF.fits", tags=f"{stem}frametags{cn}_bin.csv"))
    return out


def draw(path: str, panels: Sequence[Tuple[str, np.ndarray, np.ndarray]], pxscale: float) -> None:
    """Draw the PSF and the classical ADI image of every partition.

    Parameters
    ----------
    path : str
        PNG to write.
    panels : sequence of (str, ndarray, ndarray)
        Label, median PSF (None for the average) and image in contrast units.
    pxscale : float
        Arcsec per pixel.

    Returns
    -------
    None
        Writes ``path``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, len(panels), figsize=(3.2 * len(panels) + 0.4, 6.2), layout="constrained", squeeze=False, sharex=True, sharey=True)
    for k, (label, psf, im) in enumerate(panels):
        e = im.shape[0] / 2 * pxscale
        lim = 5 * np.nanmedian(np.abs(im))
        for a, d, title, kw in ((ax[0, k], None if psf is None else np.log10(np.clip(psf / np.nanmax(psf), 1e-4, 1)), "Median PSF (Log)", {}),
                                (ax[1, k], im, "Classical ADI", dict(vmin=-lim, vmax=lim))):
            if d is None:
                a.axis("off")
                continue
            a.imshow(d, origin="lower", cmap="inferno", extent=(-e, e, -e, e), **kw)
            a.set(title=f"{label.replace('_', ' Nod ')}: {title}", xlabel="ΔX (Arcsec)" if d is im else "", ylabel="ΔY (Arcsec)" if k == 0 else "")
    f.savefig(path, dpi=100)
    plt.close(f)


def main(argv=None) -> int:
    """Command line entry point.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; default ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when every check passes, 1 when one fails, 2 when the output exists.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("reduction")
    ap.add_argument("--max-noise", type=float, default=1.3, help="use binned frames with a noise tag under this (default 1.3)")
    ap.add_argument("--pxscale", type=float, default=0.01074, help="arcsec per pixel (default 0.01074)")
    ap.add_argument("--snr", type=float, default=8.0, help="suggested contrasts are this many times the noise (default 8)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.reduction, "products_check")
    table, png = os.path.join(out, "products_check.csv"), os.path.join(out, "products_check.png")
    if os.path.exists(table) or os.path.exists(png):
        print(f"{out} holds a check already; use another --out", file=sys.stderr)
        return 2
    warnings.simplefilter("ignore", RuntimeWarning)
    rows, panels, ims, bad = [], [], [], []
    for p in partitions(a.reduction):
        cube = fits.getdata(p["cube"]).astype(np.float32)
        ang = np.asarray(fits.getdata(p["angles"]), float).ravel()
        psf = fits.getdata(p["psf"]).astype(float)
        with open(p["tags"]) as fh:
            tag = np.array([float(r["noises"]) for r in csv.DictReader(fh)])
        if not len(cube) == len(ang) == len(tag):
            raise ValueError(f"{p['label']}: {len(cube)} frames, {len(ang)} angles, {len(tag)} tags")
        kept = p["summary"].get("kept_coadds", [])
        twice, fwhm = len(kept) - len(set(kept)), float(p["summary"]["fwhm_px"])
        width, _ = psf_numbers(psf, fwhm)
        ap_px = width
        flux = psf_numbers(psf, ap_px)[1]
        use = tag < a.max_noise
        rms = center_scatter(cube[use])
        un = np.degrees(np.unwrap(np.radians(ang)))
        print(f"{p['label']}: {len(cube)} binned frames, {use.sum()} under noise tag {a.max_noise:g}; angles over {un.max() - un.min():.1f} deg; "
              f"FWHM {fwhm:.1f} px, PSF width {width:.1f} px; center scatter {rms:.3f} px; coadds used twice {twice}")
        if twice:
            bad.append(f"{p['label']}: {twice} coadds used twice")
        if abs(fwhm / width - 1) > 0.15:
            bad.append(f"{p['label']}: FWHM {fwhm:.1f} px against a PSF width of {width:.1f} px")
        if rms > 0.1:
            bad.append(f"{p['label']}: the star's center scatters by {rms:.2f} px")
        im = classical_adi(cube[use], ang[use]) / flux
        ims.append(im)
        panels.append((p["label"], psf, im))
        for r in RINGS:
            sd, n = ring_noise(im, r / a.pxscale, ap_px)
            rows.append(dict(partition=p["label"], sep_arcsec=r, noise=sd, apertures=n))
    if len({i.shape for i in ims}) == 1 and len(ims) > 1:
        mean = np.nanmean(ims, axis=0)
        panels.append(("ALL", None, mean))
        for r in RINGS:
            sd, n = ring_noise(mean, r / a.pxscale, ap_px)
            rows.append(dict(partition="ALL", sep_arcsec=r, noise=sd, apertures=n))
    print("noise (apertures) at " + ", ".join(f"{r:g}" for r in RINGS) + " arcsec")
    last = rows[-1]["partition"]
    for lab in dict.fromkeys(r["partition"] for r in rows):
        print(f"  {lab}: " + ", ".join(f"{r['noise']:.1e} ({r['apertures']})" for r in rows if r["partition"] == lab))
    want = [a.snr * r["noise"] for r in rows if r["partition"] == last and np.isfinite(r["noise"])]
    print(f"contrasts at {a.snr:g} times the noise of {last}: --use-contrast " + " ".join(f"{c:.1e}" for c in want))
    os.makedirs(out, exist_ok=True)
    with open(table, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    draw(png, panels, a.pxscale)
    print(f"written: {table}, {png}")
    for b in bad:
        print("CHECK FAILED: " + b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
