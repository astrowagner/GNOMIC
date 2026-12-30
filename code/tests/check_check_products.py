#!/usr/bin/env python3
"""Check check_products.py on made-up products: white noise comes out as computed, a planted companion lands at its place with its
contrast, and the three faults it looks for are caught.

Usage
-----
    python3 check_check_products.py

Prints ``ALL OK``; an assertion fails otherwise.
"""
import csv
import json
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def make(red: str, rng, jitter: float = 0.0, fwhm_log: float = 26.0, twice: int = 0, companion: float = 0.0) -> None:
    """Write a made-up finished reduction with two partitions.

    Parameters
    ----------
    red : str
        Folder to create.
    rng : numpy.random.Generator
        Random numbers.
    jitter : float, default 0
        Scatter of the star's center in each axis, pixels.
    fwhm_log : float, default 26
        FWHM written to ``summary.json``, pixels.
    twice : int, default 0
        Coadds listed twice.
    companion : float, default 0
        Contrast of a companion 1.85 arcsec from the star, at 0 degrees from +X after derotation.

    Returns
    -------
    None
        Writes the products.
    """
    from scipy import ndimage
    os.makedirs(red)
    n, r, sg = 40, 220, 26 / 2.3548
    yy, xx = np.indices((2 * r, 2 * r)) - r
    g = lambda x, y: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sg ** 2))
    ang = np.linspace(-40, 40, n)
    sides = {}
    for side in ("SX", "DX"):
        cube = np.zeros((n, 2 * r, 2 * r), np.float32)
        for i in range(n):
            f = g(*(jitter * rng.standard_normal(2)))
            if companion:
                sky = companion * g(1.85 / 0.01074, 0)
                f = f + ndimage.rotate(sky, ang[i], reshape=False, order=1)
            cube[i] = f + rng.normal(0, 1e-3, f.shape)
        s = os.path.join(red, f"T_{side}_")
        fits.writeto(s + "cube1_align_cen_bin.fits", cube)
        fits.writeto(s + "angles1_bin.fits", ang)
        fits.writeto(s + "cube1_align_cen_clean_median_PSF.fits", np.median(cube, axis=0))
        with open(s + "frametags1_bin.csv", "w") as fh:
            fh.write("frame,noises\n" + "".join(f"{i},1.0\n" for i in range(n)))
        sides[side] = dict(fwhm_px=fwhm_log, kept_coadds=list(range(400)) + list(range(twice)))
    with open(os.path.join(red, "summary.json"), "w") as fh:
        json.dump(dict(sides=sides), fh)


def main() -> None:
    """Run the check."""
    import check_products as cp
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as t:
        d = os.path.join(t, "good")
        make(d, rng)
        assert cp.main([d]) == 0
        with open(os.path.join(d, "products_check", "products_check.csv")) as fh:
            rows = list(csv.DictReader(fh))
        # white noise: sigma per frame, 40 frames, linear interpolation of the rotation keeps 2/3 of the noise per pixel but not
        # over an aperture; aperture sums scatter by sigma sqrt(N pixels / frames)
        npix = np.pi * 13 ** 2
        sg = 26 / 2.3548
        y, x = np.indices((301, 301)) - 150
        p = np.exp(-(x ** 2 + y ** 2) / (2 * sg ** 2))
        flux = cp.high_pass(np.where(np.hypot(x, y) < 52, p, 0.0))[np.hypot(x, y) <= 13].sum()
        want = 1e-3 * np.sqrt(npix / 40) / flux
        got = [float(r["noise"]) for r in rows if r["partition"] in ("SX", "DX") and float(r["sep_arcsec"]) in (1.1, 1.85)]
        assert 0.6 * want < np.mean(got) < 1.15 * want, (np.mean(got), want)     # the high-pass takes some of the noise away
        both = [float(r["noise"]) for r in rows if r["partition"] == "ALL" and float(r["sep_arcsec"]) in (1.1, 1.85)]
        assert 0.5 < np.mean(both) / np.mean(got) < 0.95, (both, got)
        assert cp.main([d]) == 2                                                 # never writes over a check
        d = os.path.join(t, "comp")
        make(d, rng, companion=2e-3)
        parts = cp.partitions(d)[0]
        cube, ang = fits.getdata(parts["cube"]), fits.getdata(parts["angles"])
        im = cp.classical_adi(cube, ang) / cp.psf_numbers(fits.getdata(parts["psf"]).astype(float), 26.0)[1]
        yy, xx = np.indices(im.shape) - im.shape[0] // 2
        r0 = 1.85 / 0.01074
        fl = lambda a: np.nansum(im[np.hypot(xx - a, yy) <= 13])
        assert 1.4e-3 < fl(r0) < 2.4e-3 and abs(fl(-r0)) < 5e-4, (fl(r0), fl(-r0))
        for k, kw in enumerate((dict(jitter=0.3), dict(fwhm_log=2.0), dict(twice=200))):
            d = os.path.join(t, f"bad{k}")
            make(d, rng, **kw)
            assert cp.main([d]) == 1, kw
    print("ALL OK")


if __name__ == "__main__":
    main()
