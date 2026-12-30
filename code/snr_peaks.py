#!/usr/bin/env python3
"""List the highest peaks of the combined classical ADI S/N map and measure each in every partition.

Usage
-----
    python3 snr_peaks.py CADI_IMAGES [NUMBER]

``CADI_IMAGES`` is merak_figures.py's ``cadi_images.npz``; ``NUMBER`` is how many peaks to list (default 8). A real companion should
have a similar contrast in all partitions; a detector artifact shows in one or two.

Outputs
-------
Printed: separation and position angle (parity assumed) of each peak and of as many lowest troughs, their aperture S/N in the combined
image with the false-alarm threshold for the apertures at that radius, and contrast with S/N, not corrected for self-subtraction, per partition.
"""
import sys

import numpy as np
from scipy.stats import norm, t as student

import merak_figures as m


def measure(im: np.ndarray, r: float, th: float, cen) -> tuple:
    """Contrast and S/N of one aperture against the others at its radius.

    Parameters
    ----------
    im : ndarray, shape (ny, nx)
        Contrast image, north up.
    r : float
        Separation, px.
    th : float
        Angle from +X, degrees.
    cen : tuple of float
        Star's position (x, y), px.

    Returns
    -------
    value : float
        Mean contrast in the aperture.
    sn : float
        Its S/N with the small-sample factor of Mawet et al. (2014).
    n : int
        Number of other apertures.
    """
    nth = int(2 * np.pi * r / m.FWHM)
    a = th + np.arange(nth) * 360.0 / nth
    v = m.apertures(im, r, cen, a)
    o = v[1:][np.isfinite(v[1:])]
    if not np.isfinite(v[0]) or o.size < 5:
        return np.nan, np.nan, o.size
    return v[0], (v[0] - o.mean()) / (o.std(ddof=1) * np.sqrt(1 + 1 / o.size)), o.size


def main() -> None:
    """Run the command."""
    ims = dict(np.load(sys.argv[1]))
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    im = ims["ALL"]
    cen = (im.shape[1] / 2, im.shape[0] / 2)
    yy, xx = np.indices(im.shape)
    for sign, name in ((1, "peaks"), (-1, "troughs")):
        s = sign * m.snr_map(im, cen)
        s[np.hypot(xx - cen[0], yy - cen[1]) < 50] = np.nan
        print(f"{name}: sep (arcsec), PA (deg), S/N in all, 5-sigma-equivalent threshold, then contrast (1e-4) and S/N per partition")
        for _ in range(count):
            y, x = np.unravel_index(np.nanargmax(s), s.shape)
            r, pa = np.hypot(x - cen[0], y - cen[1]), np.degrees(np.arctan2(-(x - cen[0]), y - cen[1])) % 360
            conv = np.degrees(np.arctan2(y - cen[1], x - cen[0]))
            _, sn, n = measure(im, r, conv, cen)
            thr = student.isf(norm.sf(5), n - 1)
            per = "  ".join("%s %5.2f (%4.1f)" % (p, 1e4 * c, q) for p in m.PARTS for c, q, _ in [measure(ims[p], r, conv, cen)])
            print("%.2f %5.1f  %4.1f / %.1f  %s" % (r * m.PX, pa, sn, thr, per))
            s[np.hypot(xx - x, yy - y) < m.FWHM] = np.nan


if __name__ == "__main__":
    main()
