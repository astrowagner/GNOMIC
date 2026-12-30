#!/usr/bin/env python3
"""Try to refute a peak in a reduction's classical ADI image: split the data, reverse the rotation, vary the filter, compare the shape.

Usage
-----
    python3 test_candidate.py REDUCTION SEP_ARCSEC PA_DEG OUT_PNG [OTHER_REDUCTION ...]

``PA_DEG`` is the position angle, north through east with the parity assumed, as ``snr_peaks.py`` prints it.

Outputs
-------
Printed: contrast (not corrected for self-subtraction) and S/N at the position for each partition, aperture, nod, third of the night, odd
and even frames, and filter width; the highest and lowest S/N of images made with reversed or shuffled angles, in which no real source can
stay sharp; position and width of the peak in each partition and of a companion injected at the same radius.
OUT_PNG
    Cutouts of the position: all data, each partition, two halves of the night, and the injected companion.
"""
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

import merak_figures as m
from snr_peaks import measure


def combine(red: Dict, pick, sign: float = 1.0, shuffle: int = -1, width: int = 61, extra: Sequence = ()) -> np.ndarray:
    """Average chosen frames of all partitions to one classical ADI contrast image.

    Parameters
    ----------
    red : dict
        Partition to its cube, angles, PSF template, peak and center.
    pick : callable
        Takes a partition's name and angles, and returns the frames to use as a boolean array.
    sign : float, default 1.0
        Factor on the angles; -1 reverses the rotation.
    shuffle : int, default -1
        Seed with which the angles are shuffled; -1 = not.
    width : int, default 61
        Width of the high-pass filter, px.
    extra : sequence of (float, float, float), optional
        Companions to inject: radius (px), angle from +X (deg), contrast.

    Returns
    -------
    im : ndarray, shape (ny, nx)
        Contrast.
    """
    s, w, n = 0, 0, 0
    old = m.box_high_pass.__defaults__
    m.box_high_pass.__defaults__ = (width,)
    try:
        for p, q in red.items():
            g = pick(p, q["ang"])
            if g.sum() < 6:
                continue
            a = sign * q["ang"][g]
            if shuffle >= 0:
                a = np.random.default_rng(shuffle).permutation(a)
            c = q["cube"][g]
            if extra:
                c = m.add_companions(c, a, q["t"], q["cen"], list(extra))
            x, y = m.adi(c, a, q["cen"], 0)
            s, w, n = s + x / q["peak"], w + y, n + int(g.sum())
    finally:
        m.box_high_pass.__defaults__ = old
    return m.ratio(s, w, n)


def shape(im: np.ndarray, x: float, y: float) -> Tuple[float, float, float, float]:
    """Fit a round Gaussian and a constant to a peak.

    Parameters
    ----------
    im : ndarray, shape (ny, nx)
        Contrast image.
    x, y : float
        Starting position, px.

    Returns
    -------
    fit : tuple of float
        Offset in X and Y from the start (px), FWHM (px) and amplitude (contrast).
    """
    from scipy.optimize import least_squares
    yy, xx = np.indices(im.shape)
    b = (np.hypot(xx - x, yy - y) < 24) & np.isfinite(im)
    u, v, z = xx[b] - x, yy[b] - y, 1e4 * im[b]
    f = least_squares(lambda q: q[3] * np.exp(-((u - q[0]) ** 2 + (v - q[1]) ** 2) * 2.7726 / q[2] ** 2) + q[4] - z, (0, 0, 26, 3, 0),
                      bounds=((-15, -15, 8, 0, -9), (15, 15, 60, 30, 9)))
    return f.x[0], f.x[1], f.x[2], f.x[3] * 1e-4


def read(folder: str) -> Dict:
    """Read the partitions' frames with noise tags under 1.3 and their templates."""
    red = {}
    for p in m.PARTS:
        cube, ang, psf, noise, cen = m.load(folder, p)
        g = noise < 1.3
        t = m.template(psf, cen)
        red[p] = dict(cube=cube[g], ang=ang[g], t=t, cen=cen, peak=float(np.nanmean(m.apertures(t, 0.001, cen, [0.0]))))
    return red


def main() -> None:
    """Run the command."""
    folder, sep, pa, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    r, th = sep / m.PX, (pa + 90.0) % 360
    red = read(folder)
    cen = red["SX_A"]["cen"]
    x, y = cen[0] + r * np.cos(np.radians(th)), cen[1] + r * np.sin(np.radians(th))
    tell = lambda name, im: print("%-26s contrast %6.2f e-4  S/N %5.1f  (%d apertures)" % ((name,) + tuple(  # noqa: E731
        f * v for f, v in zip((1e4, 1, 1), measure(im, r, th, cen)))), flush=True)
    whole = lambda p, a: np.ones(a.size, bool)                                                               # noqa: E731
    ims: List = [("All", combine(red, whole))]
    tell("all", ims[0][1])
    for p in m.PARTS:
        ims.append((m.NAMES[p], combine({p: red[p]}, whole)))
        tell(p, ims[-1][1])
    for name, keys in (("SX", ("SX_A", "SX_B")), ("DX", ("DX_A", "DX_B")), ("nods A", ("SX_A", "DX_A")), ("nods B", ("SX_B", "DX_B"))):
        tell(name, combine({k: red[k] for k in keys}, whole))
    for k in range(2):
        im = combine(red, lambda p, a: np.arange(a.size) * 2 // a.size == k)
        ims.append((("First Half", "Second Half")[k], im))
        tell(("first", "second")[k] + " half of the night", im)
        tell(("even", "odd")[k] + " frames", combine(red, lambda p, a: np.arange(a.size) % 2 == k))
    for width in (31, 45, 81, 101):
        tell(f"filter {width} px", combine(red, whole, width=width))
    yy, xx = np.indices(ims[0][1].shape)
    far = np.hypot(xx - cen[0], yy - cen[1]) > 60
    for name, kw in [("true angles", {}), ("reversed rotation", dict(sign=-1.0))] + [(f"shuffled angles {k}", dict(shuffle=k)) for k in range(4)]:
        s = m.snr_map(combine(red, whole, **kw), cen)[far]
        print("%-26s highest and lowest S/N of the map %.1f %.1f" % (name, np.nanmax(s), np.nanmin(s)), flush=True)
    c0 = 1.5 * measure(ims[0][1], r, th, cen)[0]
    for d in (60.0, 180.0):
        im = combine(red, whole, extra=[(r, th + d, c0)]) - ims[0][1]
        xi, yi = cen[0] + r * np.cos(np.radians(th + d)), cen[1] + r * np.sin(np.radians(th + d))
        if np.isfinite(im[int(yi) - 20:int(yi) + 20, int(xi) - 20:int(xi) + 20]).mean() > 0.95:
            break
    print("injected %.2f e-4 at angle +%d: recovered %.2f e-4; shape (dx, dy, FWHM px, amplitude)" % (1e4 * c0, d, 1e4 * m.apertures(im, r, cen, [th + d])[0]),
          np.round(shape(im, xi, yi), 5))
    for name, z in ims:
        if np.isfinite(z[int(y) - 20:int(y) + 20, int(x) - 20:int(x) + 20]).mean() > 0.9:
            print("%-26s shape (dx, dy, FWHM px, amplitude)" % name, np.round(shape(z, x, y), 5))
    ims.append(("Injected, No Noise", np.roll(im, (int(round(y - yi)), int(round(x - xi))), (0, 1))))
    for other in sys.argv[5:]:
        o = read(other)
        tell(other.rstrip("/").split("/")[-1][-22:], combine(o, whole))
    plt = m.style()
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 4.1), layout="constrained", sharex=True, sharey=True)
    b = 90
    for a, (name, z) in zip(ax.flat, ims):
        k = m.smooth(z)[int(y) - b:int(y) + b, int(x) - b:int(x) + b]
        h = a.imshow(1e3 * k, vmin=-0.3, vmax=0.3, cmap="inferno", extent=(-b * m.PX, b * m.PX, -b * m.PX, b * m.PX))
        a.add_patch(plt.Circle((0, 0), 27 * m.PX, fill=False, ec="cyan", lw=0.8))
        a.set_title(name)
    fig.supxlabel("Offset (Arcsec)", fontsize=9)
    fig.supylabel("Offset (Arcsec)", fontsize=9)
    fig.colorbar(h, ax=ax, label="Contrast (10$^{-3}$)", shrink=0.8)
    fig.savefig(out, dpi=250)
    print("DONE")


if __name__ == "__main__":
    main()
