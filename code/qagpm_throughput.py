#!/usr/bin/env python3
"""Off-axis throughput of a Q-AGPM mask from files in which the star is stepped onto it.

``extract`` cuts the field around the masks out of the raw files (mean of up to 10 frames each, bad
pixels kept as a mask). ``measure`` then, for every file:

1. fills the bad pixels (reduce_nomic's ``FixPix``) and subtracts a sky model: the mean of star-free
   files plus their first 5 principal components and a plane, fitted away from the star;
2. fits the star's offset from the mask with a model of a charge-2 vortex coronagraph (``vortex_model``)
   to the image's shape, with the mask's own glow as a free term. This is done twice, with the star's
   flux free and with it held at its value off the mask. The centroid is not used: near the mask the
   light left over is displaced outward from the star (Wagner et al., NEAR2 throughput);
3. sums the flux within 1 lambda/D of that offset and divides it by the same sum with the star
   far off the mask, on the same detector quadrant.

The mask's own glow saturates the detector at its center. Pixels where the star-free signal exceeds
``GLOW_LIMIT`` are left out of the fits, and the photometry takes them from the fitted model.

Outside about 1.5 lambda/D the two fits agree. Inside, offset and flux trade off against each other.

Usage
-----
    python3 qagpm_throughput.py extract RAW_FOLDER PATTERN BADPIX.npy OUT.npz [--first N] [--workers N]
    python3 qagpm_throughput.py measure CUTS.npz [CUTS.npz ...] --out TABLE.csv

``BADPIX.npy`` is a reduction's ``work/bad_frame.npy``. The file ranges and positions of the
UT 2026 Dec 19 Procyon sequence (left DX mask) are the constants below. Existing outputs are refused.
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
from scipy import fft, ndimage
from scipy.optimize import minimize

SCALE = 0.01074                          # arcsec per px
# Lyot stop inner and outer diameters, pupil diameters. Inferred, not from a drawing: the first ring of the star at
# 6 lambda/D (2.74% of the core) gives a hole of 0.18, an upper limit since aberrations and the swing arm brighten it.
LYOT = [0.15, 0.95]
# N' band as Procyon's photons fill it: wavelength (um) and weight in 0.3 um steps from 10.15 um. Cold filter curve of
# Defrere et al. (2016, ApJ 824, 66, Fig. 17; table in github.com/ddefrere/nodrs) times a 6550 K blackbody.
BAND = ((10.326, 0.1302), (10.596, 0.1636), (10.897, 0.1484), (11.198, 0.1360),
        (11.498, 0.1228), (11.797, 0.1182), (12.097, 0.1037), (12.376, 0.0771))
WAVELENGTH = sum(w * k for w, k in BAND) / sum(k for _, k in BAND)      # effective wavelength, um
LOD = WAVELENGTH * 1e-6 / 8.4 * 206264.8 / SCALE                        # lambda/D, px, for D = 8.4 m
X0, Y0, NX, NY = 560, 1010, 900, 390     # the cut, detector X and Y
BOX_NX = 470                             # columns of the cut used for the left mask
MASK_GUESS = (790.0, 1185.0)             # the left DX mask's glow
STAR_FREE = ((1966, 1984), (2062, 2090), (2247, 2264))     # files with the star far from the left mask
GLOW = (2248, 2264)
REFERENCE = ((2116, (930.0, 1335.0)), (2117, (930.0, 1335.0)), (2118, (917.0, 1275.0)), (2119, (917.0, 1275.0)))
DWELLS = ((2126, 2137), (2138, 2138), (2139, 2141), (2142, 2146), (2147, 2147), (2148, 2149), (2150, 2152),
          (2153, 2156), (2157, 2161), (2162, 2163), (2207, 2237), (1986, 1986), (1987, 1996))
SAMPLING = 8                             # model pixels per lambda/D
HALF = 72                                # model half size, model pixels
GLOW_LIMIT = 10000.0                     # star-free raw signal above which pixels are not used, ADU


def _cut(args: Tuple[str, str]) -> Tuple[int, str, np.ndarray]:
    """Cut one raw file.

    Parameters
    ----------
    args : tuple of str
        Raw file and bad-pixel map (``.npy``).

    Returns
    -------
    num : int
        File number.
    t : str
        DATE-OBS.
    img : ndarray of int16, shape (NY, NX)
        Twice the mean of up to 10 frames, ADU.
    """
    from astropy.io import fits
    from gnomic_reduce.layout import raw_to_detector
    path, _ = args
    with fits.open(path, memmap=True) as h:
        hd = next(q for q in h if q.header.get("NAXIS", 0) == 3)
        a = hd.section[:min(10, hd.header["NAXIS3"])].astype(np.float32).mean(axis=0)
        t = str(hd.header.get("DATE-OBS"))
    img = np.array(raw_to_detector(a))[Y0:Y0 + NY, X0:X0 + NX]
    return int(path[-10:-5]), t, np.round(2 * img).astype(np.int16)


def extract(raw: str, pattern: str, badpix: str, out: str, first: int, workers: int) -> None:
    """Cut every matching raw file and save the cuts.

    Parameters
    ----------
    raw : str
        Folder of raw files.
    pattern : str
        Glob pattern of their names.
    badpix : str
        Bad-pixel map of the full frame in detector X/Y (``.npy``, True = bad).
    out : str
        Output ``.npz``.
    first : int
        First file number.
    workers : int
        Processes.

    Returns
    -------
    out : file
        ``num``, ``t``, ``d2`` (int16, twice the counts, shape (n, NY, NX)) and ``bad``.
    """
    files = [p for p in sorted(glob.glob(os.path.join(raw, pattern))) if int(p[-10:-5]) >= first]
    with ProcessPoolExecutor(workers) as ex:
        r = list(ex.map(_cut, [(p, badpix) for p in files]))
    np.savez_compressed(out, num=[x[0] for x in r], t=[x[1] for x in r], d2=np.array([x[2] for x in r]),
                        bad=np.load(badpix)[Y0:Y0 + NY, X0:X0 + NX])
    print(f"{len(r)} files -> {out}")


def vortex_model(offsets: Sequence[float], co: float = 0.11, stop_out: float = None, stop_in: float = None,
                 n: int = 1024, band: Sequence[Tuple[float, float]] = BAND) -> Tuple[np.ndarray, np.ndarray]:
    """Images of a star behind an ideal charge-2 vortex and a Lyot stop.

    The vortex is taken to be perfect at every wavelength of the band.

    Parameters
    ----------
    offsets : sequence of float
        Star offsets along +x from the vortex, lambda/D.
    co : float, default 0.11
        Central obscuration of the pupil, in pupil diameters (assumed).
    stop_out, stop_in : float, default ``LYOT``
        Lyot stop's outer and inner diameters, in pupil diameters (assumed, not GNOMIC's drawing).
    n : int, default 1024
        Grid size; the pupil spans n / ``SAMPLING`` pixels at the effective wavelength.
    band : sequence of (float, float), default ``BAND``
        Wavelengths (um) and weights. One pair gives a monochromatic model.

    Returns
    -------
    vortex : ndarray, shape (len(offsets), 2 HALF, 2 HALF)
        Images, in units of the total flux without the vortex, the vortex between the central pixels.
    plain : ndarray, shape (2 HALF, 2 HALF)
        The centered image without the vortex.
    """
    stop_in, stop_out = LYOT[0] if stop_in is None else stop_in, LYOT[1] if stop_out is None else stop_out
    v = np.arange(n) - n / 2
    u, w = np.meshgrid(v, v)
    r = np.hypot(u, w)
    phase = np.exp(2j * np.arctan2(w + 0.5, u + 0.5))
    half_px = np.exp(-1j * np.pi * (u + w) / n)
    mean = sum(a * b for a, b in band) / sum(b for _, b in band)
    k = slice(n // 2 - HALF, n // 2 + HALF)

    def disk(d):
        """Disk of diameter d px with a one-pixel linear edge."""
        return np.clip(d / 2 + 0.5 - r, 0, 1)

    def ft(a, inverse=False):
        """Centered 2-D Fourier transform."""
        f = fft.ifft2 if inverse else fft.fft2
        return fft.fftshift(f(fft.ifftshift(a), workers=-1))

    vortex, plain = np.zeros((len(offsets), 2 * HALF, 2 * HALF)), np.zeros((2 * HALF, 2 * HALF))
    for lam, weight in band:
        d = n / SAMPLING * mean / lam        # a smaller pupil gives the wider image of a longer wavelength
        pupil, stop = disk(d) - disk(co * d), disk(stop_out * d) - disk(stop_in * d)

        def image(offset, mask):
            """Focal intensity of a star at an offset behind a focal mask."""
            e = pupil * np.exp(2j * np.pi * u * offset * SAMPLING / n) * half_px
            return np.abs(ft(ft(ft(e) * mask, inverse=True) * stop)) ** 2

        one = image(0.0, 1.0)
        plain += weight * one[k, k] / one.sum()
        vortex += weight * np.array([image(q, phase)[k, k] for q in offsets]) / one.sum()
    total = sum(b for _, b in band)
    return vortex / total, plain / total


def center(img: np.ndarray, x: np.ndarray, y: np.ndarray, p: Sequence[float], r: float) -> np.ndarray:
    """Iterated centroid of the positive light within a radius.

    Parameters
    ----------
    img : ndarray
        Sky-subtracted image.
    x, y : ndarray
        Pixel coordinates, same shape.
    p : sequence of float
        First guess (x, y), px.
    r : float
        Radius, px.

    Returns
    -------
    p : ndarray, shape (2,)
        Center, px.
    """
    p = np.array(p, float)
    for _ in range(20):
        w = np.where(np.hypot(x - p[0], y - p[1]) < r, np.clip(img, 0, None), 0)
        p = np.array([(w * x).sum(), (w * y).sum()]) / w.sum()
    return p


class MaskSequence:
    """The cuts of one sequence with the sky model, the mask's glow and the vortex model."""

    def __init__(self, paths: Sequence[str]) -> None:
        """Load the cuts and build the sky model.

        Parameters
        ----------
        paths : sequence of str
            Files from ``extract``, in file order.
        """
        from reduce_nomic.idl import FixPix
        z = [np.load(p) for p in paths]
        self.num = np.concatenate([q["num"] for q in z])
        self.bad = z[0]["bad"].astype(bool)
        d2 = np.concatenate([q["d2"] for q in z])
        fp = FixPix((~self.bad).astype(np.uint8))
        cube = []
        for a in d2:
            f = a.astype(np.float32) / 2
            f[self.bad] = np.nan
            cube.append(fp.apply(f))
        self.cube = np.array(cube, np.float32)
        yy, xx = np.mgrid[Y0:Y0 + NY, X0:X0 + NX].astype(np.float32)
        self.xx, self.yy = xx, yy
        self.x, self.y = xx[:, :BOX_NX], yy[:, :BOX_NX]
        self.good = ~self.bad[:, :BOX_NX]
        self.lit = (self.y < 1395) & (self.y > 1030) & (self.x > 640) & (self.x < 1000) & (np.abs(self.x - 1005) > 12)
        s = np.concatenate([self.cube[self.files(*r)] for r in STAR_FREE])[:, :, :BOX_NX]
        self.mean = s.mean(axis=0)
        u, sv, _ = np.linalg.svd((s - self.mean)[:, self.lit], full_matrices=False)
        comp = [np.tensordot(u[:, j] / sv[j], s - self.mean, 1) for j in range(5)]
        self.basis = np.array(comp + [np.ones_like(self.mean), (self.x - 800) / 200, (self.y - 1200) / 200, self.mean])
        glow = self.cube[self.files(*GLOW)].mean(axis=0)[:, :BOX_NX]
        r = np.hypot(self.x - MASK_GUESS[0], self.y - MASK_GUESS[1])
        self.mask = center(glow - np.median(glow[(r > 45) & (r < 65)]), self.x, self.y, MASK_GUESS, 22)
        self.r = np.hypot(self.x - self.mask[0], self.y - self.mask[1])
        self.saturated = (ndimage.gaussian_filter(glow, 1.5) > GLOW_LIMIT) & (self.r < 45)
        self.good &= ~self.saturated
        ring = (self.r > 45) & (self.r < 75)
        a = np.stack([np.ones_like(self.x), self.x - self.mask[0], self.y - self.mask[1]])
        c = np.linalg.lstsq(a[:, ring].T, glow[ring], rcond=None)[0]
        g = np.where(self.r < 45, glow - np.tensordot(c, a, 1), 0)
        self.glow = g / ndimage.gaussian_filter(g, 2).max()
        self.offsets = np.arange(0, 5.01, 0.1)
        self.vortex, self.plain = vortex_model(self.offsets)

    def files(self, lo: int, hi: int) -> np.ndarray:
        """Indices of the files numbered lo to hi.

        Parameters
        ----------
        lo, hi : int
            First and last file number.

        Returns
        -------
        i : ndarray of int
            Indices into ``cube``.
        """
        return np.where((self.num >= lo) & (self.num <= hi))[0]

    def subtract(self, i: int, star: Sequence[float], keep_out: float = 65.0) -> np.ndarray:
        """Subtract the sky model fitted away from the star.

        Parameters
        ----------
        i : int
            File index.
        star : sequence of float
            The star (x, y), px.
        keep_out : float, default 65
            Radius around it left out of the fit, px.

        Returns
        -------
        d : ndarray, shape (NY, BOX_NX)
            Sky-subtracted image, ADU.
        """
        a = self.cube[i][:, :BOX_NX] - self.mean
        m = self.lit & (np.hypot(self.x - star[0], self.y - star[1]) > keep_out)
        c = np.linalg.lstsq(self.basis[:, m].T, a[m], rcond=None)[0]
        return a - np.tensordot(c, self.basis, 1)

    def locate(self, i: int) -> np.ndarray:
        """Find the star near the mask, for a starting point.

        Parameters
        ----------
        i : int
            File index.

        Returns
        -------
        p : ndarray, shape (2,)
            Centroid of the brightest spot within 110 px of the mask, px; the mask when none
            stands out.
        """
        p = self.mask + (5, 20)
        near = self.lit & (self.r < 115)
        for _ in range(4):
            d = self.subtract(i, p)
            s = ndimage.gaussian_filter(d, 5)
            k = int(np.argmax(np.where(near, s, -np.inf)))
            if s.ravel()[k] < 40:
                return self.mask.copy()
            p = center(ndimage.gaussian_filter(d, 2), self.x, self.y, (self.x.ravel()[k], self.y.ravel()[k]), 18)
        return p

    def star(self, dx: float, dy: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Vortex image of a star at an offset from the mask.

        Parameters
        ----------
        dx, dy : float
            Offset, px.
        x, y : ndarray
            Detector coordinates, px.

        Returns
        -------
        img : ndarray
            Model values there, per unit star flux.
        """
        t = min(np.hypot(dx, dy) / LOD / 0.1, len(self.offsets) - 1.001)
        ph = np.arctan2(dy, dx)
        u, v = (x - self.mask[0]) / LOD, (y - self.mask[1]) / LOD
        co = [(-u * np.sin(ph) + v * np.cos(ph)) * SAMPLING + HALF - 0.5, (u * np.cos(ph) + v * np.sin(ph)) * SAMPLING + HALF - 0.5]
        j = int(t)
        return ((1 - t + j) * ndimage.map_coordinates(self.vortex[j], co, order=1)
                + (t - j) * ndimage.map_coordinates(self.vortex[j + 1], co, order=1))

    def fit(self, d: np.ndarray, starts: Sequence[Sequence[float]], flux: float = 0.0) -> Tuple[np.ndarray, float, float]:
        """Fit the star's offset to an image, over good pixels within 95 px of the mask.

        Parameters
        ----------
        d : ndarray, shape (NY, BOX_NX)
            Sky-subtracted image.
        starts : sequence of (dx, dy)
            Starting offsets, px.
        flux : float, default 0
            Star flux to hold fixed, in the units of ``reference``; 0 leaves it free.

        Returns
        -------
        q : ndarray, shape (2,)
            Offset (dx, dy), px.
        a : float
            Star flux.
        g : float
            Glow term's peak, ADU.
        """
        k = np.flatnonzero(self.good & (self.r < 95) & (self.y < 1390))[::2]
        x, y, v, gl = (q.ravel()[k] for q in (self.x, self.y, d, self.glow))

        def solve(q):
            """Linear terms and residual at an offset."""
            s = self.star(q[0], q[1], x, y)
            cols = [gl, np.ones_like(x)] if flux else [s, gl, np.ones_like(x)]
            c = np.linalg.lstsq(np.stack(cols, 1), v - flux * s if flux else v, rcond=None)[0]
            c = np.r_[flux, c] if flux else c
            return c, v - c[0] * s - c[1] * gl - c[2]

        def cost(q):
            """Sum of squared residuals, each capped at 80 ADU."""
            c, r = solve(q)
            return np.sum(np.minimum(np.abs(r), 80) ** 2) if c[0] > 0 else 1e13

        best = min((minimize(cost, p, method="Nelder-Mead",
                             options=dict(xatol=0.03, fatol=1, initial_simplex=[p, np.add(p, (4, 0)), np.add(p, (0, 4))]))
                    for p in starts), key=lambda b: b.fun)
        c, _ = solve(best.x)
        return best.x, float(c[0]), float(c[1])

    def repair(self, d: np.ndarray, q: Sequence[float], a: float, g: float) -> np.ndarray:
        """Remove the glow term and take the saturated pixels from the fitted star.

        Parameters
        ----------
        d : ndarray, shape (NY, BOX_NX)
            Sky-subtracted image.
        q : sequence of float
            Offset (dx, dy), px.
        a, g : float
            Star flux and glow term's peak from ``fit``.

        Returns
        -------
        out : ndarray, shape (NY, BOX_NX)
            Image above the median at 75-105 px from the mask, ADU.
        """
        d = d - g * self.glow
        r = np.hypot(self.x - self.mask[0] - q[0], self.y - self.mask[1] - q[1])
        d = d - np.median(d[self.lit & (self.r > 75) & (self.r < 105) & (r > 60)])
        k = self.saturated
        d[k] = a * self.star(q[0], q[1], self.x[k], self.y[k])
        return d

    def aperture(self, d: np.ndarray, q: Sequence[float], a: float, g: float) -> Tuple[float, float]:
        """Flux within 1 lambda/D of an offset.

        Parameters
        ----------
        d : ndarray, shape (NY, BOX_NX)
            Sky-subtracted image.
        q : sequence of float
            Offset (dx, dy), px.
        a, g : float
            Star flux and glow term's peak from ``fit``.

        Returns
        -------
        f : float
            Sum over the repaired image, ADU.
        m : float
            Fraction of the sum taken from the model.
        """
        d = self.repair(d, q, a, g)
        k = np.hypot(self.x - self.mask[0] - q[0], self.y - self.mask[1] - q[1]) < LOD
        f = float(d[k].sum())
        return f, float(d[k & self.saturated].sum()) / f

    def reference(self, num: int, guess: Sequence[float], x_max: float = 1e9) -> Tuple[float, float]:
        """The star's flux far off the mask.

        Parameters
        ----------
        num : int
            File number.
        guess : sequence of float
            The star (x, y), px.
        x_max : float, optional
            Largest detector X used for the background level, px. By default all of the lit field.

        Returns
        -------
        f : float
            Flux within 1 lambda/D, ADU.
        a : float
            Total flux of the fitted plain image, ADU, the unit of ``fit``'s star flux.
        """
        i = int(self.files(num, num)[0])
        d = self.subtract(i, guess, 75)
        p = center(ndimage.gaussian_filter(d, 2), self.x, self.y, guess, 30)
        d = self.subtract(i, p, 75)
        p = center(ndimage.gaussian_filter(d, 2), self.x, self.y, p, 18)
        r = np.hypot(self.x - p[0], self.y - p[1])
        d = d - np.median(d[self.lit & (r > 75) & (r < 100) & (self.x < x_max)])
        m = self.good & (r < 60) & (self.y < 1385)

        def solve(q):
            """Scale, level and squared residual of a plain image at (x, y) with width q[2]."""
            co = [(self.y[m] - q[1]) / LOD / q[2] * SAMPLING + HALF - 0.5, (self.x[m] - q[0]) / LOD / q[2] * SAMPLING + HALF - 0.5]
            a = np.stack([ndimage.map_coordinates(self.plain, co, order=1) / q[2] ** 2, np.ones(m.sum())], 1)
            c = np.linalg.lstsq(a, d[m], rcond=None)[0]
            return c, float(np.sum((d[m] - a @ c) ** 2))

        b = minimize(lambda q: solve(q)[1], [*p, 1.0], method="Nelder-Mead", options=dict(xatol=0.01, fatol=1))
        return float(d[r < LOD].sum()), float(solve(b.x)[0][0])


def measure(paths: Sequence[str], out: str) -> List[Dict]:
    """Measure every dwell and write the table.

    Parameters
    ----------
    paths : sequence of str
        Files from ``extract``.
    out : str
        Output CSV; must not exist.

    Returns
    -------
    rows : list of dict
        One per dwell: file range, offsets (lambda/D) and throughputs from the free (``shape``) and
        flux-fixed fits, their scatter over the files, and the fitted flux over the reference.
    """
    s = MaskSequence(paths)
    ref = np.array([s.reference(*r) for r in REFERENCE])
    f0, a0 = np.median(ref, axis=0)
    print(f"mask at ({s.mask[0]:.1f}, {s.mask[1]:.1f}); reference flux {f0:.0f} ADU, scatter {100 * ref[:, 0].std() / f0:.1f}%")
    rows = []
    for lo, hi in DWELLS:
        v = []
        for i in s.files(lo, hi):
            p = s.locate(i)
            d = s.subtract(i, p)
            o = p - s.mask
            st = [o, 0.6 * o] if np.hypot(*o) > 8 else [(5, 5), (-6, -8), (5, -8), (-5, 6)]
            q, a, g = s.fit(d, st)
            qf, _, gf = s.fit(d, [q, 0.7 * q, (4, -6), (-4, 6)], a0)
            v.append((np.hypot(*q) / LOD, np.hypot(*qf) / LOD, s.aperture(d, q, a, g)[0] / f0, s.aperture(d, qf, a0, gf)[0] / f0, a / a0))
        m, e = np.mean(v, axis=0).tolist(), np.std(v, axis=0).tolist()
        rows.append(dict(first_file=lo, last_file=hi, n_files=len(v), r_shape_lamD=round(m[0], 3), r_fluxfixed_lamD=round(m[1], 3),
                         T_shape=round(m[2], 3), T_fluxfixed=round(m[3], 3), sd_T_shape=round(e[2], 3), sd_T_fluxfixed=round(e[3], 3),
                         fitted_flux_over_reference=round(m[4], 2)))
        print(rows[-1])
    with open(out, "x", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv: Sequence[str]) -> int:
    """Run ``extract`` or ``measure``.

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
    e = sub.add_parser("extract")
    for name in ("raw", "pattern", "badpix", "out"):
        e.add_argument(name)
    e.add_argument("--first", type=int, default=0)
    e.add_argument("--workers", type=int, default=8)
    m = sub.add_parser("measure")
    m.add_argument("cuts", nargs="+")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    if a.cmd == "extract":
        extract(a.raw, a.pattern, a.badpix, a.out, a.first, a.workers)
    else:
        measure(a.cuts, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
