#!/usr/bin/env python3
"""Compute the gain in S/N of Fizeau imaging over two separate LBT images, in the background limit.

Usage
-----
    python3 fizeau_gain.py

Prints the gain at 11.1 um and averaged over the N' filter.

Notes
-----
With a matched filter, S/N = F sqrt(sum P^2 / b), where P is the PSF with a sum of 1, F the source's photons and b the background per
pixel. Two separate images each have F and b, and their S/N adds in quadrature. In the phased image, one PSF holds 2F on a background of
2b, because the light of both mirrors falls on the same pixels. The noise is taken as white. Nods, phase loops and starlight are left out.
"""
import numpy as np

D, SPACING, OBSTRUCTION = 8.25, 14.417, 0.11
"""float : diameter of each aperture (m), distance between their centers (m) and linear obstruction."""
BAND = (10.22, 12.49)
"""tuple of float : edges of the N' filter, um."""
N, PIXEL = 1024, 1.1e-7
"""int, float : size of the image grid (px) and its pixel (rad)."""


def psf(centers, wave):
    """Return the PSF of round apertures.

    Parameters
    ----------
    centers : sequence of float
        Positions of the apertures' centers along x, m.
    wave : float
        Wavelength, um.

    Returns
    -------
    p : ndarray, shape (N, N)
        PSF with a sum of 1.
    """
    x = (np.arange(N) - N / 2) * wave * 1e-6 / (N * PIXEL)
    r = [np.hypot(x[None] - c, x[:, None]) for c in centers]
    pupil = sum(((q < D / 2) & (q > OBSTRUCTION * D / 2)).astype(float) for q in r)
    p = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil)))) ** 2
    return p / p.sum()


def gain(waves):
    """Return the ratio of the S/N of the phased image to that of two separate ones.

    Parameters
    ----------
    waves : sequence of float
        Wavelengths averaged, um, with equal weights.

    Returns
    -------
    ratio : float
        Gain in S/N at equal exposure time. Its square is the gain in time.
    """
    one = np.mean([psf((0,), w) for w in waves], axis=0)
    two = np.mean([psf((-SPACING / 2, SPACING / 2), w) for w in waves], axis=0)
    return float(2 * np.sqrt((two ** 2).sum() / 2) / np.sqrt(2 * (one ** 2).sum()))


if __name__ == "__main__":
    for name, waves in (("11.1 um", [11.1]), ("N' band", np.linspace(*BAND, 15))):
        g = gain(waves)
        print(f"{name}: S/N {g:.3f} times, time {g * g:.3f} times")
