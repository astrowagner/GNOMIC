#!/usr/bin/env python3
"""Blank the poorly covered rim of a KLIP-TPE run's stitched images.

Pixels that few frames reach are noisy in proportion to 1 / sqrt(frames), and with a wide high-pass they also hold
excess structure on the scale of the PSF. This sets them to NaN in copies of the stitched images and leaves the run's
own files as they are.

Usage: mask_low_coverage.py RUN_DIR [--min-coverage 0.2] [--out DIR]
"""
import argparse
import os
import sys

import numpy as np

NAMES = ("klip_stitched", "klip_stitched_inj", "klip_stitched_snr", "klip_stitched_snr_inj", "klip_stitched_noise",
         "klip_stitched_running", "klip_stitched_running_inj", "klip_stitched_running_snr",
         "klip_stitched_running_snr_inj", "klip_stitched_running_noise")


def blank(image, coverage, limit):
    """Set the pixels below a coverage to NaN.

    Parameters
    ----------
    image : ndarray, shape (..., ny, nx)
        Image or stack of images, ny by nx pixels.
    coverage : ndarray, shape (ny, nx)
        Fraction of the frames with data at each pixel, 0 to 1.
    limit : float
        Least coverage to keep.

    Returns
    -------
    blanked : ndarray, shape (..., ny, nx)
        Copy of the image, NaN where the coverage is below ``limit`` or not finite.
    """
    if image.shape[-2:] != coverage.shape:
        raise ValueError(f"image {image.shape} and coverage {coverage.shape} differ in size")
    return np.where(coverage >= limit, image, np.nan).astype(np.float32)


def main(argv=None):
    """Write the blanked copies of one run's stitched images.

    Parameters
    ----------
    argv : list of str or None, default None
        Command-line arguments. None takes them from ``sys.argv``.

    Returns
    -------
    status : int
        0 when at least one image was written, 2 when the run has none or an output exists already.
        Each copy goes to ``DIR/<name>_cov<percent>.fits``.
    """
    from astropy.io import fits
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", help="folder of the KLIP-TPE run")
    p.add_argument("--min-coverage", type=float, default=0.2, help="least fraction of the frames with data (default 0.2)")
    p.add_argument("--out", default=None, help="folder for the copies (default RUN_DIR/masked)")
    a = p.parse_args(argv)
    if not 0 < a.min_coverage <= 1:
        p.error("--min-coverage is above 0 and at most 1")
    cov = np.squeeze(fits.getdata(os.path.join(a.run_dir, "coverage.fits")))
    out = a.out or os.path.join(a.run_dir, "masked")
    todo = [(os.path.join(a.run_dir, n + ".fits"), os.path.join(out, f"{n}_cov{round(100 * a.min_coverage):02d}.fits"))
            for n in NAMES if os.path.isfile(os.path.join(a.run_dir, n + ".fits"))]
    old = [o for _, o in todo if os.path.exists(o)]
    if not todo or old:
        print(f"exists already: {old[0]}" if old else f"{a.run_dir}: no stitched images", file=sys.stderr)
        return 2
    os.makedirs(out, exist_ok=True)
    for src, dst in todo:
        with fits.open(src) as h:
            h[0].data = blank(h[0].data, cov, a.min_coverage)
            h[0].header["MINCOV"] = (a.min_coverage, "least fraction of frames with data")
            h.writeto(dst)
        print(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
