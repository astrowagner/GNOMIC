#!/usr/bin/env python3
"""Compare the signal behind the crossed field stops with the lit fields, file by file.

No light should reach the wedge where the field stops of the two apertures overlap. If their signal is
the same in a dark, it is detector offset; if it appears only on sky and grows with the exposure or
the sky level, it is light.

Usage
-----
    python3 check_stop_band.py BADPIX.npy RAW.fits [RAW.fits ...]

``BADPIX.npy`` is a reduction's ``work/bad_frame.npy``. Prints one block per file; writes nothing.
"""
import sys
from typing import Sequence

import numpy as np

from qagpm_products import VORTICES, _picture

REGIONS = (("DX field", 560, 680, 1060, 1280), ("Stop overlap", 1150, 1400, 860, 935), ("Seam in overlap", 1330, 1470, 957, 967),
           ("SX field", 850, 950, 620, 720))        # X and Y ranges, px


def summarize(picture: np.ndarray, bad: np.ndarray) -> None:
    """Print the signal of the good pixels in each region.

    Parameters
    ----------
    picture : ndarray, shape (2048, 2048)
        Mean detector picture, ADU, indexed (Y, X).
    bad : ndarray of bool, shape (2048, 2048)
        Bad pixels.
    """
    yy, xx = np.mgrid[0:2048, 0:2048]
    use = ~bad
    for x, y, _ in VORTICES:
        use &= np.hypot(xx - x, yy - y) > 80
    for name, x0, x1, lo, hi in REGIONS:
        v = picture[use & (xx >= x0) & (xx <= x1) & (yy >= lo) & (yy <= hi)]
        p = np.percentile(v, (5, 50, 95))
        print(f"  {name:15s} 5/50/95%: {p[0]:7.0f} {p[1]:7.0f} {p[2]:7.0f} ADU; above 11000 ADU: {100 * np.mean(v > 11000):.2f}%")


def main(argv: Sequence[str]) -> int:
    """Summarize every file.

    Parameters
    ----------
    argv : sequence of str
        Bad-pixel map and raw files.

    Returns
    -------
    status : int
        0 when done, 2 when arguments are missing.
    """
    if len(argv) < 2:
        print(__doc__)
        return 2
    from astropy.io import fits
    bad = np.load(argv[0]).astype(bool)
    for path in argv[1:]:
        with fits.open(path, memmap=True) as h:
            hd = next(q for q in h if q.header.get("NAXIS", 0) == 3).header
        print(path.rsplit("/", 1)[-1], "EXPTIME", hd.get("EXPTIME"), "FRAMETIM", hd.get("FRAMETIM"))
        summarize(_picture(path), bad)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
