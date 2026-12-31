#!/usr/bin/env python3
"""Check the pixel binning of klip-tpe-gnomic: the star's position, the flux and the masked areas.

Usage
-----
    python3 check_pixel_bin.py

Outputs printed lines, and an AssertionError when a check fails.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the checks."""
    from gnomic_reduce.kliptpe import bin_pixels
    yy, xx = np.indices((880, 880))
    for x, y in ((439.91, 439.9), (439.5, 439.5), (441.2, 438.7)):
        z = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) * 2.7726 / 27 ** 2).astype(np.float32)
        for size in (3, 5, 7):
            b, cb = bin_pixels(z, (x, y), size)
            yb, xb = np.indices(b.shape)
            found = (xb * b).sum() / b.sum(), (yb * b).sum() / b.sum()
            assert np.hypot(found[0] - cb[0], found[1] - cb[1]) < 0.01, (size, found, cb)
            assert abs(b.sum() * size ** 2 / z.sum() - 1) < 1e-3
        print(f"star at {x}, {y}: position and flux kept through 3, 5 and 7 px blocks")
    z[:300] = np.nan
    b, _ = bin_pixels(z, (440, 440), 5)
    assert np.isnan(b[:59]).all() and np.isfinite(b[61:]).all()
    print("all checks passed")


if __name__ == "__main__":
    main()
