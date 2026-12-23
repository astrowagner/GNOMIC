"""Check that a cut's masked regions stay NaN through the product stage, and that small holes are filled.

Usage
-----
    python3 code/tests/check_masked_cuts.py

Returns
-------
exit status : int
    0 when a 40 px disk and a field corner stay NaN, 3 small holes in a smooth frame are filled to
    within 2% and reduce_nomic's own function is back in place afterwards; 1 otherwise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reduce_nomic import binning  # noqa: E402

from gnomic_reduce.products import fill_small_holes, small_holes_only  # noqa: E402


def main() -> int:
    """Run the check.

    Returns
    -------
    status : int
        0 when it passes, 1 when it fails.
    """
    yy, xx = np.mgrid[0:300, 0:300]
    truth = 10 + 0.01 * xx + 0.02 * yy
    masked = (np.hypot(xx - 220, yy - 150) < 40) | (xx + yy < 90)
    holes = np.zeros_like(masked)
    for y, x in ((100, 60), (181, 219), (250, 250)):      # the second is near the masked disk
        holes[y:y + 3, x:x + 3] = True
    holes &= ~masked
    f = np.where(masked | holes, np.nan, truth)
    old = binning.replace_interior_nans
    with small_holes_only():
        g = binning.replace_interior_nans(f)
    ok = {"masked regions stay NaN": bool(np.all(np.isnan(g[masked]))),
          "holes filled": bool(np.all(np.abs(g[holes] / truth[holes] - 1) < 0.02)),
          "other pixels unchanged": bool(np.array_equal(g[~(masked | holes)], f[~(masked | holes)])),
          "input unchanged": bool(np.all(np.isnan(f[holes]))),
          "reduce_nomic restored": binning.replace_interior_nans is old,
          "reduce_nomic's own fills the disk (the control)": bool(np.isfinite(old(f)[150, 220])),
          "a clean frame passes": bool(np.array_equal(fill_small_holes(truth), truth))}
    for k, v in ok.items():
        print("ok  " if v else "FAIL", k)
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
