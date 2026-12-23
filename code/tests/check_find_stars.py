"""Check that the star finder passes over hot pixels and the crossed field stops.

A noise image holds one star per aperture (Gaussian, FWHM 27 px, peak 290 ADU), a brighter hot
pixel in the upper aperture and a brighter diagonal streak on the crossed field stops (rows
740-920), as in the Eps Eri data of UT 2026 Dec 19.

Usage
-----
    python3 code/tests/check_find_stars.py

Returns
-------
exit status : int
    0 when both stars are found within 1 px, and when the same image without the two rules
    (``star_fwhm_min`` 0, ``bg_exclude_y`` None) gives the wrong positions, as before them.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnomic_reduce.config import GNOMIC_DEFAULTS  # noqa: E402
from gnomic_reduce.stars import allowed_region, find_apertures  # noqa: E402

SX, DX = (1245.3, 565.6), (1251.0, 1165.2)


def main() -> int:
    """Run the check.

    Returns
    -------
    status : int
        0 when it passes, 1 when it fails.
    """
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:2048, 0:2048]
    img = rng.normal(0, 4, (2048, 2048))
    for x, y in (SX, DX):
        img += 290 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (27 / 2.3548) ** 2))
    img[1173, 1419] += 40000
    img += 900 * np.exp(-((yy - 760 - 0.15 * (xx - 400)) ** 2) / (2 * 6.0 ** 2)) * ((xx > 400) & (xx < 1400))
    img = img.astype(np.float32)
    lit = np.where((xx - 1050) ** 2 + (yy - 870) ** 2 < 750 ** 2, 1000.0, 0.0).astype(np.float32)
    ok = True
    for st, want in ((dict(GNOMIC_DEFAULTS, n_stars=2), True),
                     (dict(GNOMIC_DEFAULTS, n_stars=2, star_fwhm_min=0, bg_exclude_y=None), False)):
        f = find_apertures(img, st, allowed_region(lit, st), 995.0)
        err = [float(np.hypot(f[k][0] - p[0], f[k][1] - p[1])) for k, p in enumerate((SX, DX))]
        good = max(err) < 1.0 if want else min(err) > 20.0
        ok &= good
        print(f"{'new rules' if want else 'old rules'}: position errors {err[0]:.2f}, {err[1]:.2f} px: "
              f"{'as expected' if good else 'NOT AS EXPECTED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
