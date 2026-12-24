#!/usr/bin/env python3
"""Check ``fill_patches`` on a field with a bright rim whose true values are known.

Usage
-----
    python3 test_fill_patches.py
"""
import numpy as np

from qagpm_products import LIT, fill_patches


def main() -> None:
    """Plant patches like those of the real picture, fill them and compare with the truth."""
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[470:1450, 470:1520].astype(float)
    r, theta = np.hypot(xx - LIT[0], yy - LIT[1]), np.arctan2(yy - LIT[1], xx - LIT[0])
    truth = 7 + 0.0005 * (xx - 995) + 1.5 * np.exp(-0.5 * ((r - 470) / 10) ** 2)
    truth = np.where(r > 485, truth * np.exp(-((r - 485) / 12) ** 2), truth)
    truth += 5 * np.exp(-0.5 * (np.hypot(xx - 780, yy - 757) / 40) ** 2)
    img = truth + rng.normal(0, 0.1, truth.shape)
    field = (r <= LIT[2]) & (yy <= 1407)
    dead = np.zeros(img.shape, bool)
    for x0, x1, y0, y1 in ((500, 700, 1346, 1410), (1414, 1428, 1165, 1179), (525, 545, 790, 815), (812, 818, 790, 797), (740, 743, 762, 764)):
        dead |= (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    patch = dead & field
    out = fill_patches(np.where(field, np.where(patch, np.nan, img), 0), field & ~patch, r, theta)
    for name, m in (("block across the rim", patch & (yy > 1300)), ("small patches", patch & (yy < 1300))):
        d = out[m] - truth[m]
        print(f"{name}: {m.sum()} px, rms error {d.std():.3f}, largest {np.abs(d).max():.3f} (field 7, rim +1.5, glow +5)")
        assert np.isfinite(d).all() and d.std() < 0.35
    assert np.array_equal(out[field & ~patch], img[field & ~patch]), "good pixels changed"


if __name__ == "__main__":
    main()
