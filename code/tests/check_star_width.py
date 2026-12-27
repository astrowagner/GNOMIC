#!/usr/bin/env python3
"""Check that a bad pixel on a star does not hide it, that a lone bad pixel is still no star, and that one missing
aperture does not cost the other.

Usage
-----
    python3 check_star_width.py

Prints ``ALL OK``; an assertion fails otherwise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the check."""
    from gnomic_reduce.config import load_settings
    from gnomic_reduce.stars import NO_IMAGE, aperture_good, find_apertures, find_stars, image_fwhm, nod_positions
    rng = np.random.default_rng(4)
    st = load_settings(None, {"n_stars": 1})
    y, x = np.mgrid[:300, :300]
    lone = 0
    for k in range(20):
        sky = rng.normal(0, 25, (300, 300)).astype(np.float32)
        sky[rng.random(sky.shape) < 0.3] = np.nan
        star = sky + 1800 * np.exp(-((x - 150) ** 2 + (y - 140) ** 2) / (2 * (26 / 2.355) ** 2)).astype(np.float32)
        star[132, 142] = 3300.0
        r = find_stars(star, st)
        assert r and np.hypot(r[0][0] - 150, r[0][1] - 140) < 5, r
        assert abs(image_fwhm(star, 150, 140) - 26) < 3, image_fwhm(star, 150, 140)
        sky[100, 100] = 9000.0
        lone += bool(find_stars(sky, st))
    assert lone == 0, lone
    one = rng.normal(0, 25, (600, 300)).astype(np.float32)
    yy, xx = np.mgrid[:600, :300]
    one += 1800 * np.exp(-((xx - 150) ** 2 + (yy - 450) ** 2) / (2 * (26 / 2.355) ** 2)).astype(np.float32)
    st = load_settings(None, {"n_stars": 2})
    both = find_apertures(one, st, np.ones(one.shape, bool), 300.0)
    assert both[0] == NO_IMAGE and abs(both[1][1] - 450) < 3, both
    assert find_apertures(rng.normal(0, 25, one.shape).astype(np.float32), st, np.ones(one.shape, bool), 300.0) == []
    seq = [[tuple(q) + (26.0,) for q in both]] * 6 + [[(100.0, 100.0, 50.0, 900.0, 26.0), tuple(both[1]) + (26.0,)]] * 6
    seq = [[(q[0] + 0.7 * i % 3, q[1], *q[2:]) if q[2] > 0 else q for q in s] for i, s in enumerate(seq)]
    _, why, _ = aperture_good(seq, st, 300.0)
    assert [w[0] for w in why] == ["missing"] * 6 + ["ok"] * 6 and all(w[1] == "ok" for w in why), why
    seq2 = [list(x) for x in seq]
    seq2[8][1] = (150.0, 450.0, 0.1 * seq[8][1][2], 5.0, 26.0)
    assert aperture_good(seq2, st, 300.0)[1][8] == ["ok", "faint"]
    label, _ = nod_positions(seq, [{"offsets": {}, "t_mid_s": float(i)} for i in range(12)], dict(st, nod_min_coadds=2))
    assert label == [-1] * 6 + [0] * 6, label
    from gnomic_reduce.products import measure_fwhm, star_fwhm
    y, x = np.mgrid[:400, :400] - 200
    med = 40 * np.exp(-(x ** 2 + y ** 2) / (2 * (26 / 2.355) ** 2)) + rng.normal(0, 0.5, x.shape)
    clean = star_fwhm(med, 8.0)
    assert clean == measure_fwhm(med) and abs(clean - 26) < 1.5, clean
    med[65, 63], med[205, 203] = 281.0, 90.0
    med[rng.random(med.shape) < 0.02] = np.nan
    assert measure_fwhm(med) is None or measure_fwhm(med) < 8
    assert abs(star_fwhm(med, 8.0) - 26) < 2, star_fwhm(med, 8.0)
    print("ALL OK")


if __name__ == "__main__":
    main()
