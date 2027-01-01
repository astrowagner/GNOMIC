#!/usr/bin/env python3
"""Check star finding over the opposite nods, and the width test for open loops, on a made-up cloudy sequence.

Usage
-----
    python3 check_star_opposite.py

A faint star (peak 30 ADU) nods over a sky of thousands of ADU whose level and pattern change with clouds, which also dim the star by up to
half. In the last 3 of every 40 coadds the image is twice as wide and drifts. 20 coadds hold no star. Raises AssertionError on a failure.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnomic_reduce.config import load_settings                   # noqa: E402
from gnomic_reduce.stars import aperture_good, run_opposite      # noqa: E402


def main():
    """Build the sequence, run the star step and compare with what was planted."""
    rng = np.random.default_rng(5)
    n, ny, nx, guess = 400, 320, 720, [[170, 160], [550, 160]]
    yy, xx = np.mgrid[:ny, :nx]
    fixed = 1 + 0.03 * rng.normal(size=(ny, nx)) + 0.1 * np.sin(xx / 60) * np.cos(yy / 50)
    d = tempfile.mkdtemp()
    mm = np.memmap(d + "/c.f32", np.float32, "w+", shape=(n, ny, nx))
    rows, truth, is_open, none = [], [], np.zeros(n, bool), np.zeros(n, bool)
    none[205:225] = True
    for i in range(n):
        s, j = (i // 40) % 2, i % 40
        cloud = 0.5 * (1 + np.sin(i / 35.0)) ** 2 / 2
        is_open[i] = j >= 37
        x, y = guess[s][0] + 4 + rng.normal(0, 0.3) + (5.0 * (j - 36) if j >= 37 else 0), guess[s][1] - 3 + rng.normal(0, 0.3)
        sig = 11.0 * (2 if is_open[i] else 1)
        sky = 7000 * (1 + 0.6 * cloud) * fixed * (1 + 0.004 * cloud * np.sin((xx + 3 * i) / 200))
        star = 0 if none[i] else 30 * (1 - 0.5 * cloud) * (11 / sig) ** 2 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2 / sig ** 2)
        mm[i] = sky + star + rng.normal(0, 2.3, (ny, nx))
        rows.append({"offsets": {"LOFFSETX": -4.8 if s == 0 else 4.8}, "t_mid_s": 2.0 * i})
        truth.append((x, y))
    mm.flush()
    bad = rng.random((ny, nx)) < 0.3
    np.save(d + "/bad.npy", bad)
    st = load_settings(None, {"n_stars": 1, "sides": ["SX"], "star_guess": guess, "star_method": "opposite", "loop_width_max": 1.17, "workers": 2})
    stars = run_opposite(d + "/c.f32", (n, ny, nx), d + "/bad.npy", rows, st, log=lambda s: None)
    good, why, mains = aperture_good(stars, st, None, [r["t_mid_s"] for r in rows])
    good = np.array([g[0] for g in good])
    closed = ~is_open & ~none
    guard = np.r_[is_open[1:], False]
    err = np.array([np.hypot(stars[i][0][0] - truth[i][0], stars[i][0][1] - truth[i][1]) for i in np.nonzero(closed & good)[0]])
    print(f"closed coadds kept {good[closed & ~guard].mean():.3f}; open kept {good[is_open].mean():.3f}; empty kept {good[none].mean():.3f}; "
          f"position error median {np.median(err):.2f} px; main positions {mains[0]}")
    assert good[closed & ~guard].mean() > 0.95 and good[is_open].mean() < 0.05 and not good[none].any()
    assert np.median(err) < 0.7 and len(mains[0]) == 2
    print("ALL OK")


if __name__ == "__main__":
    main()
