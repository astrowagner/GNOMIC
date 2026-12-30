#!/usr/bin/env python3
"""Check that ``stars.refine`` finds a star's true position and peak from wrong first positions, with 30% bad pixels.

Usage
-----
    python3 check_refine.py

Raises AssertionError on a failure.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnomic_reduce.config import load_settings  # noqa: E402
from gnomic_reduce.stars import refine          # noqa: E402


def main():
    """Make a nodding sequence with a sloping, drifting background and compare."""
    rng = np.random.default_rng(5)
    n, ny, nx = 80, 300, 700
    yy, xx = np.indices((ny, nx))
    bad = rng.random((ny, nx)) < 0.3
    fixed = rng.normal(0, 40, (ny, nx)) + 0.5 * xx
    stars, truth, t = [], [], 1.2 * np.arange(n)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.f32")
        mm = np.memmap(path, np.float32, "w+", shape=(n, ny, nx))
        for i in range(n):
            x, y = (170 if (i // 10) % 2 else 530) + rng.uniform(-3, 3), 150 + rng.uniform(-3, 3)
            peak = 125 * (0.6 if i % 10 == 9 else 1)
            mm[i] = 7000 + 0.05 * i + fixed + rng.normal(0, 2.5, (ny, nx)) + peak * np.exp(-4 * np.log(2) * ((xx - x) ** 2 + (yy - y) ** 2) / 27 ** 2)
            mm[i][bad] = rng.uniform(0, 16000, bad.sum())
            truth.append((x, y, peak))
            stars.append([(x + rng.uniform(-9, 9), y + rng.uniform(-9, 9), 60.0, 37.0, 18.0)])
        mm.flush()
        np.save(os.path.join(d, "bad.npy"), bad)
        out = refine(path, (n, ny, nx), os.path.join(d, "bad.npy"), stars, t, load_settings(None, {"n_stars": 1, "workers": 2}))
        del mm
    got, truth = np.array([s[0] for s in out], float), np.array(truth)
    off = np.hypot(got[:, 0] - truth[:, 0], got[:, 1] - truth[:, 1])
    ratio = got[:, 3] / truth[:, 2]
    print(f"position error median {np.median(off):.2f} px, largest {off.max():.2f} px; peak ratio {ratio.mean():.3f} +- {ratio.std():.3f}")
    assert off.max() < 0.7 and ratio.std() < 0.02 and 0.85 < ratio.mean() < 1.0, "off"
    print("ALL OK")


if __name__ == "__main__":
    main()
