#!/usr/bin/env python3
"""Check the map of unstable detector areas on synthetic coadds: a wobbling patch is found, little else is, and the cuts
lose exactly the mapped pixels.

Usage
-----
    python3 check_unstable.py

Prints ``ALL OK``; an assertion fails otherwise.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the check."""
    from gnomic_reduce.config import load_settings
    from gnomic_reduce.unstable import add_boxes, build, mask_cuts
    rng = np.random.default_rng(2)
    n, ny, nx = 120, 400, 600
    st = load_settings(None, {"n_stars": 1, "unstable_ratio": 2.5, "unstable_pairs": 100, "unstable_star_r": 60.0, "bg_exclude_y": None, "workers": 2})
    yy, xx = np.mgrid[:ny, :nx]
    patch = np.exp(-((xx - 300) ** 2 + (yy - 100) ** 2) / (2 * 8.0 ** 2))
    t = 45.0 * np.arange(n)
    stars, why = [], []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "coadds.f32")
        mm = np.memmap(path, np.float32, "w+", shape=(n, ny, nx))
        for i in range(n):
            x, y = (150.0, 200.0) if (i // 2) % 2 else (450.0, 200.0)
            mm[i] = (5000 + 3 * i + 0.1 * xx + rng.normal(0, 5, (ny, nx)) + rng.normal(0, 8) * patch
                     + 2000 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 250.0))
            stars.append([(x, y, 100.0, 2000.0, 26.0)])
            why.append(["ok"])
        mm.flush()
        bad = rng.random((ny, nx)) < 0.1
        hot = np.load(build(path, (n, ny, nx), t, stars, why, bad, None, st, tmp, log=lambda s: print(" ", s)))
        assert hot[100, 300] and hot[95:106, 295:306].all()
        away = np.hypot(xx - 300, yy - 100) > 50
        assert hot[away].mean() < 0.002, hot[away].mean()
        # row stripes, a drifting slope and a step between two quadrants are leveled as in the coadds, not mapped as unstable
        sub = os.path.join(tmp, "striped")
        os.mkdir(sub)
        quads = np.where(xx < 380, 0, 1)
        np.save(os.path.join(sub, "quads.npy"), quads)
        for i in range(n):
            mm[i] += rng.normal(0, 3, (ny, 2))[yy, quads] + rng.normal(0, 0.05) * (xx - 300) + rng.normal(0, 10) * quads
        mm.flush()
        st.update(destripe_axes="y", destripe_min_px=50)      # few pixels are left beside the star in this small frame
        striped = np.load(build(path, (n, ny, nx), t, stars, why, bad, None, st, sub, log=lambda s: print(" ", s)))
        assert striped[97:104, 297:304].all() and striped[away].mean() < 0.002, striped[away].mean()
        cube = np.ones((2, 200, 200), np.float32)
        mask_cuts(cube, [(350, 100), (250, 30)], [(450.0, 200.0), (350.0, 130.0)], hot, 20.0)
        assert np.array_equal(np.isnan(cube[1]), hot[30:230, 250:450]) and np.array_equal(np.isnan(cube[0]), hot[100:300, 350:550])
        cube = np.ones((1, 200, 200), np.float32)
        mask_cuts(cube, [(200, 0)], [(300.0, 100.0)], hot, 60.0)
        assert not np.isnan(cube[0][np.hypot(xx[:200, 200:400] - 300, yy[:200, 200:400] - 100) <= 60]).any()
        cube = np.ones((1, 200, 200), np.float32)
        mask_cuts(cube, [(-50, -80)], [(50.0, 20.0)], hot, 0.0)      # hangs over the frame's corner
        assert not np.isnan(cube[0][:80]).any()
        both = np.load(add_boxes(os.path.join(tmp, "unstable.npy"), [[500, 900, 300, 320], [-5, 10, 0, 4]], (n, ny, nx), tmp, log=str))
        want = hot.copy()
        want[300:320, 500:] = want[0:4, 0:10] = True
        assert np.array_equal(both, want)
        assert np.load(add_boxes("", [[1, 3, 2, 4]], (n, ny, nx), tmp, log=str)).sum() == 4
    print("ALL OK")


if __name__ == "__main__":
    main()
