#!/usr/bin/env python3
"""Check the open-loop test of the star selection on made-up visits to two nod positions.

Usage
-----
    python3 check_open_loop.py

Each of 12 visits has 64 coadds of 1.2 s. The loop is open in the first 2 and the last 8, where the peak falls to 0.65 and the star drifts by
up to 20 px. The peak drops by 30% slowly over the sequence (clouds), and one closed visit lies 6 px away. Raises AssertionError on a failure.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnomic_reduce.config import load_settings           # noqa: E402
from gnomic_reduce.stars import aperture_good, open_loop  # noqa: E402


def main():
    """Build the sequence, run the test and compare with what was planted."""
    st = load_settings(None, {"n_stars": 1})
    rng = np.random.default_rng(3)
    stars, t, planted = [], [], []
    for v in range(12):
        for j in range(64):
            is_open = j < 2 or j >= 56
            x = (300 if v % 2 else 900) + (6 if v == 5 else 0) + rng.normal(0, 0.2)
            peak = (1 - 0.3 * len(t) / 768) * rng.normal(100, 2)
            if is_open:
                x, peak = x + 1.0 * (j - 55 if j > 2 else 12), 0.65 * peak
            stars.append([(x, 500 + rng.normal(0, 0.2), 60.0, peak, 26.0)])
            t.append(1.2 * len(t))
            planted.append(is_open)
    good, why, mains = aperture_good(stars, st, None, t)
    got, planted = np.array([w[0] == "loop" for w in why]), np.array(planted)
    assert len(mains[0]) == 2, mains
    assert got[planted].all(), "open-loop images kept"
    guard = np.zeros(planted.size, bool)
    guard[1:] |= planted[:-1]
    guard[:-1] |= planted[1:]
    false = got & ~planted & ~guard
    assert false.sum() <= 2, f"{false.sum()} closed images flagged"
    assert (got & ~planted & guard).sum() >= 22, "the guard images are kept"
    assert all(w[0] == "ok" for w in aperture_good(stars, st, None)[1]), "without times the test must not run"
    # a pointing that jumps by 13 px between visits gives several main positions for one nod, which must not cost good images
    jump = [[(q[0][0] + (13 if (i // 64) % 4 == 0 else 0),) + tuple(q[0][1:])] for i, q in enumerate(stars)]
    st15 = dict(st, nod_tol=8.0)
    why2, mains2 = aperture_good(jump, st15, None, t)[1:]
    got2 = np.array([w[0] == "loop" for w in why2])
    assert len(mains2[0]) >= 3 and (got2 & ~planted & ~guard).sum() <= 2, (mains2, (got2 & ~planted & ~guard).sum())
    assert open_loop([], [], [], [], st).size == 0 and not open_loop([0.0], [1.0], [1.0], [5.0], st)[0]
    print("ALL OK")


if __name__ == "__main__":
    main()
