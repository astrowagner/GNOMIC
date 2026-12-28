#!/usr/bin/env python3
"""Check ``nod_loss_tradeoff.py`` on synthetic runs whose noise is known.

Usage: python3 check_nod_loss.py

Four runs of 2000 images of 0.4 s (3000 pixels, two frames per image): white noise; white noise and a linear drift of each
pixel; white noise and a random walk of each pixel; white noise and a pattern that is smooth over each tile and drifts.
Prints PASS or FAIL per check; exits with 1 if one fails.
"""
import os
import sys
from statistics import NormalDist

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import nod_loss_tradeoff as nl  # noqa: E402

rng = np.random.default_rng(3)
N, P, DT, ONE = 2000, 3000, 0.4, 7.0
bad = 0


def check(what: str, got: float, want: float, tol: float) -> None:
    """Print whether ``got`` lies within the fraction ``tol`` of ``want``, and count failures."""
    global bad
    ok = abs(got / want - 1) <= tol
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {what}: {got:.3f} for {want:.3f}", flush=True)


def run(v: np.ndarray, **more) -> dict:
    """Make a run of ``gap_noise`` from the images ``v`` (shape (N, P))."""
    return dict(v=v, t=(np.arange(N) + 0.5) * DT, dt=DT, frames=2, frame_s=DT / 2, cs=nl.running_sum(v), **more)


white = rng.normal(0, ONE / np.sqrt(2), (N, P))
t = (np.arange(N) + 0.5)[:, None] * DT
ideal = lambda T: ONE * np.sqrt(DT / 2 / T)
for both in (False, True):
    for T, L in ((20, 0), (60, 38), (180, 60)):
        check(f"white noise, T {T} s, L {L} s, both sides {both}", nl.gap_noise(run(white), ONE, T, L, both)[0], 1, 0.03)
slope = 0.004
normal = rng.permutation([NormalDist().inv_cdf((i + 0.5) / P) for i in range(P)])     # exact quantiles, so the spread is known
drift = run(white + slope * normal * t)
for T, L in ((60, 0), (60, 120), (180, 60)):
    check(f"linear drift, one side, T {T} s, L {L} s", nl.gap_noise(drift, ONE, T, L, False)[0], np.sqrt(1 + (slope * (T + L)) ** 2 / 2 / ideal(T) ** 2), 0.04)
    check(f"linear drift, both sides, T {T} s, L {L} s", nl.gap_noise(drift, ONE, T, L, True)[0], 1, 0.03)
step = 0.03
walk = run(white + np.cumsum(rng.normal(0, step, (N, P)), axis=0))
for T, L in ((60, 0), (60, 120), (180, 38)):
    # difference of two block means of a random walk: variance per second times (2 T / 3 + L)
    check(f"random walk, one side, T {T} s, L {L} s", nl.gap_noise(walk, ONE, T, L, False)[0],
          np.sqrt(1 + step ** 2 / DT * (2 * T / 3 + L) / 2 / ideal(T) ** 2), 0.05)
tile = np.arange(P) // 60
flat = nl.nvt.tile_filter(tile)
smooth = run(white + 0.01 * rng.normal(size=P // 60)[tile] * t, flat=flat)
check("smooth drift, filtered", nl.gap_noise(smooth, ONE, 60, 60, False)[0], 1, 0.03)
got = nl.gap_noise(run(white), ONE, 180, 60, False)[1]
check("independent differences, T 180 s, L 60 s, 800 s", got, 2, 0)
check("too short a run gives none", float(nl.gap_noise(run(white), ONE, 300, 240, False) is None), 1, 0)
rows = [dict(method="pair", settled_s=T, lost_s=L, at_clock=r * np.sqrt(1 + L / T)) for T, r in ((60, 1.2), (180, 1.5)) for L in range(0, 301, 10)]
check("crossing", nl.crossing(rows, "pair", 60, 180), (1.5 ** 2 - 1.2 ** 2) / (1.2 ** 2 / 60 - 1.5 ** 2 / 180), 0.01)
sys.exit(bad > 0)
