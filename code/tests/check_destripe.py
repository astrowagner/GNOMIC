#!/usr/bin/env python3
"""Check the row and column destriping and the background interpolated in time on made-up frames.

Usage
-----
    python3 check_destripe.py

Raises AssertionError on a failure.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnomic_reduce.background import clipped_mean, destripe, flatten_quadrants, match_quadrants, linear_background, subtract_one  # noqa: E402
from gnomic_reduce.config import load_settings                                  # noqa: E402


def main():
    """Run the checks."""
    rng = np.random.default_rng(1)
    ny, nx = 400, 600
    quads = (np.arange(nx)[None, :] >= 300) * 1 + (np.arange(ny)[:, None] >= 250) * 2
    noise = rng.normal(0, 1, (ny, nx)).astype(np.float32)
    rows = rng.normal(0, 3, (ny, 2))[:, (np.arange(nx) >= 300).astype(int)]
    cols = rng.normal(0, 3, (2, nx))[(np.arange(ny) >= 250).astype(int)]
    none = np.zeros((ny, nx), bool)
    out = destripe((noise + rows + cols).astype(np.float32), none, quads, None, "xy")
    assert np.std(out - noise) < 0.2, np.std(out - noise)
    assert np.std(destripe((noise + rows + cols).astype(np.float32), none, quads) - noise) > 2, "columns alone must leave the rows"
    # the other aperture's half has another level: the medians must not see it
    use = np.zeros((ny, nx), bool)
    use[200:] = True
    im = noise + 0
    im[:200] += 50
    got = destripe(im.copy(), none, quads, use, "xy", 100)
    assert abs(got[200:].mean()) < 0.1 and np.std(got[200:] - noise[200:]) < 0.2, (got[200:].mean(), np.std(got[200:] - noise[200:]))
    assert np.abs(destripe(im.copy(), none, quads)[200:250].mean()) > 20, "without the mask the other half leaks in"
    # a companion next to the star keeps its light
    yy, xx = np.indices((ny, nx))
    comp = 5 * np.exp(-4 * np.log(2) * ((yy - 320) ** 2 + (xx - 450) ** 2) / 27 ** 2)
    kept = destripe((noise + comp).astype(np.float32), none, quads, use, "xy", 100) - destripe(noise.copy(), none, quads, use, "xy", 100)
    d = np.hypot(yy - 320, xx - 450) < 13
    loss = 1 - kept[d].sum() / comp[d].sum()
    print(f"light of a companion lost to the destriping: {100 * loss:.1f}%")
    assert 0 <= loss < 0.25
    # a background that drifts linearly in time is removed by the interpolation and not by the plain median
    st = load_settings(None, {"n_stars": 1, "bg_exclude_y": None, "bg_linear_min": 5})
    t = 1.2 * np.arange(192.0)
    x = np.where((np.arange(192) // 64) % 2 == 0, 150, 450)
    slope = np.linspace(-1, 1, nx)[None, :] * np.ones((ny, 1))
    stack = np.array([100 + 0.05 * tt * slope for tt in t], np.float32)
    stars = [[(float(v), 200.0, 50.0, 100.0, 26.0)] for v in x]
    js = [j for j in range(192) if x[j] != x[70]]
    bg = linear_background(70, js, t, stars, st, stack, {})
    far = np.hypot(yy - 200, xx - 150) > 60
    assert np.nanmax(np.abs((stack[70] - bg))[far]) < 0.02, np.nanmax(np.abs((stack[70] - bg))[far])
    sub, _ = subtract_one(70, js, stars, st, stack, None, quads, None, 0, bg, lit=np.ones((ny, nx), bool))
    assert np.nanmax(np.abs(sub[far])) < 0.05
    # a sloping background: rows alone leave a step at the quadrant boundary, the surface and the match take it out
    tilt = (0.01 * xx + 3e-5 * (xx - 200) * (yy - 300)).astype(np.float32)
    allpx = np.ones((ny, nx), bool)
    only = destripe(noise + rows.astype(np.float32) + tilt, none, quads, allpx, "y")
    full = match_quadrants(destripe(flatten_quadrants(noise + rows.astype(np.float32) + tilt, none, quads, allpx), none, quads, allpx, "y"), none, quads, allpx)
    jump = [abs(np.mean(z[:, 300:340]) - np.mean(z[:, 260:300])) for z in (only, full)]
    print(f"step at the quadrant boundary: rows alone {jump[0]:.2f}, with the surface and the match {jump[1]:.3f}")
    assert jump[0] > 1 and jump[1] < 0.05 and np.std(full - noise) < 0.15, (jump, np.std(full - noise))
    c2 = np.zeros((ny, nx), np.float32) + comp.astype(np.float32)
    k2 = flatten_quadrants(noise + c2, none, quads, allpx) - flatten_quadrants(noise.copy(), none, quads, allpx)
    print(f"light of a companion lost to the surface: {100 * (1 - k2[d].sum() / comp[d].sum()):.1f}%")
    assert 1 - k2[d].sum() / comp[d].sum() < 0.12
    v = rng.normal(0, 1, (33, 20000)).astype(np.float32)
    v[3] += 200
    c, m = clipped_mean(v, 4.0), clipped_mean(v, 0)
    assert np.allclose(m, np.median(v, axis=0), atol=1e-5)
    print(f"scatter of 33 values: clipped mean {c.std() * 33 ** 0.5:.2f}, median {m.std() * 33 ** 0.5:.2f} of the ideal")
    assert c.std() * 33 ** 0.5 < 1.06 and abs(c.mean()) < 0.01
    v[:, :100] = np.nan
    v[:20, 100:200] = np.nan
    w = clipped_mean(v, 4.0)
    assert np.isnan(w[:100]).all() and np.isfinite(w[100:]).all()
    print("ALL OK")


if __name__ == "__main__":
    main()
