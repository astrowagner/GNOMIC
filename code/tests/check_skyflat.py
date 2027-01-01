#!/usr/bin/env python3
"""Check the sky flat on synthetic coadds taken through clouds: the response is recovered under both stars, the nod difference
loses the flat's pattern, a planet keeps its flux, and the map of unstable areas finds the wobbling patch and not the pattern.

Usage
-----
    python3 check_skyflat.py

Prints ``ALL OK``; an assertion fails otherwise.
"""
import os
import sys
import tempfile

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the check."""
    from gnomic_reduce import skyflat, unstable
    from gnomic_reduce.config import load_settings
    rng = np.random.default_rng(4)
    n, ny, nx = 480, 300, 600
    st = load_settings(None, {"n_stars": 1, "unstable_ratio": 2.5, "unstable_pairs": 100, "unstable_star_r": 60.0, "bg_exclude_y": None,
                              "workers": 2, "sky_flat": True, "sky_flat_pairs": 200})
    yy, xx = np.mgrid[:ny, :nx]
    gain = 1 + ndimage.gaussian_filter(rng.normal(0, 1, (ny, nx)), 6) * 0.05      # blobs of 0.2%
    gain[200:210, 250:330] += 0.02                                               # a scratch
    gain[:, 560:] *= 1.55                                                        # a rim that clips under the clouds
    dark = rng.normal(0, 30, (ny, nx))
    patch = np.exp(-((xx - 300) ** 2 + (yy - 80) ** 2) / (2 * 8.0 ** 2))
    t = 2.0 * np.arange(n)
    sky = 7000 + 1500 * np.sin(t / 37) + np.cumsum(rng.normal(0, 60, n))
    stars, why = [], []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "coadds.f32")
        mm = np.memmap(path, np.float32, "w+", shape=(n, ny, nx))
        for i in range(n):
            x, y = (150.0, 150.0) if (i // 40) % 2 else (450.0, 150.0)
            psf = lambda px, py, f: f * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / 250.0)
            clear = 1 - (sky[i] - 7000) / 20000                                  # clouds dim the star as they brighten the sky
            mm[i] = gain * sky[i] + dark + rng.normal(0, 5, (ny, nx)) + rng.normal(0, 1.5) * patch + psf(x, y, 3000 * clear) + psf(x - 80, y, 30 * clear)
            mm[i] = np.minimum(mm[i], 16383)
            stars.append([(x, y, 100.0, 2000.0, 26.0)])
            why.append(["ok"])
        mm.flush()
        skyflat.build(path, mm.shape, t, stars, why, None, None, st, tmp, log=lambda s: print(" ", s))
        err = np.load(os.path.join(tmp, skyflat.SLOPE)) - gain
        err -= np.median(err)
        assert np.median(np.abs(err[:, 565:])) < 0.003                           # the rim too, from its unclipped values
        rms = [float(np.std(err[np.hypot(xx - x, yy - 150) < 50])) for x in (150, 450)] + [float(np.std(err[:, :560]))]
        print("  error of the response: %.5f and %.5f under the stars, %.5f everywhere; pattern %.5f" % (*rms, np.std(gain[:, :560])))
        assert max(rms) < 0.15 * np.std(gain[:, :560])
        lev = skyflat.open_stack(path, mm.shape, tmp)
        assert np.allclose(lev[7][20:30, 5:9], lev[7, 20:30, 5:9]) and lev[7].dtype == np.float32
        i, j = max(((a, b) for a in range(0, n, 7) for b in range(a + 40, min(a + 60, n)) if stars[a] != stars[b]), key=lambda p: abs(sky[p[0]] - sky[p[1]]))
        sm = lambda d: ndimage.gaussian_filter((d - np.median(d[:, :560]))[:, :555], 7)
        away = (np.hypot(xx - 150, yy - 150) > 130) & (np.hypot(xx - 450, yy - 150) > 130) & (np.hypot(xx - 300, yy - 80) > 45) \
            & (np.hypot(xx - 70, yy - 150) > 100) & (np.hypot(xx - 370, yy - 150) > 100)      # the planets beside each star
        before, after = float(np.std(sm(mm[i] - mm[j])[away[:, :555]])), float(np.std(sm(lev[i] - lev[j])[away[:, :555]]))
        print(f"  nod difference with a level change of {sky[i] - sky[j]:.0f} ADU, smoothed to the PSF: scatter {before:.2f} before, {after:.2f} after")
        assert after < 0.15 * before
        for q in (int(np.argmax(sky)), int(np.argmin(sky))):
            clipped = gain * sky[q] + dark
            got = np.isnan(lev[q])
            assert got[clipped > 14150].all() and not got[clipped < 13850].any()
        # a planet 80 px from the star keeps its flux in the mean of the leveled nod differences
        pl = []
        for a in range(60, n - 60, 10):
            x = stars[a][0][0] - 80
            b = [q for q in range(a - 60, a + 60) if stars[q] != stars[a]]
            d = lev[a] - np.mean([lev[q] for q in b[::8]], axis=0)
            box = np.hypot(xx - x, yy - 150) < 4
            ring = (np.hypot(xx - x, yy - 150) > 28) & (np.hypot(xx - x, yy - 150) < 36)
            pl.append((d[box].mean() - np.median(d[ring])) / (1 - (sky[a] - 7000) / 20000))
        want = 30 * np.mean(np.exp(-(np.hypot(xx - 70, yy - 150)[np.hypot(xx - 70, yy - 150) < 4]) ** 2 / 250.0))
        print(f"  planet: {np.mean(pl):.2f} of {want:.2f} ADU")
        assert abs(np.mean(pl) / want - 1) < 0.05
        # unstable areas: the pattern is no longer mapped, the wobbling patch is
        found = {}
        for name, kw in (("as the coadds are", {"sky_flat": False}), ("leveled, each pair by its scatter", {"unstable_norm": True})):
            hot = np.load(unstable.build(path, mm.shape, t, stars, why, None, None, dict(st, **kw), tmp, log=lambda s: None))
            found[name] = (bool(hot[78:83, 298:303].all()), float(hot[away].mean()))
            print(f"  unstable areas, {name}: patch found {found[name][0]}, {100 * found[name][1]:.1f}% of the rest")
        assert found["leveled, each pair by its scatter"][0] and found["leveled, each pair by its scatter"][1] < 0.01
        # a steady sky: nothing is made, nothing changes
        flat = np.memmap(path, np.float32, "r+", shape=(n, ny, nx))
        for i in range(n):
            flat[i] = 7000 + rng.normal(0, 5, (ny, nx))
        flat.flush()
        skyflat.build(path, mm.shape, t, stars, why, None, None, st, tmp, log=lambda s: print(" ", s))
        assert np.array_equal(skyflat.open_stack(path, mm.shape, tmp)[3], flat[3])
    print("ALL OK")


if __name__ == "__main__":
    main()
