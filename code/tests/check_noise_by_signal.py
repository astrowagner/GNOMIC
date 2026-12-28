#!/usr/bin/env python3
"""Test noise_by_signal.py on made images whose slow noise shrinks with signal by a known amount.

Usage
-----
    python3 check_noise_by_signal.py DIR      (DIR must not exist; about 0.7 GB)
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1]
os.makedirs(D)
RNG, NY = np.random.default_rng(1), 500
LEVEL = np.clip((np.mgrid[:NY, :NY][1] - 60) / 250.0, 0, 1) * 8000


def files(tag, count, level, white, step):
    """Write files of five images: signal, white noise, a random walk per pixel and a smooth change common to all."""
    walk = np.zeros((NY, NY))
    for k in range(count):
        c = []
        for i in range(5):
            walk = walk + RNG.normal(0, 1, (NY, NY)) * step
            c.append(1000 + level + walk + RNG.normal(0, white, (NY, NY)) + 5 * np.sin(k / 9 + np.mgrid[:NY, :NY][0] / 300))
        h = fits.PrimaryHDU((np.array(c) * 4).round().clip(0, 65535).astype(np.uint16))
        h.writeto(f"{D}/{tag}_{k + 1:05d}.fits")
        with fits.open(f"{D}/{tag}_{k + 1:05d}.fits", mode="update", do_not_scale_image_data=True) as f:
            f[0].header["BSCALE"], f[0].header["BZERO"] = 0.25, 8192.0


def step_at(level):
    """Step of the random walk, ADU per image."""
    return 0.2 - 0.15 * level / 8000


files("sky", 80, LEVEL, 3.0, step_at(LEVEL))
files("dark", 80, 0 * LEVEL, 1.0, 0.2)
files("low", 80, LEVEL, 1.0, 0.05)
fits.writeto(D + "/d.fits", np.full((2048, 2048), 1000, np.float32))
fits.writeto(D + "/b.fits", np.zeros((2048, 2048), np.int32))
np.savez(D + "/m.npz", full=np.zeros((2048, 2048), np.uint8))
cfg = {"sets": {n: {"pattern": f"{D}/{t}_{{:05d}}.fits", "files": [1, 80], "frames": q} for n, t, q in (("high_sky", "sky", 50), ("high_dark", "dark", 50), ("low_sky", "low", 2))},
       "dark": D + "/d.fits", "badpix": [D + "/b.fits"], "region_mask": D + "/m.npz", "blocks": [4, 13, 40]}
with open(D + "/c.json", "w") as fh:
    json.dump(cfg, fh)
subprocess.run([sys.executable, "-B", os.path.join(HERE, "..", "noise_by_signal.py"), "--out", D, "--config", D + "/c.json"], check=True)
ok = True
with open(D + "/noise_by_signal.csv") as fh:
    for r in csv.DictReader(fh):
        K = int(r["frames"]) // cfg["sets"][r["set"]]["frames"]
        lo, hi = (8000 * float(q) for q in r["pixels"].split(" of")[0].split(" to ")) if " to " in r["pixels"] else (0, 9000)
        inside = (LEVEL > lo) & (LEVEL <= hi)                # a group holds pixels of different steps
        s = {"high_sky": np.sqrt(np.mean(step_at(LEVEL[inside]) ** 2)), "high_dark": 0.2, "low_sky": 0.05}[r["set"]]
        want = s * np.sqrt((2 * K ** 2 + 1) / (6 * K))
        q = float(r["slow_adu"]) / want
        good = abs(q - 1) < (0.12 if K >= 60 else 0.6)
        ok &= good
        print("PASS" if good else "FAIL", r["set"], r["pixels"], "level", r["level_adu"], "images", K, f"slow noise over prediction {q:.3f}")
sys.exit(0 if ok else 1)
