#!/usr/bin/env python3
"""Check lowgain_calib.py on synthetic sky steps with known gain, read noise, zero levels and saturation.

Usage
-----
    python3 check_lowgain_calib.py WORK_DIR

``WORK_DIR`` must not exist. Prints PASS or FAIL per check; the exit status is 0 when all pass.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
RNG = np.random.default_rng(11)
GAIN, READ = {1: 160.0, 2: 170.0, 5: 200.0, 6: 185.0}, {1: 320.0, 2: 330.0, 5: 300.0, 6: 350.0}
N, X0, Y0 = 400, 824, 824                                    # subframe that holds all four quadrants
TOP = 15000.0


def write(path, cube, period, coadd):
    """Write a GNOMIC-like streamed file; ``cube`` (shape (n, N, N)) in ADU, ``period`` in s."""
    from astropy.io import fits
    h = fits.PrimaryHDU(np.round((cube - 8192) / 0.25).astype(np.int16))
    for k, v in (("BSCALE", 0.25), ("BZERO", 8192.0), ("GSUBFRM", True), ("GSUB_X0", X0), ("GSUB_Y0", Y0), ("GSUB_NX", N), ("GSUB_NY", N), ("FRAMETIM", period),
                 ("EXPTIME", period - 0.00014), ("GCOADD", coadd), ("GSTREAM", "0.5.0"), ("GSTRLOST", 0), ("DATE-OBS", "2026-12-27T13:00:00")):
        h.header[k] = v
    h.writeto(path)


def main(work):
    """Make the steps, run the script and compare; ``work`` is a new folder."""
    from astropy.io import fits
    from gnomic_reduce.layout import quadrant_map
    os.makedirs(work)
    q = np.asarray(quadrant_map())[Y0:Y0 + N, X0:X0 + N].astype(int)
    g, r = (np.vectorize(d.get)(q).astype(float) for d in (GAIN, READ))
    zero = RNG.normal(-450, 250, q.shape)
    flat = RNG.normal(1, 0.08, q.shape)
    steps, n = [], 1
    for name, rate, ms in (("in", 45000.0, (200, 150, 100, 50)), ("out", 90000.0, (200, 150, 100, 50, 25))):
        for m in ms:
            light = rate * flat * (m - 0.14) / 1000
            for k in range(3):
                c = np.zeros((12, N, N))
                for _ in range(2):
                    f = np.minimum(zero + light + RNG.standard_normal(c.shape) * np.sqrt(light / g + (r / g) ** 2), TOP)
                    c += np.maximum(f, 0) / 2
                write(f"{work}/f{n + k:05d}.fits", c, m / 1000, 2)
            steps.append(dict(set=name, files=[n, n + 2], use=not (name == "out" and m == 200)))
            n += 3
    fits.writeto(f"{work}/bad.fits", np.zeros((2048, 2048), np.int32))
    np.savez(f"{work}/region.npz", full=np.zeros((2048, 2048), np.uint8))
    with open(f"{work}/steps.json", "w") as fh:
        json.dump(steps, fh)
    os.makedirs(f"{work}/out")
    subprocess.run([sys.executable, os.path.join(HERE, "..", "lowgain_calib.py"), "--data", work + "/f{:05d}.fits", "--steps", f"{work}/steps.json", "--badpix", f"{work}/bad.fits",
                    "--region", f"{work}/region.npz", "--out", f"{work}/out", "--workers", "2"], check=True, stdout=subprocess.DEVNULL)
    z = np.load(f"{work}/out/lowgain_calib.npz")
    with open(f"{work}/out/lowgain_calib.json") as fh:
        info = json.load(fh)
    ok = True

    def check(text, good):
        """Print the result ``good`` of the check ``text``."""
        nonlocal ok
        ok &= bool(good)
        print(("PASS " if good else "FAIL ") + text)

    e = [z["gain"][i] / GAIN[k] - 1 for i, k in enumerate(z["quadrant"])]
    check("gain: off by " + ", ".join(f"{100 * v:+.1f}%" for v in e), max(map(abs, e)) < 0.04)
    e = [z["read_noise"][i] / READ[k] - 1 for i, k in enumerate(z["quadrant"])]
    check("read noise: off by " + ", ".join(f"{100 * v:+.1f}%" for v in e), max(map(abs, e)) < 0.10)
    d = (z["zero"][Y0:Y0 + N, X0:X0 + N] - zero)
    check(f"zero level: off by {np.nanmedian(d):+.1f} ADU, scatter {np.nanstd(d):.1f} ADU", abs(np.nanmedian(d)) < 5 and np.nanstd(d) < 10)
    top = info["saturation"]["1"]["plateau_percentiles_5_50_95"]
    check(f"saturation: {top}, put in at {TOP:.0f}", top is None or abs(top[1] - TOP) < 50)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(os.path.abspath(sys.argv[1])))
