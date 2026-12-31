#!/usr/bin/env python3
"""Check make_lowgain_badpix.py on made-up sky and dark files with planted bad pixels, clouds and a field stop that moves.

Usage
-----
    python3 check_lowgain_badpix.py

Prints the shares found; an assertion fails when a planted kind is missed or good pixels are flagged.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    """Run the check."""
    rng = np.random.default_rng(3)
    ny = nx = 400                                                   # subframe over the corner where the four quadrants meet
    yy, xx = np.mgrid[:ny, :nx]
    field = 1.0 * ((xx > 40) & (xx < 360) & (yy > 40)) * (1 - 0.1 * xx / nx)
    resp = rng.normal(1, 0.03, (ny, nx))
    kind = rng.choice(5, (ny, nx), p=[0.86, 0.08, 0.02, 0.02, 0.02])  # good, stuck, weak, strong, noisy
    resp[kind == 2] = 0.4
    resp[kind == 3] = 1.8
    root = tempfile.mkdtemp()
    for d in ("sky", "dark"):
        os.makedirs(f"{root}/{d}")
    for i, (t, base) in enumerate([(0.2, 7500), (0.15, 5800), (0.1, 4200), (0.05, 2600), (0.05, 4000), (0.2, 12500), (0.2, 0), (0.2, 0)]):
        f = np.empty((50, ny, nx), np.float32)
        for k in range(50):
            sky = base * (1 + 0.1 * np.sin(k / 8 + i)) * field                  # clouds
            sky = sky * (1 / (1 + np.exp((xx - (300 if i < 3 else 312)) / 4)) * 0.6 + 0.4)      # soft stop edge, moved by 12 px
            f[k] = np.clip(sky * resp - 500 + rng.normal(0, 1, (ny, nx)) * np.where(kind == 4, 80, 7), 0, 15600)
            f[k][kind == 1] = 15600
        h = fits.Header({"DATE-OBS": "2026-12-31T00:00:00", "EXPTIME": t, "FRAMETIM": t, "GSUB_X0": 824, "GSUB_Y0": 824, "GCOADD": 2})
        fits.PrimaryHDU(np.round(f).astype(np.int16), header=h).writeto(f"{root}/{'dark' if base == 0 else 'sky'}/GNOMIC_UT20261231_{i:05d}.fits")
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "make_lowgain_badpix.py"), "--sky", root + "/sky", "--darks", root + "/dark",
                        "--out", root + "/out", "--tag", "T"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = fits.getdata(root + "/out/gnomic_badpix_T.fits")[824:1224, 824:1224]
    core = (xx > 60) & (xx < 340) & (yy > 60) & (yy < 390)
    share = [float((m[core & (kind == k)] != 0).mean()) for k in range(5)]
    print("flagged share: good %.4f, stuck %.3f, weak %.3f, strong %.3f, noisy %.3f" % tuple(share))
    assert share[0] < 0.005 and min(share[1:]) > 0.98
    print("ALL OK")


if __name__ == "__main__":
    main()
