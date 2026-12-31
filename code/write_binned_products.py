#!/usr/bin/env python3
"""Write a reduction's four partitions with pixels binned 5 x 5, for the true and the reversed rotation.

Usage
-----
    python3 write_binned_products.py REDUCTION OUT

Makes ``OUT/true`` and ``OUT/rev``, small copies of the products that ``sweep_run_filter.py`` and ``klip-tpe-gnomic`` read. In ``rev`` the
sign of the angles is reversed, so a real source is smeared out and the residuals combine to a nearly independent image. The files of
REDUCTION are only read. Existing output folders are not overwritten.
"""
import csv
import json
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from gnomic_reduce.kliptpe import bin_pixels

BIN = 5
"""int : side of the blocks, px."""


def main(argv):
    """Write both folders.

    Parameters
    ----------
    argv : list of str
        The reduction's folder and the output folder.

    Returns
    -------
    status : int
        0.
    """
    src, out = argv
    with open(os.path.join(src, "summary.json")) as fh:
        name = json.load(fh)["dataset"]
    folders = {1: os.path.join(out, "true"), -1: os.path.join(out, "rev")}
    for d in folders.values():
        os.makedirs(d)
        shutil.copy(os.path.join(src, "summary.json"), d)
    for side in ("SX", "DX"):
        for k in ("1", "2"):
            with fits.open(os.path.join(src, f"{name}_{side}_cube{k}_align_cen_bin.fits"), memmap=True) as h:
                cen = (float(h[0].header["XCEN"]), float(h[0].header["YCEN"]))
                got = [bin_pixels(np.asarray(f, np.float32), cen, BIN) for f in h[0].data]
            head = fits.Header()
            head["XCEN"], head["YCEN"] = got[0][1]
            psf = bin_pixels(fits.getdata(os.path.join(src, f"{name}_{side}_cube{k}_align_cen_clean_median_PSF.fits")).astype(np.float32), cen, BIN)[0]
            with open(os.path.join(src, f"{name}_{side}_frametags{k}_bin.csv"), newline="") as fh:
                rows = list(csv.DictReader(fh))
            angles = np.array([float(r["angle_deg"]) for r in rows])
            for sign, d in folders.items():
                pre = os.path.join(d, f"{name}_{side}")
                fits.writeto(f"{pre}_cube{k}_align_cen_bin.fits", np.array([g[0] for g in got]), head)
                fits.writeto(f"{pre}_cube{k}_align_cen_clean_median_PSF.fits", psf, head)
                fits.writeto(f"{pre}_angles{k}_bin.fits", sign * angles)
                with open(f"{pre}_frametags{k}_bin.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, rows[0].keys())
                    w.writeheader()
                    w.writerows(dict(r, angle_deg=repr(float(sign * a))) for r, a in zip(rows, angles))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
