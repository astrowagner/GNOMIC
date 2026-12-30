#!/usr/bin/env python3
"""Draw the check figures of a finished calibration and reduction again from their saved files.

Usage
-----
    python3 redraw_checks.py REDUCTION CALIBRATION TAG OUT

``REDUCTION`` and ``CALIBRATION`` are the folders of reduce-gnomic and make_badpix_mask.py, ``TAG`` the night (``UT20261225``).

Outputs
-------
OUT/check_reduction.png, OUT/check_calibration.png
    As the pipeline draws them. Neither may exist.
"""
import csv
import glob
import json
import os
import shutil
import sys

from astropy.io import fits

from gnomic_reduce.checkfig import check_figure
from make_badpix_mask import figure


def main() -> None:
    """Run the command."""
    red, cal, tag, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    csv.field_size_limit(1 << 30)
    with open(os.path.join(red, "coadds.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r.update({k: float(r[k]) if r[k] not in ("", "None") else float("nan") for k in ("t_mid_s", "angle", "angle_computed")})
    with open(os.path.join(red, "work", "state_background.json")) as fh:
        diag = json.load(fh)["diag"]
    with open(os.path.join(red, "summary.json")) as fh:
        summary = json.load(fh)
    name = summary["dataset"]
    tmp = os.path.join(out, "tmp_products")
    os.makedirs(tmp)
    for f in glob.glob(os.path.join(red, f"{name}_*_cube1_align_cen_median_PSF.fits")):
        shutil.copy(f, tmp)
    path = check_figure(tmp, {"sides": ["SX", "DX"], "dataset": name}, rows, [json.loads(r["stars"]) for r in rows], [int(r["nod"]) for r in rows], diag,
                        os.path.join(red, "work"), summary["sides"])
    os.rename(path, os.path.join(out, "check_reduction.png"))
    dark, noise = (fits.getdata(os.path.join(cal, f"gnomic_{k}_{tag}.fits")).astype(float) for k in ("master_dark", "noise"))
    bits = fits.getdata(os.path.join(cal, f"gnomic_badpix_{tag}.fits")).astype("u2")
    with open(os.path.join(cal, f"badpix_counts_{tag}.csv"), newline="") as fh:
        counts = [{k: v if k == "flag" else float(v or "nan") for k, v in r.items()} for r in csv.DictReader(fh)]
    figure(os.path.join(out, "check_calibration.png"), dark, noise, bits, counts, tag)


if __name__ == "__main__":
    main()
