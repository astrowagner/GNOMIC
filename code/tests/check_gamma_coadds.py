#!/usr/bin/env python3
"""Check that files co-added by gamma reduce to the same coadds, times and frame counts as single frames.

Usage
-----
    python3 check_gamma_coadds.py

Writes the same 100 frames as single images and as 10 co-adds of 10 (16-bit, BSCALE 0.25, BZERO 8192), coadds both
with ``gnomic_reduce.coadd`` and compares them. Prints ``ALL OK``; an assertion fails otherwise.
"""
import json
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the check."""
    from gnomic_reduce import coadd, inventory
    rng = np.random.default_rng(2)
    fr = np.round(rng.normal(6000, 30, (100, 64, 96)))
    root = tempfile.mkdtemp()
    res = {}
    for g in (1, 10):
        d = f"{root}/g{g}"
        os.makedirs(d + "/work")
        q = np.round((fr.reshape(100 // g, g, 64, 96).mean(1) - 8192) * 4).astype(np.int16)
        h = fits.PrimaryHDU(q)
        h.header.update({"BSCALE": 0.25, "BZERO": 8192, "DATE-OBS": "2026-12-25T12:00:00.000", "EXPTIME": 0.01186, "FRAMETIM": 0.012,
                         "GSUB_X0": 300, "GSUB_Y0": 165, "NOD_SX": "A", "NOD_DX": "B", "LSTATUS": "AORunning"})
        if g > 1:
            h.header["GCOADD"] = g
        with open(f"{d}/GNOMIC_UT20261225_00001.fits", "wb") as fh:      # raw cards, so that astropy does not rescale
            hd = fits.Header([("SIMPLE", True), ("BITPIX", 16), ("NAXIS", 3), ("NAXIS1", 96), ("NAXIS2", 64), ("NAXIS3", 100 // g)])
            hd.extend((c for c in h.header.cards if c.keyword not in hd and c.keyword != "EXTEND"), strip=False)
            fh.write(hd.tostring(padding=True).encode())
            b = q.astype(">i2").tobytes()
            fh.write(b + b"\0" * (-len(b) % 2880))
        st = dict(data_root=root, folder=f"g{g}", kind="", target="", ut="20261225", files=None, exclude=[], workers=1, coadd=50,
                  coadd_min_frac=0.5, coadds_per_file=None, sat_adu=11000.0)
        files = inventory.build(st, log=lambda *a: None)
        stack, rows = coadd.run(files, coadd.plan(files, st), st, d + "/work", None, None, log=lambda *a: None)
        res[g] = (np.array(stack), rows)
    a, b = res[1], res[10]
    assert a[0].shape == b[0].shape == (2, 64, 96) and np.abs(a[0] - b[0]).max() < 0.13, np.abs(a[0] - b[0]).max()
    for x, y in zip(a[1], b[1]):
        assert x["n"] == y["n"] == x["n_read"] == y["n_read"] == 50, (x["n"], y["n"], x["n_read"], y["n_read"])
        assert abs(x["t_mid_s"] - y["t_mid_s"]) < 1e-9 and abs(x["exptime_s"] - y["exptime_s"]) < 1e-9 and y["nods"] == ["A", "B"]
    # a run that stopped goes on, and another folder's coadds are taken over, with nothing read again
    quiet = dict(log=lambda *a: None)
    want = np.array(res[1][0])
    d = root + "/g1"
    lines = open(d + "/work/coadd_done.jsonl").read().splitlines(True)
    assert len(lines) == 2
    st = dict(data_root=root, folder="g1", kind="", target="", ut="20261225", files=None, exclude=[], workers=1, coadd=50, coadd_min_frac=0.5,
              coadds_per_file=None, sat_adu=11000.0)
    files = inventory.build(st, **quiet)
    read = coadd._file_task
    with open(d + "/work/state_coadd.json", "w") as fh:
        json.dump(res[1][1], fh, default=str)
    os.makedirs(root + "/new/work")
    os.rename(files[0].path, files[0].path + ".away")                      # reading would now fail
    for work, extra in ((d + "/work", {}), (root + "/new/work", {"coadd_from": [d]})):
        rows = coadd.plan(files, st)
        stack, rows = coadd.run(files, rows, dict(st, **extra), work, None, None, **quiet)
        assert np.array_equal(stack, want) and [r["n_read"] for r in rows] == [50, 50], work
    assert read is coadd._file_task
    assert coadd.reuse(d, coadd.plan(files, st), (2, 64, 96), root + "/new/work/coadds.f32", np.ones((64, 96)), [], **quiet) == {}     # another dark
    print("ALL OK: coadds agree to 1/8 ADU, with the same times, exposures and frame counts")


if __name__ == "__main__":
    main()
