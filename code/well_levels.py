#!/usr/bin/env python3
"""Compare how full the wells are, and the ideal noise relative to the signal, in GNOMIC's high and low gain.

Usage: python3 well_levels.py CONFIG

Parameters
----------
CONFIG : str
    JSON file with changes to ``CONFIG`` of ``noise_vs_time.py``.

Returns
-------
printed : table
    Per quadrant: median signal of one frame above the dark (ADU, e-), share of the saturation level, and the photon and read noise
    after 1 s relative to the signal. Pixels, region mask and stars as in the noise curves.

Notes
-----
High gain: nods of Procyon (12 ms, UT Dec 19), dark-subtracted. Low gain: the stare on Merak (200 ms, UT Dec 27), above the zero
level of ``lowgain_calib.py``. Saturation: dark-subtracted plateaus of the cold test in high gain; raw levels from the steps in
exposure time minus the zero level in low gain.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_vs_frames as nvf  # noqa: E402
import noise_vs_time as nvt  # noqa: E402

FULL_HIGH = {"1": 13895.0, "2": 13917.0, "5": 11631.0, "6": 12159.0}     # dark-subtracted, ADU
FULL_LOW = {"1": 15700.0, "2": 15700.0, "5": 13000.0, "6": 13500.0}      # raw, ADU


def main(argv):
    """Print the table; ``argv`` holds the configuration file. Returns 0."""
    with open(argv[0]) as fh:
        cfg = {**nvt.CONFIG, **json.load(fh)}
    g = {**nvf.CONFIG, **cfg.get("geosnap_config", {})}
    pix = dict(np.load(os.path.join(cfg["geosnap_samples"], "pixels.npz")))
    lit = nvf.unclipped(g, pix["xy"])
    keep = nvt.outside(cfg, pix["xy"])[lit]
    with open(os.path.join(cfg["reduction"], "Procyon_UT20261219", "coadds.csv"), newline="") as fh:
        good = np.array([r["status"].find("ok") >= 0 and all(w == "ok" for w in json.loads(r["why"])) for r in csv.DictReader(fh)])
    v = np.load(nvt.found(cfg, cfg["out"], "samples_Procyon_UT20261219.npy"), mmap_mode="r")
    level = np.nanmedian(np.asarray(v[np.flatnonzero(good)[::20]]), axis=0)      # the star covers a pixel in few nods
    rows = [("high", 0.012, level[keep], pix["quad"][lit][keep], g["gain"], g["read_noise"], FULL_HIGH, None)]
    whole = nvt.read_lowgain({**cfg, "lowgain": {"low_200": {"files": [[328, 526]]}}}, cfg["out"], "low_200", 1)[0]
    cal = dict(np.load(cfg["lowgain_calib"]))
    x, y = whole["xy"].T
    zero = cal["zero"][y, x]
    model = [{str(q): float(u) for q, u in zip((1, 2, 5, 6), cal[k])} for k in ("gain", "read_noise")]
    rows.append(("low", whole["frame_s"], whole["v"].mean(0, dtype=np.float64) - zero, whole["quad"], *model, FULL_LOW, zero))
    print("gain quadrant pixels  signal[ADU] signal[ke-] full[ke-] share[%] rate[Me-/s] read/photon noise after 1 s[1e-4 of signal]")
    for name, frame, s, quad, gain, read, full, z in rows:
        for q in ("1", "2", "5", "6"):
            k = (quad.astype(int).astype(str) == q) & np.isfinite(s)
            if not k.any():
                continue
            m, e, r = float(np.median(s[k])), float(gain[q]), float(read[q])
            top = full[q] - (float(np.nanmedian(z[k])) if z is not None else 0.0)
            noise = np.sqrt(m * e + r ** 2)
            print(f"{name:4s} Q{q} {k.sum():6d} {m:10.0f} {m * e / 1e3:10.1f} {top * e / 1e3:9.0f} {100 * m / top:7.0f} {m * e / frame / 1e6:10.2f}"
                  f" {r / np.sqrt(m * e):8.2f} {1e4 * noise / (m * e) * np.sqrt(frame):8.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
