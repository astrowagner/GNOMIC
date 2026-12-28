#!/usr/bin/env python3
"""Split GeoSnap's slow noise into a part that is smooth on the detector and a part that differs from pixel to pixel.

Usage
-----
    python3 noise_by_scale.py [--config FILE.json] [--out DIR]

Uses the samples of ``noise_vs_frames.py`` and ``noise_vs_time.py lowgain`` (which must have run in the same ``--out``).
The sky and the telescope change smoothly over the field; the drift of the darks is separate in each pixel. ``noise_by_scale.csv``
is written to ``--out``: Merak in high gain, HIP 25287 in low gain, and the high-gain darks over Merak's ideal.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_vs_frames as nvf  # noqa: E402
import noise_vs_time as nvt  # noqa: E402


def split(r: Dict, xy: np.ndarray, one: float, frame_s: float, seconds: float, size: int, least: int = 8) -> List[List[float]]:
    """Noise of each pair of neighboring blocks, whole and by scale.

    Parameters
    ----------
    r : dict
        Run: ``v`` (shape (n, npix), ADU), ``dt`` (time per image, s) and ``quad``.
    xy : ndarray of int, shape (npix, 2)
        Detector X, Y.
    one : float
        Ideal noise of one frame, ADU.
    frame_s : float
        Frame period, s.
    seconds : float
        Block length, s.
    size : int
        Side of the square tiles, px. Tiles don't cross quadrants.
    least : int, default 8
        Fewest pixels of a tile for the pixel-scale part.

    Returns
    -------
    rows : list of list of float
        Per pair, over the ideal: the whole noise, the scatter within the tiles after subtracting each tile's median, and the
        scatter of the tile medians among the pixels.
    """
    k = int(round(seconds / r["dt"]))
    if len(r["v"]) < 2 * k:
        return []
    b = np.stack([r["v"][i * k:(i + 1) * k].mean(0, dtype=np.float64) for i in range(len(r["v"]) // k)])
    inv = np.unique(r["quad"].astype(np.int64) * 10 ** 6 + xy[:, 0] // size * 1000 + xy[:, 1] // size, return_inverse=True)[1]
    n = np.bincount(inv)
    order = np.argsort(inv, kind="stable")
    f = np.sqrt(seconds / frame_s) / one
    rows = []
    for w in np.diff(b, axis=0) / np.sqrt(2):
        med = np.array([np.median(q) for q in np.split(w[order], np.cumsum(n)[:-1])])[inv]
        rows.append([float(nvf.robust(q[None])[0] * f) for q in (w, (w - med)[n[inv] >= least], med)])
    return rows


def main(argv: Sequence[str]) -> int:
    """Measure the parts, print them and write the table.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 when done.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", help="JSON file whose entries replace those of noise_vs_time.CONFIG")
    ap.add_argument("--out", help="folder of noise_vs_time.py")
    a = ap.parse_args(argv)
    cfg = dict(nvt.CONFIG)
    if a.config:
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    out = a.out or cfg["out"]
    g = {**nvf.CONFIG, **cfg.get("geosnap_config", {})}
    pix = dict(np.load(os.path.join(cfg["geosnap_samples"], "pixels.npz")))
    keep = nvf.unclipped(g, pix["xy"]) & nvt.outside(cfg, pix["xy"])
    xy, high = pix["xy"][keep], nvt.geosnap_runs(cfg, pix, keep, ("nod", "dark"))
    sx = xy[:, 1] < g["split_y"]
    ideal = lambda r: nvf.model_noise(r["level"], r["quad"], g)
    calib = dict(np.load(cfg["lowgain_calib"])) if cfg.get("lowgain_calib") and os.path.exists(cfg["lowgain_calib"]) else None

    def low_ideal(r: Dict) -> float:
        """Ideal noise of one low-gain frame of run ``r``, ADU: from the calibration, else from neighboring images."""
        if calib is None:
            return nvt.neighbor_noise(r)
        model = {k: {str(q): float(v) for q, v in zip((1, 2, 5, 6), calib[k])} for k in ("gain", "read_noise")}
        level = r["v"].mean(0, dtype=np.float64) - calib["zero"][r["xy"][:, 1], r["xy"][:, 0]]
        ok = np.isfinite(level)
        return nvf.model_noise(level[ok], r["quad"][ok], model)

    sets = [("high_nod", r, xy[sx] if r["v"].shape[1] == sx.sum() else xy[~sx], ideal(r), 0.012) for r in high["nod"] if len(r["v"]) * r["dt"] >= 39]
    sky = ideal(high["nod"][0])
    sets += [("high_dark", r, xy, sky, 0.012) for r in high["dark"]]
    sets += [("low_200", r, r["xy"], low_ideal(r), r["frame_s"]) for r in nvt.read_lowgain(cfg, out, "low_200", 1)]
    table = []
    for size in (64, 128):
        for seconds in (19.8, 60.0, 120.0):
            for kind in ("high_nod", "low_200", "high_dark"):
                q = np.array([p for k, r, c, one, fs in sets if k == kind for p in split(r, c, one, fs, seconds, size)])
                if len(q):
                    m = np.sqrt((q ** 2).mean(0))
                    table.append(dict(kind=kind, tile_px=size, seconds=seconds, pairs=len(q), whole=round(m[0], 3), pixel_scale=round(m[1], 3), smooth=round(m[2], 3)))
                    print({k: str(v) for k, v in table[-1].items()}, flush=True)
    with open(os.path.join(out, "noise_by_scale.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
