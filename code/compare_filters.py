#!/usr/bin/env python3
"""Compare the spatial filter by tiles with one by a moving window, on the same pixels and blocks.

Usage
-----
    python3 compare_filters.py CONFIG OUT.csv      GNOMIC data
    python3 compare_filters.py --test              synthetic noise

Parameters
----------
CONFIG : str
    JSON file with changes to ``CONFIG`` of ``noise_vs_time.py``.
OUT.csv : str
    Table to write.

Returns
-------
OUT.csv : CSV file
    Per data set (``low``: stare on Merak; ``high``: the longest sequences on Procyon) and filter: ``seconds``, ``ratio`` (noise
    over ideal) and ``independent`` (pairs of blocks).

Notes
-----
Both filters are 0.69 arcsec wide (64 px). ``tile`` subtracts the median of a pixel's fixed tile; ``window`` the median of the sampled
pixels in a square centered on it. Neither crosses quadrants, both count the pixel itself, both need 8 pixels, and both are divided by
what they leave of white noise.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_vs_frames as nvf  # noqa: E402
import noise_vs_time as nvt  # noqa: E402

WIDTH = 0.69                       # arcsec
CHUNK = 2000                       # pixels sorted at once


def window_filter(x, y, quad, width, least=8):
    """Make the function that takes the median of a square around it out of each pixel.

    Parameters
    ----------
    x, y : ndarray of int, shape (npix,)
        Pixel positions.
    quad : ndarray of int, shape (npix,)
        Readout quadrant; the window holds only pixels of the same one.
    width : int
        Side of the window, px.
    least : int, default 8
        Fewest pixels in a window; pixels with fewer are left out.

    Returns
    -------
    flat : callable
        As that of ``noise_vs_time.tile_filter``.
    """
    # quadrants far apart, so that no window reaches another one
    xy = np.stack([np.asarray(x, float) + 1e5 * np.asarray(quad, float), np.asarray(y, float)], 1)
    near = cKDTree(xy).query_ball_point(xy, width / 2, p=np.inf)
    use = [i for i, q in enumerate(near) if len(q) >= least]
    n = np.array([len(near[i]) for i in use])
    index = np.zeros((len(use), n.max()), np.int32)
    there = np.arange(n.max()) < n[:, None]
    index[there] = np.concatenate([near[i] for i in use])
    use = np.array(use)

    def raw(d):
        """Values without the medians of their windows."""
        med = np.empty(len(use))
        for a in range(0, len(use), CHUNK):
            s = slice(a, a + CHUNK)
            q = np.sort(np.where(there[s], d[index[s]], np.inf), axis=1)
            r = np.arange(len(q))
            med[s] = 0.5 * (q[r, (n[s] - 1) // 2] + q[r, n[s] // 2])
        return d[use] - med

    rng = np.random.default_rng(5)
    left = float(np.sqrt(np.mean([nvf.robust(raw(rng.normal(size=len(xy)))[None])[0] ** 2 for _ in range(60)])))
    return lambda d: raw(d) / left


def curves(runs, frame_s, positions, name):
    """Measure one data set with no filter and with both.

    Parameters
    ----------
    runs : list of tuple
        ``(run, one)`` as for ``noise_vs_time.time_curve``; the runs have ``tile``.
    frame_s : float
        Frame period, s.
    positions : list of tuple
        ``(x, y)`` of the pixels of each run.
    name : str
        Name of the data set.

    Returns
    -------
    rows : list of dict
        Rows of the output table.
    """
    out = []
    for kind in ("none", "tile", "window"):
        each = []
        for (r, one), (x, y) in zip(runs, positions):
            r = dict(r)
            if kind == "none":
                r.pop("tile")
            elif kind == "window":
                r["flat"] = window_filter(x, y, r["quad"], int(round(WIDTH / nvt.GEOSNAP_SCALE)))
            span = r["t"][-1] - r["t"][0] + r["dt"]
            own = nvt.combine([(nvt.time_curve(r, one, frame_s, nvt.grid(r["dt"], span / 2)), one)], frame_s)
            each.append((r["name"], r["whole"], own))
        got = nvt.fixed_sets(nvt.run_rows(name, each))
        for q in got["long"] or got["main"]:
            out.append(dict(data=name, filter=kind, seconds=q["seconds"], ratio=round(q["ratio"], 4), independent=q["independent"]))
        print(name, kind, "measured", flush=True)
    return out


def measure(path, out):
    """Compare the filters on the low-gain stare and on Procyon in high gain; ``path``: configuration, ``out``: table to write."""
    with open(path) as fh:
        cfg = {**nvt.CONFIG, **json.load(fh), "tile_arcsec": WIDTH, "lowgain": {"low_200": {"files": [[328, 526]]}}}
    # low gain, as in nod_loss_tradeoff.stare
    whole = nvt.read_lowgain(cfg, cfg["out"], "low_200", 8)[0]
    cal = dict(np.load(cfg["lowgain_calib"]))
    model = {k: {str(q): float(v) for q, v in zip((1, 2, 5, 6), cal[k])} for k in ("gain", "read_noise")}
    x, y = whole["xy"].T
    whole["level"] = whole["v"].mean(0, dtype=np.float64) - cal["zero"][y, x]
    ok = np.isfinite(whole["level"])
    whole = {**whole, "v": whole["v"][:, ok], "px": x[ok], "py": y[ok], **{k: whole[k][ok] for k in ("quad", "level", "upper")}}
    whole.update(nvt.tiles(cfg, whole["px"], whole["py"], whole["quad"], nvt.GEOSNAP_SCALE))
    parts = nvt.apertures(cfg, [whole])
    rows = curves([(r, nvf.model_noise(r["level"], r["quad"], model)) for r in parts], whole["frame_s"], [(r["px"], r["py"]) for r in parts], "low")
    # high gain: positions are carried through read_gapped in place of the quadrants
    g = {**nvf.CONFIG, **cfg.get("geosnap_config", {})}
    pix = dict(np.load(os.path.join(cfg["geosnap_samples"], "pixels.npz")))
    lit = nvf.unclipped(g, pix["xy"])
    xy, quad = pix["xy"][lit], pix["quad"][lit]
    base = dict(xy=xy, use=nvt.outside(cfg, pix["xy"])[lit])
    runs = nvt.read_gapped(cfg, cfg["out"], "Procyon_UT20261219", dict(base, quad=quad))
    where = nvt.read_gapped({**cfg, "tile_arcsec": 0}, cfg["out"], "Procyon_UT20261219", dict(base, quad=np.arange(len(xy))))
    model = {"gain": nvf.CONFIG["gain"], "read_noise": nvf.CONFIG["read_noise"]}
    long = [(r, xy[w["quad"]].T) for r, w in zip(runs, where) if r["t"][-1] - r["t"][0] + r["dt"] >= 2 * 180 * 0.98]
    for r, _ in long:
        r["whole"] = r["name"].replace(" SX ", " ").replace(" DX ", " ")
    rows += curves([(r, nvf.model_noise(r["v"].mean(0, dtype=np.float64), r["quad"], model)) for r, _ in long], 0.012, [p for _, p in long], "high")
    nvt.write_rows(out, rows)


def test():
    """Check both filters on white noise, a slope, a smooth pattern and noise of single pixels; returns the number of failures."""
    rng = np.random.default_rng(2)
    px = np.sort(rng.choice(700 * 700, 9000, replace=False))
    y, x = np.divmod(px, 700)
    quad = np.where(x < 350, 1, 2)
    fs = {"tile": nvt.tile_filter(nvt.tiles({"tile_arcsec": WIDTH}, x, y, quad, nvt.GEOSNAP_SCALE)["tile"]), "window": window_filter(x, y, quad, 64)}
    # brute force: medians of windows, pixel by pixel
    d = rng.normal(size=len(px))
    want = np.array([d[i] - np.median(d[(np.abs(x - x[i]) <= 32) & (np.abs(y - y[i]) <= 32) & (quad == quad[i])]) for i in range(len(px))])
    got = fs["window"](d)
    some = want != 0                         # a pixel can be the median of its own window
    scale = np.median(want[some] / got[some])
    bad = int(not np.allclose(want, got * scale, atol=1e-9))
    print("PASS" if not bad else "FAIL", "window medians against a brute-force count")
    wave = np.sin(2 * np.pi * x / 300) * np.cos(2 * np.pi * y / 300)
    for name, pattern, low, high in (("white noise", 0, 0.98, 1.02), ("slope across the field, 5 rms", (x - 350) / 202 * 5, 1.0, 1.25),
                                     ("waves of 300 px, 3 rms", 6 * wave, 1.0, 2.2), ("quadrant offset of 20", 20.0 * quad, 0.98, 1.02)):
        for f, flat in fs.items():
            r = np.sqrt(np.mean([nvf.robust(flat(rng.normal(size=len(px)) + pattern)[None])[0] ** 2 for _ in range(20)]))
            ok = low <= r <= high
            bad += not ok
            print("PASS" if ok else "FAIL", f"{name}, {f}: {r:.3f}")
    return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        sys.exit(test() > 0)
    measure(sys.argv[1], sys.argv[2])
