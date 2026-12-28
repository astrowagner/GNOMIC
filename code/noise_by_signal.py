#!/usr/bin/env python3
"""Measure how the slow noise of single GNOMIC pixels depends on their signal, on frames and on the gain.

Usage
-----
    python3 noise_by_signal.py --out DIR [--config FILE.json]
    python3 noise_by_signal.py --out DIR --plot         (draws from the table there)

Three sets of images are compared: a long run on sky in high gain, darks in high gain and a stare in low gain. For every good
pixel, means of neighboring blocks are subtracted from each other (over sqrt(2)), and the median of a small tile is taken out, so
that changes of the sky that are smooth over the tile do not count. The scatter is taken over pixels of like signal. The white
part, from neighboring images, is subtracted in quadrature; the rest is the slow noise.

Output
------
noise_by_signal.csv
    ``set``, ``pixels`` (how they were chosen), ``level_adu`` (median signal over the dark, of the same pixels on sky), ``frames``
    and ``seconds`` per block, ``pairs``, ``npix``, ``noise_adu`` (all), ``white_adu`` and ``slow_adu``.
noise_by_signal.png
    Slow noise at 60 s against signal, on sky and in the dark, and against frames in both gains.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_vs_frames import robust  # noqa: E402

ROOT = "/Volumes/RAID64TB/GNOMIC"
CONFIG: Dict = {
    "sets": {
        "high_sky": {"pattern": ROOT + "/data/Merak_UT20261225/raw/GNOMIC_UT20261225_{:05d}.fits", "files": [1719, 1793], "frames": 50},
        "high_dark": {"pattern": ROOT + "/data/Darks_UT20261225/GNOMIC_UT20261225_{:05d}.fits", "files": [1935, 2034], "frames": 50},
        "low_sky": {"pattern": ROOT + "/data/UT20261227/raw/GNOMIC_UT20261227_{:05d}.fits", "files": [330, 524], "frames": 2},
    },
    "period_s": {"high_sky": 0.012, "high_dark": 0.012, "low_sky": 0.2},
    "dark": ROOT + "/reduction/calib_UT20261225/gnomic_master_dark_UT20261225.fits",
    "badpix": [ROOT + "/reduction/calib_UT20261225/gnomic_badpix_UT20261225.fits",
               ROOT + "/reduction/calib_UT20261219/gnomic_badpix_UT20261219.fits"],
    "badpix_bits": 65534, "clip_bit": 1,
    "region_mask": ROOT + "/reduction/noise_vs_time_UT20261227/gnomic_region_mask.npz",
    "lowgain_calib": ROOT + "/reduction/noise_vs_time_UT20261227/lowgain_calib.npz",
    "stars": [[730, 587], [1272, 617], [740, 1151], [1280, 1179], [1237, 578], [801, 580], [1256, 1170], [819, 1172]],
    "star_r": 150, "base": 5, "tile": 32, "least": 12,
    "blocks": [1, 2, 4, 7, 13, 20, 30, 40, 60],
}


def read_set(s: Dict, base: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Read a set into means of a few images each.

    Parameters
    ----------
    s : dict
        ``pattern`` and ``files`` (first and last number).
    base : int
        Images per mean.

    Returns
    -------
    m : ndarray of float32, shape (n, ny, nx)
        Means of ``base`` consecutive images, ADU, on disk.
    white : ndarray, shape (ny, nx)
        Variance of one image from the differences of neighboring images, ADU^2.
    fill : ndarray of float32, shape (ny, nx)
        Mean image, ADU.
    images : int
        Images read.
    """
    from gnomic_reduce.fitsio import iter_frames, read_layout
    m, white, last, part, images, corner = None, 0.0, None, 0.0, 0, None
    held, n = 0, 0
    for k in range(s["files"][0], s["files"][1] + 1):
        lay = read_layout(s["pattern"].format(k))
        if corner is None:
            corner = (lay.x0, lay.y0, lay.ny, lay.nx)
        if (lay.x0, lay.y0, lay.ny, lay.nx) != corner:
            raise SystemExit(f"file {k} has another subframe: {(lay.x0, lay.y0, lay.ny, lay.nx)}, not {corner}")
        for _, f in iter_frames(lay):
            if m is None:
                most = (s["files"][1] - s["files"][0] + 1) * lay.nframes // base + 1
                m = np.memmap(tempfile.TemporaryFile(), np.float32, "w+", shape=(most,) + f.shape)
            if last is not None:
                white = white + (f - last) ** 2 / 2
            last, part, held, images = f, part + f.astype(np.float64), held + 1, images + 1
            if held == base:
                m[n] = part / base
                n, part, held = n + 1, 0.0, 0
    print(f"{s['pattern'].split('/')[-1]}: {images} images, corner and size {corner}", flush=True)
    s["corner"] = corner
    return m[:n], white / (images - 1), np.mean(m[:n], axis=0), images


def flat(d: np.ndarray, use: np.ndarray, tile: np.ndarray, least: int) -> np.ndarray:
    """Subtract from each used pixel the median of the used pixels of its tile.

    Parameters
    ----------
    d : ndarray, shape (npix,)
        Values of the used pixels.
    use : ndarray of int, shape (npix,)
        Order that sorts the used pixels by tile.
    tile : ndarray of int, shape (ntile + 1,)
        Start of each tile in the sorted order.
    least : int
        Fewest pixels of a tile; the pixels of smaller tiles become NaN.

    Returns
    -------
    e : ndarray, shape (npix,)
        Values without the tile medians.
    """
    e = np.full(d.shape, np.nan)
    for a, b in zip(tile[:-1], tile[1:]):
        if b - a >= least:
            q = use[a:b]
            e[q] = d[q] - np.median(d[q])
    return e


def table(name: str, m: np.ndarray, white: np.ndarray, groups: Dict[str, np.ndarray], level: np.ndarray, frames: int, period: float,
          cfg: Dict, corner: Sequence[int]) -> List[Dict]:
    """Slow noise of groups of pixels against the block length.

    Parameters
    ----------
    name : str
        Set.
    m : ndarray, shape (n, ny, nx)
        Means of ``base`` images, ADU.
    white : ndarray, shape (ny, nx)
        Variance of one image, ADU^2.
    groups : dict of ndarray of bool, shape (ny, nx)
        Pixels of each group.
    level : ndarray, shape (ny, nx)
        Signal over the dark on sky, ADU.
    frames : int
        Frames per image.
    period : float
        Frame period, s.
    cfg : dict
        ``base``, ``blocks`` (lengths in means), ``tile`` and ``least``.
    corner : sequence of int
        Detector X and Y of pixel (0, 0).

    Returns
    -------
    rows : list of dict
        Rows of the output table.
    """
    rows = []
    yy, xx = np.mgrid[:m.shape[1], :m.shape[2]]
    yy, xx = yy + corner[1], xx + corner[0]
    for g, use in groups.items():
        px = np.flatnonzero(use)
        if px.size < 500:
            print(f"{name}, {g}: only {px.size} pixels, left out")
            continue
        # tiles do not cross the readout quadrants
        key = (yy.ravel()[px] // cfg["tile"]) * 1000 + xx.ravel()[px] // cfg["tile"]
        order = np.argsort(key, kind="stable")
        cut = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, px.size]
        v = np.stack([q.ravel()[px] for q in m])
        w1 = float(np.median(white.ravel()[px]))
        for k in cfg["blocks"]:
            n = len(v) // k
            if n < 2:
                continue
            b = np.stack([v[i * k:(i + 1) * k].mean(0, dtype=np.float64) for i in range(n)])
            s = []
            for d in np.diff(b, axis=0) / np.sqrt(2):
                e = flat(d, order, cut, cfg["least"])
                s.append(float(robust(e[np.isfinite(e)][None])[0]))
            noise = float(np.sqrt(np.mean(np.square(s))))
            wh = float(np.sqrt(w1 / (k * cfg["base"])))
            f = k * cfg["base"] * frames
            rows.append(dict(set=name, pixels=g, level_adu=round(float(np.median(level.ravel()[px])), 1), frames=f, seconds=round(f * period, 2),
                             pairs=n - 1, npix=px.size, noise_adu=round(noise, 4), white_adu=round(wh, 4),
                             slow_adu=round(float(np.sqrt(max(noise ** 2 - wh ** 2, 0))), 4)))
    return rows


def figure(out: str) -> None:
    """Draw ``noise_by_signal.png`` from the table in ``out``.

    Parameters
    ----------
    out : str
        Folder of ``noise_by_signal.csv``; the figure is written there.
    """
    from gnomic_reduce.figures import style
    plt = style()
    with open(os.path.join(out, "noise_by_signal.csv"), newline="") as fh:
        L = [{**q, **{k: float(q[k]) for k in ("level_adu", "frames", "seconds", "white_adu", "slow_adu", "pairs")}} for q in csv.DictReader(fh)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.9), constrained_layout=True)
    blue, pink, gray = "#1F5FC4", "#D6247F", "#6B6B6B"
    for name, label, look in (("high_dark", "Same Pixels in the Dark", dict(color=gray, marker="s", ls="-.")), ("high_sky", "On Sky (Merak)", dict(color=blue, marker="o"))):
        q = [r for r in L if r["set"] == name and r["seconds"] == 60]
        a.plot([r["level_adu"] for r in q], [r["slow_adu"] for r in q], label=label, ms=5, **look)
    a.set(xlabel="Signal on Sky [DN]", ylabel="Slow Noise per Pixel at 60 s [DN]", ylim=(0, 1.15), title="Light Lowers the Detector's 1/f Noise")
    top = [r["pixels"] for r in L if r["set"] == "high_sky"][-1]
    for name, px, label, look in (("high_dark", top, "High Gain, Dark", dict(color=gray, ls="-.")), ("high_sky", top, "High Gain, Sky", dict(color=blue)), ("low_sky", "lit", "Low Gain, Sky", dict(color=pink))):
        q = [r for r in L if r["set"] == name and r["pixels"] == px and r["pairs"] >= 3]
        # where the white noise is over three times the slow noise, their difference is not known well enough
        q = [r for r in q if r["slow_adu"] > r["white_adu"] / 3]
        b.plot([r["frames"] for r in q], [r["slow_adu"] for r in q], label=label, lw=2, **look)
    for name, px, col, lab in (("high_sky", top, blue, "High Gain, White Noise"), ("low_sky", "lit", pink, "Low Gain, White Noise")):
        r = next(r for r in L if r["set"] == name and r["pixels"] == px)
        n = np.geomspace(60, 12000, 50)
        b.plot(n, r["white_adu"] * np.sqrt(r["frames"] / n), color=col, ls=":", lw=1.3, label=lab)
    b.set(xscale="log", yscale="log", xlim=(60, 12000), ylim=(0.18, 4), xlabel="Number of Frames Averaged", ylabel="Noise per Pixel [DN]", title="White Noise Sets Where 1/f Takes Over")
    b.set_yticks([0.2, 0.5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4"])
    b.yaxis.set_minor_formatter(plt.NullFormatter())
    b.set_xticks([100, 1000, 10000], ["100", "1k", "10k"])
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=1)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=2, columnspacing=1.0)
    for ax in (a, b):
        for q in ax.spines.values():
            q.set_visible(True)
    fig.savefig(os.path.join(out, "noise_by_signal.png"), dpi=300)
    plt.close(fig)


def main(argv: Sequence[str]) -> int:
    """Measure the three sets and write the table.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0.
    """
    from astropy.io import fits
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--plot", action="store_true", help="only draw the figure from the table in --out")
    a = ap.parse_args(argv)
    if a.plot:
        figure(a.out)
        return 0
    cfg = dict(CONFIG)
    if a.config:
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    os.makedirs(a.out, exist_ok=True)
    sky, w_sky, mean, _ = read_set(cfg["sets"]["high_sky"], cfg["base"])
    x0, y0, ny, nx = c = cfg["sets"]["high_sky"]["corner"]
    box = np.s_[y0:y0 + ny, x0:x0 + nx]
    level = mean - fits.getdata(cfg["dark"]).astype(np.float32)[box]
    good = np.isfinite(level)
    for p in cfg["badpix"]:
        b = fits.getdata(p).astype(np.uint32)[box]
        good &= (b & (int(cfg["badpix_bits"]) | int(cfg["clip_bit"]))) == 0
    mask = np.load(cfg["region_mask"])["full"][box]
    good &= (mask & 12) == 0                              # without the warm patch and the field stops; the unlit edge is wanted
    yy, xx = np.mgrid[y0:y0 + ny, x0:x0 + nx]
    for x, y in cfg["stars"]:
        good &= np.hypot(xx - x, yy - y) > cfg["star_r"]
    top = float(np.percentile(level[good], 90))
    print("signal of the good pixels, ADU: percentiles 1, 10, 50, 90, 99:", np.percentile(level[good], [1, 10, 50, 90, 99]).round(0))
    edges = [-0.1, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1.2]
    groups = {f"{lo:g} to {hi:g} of the lit level": good & (level > lo * top) & (level <= hi * top) for lo, hi in zip(edges[:-1], edges[1:])}
    rows = table("high_sky", sky, w_sky, groups, level, cfg["sets"]["high_sky"]["frames"], cfg["period_s"]["high_sky"], cfg, c)
    del sky
    dark, w_dark, _, _ = read_set(cfg["sets"]["high_dark"], cfg["base"])
    if cfg["sets"]["high_dark"]["corner"] != c:
        raise SystemExit("the darks have another subframe")
    rows += table("high_dark", dark, w_dark, groups, level, cfg["sets"]["high_dark"]["frames"], cfg["period_s"]["high_dark"], cfg, c)
    del dark
    low, w_low, mean, _ = read_set(cfg["sets"]["low_sky"], cfg["base"])
    c2 = cfg["sets"]["low_sky"]["corner"]
    if c2 != c:
        raise SystemExit("the low-gain images have another subframe")
    lit = good & (mask == 0)
    rows += table("low_sky", low, w_low, {"lit": lit}, mean, cfg["sets"]["low_sky"]["frames"], cfg["period_s"]["low_sky"], cfg, c)
    with open(os.path.join(a.out, "noise_by_signal.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    figure(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
