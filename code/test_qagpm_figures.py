#!/usr/bin/env python3
"""Test the Q-AGPM figures on a simulated sequence: which pixels are blanked, and which are not.

The simulated sky, glow and star follow the layout of the UT 2026 Dec 19 sequence. The glow clips at
11,750 ADU, as in the data.

Usage
-----
    python3 test_qagpm_figures.py OUT_FOLDER

Writes the simulated inputs and ``products/`` in OUT_FOLDER, which must not exist.
"""
import os
import sys

import numpy as np

import qagpm_products as qp
import qagpm_throughput as qt

WEDGE_LOW = (-0.12, 985.0)               # simulated lower edge of the stop wedge: slope, intercept (px)


def simulate(out: str) -> None:
    """Write simulated cuts, a full-field picture and a bad-pixel map.

    Parameters
    ----------
    out : str
        Existing folder.

    Returns
    -------
    out : files
        ``cuts.npz``, ``field.npz`` and ``bad.npy``.
    """
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
    lit = np.hypot(xx - 995, yy - 990) < 508
    sky = np.where(lit, 6000.0, 800.0)
    for x, y in ((792, 1182), (1215, 1175), (780, 757), (1205, 755)):
        sky += 9000 * np.exp(-0.5 * (np.hypot(xx - x, yy - y) / 16) ** 2)
    bad = rng.random((2048, 2048)) < 0.1
    bad[1100:1112, 1300:1312] = True
    bad[1346:1411, 500:701] = True                    # a dead block across the rim
    s = slice(qt.Y0, qt.Y0 + qt.NY), slice(qt.X0, qt.X0 + qt.NX)
    x, y = xx[s], yy[s]
    offs = np.arange(0, 5.01, 0.1)
    cube, plain = qt.vortex_model(offs)

    def star(px, py):
        """Star image of 4e5 ADU at a detector position, through the vortex when within 5 lambda/D."""
        dx, dy = px - 792, py - 1182
        r = np.hypot(dx, dy) / qt.LOD
        ph, cx, cy, im = (np.arctan2(dy, dx), 792, 1182, cube[int(round(r * 10))]) if r < 5 else (0, px, py, plain)
        u, v = (x - cx) / qt.LOD, (y - cy) / qt.LOD
        co = [(-u * np.sin(ph) + v * np.cos(ph)) * qt.SAMPLING + qt.HALF - 0.5, (u * np.cos(ph) + v * np.sin(ph)) * qt.SAMPLING + qt.HALF - 0.5]
        return 4e5 * (qt.SAMPLING / qt.LOD) ** 2 * qt.ndimage.map_coordinates(im, co, order=1)

    where = {2116: (930, 1335), 2117: (930, 1335), 2118: (917, 1275), 2119: (917, 1275)}
    for n in [*range(1986, 1997), *range(2120, 2166), *range(2207, 2238)]:
        r = 3.6 if n < 2138 else 3.2 if n == 2138 else 2.2 if n < 2142 else 2.0 if n < 2147 else 1.6 if n == 2147 else 1.0 if n < 2150 else 0.8 if n < 2157 else 0.4 if n < 2207 else 0.0
        r = {1986: 1.9}.get(n, 0.8) if n < 2000 else r
        where[n] = 792 + 0.55 * r * qt.LOD, 1182 + 0.835 * r * qt.LOD
    nums = sorted([*where, *range(1966, 1985), *range(2062, 2091), *range(2247, 2265)])
    d2 = []
    for n in nums:
        a = sky[s] * (1 + 0.002 * rng.normal()) + rng.normal(0, 10, x.shape) + (star(*where[n]) if n in where else 0)
        if n in (2118, 2119):
            a[:, x[0] > 990] += 150 * np.sin(y[:, x[0] > 990] / 8)
        a = np.minimum(a, 11750)
        a[bad[s]] = rng.choice([0, 16000], bad[s].sum())
        d2.append(np.round(2 * a).astype(np.int16))
    np.savez(os.path.join(out, "cuts.npz"), num=nums, t=[""] * len(nums), d2=np.array(d2), bad=bad[s])
    full = np.where(xx < 1024, 0.815, 1) * np.minimum(sky, 11750) + rng.normal(0, 10, sky.shape)
    full[s] += star(*where[2130])
    wedge = (yy < qp.STOP_UPPER[0] * xx + qp.STOP_UPPER[1]) & (yy > WEDGE_LOW[0] * xx + WEDGE_LOW[1])
    full[wedge] = 2400 + rng.normal(0, 10, wedge.sum())
    spots = wedge & (qt.ndimage.gaussian_filter(rng.normal(size=wedge.shape), 6) > 0.06)       # a fifth of the wedge corrupted
    full[spots] = rng.uniform(0, 16000, spots.sum())
    for a, b in ((620, 100), (1010, 130), (1400, 80)):                    # the mask's horizontal seam
        full += 9000 * np.exp(-0.5 * ((yy - 965) / 9) ** 2 - ((xx - a) / b) ** 4)
    full += 9000 * np.exp(-0.5 * ((xx - 1003) / 12) ** 2) * lit
    full = np.minimum(full, 14000)
    full[~lit] = rng.uniform(0, 16000, (~lit).sum())
    np.savez(os.path.join(out, "field.npz"), star=full.astype(np.float32))
    np.save(os.path.join(out, "bad.npy"), bad)


def main(out: str) -> int:
    """Simulate, run ``products`` and check what the figures are given.

    Parameters
    ----------
    out : str
        Output folder, which must not exist.

    Returns
    -------
    status : int
        0 when every check passes.
    """
    os.makedirs(out)
    simulate(out)
    seen = {}
    field, montage = qp.plot_field, qp.plot_montage

    def keep_field(path, badpix, close, *rest):
        """Record the close-up and draw it."""
        seen["close"] = close
        field(path, badpix, close, *rest)

    def keep_montage(s, rows, images, path):
        """Record the montage images and draw them."""
        seen.update(s=s, images=images)
        montage(s, rows, images, path)

    wedge = qp.stop_wedge

    def keep_wedge(*args):
        """Record the wedge's lower edge."""
        seen["low"] = wedge(*args)
        return seen["low"]

    qp.stop_wedge = keep_wedge
    qp.plot_field, qp.plot_montage = keep_field, keep_montage
    qp.products(*(os.path.join(out, f) for f in ("field.npz", "bad.npy", "products", )), [os.path.join(out, "cuts.npz")])
    s = seen["s"]
    low = seen["low"]
    at = [abs(low[0] * x + low[1] - WEDGE_LOW[0] * x - WEDGE_LOW[1]) for x in (900, 1200, 1450)]
    print("wedge's lower edge off by", np.round(at, 1), "px at X 900, 1200, 1450")
    assert max(at) < 8, "wedge edge wrong"
    view = (np.abs(s.x - s.mask[0]) < 107) & (np.abs(s.y - s.mask[1]) < 107)
    assert np.isfinite(seen["close"]).all(), "close-up has NaN"
    ref = seen["images"].pop(0)
    assert np.isfinite(ref[s.r < qp.REFERENCE_RADIUS - 3]).all(), "reference has NaN inside its circle"
    assert np.isnan(ref[s.r > qp.REFERENCE_RADIUS + 3]).all(), "reference shows pixels outside its circle"
    for n, im in seen["images"].items():
        assert np.isfinite(im[view]).all(), f"montage image {n} has NaN in view"
    print(f"no NaN in the close-up or in {len(seen['images'])} montage images; {s.saturated.sum()} saturated px shown as measured")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
