#!/usr/bin/env python3
"""Check a bad-pixel mask on science coadds that did not go into it, against an earlier mask.

Usage
-----
    python3 check_badpix_on_science.py --new MASK.fits --response RESPONSE.fits --old MASK.fits [--edge 60] REDUCTION [REDUCTION ...]

``REDUCTION`` is a folder of ``reduce-gnomic`` with its coadds (1500 x 1500 subframe at (300, 165)). ``--response`` is the response file
of ``make_lowgain_badpix.py``, whose measured area is used, less a border of ``--edge`` px (where field stops move) and less
80 px around the star's median positions, when the run has found them.

Forty calm pairs of neighboring coadds give each pixel's noise, and forty pairs up to 60 s apart at the same nod its drift, both over the
median of the good pixels around (9 x 9 px). A pixel misbehaves when either is over 3, when its noise is under 0.3 (it does not respond), or when
its level differs from that of the pixels around by over 30%.

Outputs
-------
Printed lines: the share of misbehaving pixels among those that both masks, one or neither call bad.
"""
import argparse
import json
import os
import sys

import numpy as np
from astropy.io import fits
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_lowgain_badpix import local_median  # noqa: E402

SL = (slice(165, 1665), slice(300, 1800))


def misbehaving(folder: str, good: np.ndarray, seed: int = 1) -> dict:
    """Test every pixel on a reduction's coadds.

    Parameters
    ----------
    folder : str
        The reduction.
    good : ndarray of bool, shape (1500, 1500)
        Pixels that neither mask flags.
    seed : int, default 1
        Seed of the draw of pairs.

    Returns
    -------
    tests : dict of str to ndarray of bool, shape (1500, 1500)
        ``noise``, ``drift``, ``dead`` and ``level``.
    """
    with open(os.path.join(folder, "work", "state_coadd.json")) as fh:
        rows = json.load(fh)
    n = len(rows)
    st = np.memmap(os.path.join(folder, "work", "coadds.f32"), np.float32, "r", shape=(n, 1500, 1500))
    t, nods = np.array([r["t_mid_s"] for r in rows]), [tuple(r["nods"]) for r in rows]
    gap = max(2, int(30 / np.median(np.diff(t))))
    rng, ratio = np.random.default_rng(seed), []
    for g in (1, gap):
        ii = [i for i in rng.permutation(np.arange(n // 10, n - g)) if t[i + g] - t[i] < 60 and len(set(nods[i:i + g + 1])) == 1][:400]
        calm = sorted(ii, key=lambda i: abs(float(np.median(st[i + g][::10, ::10] - st[i][::10, ::10]))))[:40]
        s = np.zeros((1500, 1500))
        for i in calm:
            d = np.array(st[i + g]) - np.array(st[i])
            s += (d - local_median(d, good, 4)) ** 2
        v = np.sqrt(s / len(calm))
        ratio.append(v / local_median(v, good, 4))
    level = np.median([st[i] for i in np.linspace(n // 10, n - 1, 15).astype(int)], 0)
    return {"noise": ratio[0] > 3, "drift": ratio[1] > 3, "dead": ratio[0] < 0.3, "level": np.abs(level / local_median(level, good, 4) - 1) > 0.3}


def main() -> None:
    """Run the check."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--edge", type=int, default=60)
    ap.add_argument("--star", nargs="*", default=[], help="x,y of star images to leave out, subframe px")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    new = fits.getdata(a.new)[SL] != 0
    old = (fits.getdata(a.old)[SL].astype(int) & 65534) != 0           # LOW_CLIP alone counts as good
    lit = np.isfinite(fits.getdata(a.response)[0][SL])
    lit = ndimage.binary_erosion(ndimage.binary_closing(lit, iterations=3), iterations=a.edge)
    yy, xx = np.mgrid[:1500, :1500]
    for s in a.star:
        x, y = (float(v) for v in s.split(","))
        lit &= np.hypot(xx - x, yy - y) > 80
    print(f"area: {100 * lit.mean():.1f}% of the subframe; bad there: new {100 * new[lit].mean():.2f}%, old {100 * old[lit].mean():.2f}%")
    for run in a.runs:
        m = misbehaving(run, ~new & ~old)
        any_ = np.logical_or.reduce(list(m.values()))
        print(os.path.basename(os.path.normpath(run)))
        for name, c in (("good in both", ~new & ~old), ("bad in both", new & old), ("bad in new only", new & ~old), ("bad in old only", old & ~new)):
            c = c & lit
            print(f"  {name:16}{100 * c.sum() / lit.sum():6.2f}% of the area; misbehaving {100 * any_[c].mean():5.1f}% (" +
                  ", ".join(f"{k} {100 * v[c].mean():.1f}" for k, v in m.items()) + ")", flush=True)


if __name__ == "__main__":
    main()
