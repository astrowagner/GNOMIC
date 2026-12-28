"""Find pixels that wander over a minute and rebin the low-gain images without them.

Usage: python3 lowgain_wander.py RAW_DIR POSITIONS FIRST LAST OUT_PREFIX

The wander of a pixel is the rms change between neighboring 60 s means at one nod
position, after removing the local background (median of 20 px squares) and row medians
per quadrant, divided by the median of its quadrant. It is measured twice, from the
stare (files 328 to 526) and from the real nods (527 on), so that the mask from one set
can be tested on the other. Writes OUT_PREFIX_stare.npz and OUT_PREFIX_nods.npz with the
4 px binned images (img) and the good pixels per bin (cnt), and OUT_PREFIX_map.npz with
the two wander maps. The raw files are only read.

Notes
-----
From the GNOMIC-Commissioning project, changed so that the beams may be at different nod
positions (see lowgain_bin.py).
"""
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lowgain_bin import F, read, settled

LIMIT = 1.8                                                    # wander above this is masked


def main(raw, positions, first, last, prefix):
    """Measure the wander, mask and rebin.

    Parameters
    ----------
    raw, positions : str
        Folder of the raw files and the file with the good-pixel mask.
    first, last : int
        First and last file number.
    prefix : str
        Start of the output names.
    """
    good = np.load(positions)["good"].astype(bool)
    ny = good.shape[0]

    def one(k):
        path = os.path.join(raw, "GNOMIC_UT20261227_%05d.fits" % k)
        if not os.path.exists(path):
            return None
        h, c = read(path)
        if len(c) < 2 or c.shape[1:] != good.shape:
            return None
        every[k - first] = (c.sum(0, dtype=np.int32) / len(c) * float(h["BSCALE"]) + float(h["BZERO"])).astype(np.float32)
        return k, settled(h), h.get("NOD_SX", "") + h.get("NOD_DX", "")

    # on disk, since 1,652 images of 1500 x 1500 px are 15 GB; the file has no name and is gone when the script ends
    every = np.memmap(tempfile.TemporaryFile(), np.float32, "w+", shape=(last - first + 1, ny, ny))
    with ThreadPoolExecutor(4) as ex:
        r = [x for x in ex.map(one, range(first, last + 1)) if x]
    num, lock, sx = (np.array([x[i] for x in r]) for i in range(3))
    at = num - first
    y, x = np.mgrid[:ny, :ny]
    quad = np.where(y >= 859, np.where(x >= 724, 1, 5), np.where(x >= 724, 2, 6))
    lev = np.mean([every[j] for j in at[num <= 526]], 0)
    lit = good & (lev > 5000) & (lev < 11000)

    def clean(d):
        d = np.where(lit, d, np.nan)
        s = 20
        b = np.nanmedian(d.reshape(ny // s, s, ny // s, s).transpose(0, 2, 1, 3).reshape(ny // s, ny // s, -1), 2)
        d = d - np.repeat(np.repeat(b, s, 0), s, 1)
        for x0, x1 in ((0, 724), (724, ny)):
            d[:, x0:x1] -= np.nanmedian(d[:, x0:x1], 1)[:, None]
        return d

    masks, maps = {}, {}
    for name, use in (("stare", num <= 526), ("nods", num > 526)):
        i, blocks = 0, []
        idx = np.flatnonzero(use & lock)
        runs = np.split(idx, np.flatnonzero((np.diff(num[idx]) != 1) | (sx[idx][1:] != sx[idx][:-1])) + 1)
        v, m = np.zeros((ny, ny)), 0
        for q in runs:
            b = [every[at[q[j:j + 15]]].mean(0) for j in range(0, len(q) - 14, 15)]
            for a, c in zip(b, b[1:]):
                v += np.nan_to_num(clean(c - a)**2)
                m += 1
        w = np.sqrt(v / m)
        for q in (1, 2, 5, 6):
            k = lit & (quad == q)
            w[k] /= np.median(w[k])
        w[~lit] = np.nan
        maps[name] = w.astype(np.float32)
        masks[name] = good & ~(np.nan_to_num(w) > LIMIT)
        u = w[lit]
        print("%s: %d differences of 60 s means; masked %.1f%% of the lit good pixels, which hold %.0f%% of the variance; percentiles 50, 90, 99, 99.9: %s"
              % (name, m, 100 * (u > LIMIT).mean(), 100 * (u[u > LIMIT]**2).sum() / (u**2).sum(), np.round(np.percentile(u, (50, 90, 99, 99.9)), 2)), flush=True)
    a, b = (np.nan_to_num(maps[k]) > LIMIT for k in ("stare", "nods"))
    print("masked in the stare that are also masked in the nods: %.0f%% (by chance %.0f%%)" % (100 * b[a].mean(), 100 * b[lit].mean()))
    n = ny // F
    for name, g in masks.items():
        cnt = g[:n * F, :n * F].reshape(n, F, n, F).sum((1, 3)).astype(np.float32)
        with np.errstate(all="ignore"):
            out = np.array([np.where(cnt >= 3, (s * g)[:n * F, :n * F].reshape(n, F, n, F).sum((1, 3)) / cnt, np.nan) for s in (every[j] for j in at)], np.float32)
        np.savez("%s_%s.npz" % (prefix, name), num=num, img=out, cnt=cnt)
    np.savez(prefix + "_map.npz", **maps)
    print("saved")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
