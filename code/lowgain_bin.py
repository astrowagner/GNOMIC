"""Bin the low-gain images of UT 2026 December 27 to 4 px and one image per file.

Usage: python3 lowgain_bin.py RAW_DIR POSITIONS FIRST LAST OUT

For each file, writes the mean of all co-adds and half the difference of the odd and
even co-adds (white noise only), both binned over the good pixels, with the start time
and nod and loop cards. The raw files are only read. OUT is an .npz file. A file counts as
settled (lock) when both AO loops run; the two beams may be at different nod positions.

Notes
-----
From the GNOMIC-Commissioning project, where a file also needed both beams at the same nod
position to count as settled. That dropped every nod after file 821.
"""
import datetime as dt
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

F = 4


def read(path):
    """Return the header (dict of str) and data (ndarray of int16, shape (n, ny, nx)) of a file."""
    h, end = {}, False
    with open(path, "rb") as f:
        while not end:
            r = f.read(2880).decode("ascii", "replace")
            if not r:
                raise ValueError("no END card in " + path)
            for i in range(0, 2880, 80):
                c = r[i:i + 80]
                if c.rstrip() == "END":
                    end = True
                    break
                if c[8:10] == "= ":
                    h[c[:8].strip()] = c[10:].split("/")[0].strip().strip("'").strip()
        shape = int(h.get("NAXIS3", 1)), int(h["NAXIS2"]), int(h["NAXIS1"])
        return h, np.frombuffer(f.read(2 * int(np.prod(shape))), ">i2").reshape(shape)


def settled(h):
    """Tell whether both beams stand at a nod position with their loops closed.

    Parameters
    ----------
    h : dict of str
        Header of a file.

    Returns
    -------
    bool
        False also when a card is missing.
    """
    return h.get("LSTATUS") == h.get("RSTATUS") == "AORunning" and {h.get("NOD_SX"), h.get("NOD_DX")} <= {"A", "B"}


def main(raw, positions, first, last, out):
    """Bin the files and save them.

    Parameters
    ----------
    raw, positions : str
        Folder of the raw files and the file with the good-pixel mask.
    first, last : int
        First and last file number.
    out : str
        Output file.
    """
    good = np.load(positions)["good"].astype(bool)
    n = good.shape[0] // F

    def bins(a):
        return a[:n * F, :n * F].reshape(n, F, n, F).sum((1, 3))

    cnt = bins(good.astype(np.float32))

    def one(k):
        path = os.path.join(raw, "GNOMIC_UT20261227_%05d.fits" % k)
        if not os.path.exists(path):
            return None
        h, c = read(path)
        if len(c) < 2 or c.shape[1:] != good.shape:
            return None
        m = len(c) // 2 * 2
        e, o = c[0:m:2].mean(0, dtype=np.float32), c[1:m:2].mean(0, dtype=np.float32)
        with np.errstate(all="ignore"):
            a = [np.where(cnt >= 6, bins(u * good) / cnt, np.nan) * float(h["BSCALE"]) for u in ((e + o) / 2, (e - o) / 2)]
        a[0] = a[0] + float(h["BZERO"])
        lock = settled(h)
        return k, dt.datetime.fromisoformat(h["DATE-OBS"]).timestamp(), h.get("NOD_SX", ""), h.get("NOD_DX", ""), lock, float(h["EXPTIME"]), h.get("OBJNAME", ""), a[0].astype(np.float32), a[1].astype(np.float32)

    with ThreadPoolExecutor(4) as ex:
        r = [x for x in ex.map(one, range(first, last + 1)) if x]
    np.savez(out, **{k: np.array([x[i] for x in r]) for i, k in enumerate(("num", "t", "sx", "dx", "lock", "exptime", "obj", "img", "dif"))}, cnt=cnt)
    print("saved", len(r), "files")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
