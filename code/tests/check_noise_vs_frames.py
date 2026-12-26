#!/usr/bin/env python3
"""Check noise_vs_frames.py on a synthetic night whose noise curves are known.

Usage
-----
    python3 tests/check_noise_vs_frames.py WORK_DIR

``WORK_DIR`` must not exist; the synthetic files (about 150 MB) and products go there.

The synthetic sets hold photon and read noise at the assumed gains. "stare" also has a linear drift with
its own rate in each pixel, "sky" a gap of 30 s, and "nod" a fixed pattern of 17 ADU that changes with
each aperture's nod. 17% of the pixels are clipped at zero in the dark. Checks: white sets agree with the model within 5%; the drift set agrees with the
model and drift in quadrature within 5%; the gap splits the run; no nod pattern enters.
"""
import csv
import datetime as dt
import json
import os
import subprocess
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gnomic_reduce.layout import quadrant_map  # noqa: E402

X0, Y0, NY, NX = 900, 820, 130, 260     # subframe across all four quadrants and the aperture split
T0 = dt.datetime(2026, 12, 25, 11, 0, 0)
RATE = 0.02                             # rms drift rate over the pixels, ADU/s


def write(path, cube, start, coadd):
    """Write images as gnomic_stream does.

    Parameters
    ----------
    path : str
        Output file.
    cube : ndarray, shape (n, NY, NX)
        Images, ADU.
    start : datetime
        DATE-OBS.
    coadd : int
        Frames averaged in each image.
    """
    h = fits.PrimaryHDU(np.round((cube - 8192) / 0.25).astype(">i2"))
    for k, v in (("BSCALE", 0.25), ("BZERO", 8192.0), ("GSUB_X0", X0), ("GSUB_Y0", Y0), ("FRAMETIM", 0.012), ("EXPTIME", 0.01186),
                 ("GCOADD", coadd), ("GSTRLOST", 0), ("DATE-OBS", start.isoformat(timespec="microseconds"))):
        h.header[k] = v
    raw = np.round((cube - 8192) / 0.25).astype(">i2").tobytes()
    head = h.header.tostring(padding=True).encode("ascii")
    with open(path, "wb") as fh:
        fh.write(head + raw + b"\0" * (-len(raw) % 2880))


def main(work):
    """Make the night, run the script and compare.

    Parameters
    ----------
    work : str
        New folder.

    Returns
    -------
    status : int
        0 when every check passes, else 1.
    """
    os.makedirs(work)
    rng = np.random.default_rng(7)
    q = quadrant_map()[Y0:Y0 + NY, X0:X0 + NX]
    gain, rn = {1: 11.3, 2: 11.4, 5: 13.8, 6: 13.3}, {1: 71., 2: 70., 5: 75., 6: 74.}
    g, r = np.vectorize(gain.get)(q), np.vectorize(rn.get)(q)
    yy = np.arange(Y0, Y0 + NY)[:, None] * np.ones((1, NX))
    side = {"SX": yy < 885, "DX": yy >= 885}
    dark = np.full((2048, 2048), 340, np.float32)
    fits.writeto(f"{work}/dark.fits", dark)
    clip = np.random.default_rng(8).random((2048, 2048)) < 0.17       # LOW_CLIP: works on sky, reads 0 in the dark
    fits.writeto(f"{work}/bad.fits", clip.astype(np.int16))
    slope = rng.normal(0, RATE, (NY, NX))
    pat = rng.normal(0, 17, (NY, NX))
    nods, sets = [], {}
    for name, level, coadd, files, imgs in (("single", 9000, 1, 6, 200), ("stare", 6500, 50, 100, 10), ("sky", 6500, 50, 30, 10),
                                            ("nod", 6500, 50, 100, 10), ("dark", 0, 50, 60, 10)):
        s = np.sqrt((level / g + (r / g) ** 2) / coadd)
        for i in range(files):
            t = i * imgs * 0.012 * coadd + (60 * i if name == "single" else 0) + (30 if name == "sky" and i >= 12 else 0)
            tm = t + (np.arange(imgs) + 0.5) * 0.012 * coadd
            c = 340 + level + rng.normal(size=(imgs, NY, NX)) * s
            if name == "dark":
                c[:, clip[Y0:Y0 + NY, X0:X0 + NX]] = 0
            if name == "stare":
                c += slope * tm[:, None, None]
            if name == "nod":                 # SX changes every 80 s, DX 10 s later
                for nm, off in (("SX", 0), ("DX", 10)):
                    c += np.where(side[nm], pat, 0) * (((tm - off) // 80) % 2)[:, None, None]
            write(f"{work}/{name}_{i:05d}.fits", c, T0 + dt.timedelta(seconds=t), coadd)
        sets[name] = dict(label=name, pattern=name + "_{:05d}.fits", files=[0, files], join=name != "single", by_nod=name == "nod", dark=f"{work}/dark.fits")
    for nm, off in (("SX", 0), ("DX", 10)):
        nods += [(nm, a + 1.2, min(a + 79, 599)) for a in range(off, 599, 80)]
    with open(f"{work}/nods.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["side", "t_first", "t_last"])
        w.writerows(nods)
    with open(f"{work}/config.json", "w") as fh:
        json.dump(dict(data=work, out=f"{work}/out", npix=20000, badpix=[f"{work}/bad.fits"], stars=[], exclude_y=[0, 0], edge=5, split_y=885,
                       nods=f"{work}/nods.csv", sets=sets), fh)
    with open(f"{work}/other.csv", "w") as fh:
        fh.write("frames,noise\n" + "\n".join(f"{n},{18.7 * np.sqrt(1 / n + 0.02)}" for n in (1, 10, 100, 1000, 2000)))
    subprocess.run([sys.executable, os.path.join(HERE, "..", "noise_vs_frames.py"), "--config", f"{work}/config.json", "--workers", "2",
                    "--comparison", f"{work}/other.csv"], check=True)
    rows = {}
    with open(f"{work}/out/noise_vs_frames.csv", newline="") as fh:
        for x in csv.DictReader(fh):
            rows.setdefault(x["set"], []).append({k: float(v) for k, v in x.items() if k != "set"})
    with open(f"{work}/out/summary.json") as fh:
        info = json.load(fh)
    ok = True

    def check(text, good):
        """Print a check's result and remember a failure; ``text`` names it, ``good`` is its outcome."""
        nonlocal ok
        ok &= bool(good)
        print(("PASS " if good else "FAIL ") + text)

    for name in ("single", "sky", "nod", "dark"):
        v = [x["ratio"] for x in rows[name]]
        check(f"{name}: white noise, noise over model {min(v):.3f} to {max(v):.3f}", 0.95 < min(v) and max(v) < 1.05)
    e = [x["noise"] / np.hypot(x["model"], RATE * x["seconds"] / np.sqrt(2)) for x in rows["stare"]]
    big = max(x["ratio"] for x in rows["stare"])
    check(f"stare: drift, noise over expected {min(e):.3f} to {max(e):.3f} (up to {big:.1f} x model)", 0.95 < min(e) and max(e) < 1.05 and big > 3)
    check(f"sky: {info['sky']['runs']} runs from one gap", info["sky"]["runs"] == 2)
    check(f"nod: longest run {info['nod']['longest_run_frames']} frames of 6667 per nod", info["nod"]["longest_run_frames"] < 6667)
    s = max(abs(x["noise_std"] / x["noise"] - 1) for k in rows for x in rows[k])
    check(f"second estimator within {100 * s:.1f}%", s < 0.05)
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2 or os.path.exists(sys.argv[1]):
        sys.exit("usage: check_noise_vs_frames.py WORK_DIR (a folder that does not exist yet)")
    sys.exit(main(os.path.abspath(sys.argv[1])))
