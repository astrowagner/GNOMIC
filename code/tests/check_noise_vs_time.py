#!/usr/bin/env python3
"""Check noise_vs_time.py on synthetic NOMIC and GNOMIC data whose noise curves are known.

Usage
-----
    python3 tests/check_noise_vs_time.py WORK_DIR

``WORK_DIR`` must not exist; about 2.5 GB are written there. Checks: runs end at a nod and at a gap; a star and a
dark run are kept out; white noise stays at the ideal; a linear drift follows its prediction, also where the files
have pauses; ``find`` lists the long run.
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
import noise_vs_frames as nvf  # noqa: E402

FT = 0.109838
RNG = np.random.default_rng(11)


def nomic(folder, n, level, sig, slope, star, nod_at=None, gap_at=None):
    """Write NOMIC-like frames, with a pattern of 60 ADU in every second one (the chop).

    Parameters
    ----------
    folder : str
        New folder.
    n : int
        Frames.
    level, sig : float
        Mean and noise of a frame, ADU.
    slope : ndarray, shape (512, 512)
        Drift rate of each pixel, ADU/s.
    star : tuple of float
        X, Y of a star of 2000 ADU.
    nod_at, gap_at : int, optional
        Frame at which the star and an offset move by 100 px and 2 arcsec; frame before which 30 s are missing.
    """
    os.makedirs(folder)
    chop = np.random.default_rng(5).normal(0, 60, (512, 512)).astype(np.float32)
    yy, xx = np.mgrid[:512, :512]
    psf = [2000 * np.exp(-((xx - star[0] - o) ** 2 + (yy - star[1]) ** 2) / 50) for o in (0, 100)]
    for i in range(n):
        nod = int(nod_at is not None and i >= nod_at)
        t = i * FT + (30 if gap_at is not None and i >= gap_at else 0)
        im = level + slope * t + psf[nod] + RNG.standard_normal((512, 512), np.float32) * sig
        im += (i % 2) * chop                   # the other chop position
        im[:, :60] = 3500                      # outside the field stop
        h = fits.Header()
        w = dt.datetime(2024, 4, 26, 4, 0, 0) + dt.timedelta(seconds=t)
        for k, v in (("DATE-OBS", w.date().isoformat()), ("TIME-OBS", w.time().isoformat(timespec="milliseconds")), ("OBJNAME", "test"),
                     ("ACQTIME", FT), ("NCOADDS", 2), ("DETMODE", 0), ("LOFFSETX", f"{0.1 + 2 * nod:.15e}"), ("LOFFSETY", f"{0.2:.15e}"),
                     ("ROFFSETX", f"{0.3:.15e}"), ("ROFFSETY", f"{0.4:.15e}")):
            h[k] = v
        fits.writeto(f"{folder}/n_240426_{i:06d}.fits", np.round(im).astype(np.int32)[None], h)


def filter_check(check, time_curve, tiles) -> None:
    """Check the spatial filter on white noise, a pattern smooth over the tiles and a drift of each pixel.

    Parameters
    ----------
    check : callable
        Takes a text and whether it passed.
    time_curve, tiles : callable
        Functions of ``noise_vs_time.py``.
    """
    x, y = RNG.integers(0, 600, 9000), RNG.integers(0, 600, 9000)
    lab = tiles({"tile_arcsec": 0.69}, x, y, (x > 300) * 1, 0.01074)
    t, one = np.arange(400) * 1.0, 1.0
    white = RNG.normal(size=(400, 9000))
    smooth = np.cumsum(RNG.normal(size=400))[:, None] * 0.1 * np.sin(x / 200) + np.cumsum(RNG.normal(size=400))[:, None] * 0.1 * np.cos(y / 150)
    pixel = np.cumsum(RNG.normal(0, 0.03, (400, 9000)), axis=0)
    want = lambda T: 0.03 * np.sqrt((2 * T ** 2 + 1) / (6 * T))
    got = {}
    for n, v in (("white", white), ("white and smooth", white + smooth), ("white, smooth and drift", white + smooth + pixel)):
        for f, extra in (("filtered", lab), ("not filtered", {})):
            c = time_curve({"v": v, "t": t, "frames": 1, "dt": 1.0, **extra}, one, 1.0, [1.0, 10.0, 60.0])
            got[n, f] = [float(np.sqrt(np.mean(r["sq"]) * r["seconds"])) for r in c]
    q = [np.sqrt(1 + want(T) ** 2 * T) for T in (1, 10, 60)]
    check("filter, noise over ideal at 1, 10, 60 s: " + "; ".join(f"{n}, {f} {np.round(v, 2)}" for (n, f), v in got.items()) + f"; expected with drift {np.round(q, 2)}",
          np.allclose(got["white", "filtered"], 1, atol=0.03) and np.allclose(got["white and smooth", "filtered"], 1, atol=0.12)
          and np.allclose(got["white, smooth and drift", "filtered"], q, rtol=0.06) and got["white and smooth", "not filtered"][2] > 2)


def main(work):
    """Make the data, run the scripts and compare.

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
    slope = RNG.normal(0, 0.05, (512, 512)).astype(np.float32)
    zero = np.zeros((512, 512), np.float32)
    nomic(f"{work}/nomic/A/skys1", 900, 20000, 40, zero, (300, 200), gap_at=600)
    nomic(f"{work}/nomic/A/raw", 1200, 20000, 40, slope, (250, 250), nod_at=900)
    bad = np.zeros((512, 512), np.int16)
    bad[::17, ::13] = 1
    fits.writeto(f"{work}/nomic_bad.fits", bad)
    # GeoSnap: the synthetic night of the other test gives the samples and the calibration
    subprocess.run([sys.executable, os.path.join(HERE, "check_noise_vs_frames.py"), f"{work}/geo"], check=True, stdout=subprocess.DEVNULL)
    with open(f"{work}/geo/config.json") as fh:
        gc = json.load(fh)
    # a reduction with pauses: 100-frame coadds every 6 s, two visits per aperture, a drift per pixel
    red = f"{work}/red/Pauses_UT20261219"
    os.makedirs(red + "/work")
    pix = np.load(f"{work}/geo/out/pixels.npz")
    x, y = pix["xy"].T
    g = np.array([nvf.CONFIG["gain"][str(q)] for q in pix["quad"]])
    r = np.array([nvf.CONFIG["read_noise"][str(q)] for q in pix["quad"]])
    s = np.sqrt((6500 / g + (r / g) ** 2) / 100)
    n = 140
    m = np.memmap(red + "/work/coadds.f32", np.float32, "w+", shape=(n, 2048, 2048))
    sl = RNG.normal(0, 0.02, len(x))
    with open(red + "/coadds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "num", "n", "t_mid_s", "stars", "why", "status"])
        for i in range(n):
            t = 6.0 * i
            m[i][y, x] = 6500 + sl * t + RNG.standard_normal(len(x)) * s
            sx = 200 if i < 70 else 1900
            w.writerow([i, i + 1, 100, t, json.dumps([[sx, 100, 1, 1, 26], [sx, 1900, 1, 1, 26]]), '["ok", "ok"]', '["ok", "ok"]'])
    m.flush()
    cfg = dict(nomic=f"{work}/nomic", reduction=f"{work}/red", geosnap_samples=f"{work}/geo/out", out=f"{work}/out", nomic_badpix=f"{work}/nomic_bad.fits",
               aq_sky=["A/skys1"], aq_2021=[], aq_long_least_s=80.0, gapped=["Pauses_UT20261219"],
               region_mask="", earlier=[], lowgain_calib="", least_pixels=50,
               geosnap_config={k: gc[k] for k in ("badpix", "nods", "split_y", "sets")})
    with open(f"{work}/config.json", "w") as fh:
        json.dump(cfg, fh)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "noise_vs_time.py"), "all", "--config", f"{work}/config.json", "--workers", "2"], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "noise_vs_time.py"), "aquarius", "--config", f"{work}/config.json"], check=True,
                   stdout=subprocess.DEVNULL)      # must give the same from the samples and tables
    C = {}
    with open(f"{work}/out/noise_vs_time.csv", newline="") as fh:
        for q in csv.DictReader(fh):
            C.setdefault(q["kind"], []).append({k: float(v) for k, v in q.items() if k != "kind"})
    with open(f"{work}/out/nomic_runs.csv", newline="") as fh:
        found = list(csv.DictReader(fh))
    with open(f"{work}/out/runs_measured.csv", newline="") as fh:
        used = list(csv.DictReader(fh))
    ok = True

    def check(text, good):
        """Print a check's result and remember a failure; ``text`` names it, ``good`` is its outcome."""
        nonlocal ok
        ok &= bool(good)
        print(("PASS " if good else "FAIL ") + text)

    check(f"find: {[(q['frames'], os.path.basename(q['folder'])) for q in found]}", len(found) == 1 and 800 <= int(found[0]["frames"]) <= 900)
    n_sky = sorted(int(q["images"]) for q in used if q["kind"] == "aq_sky")
    check(f"gap, quadrants: runs of {n_sky} frames (three quadrants of one run; the 300 frames after it last under 60 s)", n_sky == [600] * 3)
    sys.path.insert(0, os.path.join(HERE, ".."))
    from noise_vs_time import combined_high, fixed_sets, time_curve, typical
    # spatial filter: white noise keeps its size, a pattern smooth over the tiles goes, a drift of each pixel stays
    from noise_vs_time import tiles
    filter_check(check, time_curve, tiles)
    row = lambda T, v: dict(seconds=T, frames=T / 0.012, ratio=v, independent=9)
    h = combined_high({"geo_single": {"main": [row(0.012, 1), row(0.12, 1)]}, "geo_nod": {"long": [row(T, 2.0) for T in (0.6, 2.4, 15, 30, 60)]},
                       "geo_procyon": {"long": [row(T, 1.8) for T in (1.2, 2.4, 15, 30, 60, 120, 180)]}})
    v = [q["ratio"] for q in h if q["seconds"] >= 0.6]
    check("combined high gain: all lengths once, Merak before the overlap, Procyon after it, no step between",
          [q["seconds"] for q in h] == [0.012, 0.12, 0.6, 2.4, 15, 30, 60, 120, 180] and v[:3] == [2.0] * 3 and np.allclose(v[4:], 1.8)
          and abs(v[3] - np.sqrt(0.5 * 4 + 0.5 * 3.24)) < 1e-9)
    # files of four images and 15 s of pause, with a drift per pixel: halves of one file must not pass for blocks 5 to 15 s apart
    t = (np.arange(4) * 1.2 + np.arange(30)[:, None] * 19.8).ravel()
    drift = RNG.normal(0, 0.1, 4000)
    c = time_curve(dict(v=1000 + drift * t[:, None] + RNG.normal(0, 0.1, (len(t), 4000)), t=t, frames=100, dt=1.2), 1.0, 0.012, [1.2, 2.4, 3.6, 4.8, 7.2, 9.6, 12.0, 20.4, 60.0, 120.0])
    q = {r["seconds"]: float(np.sqrt(np.mean(r["sq"]) / (0.005 * r["seconds"] ** 2 + 0.012 / r["seconds"]))) for r in c}
    check(f"pauses, short blocks: lengths {sorted(q)}, over prediction {min(q.values()):.3f} to {max(q.values()):.3f}",
          not {4.8, 7.2, 9.6, 12.0} & set(q) and {2.4, 20.4, 60.0} <= set(q) and 0.9 < min(q.values()) and max(q.values()) < 1.1)
    # three short noisy runs and a long quiet one, all with noise that only rises: the joint mean drops, the fixed sets must not
    toy = [dict(number=i, whole=str(i), seconds=T, frames=T, ratio=(1 if i == 3 else 3) * T ** 0.3, pairs=max(int((400 if i == 3 else 130) / T) - 1, 1))
           for i in range(4) for T in (10, 20, 60, 120, 180) if T <= (200 if i == 3 else 65)]
    f = fixed_sets(toy)
    check("fixed sets: short runs end at 60 s, the long run goes on alone, and neither curve drops",
          [q["seconds"] for q in f["main"]] == [10, 20, 60] and [q["seconds"] for q in f["long"]] == [10, 20, 60, 120, 180]
          and all(abs(q["ratio"] / q["seconds"] ** 0.3 / f[k][0]["ratio"] * 10 ** 0.3 - 1) < 1e-9 for k in f for q in f[k]))
    check("outliers: a run at 10 times the median is left out, one at 3 times is not", typical([1, 1.2, 0.9, 3, 10], 5) == [True] * 4 + [False])
    v = [q["ratio"] for q in C["aq_sky"]]
    check(f"AQUARIUS white noise with a star: ratio {min(v):.3f} to {max(v):.3f}", 0.95 < min(v) and max(v) < 1.05)
    e = [q["ratio"] / np.sqrt(1 + (0.05 * q["seconds"]) ** 2 / 2 / (40 ** 2 * FT / q["seconds"])) for q in C["aq_long"]]
    check(f"AQUARIUS drift: over prediction {min(e):.3f} to {max(e):.3f}, largest ratio {max(q['ratio'] for q in C['aq_long']):.1f}", 0.95 < min(e) and max(e) < 1.05)
    one = nvf.model_noise(np.full(len(x), 6500.0), pix["quad"], nvf.CONFIG)
    q = [q for q in C["geo_pauses"] if q["seconds"] >= 12]
    e = [r["ratio"] / np.sqrt(1 + (0.02 * r["seconds"]) ** 2 / 2 / (one ** 2 * 0.012 / r["seconds"])) for r in q]
    check(f"GeoSnap with pauses, 12 to {q[-1]['seconds']:.0f} s: over prediction {min(e):.3f} to {max(e):.3f}, largest ratio {max(r['ratio'] for r in q):.1f}",
          0.9 < min(e) and max(e) < 1.1)
    for k in ("geo_single", "geo_nod"):
        v = [q["ratio"] for q in C[k]]
        check(f"{k}: ratio {min(v):.3f} to {max(v):.3f}", 0.95 < min(v) and max(v) < 1.05)
    # one pixel in twenty wanders in the darks and in the nods; leaving out a tenth must take them all away
    wild = RNG.random(len(x)) < 0.05
    for name in ("nod", "dark"):
        f = f"{work}/geo/out/samples_{name}.npz"
        os.chmod(f, 0o644)
        z = dict(np.load(f))
        walk = np.cumsum(RNG.normal(0, 0.8, (len(z["v"]), wild.sum())), axis=0)
        z["v"][:, wild] += walk.astype(z["v"].dtype)
        np.savez(f, **z)
    with open(f"{work}/config2.json", "w") as fh:
        json.dump({**cfg, "mask_percent": [0, 10]}, fh)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "noise_vs_time.py"), "masked", "--config", f"{work}/config2.json"], check=True,
                   stdout=subprocess.DEVNULL)
    M = {}
    with open(f"{work}/out/noise_vs_time_masked.csv", newline="") as fh:
        for q in csv.DictReader(fh):
            if q["kind"] == "geo_nod":
                M.setdefault(float(q["masked_percent"]), []).append(float(q["ratio_all"]))
    check(f"masked: noise with outliers up to {max(M[0.0]):.2f} before, {min(M[10.0]):.3f} to {max(M[10.0]):.3f} after",
          max(M[0.0]) > 1.2 and 0.95 < min(M[10.0]) and max(M[10.0]) < 1.05)
    # low gain, from samples: 200 ms frames averaged in pairs, white noise of 5.5 ADU per frame and a drift of 0.01 ADU/s per pixel
    lx = pix["xy"][nvf.unclipped({"badpix": gc["badpix"], "clip_bit": 1}, pix["xy"])]
    v = 8000 + RNG.standard_normal((1500, len(lx))) * 5.5 / np.sqrt(2) + np.arange(1500)[:, None] * 0.4 * RNG.normal(0, 0.01, len(lx))
    np.savez(f"{work}/out/samples_low_00001.npz", v=v.astype(np.float32), t=(np.arange(1500) + 0.5) * 0.4, dt=0.4, coadd=2, quad=np.ones(len(lx), int), lost=0)
    with open(f"{work}/config3.json", "w") as fh:
        json.dump({**cfg, "lowgain": {"low": {"label": "", "files": [[1, 2]]}}, "lowgain_stars": []}, fh)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "noise_vs_time.py"), "lowgain", "--config", f"{work}/config3.json"], check=True, stdout=subprocess.DEVNULL)
    with open(f"{work}/out/noise_vs_time_lowgain.csv", newline="") as fh:
        e = [float(q["ratio"]) / np.sqrt(1 + (0.01 * float(q["seconds"])) ** 2 / 2 / (5.5 ** 2 * 0.2 / float(q["seconds"]))) for q in csv.DictReader(fh)]
    check(f"low gain: over prediction {min(e):.3f} to {max(e):.3f}", 0.95 < min(e) and max(e) < 1.05)
    # the region mask: one strip of the detector drifts strongly in low gain and must not count once it is masked;
    # with calibration, the ideal is the model noise
    strip = (lx[:, 0] % 20) < 13
    v[:, strip] += np.arange(1500)[:, None] * 0.4 * RNG.normal(0, 0.5, strip.sum())
    np.savez(f"{work}/out/samples_low_00001.npz", v=v.astype(np.float32), t=(np.arange(1500) + 0.5) * 0.4, dt=0.4, coadd=2, quad=np.ones(len(lx), int), lost=0)
    np.savez(f"{work}/region.npz", full=np.tile((np.arange(2048) % 20 < 13).astype(np.uint8) * 8, (2048, 1)))
    gain, read = 200.0, 300.0                                # 5.5 ADU per frame at 8000 ADU above zero
    sig = (5.5 ** 2 - (read / gain) ** 2) * gain
    np.savez(f"{work}/calib.npz", gain=[gain] * 4, read_noise=[read] * 4, zero=np.full((2048, 2048), 8000 - sig))
    c3 = {**cfg, "lowgain": {"low": {"label": "", "files": [[1, 2]]}}, "lowgain_stars": []}
    E = {}
    for name, extra in (("no mask", {}), ("mask", dict(region_mask=f"{work}/region.npz")),
                        ("mask, calibrated", dict(region_mask=f"{work}/region.npz", lowgain_calib=f"{work}/calib.npz"))):
        with open(f"{work}/config4.json", "w") as fh:
            json.dump({**c3, **extra}, fh)
        subprocess.run([sys.executable, os.path.join(HERE, "..", "noise_vs_time.py"), "lowgain", "--config", f"{work}/config4.json"], check=True, stdout=subprocess.DEVNULL)
        with open(f"{work}/out/noise_vs_time_lowgain.csv", newline="") as fh:
            E[name] = [float(q["ratio"]) / np.sqrt(1 + (0.01 * float(q["seconds"])) ** 2 / 2 / (5.5 ** 2 * 0.2 / float(q["seconds"]))) for q in csv.DictReader(fh)]
    for name in ("mask", "mask, calibrated"):
        check(f"region, {name}: over prediction {min(E[name]):.3f} to {max(E[name]):.3f} (without the mask up to {max(E['no mask']):.2f})",
              0.95 < min(E[name]) and max(E[name]) < 1.05 and max(E["no mask"]) > 1.05)
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2 or os.path.exists(sys.argv[1]):
        sys.exit("usage: check_noise_vs_time.py WORK_DIR (a folder that does not exist yet)")
    sys.exit(main(os.path.abspath(sys.argv[1])))
