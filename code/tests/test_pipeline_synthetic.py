#!/usr/bin/env python3
"""End-to-end test of make_badpix_mask.py and reduce-gnomic on a synthetic GNOMIC night.

Usage
-----
    python3 tests/test_pipeline_synthetic.py [WORK_DIR]

Checks (each prints ``ok`` or stops with an AssertionError):

1. Layout: the synthetic writer's raw layout inverts ``layout.raw_to_detector``.
2. Bad-pixel mask: each injected kind is found by its flag, with few false flags.
3. Reduction: two nod positions at the injected star positions; computed angles equal the
   headers' (astropy apparent sidereal time) within 0.05 deg; binned angles equal the injected
   ones; median PSF centered at (radius - 0.5, radius - 0.5) within 0.05 px; companion recovered
   by classical ADI at the injected position with S/N above 5.
4. Faults: angles of the wrong sign lose the companion; a second run into the same folder is
   refused; an unknown setting is refused; the data folder is unchanged.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from astropy.io import fits
from scipy import ndimage, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import synthetic  # noqa: E402
from gnomic_reduce import layout  # noqa: E402
from gnomic_reduce.cli import main as cli_main  # noqa: E402


def tree_md5(root):
    """MD5 of every file under a folder.

    Parameters
    ----------
    root : str
        Folder.

    Returns
    -------
    hashes : dict
        Relative path to MD5.
    """
    out = {}
    for d, _, ns in os.walk(root):
        for n in ns:
            p = os.path.join(d, n)
            out[os.path.relpath(p, root)] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def gauss_fit_center(img, x0, y0, half=12):
    """Center of a star from a 2D Gaussian fit.

    Parameters
    ----------
    img : ndarray
        Image.
    x0, y0 : float
        First guess, pixels.
    half : int, default 12
        Half size of the fitted box.

    Returns
    -------
    xc, yc : float
        Fitted center, pixels (array index coordinates).
    """
    xi, yi = int(round(x0)), int(round(y0))
    box = img[yi - half:yi + half + 1, xi - half:xi + half + 1]
    yy, xx = np.mgrid[yi - half:yi + half + 1, xi - half:xi + half + 1]
    ok = np.isfinite(box)

    def model(p):
        """Circular Gaussian plus constant at the box's pixels."""
        a, xc, yc, s, b = p
        return a * np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2 * s * s)) + b

    p, _ = optimize.leastsq(lambda p: (model(p) - box)[ok], [np.nanmax(box), x0, y0, 3.0, 0.0])
    return float(p[1]), float(p[2])


def derotate(img, ang, c):
    """Rotate an image so that a source at detector angle th + ang returns to th.

    Parameters
    ----------
    img : ndarray, shape (n, n)
        Image, x to the right and y up.
    ang : float
        Angle to remove, degrees (counterclockwise positive).
    c : float
        Rotation center in both axes, pixels.

    Returns
    -------
    out : ndarray, shape (n, n)
        out at vector v from the center is img at v rotated by +ang (cubic spline, NaN as 0).
    """
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    dx, dy = xx - c, yy - c
    a = np.radians(ang)
    sx = c + dx * np.cos(a) - dy * np.sin(a)
    sy = c + dx * np.sin(a) + dy * np.cos(a)
    return ndimage.map_coordinates(np.nan_to_num(img), [sy, sx], order=3, cval=0.0)


def cadi_snr(cube, angles, c, x, y, fwhm):
    """Classical ADI and the aperture S/N at one position.

    Parameters
    ----------
    cube : ndarray, shape (m, n, n)
        Centered frames.
    angles : ndarray, shape (m,)
        Angle of each frame, degrees.
    c : float
        Star position in both axes.
    x, y : float
        Test position.
    fwhm : float
        PSF FWHM, pixels (aperture radius fwhm / 2).

    Returns
    -------
    snr : float
        Aperture sum at (x, y) over the standard deviation of the sums in apertures spaced
        one FWHM apart around the same separation (the test position's neighbors left out).
    img : ndarray
        The ADI image (median of the derotated, median-subtracted frames).
    """
    med = np.nanmedian(cube, axis=0)
    resid = np.stack([derotate(f - med, a, c) for f, a in zip(cube, angles)])
    img = np.median(resid, axis=0)
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    r_ap = fwhm / 2.0

    def ap(px, py):
        """Sum of the ADI image within the aperture radius of (px, py)."""
        return img[(xx - px) ** 2 + (yy - py) ** 2 <= r_ap ** 2].sum()

    sep = np.hypot(x - c, y - c)
    th0 = np.arctan2(y - c, x - c)
    k = int(2 * np.pi * sep / fwhm)
    sums = [ap(c + sep * np.cos(th0 + 2 * np.pi * j / k), c + sep * np.sin(th0 + 2 * np.pi * j / k)) for j in range(2, k - 1)]
    return float(ap(x, y) / np.std(sums, ddof=1)), img


def main():
    """Run the test.

    Returns
    -------
    None
        Prints each check; an AssertionError stops it.
    """
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="gnomic_reduce_test_")
    data = os.path.join(work, "data")

    rng = np.random.default_rng(3)
    d = rng.integers(0, 16384, (2048, 2048))
    assert np.array_equal(layout.raw_to_detector(synthetic.to_raw(d)), d)
    a = layout.detector_to_array(d)
    assert np.array_equal(layout.array_to_detector(a), d)
    q = layout.quadrant_map()
    assert q[0, 0] == 6 and q[1500, 0] == 5 and q[0, 1500] == 2 and q[1500, 1500] == 1
    print("ok  layout: synthetic raw writer inverts raw_to_detector; A <-> D round trip; quadrants")

    # star finding with a field stop brighter than the star (as on sky, UT 2026-12-19)
    from gnomic_reduce.config import load_settings
    from gnomic_reduce.stars import allowed_region, find_stars
    st0 = load_settings(None, {"n_stars": 1, "star_fwhm_min": 3.0})   # the synthetic stars are 8 px wide
    yy, xx = np.mgrid[0:800, 0:1000]
    lit = (xx - 500) ** 2 + (yy - 400) ** 2 <= 330 ** 2
    img = np.where(lit, 9000.0, 800.0) + rng.normal(0, 20, (800, 1000))
    img += synthetic.gauss(800, 1000, 620.0, 470.0, 8.0, 1500.0)
    img[rng.random(img.shape) < 0.3] = np.nan
    plain = find_stars(img, dict(st0, star_fwhm_min=0))      # the control, without the hot-pixel rule
    reg = find_stars(img, st0, allowed_region(img, st0))
    assert plain and np.hypot(plain[0][0] - 620, plain[0][1] - 470) > 20, plain
    assert reg and np.hypot(reg[0][0] - 620, reg[0][1] - 470) < 1.0, reg
    print(f"ok  star finding: an 8200 ADU field-stop edge beats a 1500 ADU star without the search region "
          f"(found {plain[0][0]:.0f}, {plain[0][1]:.0f}); with it the star is found at {reg[0][0]:.2f}, {reg[0][1]:.2f}")

    # a fixed feature inside the lit field, brighter than the star (as on sky, UT 2026-12-19):
    # the search region cannot exclude it, the median of the sequence removes it
    from gnomic_reduce.stars import sub_background
    fixed = np.where(lit, 9000.0, 800.0) + synthetic.gauss(800, 1000, 380.0, 300.0, 6.0, 4000.0)
    seq, truth = [], []
    for k in range(40):
        sx, sy = 560.0 + 3.0 * k, 420.0 + 1.5 * np.sin(k / 3)        # the star drifts 117 px
        f = fixed * (1 + 0.02 * np.sin(k)) + synthetic.gauss(800, 1000, sx, sy, 8.0, 1500.0)
        seq.append((f + rng.normal(0, 20, f.shape)).astype(np.float32)); truth.append((sx, sy))
    seq = np.array(seq)
    bgm = np.median(seq[rng.choice(40, 20, replace=False)], axis=0)
    reg = allowed_region(np.median(seq, axis=0), st0)
    err_plain, err_bg = [], []
    for k in (0, 13, 27, 39):
        p0 = find_stars(seq[k], st0, reg)[0]
        p1 = find_stars(sub_background(seq[k], bgm, reg), st0, reg)[0]
        err_plain.append(np.hypot(p0[0] - truth[k][0], p0[1] - truth[k][1]))
        err_bg.append(np.hypot(p1[0] - truth[k][0], p1[1] - truth[k][1]))
    assert min(err_plain) > 20, err_plain
    assert max(err_bg) < 1.0, err_bg
    print(f"ok  star finding: a fixed 4000 ADU feature inside the field wins without the sequence median "
          f"(off by {min(err_plain):.0f}-{max(err_plain):.0f} px); minus the median of 20 random coadds the drifting "
          f"star is found within {max(err_bg):.2f} px")

    # apertures by detector Y (SX below DX), whatever their X order; nod positions per aperture
    from gnomic_reduce.stars import aperture_split, find_apertures, nod_positions
    assert abs(aperture_split([580, 575, 1177, 1173, 590, 1180, 849], 60) - 878) < 15
    assert np.isnan(aperture_split([580, 590, 600, 585], 60))
    two = np.full((900, 600), 1000.0) + rng.normal(0, 20, (900, 600))
    two += synthetic.gauss(900, 600, 320.0, 200.0, 8.0, 3000.0) + synthetic.gauss(900, 600, 300.0, 700.0, 8.0, 3000.0)
    fa = find_apertures(two, dict(st0, n_stars=2), np.ones(two.shape, bool), 450.0)
    assert len(fa) == 2 and abs(fa[0][1] - 200) < 1 and abs(fa[1][1] - 700) < 1, fa
    A, B = [(800.0, 580.0, 50, 1), (820.0, 1175.0, 50, 1)], [(1240.0, 578.0, 50, 1), (1262.0, 1177.0, 50, 1)]
    mixed = [B[0], A[1]]                                    # SX at B, DX still at A
    seq_st = [A] * 5 + [B] * 5 + [mixed] * 4 + [A] * 5
    lab, tab = nod_positions(seq_st, [{"t_mid_s": float(k), "offsets": {}} for k in range(19)],
                             {"n_stars": 2, "nod_tol": 15.0, "nod_min_coadds": 3})
    assert lab == [0] * 5 + [1] * 5 + [2] * 4 + [0] * 5, lab
    # good images per aperture: off a main position, at the split line, or too broad are left out
    from gnomic_reduce.stars import aperture_good
    gst = {"n_stars": 2, "nod_tol": 15.0, "pos_tol": 30.0, "main_pos_frac": 0.05, "fwhm_max_ratio": 1.5,
           "split_margin": 40.0, "static_px": 0.1, "static_snr_frac": 0.5}
    def img(x, y, f=8.0, jit=0.5, snr=500.0):
        dx, dy = rng.normal(0, jit, 2)
        return (x + dx, y + dy, snr, 1000.0, f)
    a_ = lambda: [img(800, 580), img(820, 1175)]
    b_ = lambda: [img(1240, 578), img(1262, 1177)]
    seq2 = ([a_() for _ in range(30)] + [b_() for _ in range(30)] + [[img(1050, 610), img(1262, 1177)]]  # SX off
            + [[img(1240, 578), img(475, 880)]]                                     # DX at the split line
            + [[img(1240, 578, 20.0), img(1262, 1177)]] + [[img(800, 580)]]        # SX broad; DX missing
            + [[img(1661.4, 593.1, jit=0.003, snr=180.0), img(1262, 1177)] for _ in range(6)]  # SX: field feature
            + [[img(800, 580, jit=0.003), img(820, 1175)] for _ in range(4)])     # a steady star is still a star
    g2, w2, m2 = aperture_good(seq2, gst, split_y=877.0)
    assert w2[60] == ["position", "ok"] and w2[61] == ["ok", "split"] and w2[62] == ["fwhm", "ok"], w2[60:63]
    assert w2[63] == ["missing", "missing"] and all(w == ["ok", "ok"] for w in w2[:60]), w2
    assert all(w == ["fixed", "ok"] for w in w2[64:70]) and all(w == ["ok", "ok"] for w in w2[70:]), w2[64:]
    assert [len(m) for m in m2] == [2, 2], m2
    # background choice: a time window, a minimum in raw frames, balance before/after
    from gnomic_reduce.background import bg_model, choose_background
    nc = 40
    tt = np.arange(nc) * 30.0                                   # a coadd every 30 s
    fk = np.arange(nc) // 2                                     # two coadds per file
    nodc = (np.arange(nc) // 10) % 2                            # nod every 10 coadds (5 min)
    stc = [[(100.0 + 200 * nodc[q], 100.0, 500, 1000, 8.0)] for q in range(nc)]
    gd = [[True] for _ in range(nc)]
    nfr = np.full(nc, 100)
    base = {"star_mask_radius": 40.0, "bg_min_gap": 1, "bg_n": 0, "bg_balance": False}
    cb = lambda i, **kw: choose_background(i, 0, tt, fk, gd, stc, dict(base, **kw), nfr)
    js = cb(15, bg_window_min=4.0, bg_min_frames=100)           # coadd 15 (nod 1): nod 0 coadds 7-9 and 20-23
    assert sorted(js) == [7, 8, 9, 20, 21, 22, 23], js         # within 4 min, other nod only
    js = cb(15, bg_window_min=1.0, bg_min_frames=1000)          # window empty -> nearest 10 coadds (1000 frames)
    assert len(js) == 10 and set(js) <= set(range(0, 10)) | set(range(20, 30)), js
    js = cb(2, bg_window_min=10.0, bg_min_frames=100, bg_balance=True)   # only later coadds exist: no trimming
    assert all(tt[j] > tt[2] for j in js) and len(js) == 10, js
    ju = cb(25, bg_window_min=6.0, bg_min_frames=100)            # within 6 min: before 13-19, after 30-37
    jb = cb(25, bg_window_min=6.0, bg_min_frames=100, bg_balance=True)
    assert sorted(ju) == list(range(13, 20)) + list(range(30, 38)), ju
    assert sorted(jb) == list(range(13, 20)) + list(range(30, 37)), jb   # the far after-coadd trimmed
    print("ok  background choice: window in minutes, minimum in raw frames when the window is short, "
          "before/after balanced")
    # background model: a x median + b, and PCA of a pattern that varies between coadds
    yy2, xx2 = np.mgrid[0:300, 0:300]
    patt = np.sin(xx2 / 17.0) * np.cos(yy2 / 23.0) * 50
    base_img = 1000 + 0.5 * xx2
    starimg = synthetic.gauss(300, 300, 150.0, 150.0, 8.0, 3000.0)
    amps = np.linspace(-1, 1, 12)
    stk = np.empty((13, 300, 300), np.float32)
    for q, a_ in enumerate(amps):
        stk[q] = base_img + a_ * patt + rng.normal(0, 2, (300, 300))
    stk[12] = 1.3 * base_img + 50 + 0.7 * patt + starimg + rng.normal(0, 2, (300, 300))
    stars_b = [[(40.0, 40.0, 500, 1000, 8.0)]] * 12 + [[(150.0, 150.0, 500, 1000, 8.0)]]
    mst = {"star_mask_radius": 20.0, "radius": 140, "bg_fit_rin": 40.0, "bg_pca_k": 3}
    far_px = synthetic.gauss(300, 300, 150.0, 150.0, 8.0, 1.0) < 1e-3
    res = {}
    for mode in ("median", "scale", "pca"):
        mdl, info = bg_model(12, list(range(12)), 0, stars_b, dict(mst, bg_fit=mode), stk)
        r_ = (stk[12] - mdl)[far_px & (np.hypot(xx2 - 40, yy2 - 40) > 25)]
        res[mode] = (float(np.std(r_)), info)
    assert abs(res["scale"][1]["a"] - 1.3) < 0.02 and abs(res["scale"][1]["b"] - 50) < 15, res["scale"]
    assert res["pca"][0] < 4.0 < res["scale"][0] < res["median"][0], {m: v[0] for m, v in res.items()}
    print(f"ok  background model: residual sigma median {res['median'][0]:.1f}, scale {res['scale'][0]:.1f} "
          f"(a {res['scale'][1]['a']:.3f}), PCA {res['pca'][0]:.2f} ADU (noise 2)")
    print("ok  apertures: SX below DX by detector Y (split found at the gap); the sides nodding at "
          "different times make a nod position of their own")

    t_start = dt.datetime(2026, 12, 19, 6, 30, 0)
    from astropy import units as u
    from astropy.time import Time
    lst_mid = Time(t_start + dt.timedelta(minutes=36), scale="utc").sidereal_time("apparent", longitude=synthetic.LNG * u.deg).hour
    ra_h, dec_d = float(lst_mid), 25.0
    truth = synthetic.make_night(data, ra_h=ra_h, dec_d=dec_d, t_start=t_start)
    rot = truth["pa"][-1][1] - truth["pa"][0][0]
    print(f"    synthetic night: 24 files, field rotation {rot:.1f} deg")
    before = tree_md5(data)

    calib = os.path.join(work, "calib")
    cmd = [sys.executable, os.path.join(CODE, "make_badpix_mask.py"), "--tag", "SYN", "--data-root", data,
           "--darks", "folder=DARKS,kind=DARK,files=1-4", "--long-darks", "folder=DARKS,kind=DARK,files=11-12",
           "--sky", "folder=NIGHT,kind=SCIENCE,target=Synth", "--out", calib, "--workers", "2", "--max-frames", "0"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-800:], p.stderr[-2000:])
    assert p.returncode == 0
    bits = fits.getdata(os.path.join(calib, "gnomic_badpix_SYN.fits"))
    assert fits.getheader(os.path.join(calib, "gnomic_badpix_SYN.fits"))["ARRANGE"] == "DETECTOR_XY"
    assert np.array_equal(layout.array_to_detector(fits.getdata(os.path.join(calib, "gnomic_badpix_SYN_array.fits"))), bits)
    k = truth["kinds"]
    ordinary = ~(k["low_clip"] | k["high_dark"] | k["hot"] | k["noisy"] | k["unstable"])
    # HIGH_DARK: where the sky was read (the subframe), only pixels with no room for the sky are
    # flagged (dark + 1.5 x sky signal of 2700-3700 ADU at full scale: dark above about 10850-12400);
    # elsewhere the fixed 8000 ADU cut
    # judged per 64 x 64 px block: blocks touching the subframe have a known sky; blocks wholly in
    # its lit disk have the full sky signal
    x0, y0, nx, ny = truth["sub"]
    read = np.zeros(bits.shape, bool)
    read[y0:y0 + ny, x0:x0 + nx] = True
    litd = np.zeros(bits.shape, bool)
    litd[y0:y0 + ny, x0:x0 + nx] = truth["lit"]
    blk = lambda m, f: np.repeat(np.repeat(f(m.reshape(32, 64, 32, 64), axis=(1, 3)), 64, 0), 64, 1)
    touched, full_lit = blk(read, np.any), blk(litd, np.all)
    dk = truth["dark"]
    hdb = (bits & 4) != 0
    hd_out = hdb[k["high_dark"] & ~touched].mean()
    hd_full = hdb[k["high_dark"] & full_lit & (dk > 12600)].mean()
    hd_room = hdb[k["high_dark"] & full_lit & (dk < 10700)].mean()
    print(f"    mask: HIGH_DARK where no sky was read {100 * hd_out:.1f}%; in fully lit blocks, of high darks above "
          f"12600 ADU {100 * hd_full:.1f}%, below 10700 ADU {100 * hd_room:.1f}%")
    assert hd_out > 0.99 and hd_full > 0.99 and hd_room < 0.01
    found = {
        "LOW_CLIP": ((bits & 1) != 0)[k["low_clip"]].mean(),
        "HIGH_DARK": hd_out,
        "HOT": ((bits & 8) != 0)[k["hot"]].mean(),
        "NOISY": ((bits & 16) != 0)[k["noisy"]].mean(),
        "UNSTABLE": ((bits & 128) != 0)[k["unstable"]].mean(),
    }
    false_any = (bits != 0)[ordinary].mean()
    resp_false = (((bits & 96) != 0)[y0:y0 + ny, x0:x0 + nx])[ordinary[y0:y0 + ny, x0:x0 + nx]].mean()
    print("    mask: found share per kind", {kk: round(float(v), 4) for kk, v in found.items()},
          f"false flags on ordinary pixels {100 * false_any:.3f}% (response flags in the subframe {100 * resp_false:.3f}%)")
    assert found["LOW_CLIP"] > 0.99 and found["HIGH_DARK"] > 0.99 and found["HOT"] > 0.95
    assert found["NOISY"] > 0.95 and found["UNSTABLE"] > 0.8
    assert false_any < 0.005 and resp_false < 0.005
    print("ok  bad-pixel mask: every injected kind found by its flag; HIGH_DARK by headroom where the sky "
          "was read; under 0.5% false flags")

    ds = {"settings": {
        "data_root": data, "out_root": os.path.join(work, "reduction"), "folder": "NIGHT", "kind": "SCIENCE",
        "target": "Synth", "ut": "20261219", "dark": os.path.join(calib, "gnomic_master_dark_SYN.fits"),
        "badpix": os.path.join(calib, "gnomic_badpix_SYN.fits"), "ra_hours": ra_h, "dec_deg": dec_d, "pa_precess": False,
        "coadd": 10, "n_stars": 2, "star_fwhm_min": 3.0, "radius": 128, "chunk": 16, "prebin": 2, "bg_n": 3, "workers": 2,
        # these noise-free fields are too small for the medians of rows (check_destripe.py tests those)
        "destripe_axes": ""}}
    ds_path = os.path.join(work, "Synth_UT20261219.json")
    json.dump(ds, open(ds_path, "w"))
    assert cli_main([ds_path]) == 0
    out = os.path.join(work, "reduction", "Synth_UT20261219")
    summ = json.load(open(os.path.join(out, "summary.json")))
    nods = summ["nods"]
    for k in range(2):     # each aperture's main positions are the two injected ones
        got = sorted(tuple(m[:2]) for m in summ["main_positions"][k])
        want = sorted(tuple(truth["pos"][j][k]) for j in (0, 1))
        assert len(got) == 2 and all(np.hypot(g[0] - w[0], g[1] - w[1]) < 1.0 for g, w in zip(got, want)), (k, got, want)
    for j in (0, 1):
        t = [t for t in nods if np.hypot(*(np.array(t["s2"]) - truth["pos"][j][1])) < 1.0
             and np.hypot(*(np.array(t["s1"]) - truth["pos"][j][0])) < 1.0]
        assert len(t) == 1 and t[0]["offsets_agree"] == 1.0, nods
    # SX's loop opens at file sx_open_from: those SX images are left out (broad), DX's are all kept
    crow = list(__import__("csv").DictReader(open(os.path.join(out, "coadds.csv"))))
    nfile = {int(r["idx"]): int(r["num"]) for r in crow}
    whys = {int(r["idx"]): json.loads(r["why"]) for r in crow}
    first_open = min(nfile.values()) + truth["sx_open_from"]
    sx_open = [i for i in whys if nfile[i] >= first_open]
    assert sx_open and all(whys[i][0] == "fwhm" for i in sx_open), [whys[i] for i in sx_open]
    assert all(whys[i][0] == "ok" for i in whys if nfile[i] < first_open), whys
    assert all(w[1] == "ok" for w in whys.values()), whys
    assert summ["coadds_used_per_side"]["SX"] == summ["coadds"] - len(sx_open)
    assert summ["coadds_used_per_side"]["DX"] == summ["coadds"]
    assert not set(sx_open) & set(summ["sides"]["SX"]["kept_coadds"])
    print(f"ok  nods and good images: each aperture's 2 main positions at the injected ones; offsets agree; "
          f"SX left out in the {len(sx_open)} coadds after its loop opened (FWHM), DX kept in all {summ['coadds']}")
    chk = summ["angles"]["header_minus_computed"]
    assert chk["max_abs"] < 0.05, chk
    print(f"ok  angles: header (astropy apparent LST) minus computed (reduce_nomic) max |{chk['max_abs']:.4f}| deg")

    r = 128
    for side in ("SX", "DX"):
        pre = os.path.join(out, f"Synth_UT20261219_{side}")
        cube = fits.getdata(pre + "_cube1_align_cen_bin.fits").astype(float)
        ang = fits.getdata(pre + "_angles1_bin.fits").astype(float)
        psf = fits.getdata(pre + "_cube1_align_cen_median_PSF.fits").astype(float)
        xc, yc = gauss_fit_center(psf, r - 0.5, r - 0.5)
        assert abs(xc - (r - 0.5)) < 0.05 and abs(yc - (r - 0.5)) < 0.05, (side, xc, yc)
        rows = list(__import__("csv").DictReader(open(os.path.join(out, "coadds.csv"))))
        kept = summ["sides"][side]["kept_coadds"]
        chunks = summ["sides"][side]["chunks"]
        exp_bins = []
        for c0, c1 in chunks:
            kc = [i for i in kept if c0 <= i <= c1]
            for b in range(0, len(kc), 2):
                exp_bins.append(np.mean([synthetic.parangle(dt.datetime.fromisoformat(rows[i]["t_mid"]), ra_h, dec_d)
                                         for i in kc[b:b + 2]]))
        exp_bins = np.array(exp_bins)
        assert cube.shape[0] == exp_bins.size, (cube.shape, exp_bins.size)
        dmax = np.max(np.abs(ang - exp_bins))
        assert dmax < 0.05, dmax
        sep, pa_sky, _ = truth["companion"]
        th = np.radians(pa_sky)
        cx, cy = r - 0.5 - sep * np.sin(th), r - 0.5 + sep * np.cos(th)
        snr, img = cadi_snr(cube, ang, r - 0.5, cx, cy, truth["fwhm"])
        snr_bad, _ = cadi_snr(cube, -ang, r - 0.5, cx, cy, truth["fwhm"])
        print(f"    {side}: PSF center ({xc:.3f}, {yc:.3f}); binned angles within {dmax:.4f} deg; cADI S/N {snr:.1f} "
              f"(angles of the wrong sign: {snr_bad:.1f})")
        assert snr > 5 and abs(snr_bad) < snr / 10, (snr, snr_bad)
    print("ok  products: PSFs centered within 0.05 px; binned angles exact; companion recovered (S/N > 5), lost with wrong-sign angles")
    assert os.path.exists(os.path.join(out, "Synth_UT20261219_check.png"))
    assert os.path.exists(os.path.join(out, "Synth_UT20261219_SX_frametags1_bin.csv"))
    assert tree_md5(data) == before
    print("ok  data folder unchanged (MD5 of every file)")
    from gnomic_reduce import coadd as _coadd, inventory as _inv
    from gnomic_reduce.config import load_settings as _ls
    stv = _ls(ds_path, {"file_step": 5, "coadds_per_file": 1})
    sel = _inv.select_files(stv)
    assert [int(os.path.basename(x)[-10:-5].lstrip("0") or 0) if x.endswith(".fits") else int(os.path.basename(x)[-13:-8])
            for x in sel] == [1, 6, 11, 16, 21], sel
    plan = _coadd.plan(_inv.build(stv, log=lambda m: None), stv)
    assert len(plan) == 5 and all(r["i0"] == 0 and r["n"] == 10 for r in plan), plan
    print("ok  survey settings: file_step 5 takes files 1, 6, 11, 16, 21; coadds_per_file 1 keeps each file's first coadd")
    assert cli_main([ds_path]) == 2
    assert cli_main([ds_path, "--set", "bg_nn=3"]) == 2
    print("ok  faults: a second run into the same folder and an unknown setting are refused")
    # redo from the background stage: earlier results moved aside (not deleted), the stage rerun
    assert cli_main([ds_path, "--redo-from", "background"]) == 2          # needs --resume
    before_summary = open(os.path.join(out, "summary.json")).read()
    assert cli_main([ds_path, "--resume", "--redo-from", "background", "--stop-after", "background"]) == 0
    prev = [d for d in os.listdir(out) if d.startswith("prev_")]
    assert len(prev) == 1
    pdir = os.path.join(out, prev[0])
    assert open(os.path.join(pdir, "summary.json")).read() == before_summary
    assert os.path.exists(os.path.join(pdir, "work", "state_background.json"))
    assert os.path.exists(os.path.join(pdir, "work", "state_products.json"))
    assert not os.path.exists(os.path.join(out, "summary.json"))
    assert os.path.exists(os.path.join(out, "work", "state_background.json"))
    assert os.path.exists(os.path.join(out, "work", "state_stars.json"))
    assert os.path.exists(os.path.join(out, "inventory.csv"))
    print("ok  redo from background: the later results moved to prev_<UTC>/ intact, background rerun, "
          "stars and inventory kept")
    print("all checks passed; work folder", work)


if __name__ == "__main__":
    main()
