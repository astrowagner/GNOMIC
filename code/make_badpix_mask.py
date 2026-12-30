#!/usr/bin/env python3
"""Make a GNOMIC master dark, noise map and bit-flag bad-pixel mask from one night's darks.

Reads only. Every product goes into a new output folder, and the run stops if any product
exists already.

Usage
-----
    python3 make_badpix_mask.py --tag UT20261219 \\
        --darks folder=UT20261218,kind=DARK,ut=20261219,files=1-66 \\
        --long-darks folder=DARKS_UT20261218/raw,kind=,ut=20261218 \\
        --sky folder=UT20261218,kind=SCIENCE,target=Procyon,files=1484-1523 \\
        --compare /Volumes/RAID64TB/GNOMIC/data/old/COLD_TEST_20261216/reduction/calib/master_badpix.fits \\
        --workers 24

A file set is ``key=value`` pairs: ``folder`` (relative to ``--data-root``), ``kind`` (empty for
names without one), ``target``, ``ut`` and ``files`` (first-last file numbers). ``--darks`` are
the darks at the science frames' EXPTIME and FRAMETIM; ``--long-darks`` (optional) a longer
exposure, for HOT; ``--sky`` (optional) science files at more than one nod position, for
LOW_RESP and HIGH_RESP: the sky is the per-pixel ``--sky-percentile`` (default 20) over the
files' mean frames, which leaves out a star that covers a pixel in fewer than 80% of them. The
response is judged only inside the lit field, ``--lit-margin`` px back from its edge, where the
sky is below ``--sky-sat-adu`` (``badpix.lit_field``). ``--open-sky`` (optional) are files without field
stops, for the response where ``--sky`` cannot judge it. ``--stuck-adu`` (optional) masks every pixel with a higher dark. ``--outside`` (optional) is an earlier
DETECTOR_XY mask whose flags are kept outside the region that the darks cover. The flags and thresholds are in ``gnomic_reduce.badpix``.

Outputs (in ``--out``, default ``<out root>/calib_<tag>``)
------------------------------------------------------------
gnomic_master_dark_<tag>.fits, gnomic_noise_<tag>.fits
    Median over the dark files of each file's per-pixel mean and temporal standard deviation,
    ADU, detector X/Y (float32, 2048 x 2048, NaN outside a subframe). The noise is per saved image:
    single frames, or coadds of GCOADD frames (card GCOADD).
gnomic_badpix_<tag>.fits
    The bit mask, uint16, detector X/Y, 0 = good; header cards name every bit and threshold.
gnomic_badpix_<tag>_array.fits, gnomic_master_dark_<tag>_array.fits
    The same mask and dark in the cold-test array layout, which readfits' Load mask reads. The mask has the
    CLIPADU card: a pixel with LOW_CLIP alone is bad only in a frame that reads less than this there.
badpix_counts_<tag>.csv, badpix_compare_<tag>.csv
    Share of pixels per flag and quadrant; flag-by-flag comparison with ``--compare``.
badpix_<tag>.png
    Master dark, noise, the mask and the per-flag shares.
badpix_<tag>.json, inputs_<tag>.csv, MD5SUMS_<tag>.txt
    Thresholds and files used, the input files' header values, and every product's MD5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce import __version__, badpix, calib, inventory  # noqa: E402
from gnomic_reduce.config import MAX_WORKERS  # noqa: E402
from gnomic_reduce.layout import detector_to_array, array_to_detector  # noqa: E402


def parse_set(text: str, data_root: str, workers: int) -> Dict:
    """Turn a file-set argument into inventory settings.

    Parameters
    ----------
    text : str
        ``key=value`` pairs separated by commas, e.g. ``folder=UT20261218,kind=DARK,files=1-66``.
    data_root : str
        Raw-data root.
    workers : int
        Worker processes for reading headers.

    Returns
    -------
    st : dict
        Settings for ``inventory.build``. ``target`` and ``ut`` are None (any) unless given.
    """
    st = {"data_root": data_root, "folder": "", "kind": "", "target": None, "ut": None,
          "files": None, "exclude": [], "workers": workers}
    for part in text.split(","):
        k, _, v = part.partition("=")
        k = k.strip()
        if k == "files":
            a, _, b = v.partition("-")
            st["files"] = [int(a), int(b or a)]
        elif k in ("folder", "kind", "target", "ut"):
            st[k] = v.strip()
        else:
            raise SystemExit(f"unknown key {k!r} in {text!r}")
    return st


def log(msg: str) -> None:
    """Print a time-stamped line.

    Parameters
    ----------
    msg : str
        Message.

    Returns
    -------
    None
        Printed, flushed.
    """
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def saved_stats(folder: str, name: str, n: int) -> Optional[Dict]:
    """Open an earlier run's per-file statistics.

    Parameters
    ----------
    folder : str
        Its ``work_<tag>`` folder.
    name : str
        Set name.
    n : int
        Files in the set; the earlier run must have read the same ones.

    Returns
    -------
    stats : dict or None
        As from ``calib.file_stats``, without ``max_raw``; None when the folder does not hold this set at this size.
    """
    paths = [os.path.join(folder, f"{name}_{k}.f32") for k in ("mean", "std")]
    if not all(os.path.isfile(p) and os.path.getsize(p) == n * 2048 * 2048 * 4 for p in paths):
        return None
    mean, std = (np.memmap(p, np.float32, "r", shape=(n, 2048, 2048)) for p in paths)
    return {"mean": mean, "std": std, "n": [0] * n, "max_raw": [0] * n,
            "status": ["ok" if np.isfinite(mean[i, ::64, ::64]).any() else "no data" for i in range(n)]}


def stack_set(name: str, spec: Optional[str], a, work: str) -> Optional[Dict]:
    """Read one file set and take its per-file statistics.

    Parameters
    ----------
    name : str
        Set name, for memmap names and logs.
    spec : str or None
        File-set argument; None skips the set.
    a : argparse.Namespace
        Command-line arguments (``data_root``, ``workers``, ``max_frames``).
    work : str
        Work folder.

    Returns
    -------
    res : dict or None
        ``files`` (FileInfo list), ``stats`` (``calib.file_stats`` result) and ``exptime_s``.
    """
    if not spec:
        return None
    st = parse_set(spec, a.data_root, a.workers)
    files = inventory.build(st, log=log)
    log(f"{name}: {len(files)} files, EXPTIME {files[0].exptime_s} s, FRAMETIM {files[0].frametime_s} s, "
        f"{files[0].nframes} images of {files[0].gcoadd} frame(s) each; reading up to {a.max_frames or 'all'} images per file")
    stats = saved_stats(a.stats_from, name, len(files)) if a.stats_from else None
    if stats:
        log(f"{name}: per-file statistics taken from {a.stats_from}")
    else:
        stats = calib.file_stats([f.path for f in files], work, name, a.workers, a.max_frames, log=log)
    bad = [f.name for f, s in zip(files, stats["status"]) if s != "ok"]
    if bad:
        log(f"{name}: {len(bad)} files failed: {bad[:5]}")
    return {"files": files, "stats": stats, "exptime_s": files[0].exptime_s, "spec": spec,
            "ok_rows": [i for i, s in enumerate(stats["status"]) if s == "ok"]}


def md5(path: str) -> str:
    """MD5 of a file.

    Parameters
    ----------
    path : str
        File.

    Returns
    -------
    hex : str
        Hex digest.
    """
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def figure(path: str, dark, noise, bits, rows, tag: str) -> None:
    """Draw the check figure.

    Parameters
    ----------
    path : str
        PNG path; must not exist.
    dark, noise : ndarray, shape (2048, 2048)
        Master dark and noise, ADU.
    bits : ndarray of uint16, shape (2048, 2048)
        Bit mask.
    rows : list of dict
        ``badpix.counts`` rows.
    tag : str
        Night tag for the titles.

    Returns
    -------
    None
        A 2 x 2 figure at page width: master dark (Inferno), noise (Inferno), each bad pixel's
        lowest set flag (Viridis, one color per flag, keyed), and a bar chart of the share of
        pixels per flag and quadrant (Viridis, one shade per quadrant, keyed), all in detector
        X/Y with Y up.
    """
    from gnomic_reduce.figures import robust_limits, style
    plt = style()
    import matplotlib.colors as mcolors
    if os.path.exists(path):
        raise FileExistsError(path)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    seen = np.isfinite(noise) & (noise > 0)                  # a subframe fills part of the detector only
    ys, xs = (np.nonzero(seen.any(axis=a))[0] for a in (1, 0))
    for ax, img, title, lab in ((axs[0, 0], dark, f"Master Dark, {tag}", "Counts (ADU)"),
                                (axs[0, 1], noise, f"Temporal Noise, {tag}", "Noise (ADU)")):
        vmin, vmax = robust_limits(img, 1, 99)
        im = ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, shrink=0.8, label=lab)
        ax.set_title(title)
    names = list(badpix.BITS)
    first = np.zeros(bits.shape, np.int16)
    for k, n in reversed(list(enumerate(names, 1))):
        first[(bits & badpix.BITS[n]) != 0] = k
    cmap = mcolors.ListedColormap(["#ffffff"] + [plt.get_cmap("viridis")(i / (len(names) - 1)) for i in range(len(names))])
    im = axs[1, 0].imshow(first, cmap=cmap, vmin=-0.5, vmax=len(names) + 0.5)
    cb = fig.colorbar(im, ax=axs[1, 0], shrink=0.8, ticks=range(len(names) + 1))
    cb.ax.set_yticklabels(["Good"] + [n.replace("_", " ").title() for n in names])
    axs[1, 0].set_title("Bad Pixels (Lowest Flag)")
    for ax in (axs[0, 0], axs[0, 1], axs[1, 0]):
        ax.set_xlabel("Detector X (px)")
        ax.set_ylabel("Detector Y (px)")
        if len(xs):
            ax.set(xlim=(xs[0], xs[-1] + 1), ylim=(ys[0], ys[-1] + 1))
    ax = axs[1, 1]
    flags = [r for r in rows if r["flag"] != "ANY"]
    x = np.arange(len(flags))
    for j, qq in enumerate((1, 2, 5, 6)):
        ax.bar(x + (j - 1.5) * 0.2, [r[f"pct_Q{qq}"] for r in flags], 0.2,
               color=plt.get_cmap("viridis")(j / 3), label=f"Q{qq}", hatch=["", "//", "..", "xx"][j],
               edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([r["flag"].replace("_", " ").title() for r in flags], rotation=45, ha="right")
    ax.set_ylabel("Pixels Flagged (%)")
    anyr = [r for r in rows if r["flag"] == "ANY"][0]
    ax.set_title(f"Flags by Quadrant (Any Flag {anyr['pct_all']:.1f}%)")
    ax.legend(ncol=2)
    fig.savefig(path)
    plt.close(fig)


def main(argv: List[str]) -> int:
    """Run the command.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 when a product exists already.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--darks", required=True)
    ap.add_argument("--long-darks")
    ap.add_argument("--sky")
    ap.add_argument("--open-sky")
    ap.add_argument("--stats-from", help="work folder of an earlier run on the same file sets, to save reading them again")
    ap.add_argument("--outside")
    ap.add_argument("--low-resp", type=float, default=0.5)
    ap.add_argument("--high-resp", type=float, default=1.5)
    ap.add_argument("--clip-adu", type=float, default=100.0, help="CLIPADU card of the array mask")
    ap.add_argument("--compare")
    ap.add_argument("--data-root", default="/Volumes/RAID64TB/GNOMIC/data")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--max-frames", type=int, default=100, help="images read per file (0 = all)")
    ap.add_argument("--nsig", type=float, default=5.0)
    ap.add_argument("--high-dark-adu", type=float, default=8000.0,
                    help="HIGH_DARK cut where the sky is unknown, or everywhere with --high-dark-rule fixed")
    ap.add_argument("--high-dark-rule", choices=("headroom", "fixed"), default="headroom",
                    help="headroom: flag where dark + --headroom x local sky signal reaches --full-scale-adu")
    ap.add_argument("--headroom", type=float, default=1.5, help="sky signal multiple that must fit under full scale")
    ap.add_argument("--stuck-adu", type=float, help="HIGH_DARK also wherever the dark is above this, ADU (default: rule not used)")
    ap.add_argument("--full-scale-adu", type=float, default=16382.5, help="top of the ADC range")
    ap.add_argument("--hot-rate", type=float, default=3e4)
    ap.add_argument("--lit-frac", type=float, default=0.5,
                    help="response judged where the sky's block median reaches this share of its median")
    ap.add_argument("--lit-margin", type=float, default=32.0, help="pixels kept back from the lit field's edge")
    ap.add_argument("--sky-sat-adu", type=float, default=11000.0, help="sky at or above this is saturated (not judged)")
    ap.add_argument("--sky-percentile", type=float, default=20.0,
                    help="per-pixel percentile over the sky files' means (leaves out stars that nod)")
    a = ap.parse_args(argv)
    a.workers = max(1, min(a.workers, MAX_WORKERS))
    a.max_frames = a.max_frames or None
    out = os.path.abspath(a.out or os.path.join(os.path.dirname(os.path.abspath(a.data_root)), "reduction",
                                                f"calib_{a.tag}"))
    t = a.tag
    names = {"dark": f"gnomic_master_dark_{t}.fits", "noise": f"gnomic_noise_{t}.fits",
             "dark_a": f"gnomic_master_dark_{t}_array.fits", "bits": f"gnomic_badpix_{t}.fits", "bits_a": f"gnomic_badpix_{t}_array.fits",
             "counts": f"badpix_counts_{t}.csv", "compare": f"badpix_compare_{t}.csv",
             "png": f"badpix_{t}.png", "json": f"badpix_{t}.json", "inputs": f"inputs_{t}.csv",
             "md5": f"MD5SUMS_{t}.txt"}
    os.makedirs(out, exist_ok=True)
    exists = [n for n in names.values() if os.path.exists(os.path.join(out, n))]
    if exists:
        print(f"products exist in {out}: {exists}; nothing written", file=sys.stderr)
        return 2
    work = os.path.join(out, f"work_{t}")
    os.makedirs(work, exist_ok=False)
    log(f"output {out}")

    d = stack_set("darks", a.darks, a, work)
    rows = d["ok_rows"]
    s = d["stats"]
    dark = calib.nanmedian_rows(s["mean"], rows)
    noise = calib.nanmedian_rows(s["std"], rows)
    third = max(1, len(rows) // 3)
    early = calib.nanmedian_rows(s["mean"], rows[:third]) if len(rows) >= 3 else None
    late = calib.nanmedian_rows(s["mean"], rows[-third:]) if len(rows) >= 3 else None
    ld = stack_set("long_darks", a.long_darks, a, work)
    long_dark = calib.nanmedian_rows(ld["stats"]["mean"], ld["ok_rows"]) if ld else None
    sk = stack_set("sky", a.sky, a, work)
    sky = calib.nanpercentile_rows(sk["stats"]["mean"], sk["ok_rows"], a.sky_percentile) if sk else None
    op = stack_set("open_sky", a.open_sky, a, work)
    open_sky = calib.nanpercentile_rows(op["stats"]["mean"], op["ok_rows"], a.sky_percentile) if op else None
    log("flags")
    res = badpix.make_mask(dark, noise, early, late, long_dark, d["exptime_s"],
                           ld["exptime_s"] if ld else 0.0, sky, high_dark_adu=a.high_dark_adu,
                           hot_rate=a.hot_rate, nsig=a.nsig, lit_frac=a.lit_frac, lit_margin=a.lit_margin,
                           sky_sat_adu=a.sky_sat_adu,
                           headroom=a.headroom if a.high_dark_rule == "headroom" else None,
                           full_scale_adu=a.full_scale_adu, low_resp=a.low_resp, high_resp=a.high_resp,
                           open_sky=open_sky, stuck_adu=a.stuck_adu)
    hd = res["thresholds"]["HIGH_DARK"]
    if hd["rule"] == "headroom":
        log(f"HIGH_DARK by headroom (dark + {hd['headroom']} x sky signal >= {hd['full_scale_adu']} ADU) where the "
            f"sky is known ({hd['pct_sky_known']:.1f}% of the detector), dark > {hd['fixed_adu_where_sky_unknown']:.0f} "
            f"ADU elsewhere: {hd['pct_flagged']:.2f}% flagged (the fixed cut alone: {hd['pct_fixed_rule_would_flag']:.2f}%)")
    else:
        log(f"HIGH_DARK by the fixed cut, dark > {hd['adu']:.0f} ADU")
    if a.stuck_adu is not None:
        log(f"HIGH_DARK also above {a.stuck_adu:.0f} ADU everywhere: {hd['n_stuck_only']} pixels more")
    if res["lit"] is not None:
        log(f"response flags judged on {100 * res['lit'].mean():.1f}% of the detector (lit, unsaturated, "
            f"{a.lit_margin:.0f} px from the field's edge)")
    bits = res["bits"]
    seen = np.isfinite(dark)
    if a.outside:
        if str(fits.getheader(a.outside).get("ARRANGE", "")).strip() != "DETECTOR_XY":
            raise SystemExit(f"{a.outside}: not a DETECTOR_XY mask")
        bits[~seen] = fits.getdata(a.outside).astype(np.uint16)[~seen]
        log(f"outside the darks' region ({100 * (~seen).mean():.1f}% of the detector) the flags are those of {a.outside}")

    def head(h: fits.Header, layout: str) -> fits.Header:
        """Add the mask's description cards to a header (``layout`` names the arrangement)."""
        h["ARRANGE"] = (layout, "DETECTOR_XY: D[Y,X]; ASSEMBLED: array A")
        h["MASKTAG"] = t
        h["GOODVAL"] = (0, "0 = good; bits below")
        for n, b in badpix.BITS.items():
            h[f"BIT{b}"] = (n, ("skipped: " + res["skipped"][n])[:44] if n in res["skipped"] else "flag")
        h["NSIG"] = a.nsig
        h["HDARKADU"] = a.high_dark_adu
        h["HDARKRUL"] = (a.high_dark_rule, "HIGH_DARK rule: headroom or fixed")
        h["HEADROOM"] = (a.headroom, "HIGH_DARK: sky signal multiple under full scale")
        h["FULLSCAL"] = (a.full_scale_adu, "HIGH_DARK: top of the ADC range, ADU")
        h["STUCKADU"] = (a.stuck_adu or 0, "HIGH_DARK: also above this dark, ADU (0 = not used)")
        h["HOTRATE"] = a.hot_rate
        h["SKYPCT"] = (a.sky_percentile, "sky percentile (response flags)")
        h["MAXFRAME"] = (a.max_frames or 0, "frames read per file (0 = all)")
        h["OUTMASK"] = (os.path.basename(a.outside) if a.outside else "", "flags outside the darks' region")
        h["GREDVER"] = __version__
        return h

    hd = fits.Header()
    hd["BUNIT"] = "ADU"
    hd["ARRANGE"] = "DETECTOR_XY"
    hd["NFILES"] = len(rows)
    hd["EXPTIME"] = d["exptime_s"]
    hd["FRAMETIM"] = d["files"][0].frametime_s
    hd["GCOADD"] = (d["files"][0].gcoadd, "frames averaged in each saved image")
    fits.PrimaryHDU(dark.astype(np.float32), header=hd).writeto(os.path.join(out, names["dark"]))
    ha = hd.copy()
    ha["ARRANGE"] = "ASSEMBLED"
    fits.PrimaryHDU(np.ascontiguousarray(detector_to_array(dark.astype(np.float32))), header=ha).writeto(
        os.path.join(out, names["dark_a"]))
    fits.PrimaryHDU(noise.astype(np.float32), header=hd).writeto(os.path.join(out, names["noise"]))
    fits.PrimaryHDU(bits, header=head(fits.Header(), "DETECTOR_XY")).writeto(os.path.join(out, names["bits"]))
    hb = head(fits.Header(), "ASSEMBLED")
    hb["CLIPADU"] = (a.clip_adu, "LOW_CLIP alone is bad only below this, ADU")
    fits.PrimaryHDU(np.ascontiguousarray(detector_to_array(bits)), header=hb).writeto(
        os.path.join(out, names["bits_a"]))

    import csv
    crow = badpix.counts(bits)
    with open(os.path.join(out, names["counts"]), "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(crow[0]))
        w.writeheader()
        w.writerows(crow)
    cmp_rows = None
    if a.compare:
        old_a = fits.getdata(a.compare).astype(np.uint16)
        cmp_rows = badpix.compare(bits, np.ascontiguousarray(array_to_detector(old_a)))
        with open(os.path.join(out, names["compare"]), "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cmp_rows[0]))
            w.writeheader()
            w.writerows(cmp_rows)
    figure(os.path.join(out, names["png"]), dark, noise, bits, crow, t)
    used = {k: [f.name for f in v["files"]] for k, v in (("darks", d), ("long_darks", ld), ("sky", sk), ("open_sky", op)) if v}
    with open(os.path.join(out, names["json"]), "x") as fh:
        json.dump({"tag": t, "thresholds": res["thresholds"], "skipped": res["skipped"],
                   "counts": crow, "compare": cmp_rows, "compare_file": a.compare, "files": used,
                   "specs": {k: v["spec"] for k, v in (("darks", d), ("long_darks", ld), ("sky", sk), ("open_sky", op)) if v},
                   "max_frames": a.max_frames, "sky_percentile": a.sky_percentile, "version": __version__, "argv": sys.argv}, fh, indent=1)
    allf = [f for v in (d, ld, sk, op) if v for f in v["files"]]
    inventory.write_table(os.path.join(out, names["inputs"]), allf)
    with open(os.path.join(out, names["md5"]), "x") as fh:
        for k, n in names.items():
            if k != "md5" and os.path.exists(os.path.join(out, n)):
                fh.write(f"{md5(os.path.join(out, n))}  {n}\n")
    anyr = [r for r in crow if r["flag"] == "ANY"][0]
    log(f"done: {anyr['pct_all']:.2f}% of pixels flagged; {out}")
    log(f"the work folder {work} holds per-file memmaps and can be moved to _to_delete after checking")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
