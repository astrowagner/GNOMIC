"""Driver: reduce one GNOMIC dataset from raw files to KLIP-TPE-ready products.

Stages, in order (each writes its state to ``<out>/work/state_<stage>.json``; ``--resume``
skips a stage whose state exists, so a run can continue or be redone from a later stage):

1. ``inventory``   files and header values (``inventory.csv``)
2. ``coadd``       dark-subtracted coadds (``work/coadds.f32``)
3. ``stars``       star images per coadd, their FWHM, which are good per aperture, and nod
                   positions (``nods.csv``)
4. ``angles``      parallactic angle per coadd
5. ``background``  background subtraction, destriping, bad-pixel fill and the cuts
6. ``products``    reduce_nomic's align, center, pre-clean, binning, clean and products per aperture

Then ``coadds.csv`` (one row per coadd, everything the stages decided), ``summary.json``, the
check figure ``<dataset>_check.png`` and ``MD5SUMS.txt``. Nothing in the data folder is written,
and no product is overwritten.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits

from . import __version__, angles, background, coadd, inventory, products, stars, unstable
from .layout import quadrant_map

STAGES = ["inventory", "coadd", "stars", "angles", "background", "products"]


class Log:
    """Time-stamped log to stdout and to a file.

    Parameters
    ----------
    path : str
        Log file, appended to.
    """

    def __init__(self, path: str):
        """Open the log file for appending."""
        self.fh = open(path, "a")

    def __call__(self, msg: str) -> None:
        """Write one line.

        Parameters
        ----------
        msg : str
            Message.

        Returns
        -------
        None
            Printed and appended, flushed.
        """
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


def _save(work: str, stage: str, obj) -> None:
    """Write a stage's state.

    Parameters
    ----------
    work : str
        Work folder.
    stage : str
        Stage name.
    obj : any
        JSON-serializable state.

    Returns
    -------
    None
        ``state_<stage>.json`` is written through a temporary name, so a crash leaves no half
        file.
    """
    p = os.path.join(work, f"state_{stage}.json")
    with open(p + ".part", "w") as fh:
        json.dump(obj, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(p + ".part", p)


def _load(work: str, stage: str):
    """Read a stage's state, or None when the stage has not finished.

    Parameters
    ----------
    work : str
        Work folder.
    stage : str
        Stage name.

    Returns
    -------
    state : any or None
        The saved state.
    """
    p = os.path.join(work, f"state_{stage}.json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def calibration(st: Dict, f0: inventory.FileInfo, log) -> Dict:
    """Load the master dark and the bad-pixel map, cut to the dataset's frame.

    Parameters
    ----------
    st : dict
        Settings ``dark``, ``badpix``, ``badpix_bits``.
    f0 : FileInfo
        A file of the dataset (frame layout).
    log : callable
        Progress output.

    Returns
    -------
    cal : dict
        ``dark`` (float32, frame shape, or None), ``bad`` (bool, frame shape, or None; NaN dark
        pixels count as bad) and ``quads`` (readout quadrant per pixel), all in D.
    """
    sl = (slice(None), slice(None)) if f0.full else (slice(f0.y0, f0.y0 + f0.ny), slice(f0.x0, f0.x0 + f0.nx))
    dark = bad = None
    if st["dark"]:
        h = fits.getheader(st["dark"])
        if str(h.get("ARRANGE", "DETECTOR_XY")).strip() != "DETECTOR_XY":
            raise ValueError(f"{st['dark']}: ARRANGE is {h.get('ARRANGE')}, not DETECTOR_XY")
        dark = fits.getdata(st["dark"]).astype(np.float32)[sl]
        log(f"calib: dark {st['dark']}")
    if st["badpix"]:
        h = fits.getheader(st["badpix"])
        if str(h.get("ARRANGE", "")).strip() not in ("DETECTOR_XY",):
            raise ValueError(f"{st['badpix']}: ARRANGE is {h.get('ARRANGE')}; use the DETECTOR_XY mask "
                             "(gnomic_badpix_<tag>.fits, not the _array copy)")
        bits = fits.getdata(st["badpix"]).astype(np.uint32)[sl]
        bad = (bits & int(st["badpix_bits"])) != 0
        log(f"calib: bad-pixel mask {st['badpix']}: {100 * bad.mean():.2f}% bad")
    if dark is not None:
        nanbad = ~np.isfinite(dark)
        bad = nanbad if bad is None else (bad | nanbad)
        dark = np.where(np.isfinite(dark), dark, 0).astype(np.float32)
    return {"dark": dark, "bad": bad, "quads": quadrant_map()[sl]}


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


def set_aside(out: str, stage: str, log=print) -> str:
    """Move a stage's results and every later one's into a dated folder, so they are redone.

    Parameters
    ----------
    out : str
        The dataset's output folder.
    stage : str
        First stage to redo: "stars", "angles", "background" or "products".
    log : callable, default print
        Progress output.

    Returns
    -------
    dest : str
        ``<out>/prev_<UTC>/``, which receives ``work/state_<stage>.json`` of that stage and the
        later ones and every file at the top of ``out`` except ``run.log``, ``run.lock``,
        ``inventory.csv`` and the ``settings_*.json`` files (``nods.csv``, products, tables, figure and MD5SUMS all come
        from the stars stage or later). Nothing is deleted.
    """
    order = ["stars", "angles", "background", "products"]
    if stage not in order:
        raise ValueError(f"cannot redo from {stage!r}; choose one of {order}")
    dest = os.path.join(out, f"prev_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}")
    os.makedirs(os.path.join(dest, "work"), exist_ok=False)
    moved = []
    for sname in order[order.index(stage):]:
        p = os.path.join(out, "work", f"state_{sname}.json")
        if os.path.exists(p):
            os.replace(p, os.path.join(dest, "work", os.path.basename(p)))
            moved.append(f"work/{os.path.basename(p)}")
    for name in sorted(os.listdir(out)):
        p = os.path.join(out, name)
        if os.path.isfile(p) and name not in ("run.log", "run.lock", "inventory.csv") and not name.startswith("settings_"):
            os.replace(p, os.path.join(dest, name))
            moved.append(name)
    log(f"redo from {stage}: moved {len(moved)} files to {dest}: {moved}")
    return dest


def one_run(out: str):
    """Hold an output folder for this process.

    Parameters
    ----------
    out : str
        The dataset's output folder.

    Returns
    -------
    fh : file object
        Open ``<out>/run.lock`` with an exclusive ``flock``; the folder is held until it is closed or the process ends,
        however it ends. The file stays and does no harm.

    Raises
    ------
    FileExistsError
        When another process holds the folder.
    """
    import fcntl
    path = os.path.join(out, "run.lock")
    fh = open(path, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        who = fh.read().strip()
        fh.close()
        raise FileExistsError(f"{out}: another reduce-gnomic is at work on this dataset ({who or 'process unknown'}); "
                              "let it finish, or stop it first") from None
    except OSError:                                   # a file system without locks
        return fh
    fh.truncate(0)
    fh.write(f"process {os.getpid()}, started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    fh.flush()
    return fh


SEED_FILES = ("state_inventory.json", "state_coadd.json", "state_stars.json", "state_angles.json", "aperture_split.json",
              "bad_frame.npy", "dark_frame.npy", "star_bg.npy", "allowed.npy")


def nod_groups(side: str, use: Sequence[int], x: Sequence[float], mains: Sequence[Sequence[float]], st: Dict,
               log=print, heads: Optional[Sequence[str]] = None) -> List[Tuple[str, List[int]]]:
    """One aperture's coadds, whole or split by nod position.

    Parameters
    ----------
    side : str
        Aperture name.
    use : sequence of int
        Its coadds with a good image, background and angle.
    x : sequence of float
        Its star's X in every coadd, px.
    mains : sequence of [x, y, images]
        Its main positions (``stars.aperture_good``).
    st : dict
        Setting ``split_nods``.
    log : callable, default print
        Progress output.
    heads : sequence of str, optional
        The headers' nod position of this aperture in every coadd ("A" or "B").

    Returns
    -------
    groups : list of (str, list of int)
        ``[(side, use)]``; with ``split_nods``, ``<side>_A`` and ``<side>_B``,
        split halfway between the outermost main positions. A is what the headers call A in most of the
        coadds; without nod cards it is the larger X, as reduce_nomic names a side's two positions.

    Raises
    ------
    ValueError
        With ``split_nods``, when either position has fewer than 2 x ``prebin`` coadds.
    """
    if not st.get("split_nods"):
        return [(side, list(use))]
    xs = [float(m[0]) for m in mains]
    mid = 0.5 * (min(xs) + max(xs))
    a, b = [i for i in use if x[i] >= mid], [i for i in use if x[i] < mid]
    if heads is not None:
        in_a = sum(heads[i] == "A" for i in a) + sum(heads[i] == "B" for i in b)
        in_b = sum(heads[i] == "B" for i in a) + sum(heads[i] == "A" for i in b)
        if in_b > in_a:
            a, b = b, a
        if in_a + in_b:
            log(f"  {side}: {100 * max(in_a, in_b) / (in_a + in_b):.1f}% of the headers' nod positions agree with the star's")
    if min(len(a), len(b)) < 2 * int(st["prebin"]):
        raise ValueError(f"split_nods: {side} has {len(a)} coadds in nod A and {len(b)} in nod B")
    log(f"  {side}: nod A (X about {np.median([x[i] for i in a]):.0f}) {len(a)} coadds, "
        f"nod B (X about {np.median([x[i] for i in b]):.0f}) {len(b)}")
    return [(f"{side}_A", a), (f"{side}_B", b)]


def seed_from_base(base: str, out: str, log=print, st: Optional[Dict] = None) -> List[str]:
    """Start a suffixed output folder from another run's coadds and stars.

    Parameters
    ----------
    base : str
        The output folder of the run to start from (``seed_from``; by default the
        unsuffixed run); its ``work`` must hold ``state_stars.json``.
    out : str
        The new folder; must not exist.
    log : callable, default print
        Progress output.
    st : dict, optional
        Settings; with ``inject``, ``coadds.f32`` is written as an injected copy
        (``inject.build``; the base run must be finished) instead of linked.

    Returns
    -------
    seeded : list of str
        Names placed in ``<out>/work``: ``coadds.f32`` as a symbolic link to the base run's
        (read only here; nothing in this folder writes to it), and copies of the base run's
        ``SEED_FILES`` that exist (the states up to angles and the calibration maps), plus
        ``inventory.csv`` and ``nods.csv`` copied into ``out``. The background and later stages
        then run in ``out``.
    """
    import shutil
    bw = os.path.join(base, "work")
    if not os.path.exists(os.path.join(bw, "state_stars.json")):
        raise FileNotFoundError(f"{bw}/state_stars.json: run the unsuffixed dataset through stars first")
    ow = os.path.join(out, "work")
    os.makedirs(ow)
    if st is not None and st.get("inject"):
        if not os.path.exists(os.path.join(bw, "state_angles.json")):
            raise FileNotFoundError(f"{bw}/state_angles.json: finish the run to inject into first")
        from . import inject
        inject.build(base, ow, st["dataset"], st["sides"][:int(st["n_stars"])], st["inject"], int(st["workers"]), log)
        seeded = ["coadds.f32 (injected copy)", "inject.json"]
    else:
        os.symlink(os.path.realpath(os.path.join(bw, "coadds.f32")), os.path.join(ow, "coadds.f32"))
        seeded = ["coadds.f32 (link)"]
    for f in SEED_FILES:
        if os.path.exists(os.path.join(bw, f)):
            shutil.copy2(os.path.join(bw, f), os.path.join(ow, f))
            seeded.append(f)
    for f in ("inventory.csv", "nods.csv"):
        if os.path.exists(os.path.join(base, f)):
            shutil.copy2(os.path.join(base, f), os.path.join(out, f))
    log(f"seeded from {base}: {', '.join(seeded)}")
    return seeded


def run(st: Dict, resume: bool = False, stop_after: Optional[str] = None, redo_from: Optional[str] = None) -> Dict:
    """Reduce one dataset.

    Parameters
    ----------
    st : dict
        Settings (``config.load_settings``), with ``dataset``.
    resume : bool, default False
        Continue in an existing output folder, skipping finished stages. Without it the run
        stops if the output folder exists. With ``out_suffix``, the output folder is
        ``<dataset><out_suffix>``; when it does not exist yet it is first seeded from the
        unsuffixed run (``seed_from_base``), so the run starts at the first stage after
        ``angles`` that has no state.
    stop_after : str, optional
        Last stage to run (one of ``STAGES``).
    redo_from : str, optional
        With ``resume``: first stage to redo ("stars" or later); its results and the later
        stages' are first moved aside (``set_aside``).

    Returns
    -------
    summary : dict
        What ``summary.json`` holds (or, with ``stop_after``, the state so far).

    Raises
    ------
    FileExistsError
        When the folder exists without ``resume``, is finished, or is in use by another run (``one_run``).
    """
    out = os.path.join(st["out_root"], st["dataset"] + (st.get("out_suffix") or ""))
    work = os.path.join(out, "work")
    seeded = None
    if st.get("out_suffix") and not os.path.exists(out):
        seeded = seed_from_base(os.path.join(st["out_root"], st["dataset"] + (st.get("seed_from") or "")), out, st=st)
    elif os.path.exists(out) and not resume:
        raise FileExistsError(f"{out} exists; use --resume to continue it, or another --set dataset=NAME")
    if os.path.exists(os.path.join(out, "summary.json")) and not redo_from:
        raise FileExistsError(f"{out}/summary.json exists: this dataset is finished")
    if redo_from and not resume:
        raise FileExistsError("--redo-from needs --resume (it continues an existing run)")
    os.makedirs(work, exist_ok=True)
    held = one_run(out)                                # noqa: F841  (released when the run ends)
    log = Log(os.path.join(out, "run.log"))
    log(f"gnomic_reduce {__version__}: {st['dataset']} -> {out}; {st['workers']} workers")
    if seeded:
        log(f"started from {os.path.join(st['out_root'], st['dataset'])}: {', '.join(seeded)}")
    if redo_from:
        set_aside(out, redo_from, log)
    with open(os.path.join(out, f"settings_{time.strftime('%Y%m%dT%H%M%S')}.json"), "x") as fh:
        json.dump({k: v for k, v in st.items()}, fh, indent=1, default=str)

    def done(stage):
        """True when the run should stop after ``stage``."""
        return stop_after == stage

    # 1. inventory
    files_state = _load(work, "inventory")
    if files_state is None:
        files = inventory.build(st, log=log)
        inventory.write_table(os.path.join(out, "inventory.csv"), files)
        _save(work, "inventory", [f.__dict__ for f in files])
    files = [inventory.FileInfo(**d) for d in (files_state or _load(work, "inventory"))]
    f0 = files[0]
    log(f"inventory: {len(files)} files, {f0.nframes} images of {f0.gcoadd} frame(s) each, EXPTIME {f0.exptime_s} s, FRAMETIM "
        f"{f0.frametime_s} s, {'full frames' if f0.full else f'subframe {f0.ny}x{f0.nx} at ({f0.x0}, {f0.y0})'}")
    if done("inventory"):
        return {"stage": "inventory", "files": len(files)}
    cal = calibration(st, f0, log)

    # 2. coadds
    shape = (0, 2048, 2048) if f0.full else (0, f0.ny, f0.nx)
    rows = _load(work, "coadd")
    if rows is None:
        rows = coadd.plan(files, st)
        log(f"coadd: {len(rows)} coadds of up to {st['coadd']} frames")
        _, rows = coadd.run(files, rows, st, work, cal["dark"], cal["bad"], log=log)
        _save(work, "coadd", rows)
    shape = (len(rows),) + shape[1:]
    stack_path = os.path.join(work, "coadds.f32")
    nsat = sum(1 for r in rows if r.get("sat_px", 0) > 0)
    log(f"coadd: {len(rows)} coadds; {nsat} with saturated good pixels (raw >= {st['sat_adu']:.0f} ADU)")
    if done("coadd"):
        return {"stage": "coadd", "coadds": len(rows)}

    # 3. stars and nods
    bad_path = ""
    if cal["bad"] is not None:
        bad_path = os.path.join(work, "bad_frame.npy")
        if not os.path.exists(bad_path):
            np.save(bad_path, cal["bad"])
    sstate = _load(work, "stars")
    if sstate is None:
        opposite = st["star_method"] == "opposite"
        found = stars.run_opposite(stack_path, shape, bad_path, rows, st, log=log) if opposite \
            else stars.run(stack_path, shape, bad_path, st, log=log)
        nod, table = stars.nod_positions(found, rows, st)
        sstate = {"stars": found, "nod": nod, "table": table, "refined": opposite}
        _save(work, "stars", sstate)
        import csv
        with open(os.path.join(out, "nods.csv"), "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]) if table else ["nod"])
            w.writeheader()
            w.writerows(table)
    found, nod, table = sstate["stars"], sstate["nod"], sstate["table"]
    # also for a stars state from before the per-aperture test; made anew until the backgrounds are, so that a seeded folder or
    # --redo-from background takes the present settings
    if "why" not in sstate or _load(work, "background") is None:
        split_y = None
        sp = os.path.join(work, "aperture_split.json")
        if os.path.exists(sp):
            with open(sp) as fh:
                split_y = json.load(fh)["split_y"]
        if not any(len(q) > 4 for s in found for q in s):
            log("stars: this stars state has no FWHM per image (made before it was measured); the FWHM test "
                "is skipped. Redo the stage with --redo-from stars to apply it")
        if not sstate.get("refined") and st["bg_mode"] == "nod":
            found = stars.refine(stack_path, shape, bad_path, found, [r["t_mid_s"] for r in rows], st, split_y, log)
            sstate.update(stars=found, refined=True)
        good, why, mains = stars.aperture_good(found, st, split_y, [r["t_mid_s"] for r in rows])
        sstate.update(good=good, why=why, mains=mains)
        _save(work, "stars", sstate)
    why, mains = sstate["why"], sstate["mains"]
    from collections import Counter
    for k, side in enumerate(st["sides"][:int(st["n_stars"])]):
        fws = [s[k][4] for s, w in zip(found, why) if w[k] == "ok" and len(s[k]) > 4]
        fmed = f", median FWHM {np.nanmedian(fws):.1f} px" if fws else ""
        log(f"stars: {side}: {dict(Counter(w[k] for w in why))}{fmed}; main positions (x, y, images): {mains[k]}")
    nstar = sum(1 for s in found if len(s) >= int(st["n_stars"]) and all(q[2] > 0 for q in s))
    log(f"stars: {nstar}/{len(rows)} coadds with {st['n_stars']} star images; {len(table)} nod positions; "
        f"{sum(1 for x in nod if x < 0)} coadds without a position")
    for t in table:
        nm = st["sides"]
        log(f"  nod {t['nod']}: {t['n_coadds']} coadds, {nm[0]} at {t['s1']}"
            + (f", {nm[1]} at {t['s2']}" if "s2" in t and len(nm) > 1 else "")
            + f", offsets {t['offsets']} ({100 * t['offsets_agree']:.0f}% agree)")
    if st["bg_mode"] == "nod" and any(len(m) < 2 for m in mains):
        log("stars: an aperture has fewer than 2 main positions (no nodding): set bg_mode=spatial "
            "(--set bg_mode=spatial) and --resume")
        return {"stage": "stars", "nods": len(table)}
    if done("stars"):
        return {"stage": "stars", "nods": len(table)}

    # 4. angles
    astate = _load(work, "angles")
    if astate is None:
        check = angles.assign(rows, st)
        astate = {"angles": [[r["angle"], r["angle_src"], r["angle_computed"]] for r in rows], "check": check}
        _save(work, "angles", astate)
    for r, (a, s, c) in zip(rows, astate["angles"]):
        r["angle"], r["angle_src"], r["angle_computed"] = (float("nan") if a is None else a), s, c
    log(f"angles: {astate['check']}")
    if done("angles"):
        return {"stage": "angles", "check": astate["check"]}

    # 5. background and cuts
    bstate = _load(work, "background")
    if bstate is None:
        cut_paths, diag = background.run(stack_path, shape, rows, found, why, cal["bad"], cal["quads"], st, work, log=log,
                                         mains=mains)
        bstate = {"cut_paths": cut_paths, "diag": diag}
        _save(work, "background", bstate)
    cut_paths, diag = bstate["cut_paths"], bstate["diag"]
    for k, side in enumerate(st["sides"][:int(st["n_stars"])]):
        log(f"background: {side}: {dict(Counter(d['status_sides'][k] for d in diag))}")
    if done("background"):
        return {"stage": "background"}

    # 6. products
    uses = [[i for i, d in enumerate(diag) if d["status_sides"][k] == "ok" and np.isfinite(rows[i]["angle"])]
            for k in range(int(st["n_stars"]))]
    use = sorted(set(i for u in uses for i in u))
    pstate = _load(work, "products") or {}
    hot = ""
    if st.get("unstable_ratio"):
        litp = os.path.join(work, "lit_field.npy")
        hot = unstable.build(stack_path, shape, np.array([r["t_mid_s"] for r in rows]), found, why, cal["bad"],
                             np.load(litp) if os.path.exists(litp) else None, st, work, log)
    if st.get("mask_boxes"):
        hot = unstable.add_boxes(hot, st["mask_boxes"], shape, work, log)
    for k, side in enumerate(st["sides"][:int(st["n_stars"])]):
        log(f"products: {side}: {len(uses[k])} coadds with a good image, background and angle")
        for cn, (label, ii) in enumerate(nod_groups(side, uses[k], [f[k][0] if len(f) > k else np.nan for f in found],
                                                    mains[k], st, log,
                                                    [(r.get("nods") or ["", ""])[k] if k < 2 else "" for r in rows]), 1):
            if label in pstate:
                continue
            pstate[label] = products.run_side(label, cut_paths[k], len(rows), ii, rows, st, out,
                                              f"{st['dataset']}_{side}", log=log, cn=cn,
                                              unstable=(hot, [d["cut0"][k] for d in diag],
                                                        [f[k][:2] if len(f) > k else None for f in found]) if hot else None)
            _save(work, "products", pstate)

    # coadd table, summary, figure, MD5s
    import csv
    with open(os.path.join(out, "coadds.csv"), "x", newline="") as fh:
        cols = ["idx", "num", "name", "i0", "planes", "n", "t_mid", "t_mid_s", "exptime_s", "angle", "angle_src",
                "angle_computed", "nod", "stars", "why", "bg", "resid_sigma", "status", "sat_px", "max_raw"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**{c: r.get(c) for c in cols}, "nod": nod[i], "stars": json.dumps(found[i]),
                        "why": json.dumps(why[i]), "bg": json.dumps(diag[i].get("bg")),
                        "resid_sigma": json.dumps(diag[i].get("resid_sigma_sides")),
                        "status": json.dumps(diag[i]["status_sides"])})
    summary = {"dataset": st["dataset"], "version": __version__, "files": len(files),
               "first_file": files[0].name, "last_file": files[-1].name, "coadds": len(rows),
               "coadds_used": len(use), "coadds_used_per_side": {s: len(u) for s, u in zip(st["sides"], uses)},
               "coadds_saturated": nsat, "nods": table, "main_positions": mains, "angles": astate["check"],
               "image_verdicts": {s: dict(Counter(w[k] for w in why)) for k, s in enumerate(st["sides"][:len(mains)])},
               "background": {s: dict(Counter(d["status_sides"][k] for d in diag))
                              for k, s in enumerate(st["sides"][:int(st["n_stars"])])},
               "resid_sigma_median": float(np.nanmedian([d.get("resid_sigma", np.nan) for d in diag])),
               "sides": pstate, "argv": sys.argv}
    with open(os.path.join(out, "summary.json"), "x") as fh:
        json.dump(summary, fh, indent=1, default=str)
    try:
        from .checkfig import check_figure
        check_figure(out, st, rows, found, nod, diag, work, pstate)
    except Exception as exc:     # the figure must not cost the products
        log(f"check figure failed: {type(exc).__name__}: {exc}")
    with open(os.path.join(out, "MD5SUMS.txt"), "x") as fh:
        for n in sorted(os.listdir(out)):
            p = os.path.join(out, n)
            if os.path.isfile(p) and n not in ("MD5SUMS.txt", "run.log"):
                fh.write(f"{md5(p)}  {n}\n")
    log(f"done: {out}/summary.json; the work folder ({work}) holds the memmaps and can be moved to "
        "_to_delete after checking")
    return summary
