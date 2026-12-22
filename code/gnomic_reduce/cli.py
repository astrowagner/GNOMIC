"""Command line: reduce one GNOMIC dataset.

Usage
-----
    reduce-gnomic DATASET [--set NAME=VALUE ...] [--workers N] [--files FIRST LAST]
                  [--resume [--redo-from STAGE]] [--stop-after STAGE] [--dry-run]

DATASET names a JSON file in ``gnomic_reduce/config/datasets/`` (or is a path to one), which
holds the dataset's settings (folder, kind, target, files, dark, mask, coordinates). ``--set``
overrides any setting, its value parsed as JSON when possible. ``--files`` restricts the file
numbers and, unless ``--set dataset=...`` is given, names the run ``<DATASET>_f<FIRST>-<LAST>``
so that a test on part of a dataset never collides with the full run. ``--dry-run`` lists the
files and settings and stops. Stages and outputs: ``gnomic_reduce.pipeline``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from .config import MAX_WORKERS, dataset_json_path, load_settings


def parse_value(text: str):
    """Parse a ``--set`` value as JSON, falling back to the plain string.

    Parameters
    ----------
    text : str
        The value as given.

    Returns
    -------
    value : any
        Number, list, bool or null from JSON, otherwise the string.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv: List[str]) -> int:
    """Run the command.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 on a refused start.
    """
    ap = argparse.ArgumentParser(prog="reduce-gnomic", description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--files", type=int, nargs=2, metavar=("FIRST", "LAST"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after", choices=["inventory", "coadd", "stars", "angles", "background", "products"])
    ap.add_argument("--redo-from", choices=["stars", "angles", "background", "products"],
                    help="with --resume: move this stage's results and the later ones aside (prev_<UTC>/) and redo them")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    path = dataset_json_path(a.dataset)
    over = {}
    for item in a.set:
        k, _, v = item.partition("=")
        over[k.strip()] = parse_value(v)
    if a.workers:
        if a.workers > MAX_WORKERS:
            print(f"--workers {a.workers} capped at {MAX_WORKERS}", file=sys.stderr)
        over["workers"] = a.workers
    base = os.path.splitext(os.path.basename(a.dataset))[0]
    if a.files:
        over["files"] = list(a.files)
        over.setdefault("dataset", f"{base}_f{a.files[0]}-{a.files[1]}")
    over.setdefault("dataset", base)
    try:
        st = load_settings(path, over)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"settings: {path or 'defaults only (no dataset file found)'}")
    if a.dry_run:
        from .inventory import select_files
        try:
            files = select_files(st)
        except FileNotFoundError as exc:
            print(f"no such folder: {exc.filename or exc}", file=sys.stderr)
            return 2
        print(json.dumps({k: st[k] for k in ("dataset", "data_root", "folder", "kind", "target", "ut", "files",
                                             "dark", "badpix", "coadd", "n_stars", "bg_mode", "bg_window_min",
                                             "bg_min_frames", "bg_balance", "bg_fit", "bg_pca_k", "bg_pca_window_min", "bg_n", "bg_min_gap",
                                             "radius", "prebin", "pa_source", "ra_hours", "dec_deg", "workers",
                                             "out_root", "out_suffix")}, indent=1))
        print(f"{len(files)} files" + (f": {os.path.basename(files[0])} .. {os.path.basename(files[-1])}" if files else ""))
        return 0
    from .pipeline import run
    try:
        run(st, resume=a.resume, stop_after=a.stop_after, redo_from=a.redo_from)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


def main_entry() -> None:
    """Entry point of the ``reduce-gnomic`` console script.

    Returns
    -------
    None
        Exits with ``main``'s status.
    """
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    main_entry()
