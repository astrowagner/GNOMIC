#!/usr/bin/env python3
"""Sort one night's raw GNOMIC files into folders per target, from their headers.

Each file goes, by its header, to one of these folders inside the data folder:

- ``Darks_<night>``: NOMIC filter wheel 2 at a blank;
- ``Pupils_<night>``: NOMIC filter wheel 1 at the pupil-imaging lens;
- ``<target>_<night>/raw``: everything else, by OBJNAME, with its backgrounds and skies.

Without ``--move`` nothing is moved: the files are read, checked and listed, and two tables are
written. With it, files are renamed within the volume, so their contents and times do not change.
A file is never overwritten, and every move is written to a log first, which ``--undo`` reverses.

Usage
-----
    python3 sort_night.py SOURCE [--night UT20261225] [--data DIR] [--tables DIR]
                          [--assign FIRST-LAST=FOLDER ...] [--move]
    python3 sort_night.py --undo MOVES.csv [--move]

``SOURCE`` is searched with its subfolders for ``GNOMIC_*.fits`` and ``.fits.gz``. ``--night`` defaults to
its name and ``--data`` to the folder that holds it. ``--tables`` defaults to
``reduction/sort_<night>`` beside the data folder and gets ``files.csv``, ``groups.csv`` and
``moves_<UTC time>.csv``. ``--assign`` sends file numbers to a named folder whatever their headers
say. Python's standard library is enough.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import fcntl
import gzip
import itertools
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

BLOCK = 2880
NAME = re.compile(r"GNOMIC_.*?(\d+)\.fits(\.gz)?$")
#: Column of the file table and its header keyword.
COLUMNS = (("object", "OBJNAME"), ("wheel1", "NOMICFW1"), ("wheel2", "NOMICFW2"), ("exptime", "EXPTIME"), ("period", "FRAMETIM"),
           ("frames", "NFRAMES"), ("coadd", "GCOADD"), ("saved", "NAXIS3"), ("nx", "NAXIS1"), ("ny", "NAXIS2"),
           ("lost", "GSTRLOST"), ("ra", "LBT_RA"), ("dec", "LBT_DEC"), ("on_source", "ONSOURCE"), ("ao_sx", "LSTATUS"),
           ("ao_dx", "RSTATUS"), ("nod_sx", "NOD_SX"), ("nod_dx", "NOD_DX"), ("temperature", "GNOMIC_T"))
#: A new group starts where one of these changes.
GROUP = ("folder", "object", "wheel1", "wheel2", "exptime", "period", "coadd", "nx", "ny")


def read_header(fh) -> Dict[str, str]:
    """Read one FITS header from an open file.

    Parameters
    ----------
    fh : file object
        Open in binary mode, at the header's start.

    Returns
    -------
    head : dict of str to str
        Values without quotes and comments. Empty at the end of the file.

    Raises
    ------
    ValueError
        When the file ends inside the header or it does not start as FITS does.
    """
    head: Dict[str, str] = {}
    first = True
    while True:
        b = fh.read(BLOCK)
        if first and not b:
            return {}
        if len(b) < BLOCK:
            raise ValueError("ends inside a header")
        if first and not b.startswith((b"SIMPLE", b"XTENSION")):
            raise ValueError("not a FITS header")
        first = False
        for i in range(0, BLOCK, 80):
            c = b[i:i + 80].decode("ascii", "replace")
            if c[:8].rstrip() == "END":
                return head
            if c[8:10] == "= ":
                v = c[10:].strip()
                head[c[:8].strip()] = v[1:].split("'")[0].strip() if v.startswith("'") else v.split("/")[0].strip()


def data_bytes(head: Dict[str, str]) -> int:
    """Size of the data that follow a header.

    Parameters
    ----------
    head : dict of str to str
        From ``read_header``.

    Returns
    -------
    n : int
        Bytes, padded to whole blocks.
    """
    axes = int(head.get("NAXIS", 0))
    n = 1 if axes else 0
    for i in range(axes):
        n *= int(head[f"NAXIS{i + 1}"])
    n = (n + int(head.get("PCOUNT", 0))) * abs(int(head["BITPIX"])) // 8
    return (n + BLOCK - 1) // BLOCK * BLOCK


def inspect(path: str) -> Dict:
    """Read a file's image header and check that the file is whole.

    Parameters
    ----------
    path : str
        ``.fits`` or ``.fits.gz`` file. The size of a ``.gz`` is not checked.

    Returns
    -------
    row : dict
        ``path``, ``number``, ``bytes``, ``mtime_ns``, ``ut`` (DATE-OBS), the columns of ``COLUMNS``
        (empty where the keyword is missing) and ``problem`` (empty when there is none).
    """
    st = os.stat(path)
    row = dict(path=path, number=int(NAME.search(path).group(1)), bytes=st.st_size, mtime_ns=st.st_mtime_ns, ut="", problem="")
    row.update({c: "" for c, _ in COLUMNS})
    gz = path.endswith(".gz")
    try:
        with (gzip.open if gz else open)(path, "rb") as fh:
            image: Optional[Dict[str, str]] = None
            cards: Dict[str, str] = {}
            end = 0
            while True:
                h = read_header(fh)
                if not h:
                    break
                cards = dict(h, **{k: v for k, v in cards.items() if k not in h or not h[k]}) if image is None else cards
                if image is None and int(h.get("NAXIS", 0)) >= 2:
                    image = h
                if gz and image is not None:
                    break
                end = fh.tell() + data_bytes(h)
                fh.seek(end)
                if end >= st.st_size and not gz:
                    break
            if image is None:
                raise ValueError("no image")
            if not gz and end > st.st_size:
                raise ValueError(f"cut short: {st.st_size} of {end} bytes")
            cards.update({k: image[k] for k in image if k.startswith("NAXIS")})
            row["ut"] = cards.get("DATE-OBS", "")
            row.update({c: cards.get(k, "") for c, k in COLUMNS})
    except (ValueError, OSError, EOFError, KeyError) as exc:
        row["problem"] = str(exc) or type(exc).__name__
    return row


def folder_for(row: Dict, night: str, assign: Sequence[Tuple[int, int, str]]) -> str:
    """Folder of a file, relative to the data folder.

    Parameters
    ----------
    row : dict
        From ``inspect``.
    night : str
        Such as ``UT20261225``.
    assign : sequence of (int, int, str)
        First and last file number and folder; the first match wins over the header.

    Returns
    -------
    folder : str
        Empty when the headers do not say.
    """
    for lo, hi, name in assign:
        if lo <= row["number"] <= hi:
            return name
    if row["wheel2"].lower().startswith("blank") or row["wheel1"].lower().startswith("blank"):
        return f"Darks_{night}"
    if "pupil" in row["wheel1"].lower():
        return f"Pupils_{night}"
    target = re.sub(r"[^A-Za-z0-9+-]", "", row["object"])
    return f"{target}_{night}/raw" if target else ""


def write_table(path: str, rows: Sequence[Dict]) -> None:
    """Write dicts as a CSV table, by way of a temporary file.

    Parameters
    ----------
    path : str
        Output file; an earlier version is replaced.
    rows : sequence of dict
        Rows with the same keys.
    """
    with open(path + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def groups(rows: Sequence[Dict]) -> List[Dict]:
    """Collapse consecutive files with the same setup.

    Parameters
    ----------
    rows : sequence of dict
        Files in order, with ``folder``.

    Returns
    -------
    out : list of dict
        First and last file and UT, the count, the columns of ``GROUP`` and the number of files with
        lost frames.
    """
    out = []
    for key, g in itertools.groupby(rows, key=lambda r: tuple(r[c] for c in GROUP)):
        g = list(g)
        out.append(dict(first=g[0]["number"], last=g[-1]["number"], files=len(g), ut_first=g[0]["ut"][11:19], ut_last=g[-1]["ut"][11:19],
                        **dict(zip(GROUP, key)), files_with_lost_frames=sum(r["lost"] not in ("", "0") for r in g)))
    return out


def hold_sync_locks(root: str) -> List:
    """Keep ``sync-gnomic-data`` from starting while files move.

    A run that is going from another drive goes on: its plan was made before, and it only adds files.

    Parameters
    ----------
    root : str
        The GNOMIC folder, with ``_incoming/<drive>/.lock``.

    Returns
    -------
    locks : list of file object
        The locks taken, to keep open. Drives in use by a run are printed.
    """
    locks = []
    inc = os.path.join(root, "_incoming")
    for d in sorted(os.listdir(inc)) if os.path.isdir(inc) else []:
        p = os.path.join(inc, d, ".lock")
        if not os.path.exists(p):
            continue
        fh = open(p, "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(fh)
        except OSError:
            fh.close()
            print(f"a sync from drive {d}: is running; it must not be copying this night")
    return locks


def check_moves(moves: Sequence[Dict]) -> List[str]:
    """Look for anything that would stop a list of moves.

    Parameters
    ----------
    moves : sequence of dict
        ``old``, ``new``, ``bytes`` and ``mtime_ns``.

    Returns
    -------
    errors : list of str
        Missing or changed files, taken or repeated names, and moves to another volume.
    """
    errors, seen = [], set()
    for m in moves:
        old, new = m["old"], m["new"]
        if not os.path.isfile(old) or os.path.islink(old):
            errors.append(f"missing: {old}")
            continue
        st = os.stat(old)
        if (st.st_size, st.st_mtime_ns) != (int(m["bytes"]), int(m["mtime_ns"])):
            errors.append(f"changed since it was listed: {old}")
        if os.path.lexists(new) or new in seen:
            errors.append(f"name taken: {new}")
        seen.add(new)
        up = os.path.dirname(new)
        while not os.path.isdir(up):
            up = os.path.dirname(up)
        if os.stat(up).st_dev != st.st_dev:
            errors.append(f"another volume: {new}")
    return errors


def do_moves(moves: Sequence[Dict]) -> int:
    """Rename files and check each one where it arrives.

    Parameters
    ----------
    moves : sequence of dict
        Checked with ``check_moves``.

    Returns
    -------
    n : int
        Files moved. Stops with an error at the first that is not as expected.
    """
    n = 0
    for m in moves:
        os.makedirs(os.path.dirname(m["new"]), exist_ok=True)
        if os.path.lexists(m["new"]):
            raise FileExistsError(m["new"])
        os.rename(m["old"], m["new"])
        st = os.stat(m["new"])
        if (st.st_size, st.st_mtime_ns) != (int(m["bytes"]), int(m["mtime_ns"])):
            raise RuntimeError(f"size or time differs after the move: {m['new']}")
        n += 1
    return n


def parse_assign(text: str) -> Tuple[int, int, str]:
    """Read ``FIRST-LAST=FOLDER``.

    Parameters
    ----------
    text : str
        The argument; ``FIRST=FOLDER`` names one file.

    Returns
    -------
    first, last : int
        File numbers.
    folder : str
        Relative to the data folder.
    """
    m = re.fullmatch(r"(\d+)(?:-(\d+))?=([A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)?)", text)
    if not m:
        raise argparse.ArgumentTypeError(f"{text}: want FIRST-LAST=FOLDER, such as 1-10=Pupils_UT20261225")
    return int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3)


def undo(log: str, move: bool) -> int:
    """Put files back where a log says they came from.

    Parameters
    ----------
    log : str
        ``moves_<UTC time>.csv``.
    move : bool
        False only checks.

    Returns
    -------
    status : int
        0 when done or possible, 1 when something is in the way.
    """
    with open(log, newline="") as fh:
        rows = [dict(r, old=r["new"], new=r["old"]) for r in csv.DictReader(fh)]
    rows = [r for r in rows if os.path.lexists(r["old"]) or not os.path.lexists(r["new"])]      # moves not made are left out
    errors = check_moves(rows)
    print(f"{len(rows)} files to put back", *errors[:20], sep="\n")
    if errors:
        return 1
    if move:
        print(f"{do_moves(rows)} files put back")
    else:
        print("nothing moved; add --move to do it")
    return 0


def main(argv: Sequence[str]) -> int:
    """List a night's files and, with ``--move``, sort them.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when done, 1 when files cannot be sorted or moved as they are.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", nargs="?")
    ap.add_argument("--night")
    ap.add_argument("--data")
    ap.add_argument("--tables")
    ap.add_argument("--assign", type=parse_assign, action="append", default=[])
    ap.add_argument("--undo")
    ap.add_argument("--move", action="store_true")
    a = ap.parse_args(argv)
    if a.undo:
        return undo(a.undo, a.move)
    if not a.source or not os.path.isdir(a.source):
        ap.error("SOURCE is not a folder")
    src = os.path.abspath(a.source)
    night = a.night or os.path.basename(src)
    if not re.fullmatch(r"UT\d{8}", night):
        ap.error(f"night {night}: give --night, such as UT20261225")
    data = os.path.abspath(a.data or os.path.dirname(src))
    root = os.path.dirname(data)
    tables = os.path.abspath(a.tables or os.path.join(root, "reduction", f"sort_{night}"))
    paths = sorted(os.path.join(d, f) for d, _, fs in os.walk(src) for f in fs if NAME.search(f) and not f.startswith("."))
    if not paths:
        print(f"no GNOMIC files in {src}")
        return 1
    print(f"reading the headers of {len(paths)} files in {src}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        rows = sorted(ex.map(inspect, paths), key=lambda r: (r["number"], r["path"]))
    for r in rows:
        r["folder"] = folder_for(r, night, a.assign)
    os.makedirs(tables, exist_ok=True)
    grp = groups(rows)
    write_table(os.path.join(tables, "files.csv"), rows)
    write_table(os.path.join(tables, "groups.csv"), grp)
    print(f"\n{'files':>11}  {'n':>4}  {'UT':17}  {'folder':26} {'object':9} {'wheel 1':18} {'wheel 2':17} {'exp ms':>6} {'per ms':>6} {'coadd':>5}  lost")
    for g in grp:
        ms = [f"{1e3 * float(g[k]):.2f}" if g[k] else "" for k in ("exptime", "period")]
        print(f"{g['first']:>5}-{g['last']:<5}  {g['files']:>4}  {g['ut_first']}-{g['ut_last']:8}  {g['folder'] or '?':26} {g['object'][:9]:9} {g['wheel1'][:18]:18} "
              f"{g['wheel2'][:17]:17} {ms[0]:>6} {ms[1]:>6} {g['coadd']:>5}  {g['files_with_lost_frames'] or ''}")
    total = {}
    for r in rows:
        n, b = total.get(r["folder"], (0, 0))
        total[r["folder"]] = (n + 1, b + r["bytes"])
    print("\nto", data)
    for f, (n, b) in sorted(total.items()):
        print(f"  {f or '(no folder)'}: {n} files, {b / 1e9:.1f} GB")
    print("tables:", tables)
    bad = [r for r in rows if r["problem"]]
    lost = [r for r in rows if not r["folder"] and not r["problem"]]
    for r in bad[:20]:
        print(f"PROBLEM {r['path']}: {r['problem']}")
    if lost:
        print(f"{len(lost)} files name no target; use --assign, first {lost[0]['path']}")
    if bad or lost:
        print("nothing moved")
        return 1
    moves = [dict(old=r["path"], new=os.path.join(data, r["folder"], os.path.basename(r["path"])), bytes=r["bytes"], mtime_ns=r["mtime_ns"]) for r in rows]
    moves = [m for m in moves if m["old"] != m["new"]]
    errors = check_moves(moves)
    if errors:
        print(*errors[:20], f"{len(errors)} problems; nothing moved", sep="\n")
        return 1
    if not a.move:
        print(f"\n{len(moves)} files can be moved; nothing moved yet. Add --move to do it.")
        return 0
    locks = hold_sync_locks(root)
    log = os.path.join(tables, f"moves_{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%S}.csv")
    write_table(log, moves)
    print(f"\nlog: {log}", flush=True)
    n = do_moves(moves)
    for fh in locks:
        fh.close()
    print(f"{n} files moved; sizes and times unchanged")
    left = [os.path.join(d, f) for d, _, fs in os.walk(src) for f in fs if f != ".DS_Store"]
    print(f"left in {src}: {len(left)} other files" if left else f"{src} holds no more data; its empty folders were left")
    print(f"to put everything back: python3 {os.path.basename(sys.argv[0])} --undo {log} --move")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
