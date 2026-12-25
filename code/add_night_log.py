#!/usr/bin/env python3
"""Add a night's file table to its observing log, and put the log in the night's data folders.

The table is ``groups.csv`` from ``sort_night.py``. It goes at the end of the log, which may be
``.rtf``, ``.txt`` or ``.md``, under the heading ``File Table From the Headers``. The rest of the log is not
changed. A log that already has the heading is only copied.

Without ``--write`` nothing is written: the text and the folders are printed.

Usage
-----
    python3 add_night_log.py LOG [--night UT20261225] [--data DIR] [--tables DIR]
                             [--write]

``--night`` defaults to the log's name, ``--data`` to ``/Volumes/RAID64TB/GNOMIC/data`` and ``--tables`` to
``reduction/sort_<night>`` beside the data folder. The lines of ``notes.txt`` in ``--tables``, if there is one, go below the table.

Output files
------------
LOG
    With the table added. The log as it was is kept in ``--tables`` as
    ``<name>_before_<UTC time>``.
<data>/<folder>_<night>/ and <data>/<night>/<folder>_<night>/
    A copy of the log in each folder that exists. A different log of the same name found there is
    moved to ``_to_delete/night_logs_<UTC time>/`` beside the data folder.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import os
import re
import shutil
import sys
from typing import Dict, List, Sequence

HEADING = "File Table From the Headers"


def table_lines(groups: Sequence[Dict[str, str]]) -> List[str]:
    """Lay out the groups as text columns.

    Parameters
    ----------
    groups : sequence of dict
        Rows of ``groups.csv``.

    Returns
    -------
    lines : list of str
        A title line and one line per group, exposure and frame period in ms.
    """
    ms = lambda v: f"{1e3 * float(v):.2f}" if v else ""
    rows = [["files", "n", "UT", "folder", "object", "wheel 1", "wheel 2", "exp ms", "per ms", "coadd", "files with lost frames"]]
    for g in groups:
        rows.append([f"{g['first']}-{g['last']}", g["files"], f"{g['ut_first']}-{g['ut_last']}", g["folder"], g["object"], g["wheel1"], g["wheel2"],
                     ms(g["exptime"]), ms(g["period"]), g["coadd"], "" if g["files_with_lost_frames"] == "0" else g["files_with_lost_frames"]])
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return ["  ".join(c.ljust(n) for c, n in zip(r, w)).rstrip() for r in rows]


def rtf_escape(text: str) -> str:
    """Escape a line for RTF.

    Parameters
    ----------
    text : str
        Plain text.

    Returns
    -------
    out : str
        ASCII, with other characters as ``\\u`` codes.
    """
    out = []
    for ch in text:
        if ch in "\\{}":
            out.append("\\" + ch)
        elif ord(ch) < 128:
            out.append(ch)
        else:
            b = ch.encode("utf-16-le")
            for i in range(0, len(b), 2):
                u = int.from_bytes(b[i:i + 2], "little", signed=True)
                out.append(f"\\uc0\\u{u} ")
    return "".join(out)


def add_to_rtf(text: str, table: Sequence[str], notes: Sequence[str]) -> str:
    """Add the table and notes at the end of an RTF document.

    Parameters
    ----------
    text : str
        The document.
    table, notes : sequence of str
        Lines; the table is set in 7 pt Courier.

    Returns
    -------
    out : str
        The document with one more font and the new text before its last brace.

    Raises
    ------
    ValueError
        When the document has no font table or no closing brace.
    """
    end = text.rstrip().rstrip("\0")
    if not end.startswith("{\\rtf") or not end.endswith("}") or text.count("{\\fonttbl") != 1:
        raise ValueError("not an RTF file of the expected form")
    head, tail = text[:len(end) - 1], text[len(end) - 1:]
    font = max([int(n) for n in re.findall(r"\\f(\d+)", text)] or [0]) + 1
    at = head.index("{\\fonttbl") + len("{\\fonttbl")
    # fonts are listed bare or each in its own group; a document uses one form
    entry = f"\\f{font}\\fmodern\\fcharset0 Courier;"
    head = head[:at] + (f"{{{entry}}}" if head[at:].lstrip().startswith("{") else entry) + head[at:]
    new = ["\\pard\\pardirnatural\\partightenfactor0", f"{{\\f0\\fs24\\b {HEADING}}}\\", f"{{\\f{font}\\fs14 " + "\\\n".join(rtf_escape(t) for t in table) + "}\\", "\\"]
    new += [f"{{\\f0\\fs24 {rtf_escape(n)}}}\\" for n in notes]
    return head + "\\\n" + "\n".join(new) + "\n" + tail


def main(argv: Sequence[str]) -> int:
    """Show or write the log with its table, and its copies.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when done, 1 when something is missing.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log")
    ap.add_argument("--night")
    ap.add_argument("--data", default="/Volumes/RAID64TB/GNOMIC/data")
    ap.add_argument("--tables")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    name = os.path.basename(a.log)
    night = a.night or os.path.splitext(name)[0]
    ext = os.path.splitext(name)[1].lower()
    if not os.path.isfile(a.log) or not re.fullmatch(r"UT\d{8}", night) or ext not in (".rtf", ".txt", ".md"):
        ap.error("LOG must be an .rtf, .txt or .md file named for its night, such as UT20261225.rtf (or give --night)")
    data = os.path.abspath(a.data)
    root = os.path.dirname(data)
    tables = os.path.abspath(a.tables or os.path.join(root, "reduction", f"sort_{night}"))
    stamp = f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%S}"
    with open(a.log, "rb") as fh:
        before = fh.read()
    after = before
    if HEADING.encode() in before:
        print(f"{a.log} already has the table; it is not changed")
    else:
        src = os.path.join(tables, "groups.csv")
        if not os.path.isfile(src):
            print(f"no {src}; run sort_night.py for this night first")
            return 1
        with open(src, newline="") as fh:
            table = table_lines(list(csv.DictReader(fh)))
        notes_file = os.path.join(tables, "notes.txt")
        notes: List[str] = []
        if os.path.isfile(notes_file):
            with open(notes_file, encoding="utf-8") as fh:
                notes = [t.strip() for t in fh if t.strip()]
        if ext == ".rtf":
            after = add_to_rtf(before.decode("latin-1"), table, notes).encode("latin-1")
        else:
            fence = ["```"] if ext == ".md" else []
            text = ["", "", ("## " if fence else "") + HEADING, ""] + fence + table + fence + [""] + [n + "\n" if fence else n for n in notes]
            after = before.rstrip() + "\n".join(text).encode() + b"\n"
        print(f"to add at the end of {a.log}:\n", HEADING, *table, "", *notes, sep="\n")
    folders = sorted(d for d in glob.glob(os.path.join(data, f"*_{night}")) + glob.glob(os.path.join(data, night, f"*_{night}")) if os.path.isdir(d))
    print(f"\ncopies of the log go to {len(folders)} folders:", *(folders or [f"(none yet; sort {night} first)"]), sep="\n  ")
    if not a.write:
        print("\nnothing written; add --write to do it")
        return 0
    if not folders:
        return 1
    if after != before:
        keep = os.path.join(tables, f"{night}_before_{stamp}{ext}")
        with open(keep, "xb") as fh:
            fh.write(before)
        tmp = a.log + ".tmp"
        with open(tmp, "xb") as fh:
            fh.write(after)
        shutil.copymode(a.log, tmp)
        with open(a.log, "rb") as fh:
            same = fh.read() == before
        if not same:
            os.remove(tmp)
            print(f"{a.log} changed meanwhile; nothing written to it")
            return 1
        os.replace(tmp, a.log)
        print(f"\ntable added; the log as it was: {keep}")
    for d in folders:
        out = os.path.join(d, name)
        if os.path.lexists(out):
            with open(out, "rb") as fh:
                if fh.read() == after:
                    print(f"up to date: {out}")
                    continue
            old = os.path.join(root, "_to_delete", f"night_logs_{stamp}", os.path.basename(d))
            os.makedirs(old)
            os.rename(out, os.path.join(old, name))
            print(f"earlier copy moved to {old}")
        shutil.copy2(a.log, out)
        with open(out, "rb") as fh:
            if fh.read() != after:
                raise RuntimeError(f"{out} differs from the log")
        print(f"copied: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
