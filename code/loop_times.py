#!/usr/bin/env python3
"""List when the phase loop and the star's nod position changed in an LMIRCam sequence, from its frame table.

Usage: python3 loop_times.py FRAME_TABLE OUT_CSV [--object hr_8799] [--rows 300 650 800]

Parameters
----------
FRAME_TABLE : str
    Table of ``frame_check.py`` (HR 8799 reduction), one row per frame: ``file``, ``time_obs``, ``objname``, ``y``, ``pcclosed``, ``vis``.
OUT_CSV : str
    Table to write.
--object : str, default hr_8799
    OBJNAME of the frames to use.
--rows : float, three values, default 300 650 800
    The star is at the science position between the first two detector rows, and at the sky position above the third.

Returns
-------
OUT_CSV : CSV file
    One row per change: ``event``, ``from_file``, ``to_file``, ``seconds`` and ``visibility`` (median fringe visibility of up to 10
    frames that follow). Events:

    out : last frame at the science position to the first at the sky position
    back : last frame at the sky position to the first at the science position with the phase loop closed
    reclose : first frame with the phase loop open to the first with it closed again, the star in place

Notes
-----
Times are starts of exposures. ``out`` and ``back`` also hold the wait until the next sequence was started, so they are upper
limits of the time that the telescope and the loops took. The milliseconds of TIME-OBS are written without leading zeros
(``01:23:48.56`` is 48.056 s).
"""
import argparse
import csv
import sys

import numpy as np


def seconds(text):
    """Return a TIME-OBS (``HH:MM:SS.mmm``, milliseconds without leading zeros) in seconds of the day."""
    h, m, s = text.split(":")
    whole, _, ms = s.partition(".")
    return int(h) * 3600 + int(m) * 60 + int(whole) + int(ms or 0) / 1000


def events(rows, limits):
    """Find the changes of nod position and phase loop.

    Parameters
    ----------
    rows : list of dict
        Frames in order, with the columns named at the top.
    limits : sequence of float
        The three detector rows of ``--rows``.

    Returns
    -------
    found : list of dict
        Rows of the output table.
    """
    at = []
    for r in rows:
        y = float(r["y"]) if r["y"] not in ("", "nan") else -1.0
        at.append("science" if limits[0] < y < limits[1] else "sky" if y > limits[2] else "none")
    closed = [float(r["pcclosed"] or 0) == 1 for r in rows]
    t = [seconds(r["time_obs"]) for r in rows]
    found = []

    def add(event, i, j):
        """Note an event that lasts from frame ``i`` to frame ``j``."""
        vis = [float(r["vis"]) for r in rows[j:j + 10] if r["vis"] not in ("", "nan")]
        found.append(dict(event=event, from_file=rows[i]["file"], to_file=rows[j]["file"], seconds=round(t[j] - t[i], 1),
                          visibility=round(float(np.median(vis)), 3) if vis else ""))

    for i in range(1, len(rows)):
        if at[i - 1] == "science" and at[i] == "sky":
            add("out", i - 1, i)
        if at[i - 1] == "sky" and at[i] == "science":
            j = next((k for k in range(i, len(rows)) if closed[k] or at[k] != "science"), None)
            if j is not None and at[j] == "science":
                add("back", i - 1, j)
        if at[i - 1] == at[i] == "science" and closed[i - 1] and not closed[i]:
            j = next((k for k in range(i, len(rows)) if closed[k] or at[k] != "science"), None)
            if j is not None and at[j] == "science":
                add("reclose", i, j)
    return found


def main(argv):
    """Read the table, write the events and print them; ``argv`` holds the arguments. Returns 0."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("table")
    ap.add_argument("out")
    ap.add_argument("--object", default="hr_8799")
    ap.add_argument("--rows", nargs=3, type=float, default=(300, 650, 800))
    a = ap.parse_args(argv)
    with open(a.table, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["objname"] == a.object]
    found = events(rows, a.rows)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(found[0]))
        w.writeheader()
        w.writerows(found)
    for q in found:
        print(*q.values())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
