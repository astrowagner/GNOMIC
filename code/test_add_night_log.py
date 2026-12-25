#!/usr/bin/env python3
"""Test add_night_log.py on a small night in a temporary folder.

Usage
-----
    python3 test_add_night_log.py [LOG.rtf GROUPS.csv]

With a real log and table, they are copied and used in place of the made-up ones. The folder with the
results is printed, then ``ALL OK``; an assertion fails otherwise.
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "add_night_log.py")
RTF = "{\\rtf1\\ansi\\ansicpg1252\n{\\fonttbl\\f0\\fswiss\\fcharset0 Helvetica;}\n\\f0\\fs24 1-10 darks\\\n\\'85 done\\\n}"
CSV = ("first,last,files,ut_first,ut_last,folder,object,wheel1,wheel2,exptime,period,coadd,nx,ny,files_with_lost_frames\n"
       "1,2,2,09:00:00,09:01:00,Merak_UT20261225/raw,Merak,Nprime,Open,0.01186,0.012,50,1500,1500,0\n"
       "3,4,2,09:02:00,09:03:00,Darks_UT20261225,Merak,Nprime,Blank+tape,0.01186,0.012,50,1500,1500,1\n")


def run(*a):
    """Run add_night_log.py.

    Parameters
    ----------
    *a : str
        Its arguments.

    Returns
    -------
    status : int
        Exit status.
    text : str
        Everything it printed.
    """
    r = subprocess.run([sys.executable, S, *a], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def read(p):
    """Read a file.

    Parameters
    ----------
    p : str
        Path.

    Returns
    -------
    data : bytes
        Its contents.
    """
    with open(p, "rb") as fh:
        return fh.read()


R = tempfile.mkdtemp()
D = R + "/GNOMIC/data"
T = R + "/GNOMIC/reduction/sort_UT20261225"
L = R + "/UT20261225.rtf"
os.makedirs(D)
os.makedirs(T)
if len(sys.argv) == 3:
    shutil.copy(sys.argv[1], L)
    shutil.copy(sys.argv[2], T + "/groups.csv")
else:
    for p, t in ((L, RTF), (T + "/groups.csv", CSV)):
        with open(p, "w") as fh:
            fh.write(t)
with open(T + "/notes.txt", "w", encoding="utf-8") as fh:
    fh.write("Files 1–10: pupil images {not darks}\n\nSecond note\n")
A = (L, "--data", D)
orig = read(L)

assert run(*A, "--write")[0] == 1 and read(L) == orig                    # not sorted yet
for d in ("Merak_UT20261225/raw", "UT20261225/Darks_UT20261225", "Merak_UT20261224"):
    os.makedirs(f"{D}/{d}")
c, o = run(*A)
print(o)
assert c == 0 and read(L) == orig and "2 folders" in o and not glob.glob(D + "/*/*.rtf")
copies = [f"{D}/{d}/UT20261225.rtf" for d in ("Merak_UT20261225", "UT20261225/Darks_UT20261225")]
with open(copies[0], "w") as fh:
    fh.write("older")
c, o = run(*A, "--write")
assert c == 0, o
new = read(L)
assert all(read(p) == new for p in copies) and not glob.glob(D + "/Merak_UT20261224/*")
assert read(glob.glob(T + "/UT20261225_before_*")[0]) == orig
assert read(glob.glob(R + "/GNOMIC/_to_delete/night_logs_*/Merak_UT20261225/UT20261225.rtf")[0]) == b"older"
assert b"Second note" in new and b"\\{not darks\\}" in new
assert new.count(b"File Table From the Headers") == 1 and new.count(b"{") - new.count(b"\\{") == new.count(b"}") - new.count(b"\\}")
c, o = run(*A, "--write")
assert c == 0 and read(L) == new and o.count("up to date") == 2             # a second run changes nothing
print(R)
print("ALL OK")
