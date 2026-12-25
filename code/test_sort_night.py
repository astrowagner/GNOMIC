#!/usr/bin/env python3
"""Test sort_night.py on a small synthetic night in a temporary folder.

Usage
-----
    python3 test_sort_night.py

Prints the listings and ``ALL OK``; an assertion fails otherwise.
"""
import fcntl
import glob
import os
import subprocess
import sys
import tempfile

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sort_night.py")


def fits(p, cut=0, **k):
    """Write a small FITS file.

    Parameters
    ----------
    p : str
        Output path; its folder is made.
    cut : int, default 0
        Bytes to leave off the end.
    **k : str
        Header cards, as written in the file.
    """
    c = dict(SIMPLE="T", BITPIX="16", NAXIS="3", NAXIS1="10", NAXIS2="10", NAXIS3="4")
    c.update(k)
    h = "".join(f"{a:8}= {v}".ljust(80) for a, v in c.items()) + "END".ljust(80)
    d = h.ljust(-(-len(h) // 2880) * 2880).encode() + b"\0" * 2880
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(d[:len(d) - cut])


def run(*a):
    """Run sort_night.py.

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


def tree(r):
    """List the files below a folder.

    Parameters
    ----------
    r : str
        Folder.

    Returns
    -------
    files : list of str
        Sorted paths relative to it.
    """
    return sorted(os.path.relpath(os.path.join(d, f), r) for d, _, fs in os.walk(r) for f in fs)


def mk(n, sub="raw", **k):
    """Write one file of the night, by default a Procyon N' file.

    Parameters
    ----------
    n : int
        File number.
    sub : str, default "raw"
        Subfolder of the night's folder.
    **k : str
        Passed to ``fits``.
    """
    c = dict(OBJNAME="'Procyon '", NOMICFW1="'N-prime'", NOMICFW2="'Open'", EXPTIME="0.01186", FRAMETIM="0.012", GSTRLOST="0")
    c.update(k)
    fits(f"{N}/{sub}/GNOMIC_UT20261225_{n:05d}.fits", **c)


R = tempfile.mkdtemp()
G=R+'/GNOMIC'
N=G+'/data/UT20261225'
mk(1,NOMICFW1="'Pupil-imaging-lens'",NOMICFW2="'W-10145-9'")
mk(2)
mk(3,OBJNAME="'Merak'",GSTRLOST='4')
mk(4,'darks',OBJNAME="'Merak'",NOMICFW2="'Blank+tape'")
open(N+'/.DS_Store','w').close()
os.makedirs(G+'/_incoming/E')
L=open(G+'/_incoming/E/.lock','w')
fcntl.flock(L,fcntl.LOCK_EX)
b=tree(G+'/data')
st={f:(os.stat(G+'/data/'+f).st_mtime_ns) for f in b}
c,o=run(N)
print(o)
assert c==0 and tree(G+'/data')==b
mk(5,cut=100)
c,o=run(N,'--move')
assert c==1 and 'cut short' in o and 'nothing moved' in o
os.remove(N+'/raw/GNOMIC_UT20261225_00005.fits')
mk(5,OBJNAME="''")
c,o=run(N,'--move')
assert c==1 and 'name no target' in o,o
c,o=run(N,'--assign','5=Merak_UT20261225/raw')
assert c==0
os.remove(N+'/raw/GNOMIC_UT20261225_00005.fits')
t=G+'/data/Procyon_UT20261225/raw/GNOMIC_UT20261225_00002.fits'
fits(t)
c,o=run(N,'--move')
assert c==1 and 'name taken' in o
os.remove(t)
assert tree(G+'/data')==b
c,o=run(N,'--move')
print(o)
assert c==0 and 'drive E: is running' in o
a=tree(G+'/data')
print(a)
assert a==sorted(['Darks_UT20261225/GNOMIC_UT20261225_00004.fits','Merak_UT20261225/raw/GNOMIC_UT20261225_00003.fits','Procyon_UT20261225/raw/GNOMIC_UT20261225_00002.fits','Pupils_UT20261225/GNOMIC_UT20261225_00001.fits','UT20261225/.DS_Store'])
m=glob.glob(G+'/reduction/sort_UT20261225/moves_*.csv')[0]
c,o=run('--undo',m)
assert c==0 and 'nothing moved' in o and tree(G+'/data')==a
c,o=run('--undo',m,'--move')
assert c==0 and tree(G+'/data')==b,o
assert all(os.stat(G+'/data/'+f).st_mtime_ns==s for f,s in st.items())
print('ALL OK')
