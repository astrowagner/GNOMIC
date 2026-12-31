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

# --by-pointing: wrong OBJNAME, two stars, skies by pointing, by offset, and by --assign where the headers cannot tell
N=G+'/data/UT20261231'
P,A=("'07:39:16.83'","'+05:13:02.0'"),("'13:25:13.91'","'+54:59:16.2'")
def low(n,t,pos,ms=200,**k):
    """Write low-gain file n, begun t seconds after 08:00 UT, at a position (RA, Dec) and frame period (ms)."""
    mk(n,OBJNAME="'HIP25287'",LBT_RA=pos[0],LBT_DEC=pos[1],EXPTIME=str(ms/1e3-1e-4),FRAMETIM=str(ms/1e3),PIXGAIN="'LOW'",
       LSTATUS="'AORunning'",RSTATUS="'AORunning'",**{'DATE-OBS':f"'2026-12-31T08:{t//60:02d}:{t%60:02d}.000'"},**k)
for i in range(10): low(i+1,2*i,P)
low(11,80,P)                                            # sky at the star's position and exposure, after a pause
low(12,84,("'0'","'-90'"),150,ONSOURCE='0')
low(13,88,("'07:39:18.83'",P[1]))                       # 30 arcsec east
for i in range(5): low(14+i,300+2*i,A)
low(19,320,A,NOMICFW2="'Blank+tape'")
c,o=run(N,'--by-pointing')
print(o)
assert c==0 and 'HIP25287_UT20261231' not in o
assert 'Procyon_UT20261231/raw: 11 files' in o and 'SKY_UT20261231: 2 files' in o and 'Alcor_UT20261231/raw: 5 files' in o,o
g=[l.split()[0] for l in o.splitlines() if 'LOW' in l]
assert g==['1-10','11-11','12-12','13-13','14-18','19-19'],g
b=tree(G+'/data')
c,o=run(N,'--by-pointing','--assign','11=SKY_UT20261231','--move')
assert c==0,o
a=tree(G+'/data')
assert sum(f.startswith('SKY_UT20261231/') for f in a)==3 and sum(f.startswith('Procyon_UT20261231/raw/') for f in a)==10
assert sum(f.startswith('Alcor_UT20261231/raw/') for f in a)==5 and sum(f.startswith('Darks_UT20261231/') for f in a)==1 and len(a)==len(b)
c,o=run('--undo',glob.glob(G+'/reduction/sort_UT20261231/moves_*.csv')[0],'--move')
assert c==0 and tree(G+'/data')==b,o
mk(20,LBT_RA="'01:00:00'",LBT_DEC="'+10:00:00'")          # no known star there
c,o=run(N,'--by-pointing','--move')
assert c==1 and 'name no target' in o and tree(G+'/data')==sorted(b+['UT20261231/raw/GNOMIC_UT20261225_00020.fits']),o
print('ALL OK')
