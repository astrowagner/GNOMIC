"""The files of one dataset and the header values the reduction uses.

A dataset is the files of one folder whose names match a kind, target and UT date
(``GNOMIC_[KIND_][TARGET_]UT<date>_<number>[_<date>_<time>].fits[.gz]``), within a range of file
numbers. They are ordered by DATE-OBS. Headers are read up to the frames only
(``fitsio.read_layout``), in parallel.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import multiprocessing as mp

from .fitsio import FileLayout, read_layout

NAME_RE = re.compile(r"^GNOMIC_(?:(?P<kind>[A-Z][A-Z0-9]*)_)?(?:(?P<target>.+?)_)?"
                     r"UT(?P<ut>\d{8})_(?P<num>\d+)(?:_(?P<stamp>\d{8}_\d{6}))?\.fits(?:\.gz)?$")
OFFSET_RE = re.compile(r"^[LR]?OFFSET[XY]$")


def parse_time(v) -> Optional[dt.datetime]:
    """Parse an ISO 8601 date-time card value.

    Parameters
    ----------
    v : str or None
        Value such as '2026-12-19T05:07:12.345'.

    Returns
    -------
    t : datetime or None
        Naive datetime (UTC for GNOMIC), or None.
    """
    if not isinstance(v, str) or not v.strip():
        return None
    s = v.strip().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def valid_pa(v) -> Optional[float]:
    """Return a parallactic-angle card as a float, or None when unusable.

    Parameters
    ----------
    v : any
        LBT_PARA or LBT_PAE value.

    Returns
    -------
    pa : float or None
        The angle in degrees; None when missing, not a number, 999 (the placeholder) or exactly
        0 (a drop-out), as ``reduce_nomic.combine.valid_angle`` treats LBT_PARA.
    """
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x or x == 999 or x == 0 else x


@dataclass
class FileInfo:
    """One file of a dataset.

    Parameters
    ----------
    path, name : str
        File path and name.
    num : int
        File number from the name.
    nframes, ny, nx : int
        Images in the file (single frames, or coadds made by gamma) and their stored size.
    gcoadd : int
        Raw frames averaged in each image (GCOADD; 1 for single frames).
    nods : list of str or None
        NOD_SX and NOD_DX, each side's nod position when the file began, "" where missing.
    ao : list of str or None
        LSTATUS and RSTATUS, each side's AO state when the file began.
    full : bool
        Full frames (True) or a subframe (False).
    x0, y0 : int
        Detector origin of a subframe.
    date_obs, date_end : str
        DATE-OBS and DATE-END as written.
    exptime_s, frametime_s : float
        EXPTIME and FRAMETIM, seconds.
    pa, pae : float or None
        Valid LBT_PARA and LBT_PAE, degrees.
    offsets : dict
        Telescope offset cards (ROFFSETX, ...), as written.
    ra_hdr, dec_hdr : float or None
        LBT_RA and LBT_DEC when present, as written.
    alt, az : float or None
        LBT_ALT and LBT_AZ, degrees.
    status : str
        'ok', or why the file is left out.
    """

    path: str
    name: str
    num: int
    nframes: int = 0
    ny: int = 0
    nx: int = 0
    full: bool = True
    x0: int = 0
    y0: int = 0
    date_obs: str = ""
    date_end: str = ""
    exptime_s: float = float("nan")
    frametime_s: float = float("nan")
    pa: Optional[float] = None
    pae: Optional[float] = None
    offsets: Dict[str, float] = field(default_factory=dict)
    ra_hdr: Optional[str] = None
    dec_hdr: Optional[str] = None
    alt: Optional[float] = None
    az: Optional[float] = None
    status: str = "ok"
    gcoadd: int = 1
    nods: Optional[List[str]] = None
    ao: Optional[List[str]] = None

    @property
    def t_obs(self) -> Optional[dt.datetime]:
        """DATE-OBS as a datetime.

        Returns
        -------
        t : datetime or None
            Parsed DATE-OBS.
        """
        return parse_time(self.date_obs)


def _info(path: str) -> FileInfo:
    """Read one file's header values (worker).

    Parameters
    ----------
    path : str
        File path.

    Returns
    -------
    info : FileInfo
        Header values; ``status`` says why when the file cannot be read.
    """
    name = os.path.basename(path)
    m = NAME_RE.match(name)
    info = FileInfo(path=path, name=name, num=int(m.group("num")) if m else -1)
    try:
        lay: FileLayout = read_layout(path)
    except (OSError, ValueError, EOFError, KeyError) as exc:
        info.status = f"unreadable: {type(exc).__name__}: {exc}"
        return info
    info.nframes, info.ny, info.nx, info.full = lay.nframes, lay.ny, lay.nx, lay.full
    info.x0, info.y0 = lay.x0, lay.y0
    info.gcoadd = max(1, int(lay.card("GCOADD", 1) or 1))
    info.nods = [str(lay.card(k, "") or "").strip() for k in ("NOD_SX", "NOD_DX")]
    info.ao = [str(lay.card(k, "") or "").strip() for k in ("LSTATUS", "RSTATUS")]
    info.date_obs = str(lay.card("DATE-OBS", "") or "")
    info.date_end = str(lay.card("DATE-END", "") or "")
    for k, attr in (("EXPTIME", "exptime_s"), ("FRAMETIM", "frametime_s")):
        try:
            setattr(info, attr, float(lay.card(k)))
        except (TypeError, ValueError):
            pass
    info.pa, info.pae = valid_pa(lay.card("LBT_PARA")), valid_pa(lay.card("LBT_PAE"))
    for h in lay.headers:
        for k in h.keys():
            if k and OFFSET_RE.match(k) and k not in info.offsets:
                try:
                    info.offsets[k] = float(h[k])
                except (TypeError, ValueError):
                    pass
    ra, dec = lay.card("LBT_RA"), lay.card("LBT_DEC")
    info.ra_hdr = None if ra is None else str(ra)
    info.dec_hdr = None if dec is None else str(dec)
    info.alt, info.az = valid_pa(lay.card("LBT_ALT")), valid_pa(lay.card("LBT_AZ"))
    if info.t_obs is None:
        info.status = "no DATE-OBS"
    return info


def select_files(st: Dict) -> List[str]:
    """List a dataset's file paths from its settings.

    Parameters
    ----------
    st : dict
        Settings ``data_root``, ``folder``, ``kind``, ``target``, ``ut``, ``files``, ``exclude``
        and ``file_step``.

    Returns
    -------
    paths : list of str
        Matching files of the folder (not its subfolders), by file number, every
        ``file_step``-th of them. When a number is present both as ``.fits`` and ``.fits.gz``,
        the ``.fits`` is used.
    """
    folder = os.path.join(st["data_root"], st["folder"])
    lo, hi = (st["files"] or [None, None])
    excl = set(int(x) for x in (st.get("exclude") or []))
    found: Dict[tuple, str] = {}
    for n in sorted(os.listdir(folder)):
        m = NAME_RE.match(n)
        if not m:
            continue
        if (m.group("kind") or "") != (st["kind"] or ""):
            continue
        if st["target"] is not None and (m.group("target") or "") != st["target"]:
            continue
        if st["ut"] is not None and m.group("ut") != str(st["ut"]):
            continue
        num = int(m.group("num"))
        if (lo is not None and num < lo) or (hi is not None and num > hi) or num in excl:
            continue
        key = (num, m.group("stamp") or "")
        if key not in found or n.endswith(".fits"):
            found[key] = os.path.join(folder, n)
    return [found[k] for k in sorted(found)][::max(1, int(st.get("file_step") or 1))]


def build(st: Dict, log=print) -> List[FileInfo]:
    """Read a dataset's files and check that they belong together.

    Parameters
    ----------
    st : dict
        Settings (``select_files``) and ``workers``.
    log : callable, default print
        Progress output.

    Returns
    -------
    files : list of FileInfo
        The readable files with DATE-OBS, ordered by DATE-OBS, then file number. Files with
        another EXPTIME, FRAMETIM, frame size or subframe origin than the most common one are
        left out with a log line, so one dataset has one timing and one layout.
    """
    paths = select_files(st)
    if not paths:
        raise FileNotFoundError(f"no files match in {os.path.join(st['data_root'], st['folder'])}")
    log(f"inventory: {len(paths)} files; reading headers")
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(st["workers"], len(paths)), mp_context=ctx) as ex:
        infos = list(ex.map(_info, paths, chunksize=4))
    bad = [i for i in infos if i.status != "ok"]
    for i in bad:
        log(f"inventory: left out {i.name}: {i.status}")
    ok = [i for i in infos if i.status == "ok"]
    from collections import Counter
    key = lambda i: (round(i.exptime_s, 7), round(i.frametime_s, 7), i.ny, i.nx, i.full, i.x0, i.y0)
    common = Counter(key(i) for i in ok).most_common(1)[0][0]
    odd = [i for i in ok if key(i) != common]
    for i in odd:
        log(f"inventory: left out {i.name}: timing or layout {key(i)} differs from {common}")
    ok = [i for i in ok if key(i) == common]
    ok.sort(key=lambda i: (i.t_obs, i.num))
    return ok


def write_table(path: str, files: List[FileInfo]) -> None:
    """Write the inventory as a CSV file.

    Parameters
    ----------
    path : str
        Output path; must not exist.
    files : list of FileInfo
        The dataset's files.

    Returns
    -------
    None
        One row per file, the FileInfo fields (offsets as JSON).
    """
    import csv
    rows = []
    for f in files:
        d = asdict(f)
        d["offsets"] = json.dumps(d["offsets"], sort_keys=True)
        d["nods"], d["ao"] = "/".join(d["nods"] or []), "/".join(d["ao"] or [])
        rows.append(d)
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
