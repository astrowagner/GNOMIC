#!/usr/bin/env python3
"""Inventory the GNOMIC data folder and the observing logs, reading only.

Walks the data root (default ``/Volumes/RAID64TB/GNOMIC/data``), reads the FITS headers of
every ``*.fits`` and ``*.fits.gz`` file outside ``old/`` (unless ``--include-old``) and outside
sync staging folders, groups the files into sequences, and
writes tables, a Markdown summary, quick-look images and the text of the observing logs into a
new output folder. Nothing in the data root or the logs folder is written, moved or deleted, and
no existing file is overwritten: the run stops if its output folder already exists.

Usage
-----
    python3 assess_gnomic_data.py [--data-root DIR] [--logs DIR] [--out DIR]
                                  [--workers N] [--no-quicklook] [--deep]

Files are read as a stream, header block by header block, and only up to the header of the
frames' HDU (plus one frame for the quick looks). Completeness is checked without reading the
frames: a plain file's size must reach the end of the frames, and a ``.gz`` file's trailer must
fit it (``gz_tail_check``). ``--deep`` reads every HDU's header, which decompresses all of a
``.gz`` file and is slow (seconds per file).

Outputs (in ``--out``, default ``<data root>/../reduction/assess_<UTC time>``)
-------------------------------------------------------------------------------
files.csv
    One row per GNOMIC file: path, size, compression, name fields, status, frame layout and the
    main header cards.
sequences.csv
    One row per sequence: consecutive files of one directory with the same kind, target, timing,
    frame count, layout and optics cards, with their time span and parallactic-angle range.
header_cards.csv
    For each directory and UT date, every header keyword seen, the HDU it was in, the number of
    files that carry it and up to five distinct values.
summary.md
    Directories, nights, sequences and problems, for reading together.
quicklook/<seq id>.png  [unless --no-quicklook]
    Frame 0 of a sequence's first file, and that frame minus frame 0 of its middle file, both in
    detector orientation (X to the right, Y up).
logs_text.md, logs_files.csv  [when a logs folder is given: --logs, or GNOMIC_LOGS_DIR]
    The text of every readable log file (txt, md, log, csv, tsv, json, docx, xlsx, rtf) and a
    list of all files in the logs folder.
run.json
    The command line, versions and times of this run.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits

BLOCK = 2880
DEFAULT_ROOT = "/Volumes/RAID64TB/GNOMIC/data"
DEFAULT_LOGS = os.environ.get("GNOMIC_LOGS_DIR", "")   # observing logs folder; none read when empty

#: GNOMIC file names: GNOMIC_[KIND_][TARGET_]UT<yyyymmdd>_<number>[_<yyyymmdd>_<hhmmss>].fits[.gz]
#: (the trailing date and time are in the dark files of UT 2026-12-18, whose numbers restart)
NAME_RE = re.compile(r"^GNOMIC_(?:(?P<kind>[A-Z][A-Z0-9]*)_)?(?:(?P<target>.+?)_)?"
                     r"UT(?P<ut>\d{8})_(?P<num>\d+)(?:_(?P<stamp>\d{8}_\d{6}))?\.fits(?P<gz>\.gz)?$")

#: Header cards copied into files.csv when present (primary header first, then the frames' HDU).
MAIN_CARDS = ["OBJECT", "OBJNAME", "DATE-OBS", "DATE-END", "EXPTIME", "FRAMETIM", "NFRAMES",
              "GAMMAVER", "GSAVE", "GSUB_X0", "GSUB_Y0", "GSUB_NX", "GSUB_NY", "LBT_PARA",
              "LBT_PAE", "GMETASRC", "GMETAMIS", "TEMPTRIP"]

#: Keywords that split sequences when their value changes, besides kind, target and timing.
OPTICS_RE = re.compile(r"(FILT|WHEEL|PUPIL|APER|LYOT|AGPM|SLIDE|SLD$|PW$|FW\d?$|^NIL_|^NIC_)")

#: Telescope offsets (ROFFSETX, LOFFSETY, ...): positions within a sequence (nods or dithers), not splits.
OFFSET_RE = re.compile(r"^[LR]?OFFSET[XY]$")

#: Rounding of offsets when telling positions apart (the cards' units, arcsec at the LBT).
OFFSET_ROUND = 2


def open_stream(path: str):
    """Open a FITS file, plain or gzip-compressed, as a forward-reading binary stream.

    Parameters
    ----------
    path : str
        File path; a name ending in ``.gz`` is read through gzip.

    Returns
    -------
    fh : file object
        Binary stream; the caller closes it.
    """
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def read_header(fh) -> Optional[fits.Header]:
    """Read one FITS header from the stream's current position.

    Parameters
    ----------
    fh : file object
        Binary stream positioned at the start of a header.

    Returns
    -------
    header : astropy.io.fits.Header or None
        The header, or None at the end of the file. A header cut short raises EOFError.
    """
    blocks = []
    while True:
        blk = fh.read(BLOCK)
        if not blk:
            if blocks:
                raise EOFError("file ends inside a header")
            return None
        if len(blk) < BLOCK:
            raise EOFError("file ends inside a header block")
        blocks.append(blk)
        # END is the first 8 bytes of an 80-byte card
        for i in range(0, BLOCK, 80):
            if blk[i:i + 8] == b"END     ":
                return fits.Header.fromstring(b"".join(blocks).decode("ascii", "replace"))


def data_bytes(h: fits.Header) -> int:
    """Return the size of an HDU's data, padded to whole 2880-byte blocks.

    Parameters
    ----------
    h : astropy.io.fits.Header
        The HDU's header.

    Returns
    -------
    size : int
        Bytes from the end of the header to the next HDU (FITS standard, section 4.4.1).
    """
    naxis = int(h.get("NAXIS", 0))
    if naxis == 0:
        return 0
    n = 1
    for i in range(1, naxis + 1):
        n *= int(h.get(f"NAXIS{i}", 0))
    size = abs(int(h["BITPIX"])) // 8 * int(h.get("GCOUNT", 1)) * (int(h.get("PCOUNT", 0)) + n)
    return -(-size // BLOCK) * BLOCK


def is_image(h: fits.Header) -> bool:
    """Tell whether an HDU is an image of at least 2 axes.

    Parameters
    ----------
    h : astropy.io.fits.Header
        The HDU's header.

    Returns
    -------
    image : bool
        True for a primary or IMAGE extension HDU with NAXIS >= 2.
    """
    xt = h.get("XTENSION")
    kind_ok = ("SIMPLE" in h) if xt is None else (str(xt).strip() == "IMAGE")
    return kind_ok and int(h.get("NAXIS", 0)) >= 2


def frame_from_bytes(raw: bytes, h: fits.Header) -> np.ndarray:
    """Convert one frame's bytes to a float image, applying BSCALE and BZERO.

    Parameters
    ----------
    raw : bytes
        The frame's bytes, NAXIS1 x NAXIS2 values, big-endian.
    h : astropy.io.fits.Header
        Header of the frames' HDU.

    Returns
    -------
    frame : ndarray, shape (ny, nx)
        Physical values; ny = NAXIS2 and nx = NAXIS1.
    """
    dtype = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}[int(h["BITPIX"])]
    a = np.frombuffer(raw, dtype=dtype).reshape(int(h["NAXIS2"]), int(h["NAXIS1"]))
    return a.astype(np.float64) * float(h.get("BSCALE", 1.0)) + float(h.get("BZERO", 0.0))


def scan_file(path: str, deep: bool = False, want_frame: bool = False) -> Dict:
    """Read a file's headers, and optionally its first frame, as a stream.

    Parameters
    ----------
    path : str
        GNOMIC FITS file, plain or ``.gz``.
    deep : bool, default False
        Read every HDU's header; otherwise stop at the first image HDU of 2 or more axes (the
        frames) and check that its data are complete from the file size (plain) or the gzip
        trailer (``gz_tail_check``), without reading them.
    want_frame : bool, default False
        Also return frame 0 of the frames' HDU.

    Returns
    -------
    result : dict
        ``headers`` (list of (HDU index, EXTNAME, Header)), ``frames_hdu`` (index of the frames'
        HDU or None), ``shape`` (NAXISn of that HDU, slowest axis first), ``status`` ('ok',
        'truncated: ...' or 'unreadable: ...'), ``nhdu_read`` and, with ``want_frame``,
        ``frame`` (ndarray or None). A truncated file keeps the headers read before the cut.
    """
    out = {"headers": [], "frames_hdu": None, "shape": None, "status": "ok", "frame": None}
    try:
        with open_stream(path) as fh:
            k = 0
            while True:
                h = read_header(fh)
                if h is None:
                    break
                out["headers"].append((k, str(h.get("EXTNAME", "PRIMARY" if k == 0 else "")).strip(), h))
                size = data_bytes(h)
                if out["frames_hdu"] is None and is_image(h):
                    out["frames_hdu"] = k
                    naxis = int(h["NAXIS"])
                    out["shape"] = tuple(int(h[f"NAXIS{i}"]) for i in range(naxis, 0, -1))
                    nb = int(h["NAXIS1"]) * int(h["NAXIS2"]) * abs(int(h["BITPIX"])) // 8
                    if want_frame:
                        raw = fh.read(nb)
                        if len(raw) < nb:
                            raise EOFError("file ends inside frame 0")
                        out["frame"] = frame_from_bytes(raw, h)
                        size -= nb
                    if not deep:
                        # check that the frames are all there without reading them
                        if path.endswith(".gz"):
                            gz_tail_check(path, fh.tell() + size)
                        else:
                            _skip(fh, size, path)
                        break
                _skip(fh, size, path)
                k += 1
    except EOFError as exc:
        out["status"] = f"truncated: {exc}"
    except (OSError, ValueError, KeyError, zlib_error()) as exc:
        out["status"] = f"unreadable: {type(exc).__name__}: {exc}"
    out["nhdu_read"] = len(out["headers"])
    return out


#: Largest uncompressed size allowed after the frames' HDU (METADATA and statistics HDUs), bytes.
TAIL_MAX = 64 * 2 ** 20


def gz_tail_check(path: str, frames_end: int) -> None:
    """Check a gzip file's trailer against the end of its frames, reading only its last bytes.

    A complete gzip member ends with ISIZE, the uncompressed size modulo 2**32. The file is
    taken as complete when ISIZE lies between ``frames_end`` and ``frames_end + TAIL_MAX``
    (modulo 2**32), that is, when the uncompressed file ends after the frames with at most
    ``TAIL_MAX`` bytes of further HDUs. A file cut short ends in compressed data, whose last 4
    bytes pass this test by chance with probability ``TAIL_MAX / 2**32`` (1.6%); the CRC is not
    checked, as that needs the whole file decompressed (use ``--deep`` for a full read).

    Parameters
    ----------
    path : str
        The ``.gz`` file.
    frames_end : int
        Uncompressed byte offset of the end of the frames' HDU data.

    Returns
    -------
    None
        Raises EOFError when the trailer does not fit.
    """
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        if fh.tell() < 18:
            raise EOFError("gzip file too short")
        fh.seek(-4, 2)
        isize = int.from_bytes(fh.read(4), "little")
    if (isize - frames_end) % 2 ** 32 > TAIL_MAX:
        raise EOFError(f"gzip trailer does not fit (ISIZE {isize}, frames end at {frames_end}): "
                       "file cut short or still arriving")


def zlib_error():
    """Return zlib's error class, for catching corrupt gzip data.

    Returns
    -------
    cls : type
        ``zlib.error``.
    """
    import zlib
    return zlib.error


def _skip(fh, n: int, path: str) -> None:
    """Move a stream forward by ``n`` bytes.

    Parameters
    ----------
    fh : file object
        Binary stream (plain or gzip).
    n : int
        Bytes to skip.
    path : str
        File path; for a plain file the skip is checked against the file size.

    Returns
    -------
    None
        Raises EOFError when the plain file ends before the target position. For gzip a short
        file is found by the next read.
    """
    if n <= 0:
        return
    if not path.endswith(".gz"):
        target = fh.tell() + n
        if target > os.fstat(fh.fileno()).st_size:
            raise EOFError("file ends inside an HDU's data")
        fh.seek(target)
    else:
        fh.seek(n, 1)


def card(headers: List[Tuple[int, str, fits.Header]], key: str):
    """Return a keyword's value from the first header that has it.

    Parameters
    ----------
    headers : list of (int, str, Header)
        The file's headers in HDU order.
    key : str
        FITS keyword.

    Returns
    -------
    value : any
        The value, or None when no header has it.
    """
    for _, _, h in headers:
        if key in h:
            return h[key]
    return None


def parse_time(v) -> Optional[dt.datetime]:
    """Parse a FITS date-time card value.

    Parameters
    ----------
    v : str or None
        ISO 8601 value such as '2026-12-19T05:07:12.345'.

    Returns
    -------
    t : datetime or None
        Naive datetime in the card's time scale (UTC for GNOMIC), or None if unparsable.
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


def layout_of(shape: Optional[Tuple[int, ...]]) -> str:
    """Name a frames' HDU layout from its shape.

    Parameters
    ----------
    shape : tuple of int or None
        NAXISn, slowest axis first.

    Returns
    -------
    layout : str
        'full' for 1024 x 4096 frames as read, 'subframe NYxNX' for anything else stored as
        detector X and Y, or 'none'.
    """
    if shape is None:
        return "none"
    ny, nx = shape[-2], shape[-1]
    return "full" if (ny, nx) == (1024, 4096) else f"subframe {ny}x{nx}"


def assemble(raw: np.ndarray) -> np.ndarray:
    """Turn a 1024 x 4096 frame as read into the detector picture, X to the right and Y up.

    The array A has rows 0-1023 = Q1|Q2 as read and rows 1024-2047 = Q5|Q6 flipped up-down
    (cold-test convention). The detector picture is D[Y, X] = A[2047 - X, 2047 - Y], the layout
    of gamma's subframe files (gnomic_subframe.py), shown with Y = 0 at the bottom.

    Parameters
    ----------
    raw : ndarray, shape (1024, 4096)
        One frame as read.

    Returns
    -------
    d : ndarray, shape (2048, 2048)
        D[Y, X].
    """
    a = np.vstack([raw[:, :2048], raw[::-1, 2048:]])
    return a[::-1, ::-1].T


def parse_name(name: str) -> Dict:
    """Split a file name into kind, target, UT date and number.

    Parameters
    ----------
    name : str
        File name. GNOMIC names follow ``NAME_RE``; any other name gets the kind ``OTHER:``
        followed by its pattern (every digit run replaced by '#', so files of one series share
        it), no target or UT date, and its last digit run as the number (-1 without one).

    Returns
    -------
    fields : dict
        ``kind``, ``target``, ``ut`` and ``num``.
    """
    m = NAME_RE.match(name)
    if m:
        return dict(kind=m.group("kind") or "", target=m.group("target") or "", ut=m.group("ut"),
                    num=int(m.group("num")))
    stem = re.sub(r"\.fits(\.gz)?$", "", name, flags=re.I)
    digits = re.findall(r"\d+", stem)
    return dict(kind="OTHER:" + re.sub(r"\d+", "#", stem), target="", ut="",
                num=int(digits[-1]) if digits else -1)


def file_row(path: str, root: str, res: Dict) -> Dict:
    """Build a files.csv row from a scan.

    Parameters
    ----------
    path : str
        File path.
    root : str
        Data root, for the relative path.
    res : dict
        Output of ``scan_file``.

    Returns
    -------
    row : dict
        Columns of files.csv.
    """
    name = os.path.basename(path)
    nm = parse_name(name)
    st = os.stat(path)
    hd = res["headers"]
    row = OrderedDict(
        path=os.path.relpath(path, root), dir=os.path.relpath(os.path.dirname(path), root),
        name=name, gz=path.endswith(".gz"), size_mb=round(st.st_size / 1e6, 3),
        mtime=dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%dT%H:%M:%S"),
        kind=nm["kind"], target=nm["target"], ut=nm["ut"], num=nm["num"],
        status=res["status"], layout=layout_of(res["shape"]),
        shape="x".join(str(v) for v in res["shape"]) if res["shape"] else "",
        n_frames_hdu=res["shape"][0] if res["shape"] and len(res["shape"]) == 3 else (1 if res["shape"] else 0),
        frames_hdu=res["frames_hdu"] if res["frames_hdu"] is not None else "",
        extnames="|".join(e for _, e, _ in hd))
    for k in MAIN_CARDS:
        v = card(hd, k)
        row[k] = "" if v is None else v
    row["optics"] = json.dumps(optics_cards(hd), sort_keys=True)
    row["offsets"] = json.dumps(offset_cards(hd), sort_keys=True)
    return row


def offset_cards(headers: List[Tuple[int, str, fits.Header]]) -> Dict[str, float]:
    """Collect the telescope offsets of a file, rounded.

    Parameters
    ----------
    headers : list of (int, str, Header)
        The file's headers.

    Returns
    -------
    offsets : dict
        Keyword to value rounded to ``OFFSET_ROUND`` decimals, for keywords matching
        ``OFFSET_RE`` whose value is a number, first header first.
    """
    out: Dict[str, float] = {}
    for _, _, h in headers:
        for k in h.keys():
            if k and k not in out and OFFSET_RE.match(k):
                try:
                    out[k] = round(float(h[k]), OFFSET_ROUND) + 0.0
                except (TypeError, ValueError):
                    pass
    return out


def optics_cards(headers: List[Tuple[int, str, fits.Header]]) -> Dict[str, str]:
    """Collect the cards that name the optics or the telescope offset.

    Parameters
    ----------
    headers : list of (int, str, Header)
        The file's headers.

    Returns
    -------
    cards : dict
        Keyword to value as text, for keywords matching ``OPTICS_RE``, first header first.
    """
    out: Dict[str, str] = {}
    for _, _, h in headers:
        for k in h.keys():
            if k and k not in out and OPTICS_RE.search(k):
                out[k] = str(h[k]).strip()
    return out


def _scan_task(args) -> Tuple[Dict, Dict]:
    """Scan one file in a worker process.

    Parameters
    ----------
    args : tuple
        (path, root, deep).

    Returns
    -------
    row : dict
        files.csv row.
    cards : dict
        Keyword to (HDU label, value as text), for the header-card inventory.
    """
    path, root, deep = args
    res = scan_file(path, deep=deep)
    row = file_row(path, root, res)
    cards = {}
    for k, ext, h in res["headers"]:
        for key in h.keys():
            if key in ("", "COMMENT", "HISTORY") or key in cards:
                continue
            cards[key] = (f"{k}:{ext}", str(h[key]).strip()[:60])
    return row, cards


def find_files(root: str, skip_dirs: Tuple[str, ...] = ("old",)) -> Tuple[List[str], Dict[str, Counter]]:
    """List the FITS files under the data root.

    Parameters
    ----------
    root : str
        Data root.
    skip_dirs : tuple of str, default ("old",)
        Names of top-level folders of the root that are counted but not read.

    Returns
    -------
    files : list of str
        Paths of ``*.fits`` and ``*.fits.gz`` files (any name; case ignored), sorted, outside
        ``skip_dirs`` and outside folders whose name starts with '_' or '.' (sync staging such
        as ``_incoming``, ``_to_delete``, ``__pycache__``).
    other : dict
        For each directory (relative to the root), a Counter of what else is there: 'skipped
        folder files', 'staging folder files', 'partial (.part)', 'other'.
    """
    files: List[str] = []
    other: Dict[str, Counter] = defaultdict(Counter)
    for d, subdirs, names in os.walk(root):
        rel = os.path.relpath(d, root)
        keep = []
        for s in sorted(subdirs):
            if s.startswith(("_", ".")) or (rel == "." and s in skip_dirs):
                n = sum(len(f) for _, _, f in os.walk(os.path.join(d, s)))
                what = "staging folder files" if s.startswith(("_", ".")) else "skipped folder files"
                other[os.path.join(rel, s)][what] += n
            else:
                keep.append(s)
        subdirs[:] = keep
        for n in names:
            p = os.path.join(d, n)
            if re.search(r"\.fits(\.gz)?$", n, re.I) and not n.startswith("."):
                files.append(p)
            elif n.endswith(".part"):
                other[rel]["partial (.part)"] += 1
            elif not n.startswith("."):
                other[rel]["other"] += 1
    return sorted(files), other


def build_sequences(rows: List[Dict]) -> List[Dict]:
    """Group files into sequences.

    Files are first split into name families (directory, kind, target and UT date of the name),
    since one folder can hold several families whose file numbers overlap. Within a family they
    are ordered by DATE-OBS (then file number and name), and a sequence is a run of files with
    the same OBJECT, EXPTIME, FRAMETIM, frame count, layout and optics cards. A file number that
    does not follow the previous one, or more than ``max(300 s, 10 x median spacing)`` between
    DATE-OBS values, also starts a new sequence.

    Parameters
    ----------
    rows : list of dict
        files.csv rows; each gets a ``seq`` column.

    Returns
    -------
    seqs : list of dict
        One sequences.csv row per sequence.
    """
    def key(r):
        """Settings that must match within a sequence (OBJECT, timing, frames, layout, optics)."""
        return (str(r["OBJECT"]).strip(), _round(r["EXPTIME"]), _round(r["FRAMETIM"]),
                r["n_frames_hdu"], r["layout"], r["optics"])

    def order(r):
        """Sort key: DATE-OBS (files without one last), then file number and name."""
        t = parse_time(r["DATE-OBS"])
        return (t is None, t or dt.datetime.min, r["num"], r["name"])

    by_fam: Dict[Tuple[str, str, str, str], List[Dict]] = defaultdict(list)
    for r in rows:
        by_fam[(r["dir"], r["kind"], r["target"], r["ut"])].append(r)
    seqs: List[Dict] = []
    for fam in sorted(by_fam, key=lambda k: (k[0], min((order(r)[:2] for r in by_fam[k])))):
        rs = sorted(by_fam[fam], key=order)
        times = [parse_time(r["DATE-OBS"]) for r in rs]
        steps = [(b - a).total_seconds() for a, b in zip(times, times[1:]) if a and b and b > a]
        gap = max(300.0, 10 * float(np.median(steps))) if steps else 300.0
        cur: List[int] = []
        for i, r in enumerate(rs):
            new = not cur
            if cur:
                p = rs[cur[-1]]
                tp, tc = times[cur[-1]], times[i]
                new = (key(r) != key(p) or (r["num"] >= 0 and p["num"] >= 0 and r["num"] != p["num"] + 1)
                       or (tp and tc and (tc - tp).total_seconds() > gap))
            if new and cur:
                seqs.append(_seq_row([rs[j] for j in cur], [times[j] for j in cur], len(seqs)))
                cur = []
            cur.append(i)
        if cur:
            seqs.append(_seq_row([rs[j] for j in cur], [times[j] for j in cur], len(seqs)))
    return seqs


def _round(v):
    """Round a numeric card for comparison, leaving other values as text.

    Parameters
    ----------
    v : any
        Card value.

    Returns
    -------
    v : float or str
        ``round(v, 3)`` for numbers, else the text.
    """
    try:
        return round(float(v), 3)
    except (TypeError, ValueError):
        return str(v).strip()


def _num(v) -> Optional[float]:
    """Convert a card value to a float.

    Parameters
    ----------
    v : any
        Card value.

    Returns
    -------
    x : float or None
        The number, or None when it is missing, not a number or 999 (an invalid LBT_PARA).
    """
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) or x == 999 else x


def _seq_row(rs: List[Dict], ts: List[Optional[dt.datetime]], n: int) -> Dict:
    """Summarize one sequence.

    Parameters
    ----------
    rs : list of dict
        The sequence's files.csv rows, in order.
    ts : list of datetime or None
        Their DATE-OBS values.
    n : int
        Sequence index, used for the id.

    Returns
    -------
    row : dict
        sequences.csv row. ``t_frames_s`` is the summed NFRAMES x EXPTIME over the files that
        carry both (EXPTIME in s, as in GNOMIC headers), ``efficiency`` that over the span from
        the first DATE-OBS to the last DATE-END, ``pa_range_deg`` the spread of LBT_PARA and
        LBT_PAE (999 left out), and ``n_positions`` / ``positions`` the distinct rounded
        telescope offsets with their file counts, in order of first use.
    """
    sid = f"S{n:04d}"
    for r in rs:
        r["seq"] = sid
    t_ok = [t for t in ts if t]
    ends = [parse_time(r["DATE-END"]) for r in rs]
    ends = [t for t in ends if t]
    t_frames = 0.0
    for r in rs:
        nf, ex = _num(r["NFRAMES"]) or r["n_frames_hdu"], _num(r["EXPTIME"])
        if nf and ex:
            t_frames += nf * ex
    span = (max(ends) - min(t_ok)).total_seconds() if t_ok and ends else None
    pas = [x for r in rs for x in (_num(r["LBT_PARA"]), _num(r["LBT_PAE"])) if x is not None]
    statuses = Counter("ok" if r["status"] == "ok" else r["status"].split(":")[0] for r in rs)
    pos = Counter()
    for r in rs:
        o = json.loads(r.get("offsets") or "{}")
        pos[" ".join(f"{k}={v:g}" for k, v in sorted(o.items()))] += 1
    f = rs[0]
    return OrderedDict(
        seq=sid, dir=f["dir"], ut=f["ut"], kind=f["kind"], target=f["target"],
        OBJECT=f["OBJECT"], EXPTIME=f["EXPTIME"], FRAMETIM=f["FRAMETIM"],
        frames_per_file=f["n_frames_hdu"], layout=f["layout"], n_files=len(rs),
        first=f["name"], last=rs[-1]["name"], nums=f"{f['num']}-{rs[-1]['num']}",
        start=min(t_ok).isoformat() if t_ok else "", end=max(ends).isoformat() if ends else "",
        span_min=round(span / 60, 2) if span else "",
        t_frames_s=round(t_frames, 2) if t_frames else "",
        efficiency=round(t_frames / span, 3) if span and t_frames else "",
        pa_start=pas[0] if pas else "", pa_end=pas[-1] if pas else "",
        pa_range_deg=round(max(pas) - min(pas), 2) if pas else "",
        n_positions=len([p for p in pos if p]),
        positions="; ".join(f"{p} ({n})" for p, n in pos.items() if p),
        size_gb=round(sum(r["size_mb"] for r in rs) / 1e3, 2),
        status=";".join(f"{k} {v}" for k, v in sorted(statuses.items())),
        optics=f["optics"])


def quicklook(seq: Dict, rows: List[Dict], root: str, out_png: str) -> str:
    """Draw frame 0 of a sequence's first file and its difference from the middle file.

    Parameters
    ----------
    seq : dict
        sequences.csv row.
    rows : list of dict
        The sequence's files.csv rows, in order.
    root : str
        Data root.
    out_png : str
        Output PNG path (must not exist).

    Returns
    -------
    note : str
        '' when drawn, else why not. The left panel uses Inferno with limits at the 1st and
        99th percentiles; the right panel, a signed difference, uses Viridis with symmetric
        limits at the 99th percentile of its absolute value, so stuck pixels cancel and a nod
        or moving source shows as a positive and negative pair.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return "no complete file"
    first, mid = ok[0], ok[len(ok) // 2]
    imgs = []
    for r in (first, mid):
        res = scan_file(os.path.join(root, r["path"]), want_frame=True)
        if res["frame"] is None:
            return f"frame 0 not read: {res['status']}"
        fr = res["frame"]
        imgs.append(assemble(fr) if fr.shape == (1024, 4096) else fr)
    if imgs[0].shape != imgs[1].shape:
        return "shapes differ"
    diff = imgs[0] - imgs[1]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
    lo, hi = np.nanpercentile(imgs[0], [1, 99])
    im = axs[0].imshow(imgs[0], origin="lower", cmap="inferno", vmin=lo, vmax=hi, interpolation="nearest")
    fig.colorbar(im, ax=axs[0], label="Counts (ADU)", shrink=0.85)
    axs[0].set_title(f"Frame 0 of {first['name']}", fontsize=8)
    s = np.nanpercentile(np.abs(diff), 99) if np.isfinite(diff).any() else 1.0
    im = axs[1].imshow(diff, origin="lower", cmap="viridis", vmin=-s, vmax=s, interpolation="nearest")
    fig.colorbar(im, ax=axs[1], label="Difference (ADU)", shrink=0.85)
    axs[1].set_title(f"Minus Frame 0 of {mid['name']}" if mid is not first else "Single File: Difference Is Zero",
                     fontsize=8)
    for ax in axs:
        ax.set_xlabel("Detector X (px)" if seq["layout"] == "full" else "Subframe X (px)")
        ax.set_ylabel("Detector Y (px)" if seq["layout"] == "full" else "Subframe Y (px)")
        for sp in ax.spines.values():
            sp.set_visible(True)
    fig.suptitle(f"{seq['seq']}: {seq['dir']}, {seq['kind'] or '-'} {seq['target'] or ''}, "
                 f"EXPTIME {seq['EXPTIME']} s, Frame Period {seq['FRAMETIM']} s, {seq['n_files']} Files",
                 fontsize=9)
    if os.path.exists(out_png):
        plt.close(fig)
        return "exists, not overwritten"
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return ""


def log_text(path: str) -> Optional[str]:
    """Extract the text of a log file.

    Parameters
    ----------
    path : str
        Log file.

    Returns
    -------
    text : str or None
        Plain text for txt, md, log, csv, tsv, json and rtf (control words stripped roughly),
        paragraphs of a docx, and tab-separated rows of every sheet of an xlsx; None for other
        types.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md", ".log", ".csv", ".tsv", ".json", ".dat", ""):
        with open(path, "rb") as fh:
            return fh.read().decode("utf-8", "replace")
    if ext == ".rtf":
        with open(path, "rb") as fh:
            t = fh.read().decode("latin-1", "replace")
        t = re.sub(r"\\par[d]?", "\n", t)
        t = re.sub(r"\\[a-zA-Z]+-?\d* ?|[{}]", "", t)
        return t
    if ext == ".docx":
        with zipfile.ZipFile(path) as z:
            x = z.read("word/document.xml").decode("utf-8", "replace")
        paras = re.findall(r"<w:p[ >].*?</w:p>", x, re.S)
        return "\n".join("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, re.S)) for p in paras)
    if ext == ".xlsx":
        return _xlsx_text(path)
    return None


def _xlsx_text(path: str) -> str:
    """Extract every sheet of an xlsx file as tab-separated rows.

    Parameters
    ----------
    path : str
        Workbook.

    Returns
    -------
    text : str
        Each sheet as '## <sheet file>' followed by one line per row, cells in column order.
    """
    import html
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            sx = z.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            for si in re.findall(r"<si>(.*?)</si>", sx, re.S):
                shared.append(html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S))))
        parts = []
        for name in sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)):
            sx = z.read(name).decode("utf-8", "replace")
            parts.append(f"## {os.path.basename(name)}")
            for row in re.findall(r"<row[^>]*>(.*?)</row>", sx, re.S):
                cells = []
                for attrs, body in re.findall(r"<c([^>]*)>(.*?)</c>", row, re.S):
                    v = re.search(r"<v>(.*?)</v>", body, re.S)
                    t = re.search(r"<t[^>]*>(.*?)</t>", body, re.S)
                    if 't="s"' in attrs and v:
                        cells.append(shared[int(v.group(1))])
                    elif v:
                        cells.append(html.unescape(v.group(1)))
                    elif t:
                        cells.append(html.unescape(t.group(1)))
                    else:
                        cells.append("")
                parts.append("\t".join(cells))
        return "\n".join(parts)


def write_csv(path: str, rows: List[Dict]) -> None:
    """Write rows to a new CSV file.

    Parameters
    ----------
    path : str
        Output path; must not exist.
    rows : list of dict
        Rows; the columns are the union of their keys, in first-seen order.

    Returns
    -------
    None
        Writes ``path`` (mode 'x', so an existing file raises FileExistsError).
    """
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def summarize(rows, seqs, other, card_rows, root, logs_info, ql_notes) -> str:
    """Write the Markdown summary.

    Parameters
    ----------
    rows : list of dict
        files.csv rows.
    seqs : list of dict
        sequences.csv rows.
    other : dict
        Non-GNOMIC contents by directory (``find_files``).
    card_rows : list of dict
        header_cards.csv rows.
    root : str
        Data root.
    logs_info : str
        One line about the logs folder.
    ql_notes : dict
        Sequence id to a note on its quick look ('' when drawn).

    Returns
    -------
    text : str
        The summary.
    """
    L = ["# GNOMIC Data Assessment", "",
         f"- Data root: `{root}`; written {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC.",
         f"- {len(rows)} FITS files, {sum(r['size_mb'] for r in rows) / 1e3:.1f} GB, in "
         f"{len(set(r['dir'] for r in rows))} folders; {len(seqs)} sequences.",
         f"- Logs: {logs_info}", ""]
    bad = [r for r in rows if r["status"] != "ok"]
    L += [f"- Files not complete or not readable: {len(bad)} (listed below; files still arriving show as truncated)."]
    names = Counter(os.path.join(r["dir"], r["name"].replace(".gz", "")) for r in rows)
    dup = [k for k, v in names.items() if v > 1]
    L += [f"- Files present both as .fits and .fits.gz: {len(dup)}.", ""]

    L += ["## Folders", "", "| Folder | Files | GB | UT dates | Kinds | Layouts |", "|---|---|---|---|---|---|"]
    by_dir = defaultdict(list)
    for r in rows:
        by_dir[r["dir"]].append(r)
    for d in sorted(by_dir):
        rs = by_dir[d]
        L.append(f"| `{d}` | {len(rs)} | {sum(r['size_mb'] for r in rs) / 1e3:.1f} | "
                 f"{', '.join(sorted(set(r['ut'] for r in rs)))} | "
                 f"{', '.join(f'{k or chr(45)} {v}' for k, v in Counter(r['kind'] for r in rs).most_common())} | "
                 f"{', '.join(f'{k} {v}' for k, v in Counter(r['layout'] for r in rs).most_common())} |")
    if other:
        L += ["", "Other contents (not read):", ""]
        for d in sorted(other):
            L.append(f"- `{d}`: " + ", ".join(f"{k} {v}" for k, v in sorted(other[d].items())))

    L += ["", "## Sequences", "",
          "EXPTIME and frame period in s, as in the headers. Efficiency = summed frame exposure / (last DATE-END − first DATE-OBS). "
          "PA range from LBT_PARA and LBT_PAE (999 left out). Positions: distinct telescope offsets (ROFFSET/LOFFSET, rounded to 0.01), listed in sequences.csv.", "",
          "| Seq | Folder | UT | Kind | Target | OBJECT | EXPTIME / Period | Frames × Files | Layout | Start (UTC) | Span (min) | Eff. | PA Range (°) | Positions | GB | Status | Quick Look |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in seqs:
        L.append(f"| {s['seq']} | `{s['dir']}` | {s['ut']} | {s['kind']} | {s['target']} | {s['OBJECT']} | "
                 f"{s['EXPTIME']} / {s['FRAMETIM']} | {s['frames_per_file']} × {s['n_files']} | {s['layout']} | "
                 f"{s['start'][:19]} | {s['span_min']} | {s['efficiency']} | {s['pa_range_deg']} | {s['n_positions']} | {s['size_gb']} | "
                 f"{s['status']} | {ql_notes.get(s['seq'], 'off') or 'yes'} |")

    L += ["", "## Header Cards by Folder and UT Date", "",
          "Number of distinct keywords per folder and night, and the keywords present on one night but not the other within the same kind of file.", ""]
    groups = defaultdict(set)
    for c in card_rows:
        groups[(c["dir"], c["ut"])].add(c["keyword"])
    for (d, ut), ks in sorted(groups.items()):
        L.append(f"- `{d}` UT {ut}: {len(ks)} keywords")
    uts = sorted(set(ut for _, ut in groups))
    allk = {ut: set().union(*[ks for (d, u), ks in groups.items() if u == ut]) for ut in uts}
    for a in uts:
        for b in uts:
            if a < b:
                only_b, only_a = sorted(allk[b] - allk[a]), sorted(allk[a] - allk[b])
                L.append(f"- In UT {b} files but not UT {a}: {len(only_b)}: {', '.join(only_b[:80])}"
                         + (" ..." if len(only_b) > 80 else ""))
                L.append(f"- In UT {a} files but not UT {b}: {len(only_a)}: {', '.join(only_a[:80])}")
    if bad:
        L += ["", "## Files Not Complete or Not Readable", ""]
        for r in bad[:500]:
            L.append(f"- `{r['path']}`: {r['status']}")
        if len(bad) > 500:
            L.append(f"- ... and {len(bad) - 500} more (files.csv)")
    return "\n".join(L) + "\n"


def main(argv: List[str]) -> int:
    """Run the assessment.

    Parameters
    ----------
    argv : list of str
        Command-line arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 when the data root is missing or the output folder exists.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--logs", default=DEFAULT_LOGS)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-quicklook", action="store_true")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--include-old", action="store_true", help="also read the data root's old/ folder")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.data_root)
    if not os.path.isdir(root):
        print(f"no data root {root}", file=sys.stderr)
        return 2
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = os.path.abspath(a.out or os.path.join(os.path.dirname(root), "reduction", f"assess_{stamp}"))
    if os.path.exists(out):
        print(f"output folder {out} exists; nothing written", file=sys.stderr)
        return 2
    os.makedirs(out)
    t0 = time.time()
    print(f"data root {root}\noutput    {out}", flush=True)

    files, other = find_files(root, skip_dirs=() if a.include_old else ("old",))
    print(f"{len(files)} FITS files; reading headers with {a.workers} workers", flush=True)
    rows, card_rows = [], []
    inv: Dict[Tuple[str, str, str], Dict] = {}
    last = time.time()
    tasks = [(p, root, a.deep) for p in files]
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    it = pool.map(_scan_task, tasks, chunksize=2) if pool else map(_scan_task, tasks)
    for i, (row, cards) in enumerate(it, 1):
        rows.append(row)
        for key, (hdu, val) in cards.items():
            e = inv.setdefault((row["dir"], row["ut"], key), {"hdu": hdu, "n": 0, "values": []})
            e["n"] += 1
            if val not in e["values"] and len(e["values"]) < 5:
                e["values"].append(val)
        if time.time() - last > 10 or i == len(tasks):
            el = time.time() - t0
            print(f"  {i}/{len(tasks)} files, {el:.0f} s, about {el / i * (len(tasks) - i):.0f} s left", flush=True)
            last = time.time()
    if pool:
        pool.shutdown()
    for (d, ut, key), e in sorted(inv.items()):
        card_rows.append(OrderedDict(dir=d, ut=ut, keyword=key, hdu=e["hdu"], n_files=e["n"],
                                     values=" | ".join(e["values"])))

    seqs = build_sequences(rows)
    rows.sort(key=lambda r: (r["dir"], r["ut"], r["num"], r["name"]))
    ql_notes: Dict[str, str] = {}
    if not a.no_quicklook:
        qd = os.path.join(out, "quicklook")
        os.makedirs(qd)
        by_seq = defaultdict(list)
        for r in rows:
            by_seq[r["seq"]].append(r)
        for k, s in enumerate(seqs, 1):
            try:
                ql_notes[s["seq"]] = quicklook(s, by_seq[s["seq"]], root, os.path.join(qd, f"{s['seq']}.png"))
            except Exception as exc:   # a quick look must not stop the inventory
                ql_notes[s["seq"]] = f"failed: {type(exc).__name__}: {exc}"
            if k % 10 == 0 or k == len(seqs):
                print(f"  quick looks {k}/{len(seqs)}", flush=True)

    logs_info = f"`{a.logs}` not found" if a.logs else "no logs folder given (--logs or GNOMIC_LOGS_DIR)"
    if a.logs and os.path.isdir(a.logs):
        lrows, parts = [], [f"# Observing Logs\n\nFrom `{a.logs}`.\n"]
        for d, _, names in os.walk(a.logs):
            for n in sorted(names):
                if n.startswith("."):
                    continue
                p = os.path.join(d, n)
                rel = os.path.relpath(p, a.logs)
                try:
                    txt = log_text(p)
                    note = "text extracted" if txt is not None else "listed only"
                except Exception as exc:
                    txt, note = None, f"failed: {type(exc).__name__}: {exc}"
                st = os.stat(p)
                lrows.append(OrderedDict(file=rel, size_kb=round(st.st_size / 1e3, 1),
                                         mtime=dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%dT%H:%M:%S"),
                                         text=note))
                if txt is not None:
                    parts.append(f"\n---\n\n## {rel}\n\n```\n{txt.rstrip()}\n```\n")
        write_csv(os.path.join(out, "logs_files.csv"), lrows)
        with open(os.path.join(out, "logs_text.md"), "x") as fh:
            fh.write("".join(parts))
        logs_info = f"`{a.logs}`: {len(lrows)} files, {sum(r['text'] == 'text extracted' for r in lrows)} with text extracted"

    write_csv(os.path.join(out, "files.csv"), rows)
    write_csv(os.path.join(out, "sequences.csv"), seqs)
    write_csv(os.path.join(out, "header_cards.csv"), card_rows)
    with open(os.path.join(out, "summary.md"), "x") as fh:
        fh.write(summarize(rows, seqs, other, card_rows, root, logs_info, ql_notes))
    with open(os.path.join(out, "run.json"), "x") as fh:
        json.dump({"argv": sys.argv, "script": os.path.abspath(__file__), "python": sys.version,
                   "numpy": np.__version__, "astropy": __import__("astropy").__version__,
                   "start_utc": stamp, "seconds": round(time.time() - t0, 1)}, fh, indent=1)
    print(f"done in {time.time() - t0:.0f} s: {out}/summary.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
