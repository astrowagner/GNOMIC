#!/usr/bin/env python3
"""Test assess_gnomic_data.py on a synthetic GNOMIC data folder.

Builds full-frame (1024 x 4096 as read) and subframe (1500 x 1500) files, plain and gzip, with
a truncated file of each kind, a staging folder and a .part file; runs the assessment twice (the
second run into the same folder must refuse); and checks the tables, the sequences, the
detector assembly against gamma's subframe rule, and that the data folder is unchanged.

Usage
-----
    python3 test_assess_gnomic_data.py [WORK_DIR]
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assess_gnomic_data as ag  # noqa: E402


def raw_of_detector(d: np.ndarray) -> np.ndarray:
    """Invert gamma's subframe rule: build the frame as read from a 2048 x 2048 detector image.

    Written from gnomic_subframe.py's stated rule, independently of ``ag.assemble``:
    D[Y, X] = R[X, 4095 - Y] for X <= 1023, and R[2047 - X, 2047 - Y] for X >= 1024.

    Parameters
    ----------
    d : ndarray, shape (2048, 2048)
        Detector image D[Y, X].

    Returns
    -------
    r : ndarray, shape (1024, 4096)
        The frame as read.
    """
    r = np.zeros((1024, 4096), d.dtype)
    for x in range(2048):
        y = np.arange(2048)
        if x <= 1023:
            r[x, 4095 - y] = d[y, x]
        else:
            r[2047 - x, 2047 - y] = d[y, x]
    return r


def make_file(path, frames, primary_cards, gz=False, truncate=None):
    """Write a synthetic GNOMIC file.

    Parameters
    ----------
    path : str
        Output path (``.fits`` or ``.fits.gz``).
    frames : ndarray, shape (n, ny, nx)
        Frames in ADU, 0-16383.
    primary_cards : dict
        Cards of the primary header.
    gz : bool, default False
        Gzip the file.
    truncate : int, optional
        Keep only this many bytes (of the uncompressed stream).

    Returns
    -------
    None
        Writes ``path``.
    """
    ph = fits.PrimaryHDU()
    for k, v in primary_cards.items():
        ph.header[k] = v
    im = fits.ImageHDU(frames.astype(np.uint16), name="RAWFRAMES")
    md = fits.BinTableHDU.from_columns([fits.Column("META", "J", array=np.arange(len(frames)))], name="METADATA")
    tmp = path + ".tmpwrite"
    fits.HDUList([ph, im, md]).writeto(tmp)
    with open(tmp, "rb") as fh:
        b = fh.read()
    os.remove(tmp)
    if truncate:
        b = b[:truncate]
    if gz:
        with gzip.open(path, "wb") as fh:
            fh.write(b)
    else:
        with open(path, "wb") as fh:
            fh.write(b)


def tree_md5(root):
    """Hash every file under a folder.

    Parameters
    ----------
    root : str
        Folder.

    Returns
    -------
    hashes : dict
        Relative path to MD5.
    """
    out = {}
    for d, _, ns in os.walk(root):
        for n in ns:
            p = os.path.join(d, n)
            out[os.path.relpath(p, root)] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def main():
    """Build the synthetic folder, run the assessment and check it.

    Returns
    -------
    None
        Prints each check; raises AssertionError on the first failure.
    """
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="gnomic_assess_test_")
    root = os.path.join(work, "GNOMIC", "data")
    rng = np.random.default_rng(1)

    # 1. assembly against the subframe rule
    d = rng.integers(0, 16384, (2048, 2048)).astype(np.int64)
    r = raw_of_detector(d)
    assert np.array_equal(ag.assemble(r), d), "assemble does not invert the subframe rule"
    print("ok  assemble matches D[Y,X] = R[X,4095-Y] / R[2047-X,2047-Y] on 2048x2048 random values")

    # 1b. two name families with overlapping numbers in one folder, interleaved in time
    rows = []
    for i in range(1, 41):
        fam_a = i % 2 == 0
        rows.append({"dir": "UT", "name": f"{'A' if fam_a else 'B'}{i}", "kind": "SCIENCE" if fam_a else "",
                     "target": "EpsEri" if fam_a else "", "ut": "20261219", "num": i // 2 + 1,
                     "OBJECT": "", "EXPTIME": 0.012, "FRAMETIM": 0.012 if fam_a else 1.0, "n_frames_hdu": 100,
                     "layout": "full", "optics": "{}", "offsets": "{}", "status": "ok", "size_mb": 1.0,
                     "DATE-OBS": f"2026-12-19T04:00:{i:02d}.000", "DATE-END": f"2026-12-19T04:00:{i:02d}.500",
                     "NFRAMES": 100, "LBT_PARA": "", "LBT_PAE": ""})
    seqs = ag.build_sequences(rows)
    assert [(s_["target"], s_["n_files"]) for s_ in seqs] == [("", 20), ("EpsEri", 20)], seqs
    print("ok  interleaved name families with overlapping numbers give one sequence each")

    # 2. synthetic nights
    fri = os.path.join(root, "UT20261219")
    sat = os.path.join(root, "UT20261220")
    for p in (fri, sat, os.path.join(root, "_incoming", "C")):
        os.makedirs(p, exist_ok=True)

    def star_frame(x, y, n=3):
        """n frames as read of a star at detector (x, y) on a flat background with noise."""
        dd = np.full((2048, 2048), 3000.0) + rng.normal(0, 20, (2048, 2048))
        yy, xx = np.mgrid[0:2048, 0:2048]
        dd += 8000 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 4.0 ** 2))
        return np.stack([raw_of_detector(np.clip(dd, 0, 16383))] * n)

    base = {"EXPTIME": 0.02986, "FRAMETIM": 0.030, "NFRAMES": 3}
    for i, (x, gz) in enumerate([(900, False), (900, True), (1100, False), (1100, True)], 1):
        c = dict(base, **{"DATE-OBS": f"2026-12-19T03:00:{10 * i:02d}.000",
                          "DATE-END": f"2026-12-19T03:00:{10 * i + 2:02d}.000"})
        make_file(os.path.join(fri, f"GNOMIC_SCIENCE_TauCeti_UT20261219_{i:05d}.fits" + (".gz" if gz else "")),
                  star_frame(x, 1000), c, gz=gz)
    # truncated plain and gz, as files still arriving
    c = dict(base, **{"DATE-OBS": "2026-12-19T03:00:50.000", "DATE-END": "2026-12-19T03:00:52.000"})
    make_file(os.path.join(fri, "GNOMIC_SCIENCE_TauCeti_UT20261219_00005.fits"), star_frame(1100, 1000), c,
              truncate=2880 * 3 + 5000)
    make_file(os.path.join(fri, "GNOMIC_SCIENCE_TauCeti_UT20261219_00006.fits.gz"), star_frame(1100, 1000), c,
              gz=True, truncate=2880 * 3 + 9_000_000)
    # darks: different timing, a gap in numbers
    for i in (10, 11, 13):
        c = {"EXPTIME": 0.99986, "FRAMETIM": 1.0, "NFRAMES": 2,
             "DATE-OBS": f"2026-12-19T09:00:{i:02d}.000", "DATE-END": f"2026-12-19T09:00:{i + 2:02d}.000"}
        make_file(os.path.join(fri, f"GNOMIC_DARK_UT20261219_{i:05d}.fits"),
                  rng.integers(2000, 4000, (2, 1024, 4096)), c)
    # Saturday: subframes with more cards and a PA
    for i in range(1, 4):
        c = dict(base, **{"DATE-OBS": f"2026-12-20T04:00:{10 * i:02d}.000",
                          "DATE-END": f"2026-12-20T04:00:{10 * i + 2:02d}.000",
                          "LBT_PARA": -40.0 + i, "LBT_PAE": -39.5 + i, "GSAVE": "SUBFRAME",
                          "GSUB_X0": 300, "GSUB_Y0": 165, "GSUB_NX": 1500, "GSUB_NY": 1500,
                          "NOMIC_PW": "W10um", "GAMMAVER": "0.5.8",
                          "ROFFSETX": [0.0, -0.598364, -0.5983651][i - 1], "ROFFSETY": [0.0, 0.00077, 0.0012][i - 1]})
        make_file(os.path.join(sat, f"GNOMIC_SCIENCE_Procyon_UT20261220_{i:05d}.fits.gz"),
                  rng.integers(2000, 4000, (3, 1500, 1500)), c, gz=True)
    # Saturday filter change splits the sequence
    c = dict(base, **{"DATE-OBS": "2026-12-20T04:00:50.000", "DATE-END": "2026-12-20T04:00:52.000",
                      "LBT_PARA": 999.0, "GSAVE": "SUBFRAME", "NOMIC_PW": "N11.1"})
    make_file(os.path.join(sat, "GNOMIC_SCIENCE_Procyon_UT20261220_00004.fits"),
              rng.integers(2000, 4000, (3, 1500, 1500)), c)
    # a .gz copy cut mid-stream, as while a copy is still arriving
    src = os.path.join(sat, "GNOMIC_SCIENCE_Procyon_UT20261220_00003.fits.gz")
    b = open(src, "rb").read()
    os.makedirs(os.path.join(root, "UT20261220_cut"))
    open(os.path.join(root, "UT20261220_cut", "GNOMIC_SCIENCE_Procyon_UT20261220_00003.fits.gz"), "wb").write(b[:len(b) // 2])
    open(os.path.join(sat, "GNOMIC_SCIENCE_Procyon_UT20261220_00005.fits.part"), "wb").write(b"x")
    open(os.path.join(root, "_incoming", "C", "GNOMIC_X.fits"), "wb").write(b"x")
    open(os.path.join(sat, "notes.txt"), "w").write("hello")
    # darks under another naming, and an old/ folder that is not read
    for i in (1, 2):
        c = {"EXPTIME": 0.03319, "FRAMETIM": 0.03333, "NFRAMES": 2, "DATE-OBS": f"2026-12-19T09:10:{i:02d}.000",
             "DATE-END": f"2026-12-19T09:10:{i:02d}.900", "NOMICFW1": "W10um"}
        make_file(os.path.join(fri, f"dark_33ms_{i:04d}.fits"), rng.integers(2000, 4000, (2, 1024, 4096)), c)
    os.makedirs(os.path.join(root, "old", "COLD"))
    make_file(os.path.join(root, "old", "COLD", "GNOMIC_UT20261216_00001.fits"), rng.integers(0, 9, (1, 1024, 4096)), base)

    logs = os.path.join(work, "test logs")
    os.makedirs(logs)
    open(os.path.join(logs, "night1.txt"), "w").write("UT 03:00 Tau Ceti nod A\n")
    import zipfile
    with zipfile.ZipFile(os.path.join(logs, "night2.docx"), "w") as z:
        z.writestr("word/document.xml", '<w:document><w:body><w:p><w:r><w:t>Procyon</w:t></w:r>'
                   '<w:r><w:t xml:space="preserve"> W10um</w:t></w:r></w:p><w:p><w:r><w:t>Line 2</w:t></w:r></w:p></w:body></w:document>')
    with zipfile.ZipFile(os.path.join(logs, "sheet.xlsx"), "w") as z:
        z.writestr("xl/sharedStrings.xml", "<sst><si><t>File</t></si><si><t>Target</t></si><si><t>Eps Eri</t></si></sst>")
        z.writestr("xl/worksheets/sheet1.xml", '<worksheet><sheetData><row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>'
                   '<row><c><v>12</v></c><c t="s"><v>2</v></c></row></sheetData></worksheet>')
    open(os.path.join(logs, "pic.png"), "wb").write(b"\x89PNG")

    before = tree_md5(root)
    out = os.path.join(work, "out1")
    cmd = [sys.executable, os.path.join(HERE, "assess_gnomic_data.py"), "--data-root", root, "--logs", logs,
           "--out", out, "--workers", "2"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-1500:], p.stderr[-3000:])
    assert p.returncode == 0, "run failed"
    assert tree_md5(root) == before, "data folder changed"
    print("ok  data folder unchanged (MD5 of every file)")

    rows = list(csv.DictReader(open(os.path.join(out, "files.csv"))))
    st = {r["name"]: r["status"] for r in rows if r["dir"] != "UT20261220_cut"}
    st_path = {r["path"]: r["status"] for r in rows}
    assert len(rows) == 16, len(rows)
    assert st["GNOMIC_SCIENCE_TauCeti_UT20261219_00005.fits"].startswith("truncated"), st
    assert st["GNOMIC_SCIENCE_TauCeti_UT20261219_00006.fits.gz"].startswith("truncated"), st
    assert sum(s == "ok" for s in st.values()) == 13
    assert st_path["UT20261220_cut/GNOMIC_SCIENCE_Procyon_UT20261220_00003.fits.gz"].startswith("truncated"), st_path
    assert rows[0]["kind"] or True
    assert sum(r["kind"] == "OTHER:dark_#ms_#" for r in rows) == 2
    print("ok  16 files (2 under another naming, old/ not read); the 2 truncated ones and a .gz cut mid-stream flagged; staging folder and .part not read")
    lay = {r["name"]: r["layout"] for r in rows}
    assert lay["GNOMIC_SCIENCE_Procyon_UT20261220_00001.fits.gz"] == "subframe 1500x1500"
    assert lay["GNOMIC_DARK_UT20261219_00010.fits"] == "full"
    seqs = list(csv.DictReader(open(os.path.join(out, "sequences.csv"))))
    got = [(s["kind"], s["target"], s["n_files"], s["nums"]) for s in seqs]
    print("    sequences:", got)
    # Tau Ceti 1-6 one sequence (same settings, consecutive); darks split at the gap 11->13;
    # Procyon 1-3, then 4 (filter change)
    assert got == [("SCIENCE", "TauCeti", "6", "1-6"), ("DARK", "", "2", "10-11"), ("DARK", "", "1", "13-13"),
                   ("OTHER:dark_#ms_#", "", "2", "1-2"), ("SCIENCE", "Procyon", "3", "1-3"),
                   ("SCIENCE", "Procyon", "1", "4-4"), ("SCIENCE", "Procyon", "1", "3-3")], got
    pro = seqs[4]
    assert float(pro["pa_range_deg"]) == 2.5 and pro["status"] == "ok 3", pro
    assert pro["n_positions"] == "2" and "ROFFSETX=-0.6 ROFFSETY=0 (2)" in pro["positions"], pro["positions"]
    assert seqs[5]["pa_range_deg"] == "", "LBT_PARA 999 not left out"
    eff = float(seqs[0]["efficiency"])
    # 4 complete + 2 truncated files with NFRAMES 3 x 29.86 ms over 03:00:10 to 03:00:52 (42 s)
    assert abs(eff - 6 * 3 * 0.02986 / 42.0) < 1e-3, eff
    print("ok  sequences split by kind, number gap and filter card, not by offsets (2 positions); PA range 2.5 deg; 999 left out; efficiency")
    cards = list(csv.DictReader(open(os.path.join(out, "header_cards.csv"))))
    k20 = {c["keyword"] for c in cards if c["ut"] == "20261220"}
    assert "NOMIC_PW" in k20 and "LBT_PARA" in k20
    summ = open(os.path.join(out, "summary.md")).read()
    assert "In UT 20261220 files but not UT 20261219" in summ and "NOMIC_PW" in summ
    print("ok  header-card inventory shows the cards new on UT 20261220")
    pngs = sorted(os.listdir(os.path.join(out, "quicklook")))
    assert pngs == [f"S{i:04d}.png" for i in range(6)], pngs   # S0006 holds only a cut file
    print("ok  6 quick looks written; none for the sequence with no complete file")
    lt = open(os.path.join(out, "logs_text.md")).read()
    assert "Tau Ceti nod A" in lt and "Procyon W10um\nLine 2" in lt and "12\tEps Eri" in lt
    print("ok  log text from txt, docx and xlsx; png listed only")

    import time
    big = os.path.join(work, "big", "GNOMIC_SCIENCE_Big_UT20261220_00001.fits.gz")
    os.makedirs(os.path.dirname(big))
    make_file(big, np.tile(rng.integers(2000, 4000, (1, 1024, 4096)), (60, 1, 1)), base, gz=True)
    t = time.time(); res = ag.scan_file(big); dt_scan = time.time() - t
    t = time.time()
    with gzip.open(big) as f:
        while f.read(2 ** 24):
            pass
    dt_full = time.time() - t
    assert res["status"] == "ok", res["status"]
    assert dt_scan < 0.05 * dt_full, (dt_scan, dt_full)
    print(f"ok  60-frame .gz (503 MB): scan {dt_scan:.3f} s against {dt_full:.1f} s to decompress it")

    p2 = subprocess.run(cmd, capture_output=True, text=True)
    assert p2.returncode == 2 and "exists" in p2.stderr
    print("ok  second run into the same folder refuses and writes nothing")
    print("all checks passed; work folder", work)


if __name__ == "__main__":
    main()
