# GNOMIC

Data assessment and reduction code for GNOMIC, the upgraded LBTI/NOMIC 10 µm camera (GeoSnap-18 detector, 2048 × 2048), from its commissioning in December 2026 on.

## Data Layout

- **Raw data:** `/Volumes/RAID64TB/GNOMIC/data` on the Mac, copied from lbti-gnomic by `sync-gnomic-data`. Files are named `GNOMIC_[KIND_][TARGET_]UT<yyyymmdd>_<number>.fits[.gz]`.
- **Full frames** are stored as read, 1024 × 4096 per frame: Q1|Q2 then Q5|Q6.
- **Subframe files** (gamma v0.5.6 and later; `GSAVE = 'SUBFRAME'`) hold a 1500 × 1500 region of the detector picture.
- **Detector picture:** D[Y, X] = A[2047 − X, 2047 − Y], with X to the right and Y up. A is the cold-test array: rows 0–1023 are Q1|Q2 as read, rows 1024–2047 are Q5|Q6 flipped up-down.
- **Frame as read:** for X ≤ 1023, D[Y, X] = R[X, 4095 − Y]; for X ≥ 1024, D[Y, X] = R[2047 − X, 2047 − Y].

## Code

| Script | What it does |
|---|---|
| `code/assess_gnomic_data.py` | Read-only inventory of the data folder and the observing logs. It writes tables of files, sequences and header cards, a Markdown summary, quick-look images and the logs' text into a new folder. |
| `code/test_assess_gnomic_data.py` | Tests the assessment on a synthetic data folder (full and subframe files, plain and gzip, truncated files, staging folders). |

### Assess the Data

```
python3 code/assess_gnomic_data.py                       # defaults: RAID64TB/GNOMIC/data and the Dropbox test logs
python3 code/assess_gnomic_data.py --workers 8 --no-quicklook
```

- **Output:** goes to `/Volumes/RAID64TB/GNOMIC/reduction/assess_<UTC time>/` unless `--out` is given.
- **Safety:** it never writes into the data or logs folders, and it stops if the output folder exists.
- **Files still arriving:** they show as `truncated` in `files.csv` and `summary.md`. Folders whose names start with `_` (sync staging) are counted, not read.
- **Requirements:** Python ≥ 3.9 with numpy, astropy and matplotlib.

### Test

```
python3 code/test_assess_gnomic_data.py [WORK_DIR]
```

## Related

- [`reduce_nomic`](https://github.com/astrowagner/reduce_nomic): the NOMIC reduction (Python port of `reduce_nomic.pro`) on which the GNOMIC reduction is modeled, without chopping.
