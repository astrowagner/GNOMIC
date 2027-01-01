# GNOMIC

Data assessment and reduction code for GNOMIC, the upgraded LBTI/NOMIC 10 µm camera (GeoSnap-18 detector, 2048 × 2048), from its commissioning in December 2026 on.

## Data Layout

- **Raw data:** `/Volumes/RAID64TB/GNOMIC/data` on the Mac, copied from the GNOMIC control computer. Files are named `GNOMIC_[KIND_][TARGET_]UT<yyyymmdd>_<number>.fits[.gz]`.
- **Full frames** are stored as read, 1024 × 4096 per frame: Q1|Q2 then Q5|Q6.
- **Subframe files** (gamma v0.5.6 and later; `GSAVE = 'SUBFRAME'`) hold a 1500 × 1500 region of the detector picture.
- **Detector picture:** D[Y, X] = A[2047 − X, 2047 − Y], with X to the right and Y up. A is the cold-test array: rows 0–1023 are Q1|Q2 as read, rows 1024–2047 are Q5|Q6 flipped up-down.
- **Frame as read:** for X ≤ 1023, D[Y, X] = R[X, 4095 − Y]; for X ≥ 1024, D[Y, X] = R[2047 − X, 2047 − Y].

## Code

| Script | What it does |
|---|---|
| `code/assess_gnomic_data.py` | Read-only inventory of the data folder and the observing logs. It writes tables of files, sequences and header cards, a Markdown summary, quick-look images and the logs' text into a new folder. |
| `code/test_assess_gnomic_data.py` | Tests the assessment on a synthetic data folder (full and subframe files, plain and gzip, truncated files, staging folders). |
| `code/gnomic_reduce/` | The reduction package (`reduce-gnomic`); see Reduction below. |
| `code/sort_night.py` | Sorts a night's raw files into `<target>_<night>/raw`, `Darks_<night>` and `Pupils_<night>` by their headers; `--by-pointing` names the star from the telescope's position and proposes files for `SKY_<night>`. Lists only, unless given `--move`; a log lets `--undo` reverse it. |
| `code/test_sort_night.py` | Tests the sorting on a synthetic night (dry run, move, undo, cut-short files, missing targets, taken names). |
| `code/add_night_log.py` | Adds the file table of `sort_night.py` to the night's observing log and puts the log in the night's data folders. Shows the text only, unless given `--write`. |
| `code/test_add_night_log.py` | Tests it on a synthetic night, or on copies of a real log and table. |
| `code/nod_strategy.py` | Measures from the images how well a nodding sequence and its coadds worked: time lost per nod, noise against nod time, cost of longer coadds. |
| `code/noise_vs_frames.py` | Noise against the number of frames averaged, on sky and in the dark, against the photon and read noise expected; table and figure. |
| `code/tests/check_noise_vs_frames.py` | Tests it on a synthetic night whose noise curves are known. |
| `code/noise_vs_time.py` | Noise over ideal against the time averaged, for GeoSnap (high and low gain) and AQUARIUS (NOMIC) measured in the same way; searches the NOMIC archive for long runs without offsets. |
| `code/tests/check_noise_vs_time.py` | Tests it on synthetic NOMIC and GNOMIC data. |
| `code/lowgain_bin.py`, `code/lowgain_wander.py`, `code/lowgain_fair_nods.py` | Nod times compared in low gain with the same processing, on a stare and on real nods; run in this order. |
| `code/make_lowgain_badpix.py` | Bad-pixel mask for low gain from sky files of several exposure times, fitted against the neighborhood's level so that clouds do no harm. Test: `code/tests/check_lowgain_badpix.py`. |
| `code/run_lowgain_ut20261231.sh` | Mask, reduction and KLIP-TPE of the low-gain sequences of UT 2026-12-31 (Procyon and Alcor, SX only). |
| `code/lowgain_calib.py` | Gain, read noise, zero level and saturation of the detector in low gain, from sky exposures at several times. |
| `code/noise_by_scale.py` | Splits the slow noise into a part smooth over the field (sky, telescope) and a part separate in each pixel (detector), high and low gain. |
| `code/noise_by_signal.py` | Slow noise of single pixels against their signal, frames and gain (sky, darks, low gain); `--plot` draws it. Test: `code/tests/check_noise_by_signal.py` |
| `code/dark_drift.py` | Form of the slow drift of the darks: shared by rows, columns or the array, spectrum, steadiness, worst pixels. |
| `code/run_merak_ut20261225.sh` | Runs the calibration, the reduction and the nodding check of Merak, UT 2026-12-25. |
| `code/check_products.py` | Checks a finished reduction before KLIP-TPE (repeated coadds, PSF width, star centering) and measures its noise in rings with classical ADI, for `--use-contrast`. Test: `code/tests/check_check_products.py` |
| `code/make_badpix_mask.py` | Master dark, noise map and bit-flag bad-pixel mask from a night's darks. |
| `code/test_background_separation.py` | Tests how far away in time the background files should be. |
| `code/check_angles.py` | Checks parallactic angles against LBT_PARA/LBT_PAE and against LBT_ALT/LBT_AZ, from headers. |
| `code/check_linearity.py` | Checks a bright star for saturation and nonlinearity against a fainter one of the same night. |
| `code/qagpm_throughput.py` | Off-axis throughput of a Q-AGPM mask from files in which the star is stepped onto it. |
| `code/qagpm_products.py` | Figures, tables and off-axis PSF library of the Q-AGPM throughput write-up. |

### Assess the Data

```
python3 code/assess_gnomic_data.py --logs "$GNOMIC_LOGS_DIR"   # data root default: /Volumes/RAID64TB/GNOMIC/data; logs folder optional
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

## Reduction (`gnomic_reduce`, the `reduce-gnomic` command)

A reduction without chopping, modeled on [`reduce_nomic`](https://github.com/astrowagner/reduce_nomic). After the cut it calls reduce_nomic's own align, center, pre-clean, pre-binning, clean and product writing, so the products carry reduce_nomic's names and KLIP-TPE reads them unchanged. Before the cut, it replaces chopping with:

- dark subtraction;
- coadds of consecutive frames;
- star and nod finding;
- background from the other nod position;
- destriping of the readout rows;
- `FixPix`.

Stages and outputs are documented in `code/gnomic_reduce/pipeline.py`.

### Install

```
git clone https://github.com/astrowagner/GNOMIC ~/code/GNOMIC
python3 -m pip install -e ~/code/GNOMIC        # also installs reduce_nomic at commit 1063937 from GitHub
```

Every command uses at most 24 worker processes (`--workers`, default 24; the background stage needs roughly 0.4 GB per worker).

### 1. Bad-Pixel Mask and Master Dark

```
cd ~/code/GNOMIC/code
python3 make_badpix_mask.py --tag UT20261219 \
    --darks folder=UT20261218,kind=DARK,ut=20261219,files=1-66 \
    --long-darks folder=DARKS_UT20261218/raw,kind=,ut=20261218 \
    --sky folder=UT20261218,kind=SCIENCE,target=Procyon,files=1484-1523 \
    --compare /Volumes/RAID64TB/GNOMIC/data/old/COLD_TEST_20261216/reduction/calib/master_badpix.fits \
    --workers 24
```

- **Output:** `/Volumes/RAID64TB/GNOMIC/reduction/calib_UT20261219/`.
- **Files:** the master dark, the noise map, the mask in detector X/Y and a copy in the cold-test array layout for readfits, plus counts, the comparison with the cold-test mask and a figure.
- **Flags and thresholds:** `code/gnomic_reduce/badpix.py`.
- **`--max-frames`:** frames read per dark file (default 100).
- **`--stats-from`:** the `work_<tag>` folder of an earlier mask made from the same files, to try other limits without reading them again.

### 2. Reduce a Dataset

Datasets are JSON files in `code/gnomic_reduce/config/datasets/`: `Procyon_UT20261219` (its last 348 files), `Procyon_UT20261219_all` (the complete sequence), `EpsEri_UT20261219`, `EpsEri_UT20261219_v2` (the same coadds, set up for KLIP-TPE like the complete Procyon), `Castor_UT20261220` and `Merak_UT20261225`.

```
reduce-gnomic Procyon_UT20261219 --files 1484 1523 --workers 24 --stop-after stars   # a 40-file test, up to nods
reduce-gnomic Procyon_UT20261219 --files 1484 1523 --workers 24 --resume             # the rest
reduce-gnomic EpsEri_UT20261219 --workers 24                                          # a full dataset
```

- **Output:** `/Volumes/RAID64TB/GNOMIC/reduction/<dataset>[_f<first>-<last>]/`.
- **`--set NAME=VALUE`:** overrides any setting (`code/gnomic_reduce/config.py`), e.g. `--set bg_window_min=10 --set bg_min_frames=1000 --set bg_fit=scale`.
- **`--resume`:** continues a run from its last finished stage. A new `--set` affects only the stages still to run.
- **`--redo-from STAGE`** (with `--resume`): moves the results of `stars`, `angles`, `background` or `products` and everything after them into `prev_<UTC>/` and makes them again.
- **`coadd_from`:** finished reductions whose coadds are copied instead of read again from the raw files. They must have the same dark and the same frames per coadd. A coadd stage that stopped goes on at the file where it stopped.
- **Angles:** computed and header angles are corrected for precession from J2000 to the date (`pa_precess`), 0.1 to 0.8 deg for these stars and changing through the night. A run stops when header angles are used without the target's coordinates, or when LBT_PARA does not have the error (it may be repaired one day).
- **Background:** coadds of one nod within `bg_share_s` (12 s) share their background median.
- **Binning:** a binned frame never holds coadds from both sides of a pause longer than `bin_max_gap_s` (45 s), such as the other nod.
- **Unstable areas:** with `unstable_ratio` (2.5 for the complete Procyon sequence), detector areas whose background-subtracted signal varies by more than that many times the typical rms at the PSF's scale are set to NaN in the cuts (`code/gnomic_reduce/unstable.py`). `--resume --redo-from products --set unstable_ratio=2.5` adds it to a finished reduction.
- **Clouds:** with `sky_flat`, each pixel's response to the sky is measured from the sequence's own level changes and every coadd is brought to one level before its background is taken off (`code/gnomic_reduce/skyflat.py`); `unstable_norm` keeps the few pairs taken through clouds from setting the map of unstable areas. Add both with `--resume --redo-from background --set sky_flat=true unstable_norm=true`.
- **`--dry-run`:** lists the files and settings.

Merak of UT 2026-12-25 on a computer that holds only its Merak and dark files (ROOT holds `Merak_UT20261225/` and `Darks_UT20261225/`; the products go to `ROOT/reduction/`):

```
bash ~/code/GNOMIC/code/run_merak_ut20261225_local.sh ROOT check       # counts the files, writes nothing
bash ~/code/GNOMIC/code/run_merak_ut20261225_local.sh ROOT calib 8     # then reduce, wide and tpe in the same way
```

Merak's wide cuts for KLIP-TPE, on the coadds of the finished reduction: `bash ~/code/GNOMIC/code/run_merak_ut20261225.sh wide 12`, then `tpe 12`.

The complete Procyon sequence, from the bad-pixel mask to KLIP-TPE:

```
bash ~/code/GNOMIC/code/run_procyon_ut20261219_all.sh prep 12     # mask, then reduction
bash ~/code/GNOMIC/code/run_procyon_ut20261219_all.sh tpe 12      # after a look at the products
```

### 3. Background Separation Test

```
python3 test_background_separation.py /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219_f1484-1523 --workers 24
```

This needs a reduction that has finished its `stars` stage. It scores backgrounds made from the other nod's coadds 1, 2, 3, 5, 10 and 20 files away, and nearest-N medians (N = 1, 3, 5, 10). It also scores the reduction's own selection rules: the nearest coadds holding at least 400, 1000, 2000 or 4000 raw frames; every coadd within 5, 10 or 20 minutes (at least 1000 frames); the 10-minute window balanced before and after; and the 10-minute window with a scale fit or a PCA fit (3 and 10 components). It writes a table and a figure to `<reduction>/bg_separation/`; `--out` picks another folder.

**PCA in a box** (`--set bg_fit=pcabox`): around each nod position, the background is K principal components (`bg_pca_k`) of the opposite nod's coadds within `bg_pca_window_min` minutes (0 = the whole sequence), fitted with the stars, the unlit field and the crossed field stops masked; outside the box, the median background. Its libraries (a few GB) go to `work/pcalib_<UTC>/`. Rows of a cut on the far side of the crossed field stops (`bg_exclude_y`) are set to NaN (`cut_mask_band`).

**Fake companions** (`--set inject=[[sep_px, pa_deg, contrast], ...]` with a new `out_suffix`): the finished run's coadds are copied with companions added (`gnomic_reduce/inject.py`); `--set seed_from=<suffix>` starts another run from that copy without copying it again; `measure_injection.py` measures throughput and S/N after cADI and KLIP.

To see which pixels make and judge one coadd's background (the target, its background median, the fit pixels per aperture and the scored pixels), draw one figure:

```
python3 show_background_regions.py /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219 [--target IDX] [--window 10] [--min-frames 1000]
```

### 4. KLIP-TPE

`klip-tpe-gnomic` (`code/gnomic_reduce/kliptpe.py`) runs [KLIP-TPE](https://github.com/astrowagner/KLIP-TPE) on a finished reduction folder, with SX and DX as two partitions. It takes reduce_nomic's products as reduce_nomic hands them to KLIP-TPE: every binned frame, reduce_nomic's frame tags for the frame selection, the parallactic angles and the clean median PSF. Install it in its own environment, so that a reduction in progress is not disturbed:

```
python3 -m venv ~/venvs/gnomic-kliptpe
~/venvs/gnomic-kliptpe/bin/python -m pip install --upgrade pip      # pip before 21.3 cannot install from a pyproject.toml in place
~/venvs/gnomic-kliptpe/bin/python -m pip install -e "$HOME/code/GNOMIC[kliptpe]"
~/venvs/gnomic-kliptpe/bin/klip-tpe-gnomic /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219 --workers 12 --use-contrast 3e-3 5e-4 5e-4
```

- **Output:** `<reduction>/klip_tpe/run_<reduction's name>_<TAG>/` (`--tag`, default `adi`), such as `run_Procyon_UT20261219_adi`. The live window's title is this name. An existing run is never written over; `--resume` goes on with it after a stop.
- **Test:** `--smoke` makes 6 evaluations of the first annulus in `smoke_<reduction's name>_<TAG>/`.
- **Annuli:** `--ann-arcsec`; by default 0, 0.7, 1.5, 2.2, 2.9, 3.6 and 4.3 arcsec as far as the cut and the widest filter allow (to 4.1 for a 440 px cut and 1.5 for the standard 200 px cut; `--filter-max 42` gives 1.9 there). `--n-iter`, `--n-init` and `--use-contrast` take one value per annulus and repeat the last one.
- **Wide field:** a reduction with `radius` 440 reaches the last annulus. It reuses the coadds and stars of the standard run:

```
reduce-gnomic Procyon_UT20261219 --set out_suffix=_wide --set radius=440 --set split_nods=true --workers 12
klip-tpe-gnomic /Volumes/RAID64TB/GNOMIC/reduction/Procyon_UT20261219_wide --workers 12 --n-iter 5000 2500 --n-init 250 --use-contrast 3e-3 5e-4
```

  `split_nods` aligns, selects and bins each nod position by itself, as reduce_nomic does its two chop positions: cube 1 is nod A (the larger X), cube 2 nod B, and KLIP-TPE gets four partitions, `SX_A`, `SX_B`, `DX_A` and `DX_B`, each with its own parameters and references. A finished run can be split with `--resume --redo-from products --set split_nods=true`.

  Cuts keep only the lit field on the aperture's own side of the crossed field stops (`cut_field_margin`, `cut_other_star_r`), so coverage falls with radius; KLIP-TPE places injections and noise apertures only where at least 40% of the frames have data.
- **Combination and mean subtraction:** the search chooses how the derotated frames are combined (`comb_type`: `nwadi`, noise-weighted; `mean`; `median`) and which means are subtracted before KLIP (`mean_sub`: `none`; `spatial`, each frame's; `temporal`, the references' mean frame; `both`). `--comb-type` and `--mean-sub` fix them, such as `--comb-type nwadi --mean-sub none`, the setting of runs before 2026-12-23. Both are linked: a trial uses one combination and one mean subtraction for all partitions, as it does for `bin` and `filter` (`--link` names the linked parameters; since 2026-12-31). `--resume` keeps the space and the links that a run started with.
- **Plate scale:** `--pxscale`, default 0.01074 arcsec per px (NOMIC's, scaled by the pixel sizes), not measured on sky.
- **High-pass filter:** searched from 15 to 101 px (0.55 to 3.7 FWHM); `--filter-min PX` and `--filter-max PX` set other ends. Half the widest filter must fit between the outermost annulus and the edge of the cut, so a wider one moves the default outer edge in. Runs before 2026-12-30 searched 0 to 42 or 63 px; the best width on Merak was 19 to 31 px in the first annulus and 45 to 81 px in the next three.
- **Pixel binning:** `--pixel-bin 5` averages blocks of 5 x 5 px before KLIP. The PSF is 27 px wide, so it stays well sampled (5.4 px). On Merak's first annulus a reduction was about 5 times faster, and a search on binned pixels gave at least the S/N of one on native pixels, with more of the companion's light kept. All options stay in native pixels, and `--resume` keeps a run's binning. `--n-remeasure 8` averages 8 injections per trial instead of 3, since near the star a few injections cannot rank the best trials.
- **Other KLIP-TPE options** go after `--`.

### Changed Defaults Since 2026-12-30

Found on Merak (UT 2026-12-25). `--set` restores the old values, in brackets.

- **Open loop:** coadds with a star peak under 0.9 of its median within 5 min, or 3 px from the visit's position, are left out with one on each side (`loop_peak_min`; None). The loop opens about 10 s before a nod ends and closes about 3 s after the next begins. `star_quality.py` measures this.
- **Destriping:** detector rows instead of columns, over each aperture's own lit field (`destripe_axes` "y"; "").
- **Background:** the coadds before and after are averaged separately and interpolated in time (`bg_fit` "linear"; "median").
- **Averages:** 4-sigma clipped means of the background coadds and of each bin (`bg_clip` 4, `prebin_type` "clip"; 0, "median").

### 5. Angle Check From Headers

```
python3 check_angles.py Castor_UT20261220
```

This compares LBT_PARA and LBT_PAE with angles computed from DATE-OBS and DATE-END (using the files' LBT_RA and LBT_DEC). Their agreement does not show that they are right, since both leave out precession; the comparison with the angle from LBT_ALT and LBT_AZ does. It reads only headers.

### Tests

```
python3 code/tests/check_open_loop.py                   # images taken with the loop open are left out
python3 code/tests/check_refine.py                      # star positions measured again over the opposite nod
python3 code/tests/check_destripe.py                    # row destriping, clipped means and the interpolated background
python3 code/tests/test_pipeline_synthetic.py [WORK_DIR]
python3 code/tests/check_find_stars.py                    # the star finder against hot pixels and the field stops
python3 code/tests/check_masked_cuts.py                  # masked parts of a cut stay NaN
```

The test builds a synthetic night and runs the mask and the reduction on it, checking:

- the mask flags;
- nods and angles;
- PSF centering;
- recovery of a companion by classical ADI;
- refusal to overwrite or to accept an unknown setting.

The synthetic night has two apertures, nods, about 37% bad pixels, a drifting background with readout stripes, and a rotating companion.

## Related

- [`reduce_nomic`](https://github.com/astrowagner/reduce_nomic): the NOMIC reduction (Python port of `reduce_nomic.pro`) on which the GNOMIC reduction is modeled, without chopping.
