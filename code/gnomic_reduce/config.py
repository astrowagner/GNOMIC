"""Reduction settings: defaults, a per-dataset JSON file, and command-line overrides.

The stages after the cut are reduce_nomic's, so their settings start from reduce_nomic's own
defaults (``reduce_nomic.config.DEFAULTS`` and ``PORT_DEFAULTS``, IDL names and values) and are
then overridden by ``GNOMIC_DEFAULTS`` below, the dataset's JSON file
(``config/datasets/<dataset>.json`` beside the package), and ``--set NAME=VALUE``, in that order.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from reduce_nomic.config import DEFAULTS as RN_DEFAULTS
from reduce_nomic.config import PORT_DEFAULTS as RN_PORT_DEFAULTS

#: Most worker processes any stage starts.
MAX_WORKERS = 24

#: GNOMIC settings and the reduce_nomic settings whose GNOMIC values differ.
GNOMIC_DEFAULTS: Dict[str, Any] = {
    # where things are
    "data_root": "/Volumes/RAID64TB/GNOMIC/data",   # raw data
    "out_root": "/Volumes/RAID64TB/GNOMIC/reduction",   # <out_root>/<dataset>/ holds a run's products
    "dataset": "",              # name of the run, e.g. Procyon_UT20261219
    # which files: folder relative to data_root, and name fields (assess_gnomic_data's NAME_RE)
    "folder": "",
    "kind": "",                 # e.g. SCIENCE; "" matches files without a kind
    "target": None,             # e.g. Procyon; None matches any target, "" only files without one
    "ut": None,                 # UT date of the name, e.g. "20261219"; None matches any
    "files": None,              # [first, last] file numbers, inclusive; None = all
    "file_step": 1,             # take every file_step-th file (a quick survey, e.g. for nods)
    "exclude": [],              # file numbers to leave out
    # calibration
    "dark": "",                 # master dark FITS (detector X/Y, from make_badpix_mask.py); "" = none
    "badpix": "",               # bad-pixel mask FITS (detector X/Y, nonzero = bad); "" = none
    "badpix_bits": 0xFFFF,      # mask bits that count as bad
    "sat_adu": 11000.0,         # raw value counted as saturated (cold-test plateaus 11.6k-13.9k ADU)
    # coadds
    "coadd": 100,               # consecutive frames per coadd (100 x 12 ms = 1.2 s)
    "coadd_from": [],           # finished reduction folders whose coadds of the same frames are copied instead of read again
    "coadd_min_frac": 0.5,      # a file's last, shorter coadd is kept if it has this share of ``coadd``
    "coadds_per_file": None,    # at most this many coadds per file, from its start (None = all)
    # stars and nods
    "n_stars": 2,               # star images per coadd (2 = both LBT apertures: SX below DX in detector Y)
    "star_hp_sigma": 20.0,      # Gaussian sigma of the high-pass for star finding, pixels
    "star_smooth_sigma": 2.0,   # Gaussian sigma of the smoothing for star finding, pixels
    "star_min_sep": 30.0,       # least separation of two star images, pixels
    "star_snr_min": 10.0,       # least peak S/N of a star image
    "field_frac": 0.5,          # lit field: smoothed median above this share of its 5th-95th percentile range
    "field_margin": 40.0,       # stars are not searched within this many pixels of the lit field's edge
    "star_guess": None,         # optional [[x, y], ...] detector positions to search around (D, this frame)
    "star_search_r": 80.0,      # radius around each guess, pixels
    "star_bg_n": 50,            # coadds, drawn at random over the sequence, whose median is subtracted before star finding (0 = none)
    "star_method": "median",    # "median": over the median of star_bg_n coadds; "opposite": over the opposite nods just before and
                                # after (one aperture, star_guess for both nods, offsets in the headers), for clouds or faint stars
    "star_opp_n": 8,            # ... coadds used on each side in time
    "star_opp_snr_min": 8.0,    # ... least peak S/N
    "star_bg_seed": 1,          # seed of that draw
    "aperture_split_y": None,   # detector Y between SX (below) and DX (above); None = found from the data
    "nod_tol": 15.0,            # star positions within this many pixels belong to one nod position
    "nod_min_coadds": 3,        # a nod position needs this many coadds; others are strays (dropped)
    "pos_tol": 30.0,            # an aperture's image is good only within this many px of one of its main positions
    "main_pos_frac": 0.05,      # a main position holds at least this share of the aperture's images
    "star_fwhm_min": 8.0,       # a peak sharper than this (px) is a hot pixel, not a star (lambda/D is about 25 px at 11 um)
    "star_snr_frac": 0.2,       # an image is good only with peak S/N at least this share of the aperture's median
    "fwhm_max_ratio": 1.5,      # an image is good only with FWHM at most this times the aperture's median FWHM
    "loop_peak_min": 0.9,       # an image was taken with the adaptive optics loop open when its peak is under this share of the
                                # median at its nod position within loop_window_min; None = no open-loop test
    "loop_width_max": None,     # open when the image is this many times wider than that median, instead of the peak test: a cloud dims
                                # the star but leaves its width; None = use loop_peak_min
    "loop_offset_max": 3.0,     # ... or when the star is farther than this (px) from the visit's median position
    "loop_window_min": 5.0,     # ... minutes
    "loop_guard": 1,            # ... and so were this many images on each side of it
    "split_margin": 40.0,       # images within this many px of the SX/DX split are not stars
    "static_px": 0.1,           # 3+ images at one place scattering less than this (px), and faint, are a field feature
    "static_snr_frac": 0.5,     # ... faint: median peak S/N below this share of the aperture's median
    # background
    "bg_mode": "nod",           # "nod": other nod position(s); "spatial": smooth background only
    "bg_window_min": 2.5,       # use every background coadd within this many minutes of the coadd
    "bg_min_frames": 2000,      # ... and, if those hold fewer raw frames, the nearest in time up to this many
                                # (2.5 min / 2000 frames: best median background in the Procyon UT 2026 Dec 19 test)
    "bg_balance": False,        # equal frames before and after the coadd, where both sides have some
    "bg_n": 0,                  # most background coadds (nearest in time kept); 0 = no limit
    "bg_min_gap": 1,            # least distance in files between a coadd and its background files
    "bg_share_s": 12.0,         # "median": an aperture's coadds of one nod within this many seconds share the background coadds of
                                # the middle one, which saves most of the time; 0 = each coadd its own
    "bg_clip": 4.0,             # average the background coadds after leaving out values this many sigma from their median;
                                # 0 = take the median, which is 1.25 times noisier
    "bg_linear_min": 20,        # "linear" needs this many background coadds on each side
    "bg_fit": "linear",         # "linear": the medians before and after the coadd, interpolated in time; "median"; "scale": a x median + b fitted around the star; "pca": bg_pca_k components of
                                # the window's coadds; "pcabox": bg_pca_k components of the opposite nod's coadds within
                                # bg_pca_window_min, in a box around the nod position (gnomic_reduce.pcabox)
    "bg_pca_k": 5,              # "pca", "pcabox": principal components fitted
    "bg_pca_window_min": 0.0,   # "pcabox": library coadds within this many minutes of the coadd; 0 = the whole sequence
    "out_suffix": "",           # appended to the output folder's name; a new suffixed folder starts from the unsuffixed
                                # run's coadds and stars (see pipeline.seed_from_base), so another background can be tried
    "seed_from": "",            # suffix of the run a new suffixed folder starts from ("" = the unsuffixed run)
    "inject": None,             # fake companions [[sep_px, pa_deg, contrast], ...] added to every coadd of a new suffixed
                                # folder (gnomic_reduce.inject); the run it starts from must be finished (median PSFs, cuts)
    "cut_mask_band": True,      # set the rows of a cut outside its aperture's side of the crossed field stops to NaN
    "cut_field_margin": 15.0,   # set a cut's unlit detector, and this many px inside the lit field's edge, to NaN; None = keep
    "cut_other_star_r": 120.0,  # set a cut to NaN within this many px of the star's place in the background coadds (its
                                # negative image and rings); 0 = keep. Both matter for cuts wider than 200 px
    "bg_exclude_y": [740, 920], # crossed field stops between the apertures (coadd-frame rows lo-hi, px; detector Y for full
                                # frames, read off the UT 2026 Dec 19 Procyon sky): left out of background fits and scores, and
                                # each aperture uses only its own side of them; None = no band
    "bg_fit_rin": 80.0,         # "scale"/"pca": fit only pixels farther than this from the coadd's star images, px
    "bg_spatial_sigma": 30.0,   # "spatial" mode: Gaussian sigma of the smooth background, pixels
    "star_mask_radius": 40.0,   # star images within this radius are masked in background frames, pixels
    "destripe": True,           # subtract the median of detector rows or columns, per quadrant (destripe_axes)
    "destripe_axes": "y",       # "y": each detector Y row (one column as read, with its own amplifier), "x": each X column, "xy": both,
                                # over the aperture's own lit field; "" = each X column over the whole quadrant, as before 2026-12-30.
                                # At the PSF's scale the noise lies along the Y rows (noise_lab.py on Merak, UT 2026-12-25: 0.066
                                # to 0.035 ADU per 40 s bin); the X columns gain 2% and are short, so they take light from companions
    "flatten_degree": 3,        # ... after subtracting a polynomial surface of this degree from each quadrant, so that zeroing the
                                # rows makes no step where quadrants meet; 0 = none
    "destripe_star_r": 120.0,   # ... leaving out this radius around the stars and their places in the background coadds, px
    "destripe_min_px": 100,     # ... and columns or rows with fewer pixels than this
    "fixpix": True,             # fill bad pixels with reduce_nomic's FixPix
    # angles
    "pa_source": "auto",        # "auto": LBT_PARA/LBT_PAE where valid, else computed; "header"; "compute"
    "ra_hours": None,           # target RA in hours (ICRS), for computed angles
    "dec_deg": None,            # target Dec in degrees
    "pa_precess": True,         # angles from the J2000 north, with the target precessed to the date (needs ra_hours, dec_deg,
                                # and stops where header angles do not have the error);
                                # False = J2000 coordinates taken as those of the date, as LBT_PARA and reduce_nomic do
    # cut and the reduce_nomic stages
    "sides": None,              # aperture names in product files; default SX, DX for 2 stars, else s1, s2, ...
    "radius": 200,              # half size of the cut, pixels
    "fwhm_px": None,            # PSF FWHM for the align reference, pixels; None = measured
    "split_nods": False,        # align, select and bin each nod position by itself: cube 1 is nod A (the larger X), cube 2 nod B
    "chunk": 200,               # coadds per chunk (each chunk is aligned and centered on its own median)
    "prebin_type": "clip",      # "clip": mean of a bin's coadds without values prebin_clip sigma from their median; "median"; "mean"
    "prebin_clip": 4.0,
    "prebin": 10,               # coadds per binned frame (10 x 1.2 s = 12 s)
    "bin_max_gap_s": 45.0,      # a binned frame holds no coadds on both sides of a longer pause, such as the other nod; None = it may
    "bin_min_share": 0.9,       # a binned pixel is NaN with sky in a smaller share of its coadds (the masked areas move with the star)
    "sky_flat": False,          # bring every coadd to one sky level with each pixel's measured response before the background
                                # (``skyflat.build``): for sequences through clouds
    "sky_flat_pairs": 400,      # ... from at most this many pairs of coadds per nod
    "sky_flat_min_step": 100.0, # ... whose sky levels differ by at least this much, ADU
    "sky_flat_max_adu": 14000.0,  # ... without values above this, near the detector's ceiling of 16383 ADU (less the dark, if one is taken off)
    "unstable_ratio": None,     # set detector areas to NaN whose background-subtracted signal varies, at the PSF's scale, by more
                                # than this many times the typical rms (``unstable.build``); None = keep them
    "unstable_grow": 6.0,       # ... grown by this many pixels
    "unstable_edge": 25.0,      # ... with everything within this many pixels of the unlit detector (cut_field_margin counts)
    "unstable_pairs": 250,      # ... measured from this many pairs of opposite nods
    "unstable_norm": False,     # ... each pair divided by its own scatter first, so that a few noisy pairs (clouds) do not set the map
    "unstable_star_r": 130.0,   # ... not measured within this many pixels of a star
    "mask_boxes": None,         # detector regions [[x0, x1, y0, y1], ...] set to NaN with the unstable areas (frame pixels, ends
                                # excluded): for areas whose signal varies over more than the map's 30 px, as beside a field stop
    "pre_corr_thresh_1": 0.90,  # pre-clean thresholds (reduce_nomic's are 0.99, 1.05 and 0.95)
    "pre_noise_thresh_1": 1.5,
    "pre_peak_thresh_1": 0.7,
    "corr_thresh_1": 0.90,      # clean thresholds (frame tags; KLIP-TPE selects again)
    "noise_thresh_1": 1.5,
    "peak_thresh_1": 0.7,
    "pxscale": 0.0,             # arcsec per pixel; 0 = not known yet (written to headers)
    "workers": 24,              # worker processes (at most MAX_WORKERS)
    "seed": 0,
}


def load_settings(dataset_json: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a run's settings.

    Parameters
    ----------
    dataset_json : str, optional
        Path of the dataset's JSON file, ``{"settings": {...}, "notes": "..."}``.
    overrides : dict, optional
        Final overrides by name (``--set``).

    Returns
    -------
    st : dict
        reduce_nomic's defaults, then ``GNOMIC_DEFAULTS``, the dataset's settings and the
        overrides. ``workers`` is capped at ``MAX_WORKERS``. Unknown names in the JSON file or
        the overrides raise KeyError, so a typo does not pass silently.
    """
    st: Dict[str, Any] = dict(RN_DEFAULTS)
    st.update(RN_PORT_DEFAULTS)
    st.update(GNOMIC_DEFAULTS)
    known = set(st)
    layers = []
    if dataset_json:
        with open(dataset_json) as fh:
            layers.append(("dataset file", json.load(fh).get("settings", {})))
    if overrides:
        layers.append(("--set", overrides))
    for where, d in layers:
        bad = sorted(k for k in d if k not in known)
        if bad:
            raise KeyError(f"unknown setting(s) in {where}: {', '.join(bad)}")
        st.update(d)
    st["workers"] = max(1, min(int(st["workers"]), MAX_WORKERS))
    st["sides"] = list(st["sides"] or (["SX", "DX"] if int(st["n_stars"]) == 2
                                       else [f"s{i + 1}" for i in range(int(st["n_stars"]))]))
    return st


def dataset_json_path(name: str) -> Optional[str]:
    """Find a dataset's JSON file in the repository's ``config/datasets``.

    Parameters
    ----------
    name : str
        Dataset name, or a path to a JSON file.

    Returns
    -------
    path : str or None
        The file, or None when there is none.
    """
    if name.endswith(".json") and os.path.exists(name):
        return name
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "config", "datasets", f"{name}.json")
    return p if os.path.exists(p) else None
