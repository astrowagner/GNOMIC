"""Bit-flag bad-pixel mask from darks, and from sky frames for the response flags.

The bits are the cold test's (``COLD_TEST_20261216/reduction/calib/master_badpix.fits``, readfits'
``default_mask.fits``), with one added:

====  =============  ==================================================================
Bit   Name           Rule (my defaults; each threshold is a parameter)
====  =============  ==================================================================
1     LOW_CLIP       master dark at most ``low_clip_adu`` (0.5): reads 0, below the ADC's zero
2     HIGH_CLIP      master dark at least ``high_clip_adu`` (16382.5): the ADC's top
4     HIGH_DARK      no room for the sky: master dark plus ``headroom`` (1.5) times the local sky
                     signal (64 x 64 px block median of sky minus dark) reaches ``full_scale_adu``
                     (16382.5); where the sky is unknown (not read, or no sky files), master dark
                     above ``high_dark_adu`` (8000), the cold test's rule; and everywhere above
                     ``stuck_adu``, when it is given
8     HOT            dark rate above ``hot_rate`` (3e4 ADU/s), from two dark exposure times,
                     or saturated (``high_clip_adu``) in the longer dark only
16    NOISY          temporal noise above the quadrant's median + ``nsig`` (5) robust sigma
32    LOW_RESP       sky response below ``low_resp`` (0.5) of its 64 x 64 px neighborhood; where the
                     sky is not judged, response to ``open_sky`` (a frame without field stops)
64    HIGH_RESP      sky response above ``high_resp`` (1.5) of its neighborhood
                     (both judged only in the lit field, see ``lit_field``)
128   UNSTABLE       early minus late dark beyond ``nsig`` robust sigma of the quadrant
====  =============  ==================================================================

Robust sigma is 1.4826 times the median absolute deviation. NOISY, LOW_RESP, HIGH_RESP and
UNSTABLE are judged only on pixels without bits 1, 2 and 4, and LOW_CLIP pixels get no other
flag of the dark, as in the cold-test mask, but do get the response flags: a pixel with LOW_CLIP alone
reads 0 in the dark and works on sky. Every array is in the detector picture D.
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np

from .layout import quadrant_map

BITS = {"LOW_CLIP": 1, "HIGH_CLIP": 2, "HIGH_DARK": 4, "HOT": 8, "NOISY": 16,
        "LOW_RESP": 32, "HIGH_RESP": 64, "UNSTABLE": 128}
SIGMA_PER_MAD = 1.4826


def robust_sigma(v: np.ndarray) -> float:
    """Robust standard deviation of the finite values.

    Parameters
    ----------
    v : ndarray
        Values.

    Returns
    -------
    sigma : float
        1.4826 x median absolute deviation from the median; NaN when no value is finite.
    """
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(SIGMA_PER_MAD * np.median(np.abs(v - np.median(v))))


def block_median(img: np.ndarray, good: np.ndarray, size: int = 64) -> np.ndarray:
    """Median of the good pixels in each size x size block, expanded back to full size.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image; ny and nx are multiples of ``size``.
    good : ndarray of bool, shape (ny, nx)
        Pixels to use.
    size : int, default 64
        Block size, pixels.

    Returns
    -------
    med : ndarray, shape (ny, nx)
        Each pixel's block median; NaN for a block with no good pixel.
    """
    ny, nx = img.shape
    a = np.where(good, img, np.nan).reshape(ny // size, size, nx // size, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(a.transpose(0, 2, 1, 3).reshape(ny // size, nx // size, -1), axis=2)
    return np.repeat(np.repeat(m, size, axis=0), size, axis=1)


def lit_field(signal: np.ndarray, judged: np.ndarray, frac: float = 0.5, margin: float = 32.0,
              sat_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels where the sky lights the detector well enough to judge their response.

    Parameters
    ----------
    signal : ndarray, shape (ny, nx)
        Sky minus dark, ADU.
    judged : ndarray of bool, shape (ny, nx)
        Pixels that may be judged (no LOW_CLIP, HIGH_CLIP, HIGH_DARK).
    frac : float, default 0.5
        A pixel's 64 x 64 px block median must reach this share of the median over judged
        pixels whose signal is above zero.
    margin : float, default 32
        Pixels closer than this to an unlit block (or to the frame's edge) are left out, so
        that a field stop's edge, vignetting and the dark region outside it are never judged.
    sat_mask : ndarray of bool, optional
        Pixels whose sky is at or above saturation. Blocks where most judged pixels are saturated are
        left out; a single saturated pixel is not, so that a stuck pixel is judged.

    Returns
    -------
    lit : ndarray of bool, shape (ny, nx)
        Pixels whose response may be judged.
    """
    from scipy import ndimage
    pos = judged & np.isfinite(signal) & (signal > 0)
    if not pos.any():
        return np.zeros(signal.shape, bool)
    level = float(np.median(signal[pos]))
    blk = block_median(signal, judged & np.isfinite(signal))
    lit = np.isfinite(blk) & (blk >= frac * level)
    dist = ndimage.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    lit = dist > margin
    if sat_mask is not None:
        share = block_median(sat_mask.astype(np.float32), judged)
        lit &= ~(np.nan_to_num(share, nan=1.0) >= 0.5)
    return lit


def make_mask(dark: np.ndarray, noise: np.ndarray, early: Optional[np.ndarray] = None,
              late: Optional[np.ndarray] = None, long_dark: Optional[np.ndarray] = None,
              t_short: float = 0.0, t_long: float = 0.0, sky: Optional[np.ndarray] = None,
              low_clip_adu: float = 0.5, high_clip_adu: float = 16382.5, high_dark_adu: float = 8000.0,
              hot_rate: float = 3e4, nsig: float = 5.0, low_resp: float = 0.5,
              high_resp: float = 1.5, lit_frac: float = 0.5, lit_margin: float = 32.0,
              sky_sat_adu: float = 11000.0, headroom: Optional[float] = 1.5,
              full_scale_adu: float = 16382.5, open_sky: Optional[np.ndarray] = None,
              stuck_adu: Optional[float] = None) -> Dict:
    """Make the bit mask.

    Parameters
    ----------
    dark : ndarray, shape (2048, 2048)
        Master dark at the science timing, ADU, in D.
    noise : ndarray, shape (2048, 2048)
        Temporal noise of the darks (median over files of each file's per-pixel standard
        deviation), ADU.
    early, late : ndarray, shape (2048, 2048), optional
        Master darks of the earliest and the latest third of the dark files; both needed for
        UNSTABLE.
    long_dark : ndarray, shape (2048, 2048), optional
        Master dark at a longer exposure, for HOT.
    t_short, t_long : float, default 0
        Exposure times of ``dark`` and ``long_dark``, seconds.
    sky : ndarray, shape (2048, 2048), optional
        Sky frame, ADU (dark not subtracted), for the response flags: a low per-pixel
        percentile over sky files' mean frames at more than one nod position, which leaves the
        star out.
    low_clip_adu, high_clip_adu, high_dark_adu, hot_rate, nsig, low_resp, high_resp : float
        Thresholds (see the module table).
    lit_frac, lit_margin : float, default 0.5 and 32
        Where the response is judged (``lit_field``).
    sky_sat_adu : float, default 11000
        Sky values at or above this (raw) are saturated and not judged.
    headroom : float or None, default 1.5
        HIGH_DARK where the master dark plus this many times the local sky signal reaches
        ``full_scale_adu``; the factor allows for a brighter sky than the ``sky`` percentile.
        None uses the fixed ``high_dark_adu`` cut everywhere.
    full_scale_adu : float, default 16382.5
        Top of the ADC range, ADU (the HIGH_CLIP cut).
    open_sky : ndarray, shape (2048, 2048), optional
        Sky frame without field stops, ADU, for the response where ``sky`` is not judged (behind the stops and
        next to their edges).
    stuck_adu : float, optional
        HIGH_DARK also wherever the master dark is above this, ADU. Pixels stuck at a high level pass the
        headroom rule where the sky is faint, at the edges of the field. None leaves the rule out.

    Returns
    -------
    out : dict
        ``bits`` (uint16, shape (2048, 2048)), ``thresholds`` (dict of what was used, by flag,
        including each quadrant's NOISY and UNSTABLE cut), ``skipped`` (flags not made and why),
        ``response`` (the sky response, or None), ``rate`` (the dark rate, or None) and
        ``lit`` (where the response was judged, or None).
    """
    bits = np.zeros(dark.shape, np.uint16)
    q = quadrant_map()
    thr: Dict = {}
    skipped: Dict[str, str] = {}
    nan = ~np.isfinite(dark)
    bits[(dark <= low_clip_adu) & ~nan] |= BITS["LOW_CLIP"]
    bits[(dark >= high_clip_adu) & ~nan] |= BITS["HIGH_CLIP"]
    fixed_hd = (dark > high_dark_adu) & ~nan
    thr.update(LOW_CLIP=low_clip_adu, HIGH_CLIP=high_clip_adu)
    if sky is not None and headroom is not None:
        clip = (bits & (BITS["LOW_CLIP"] | BITS["HIGH_CLIP"])) != 0
        sig = sky - dark
        local = block_median(sig, ~clip & ~nan & np.isfinite(sig))
        known = np.isfinite(local)
        need = dark + float(headroom) * np.clip(np.nan_to_num(local), 0, None)
        hd = (known & (need >= full_scale_adu) & ~nan) | (~known & fixed_hd)
        bits[hd] |= BITS["HIGH_DARK"]
        thr["HIGH_DARK"] = {"rule": "headroom", "headroom": float(headroom), "full_scale_adu": full_scale_adu,
                            "fixed_adu_where_sky_unknown": high_dark_adu,
                            "pct_sky_known": round(100.0 * float(known.mean()), 3),
                            "pct_flagged": round(100.0 * float(hd.mean()), 4),
                            "pct_fixed_rule_would_flag": round(100.0 * float(fixed_hd.mean()), 4)}
    else:
        bits[fixed_hd] |= BITS["HIGH_DARK"]
        thr["HIGH_DARK"] = {"rule": "fixed", "adu": high_dark_adu}
    if stuck_adu is not None:
        stuck = (dark > stuck_adu) & ~nan
        thr["HIGH_DARK"].update(stuck_adu=float(stuck_adu), n_stuck_only=int((stuck & ((bits & BITS["HIGH_DARK"]) == 0)).sum()))
        bits[stuck] |= BITS["HIGH_DARK"]
    base_bad = (bits & (BITS["LOW_CLIP"] | BITS["HIGH_CLIP"] | BITS["HIGH_DARK"])) != 0
    judged = ~base_bad & ~nan

    rate = None
    if long_dark is not None and t_long > t_short:
        rate = (long_dark - dark) / (t_long - t_short)
        sat_long = long_dark >= high_clip_adu        # saturated in the long dark: the rate is a lower limit
        bits[((rate > hot_rate) | sat_long) & judged & np.isfinite(rate)] |= BITS["HOT"]
        thr["HOT"] = {"rate_adu_s": hot_rate, "t_short_s": t_short, "t_long_s": t_long,
                      "or_saturated_in_long_dark": True}
    else:
        skipped["HOT"] = "no longer dark exposure given"

    thr["NOISY"] = {}
    for qq in (1, 2, 5, 6):
        sel = judged & (q == qq) & np.isfinite(noise)
        med, sig = float(np.median(noise[sel])), robust_sigma(noise[sel])
        cut = med + nsig * sig
        bits[sel & (noise > cut)] |= BITS["NOISY"]
        thr["NOISY"][f"Q{qq}"] = {"median": med, "sigma": sig, "cut": cut}

    if early is not None and late is not None:
        d = early - late
        thr["UNSTABLE"] = {}
        for qq in (1, 2, 5, 6):
            sel = judged & (q == qq) & np.isfinite(d)
            med, sig = float(np.median(d[sel])), robust_sigma(d[sel])
            bits[sel & (np.abs(d - med) > nsig * sig)] |= BITS["UNSTABLE"]
            thr["UNSTABLE"][f"Q{qq}"] = {"median": med, "sigma": sig, "cut": nsig * sig}
    else:
        skipped["UNSTABLE"] = "early and late darks not given"

    response = None
    lit = None
    if sky is not None:
        clip_low = ((bits & BITS["LOW_CLIP"]) != 0) & ~nan      # they read 0 in the dark but see the sky
        response = np.full(dark.shape, np.nan, np.float64)
        pct = []
        lit = np.zeros(dark.shape, bool)
        for frame in (sky, open_sky):
            if frame is None:
                continue
            signal = frame - dark
            good = judged & np.isfinite(signal) & ((bits & BITS["HOT"]) == 0)
            f = lit_field(signal, good, lit_frac, lit_margin, sat_mask=frame >= sky_sat_adu) & ~lit
            with np.errstate(invalid="ignore", divide="ignore"):
                response[f] = (signal / block_median(signal, good & f))[f]
            lit |= f
            pct.append(round(100.0 * float(f.mean()), 3))
        sel = (judged | clip_low) & lit & np.isfinite(response)
        low = sel & (response < low_resp)
        high = sel & (response > high_resp)
        thr.update(LOW_RESP=low_resp, HIGH_RESP=high_resp,
                   RESP_FIELD={"lit_frac": lit_frac, "margin_px": lit_margin, "sky_sat_adu": sky_sat_adu,
                               "pct_judged": round(100.0 * float(lit.mean()), 3), "pct_by_frame": pct})
    else:
        low = high = np.zeros(dark.shape, bool)
        skipped["LOW_RESP"] = skipped["HIGH_RESP"] = "no sky files given"

    clip_low = (bits & BITS["LOW_CLIP"]) != 0     # LOW_CLIP carries no other flag of the dark (cold-test rule)
    bits[clip_low] = BITS["LOW_CLIP"]
    bits[low] |= BITS["LOW_RESP"]
    bits[high] |= BITS["HIGH_RESP"]
    return {"bits": bits, "thresholds": thr, "skipped": skipped, "response": response, "rate": rate,
            "lit": lit}


def counts(bits: np.ndarray) -> list:
    """Share of pixels per flag, per quadrant and in all.

    Parameters
    ----------
    bits : ndarray of uint16, shape (2048, 2048)
        Bit mask in D.

    Returns
    -------
    rows : list of dict
        One row per flag and one for 'ANY': ``flag``, ``bit``, ``n_all``, ``pct_all`` and
        ``pct_Q1``, ``pct_Q2``, ``pct_Q5``, ``pct_Q6``.
    """
    q = quadrant_map()
    rows = []
    for name, b in list(BITS.items()) + [("ANY", 0xFFFF)]:
        m = (bits & b) != 0
        r = {"flag": name, "bit": b if name != "ANY" else "", "n_all": int(m.sum()),
             "pct_all": round(100.0 * m.mean(), 4)}
        for qq in (1, 2, 5, 6):
            r[f"pct_Q{qq}"] = round(100.0 * m[q == qq].mean(), 4)
        rows.append(r)
    return rows


def compare(new: np.ndarray, old: np.ndarray) -> list:
    """Compare two bit masks flag by flag.

    Parameters
    ----------
    new, old : ndarray of uint16, shape (2048, 2048)
        Bit masks in D.

    Returns
    -------
    rows : list of dict
        Per flag and for 'ANY': pixels flagged in both, only in ``new``, only in ``old``, and
        the share of ``old``'s flagged pixels that ``new`` flags too (``pct_old_kept``).
    """
    rows = []
    for name, b in list(BITS.items()) + [("ANY", 0xFFFF)]:
        a, o = (new & b) != 0, (old & b) != 0
        both = int((a & o).sum())
        rows.append({"flag": name, "both": both, "only_new": int((a & ~o).sum()),
                     "only_old": int((o & ~a).sum()),
                     "pct_old_kept": round(100.0 * both / o.sum(), 3) if o.sum() else ""})
    return rows
