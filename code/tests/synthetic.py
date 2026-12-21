"""Synthetic GNOMIC night for the reduction's tests.

Makes, in a data root:

- ``DARKS/``: full-frame dark files as read (1024 x 4096 per frame), at the science timing and at
  1 s, with the cold test's kinds of bad pixels: LOW_CLIP (true dark below zero, reads 0),
  HIGH_DARK (stuck at 8000-15000 ADU), HOT (high dark current), NOISY and drifting (UNSTABLE)
  pixels, and ordinary pixels near 2500 ADU.
- ``NIGHT/``: subframe science files (stored in detector X/Y with GSUB cards, as gamma v0.5.6
  writes them) with two star images (the two apertures, SX below DX), a nod between two
  positions every ``nod_every`` files, a smooth thermal background that drifts in time, random
  offsets per readout row (a detector X column per quadrant), the same bad pixels, and a
  companion at a fixed sky position angle that rotates on the detector with the parallactic
  angle. LBT_PARA and LBT_PAE are computed here with astropy's apparent sidereal time,
  independently of reduce_nomic's formula.
"""
from __future__ import annotations

import datetime as dt
import os
from typing import Dict

import numpy as np
from astropy.io import fits

LAT, LNG = 32.7014, -109.889


def parangle(t: dt.datetime, ra_h: float, dec_d: float) -> float:
    """Parallactic angle by astropy's apparent sidereal time.

    Parameters
    ----------
    t : datetime
        UTC.
    ra_h, dec_d : float
        RA (hours) and Dec (degrees).

    Returns
    -------
    pa : float
        Degrees, atan2(sin H, cos(dec) tan(lat) - sin(dec) cos H).
    """
    from astropy import units as u
    from astropy.time import Time
    from astropy.utils import iers
    iers.conf.auto_download = False
    lst = Time(t, scale="utc").sidereal_time("apparent", longitude=LNG * u.deg).hour
    h = np.radians((lst - ra_h) * 15.0)
    d, la = np.radians(dec_d), np.radians(LAT)
    return float(np.degrees(np.arctan2(np.sin(h), np.cos(d) * np.tan(la) - np.sin(d) * np.cos(h))))


def gauss(ny: int, nx: int, x: float, y: float, fwhm: float, amp: float) -> np.ndarray:
    """A circular Gaussian image.

    Parameters
    ----------
    ny, nx : int
        Image shape.
    x, y : float
        Center, pixels.
    fwhm : float
        FWHM, pixels.
    amp : float
        Peak.

    Returns
    -------
    img : ndarray, shape (ny, nx)
        The Gaussian.
    """
    s = fwhm / 2.3548
    yy, xx = np.mgrid[0:ny, 0:nx]
    return amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))


def bad_pixels(rng) -> Dict[str, np.ndarray]:
    """Draw the detector's bad pixels, in D.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    kinds : dict
        Boolean maps (2048, 2048): ``low_clip`` (13%), ``high_dark`` (21%), ``hot`` (1%),
        ``noisy`` (1%), ``unstable`` (0.5%), disjoint.
    """
    u = rng.random((2048, 2048))
    edges = np.cumsum([0.13, 0.21, 0.01, 0.01, 0.005])
    names = ["low_clip", "high_dark", "hot", "noisy", "unstable"]
    out, lo = {}, 0.0
    for n, hi in zip(names, edges):
        out[n] = (u >= lo) & (u < hi)
        lo = hi
    return out


def to_raw(d: np.ndarray) -> np.ndarray:
    """Turn a detector image D into the frame as read (inverse of ``layout.raw_to_detector``).

    Parameters
    ----------
    d : ndarray, shape (2048, 2048)
        D[Y, X].

    Returns
    -------
    raw : ndarray, shape (1024, 4096)
        Frame as read: D[Y, X] = R[X, 4095 - Y] for X <= 1023 and R[2047 - X, 2047 - Y] for
        X >= 1024.
    """
    r = np.empty((1024, 4096), d.dtype)
    y = np.arange(2048)
    r[:, 4095 - y] = d[:, :1024].T[:, y]
    r[2047 - np.arange(1024, 2048)[:, None], 2047 - y[None, :]] = d[:, 1024:].T
    return r


def write(path: str, frames: np.ndarray, cards: Dict, gz: bool = False) -> None:
    """Write a GNOMIC-like file: empty primary with the cards, RAWFRAMES (uint16), METADATA.

    Parameters
    ----------
    path : str
        Output file.
    frames : ndarray, shape (n, ny, nx)
        Frames, ADU.
    cards : dict
        Primary header cards.
    gz : bool, default False
        Write ``path`` gzip-compressed.

    Returns
    -------
    None
        The file is written.
    """
    ph = fits.PrimaryHDU()
    for k, v in cards.items():
        ph.header[k] = v
    im = fits.ImageHDU(np.clip(np.round(frames), 0, 16383).astype(np.uint16), name="RAWFRAMES")
    md = fits.BinTableHDU.from_columns([fits.Column("META", "J", array=np.arange(len(frames)))], name="METADATA")
    fits.HDUList([ph, im, md]).writeto(path)
    if gz:
        import gzip
        import shutil
        with open(path, "rb") as fi, gzip.open(path + ".gz", "wb", compresslevel=1) as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(path)


def make_night(root: str, seed: int = 1, n_files: int = 24, n_frames: int = 20, nod_every: int = 4,
               x0: int = 700, y0: int = 800, nx: int = 600, ny: int = 400, fwhm: float = 8.0,
               companion=(45.0, 30.0, 0.02), ra_h: float = 7.0, dec_d: float = 30.0,
               t_start=dt.datetime(2026, 12, 19, 6, 30, 0), cadence_s: float = 180.0,
               field_stop: bool = True, sx_open_from: int = 20) -> Dict:
    """Write the synthetic night.

    Parameters
    ----------
    root : str
        Data root (made).
    seed : int, default 1
        Random seed.
    n_files, n_frames, nod_every : int
        Science files, frames per file, files per nod position.
    x0, y0, nx, ny : int
        Subframe origin and size in D.
    fwhm : float, default 8
        PSF FWHM, pixels.
    companion : tuple of float, default (45, 30, 0.02)
        Separation (px), sky position angle (degrees, from detector +Y toward -X at zero
        parallactic angle) and contrast.
    ra_h, dec_d : float
        Target RA (hours) and Dec (degrees).
    t_start : datetime
        DATE-OBS of the first file, UTC.
    cadence_s : float, default 180
        Seconds between files.
    sx_open_from : int or None, default 20
        From this file on, SX's AO loop is open: its image (and its companion) is 3 times as
        broad, 9 times fainter at the peak (same flux), and drifts by 6 px in X per file. None
        keeps it closed.
    field_stop : bool, default True
        Light only a disk of radius 235 px at the subframe's center, with a sharp edge, and
        8% of the background outside it, as the field stop does on sky (UT 2026-12-19).

    Returns
    -------
    truth : dict
        ``pa`` per file (LBT_PARA, LBT_PAE), star positions per nod, the bad-pixel kinds, the
        companion, the subframe, and the folders.
    """
    rng = np.random.default_rng(seed)
    kinds = bad_pixels(rng)
    dark = np.full((2048, 2048), 2500.0) + rng.normal(0, 30, (2048, 2048))
    dark[kinds["low_clip"]] = -120.0
    dark[kinds["high_dark"]] = rng.uniform(9000, 15000, kinds["high_dark"].sum())
    rate = np.full((2048, 2048), 50.0)
    rate[kinds["hot"]] = 2e5
    sig = np.full((2048, 2048), 6.0)
    sig[kinds["noisy"]] = 200.0
    exp_s, per_s = 0.01186, 0.012
    os.makedirs(os.path.join(root, "DARKS"))
    os.makedirs(os.path.join(root, "NIGHT"))

    def dark_frames(n, t_exp, drift):
        """Dark frames in D at one exposure, with the unstable pixels shifted by ``drift``."""
        base = dark + rate * t_exp + kinds["unstable"] * drift
        return np.clip(base[None] + rng.normal(0, 1, (n, 2048, 2048)) * sig[None], 0, 16383)

    for k in range(4):
        fr = dark_frames(6, exp_s, 400.0 * k)
        t = t_start + dt.timedelta(hours=3, minutes=k)
        write(os.path.join(root, "DARKS", f"GNOMIC_DARK_UT20261219_{k + 1:05d}.fits"),
              np.stack([to_raw(f) for f in fr]),
              {"EXPTIME": exp_s, "FRAMETIM": per_s, "NFRAMES": 6, "DATE-OBS": t.isoformat(timespec="milliseconds"),
               "DATE-END": (t + dt.timedelta(seconds=1)).isoformat(timespec="milliseconds")})
    for k in range(2):
        fr = dark_frames(4, 0.99986, 0.0)
        t = t_start + dt.timedelta(hours=4, minutes=k)
        write(os.path.join(root, "DARKS", f"GNOMIC_DARK_UT20261219_{k + 11:05d}.fits"),
              np.stack([to_raw(f) for f in fr]),
              {"EXPTIME": 0.99986, "FRAMETIM": 1.0, "NFRAMES": 4, "DATE-OBS": t.isoformat(timespec="milliseconds"),
               "DATE-END": (t + dt.timedelta(seconds=4)).isoformat(timespec="milliseconds")})

    sub = (slice(y0, y0 + ny), slice(x0, x0 + nx))
    dsub, ssub = dark[sub], sig[sub]
    yy, xx = np.mgrid[0:ny, 0:nx]
    # SX below DX (as GNOMIC's cold stops place them), nodded in X; in nod 0 DX has the smaller X
    pos = {0: [(245.0, 120.0), (230.0, 290.0)], 1: [(380.0, 115.0), (395.0, 285.0)]}
    sep, pa_sky, contrast = companion
    pas = []
    amp = 6000.0
    # readout quadrant of each subframe pixel (D quadrants: X<1024/>=1024, Y<1024/>=1024)
    gx, gy = xx + x0, yy + y0
    lit = (xx - nx / 2.0) ** 2 + (yy - ny / 2.0) ** 2 <= 235.0 ** 2
    for k in range(n_files):
        t = t_start + dt.timedelta(seconds=k * cadence_s)
        te = t + dt.timedelta(seconds=n_frames * per_s)
        p0, p1 = parangle(t, ra_h, dec_d), parangle(te, ra_h, dec_d)
        pas.append((p0, p1))
        nodk = (k // nod_every) % 2
        frames = []
        bg_level = 3000.0 + 40.0 * k
        bg = bg_level + 300.0 * (xx / nx) + 150.0 * np.sin(yy / 60.0) + 80.0 * np.sin(k / 3.0) * (yy / ny)
        if field_stop:   # lit field with a sharp edge (a field stop), as on sky: dim outside
            bg = np.where(lit, bg, 0.08 * bg)
        for i in range(n_frames):
            ti = t + dt.timedelta(seconds=(i + 0.5) * per_s)
            pa = parangle(ti, ra_h, dec_d) if i in (0, n_frames - 1) else p0 + (p1 - p0) * (i + 0.5) / n_frames
            img = bg.copy()
            for ap_k, (sx, sy) in enumerate(pos[nodk]):
                jx, jy = rng.normal(0, 0.3, 2)
                fw, am = fwhm, amp
                if ap_k == 0 and sx_open_from is not None and k >= sx_open_from:
                    fw, am = 3 * fwhm, amp / 9.0
                    sx = sx + 6.0 * (k - sx_open_from + 1)
                img += gauss(ny, nx, sx + jx, sy + jy, fw, am)
                th = np.radians(pa_sky + pa)
                cx, cy = sx + jx - sep * np.sin(th), sy + jy + sep * np.cos(th)
                img += gauss(ny, nx, cx, cy, fw, am * contrast)
            stripes = rng.normal(0, 8, (2, 2, nx))   # per readout row: D column, per quadrant
            img += stripes[(gy >= 1024).astype(int), (gx >= 1024).astype(int), xx]
            raw = dsub + rate[sub] * exp_s + img + rng.normal(0, 1, (ny, nx)) * np.hypot(ssub, np.sqrt(np.clip(img, 0, None) / 10))
            frames.append(np.clip(raw, 0, 16383))
        cards = {"EXPTIME": exp_s, "FRAMETIM": per_s, "NFRAMES": n_frames,
                 "DATE-OBS": t.isoformat(timespec="milliseconds"), "DATE-END": te.isoformat(timespec="milliseconds"),
                 "LBT_PARA": p0, "LBT_PAE": p1, "GSAVE": "SUBFRAME", "GSUB_X0": x0, "GSUB_Y0": y0,
                 "GSUB_NX": nx, "GSUB_NY": ny, "LTV1": -x0, "LTV2": -y0,
                 "ROFFSETX": 0.0, "ROFFSETY": 0.0 if nodk == 0 else 1.2}
        write(os.path.join(root, "NIGHT", f"GNOMIC_SCIENCE_Synth_UT20261219_{k + 1:05d}.fits"),
              np.stack(frames), cards, gz=(k % 5 == 3))
    return {"pa": pas, "pos": pos, "sx_open_from": sx_open_from, "kinds": kinds, "dark": dark, "companion": companion, "sub": (x0, y0, nx, ny), "lit": lit,
            "fwhm": fwhm, "ra_h": ra_h, "dec_d": dec_d}
