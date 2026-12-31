"""KLIP-TPE adapter for a GNOMIC reduction folder, and the ``klip-tpe-gnomic`` command.

It takes the products as reduce_nomic hands them to KLIP-TPE (its ``tools/klip_tpe_inputs.py``),
read from the folder that ``reduce-gnomic`` wrote, one partition per aperture, or per aperture and
nod position (``SX_A``, ``SX_B``, ``DX_A``, ``DX_B``; cubes 1 and 2) when it ran with ``split_nods``:

- every binned frame (``<dataset>_<side>_cube1_align_cen_bin.fits``), so that KLIP-TPE makes the
  final frame selection, with reduce_nomic's frame tags (``_frametags1_bin.csv``: ``corrs``,
  ``noises``, ``coronoise``) for its ``corr_thresh``, ``noise_max`` and ``coronoise_max``;
- the parallactic angles (``_angles1_bin.fits``), unwrapped in time order;
- the clean median PSF (``_cube1_align_cen_clean_median_PSF.fits``), cut to a box of half size
  ``PSF_HALF_ARCSEC``, as the injection template. The frames are peak-scaled as the PSF is, so a
  contrast is a ratio to the star's flux in that box.

The derotated images have north up and east left, which takes a detector with the sky's parity (the
observer's recollection, 2026-12-23; not checked on a known binary). The star is at (``XCEN``, ``YCEN``) of the cube's header. NaN pixels stay NaN (KLIP-TPE takes them
as no data), and frames whose star lies more than ``MAX_OFFSET_PX`` from the center are left out.

Everything else is KLIP-TPE's own ``generic`` command, run with these loaders and with its search
space changed for GNOMIC:

- ``filter``, the high-pass width, is searched over ``FILTER_ARCSEC``, 15 to 101 px, about 0.55 to 3.7
  FWHM, and not from 0 to 25 px (``--filter-min`` and ``--filter-max`` set other ends);
- ``anglemax`` is held open when the field rotates less than ``MIN_SPAN_DEG``: its floor is
  20 deg, so it could not act;
- ``comb_type``, the combination of the derotated frames, is searched among ``COMB_TYPES`` for each
  partition ("nwadi" is noise-weighted), and so is ``mean_sub``, the means subtracted before KLIP:
  none, each frame's over the zone ("spatial"), the references' mean frame ("temporal") or both.
  ``--comb-type`` and ``--mean-sub`` fix either one;
- ``bin``, ``filter``, ``comb_type`` and ``mean_sub`` are linked: every partition of a trial has the
  same value (``--link`` names others; KLIP-TPE itself links the first two). KLIP-FM model images of a median combination are
  approximate, since a median is not linear; the search scores injected companions instead.

Usage
-----
    klip-tpe-gnomic REDUCTION [--tag TAG] [--workers N] [--resume] [--smoke] [--no-show]
                    [--sides SX DX] [--ann-arcsec 0 0.7 1.5 ...] [--n-iter N ...] [--n-init N ...]
                    [--comb-type search|nwadi|mean|median] [--mean-sub search|none|spatial|temporal|both]
                    [--link NAME ...] [--pixel-bin N] [--n-remeasure N] [--filter-min PX] [--filter-max PX] [--use-contrast C ...] [--pxscale S] [--lam M] [--dry-run] [-- KLIP-TPE OPTIONS]

``REDUCTION`` is a finished ``reduce-gnomic`` output folder, such as ``Procyon_UT20261219``. The run
goes to ``REDUCTION/klip_tpe/run_<REDUCTION's name>_<TAG>``, so that the live window, which KLIP-TPE
titles with the run folder's name, names the target. ``--smoke`` makes a 6-evaluation test of the
first annulus in ``smoke_...``, and ``--resume`` goes on with the run from its checkpoint, in the
search space that it started with (also one
named ``run_<TAG>``, as runs were before 2026-12-23). ``--pixel-bin 5``
averages blocks of 5 x 5 px before KLIP: GNOMIC's PSF is 27 px wide, so native pixels hold little but noise that the image's scale
does not need, and cost time. All options stay in native pixels. ``--n-remeasure`` is the number of injections that a trial's
score averages. A list
of ``--n-iter``, ``--n-init`` or ``--use-contrast`` shorter than the annuli repeats its last value.
Options after
``--`` go to klip-tpe unchanged, after this command's own.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Plate scale, arcsec per px: NOMIC's 0.0179 times GeoSnap's 18 um over the Aquarius' 30 um pixels.
#: Not measured on sky for GNOMIC.
PXSCALE = 0.0179 * 18.0 / 30.0
NOMIC_PXSCALE = 0.0179
LAM = 11.1e-6                    # m, the N' band center that reduce_nomic's KLIP-TPE runs use
PSF_HALF_ARCSEC = 30 * NOMIC_PXSCALE       # reduce_nomic's 30 px box half size
MAX_OFFSET_PX = 8.0              # reduce_nomic's 5 NOMIC px
MIN_SPAN_DEG = 25.0
#: Narrowest, starting and widest high-pass searched, arcsec: 15, 45 and 101 px. Narrower than half the FWHM the filter
#: takes the companion with the noise. With fixed settings the S/N of injected companions (sweep_filter.py on Merak, UT
#: 2026-12-25) peaks at 19-31 px in the first annulus and is flat near 45-81 px in the second to fourth, falling by 7 to 14%
#: at 101 px; only the third rises again, by 18 +- 6% at 171 px. Annuli beyond 2.9 arcsec were not measured.
FILTER_ARCSEC = (0.161, 0.483, 1.085)
COMB_TYPES = ("nwadi", "mean", "median")                     # KLIP-TPE's combinations; the first is its default
LINKS = ("bin", "filter", "comb_type", "mean_sub")             # one value for all partitions of a trial
MEAN_SUBS = ("none", "spatial", "temporal", "both")          # klip_tpe.klip.MEAN_SUBS
#: reduce_nomic's name of a cube of every binned frame: prefix and cube number.
CUBE_NAME = re.compile(r"(.*)_cube([12])_align_cen_bin\.fits$")
ANN_ARCSEC = (0.0, 0.70, 1.50, 2.20, 2.90, 3.60, 4.30)      # as far as the cut allows (annuli)


def frame_tags(path: str) -> Dict[str, np.ndarray]:
    """Read reduce_nomic's frame tags.

    Parameters
    ----------
    path : str
        ``<dataset>_<side>_frametags1_bin.csv``.

    Returns
    -------
    tags : dict of str to ndarray
        ``corrs``, ``noises`` and ``coronoise``, one value per binned frame, in KLIP-TPE's names
        and units, and ``angle_deg``.
    """
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("corrs", "noises", "coronoise", "angle_deg")}


def star_offsets(cube: np.ndarray, center: Tuple[float, float], radius: float = 67.0) -> np.ndarray:
    """Distance of each frame's star from the center.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        Frames.
    center : tuple of float
        Expected star position (x, y), px.
    radius : float, default 67
        Radius of the disk searched, px.

    Returns
    -------
    offset : ndarray, shape (n,)
        Distance of the brightest pixel within the disk, after a Gaussian smoothing of sigma 3 px,
        from the center, px; inf for a frame with no data there.
    """
    from scipy.ndimage import gaussian_filter
    n, ny, nx = cube.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - center[0], yy - center[1])
    out = np.full(n, np.inf)
    for q in range(n):
        f = np.where(np.isfinite(cube[q]), cube[q], 0.0)
        if np.any(np.isfinite(cube[q][r <= radius])):
            s = np.where(r <= radius, gaussian_filter(f, 3.0), -np.inf)
            out[q] = float(r.ravel()[int(np.argmax(s))])
    return out


def bin_pixels(data: np.ndarray, center: Tuple[float, float], size: int) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Average blocks of pixels, with the star's pixel in the middle of a block.

    Parameters
    ----------
    data : ndarray, shape (..., ny, nx)
        Images. Rows and columns that do not fill a block at the edges are left out.
    center : tuple of float
        Star's position (x, y), px.
    size : int
        Side of the blocks, px, odd.

    Returns
    -------
    binned : ndarray, shape (..., my, mx)
        Means of the finite pixels, NaN where more than half of a block has no data.
    center : tuple of float
        Star's position in the binned images, px.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError(f"blocks of {size} px: the side must be odd")
    cut, cen = [], []
    for c, n in zip(center[::-1], data.shape[-2:]):
        p = int(round(c))
        lo, hi = (p - size // 2) // size, (n - 1 - p - size // 2) // size               # whole blocks before and after the star's
        cut.append(slice(p - lo * size - size // 2, p + hi * size + size // 2 + 1))
        cen.append(lo + (c - p) / size)
    z = data[(Ellipsis, *cut)]
    my, mx = z.shape[-2] // size, z.shape[-1] // size
    z = z.reshape(z.shape[:-2] + (my, size, mx, size))
    good = np.isfinite(z)
    n = good.sum(axis=(-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(good, z, 0).sum(axis=(-3, -1), dtype=np.float64) / n
    out[2 * n < size * size] = np.nan
    return out.astype(data.dtype), (cen[1], cen[0])


def load_side(cube_path: str, angles_path: str, psf_path: str, name: str, pxscale: float = PXSCALE,
              angle_sign: float = 1.0, log=print, pixel_bin: int = 1):
    """Load one aperture's products as a KLIP-TPE dataset.

    Parameters
    ----------
    cube_path : str
        ``<dataset>_<side>_cube1_align_cen_bin.fits``; the frame tags are read from
        ``<dataset>_<side>_frametags1_bin.csv`` beside it.
    angles_path : str
        ``<dataset>_<side>_angles1_bin.fits``, deg.
    psf_path : str
        ``<dataset>_<side>_cube1_align_cen_clean_median_PSF.fits``.
    name : str
        Partition name.
    pxscale : float, default PXSCALE
        Plate scale of the products, arcsec per px, for the PSF box.
    angle_sign : float, default 1
        Factor on the angles. +1: KLIP-TPE derotates counterclockwise by the angle.
    log : callable, default print
        Progress output.
    pixel_bin : int, default 1
        Side of the blocks of pixels averaged (:func:`bin_pixels`), odd.

    Returns
    -------
    ds : klip_tpe.reducer.Dataset
        The frames kept, their angles and tags, with the PSF box in ``meta["psf"]``.

    Raises
    ------
    ValueError
        When the frames, angles and tags do not match, or no frame has its star at the center.
    """
    from astropy.io import fits
    from klip_tpe.instruments import generic
    pre, cn = CUBE_NAME.match(cube_path).groups()
    with fits.open(cube_path, memmap=False) as h:
        cube = np.asarray(h[0].data, np.float32)
        ny, nx = cube.shape[1:]
        cen = (float(h[0].header.get("XCEN", (nx - 1) / 2)), float(h[0].header.get("YCEN", (ny - 1) / 2)))
    ang = np.asarray(fits.getdata(angles_path), float).ravel()
    tags = frame_tags(f"{pre}_frametags{cn}_bin.csv")
    tag_ang = tags.pop("angle_deg")
    if not cube.shape[0] == ang.size == tag_ang.size:
        raise ValueError(f"{name}: {cube.shape[0]} frames, {ang.size} angles, {tag_ang.size} frame tags")
    if np.max(np.abs(ang - tag_ang)) > 1e-2:
        raise ValueError(f"{name}: the frame tags' angles are not the angles file's")
    ang = np.rad2deg(np.unwrap(np.deg2rad(ang)))
    off = star_offsets(cube, cen)
    keep = np.isfinite(ang) & (off <= MAX_OFFSET_PX)
    for v in tags.values():
        keep &= np.isfinite(v)
    if not keep.any():
        raise ValueError(f"{name}: no frame has its star within {MAX_OFFSET_PX} px of {cen}")
    psf = np.asarray(fits.getdata(psf_path), float)
    if pixel_bin > 1:
        cube, _ = bin_pixels(cube, cen, pixel_bin)
        psf, cen = bin_pixels(psf, cen, pixel_bin)
        pxscale = pxscale * pixel_bin
    h2 = int(round(PSF_HALF_ARCSEC / pxscale))
    x0, y0 = int(round(cen[0] + 0.5)) - h2, int(round(cen[1] + 0.5)) - h2
    psf = psf[y0:y0 + 2 * h2, x0:x0 + 2 * h2]
    if not np.all(np.isfinite(psf)):
        raise ValueError(f"{name}: the PSF box holds NaN")
    ds = generic.load_cube(cube[keep], ang[keep], psf=psf, name=name, center=cen, angle_sign=angle_sign,
                           tags={k: v[keep] for k, v in tags.items()},
                           meta={"psf_center": (cen[0] - x0, cen[1] - y0), "source": os.path.basename(cube_path)})
    log(f"  {name}: {int(keep.sum())} of {keep.size} binned frames (star at most {off[keep].max():.1f} px off), "
        f"reduce_nomic frame tags, PSF box {2 * h2} px" + (f", pixels binned {pixel_bin} x {pixel_bin}" if pixel_bin > 1 else ""))
    return ds


def add_comb_type(space) -> None:
    """Add ``comb_type`` to a search space, after each partition's own parameters.

    Parameters
    ----------
    space : klip_tpe.space.SearchSpace
        The search space.

    Returns
    -------
    None
        Inserts one categorical of ``COMB_TYPES`` per partition into ``space.params``, or a single one
        when the partitions share their parameters.
    """
    from klip_tpe.space import Param
    for pid in dict.fromkeys(p.partition for p in space.params if p.role == "reduction"):
        last = max(i for i, p in enumerate(space.params) if p.role == "reduction" and p.partition == pid)
        name = "comb_type" if pid is None else f"comb_type_{pid}"
        space.params.insert(last + 1, Param(name, 0, len(COMB_TYPES) - 1, "categorical", choices=list(COMB_TYPES), default=COMB_TYPES[0],
                                            base="comb_type", partition=pid, doc="combination of the derotated frames"))


def filter_range(pxscale: float, filter_min: Optional[int] = None, filter_max: Optional[int] = None) -> Tuple[int, int, int]:
    """Return the high-pass widths searched and the one the search starts from.

    Parameters
    ----------
    pxscale : float
        Plate scale, arcsec per px.
    filter_min, filter_max : int or None, default None
        Narrowest and widest width, px. None takes ``FILTER_ARCSEC``'s, made odd.

    Returns
    -------
    lo, start, hi : int
        Narrowest, starting and widest width, px. The start is clipped to the ends.

    Raises
    ------
    ValueError
        When the narrowest is negative or not below the widest.
    """
    lo, start, hi = (2 * int(v / pxscale // 2) + 1 for v in FILTER_ARCSEC)
    lo, hi = lo if filter_min is None else filter_min, hi if filter_max is None else filter_max
    if not 0 <= lo < hi:
        raise ValueError(f"high-pass range {lo} to {hi} px")
    return lo, min(max(start, lo), hi), hi


def install(pxscale: float, comb_type: Optional[str] = None, filter_max: Optional[int] = None, filter_min: Optional[int] = None,
            links: Optional[Sequence[str]] = None, pixel_bin: int = 1) -> None:
    """Make this process's ``klip-tpe generic`` read GNOMIC reductions.

    Parameters
    ----------
    pxscale : float
        Plate scale, arcsec per px.
    comb_type : str or None, default None
        "search" searches the combination of the derotated frames, a name of ``COMB_TYPES`` fixes it, and
        None leaves KLIP-TPE's own, as for a resumed run, whose space comes from its checkpoint.
    filter_max, filter_min : int or None, default None
        Widest and narrowest high-pass searched, px (:func:`filter_range`).
    links : sequence of str or None, default None
        Parameters with one value for all partitions of a trial. None leaves KLIP-TPE's own, or a resumed run's.
    pixel_bin : int, default 1
        Side of the blocks of pixels averaged before KLIP, px. ``pxscale`` and the filter widths stay in the products' pixels.

    Returns
    -------
    None
        Replaces ``load_cube`` and ``make_space`` of ``klip_tpe.instruments.generic``, which its
        command line calls, by versions that use :func:`load_side` for reduce_nomic products and
        the search ranges of the module's docstring.
    """
    from klip_tpe.instruments import generic
    if getattr(generic, "_gnomic", False):
        return
    plain_load, plain_space = generic.load_cube, generic.make_space
    if links is not None:
        from klip_tpe.runner import RunConfig
        plain_init = RunConfig.__init__

        def init(self, *args, **kw):
            """``RunConfig``'s own, with GNOMIC's links where the caller names none."""
            kw.setdefault("link_params", list(links))
            plain_init(self, *args, **kw)

        RunConfig.__init__ = init

    def load_cube(cube, angles, psf=None, name="data", **kw):
        """``generic.load_cube``, with reduce_nomic's products read by ``load_side``."""
        if isinstance(cube, str) and CUBE_NAME.match(cube):
            return load_side(cube, angles, psf, name, pxscale, kw.get("angle_sign", 1.0), pixel_bin=pixel_bin)
        return plain_load(cube, angles, psf=psf, name=name, **kw)

    def make_space(reducer, *args, **kw):
        """``generic.make_space``, with the high-pass range in arcsec an idle ``anglemax`` held open and ``comb_type``."""
        span = max(float(np.ptp(reducer.frame_angles(p))) for p in reducer.partitions())
        if span < MIN_SPAN_DEG:
            kw["pin"] = dict(kw.get("pin") or {}, anglemax=360.0)
        if comb_type in COMB_TYPES:
            kw["pin"] = dict(kw.get("pin") or {}, comb_type=comb_type)
        space = plain_space(reducer, *args, **kw)
        lo, start, hi = (max(int(round(v / pixel_bin)), 1) for v in filter_range(pxscale, filter_min, filter_max))
        for p in space.params:
            if p.name == "filter" or p.name.startswith("filter_"):
                p.lo, p.default, p.hi = type(p.lo)(lo), type(p.default)(start), type(p.hi)(hi)
        if comb_type == "search":
            add_comb_type(space)
        return space

    generic.load_cube, generic.make_space, generic._gnomic = load_cube, make_space, True


def data_args(reduction: str, sides: Optional[Sequence[str]], pxscale: float, lam: float) -> List[str]:
    """KLIP-TPE's data options for a reduction folder.

    Parameters
    ----------
    reduction : str
        ``reduce-gnomic`` output folder.
    sides : sequence of str or None
        Apertures ("SX") or, after ``split_nods``, also single nod positions ("SX_A"); None takes
        every one in ``summary.json``.
    pxscale : float
        Plate scale, arcsec per px.
    lam : float
        Wavelength, m.

    Returns
    -------
    args : list of str
        ``--cube``, ``--angles``, ``--psf``, ``--names``, ``--pxscale``, ``--lam``, ``--diam`` and
        ``--fwhm-px`` (the median over the apertures of the FWHM measured on the PSF).

    Raises
    ------
    FileNotFoundError
        When the folder is not a finished reduction or lacks a product.
    """
    from astropy.io import fits
    from .products import measure_fwhm
    with open(os.path.join(reduction, "summary.json")) as fh:
        summ = json.load(fh)
    use = [s for s in summ["sides"] if not sides or s in sides or s.rsplit("_", 1)[0] in sides]
    if not use:
        raise KeyError(f"none of {sides} in {list(summ['sides'])}")
    paths: Dict[str, List[str]] = {"cube": [], "angles": [], "psf": []}
    fw = []
    for s in use:
        side, nod = s.rsplit("_", 1) if s.endswith(("_A", "_B")) else (s, "A")
        pre, cn = os.path.join(reduction, f"{summ['dataset']}_{side}"), "AB".index(nod) + 1
        psf = f"{pre}_cube{cn}_align_cen_clean_median_PSF.fits"
        for key, path in (("cube", f"{pre}_cube{cn}_align_cen_bin.fits"), ("angles", f"{pre}_angles{cn}_bin.fits"),
                          ("psf", psf), (None, f"{pre}_frametags{cn}_bin.csv")):
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            if key:
                paths[key].append(path)
        fw.append(float(measure_fwhm(np.asarray(fits.getdata(psf), float))))
    return (["--cube"] + paths["cube"] + ["--angles"] + paths["angles"] + ["--psf"] + paths["psf"] + ["--names"] + use
            + ["--pxscale", f"{pxscale:g}", "--lam", f"{lam:g}", "--diam", "8.4", "--fwhm-px", f"{np.median(fw):.2f}"])


def repeated_coadds(red: str) -> List[str]:
    """Find partitions whose binned frames hold a coadd more than once.

    Parameters
    ----------
    red : str
        Finished reduction folder.

    Returns
    -------
    sides : list of str
        Names of the partitions in ``summary.json`` whose ``kept_coadds`` repeat an index.
    """
    with open(os.path.join(red, "summary.json")) as fh:
        sides = json.load(fh).get("sides") or {}
    return [k for k, v in sides.items() if len(set(v.get("kept_coadds", []))) < len(v.get("kept_coadds", []))]


def annuli(half: int, pxscale: float, filter_max: Optional[int] = None) -> List[float]:
    """Default annulus edges for a cut.

    Parameters
    ----------
    half : int
        Half size of the frames, px.
    pxscale : float
        Plate scale, arcsec per px.
    filter_max : int, optional
        Widest high-pass, px (default :func:`filter_range`'s).

    Returns
    -------
    edges : list of float
        The edges of ``ANN_ARCSEC``, arcsec, that leave half the widest high-pass (which zeroes the
        frame's border) inside the frame, then that limit itself, rounded down to 0.1 arcsec, when
        it adds at least 0.3 arcsec: with the default filters 0, 0.7, 1.5 for 200 px, and for 440 px
        ``ANN_ARCSEC`` with 4.1 in place of 4.3.
    """
    lim = (half - (filter_max or filter_range(pxscale)[2]) / 2) * pxscale
    edges = [e for e in ANN_ARCSEC if e <= lim]
    last = np.floor(lim * 10) / 10
    if len(edges) < len(ANN_ARCSEC) and last - edges[-1] >= 0.3 - 1e-6:
        edges.append(float(last))
    return edges


def saved_pixel_bin(run_dir: str, pxscale: float) -> int:
    """Return the pixel binning that a run was started with, from its plate scale.

    Parameters
    ----------
    run_dir : str
        Run folder.
    pxscale : float
        Plate scale of the products, arcsec per px.

    Returns
    -------
    size : int
        Side of the blocks, px; 1 when the run does not record its plate scale.
    """
    try:
        with open(os.path.join(run_dir, "run_setup.txt")) as fh:
            found = re.search(r"^pxscale / fwhm\(px\) : ([0-9.eE+-]+)", fh.read(), re.M)
    except FileNotFoundError:
        found = None
    return max(int(round(float(found.group(1)) / pxscale)), 1) if found else 1


def fill(values: Sequence, n: int) -> List:
    """Repeat a list's last value up to a length.

    Parameters
    ----------
    values : sequence
        One value or more.
    n : int
        Length wanted.

    Returns
    -------
    full : list
        ``values`` extended to n entries, or cut to n.
    """
    v = list(values)
    return (v + [v[-1]] * n)[:n]


def main(argv: Sequence[str]) -> int:
    """Run, test or resume KLIP-TPE on a GNOMIC reduction.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when klip-tpe returns, 2 when the folder, the run directory or klip-tpe is not as needed.
    """
    argv = list(argv)
    extra: List[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(prog="klip-tpe-gnomic", description=__doc__.split("\n\n")[0])
    ap.add_argument("reduction")
    ap.add_argument("--tag", default="adi")
    ap.add_argument("--workers", default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--sides", nargs="+")
    ap.add_argument("--ann-arcsec", type=float, nargs="+")
    ap.add_argument("--n-iter", type=int, nargs="+", default=[500])
    ap.add_argument("--n-init", type=int, nargs="+", default=[100])
    ap.add_argument("--comb-type", choices=("search",) + COMB_TYPES, default="search")
    ap.add_argument("--mean-sub", choices=("search",) + MEAN_SUBS, default="search")
    ap.add_argument("--link", nargs="*", choices=("bin", "n_ang", "filter", "angsep", "anglemax", "corr_thresh", "noise_max", "coronoise_max",
                                                  "k_klip", "mean_sub", "comb_type"), default=list(LINKS))
    ap.add_argument("--pixel-bin", type=int, choices=(1, 3, 5, 7), default=1)
    ap.add_argument("--n-remeasure", type=int, default=3)
    ap.add_argument("--filter-min", type=int)
    ap.add_argument("--filter-max", type=int)
    ap.add_argument("--use-contrast", type=float, nargs="+")
    ap.add_argument("--pxscale", type=float, default=PXSCALE)
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        filter_range(a.pxscale, a.filter_min, a.filter_max)
    except ValueError as exc:
        ap.error(str(exc))
    red = os.path.abspath(a.reduction)
    try:
        data = data_args(red, a.sides, a.pxscale, a.lam)
    except (FileNotFoundError, KeyError) as exc:
        print(f"{red}: not a finished reduce-gnomic folder ({exc})", file=sys.stderr)
        return 2
    twice = [] if a.resume else repeated_coadds(red)
    if twice:
        print(f"{red}: coadds are used twice in {', '.join(twice)} (a bug fixed on 2026-12-26); first run reduce-gnomic "
              f"DATASET --resume --redo-from products", file=sys.stderr)
        return 2
    kind = "smoke_" if a.smoke else "run_"
    run_dir = os.path.join(red, "klip_tpe", f"{kind}{os.path.basename(red)}_{a.tag}")
    old_dir = os.path.join(red, "klip_tpe", kind + a.tag)            # the name without the target
    if a.resume and not os.path.isdir(run_dir) and os.path.isdir(old_dir):
        run_dir = old_dir
    if a.resume and not os.path.isdir(run_dir):
        print(f"{run_dir}: no run to resume", file=sys.stderr)
        return 2
    if not a.resume and os.path.exists(run_dir):
        print(f"{run_dir} exists; use --resume to go on with it, or another --tag", file=sys.stderr)
        return 2
    show = [] if a.no_show else ["--show"]
    nbin = saved_pixel_bin(run_dir, a.pxscale) if a.resume else a.pixel_bin
    for key, scale in (("--pxscale", nbin), ("--fwhm-px", 1.0 / nbin)):
        i = data.index(key) + 1
        data[i] = f"{float(data[i]) * scale:.6g}"
    if a.resume:
        cmd = ["resume", "--instrument", "generic"] + data + ["--workers", a.workers, "--run-dir", run_dir] + show
    else:
        from astropy.io import fits
        half = int(fits.getheader(data[1])["NAXIS1"]) // 2
        edges = [e / (a.pxscale * nbin) for e in (a.ann_arcsec or annuli(half, a.pxscale, a.filter_max))]
        n_iter, n_init = ([str(v) for v in fill(q, len(edges) - 1)] for q in (a.n_iter, a.n_init))
        if a.smoke:
            edges, n_iter, n_init = edges[:2], ["6"], ["4"]
        cmd = (["generic"] + data + ["--ann-edges"] + [f"{e:.2f}" for e in edges] + ["--n-iter"] + n_iter
               + ["--n-init"] + n_init + ["--n-remeasure", str(a.n_remeasure), "--min-coverage", "0.4", "--edge-padding", "all",
                  "--mean-sub", a.mean_sub])
        if a.use_contrast:
            cmd += ["--use-contrast"] + [f"{c:g}" for c in fill(a.use_contrast, len(edges) - 1)]
        cmd += (["--n-top", "1", "--n-valid", "2", "--contrast-grid", "off", "--final-grid", "off"] if a.smoke else ["--verify"])
        cmd += ["--workers", a.workers, "--run-dir", run_dir] + show
    cmd += extra
    print("klip-tpe " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if not a.resume:
        print(f"comb_type: {a.comb_type}; linked over the partitions: {' '.join(a.link) or 'nothing'}", flush=True)
    if a.dry_run:
        return 0
    try:
        from klip_tpe import cli
    except ImportError as exc:
        print(f"klip-tpe is not installed here ({exc}); see the README's KLIP-TPE section", file=sys.stderr)
        return 2
    install(a.pxscale, None if a.resume else a.comb_type, a.filter_max, a.filter_min, None if a.resume else a.link, nbin)
    sys.argv = ["klip-tpe"] + cmd
    out = cli.main(cmd)
    return int(out or 0)


def main_entry() -> None:
    """Console entry point ``klip-tpe-gnomic``."""
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    main_entry()
