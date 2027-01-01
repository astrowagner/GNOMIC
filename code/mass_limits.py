#!/usr/bin/env python3
"""Convert contrast limits in N' to companion masses with Sonora atmospheres and internal plus stellar heating.

Usage
-----
    python3 mass_limits.py TABLES CONTRAST_KLIP_CSV CONTRAST_CADI_CSV OUT [STAR]

``TABLES`` holds ``evolution_and_photometery.tar.gz`` (Sonora Bobcat, Zenodo 5063476), ``photometry.zip`` and ``evolution.zip`` (Sonora
Diamondback, Zenodo 12735103), ``n-band_thruput.txt`` (the N' transmission, from github.com/ddefrere/nodrs, input/) and ``atmo2020.csv``
(the evolution of Phillips et al. 2020, A&A 637, A38, from github.com/aburgasser/splat, src/splat/resources/EvolutionaryModels/). The CSV files are
those of ``merak_figures.py``. ``STAR`` is a key of ``STARS``, default ``merak``. Writes ``fig_mass.png``, ``mass_limits.csv`` and
``mass_numbers.json`` to ``OUT``, with ``_STAR`` added to the names for a star other than Merak.

For another star, the limits are Merak's in mJy at the same separations in arcsec, divided by the star's flux. That holds where the
background sets the noise; close to the star, where the residual starlight does, the limits would be worse for a brighter star. The same
holds for the limits scaled to 100 hr. The one for Fizeau imaging has the gain of phased mirrors against the background and nothing for
the sharper PSF's effect on starlight.

Notes
-----
A companion of mass M has the internal temperature Tint(M, age) of the evolution tables, which start hot after formation, and is heated by
the star to Teq = T* sqrt(R* / 2a) (1 - A)^(1/4). Its atmosphere is the model of Teff^4 = Tint^4 + Teq^4 at its gravity. The projected
separation is taken as a, so Teq is an upper limit. The atmospheres are those of isolated objects.

The N' flux follows from Bobcat's fluxes in the JWST filters F1000W, F1065C, F1130W and F1280W, joined by straight lines in log flux
against log wavelength and averaged over the N' curve by photons. Diamondback has no filter that fits N'; its cloudy atmospheres change
the flux by the ratio of its cloudy (f_sed = 2) to its clear flux in WISE W3 at the same temperature and gravity, above 1300 K. In the
evolution they clear between 1300 and 1000 K, depending on gravity; that range lies far below the limits.

Two extensions reach 80 Jupiter masses at all ages. Where a Sonora track ends sooner, it goes on with the relative change of Teff and the
change of log g along ATMO 2020's, whose last step (75 to 78.6 Jupiter masses) is continued to 80. Outside 200 to 2400 K, the flux is that
at the nearest temperature in the atmosphere grid times the ratio of the black bodies' fluxes.

The exposure time for a companion of contrast c is EXPOSURE (C / c)^2, with the contrast limit C at SEP_TIME: noise that falls as the
square root of time.
"""
import csv
import json
import os
import re
import sys
import tarfile
import zipfile
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce.figures import style  # noqa: E402


@dataclass(frozen=True)
class Star:
    """A star, and what to draw for it.

    Parameters
    ----------
    name : str
        Name for the figure; empty for none.
    distance : float
        Distance, pc.
    flux : float
        N' flux, Jy.
    teff : float
        Effective temperature, K.
    theta : float
        Limb-darkened angular diameter, mas.
    ages : tuple of float
        Ages computed, Gyr.
    drawn : tuple of float
        Ages drawn, Gyr, one panel each.
    masses : tuple of float
        Companion masses drawn, Jupiter masses.
    finer : dict of float to tuple of float
        Further masses drawn at an age (Gyr).
    ylim : tuple of float
        Contrast range drawn.
    header : float
        Contrast at which the heads of the columns stand.
    au : tuple of float
        Ticks of the axis in AU.
    deep : bool, default False
        Whether to add, to the figure and the numbers, the limit scaled to MAX_HOURS, without and with Fizeau
        imaging, and the companion that takes MAX_HOURS at SEP_TIME without it.
    """

    name: str
    distance: float
    flux: float
    teff: float
    theta: float
    ages: tuple
    drawn: tuple
    masses: tuple
    finer: dict
    ylim: tuple
    header: float
    au: tuple
    deep: bool = False


STARS = {
    # Flux: Ertel et al. 2018. Teff and diameter: Boyajian et al. 2012. The ages span those published for the Ursa Major group; 0.4 Gyr,
    # the one adopted, is close to the 414 +/- 23 Myr of Jones et al. 2015.
    "merak": Star("", 24.45, 4.2, 9377.0, 1.149, (0.2, 0.4, 1.0), (0.2, 0.4), (1, 2, 5, 13, 30, 50, 65, 80), {0.2: (10, 11, 12)},
                  (2e-5, 1e-2), 7e-4, (20, 40, 60, 80, 100)),
    # Flux: Pathak et al. 2021, A&A 652, A121 (11.25 um). The 5.4 Jy of Ertel et al. 2020 is 0.68 of a black body of this diameter and
    # Teff; the ratio is 0.88 for Merak and eps Eri. Teff, diameter and distance: Korolik et al. 2023. Ages: Mamajek & Hillenbrand 2008 and
    # Di Folco et al. 2004.
    "tau_cet": Star("τ Ceti", 3.652, 7.5, 5320.0, 2.019, (5.8, 10.0), (5.8, 10.0), (1, 2, 5, 10, 13, 15, 20, 30, 50, 65, 80),
                    {5.8: (9,), 10.0: (12,)}, (5e-6, 4e-2), 1.1e-2, (2, 4, 6, 8, 10, 12, 14), True),
    # Flux: Ertel et al. 2020. Teff, distance and the age of 1.1 Gyr: Sanghi et al. 2026, arXiv:2602.23423. Diameter: from the 0.738 solar
    # radii of Rains et al. 2020. Age of 0.4 Gyr: the low end of 0.4 to 0.8 Gyr, Mamajek & Hillenbrand 2008.
    "eps_eri": Star("ε Eridani", 3.220, 7.4, 5062.0, 2.132, (0.4, 1.1), (0.4, 1.1), (1, 2, 3, 4, 5, 7, 10, 13, 30, 50, 80),
                    {0.4: (1.5,)}, (5e-6, 4e-2), 1.3e-2, (2, 4, 6, 8, 10, 12), True),
}
"""dict of str to Star : the stars this script knows."""
EXPOSURE, SEP_TIME = 12579 / 2 / 3600, 2.0
"""float : exposure time behind the limits (hr, both apertures together on the star) and the separation (arcsec) that stands for the
background limit."""
MAX_HOURS = 100.0
"""float : longest exposure time (hr) of the companions drawn, and that of the deeper limit (``Star.deep``)."""
FIZEAU = 1.22
"""float : gain in S/N of the phased mirrors over two separate images at equal exposure time, in the background limit (``fizeau_gain.py``)."""
T_GRID = (201.0, 2395.0)
"""tuple of float : range of Teff (K) taken from the atmosphere grids."""
ALBEDO = 0.3
"""float : Bond albedo of the companion."""
FSED, T_CLOUDS = 2, 1300.0
"""int, float : settling parameter of the clouds, as in the evolution table, and the temperature (K) below which none are counted."""
MSUN_MJUP = 1047.35
"""float : solar mass, in Jupiter masses."""
R_JUP = 7.1492e7
"""float : Jupiter's equatorial radius, m."""
NODES = {"F1000W": 9.95, "F1065C": 10.575, "F1130W": 11.31, "F1280W": 12.81}
"""dict : effective wavelengths of the JWST filters used, um."""


def radius(mass, logg):
    """Return the radius of a companion.

    Parameters
    ----------
    mass : float or ndarray
        Mass, Jupiter masses.
    logg : float or ndarray
        Log of the surface gravity, cm/s^2.

    Returns
    -------
    r : float or ndarray
        Radius, m.
    """
    return np.sqrt(1.26687e17 * np.asarray(mass) / (10.0 ** np.asarray(logg) / 100.0))


def band_weights(path):
    """Return the weights that turn log fluxes at ``NODES`` into the N' flux.

    Parameters
    ----------
    path : str
        Transmission table: wavelength (um) and percent.

    Returns
    -------
    average : callable
        Takes log10 fluxes, shape (..., 4), and returns the photon-weighted mean F_nu over N', shape (...).
    """
    with open(path) as fh:
        t = np.array([[float(x) for x in line.split()[:2]] for line in fh if re.match(r"^\s*\d", line)])
    t = t[(t[:, 0] > 9.95) & (t[:, 0] < 12.81)]
    w = np.clip(t[:, 1], 0, None) / t[:, 0]
    x, nodes = np.log(t[:, 0]), np.log(list(NODES.values()))

    def average(logf):
        """Average the interpolated spectrum over the filter."""
        logf = np.asarray(logf, float)
        f = np.array([10 ** np.interp(x, nodes, q) for q in logf.reshape(-1, 4)])
        return (np.trapezoid(f * w, t[:, 0], axis=1) / np.trapezoid(w, t[:, 0])).reshape(logf.shape[:-1])

    return average


def bobcat(path, average):
    """Read Sonora Bobcat, solar composition.

    Parameters
    ----------
    path : str
        ``evolution_and_photometery.tar.gz``.
    average : callable
        From :func:`band_weights`.

    Returns
    -------
    surface : callable
        Log10 of the N' flux at the surface times pi, that is F_nu (r / d)^-2 in mJy, against log10 Teff and log g.
    evolution : ndarray, shape (n, 4)
        Age (Gyr), mass (Jupiter masses), Tint (K) and log g.
    """
    with tarfile.open(path) as tar:
        get = lambda name: tar.extractfile(name).read().decode("latin-1").splitlines()
        lines = get("photometry_tables/flux_table_JWST+0.0")
        evo = get("evolution_tables/evo_tables+0.0/nc+0.0_co1.0_age")
    head = next(x for x in lines if x.startswith("Teff")).replace("log g", "logg").replace("log Kzz", "logKzz").split()
    rows = np.array([[float(q.rstrip("*")) for q in x.split()] for x in lines if re.match(r"^\s*\d+\.", x) and len(x.split()) == len(head)])
    flux = average(rows[:, [head.index(k) for k in NODES]])                               # mJy at 10 pc for the radius in the table
    scale = (10 * 3.0857e16 / (rows[:, head.index("R/Rsun")] * 6.9599e8)) ** 2
    grid = LinearNDInterpolator(np.c_[np.log10(rows[:, 0]), rows[:, 1]], np.log10(flux * scale))

    def surface(logt, logg):
        """Interpolate the grid, and follow black bodies outside its temperatures."""
        edge = np.clip(logt, *np.log10(T_GRID))
        planck = lambda x: -np.log10(np.expm1(14387.77 / 11.34 / 10 ** x))
        return grid(edge, logg) + planck(np.asarray(logt)) - planck(edge)

    e = np.array([[float(q) for q in x.split()] for x in evo if len(x.split()) == 6 and re.match(r"^\s*\d", x)])
    return surface, np.c_[e[:, 0], e[:, 1] * MSUN_MJUP, e[:, 3], e[:, 4]]


def diamondback(photometry, evolution):
    """Read Sonora Diamondback, solar composition.

    Parameters
    ----------
    photometry, evolution : str
        ``photometry.zip`` and ``evolution.zip``.

    Returns
    -------
    ratio : callable
        Log10 of the cloudy over the clear flux in W3 against log10 Teff and log g.
    evolution : ndarray, shape (n, 4)
        As :func:`bobcat`'s, for clouds that clear between 1300 and 1000 K depending on gravity.
    """
    mag = {}
    with zipfile.ZipFile(photometry) as z:
        lines = z.read("photometry/m0.0_synthetic_photometry_hybrid-grav.dat").decode("latin-1").splitlines()
    i = next(k for k, x in enumerate(lines) if x.strip().startswith("temp"))
    head = [x.strip() for x in lines[i].split("\t") if x.strip()]
    for x in lines[i + 1:]:
        if len(x.split()) == len(head):
            q = dict(zip(head, map(float, x.split())))
            mag.setdefault((q["temp"], round(np.log10(100 * q["grav"]), 3)), {})[int(q["clouds"])] = q["W3"]      # clouds: f_sed, 0 for clear
    both = {k: v for k, v in mag.items() if k[0] >= T_CLOUDS and np.isfinite(v.get(FSED, np.nan) - v.get(0, np.nan))}
    grid = LinearNDInterpolator([[np.log10(t), g] for t, g in both], [-0.4 * (v[FSED] - v[0]) for v in both.values()])
    ratio = lambda logt, logg: grid(np.minimum(logt, np.log10(T_GRID[1])), logg)
    with zipfile.ZipFile(evolution) as z:
        lines = z.read("evolution/hybrid-grav_f2_m0.0_age").decode("latin-1").splitlines()
    e = np.array([[float(q) for q in x.split()] for x in lines if len(x.split()) == 6 and re.match(r"^\s*\d", x)])
    return ratio, np.c_[e[:, 0], e[:, 1] * MSUN_MJUP, e[:, 3], e[:, 4]]


def at_age(evolution, age):
    """Interpolate an evolution table to one age.

    Parameters
    ----------
    evolution : ndarray, shape (n, 4)
        Age (Gyr), mass (Jupiter masses), Tint (K) and log g.
    age : float
        Age, Gyr.

    Returns
    -------
    track : ndarray, shape (m, 3)
        Mass, Tint and log g for the masses tabulated on both sides of the age, linear in log age.
    """
    out = []
    for m in np.unique(evolution[:, 1]):
        q = evolution[evolution[:, 1] == m]
        q = q[np.argsort(q[:, 0])]
        if q[0, 0] <= age <= q[-1, 0]:
            out.append((m, 10 ** np.interp(np.log(age), np.log(q[:, 0]), np.log10(q[:, 2])), np.interp(np.log(age), np.log(q[:, 0]), q[:, 3])))
    return np.array(out)


def extend(track, guide, top=80.0):
    """Continue a track to higher masses along another model.

    Parameters
    ----------
    track, guide : ndarray, shape (m, 3)
        Mass (Jupiter masses), Tint (K) and log g at one age (:func:`at_age`): the track and the model to follow.
    top : float, default 80.0
        Mass to reach, Jupiter masses. The guide's last step is continued if it ends sooner.

    Returns
    -------
    longer : ndarray, shape (k, 3)
        The track, with one point per Jupiter mass added up to `top`; unchanged if it reaches `top`.
    """
    end = track[-1]
    if end[0] >= top:
        return track
    x, (a, b) = np.append(np.arange(np.ceil(end[0] + 0.5), top), top), guide[-2:]
    at = lambda m, k: np.where(m <= b[0], np.interp(m, guide[:, 0], guide[:, k]), b[k] + (m - b[0]) * (b[k] - a[k]) / (b[0] - a[0]))
    return np.r_[track, np.c_[x, end[1] * at(x, 1) / at(end[0], 1), end[2] + at(x, 2) - at(end[0], 2)]]


def duration(hours):
    """Format a time.

    Parameters
    ----------
    hours : float
        Time, hr.

    Returns
    -------
    text : str
        Two significant figures, with k for thousands and M for millions; "<0.1" below 0.1 hr, where the scaling has no use.
    """
    if hours < 0.1:
        return "<0.1"
    for unit, size in (("M", 1e6), ("k", 1e3), ("", 1)):
        v = float(f"{hours:.1e}") / size
        if v >= 1 or not unit:
            return f"{v:.0f}{unit}" if v >= 10 else f"{v:.1f}{unit}"


def equilibrium(star, sep):
    """Return the temperature that the star's light gives a companion.

    Parameters
    ----------
    star : Star
        The star.
    sep : float or ndarray
        Separation, arcsec, taken as the true one.

    Returns
    -------
    teq : float or ndarray
        Temperature, K, for heat spread over the whole surface.
    """
    return star.teff * np.sqrt(star.theta / 1000 / 4 / np.asarray(sep)) * (1 - ALBEDO) ** 0.25        # R* / 2a = (theta / 2) / (2 sep)


def contrast(star, track, surface, sep, clouds=None, heat=True):
    """Return the N' contrast of companions along a track.

    Parameters
    ----------
    star : Star
        The star.
    track : ndarray, shape (m, 3)
        Mass (Jupiter masses), Tint (K) and log g.
    surface : callable
        Bobcat's surface flux (:func:`bobcat`).
    sep : float
        Separation, arcsec.
    clouds : callable or None, default None
        Ratio of cloudy to clear flux (:func:`diamondback`). None leaves the atmospheres clear.
    heat : bool, default True
        Whether the star heats the companion.

    Returns
    -------
    c : ndarray, shape (m,)
        Contrast, NaN outside the atmosphere grid.
    """
    t = (track[:, 1] ** 4 + (equilibrium(star, sep) ** 4 if heat else 0)) ** 0.25
    logf = surface(np.log10(t), track[:, 2])
    if clouds is not None:
        logf = logf + np.nan_to_num(clouds(np.log10(t), track[:, 2]))                       # clear below T_CLOUDS
    return 10 ** logf * (radius(track[:, 0], track[:, 2]) / (star.distance * 3.0857e16)) ** 2 / (star.flux * 1000)


def limit(level, c, mass):
    """Return the mass above which every companion of the track is brighter than a contrast.

    Parameters
    ----------
    level : float
        Contrast limit.
    c, mass : ndarray, shape (m,)
        Contrast and mass (Jupiter masses) along the track.

    Returns
    -------
    m : float
        Mass, or infinity when the heaviest companion in the grid is fainter than the limit.
    """
    ok = np.isfinite(c)
    c, mass = c[ok], mass[ok]
    if c[-1] < level:
        return np.inf
    below = np.where(c < level)[0]
    if not below.size:
        return mass[0]
    i = below[-1]
    return float(np.interp(np.log(level), np.log(c[i:i + 2]), mass[i:i + 2]))


def at_masses(track, masses):
    """Interpolate a track to chosen masses.

    Parameters
    ----------
    track : ndarray, shape (m, 3)
        From :func:`at_age`.
    masses : sequence of float
        Masses, Jupiter masses.

    Returns
    -------
    picked : ndarray, shape (k, 3)
        Mass, Tint and log g for the k masses inside the track.
    """
    q = np.array([x for x in masses if track[0, 0] <= x <= track[-1, 0]], float)
    return np.c_[q, 10 ** np.interp(q, track[:, 0], np.log10(track[:, 1])), np.interp(q, track[:, 0], track[:, 2])]


def spread(y, gap):
    """Move label positions apart.

    Parameters
    ----------
    y : ndarray
        Positions wanted.
    gap : float
        Smallest distance allowed.

    Returns
    -------
    moved : ndarray
        Positions in the same order, pushed apart evenly where they were closer than `gap`.
    """
    order = np.argsort(y)
    v = np.asarray(y, float)[order]
    for _ in range(500):
        for i in range(len(v) - 1):
            short = gap - (v[i + 1] - v[i])
            if short > 1e-6:
                v[i], v[i + 1] = v[i] - short / 2, v[i + 1] + short / 2
    out = np.empty_like(v)
    out[order] = v
    return out


def exposure(curve, c):
    """Return the exposure time that brings the limit down to a contrast, in the background limit.

    Parameters
    ----------
    curve : list of (float, float)
        Separation (arcsec) and 5 sigma contrast reached in EXPOSURE hours.
    c : float or ndarray
        Contrast of a companion at SEP_TIME.

    Returns
    -------
    hours : float or ndarray
        Exposure time for 5 sigma, hr, with both apertures.
    """
    return EXPOSURE * (np.interp(SEP_TIME, *np.array(curve).T) / np.asarray(c)) ** 2


def faintest(star, track, surface, curve):
    """Return the mass of the companion that takes MAX_HOURS at SEP_TIME.

    Parameters
    ----------
    star : Star
        The star.
    track : ndarray, shape (m, 3)
        Clear track (:func:`at_age`, :func:`extend`).
    surface : callable
        Bobcat's surface flux (:func:`bobcat`).
    curve : list of (float, float)
        Separation (arcsec) and 5 sigma contrast reached in EXPOSURE hours.

    Returns
    -------
    mass : float
        Mass, Jupiter masses.
    """
    hours = lambda m: exposure(curve, contrast(star, at_masses(track, [m]), surface, SEP_TIME))[0]
    level = exposure(curve, 1.0) ** 0.5 / MAX_HOURS ** 0.5                                  # contrast reached in MAX_HOURS
    guess = limit(level, contrast(star, track, surface, SEP_TIME), track[:, 0])
    return brentq(lambda m: np.log(hours(m) / MAX_HOURS), 0.9 * guess, 1.1 * guess)


def draw(star, path, curve, adi, tracks, surface):
    """Draw the contrast limits beside the contrasts of companions within reach of MAX_HOURS, one panel for each age.

    Parameters
    ----------
    star : Star
        The star.
    path : str
        PNG file to write.
    curve, adi : list of (float, float)
        Separation (arcsec) and 5 sigma contrast of KLIP-TPE and of classical ADI.
    tracks : dict of float to ndarray
        Clear track (:func:`at_age`, :func:`extend`) for each age (Gyr).
    surface : callable
        Bobcat's surface flux (:func:`bobcat`).
    """
    plt = style()
    sep = np.linspace(0.3, 3.95, 60)
    shown = {}
    for age, track in tracks.items():
        last = {faintest(star, track, surface, curve)} if star.deep else set()
        q = at_masses(track, sorted({*star.masses, *star.finer.get(age, ()), *last}))
        hours = exposure(curve, contrast(star, q, surface, SEP_TIME))
        near = hours <= MAX_HOURS * (1 + 1e-6)
        shown[age] = q[near], hours[near]
    every = np.unique(np.concatenate([q[:, 0] for q, _ in shown.values()]))
    color = dict(zip(every, plt.get_cmap("viridis")(0.85 * np.log10(every / every[0]) / np.log10(every[-1] / every[0]))))
    text = {m: tuple(0.8 * c for c in col[:3]) for m, col in color.items()}                 # darker, to be read on white
    fig, axes = plt.subplots(1, len(tracks), figsize=(7.2, 3.7), layout="constrained", sharey=True)
    gap = 0.12 * np.log10(star.ylim[1] / star.ylim[0]) / np.log10(500)                                # room for a line of text, dex
    for ax, (age, (q, hours)) in zip(axes, shown.items()):
        ax.semilogy(*np.array(adi).T, "o-", color="black", ms=2.5, lw=1.1, label="Classical ADI, 5σ")
        ax.semilogy(*np.array(curve).T, "s-", color="#d95f02", ms=2.5, lw=1.6, label="KLIP-TPE, 5σ")
        if star.deep:
            x, c = np.array(curve).T
            ax.semilogy(x, c * np.sqrt(EXPOSURE / MAX_HOURS), "--", color="#d95f02", lw=1.3, label=f"KLIP-TPE Scaled to {MAX_HOURS:.0f} hr, 5σ")
            ax.semilogy(x, c * np.sqrt(EXPOSURE / MAX_HOURS) / FIZEAU, "-.", color="#d81b8c", lw=1.3, label=f"Fizeau, Scaled to {MAX_HOURS:.0f} hr, 5σ")
        both = np.array([contrast(star, q, surface, x) for x in sep])
        for k, y in enumerate(10 ** spread(np.log10(both[-1]), gap)):
            m = q[k, 0]
            ax.semilogy(sep, both[:, k], color=color[m], lw=1.3, label="Companions, Clear Atmospheres" if m == 50 else None)
            for x, t in zip((4.75, 5.65, 6.45, 7.25), (f"{round(m, 1):g}", f"{q[k, 1]:.0f}", f"{radius(m, q[k, 2]) / R_JUP:.2f}", duration(hours[k]))):
                ax.text(x, y, t, color=text[m], ha="right", va="center", fontsize=7)
        for x, t in zip((4.85, 5.65, 6.5, 7.3), ("$M$\n($M_{\\rm J}$)", "$T_{\\rm int}$\n(K)", "$R$\n($R_{\\rm J}$)", "$t_{\\rm exp}$\n(hr)")):
            ax.text(x, star.header, t, ha="right", va="bottom", fontsize=7)
        when = f"{age * 1000:.0f} Myr" if age < 1 else f"{age:g} Gyr"
        ax.set(title=f"{star.name}, {when}".lstrip(", "), xlabel="Separation (Arcsec)", xlim=(0.2, 7.4), ylim=star.ylim, xticks=(1, 2, 3, 4))
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(axis="x", top=False)
        top = ax.secondary_xaxis("top", functions=(lambda x: x * star.distance, lambda x: x / star.distance))
        top.set(xlabel="Projected Separation (AU)", xticks=star.au)
    axes[0].set_ylabel("N′ Contrast")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3 if star.deep else 4, fontsize=7)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv):
    """Compute the limits and draw the figure.

    Parameters
    ----------
    argv : list of str
        The arguments after the program's name.

    Returns
    -------
    status : int
        0.
    """
    tables, klip, cadi, out = argv[:4]
    key = argv[4] if len(argv) > 4 else "merak"
    star, tail = STARS[key], "" if key == "merak" else f"_{key}"
    scale = STARS["merak"].flux / star.flux                                                # the same limit in mJy
    p = lambda name: os.path.join(tables, name)
    surface, clear = bobcat(p("evolution_and_photometery.tar.gz"), band_weights(p("n-band_thruput.txt")))
    clouds, cloudy = diamondback(p("photometry.zip"), p("evolution.zip"))
    read = lambda f: list(csv.DictReader(open(f, newline="")))
    curve = [(float(q["sep_arcsec"]), scale * float(q["contrast_5sigma"])) for q in read(klip)]
    adi = [(float(q["sep_arcsec"]), scale * float(q["contrast_5sigma"])) for q in read(cadi) if q["partition"] == "ALL" and q["contrast_5sigma"] not in ("", "nan")]
    kinds = {"clear": (clear, None), "cloudy": (cloudy, clouds)}
    q = [[float(r[k]) for k in ("age", "mass", "temperature", "gravity")] for r in read(p("atmo2020.csv"))]
    guide = np.array(q) * [1, MSUN_MJUP, 1, 1]
    tracks = {(k, a): extend(at_age(evolution, a), at_age(guide, a)) for k, (evolution, _) in kinds.items() for a in star.ages}
    rows = []
    for s, c in curve:
        row = {"sep_arcsec": s, "sep_au": s * star.distance, "contrast_5sigma": c, "flux_mjy": c * star.flux * 1000, "teq_k": float(equilibrium(star, s))}
        for (k, a), track in tracks.items():
            m = limit(c, contrast(star, track, surface, s, kinds[k][1]), track[:, 0])
            t, r = (np.interp(m, track[:, 0], q) for q in (track[:, 1], radius(track[:, 0], track[:, 2]) / R_JUP))
            row[f"mass_{k}_{a}gyr"] = m                                                     # infinite: above the grid
            row[f"teff_k_{k}_{a}gyr"] = (t ** 4 + row["teq_k"] ** 4) ** 0.25 if np.isfinite(m) else np.nan
            row[f"radius_rjup_{k}_{a}gyr"] = r if np.isfinite(m) else np.nan
        rows.append(row)
    with open(os.path.join(out, f"mass_limits{tail}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows({k: f"{v:.4g}" for k, v in r.items()} for r in rows)
    num = {"exposure_reference": {"hours": EXPOSURE, "sep_arcsec": SEP_TIME, "contrast_5sigma": float(np.interp(SEP_TIME, *np.array(curve).T))},
           "teq_k": {str(s): float(equilibrium(star, s)) for s in (0.35, 0.58, 1.10, 1.85, 3.25, 3.85)}}
    for (k, a), track in tracks.items():
        cl, c = kinds[k][1], contrast(star, track, surface, 2, kinds[k][1])
        q = at_masses(track, sorted({*star.masses, *star.finer.get(a, ())}))
        best = min(curve, key=lambda v: v[1])
        level = lambda f: limit(best[1] * f, contrast(star, track, surface, best[0], cl), track[:, 0])
        num[f"{k}_{a}gyr"] = {
            "heaviest_in_grid": float(track[np.isfinite(c), 0].max()),
            "deepest_limit": {str(f): float(level(f)) for f in (0.59, 0.9, 1, 1.1, 1.5)},
            "companions": {f"{m:g}": {"exposure_hr": float(exposure(curve, contrast(star, np.array([[m, t, g]]), surface, SEP_TIME, cl)[0])), "tint_k": float(t), "radius_rjup": float(radius(m, g) / R_JUP),
                                         "contrast": {str(s): float(contrast(star, np.array([[m, t, g]]), surface, s, cl)[0]) for s in (0.58, 1.85, 3.25)},
                                         "contrast_internal_heat_only": float(contrast(star, np.array([[m, t, g]]), surface, 1, cl, False)[0])}
                           for m, t, g in q}}
        if star.deep:
            num[f"{k}_{a}gyr"][f"deepest_limit_{MAX_HOURS:.0f}hr"] = float(level(np.sqrt(EXPOSURE / MAX_HOURS)))
            num[f"{k}_{a}gyr"][f"deepest_limit_{MAX_HOURS:.0f}hr_fizeau"] = float(level(np.sqrt(EXPOSURE / MAX_HOURS) / FIZEAU))
            if k == "clear":
                num[f"{k}_{a}gyr"][f"mass_{MAX_HOURS:.0f}hr_at_{SEP_TIME:g}as"] = float(faintest(star, track, surface, curve))
    with open(os.path.join(out, f"mass_numbers{tail}.json"), "w") as fh:
        clean = lambda x: {k: clean(v) for k, v in x.items()} if isinstance(x, dict) else x if np.isfinite(x) else None
        json.dump(clean(num), fh, indent=1)                                                 # null: outside the grid
    draw(star, os.path.join(out, f"fig_mass{tail}.png"), curve, adi, {a: tracks["clear", a] for a in star.drawn}, surface)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
