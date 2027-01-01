#!/usr/bin/env python3
"""Convert contrast limits in N' to companion masses with Sonora atmospheres and internal plus stellar heating.

Usage
-----
    python3 mass_limits.py TABLES CONTRAST_KLIP_CSV CONTRAST_CADI_CSV OUT

``TABLES`` holds ``evolution_and_photometery.tar.gz`` (Sonora Bobcat, Zenodo 5063476), ``photometry.zip`` and ``evolution.zip`` (Sonora
Diamondback, Zenodo 12735103) and ``n-band_thruput.txt`` (the N' transmission, from github.com/ddefrere/nodrs, input/). The CSV files are
those of ``merak_figures.py``. Writes ``fig_mass.png``, ``mass_limits.csv`` and ``mass_numbers.json`` to ``OUT``. The star's values are
the constants below, for Merak.

Notes
-----
A companion of mass M has the internal temperature Tint(M, age) of the evolution tables, which start hot after formation, and is heated by
the star to Teq = T* sqrt(R* / 2a) (1 - A)^(1/4). Its atmosphere is the model of Teff^4 = Tint^4 + Teq^4 at its gravity. The projected
separation is taken as a, so Teq is an upper limit. The atmospheres are those of isolated objects.

The N' flux follows from Bobcat's fluxes in the JWST filters F1000W, F1065C, F1130W and F1280W, joined by straight lines in log flux
against log wavelength and averaged over the N' curve by photons. Diamondback has no filter that fits N'; its cloudy atmospheres change
the flux by the ratio of its cloudy (f_sed = 2) to its clear flux in WISE W3 at the same temperature and gravity, above 1300 K. In the
evolution they clear between 1300 and 1000 K, depending on gravity; that range lies far below the limits.
"""
import csv
import json
import os
import re
import sys
import tarfile
import zipfile

import numpy as np
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce.figures import style  # noqa: E402

DISTANCE, AGE, AGE_ERROR = 24.45, 0.414, 0.023
"""float : distance (pc), and age and its error (Gyr) of the Ursa Major group (Jones et al. 2015)."""
FLUX, T_STAR, THETA = 4.2, 9377.0, 1.149
"""float : the star's N' flux (Jy; Ertel et al. 2018), effective temperature (K) and angular diameter (mas; Boyajian et al. 2012)."""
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
    surface : scipy.interpolate.LinearNDInterpolator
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
    surface = LinearNDInterpolator(np.c_[np.log10(rows[:, 0]), rows[:, 1]], np.log10(flux * scale))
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
    ratio : scipy.interpolate.LinearNDInterpolator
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
    ratio = LinearNDInterpolator([[np.log10(t), g] for t, g in both], [-0.4 * (v[FSED] - v[0]) for v in both.values()])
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


def equilibrium(sep):
    """Return the temperature that the star's light gives a companion.

    Parameters
    ----------
    sep : float or ndarray
        Separation, arcsec, taken as the true one.

    Returns
    -------
    teq : float or ndarray
        Temperature, K, for heat spread over the whole surface.
    """
    return T_STAR * np.sqrt(THETA / 1000 / 4 / np.asarray(sep)) * (1 - ALBEDO) ** 0.25        # R* / 2a = (theta / 2) / (2 sep)


def contrast(track, surface, sep, clouds=None, heat=True):
    """Return the N' contrast of companions along a track.

    Parameters
    ----------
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
    t = (track[:, 1] ** 4 + (equilibrium(sep) ** 4 if heat else 0)) ** 0.25
    logf = surface(np.log10(t), track[:, 2])
    if clouds is not None:
        logf = logf + np.nan_to_num(clouds(np.log10(t), track[:, 2]))                       # clear below T_CLOUDS
    return 10 ** logf * (radius(track[:, 0], track[:, 2]) / (DISTANCE * 3.0857e16)) ** 2 / (FLUX * 1000)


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
    tables, klip, cadi, out = argv
    p = lambda name: os.path.join(tables, name)
    surface, clear = bobcat(p("evolution_and_photometery.tar.gz"), band_weights(p("n-band_thruput.txt")))
    clouds, cloudy = diamondback(p("photometry.zip"), p("evolution.zip"))
    read = lambda f: list(csv.DictReader(open(f, newline="")))
    curve = [(float(q["sep_arcsec"]), float(q["contrast_5sigma"])) for q in read(klip)]
    adi = [(float(q["sep_arcsec"]), float(q["contrast_5sigma"])) for q in read(cadi) if q["partition"] == "ALL" and q["contrast_5sigma"] not in ("", "nan")]
    tc, td = at_age(clear, AGE), at_age(cloudy, AGE)
    rows = []
    for s, c in curve:
        row = {"sep_arcsec": s, "sep_au": s * DISTANCE, "contrast_5sigma": c, "flux_mjy": c * FLUX * 1000, "teq_k": float(equilibrium(s))}
        for name, track, cl, k in (("clear", tc, None, 1), ("cloudy", td, clouds, 1), ("clear_internal_only", tc, None, 0)):
            m = row["mass_" + name] = limit(c, contrast(track, surface, s, cl, bool(k)), track[:, 0])
            if k:                                                                           # temperature and radius of a companion at the limit
                t, r = (np.interp(m, track[:, 0], q) for q in (track[:, 1], radius(track[:, 0], track[:, 2]) / R_JUP))
                row["teff_k_" + name], row["radius_rjup_" + name] = ((t ** 4 + row["teq_k"] ** 4) ** 0.25, r) if np.isfinite(m) else (np.nan, np.nan)
        for name, a in (("young", AGE - AGE_ERROR), ("old", AGE + AGE_ERROR)):
            t = at_age(clear, a)
            row["mass_clear_" + name] = limit(c, contrast(t, surface, s), t[:, 0])
        rows.append(row)
    with open(os.path.join(out, "mass_limits.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows({k: (f"{v:.4g}") for k, v in r.items()} for r in rows)
    sep = np.linspace(0.3, 3.95, 60)
    masses = (1, 2, 5, 13, 30, 50, 65)
    pick = lambda track: np.c_[masses, 10 ** np.interp(masses, track[:, 0], np.log10(track[:, 1])), np.interp(masses, track[:, 0], track[:, 2])]
    at = lambda s, heat=True, track=tc, cl=None: contrast(pick(track), surface, s, cl, heat)
    both, inner = np.array([at(s) for s in sep]), np.array([at(s, False) for s in sep])
    num = {"heaviest_in_grid": {"clear": float(tc[np.isfinite(contrast(tc, surface, 2)), 0].max()), "cloudy": float(td[np.isfinite(contrast(td, surface, 2, clouds)), 0].max())},
           "tint_k": {str(m): float(t) for m, t in zip(masses, pick(tc)[:, 1])},
           "radius_rjup": {str(m): float(r) for m, r in zip(masses, radius(pick(tc)[:, 0], pick(tc)[:, 2]) / R_JUP)},
           "tint_k_cloudy": {str(m): float(t) for m, t in zip(masses, pick(td)[:, 1])},
           "radius_rjup_cloudy": {str(m): float(r) for m, r in zip(masses, radius(pick(td)[:, 0], pick(td)[:, 2]) / R_JUP)},
           "contrast_and_heating": {str(s): {str(m): [float(a), float(a / b - 1)] for m, a, b in zip(masses, at(s), at(s, False))} for s in (0.58, 1.10, 1.85, 3.25)},
           "contrast_cloudy_1.85": {str(m): float(a) for m, a in zip(masses, at(1.85, True, td, clouds))},
           "teq_k": {str(s): float(equilibrium(s)) for s in (0.35, 0.58, 1.10, 1.85, 3.25, 3.85)}}
    with open(os.path.join(out, "mass_numbers.json"), "w") as fh:
        json.dump(num, fh, indent=1)
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained", width_ratios=(1.35, 1))
    ax[0].semilogy(*np.array(adi).T, "o-", color="black", ms=3, lw=1.2, label="Classical ADI, 5σ")
    ax[0].semilogy(*np.array(curve).T, "s-", color="#d95f02", ms=3, lw=1.8, label="KLIP-TPE, 5σ")
    for k, (m, col) in enumerate(zip(masses, plt.get_cmap("viridis")(np.linspace(0, 0.85, len(masses))))):
        ax[0].semilogy(sep, both[:, k], color=col, lw=1.3, label="Companions, Internal + Stellar Heat" if k == 2 else None)
        ax[0].semilogy(sep, inner[:, k], color=col, lw=1, ls=":", label="Companions, Internal Heat Only" if k == 2 else None)
        y = both[-1, k] * {65: 1.35, 50: 0.95, 30: 0.72, 13: 0.9}.get(m, 1)
        for x, q in zip((4.45, 5.3, 6.1), (f"{m}", f"{num['tint_k'][str(m)]:.0f}", f"{num['radius_rjup'][str(m)]:.2f}")):
            ax[0].text(x, y, q, color=col if m < 65 else "#4f9a10", ha="right", va="center", fontsize=7)
    for x, q in zip((4.45, 5.3, 6.1), ("$M$\n($M_{\\rm Jup}$)", "$T_{\\rm int}$\n(K)", "$R$\n($R_{\\rm Jup}$)")):
        ax[0].text(x + 0.05, 4.2e-4, q, ha="right", va="bottom", fontsize=7)
    ax[0].set(xlabel="Separation (Arcsec)", ylabel="N′ Contrast", xlim=(0.25, 6.3), ylim=(1e-7, 1e-1), xticks=(1, 2, 3, 4))
    ax[0].legend(fontsize=7, loc="upper right")
    top = 90
    for name, col, mk, lab in (("clear", "#31688e", "o", "Clear Atmospheres"), ("cloudy", "#d95f02", "s", "Cloudy Atmospheres")):
        x = np.array([[r["sep_au"], r["mass_" + name]] for r in rows])
        f = np.isfinite(x[:, 1])
        ax[1].plot(x[f, 0], x[f, 1], mk + "-", color=col, ms=4, lw=1.4, label=lab)
        hv = num["heaviest_in_grid"][name]
        ax[1].plot(x[~f, 0], np.full((~f).sum(), hv), mk, color=col, mfc="white", ms=4)
        ax[1].errorbar(x[~f, 0], np.full((~f).sum(), hv), yerr=3, lolims=True, fmt="none", ecolor=col, lw=0.8, capsize=2)
    ax[1].axhline(13, color="0.4", lw=1, ls="--")
    ax[1].text(93, 14, "Deuterium Burning", ha="right", va="bottom", fontsize=7)
    ax[1].plot([], [], "o", color="0.4", mfc="white", ms=4, label="Above the Models' Range")
    ax[1].set(xlabel="Projected Separation (AU)", ylabel=r"Companion Mass ($M_{\rm Jup}$)", ylim=(0, top), xlim=(0, 97))
    ax[1].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 0.22))
    for a in ax:
        a.grid(alpha=0.25, lw=0.5)
    fig.savefig(os.path.join(out, "fig_mass.png"), dpi=300)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
