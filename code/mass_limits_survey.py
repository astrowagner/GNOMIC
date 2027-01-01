#!/usr/bin/env python3
"""Draw Merak's N' limits, kept in mJy, beside companions of 15 nearby stars, one panel for each star.

Usage
-----
    python3 mass_limits_survey.py TABLES CONTRAST_KLIP_CSV OUT

``TABLES`` and ``CONTRAST_KLIP_CSV`` are those of ``mass_limits.py``, which has the method. Writes to ``OUT``:

- ``fig_mass_survey.png``: the panels.
- ``mass_survey_stars.csv``: the values adopted for each star, and the masses reached in EXPOSURE and in MAX_HOURS hours at the ages
  adopted and at the ends of the range of ages.
- ``mass_survey_companions.csv``: the companions drawn, with temperatures, radii, contrasts and exposure times.

Notes
-----
The stars' N' fluxes set the contrast axis only. Masses and exposure times follow from the limits in mJy and do not depend on them.

The companions have the internal heat of their age and the star's light at the projected separation, for a Bond albedo of 0.3. Around the
nearest and the brightest stars, the light sets the temperature of the lightest companions, so their lines rise toward the star.

Where a companion of the lowest mass in the evolution tables takes less than MAX_HOURS, that companion is the last one drawn.
"""
import csv
import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mass_limits as ml  # noqa: E402

BLACK_BODY = 0.89
"""float : N' flux over that of a black body of the star's diameter and Teff at 11.1 um: the median of the nine stars below whose published
flux is used. Applied to stars without a published flux, and to Altair, whose 21.6 Jy (Ertel et al. 2020) is only 0.67 of its black body."""
MASSES = (80, 60, 40, 30, 20, 13, 10, 7, 5, 3, 2, 1)
"""tuple of float : masses that may be drawn, Jupiter masses, in order of preference after the lightest one."""
YLIM = (8e-8, 2e-1)
"""tuple of float : contrast range of all panels."""
GAP = 0.42
"""float : smallest distance between two labels, dex."""


@dataclass(frozen=True)
class Target:
    """A star of the survey.

    Parameters
    ----------
    name : str
        Name for the panel.
    distance : float
        Distance, pc.
    teff : float
        Effective temperature, K.
    theta : float
        Limb-darkened angular diameter, mas.
    flux : float or None
        Published N' flux, Jy. None takes BLACK_BODY times the black body.
    age : float
        Age adopted, Gyr.
    ages : tuple of float
        Ends of the range of published ages, Gyr.
    """

    name: str
    distance: float
    teff: float
    theta: float
    flux: float
    age: float
    ages: tuple


# Ages: the middle of the range in Werber, Wagner & Apai 2023, AJ 165, 133, unless noted. Ranges are widened by the values named.
# Fluxes: Ertel et al. 2020 or Weinberger et al. 2015, unless noted. From the hottest star to the coolest.
TARGETS = (
    # Che et al. 2011: mean of the polar and equatorial diameters, seen equator-on, and Teff from the apparent luminosity. 1 Gyr: in the
    # review of van Belle 2012, A&ARv 20, 51.
    Target("Regulus", 24.31, 11980.0, 1.411, None, 0.11, (0.09, 1.0)),
    # Flux: Pathak et al. 2021. Diameter and Teff: Boyajian et al. 2013. Age: Bond et al. 2017.
    Target("Sirius A", 2.64, 9850.0, 6.04, 118.8, 0.24, (0.237, 0.247)),
    # Diameter: Absil et al. 2013. Teff from the apparent (pole-on) luminosity; a planet over the equator gets less light. 0.7 Gyr: Monnier
    # et al. 2012.
    Target("Vega", 7.68, 9600.0, 3.305, 38.6, 0.43, (0.366, 0.7)),
    # As in mass_limits.py.
    Target("Merak", 24.45, 9377.0, 1.149, 4.2, 0.4, (0.2, 1.0)),
    # Diameter: Absil et al. 2013. Teff from the luminosity of Boyajian et al. 2013. 45 Myr: a moving group, Zuckerman 2019.
    Target("Denebola", 11.0, 8740.0, 1.342, 6.9, 0.42, (0.045, 0.593)),
    # Diameter: Absil et al. 2013. Teff from a luminosity of 10.6 Lsun. 0.1 Gyr: Bouchaud et al. 2020.
    Target("Altair", 5.13, 7714.0, 3.305, None, 0.67, (0.1, 1.055)),
    # Diameter and Teff: Chiavassa et al. 2012.
    Target("Procyon A", 3.51, 6590.0, 5.390, None, 1.9, (1.74, 2.0)),
    # Diameters and bolometric fluxes: Kervella et al. 2017. Distance: Akeson et al. 2021. Age: Joyce & Chaboyer 2018.
    Target("α Cen A", 1.332, 5795.0, 8.502, None, 5.3, (5.0, 5.6)),
    # As in mass_limits.py.
    Target("τ Cet", 3.652, 5320.0, 2.019, 7.5, 5.8, (5.8, 10.0)),
    # Diameter and Teff: Boyajian et al. 2012a.
    Target("σ Dra", 5.77, 5255.0, 1.254, 2.7, 3.0, (2.4, 3.6)),
    Target("α Cen B", 1.332, 5231.0, 5.999, None, 5.3, (5.0, 5.6)),
    # Diameter and Teff: Boyajian et al. 2012b.
    Target("40 Eri A", 5.04, 5143.0, 1.504, 3.51, 5.0, (4.3, 5.6)),
    # As in mass_limits.py. 1.1 Gyr: Sanghi et al. 2026.
    Target("ε Eri", 3.220, 5062.0, 2.132, 7.4, 0.6, (0.4, 1.1)),
    # Diameters and age: Kervella et al. 2008. Teff and distance: arXiv:2609.32893.
    Target("61 Cyg A", 3.496, 4398.0, 1.775, 4.4, 6.0, (5.0, 7.0)),
    Target("61 Cyg B", 3.496, 4174.0, 1.581, None, 6.0, (5.0, 7.0)),
)
"""tuple of Target : the stars, in the order of the panels."""


def black_body(theta, teff, wave=11.1):
    """Return the flux of a black-body star.

    Parameters
    ----------
    theta : float
        Angular diameter, mas.
    teff : float
        Temperature, K.
    wave : float, default 11.1
        Wavelength, um.

    Returns
    -------
    flux : float
        F_nu, Jy.
    """
    solid = np.pi / 4 * (theta / 1000 / 206264.806) ** 2
    return solid * 2 * 6.62607e-34 * 2.99792e8 / (wave * 1e-6) ** 3 / np.expm1(14387.77 / wave / teff) * 1e26


def choose(star, track, surface, curve):
    """Choose the companions to draw for a star.

    Parameters
    ----------
    star : mass_limits.Star
        The star.
    track : ndarray, shape (m, 3)
        Clear track at the star's age (:func:`mass_limits.extend`).
    surface : callable
        Bobcat's surface flux (:func:`mass_limits.bobcat`).
    curve : list of (float, float)
        Separation (arcsec) and 5 sigma contrast reached in EXPOSURE hours.

    Returns
    -------
    rows : ndarray, shape (k, 3)
        Mass, Tint and log g: the companion that takes MAX_HOURS, or the lightest in the tables, then those of MASSES whose labels fit.
    """
    lowest = track[0, 0]
    at = lambda m: ml.at_masses(track, [m])
    c = lambda m: float(ml.contrast(star, at(m), surface, ml.SEP_TIME)[0])
    first = lowest if ml.exposure(curve, c(lowest)) <= ml.MAX_HOURS else ml.faintest(star, track, surface, curve)
    picked = [first]
    for m in MASSES:
        if m > first and all(abs(np.log10(c(m) / c(p))) >= GAP for p in picked):
            picked.append(m)
    return np.vstack([at(m) for m in sorted(picked)])


def reached(star, track, surface, curve, hours):
    """Return the mass that the limit reaches at its deepest point.

    Parameters
    ----------
    star : mass_limits.Star
        The star.
    track : ndarray, shape (m, 3)
        Clear track at one age.
    surface : callable
        Bobcat's surface flux.
    curve : list of (float, float)
        Separation (arcsec) and 5 sigma contrast reached in EXPOSURE hours.
    hours : float
        Exposure time to scale the limit to, hr.

    Returns
    -------
    mass : float
        Mass, Jupiter masses. The lowest in the tables stands for that or less.
    """
    sep, level = min(curve, key=lambda q: q[1])
    return ml.limit(level * np.sqrt(ml.EXPOSURE / hours), ml.contrast(star, track, surface, sep), track[:, 0])


def draw(path, panels):
    """Draw the panels.

    Parameters
    ----------
    path : str
        PNG file to write.
    panels : list of tuple
        For each star its Target, mass_limits.Star, curve, companions (:func:`choose`) and surface flux.
    """
    plt = ml.style()
    sep = np.linspace(0.3, 3.95, 60)
    fig, axes = plt.subplots(5, 3, figsize=(7.2, 10.0), layout="constrained", sharex=True, sharey=True)
    shade = lambda m: plt.get_cmap("viridis")(0.85 * np.clip(np.log10(m / 0.5) / np.log10(160), 0, 1))
    for i, (ax, (target, star, curve, rows, surface)) in enumerate(zip(axes.flat, panels)):
        x, c = np.array(curve).T
        ax.semilogy(x, c, "-", color="#d95f02", lw=1.6, label="KLIP-TPE Limit of Merak in mJy, 5σ")
        ax.semilogy(x, c * np.sqrt(ml.EXPOSURE / ml.MAX_HOURS), "--", color="#d95f02", lw=1.2, label=f"Scaled to {ml.MAX_HOURS:.0f} hr")
        both = np.array([ml.contrast(star, rows, surface, q) for q in sep])
        hours = ml.exposure(curve, ml.contrast(star, rows, surface, ml.SEP_TIME))
        for k, y in enumerate(10 ** ml.spread(np.log10(both[-1]), GAP)):
            m, col = rows[k, 0], shade(rows[k, 0])
            ax.semilogy(sep, both[:, k], color=col, lw=1.1, label="Companions, Clear Atmospheres" if k == len(rows) - 1 else None)
            dark = tuple(0.8 * q for q in col[:3])
            ax.text(5.15, y, f"{round(m, 1):g}", color=dark, ha="right", va="center", fontsize=7)
            ax.text(6.45, y, ml.duration(hours[k]), color=dark, ha="right", va="center", fontsize=7)
        for q, t in ((5.2, "$M$\n($M_{\\rm J}$)"), (6.5, "$t_{\\rm exp}$\n(hr)")):
            ax.text(q, 1.3e-1, t, ha="right", va="top", fontsize=7, linespacing=1.0)
        when = f"{target.age * 1000:.0f} Myr" if target.age < 1 else f"{target.age:g} Gyr"
        ax.set_title(f"{target.name}, {when}", fontsize=8)
        ax.set(xlim=(0.2, 6.6), ylim=YLIM, xticks=(1, 2, 3, 4))
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(axis="x", top=False)
        top = ax.secondary_xaxis("top", functions=(lambda q, d=star.distance: q * d, lambda q, d=star.distance: q / d))
        step = next(s for s in (1, 2, 5, 10, 20, 50) if 4 * star.distance / s <= 5.5)
        top.set_xticks(np.arange(step, 4.1 * star.distance, step))
        top.tick_params(labelsize=7)
        if i < 3:
            top.set_xlabel("Projected Separation (AU)", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Separation (Arcsec)")
    for ax in axes[:, 0]:
        ax.set_ylabel("N′ Contrast")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=7)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv):
    """Compute the limits of all stars, and write the figure and the tables.

    Parameters
    ----------
    argv : list of str
        The arguments after the program's name.

    Returns
    -------
    status : int
        0.
    """
    tables, klip, out = argv
    p = lambda name: os.path.join(tables, name)
    read = lambda f: list(csv.DictReader(open(f, newline="")))
    surface, evolution = ml.bobcat(p("evolution_and_photometery.tar.gz"), ml.band_weights(p("n-band_thruput.txt")))
    guide = np.array([[float(r[k]) for k in ("age", "mass", "temperature", "gravity")] for r in read(p("atmo2020.csv"))]) * [1, ml.MSUN_MJUP, 1, 1]
    track = lambda age: ml.extend(ml.at_age(evolution, age), ml.at_age(guide, age))
    merak = ml.STARS["merak"].flux
    panels, stars, companions = [], [], []
    for t in TARGETS:
        body = black_body(t.theta, t.teff)
        flux = t.flux or BLACK_BODY * body
        star = ml.Star(t.name, t.distance, flux, t.teff, t.theta, (t.age,), (t.age,), MASSES, {}, YLIM, 0.0, ())
        curve = [(float(q["sep_arcsec"]), merak / flux * float(q["contrast_5sigma"])) for q in read(klip)]
        rows = choose(star, track(t.age), surface, curve)
        panels.append((t, star, curve, rows, surface))
        row = {"star": t.name, "distance_pc": t.distance, "teff_k": t.teff, "theta_mas": t.theta, "flux_jy": flux,
               "flux_source": "published" if t.flux else "black body", "flux_over_black_body": flux / body, "age_gyr": t.age,
               "age_low_gyr": t.ages[0], "age_high_gyr": t.ages[1], "teq_k_at_2as": float(ml.equilibrium(star, ml.SEP_TIME)),
               "deepest_sep_au": min(curve, key=lambda q: q[1])[0] * t.distance, "deepest_contrast": min(c for _, c in curve)}
        for name, hours in (("now", ml.EXPOSURE), ("100hr", ml.MAX_HOURS)):
            for when, age in (("", t.age), ("_young", t.ages[0]), ("_old", t.ages[1])):
                row[f"mass_{name}{when}"] = reached(star, track(age), surface, curve, hours)
        stars.append(row)
        c = ml.contrast(star, rows, surface, ml.SEP_TIME)
        for q, x, h in zip(rows, c, ml.exposure(curve, c)):
            companions.append({"star": t.name, "age_gyr": t.age, "mass_mjup": q[0], "tint_k": q[1], "radius_rjup": ml.radius(q[0], q[2]) / ml.R_JUP,
                               "teff_k_at_2as": (q[1] ** 4 + row["teq_k_at_2as"] ** 4) ** 0.25, "contrast_at_2as": x, "flux_mjy_at_2as": x * flux * 1000, "exposure_hr": h})
    for name, rows in (("stars", stars), ("companions", companions)):
        with open(os.path.join(out, f"mass_survey_{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows({k: v if isinstance(v, str) else f"{v:.4g}" for k, v in r.items()} for r in rows)
    draw(os.path.join(out, "fig_mass_survey.png"), panels)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
