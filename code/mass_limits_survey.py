#!/usr/bin/env python3
"""Draw GNOMIC's N' limits from Merak, kept in mJy, beside companions of 15 nearby stars, one panel for each star.

Usage
-----
    python3 mass_limits_survey.py TABLES CONTRAST_KLIP_CSV OUT

``TABLES`` and ``CONTRAST_KLIP_CSV`` are those of ``mass_limits.py``, which has the method. Writes to ``OUT``:

- ``fig_mass_survey.png``: the panels.
- ``mass_survey_stars.csv``: the values adopted for each star, and the lightest companions reached in EXPOSURE ("now") and in MAX_HOURS
  hours: masses at the age adopted and at the ends of the range of ages, and radii, temperatures and separations at the age adopted.
- ``mass_survey_companions.csv``: the companions drawn, with radii, temperatures, contrasts and exposure times at the best separation.

Notes
-----
The stars' N' fluxes set the contrast axis only. Masses and exposure times follow from the limits in mJy and do not depend on them.

A companion has Teff^4 = Tint^4 + Teq^4, with the internal heat of its mass and age and the star's light at the projected separation, for a
Bond albedo of 0.3. The internal heat comes out as in the cloudless, isolated atmospheres of Sonora Bobcat, which emit 0.25 to 0.5 of a
black body in N' below 500 K. The star's heat comes out as a black body, as in the models of NEAR (Wagner et al. 2021), because light
absorbed from above flattens the temperature gradient that makes the deep absorption. So a self-luminous companion follows Bobcat, and the
flux of a planet that the star heats depends on its radius and Teq alone.

Below the lightest mass of the tables, radius and internal heat follow Saturn and Neptune (``LIGHT``), joined by straight lines in log mass.
Their internal heat changes with age like that of the lightest mass in the tables.

Exposure times and the masses reached are those at the best separation, 1 arcsec or more from the star: 1.85 arcsec for a self-luminous
companion, closer for one heated by the star.
"""
import csv
import os
import sys
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mass_limits as ml  # noqa: E402

BLACK_BODY = 0.89
"""float : N' flux over that of a black body of the star's diameter and Teff at 11.1 um: the median of the nine stars below whose published
flux is used. Applied to stars without a published flux, and to Altair, whose 21.6 Jy (Ertel et al. 2020) is only 0.67 of its black body."""
MASSES = (80, 30, 13, 5, 1, 0.3, 3, 60, 7, 2, 20)
"""tuple of float : masses that may be drawn, Jupiter masses, in order of preference after the lightest one."""
LIGHT = ((0.0540, 0.346, 52.7), (0.2994, 0.843, 78.0))
"""tuple of tuple of float : mass (Jupiter masses), radius (Jupiter radii) and Tint (K) of Neptune and Saturn today."""
SUN_AGE = 4.57
"""float : age of the planets in LIGHT, Gyr."""
INNER = 1.0
"""float : closest separation (arcsec) at which exposure times and masses reached are taken."""
SNR = 3.0
"""float : S/N of the limits, exposure times and masses. The limits are the contrast at an S/N of 5 in ``contrast_klip.csv`` (corrected for
lost companion light, without the factor for the small number of apertures) times SNR / 5."""
NEAR = {
    "α Cen A": ((0.3, 2.2e-4), (0.4, 1.11e-4), (0.5, 9.1e-5), (0.6, 3.6e-5), (0.8, 1.10e-5), (1.0, 3.9e-6), (1.25, 2.6e-6), (1.5, 3.1e-6)),
    "α Cen B": ((0.3, 3.3e-4), (0.4, 2.46e-4), (0.5, 1.76e-4), (0.6, 8.9e-5), (0.8, 1.81e-5), (1.0, 7.4e-6), (1.25, 8.6e-6), (1.5, 6.2e-6)),
}
"""dict of str to tuple : separation (arcsec) and contrast at an S/N of 3 that NEAR reached in 77 hr on the VLT, from injected planets.
Traced from Figure 4 of Wagner et al. 2021, Nature Communications 12, 922 (CC BY 4.0), good to about 3%."""
YLIM = (1e-7, 2e-1)
"""tuple of float : contrast range of all panels."""
GAP = 0.43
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


class Planets:
    """N' flux of companions heated from inside and by a star.

    Parameters
    ----------
    surface : callable
        Bobcat's surface flux (:func:`mass_limits.bobcat`).
    average : callable
        From :func:`mass_limits.band_weights`.
    """

    def __init__(self, surface, average):
        self.surface = surface
        nodes = np.array(list(ml.NODES.values()))
        self.logt = np.linspace(np.log10(20), np.log10(4000), 800)
        planck = [np.pi * 3.97289e-25 / (nodes * 1e-6) ** 3 / np.expm1(14387.77 / nodes / 10 ** t) * 1e29 for t in self.logt]
        self.logb = np.log10(average(np.log10(np.array(planck) + 1e-300)))

    def black(self, t):
        """Return the log10 N' surface flux (pi B, mJy) of a black body of temperature `t` (K)."""
        return np.interp(np.log10(t), self.logt, self.logb)

    def temperature(self, star, rows, sep):
        """Return Teff (K), shape (m,), of companions `rows` (mass, Tint, log g) at the separation `sep` (arcsec)."""
        return (rows[:, 1] ** 4 + ml.equilibrium(star, sep) ** 4) ** 0.25

    def contrast(self, star, rows, sep):
        """Return the N' contrast of companions.

        Parameters
        ----------
        star : mass_limits.Star
            The star.
        rows : ndarray, shape (m, 3)
            Mass (Jupiter masses), Tint (K) and log g.
        sep : float
            Separation, arcsec.

        Returns
        -------
        c : ndarray, shape (m,)
            Contrast.
        """
        teff = self.temperature(star, rows, sep)
        share = (ml.equilibrium(star, sep) / teff) ** 4                                     # of the heat that is the star's
        inside = 10 ** (self.surface(np.log10(rows[:, 1]), np.maximum(rows[:, 2], 3.0)) - self.black(rows[:, 1]))
        flux = 10 ** self.black(teff) * (inside * (1 - share) + share)
        return flux * (ml.radius(rows[:, 0], rows[:, 2]) / (star.distance * 3.0857e16)) ** 2 / (star.flux * 1000)


def add_light(track, today):
    """Continue a track to lighter planets.

    Parameters
    ----------
    track : ndarray, shape (m, 3)
        Mass (Jupiter masses), Tint (K) and log g at one age.
    today : ndarray, shape (k, 3)
        The same model's track at SUN_AGE.

    Returns
    -------
    longer : ndarray, shape (n, 3)
        The track from Neptune's mass up.
    """
    now = np.interp(track[0, 0], today[:, 0], today[:, 1])                                  # the lightest mass, at the Sun's age
    m, r, t = np.array(LIGHT).T
    m, r, t = np.r_[m, track[0, 0]], np.r_[r, ml.radius(track[0, 0], track[0, 2]) / ml.R_JUP], np.r_[t * track[0, 1] / now, track[0, 1]]
    x = np.geomspace(m[0], m[-1], 60)[:-1]
    fit = lambda y: 10 ** np.interp(np.log10(x), np.log10(m), np.log10(y))
    return np.r_[np.c_[x, fit(t), np.log10(100 * 1.26687e17 * x / (fit(r) * ml.R_JUP) ** 2)], track]


def best(star, rows, planets, curve):
    """Return the shortest exposure times of companions, and where.

    Parameters
    ----------
    star : mass_limits.Star
        The star.
    rows : ndarray, shape (m, 3)
        Mass, Tint and log g.
    planets : Planets
        Flux model.
    curve : ndarray, shape (k, 2)
        Separation (arcsec) and contrast at an S/N of SNR reached in EXPOSURE hours.

    Returns
    -------
    hours, sep : ndarray, shape (m,)
        Exposure time for an S/N of SNR (hr) and the separation (arcsec, INNER or more) at which it is shortest.
    """
    x = np.r_[INNER, curve[curve[:, 0] > INNER, 0]]
    level = 10 ** np.interp(x, curve[:, 0], np.log10(curve[:, 1]))
    t = np.array([ml.EXPOSURE * (c / planets.contrast(star, rows, q)) ** 2 for q, c in zip(x, level)])
    k = t.argmin(axis=0)
    return t[k, np.arange(len(rows))], x[k]


def reached(star, track, planets, curve, hours):
    """Return the lightest companion that an exposure time reaches.

    Parameters
    ----------
    star : mass_limits.Star
        The star.
    track : ndarray, shape (m, 3)
        From :func:`add_light`.
    planets : Planets
        Flux model.
    curve : ndarray, shape (k, 2)
        Separation (arcsec) and contrast at an S/N of SNR reached in EXPOSURE hours.
    hours : float
        Exposure time, hr.

    Returns
    -------
    row : ndarray, shape (3,)
        Mass, Tint and log g: above this mass every companion takes less time. NaN if the heaviest takes more.
    """
    t = np.log(best(star, track, planets, curve)[0] / hours)
    if t[-1] > 0:
        return np.full(3, np.nan)
    over = np.where(t > 0)[0]
    if not over.size:
        return track[0]
    i = over[-1]
    at = lambda m: ml.at_masses(track, [m])
    return at(brentq(lambda m: np.log(best(star, at(m), planets, curve)[0][0] / hours), track[i, 0], track[i + 1, 0]))[0]


def choose(star, track, planets, curve):
    """Choose the companions to draw for a star.

    Parameters
    ----------
    star : mass_limits.Star
        The star.
    track : ndarray, shape (m, 3)
        From :func:`add_light`, at the star's age.
    planets : Planets
        Flux model.
    curve : ndarray, shape (k, 2)
        Separation (arcsec) and contrast at an S/N of SNR reached in EXPOSURE hours.

    Returns
    -------
    rows : ndarray, shape (k, 3)
        Mass, Tint and log g: the lightest companion that MAX_HOURS reaches, then those of MASSES that stand apart from it, seven at most.
    """
    picked = [reached(star, track, planets, curve, ml.MAX_HOURS)]
    level = lambda q: np.log10(planets.contrast(star, q[None], 1.5)[0])
    for m in MASSES:
        q = ml.at_masses(track, [m])[0]
        if len(picked) < 7 and m > picked[0][0] * 1.15 and all(abs(level(q) - level(p)) > 0.25 for p in picked):
            picked.append(q)
    return np.array(sorted(picked, key=lambda q: q[0]))


def draw(path, panels, planets):
    """Draw the panels.

    Parameters
    ----------
    path : str
        PNG file to write.
    panels : list of tuple
        For each star its Target, mass_limits.Star, curve and companions (:func:`choose`).
    planets : Planets
        Flux model.
    """
    plt = ml.style()
    sep = np.linspace(0.3, 3.95, 60)
    fig, axes = plt.subplots(5, 3, figsize=(7.2, 10.0), layout="constrained", sharex=True, sharey=True)
    shade = lambda m: plt.get_cmap("viridis")(0.85 * np.clip(np.log10(m / 0.1) / np.log10(800), 0, 1))
    places = (5.35, 6.5, 7.75, 9.05)
    for i, (ax, (target, star, curve, rows)) in enumerate(zip(axes.flat, panels)):
        x, c = curve.T
        ax.semilogy(x, c, "-", color="#d95f02", lw=1.6, label=f"GNOMIC Limit From Merak, Same mJy, S/N = {SNR:g}")
        ax.semilogy(x, c * np.sqrt(ml.EXPOSURE / ml.MAX_HOURS), "--", color="#d95f02", lw=1.2, label=f"Scaled to {ml.MAX_HOURS:.0f} hr")
        if target.name in NEAR:
            ax.semilogy(*np.array(NEAR[target.name]).T, "-", color="black", lw=1.4, zorder=4, label="NEAR (VLT), 77 hr, S/N = 3")
        both = np.array([planets.contrast(star, rows, q) for q in sep])
        hours, where = best(star, rows, planets, curve)
        floor = np.log10(YLIM[0]) + 0.25
        y = ml.spread(np.maximum(np.log10(both[-1]), floor) + 1e-3 * np.arange(len(rows)), GAP)
        for k in range(len(y)):
            y[k] = max(y[k], floor + k * GAP, y[k - 1] + GAP if k else floor)
        for k, row in enumerate(rows):
            m, col = row[0], shade(row[0])
            ax.semilogy(sep, both[:, k], color=col, lw=1.1, label="Companions" if k == len(rows) - 1 else None)
            dark = tuple(0.8 * q for q in col[:3])
            teff = planets.temperature(star, row[None], where[k])[0]
            cells = (f"{m:.2f}" if m < 0.995 else f"{round(m, 1):g}", f"{ml.radius(m, row[2]) / ml.R_JUP:.1f}", f"{teff:.0f}", ml.duration(hours[k]))
            for q, t in zip(places, cells):
                ax.text(q, 10 ** y[k], t, color=dark, ha="right", va="center", fontsize=6.5)
        for q, t in zip(places, ("$M$\n($M_{\\rm J}$)", "$R$\n($R_{\\rm J}$)", "$T_{\\rm eff}$\n(K)", "$t_{\\rm exp}$\n(hr)")):
            ax.text(q, 1.4e-1, t, ha="right", va="top", fontsize=6.5, linespacing=1.0)
        when = f"{target.age * 1000:.0f} Myr" if target.age < 1 else f"{target.age:g} Gyr"
        ax.set_title(f"{target.name}, {when}", fontsize=8)
        ax.set(xlim=(0.2, 9.2), ylim=YLIM, xticks=(1, 2, 3, 4))
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(axis="x", top=False)
        top = ax.secondary_xaxis("top", functions=(lambda q, d=star.distance: q * d, lambda q, d=star.distance: q / d))
        step = next(s for s in (1, 2, 3, 5, 10, 15, 25) if 4 * star.distance / s <= 4.5)
        top.set_xticks(np.arange(step, 4.1 * star.distance, step))
        top.tick_params(labelsize=7)
        if i < 3:
            top.set_xlabel("Projected Separation (AU)", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Separation (Arcsec)")
    for ax in axes[:, 0]:
        ax.set_ylabel("N′ Contrast")
    handles = {t: h for ax in axes.flat for h, t in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=2, fontsize=7)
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
    average = ml.band_weights(p("n-band_thruput.txt"))
    surface, evolution = ml.bobcat(p("evolution_and_photometery.tar.gz"), average)
    planets, today = Planets(surface, average), ml.at_age(evolution, SUN_AGE)
    guide = np.array([[float(r[k]) for k in ("age", "mass", "temperature", "gravity")] for r in read(p("atmo2020.csv"))]) * [1, ml.MSUN_MJUP, 1, 1]
    track = lambda age: add_light(ml.extend(ml.at_age(evolution, age), ml.at_age(guide, age)), today)
    merak = ml.STARS["merak"].flux
    panels, stars, companions = [], [], []
    for t in TARGETS:
        body = black_body(t.theta, t.teff)
        flux = t.flux or BLACK_BODY * body
        star = ml.Star(t.name, t.distance, flux, t.teff, t.theta, (t.age,), (t.age,), MASSES, {}, YLIM, 0.0, ())
        curve = np.array([(float(q["sep_arcsec"]), merak / flux * SNR / 5 * float(q["contrast_snr5"])) for q in read(klip)])
        rows = choose(star, track(t.age), planets, curve)
        panels.append((t, star, curve, rows))
        row = {"star": t.name, "distance_pc": t.distance, "teff_k": t.teff, "theta_mas": t.theta, "flux_jy": flux,
               "flux_source": "published" if t.flux else "black body", "flux_over_black_body": flux / body, "age_gyr": t.age,
               "age_low_gyr": t.ages[0], "age_high_gyr": t.ages[1]}
        for name, hours in (("now", ml.EXPOSURE), ("100hr", ml.MAX_HOURS)):
            for when, age in (("", t.age), ("_young", t.ages[0]), ("_old", t.ages[1])):
                q = reached(star, track(age), planets, curve, hours)
                row[f"mass_mjup_{name}{when}"] = q[0]
                if not when:
                    x = best(star, q[None], planets, curve)[1][0]
                    row.update({f"radius_rjup_{name}": ml.radius(q[0], q[2]) / ml.R_JUP, f"sep_arcsec_{name}": x, f"sep_au_{name}": x * t.distance,
                                f"teq_k_{name}": float(ml.equilibrium(star, x)), f"teff_k_{name}": planets.temperature(star, q[None], x)[0]})
        stars.append(row)
        for q, h, x in zip(rows, *best(star, rows, planets, curve)):
            c = planets.contrast(star, q[None], x)[0]
            companions.append({"star": t.name, "age_gyr": t.age, "mass_mjup": q[0], "radius_rjup": ml.radius(q[0], q[2]) / ml.R_JUP, "tint_k": q[1],
                               "best_sep_arcsec": x, "best_sep_au": x * t.distance, "teq_k": float(ml.equilibrium(star, x)),
                               "teff_k": planets.temperature(star, q[None], x)[0], "contrast": c, "flux_mjy": c * flux * 1000, "exposure_hr": h})
    for name, rows in (("stars", stars), ("companions", companions)):
        with open(os.path.join(out, f"mass_survey_{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows({k: v if isinstance(v, str) else f"{v:.4g}" for k, v in r.items()} for r in rows)
    draw(os.path.join(out, "fig_mass_survey.png"), panels, planets)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
