"""Parallactic angle of each coadd.

From the headers: LBT_PARA is the angle at DATE-OBS and LBT_PAE at DATE-END (gamma v0.5.6 and
later); a coadd's angle is their linear interpolation at its mid-time, across the ±180 degree
wrap, or LBT_PARA alone when LBT_PAE is missing. Computed: reduce_nomic's
``combine.parallactic_angles`` at the coadd's mid-time, from ``ra_hours`` and ``dec_deg`` and the
LBT's latitude and longitude (reduce_nomic's ``lat`` and ``lng`` settings).

With ``pa_precess``, both kinds get the same correction (``precession``): LBT_PARA and reduce_nomic's formula combine the
target's J2000 coordinates with the sidereal time of the date, which is off by up to about a degree and changes along a sequence.
Agreement of the two is therefore no proof that either is right; ``altaz_angle`` is a check that does not share the error.
``assign`` stops when header angles would go uncorrected for want of coordinates, and when they do not have the error that the
correction takes off.

``pa_source``: "auto" uses the headers where valid and computes the rest; "header" leaves
coadds without a valid header angle at NaN; "compute" computes every coadd.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np

from reduce_nomic.combine import parallactic_angles

from .inventory import parse_time


def header_angle(row: Dict) -> Optional[float]:
    """Interpolate the header angles to a coadd's mid-time.

    Parameters
    ----------
    row : dict
        Coadd row (``coadd.plan``) with ``pa``, ``pae``, ``date_obs``, ``date_end``, ``t_mid``.

    Returns
    -------
    pa : float or None
        Degrees in (-180, 180]; None when LBT_PARA is not valid.
    """
    if row["pa"] is None:
        return None
    if row["pae"] is None:
        return float(row["pa"])
    t0, t1, tm = parse_time(row["date_obs"]), parse_time(row["date_end"]), parse_time(row["t_mid"])
    if t0 is None or t1 is None or tm is None or t1 <= t0:
        return float(row["pa"])
    f = (tm - t0).total_seconds() / (t1 - t0).total_seconds()
    d = (row["pae"] - row["pa"] + 180.0) % 360.0 - 180.0
    a = row["pa"] + f * d
    return float((a + 180.0) % 360.0 - 180.0) if a <= -180.0 or a > 180.0 else float(a)


def computed_angles(times_iso: Sequence[str], ra_hours: float, dec_deg: float, lat: float, lng: float) -> List[float]:
    """Parallactic angles at given UTC times, by reduce_nomic's formula.

    Parameters
    ----------
    times_iso : sequence of str
        UTC times, ISO 8601.
    ra_hours, dec_deg : float
        Target RA (hours) and Dec (degrees).
    lat, lng : float
        Observatory latitude and longitude (east positive), degrees.

    Returns
    -------
    pa : list of float
        Degrees, ``atan2(sin HA, cos(dec) tan(lat) - sin(dec) cos HA)`` with HA from the local
        mean sidereal time (``reduce_nomic.combine.parallactic_angles``).

    Notes
    -----
    When astropy's IERS table does not reach the dates (no recent download), the times are
    taken with UT1 = UTC (``iers_degraded_accuracy`` "ignore", or "silent" or "warn" in older
    astropy); ``UT1_SOURCE`` then reads
    "assumed UT1 = UTC". |UT1 - UTC| < 0.9 s, so the hour angle is off by under 0.004 deg and
    the angle by about as much times dPA/dHA (under 0.01 deg away from transit at small zenith
    distance). ``check_angles.py`` compares computed angles with LBT_PARA.
    """
    global UT1_SOURCE
    states = []
    for s in times_iso:
        t = parse_time(s)
        states.append(SimpleNamespace(date=t.strftime("%Y-%m-%d"), time_end=t.strftime("%H:%M:%S.%f")))
    from astropy.utils import iers
    try:
        out = parallactic_angles(states, float(ra_hours), float(dec_deg), lat, lng)
        UT1_SOURCE = "IERS"
    except iers.IERSRangeError:
        out = None
        for mode in ("ignore", "silent", "warn"):          # the accepted names differ between astropy versions
            try:
                with iers.conf.set_temp("iers_degraded_accuracy", mode):
                    out = parallactic_angles(states, float(ra_hours), float(dec_deg), lat, lng)
                break
            except TypeError:
                continue
        if out is None:
            raise
        UT1_SOURCE = "assumed UT1 = UTC (IERS table does not reach these dates)"
    return out


def altaz_angle(alt: float, az: float, lat: float) -> float:
    """Parallactic angle from the telescope's altitude and azimuth.

    Parameters
    ----------
    alt, az : float
        Altitude, and azimuth east of north, degrees (LBT_ALT, LBT_AZ).
    lat : float
        Observatory latitude, degrees.

    Returns
    -------
    pa : float
        Degrees in (-180, 180], counted from the pole of the date; add ``north_turn`` for the J2000 north. Refraction and
        the pointing model enter it, by about 0.1 degree.
    """
    p, a, z = np.radians([lat, alt, az])
    return float(np.degrees(np.arctan2(-np.sin(z) * np.cos(p), np.sin(p) * np.cos(a) - np.cos(p) * np.sin(a) * np.cos(z))))


def north_turn(time_iso: str, ra_hours: float, dec_deg: float) -> float:
    """Position angle of the pole of the date at a target.

    Parameters
    ----------
    time_iso : str
        UTC time, ISO 8601.
    ra_hours, dec_deg : float
        Target RA (hours) and Dec (degrees), J2000.

    Returns
    -------
    turn : float
        Degrees, east of the J2000 north.
    """
    import astropy.units as u
    from astropy.coordinates import FK5, SkyCoord
    from astropy.time import Time
    star = SkyCoord(ra_hours * 15.0 * u.deg, dec_deg * u.deg, frame=FK5(equinox="J2000"))
    pole = SkyCoord(0 * u.deg, 90 * u.deg, frame=FK5(equinox=Time(parse_time(time_iso)))).transform_to(FK5(equinox="J2000"))
    return float(star.position_angle(pole).wrap_at(180 * u.deg).deg)


def precession(times_iso: Sequence[str], ra_hours: float, dec_deg: float, lat: float, lng: float) -> np.ndarray:
    """What to add to angles made from J2000 coordinates taken as those of the date.

    Parameters
    ----------
    times_iso : sequence of str
        UTC times, ISO 8601.
    ra_hours, dec_deg : float
        Target RA (hours) and Dec (degrees), J2000.
    lat, lng : float
        Observatory latitude and longitude (east positive), degrees.

    Returns
    -------
    d : ndarray, shape (n,)
        Degrees: the angle with the target precessed to the date, turned to the J2000 north, minus the angle from
        ``computed_angles`` with the J2000 coordinates. Nutation and aberration (under 0.02 degree) are left out.
    """
    import astropy.units as u
    from astropy.coordinates import FK5, SkyCoord
    from astropy.time import Time
    mid = times_iso[len(times_iso) // 2]
    eq = Time(parse_time(mid))
    star = SkyCoord(ra_hours * 15.0 * u.deg, dec_deg * u.deg, frame=FK5(equinox="J2000"))
    now = star.transform_to(FK5(equinox=eq))
    turn = north_turn(mid, ra_hours, dec_deg)
    new = np.array(computed_angles(times_iso, now.ra.hour, now.dec.deg, lat, lng)) + turn
    return (new - np.array(computed_angles(times_iso, ra_hours, dec_deg, lat, lng)) + 180.0) % 360.0 - 180.0


UT1_SOURCE = "not computed"
HEADER_TOL = 0.05
"""float : largest median difference of header angles from the J2000 formula with which they are corrected, degrees."""


def assign(rows: List[Dict], st: Dict) -> Dict:
    """Give every coadd its angle.

    Parameters
    ----------
    rows : list of dict
        Coadd rows; each gets ``angle`` (degrees, NaN when none), ``angle_src`` ('header',
        'computed' or 'none'), and ``angle_computed`` when coordinates are known.
    st : dict
        Settings ``pa_source``, ``pa_precess``, ``ra_hours``, ``dec_deg``, ``lat``, ``lng``.

    Raises
    ------
    ValueError
        With ``pa_precess``, when header angles would be used and the target's coordinates are not set.
    RuntimeError
        With ``pa_precess``, when header angles would be used and differ from the J2000 formula by a median of more than
        ``HEADER_TOL``: LBT_PARA has been repaired, or the coordinates are wrong.

    Returns
    -------
    check : dict
        ``n_header``, ``n_computed``, ``n_none`` and, where both a header and a computed angle
        exist, ``header_minus_computed`` (median, max |difference|, n), the check of the
        computed angles against LBT_PARA/LBT_PAE, both before the correction for precession; and
        ``precession_deg``, the smallest and largest correction.
    """
    have_coords = st["ra_hours"] is not None and st["dec_deg"] is not None
    comp = computed_angles([r["t_mid"] for r in rows], st["ra_hours"], st["dec_deg"], st["lat"], st["lng"]) \
        if have_coords else [None] * len(rows)
    fix = precession([r["t_mid"] for r in rows], st["ra_hours"], st["dec_deg"], st["lat"], st["lng"]) \
        if have_coords and st.get("pa_precess") and rows else np.zeros(len(rows))
    use_header = st["pa_source"] != "compute" and any(header_angle(r) is not None for r in rows)
    if st.get("pa_precess") and use_header and not have_coords:
        raise ValueError("pa_precess: LBT_PARA cannot be corrected without the target's J2000 coordinates; set ra_hours and "
                         "dec_deg in the dataset file (or pa_precess to false to use LBT_PARA as it is)")
    wrap = lambda v: v if v is None else float((v + 180.0) % 360.0 - 180.0)
    if st.get("pa_precess") and use_header:
        off = np.array([[wrap(header_angle(r) - c), wrap(header_angle(r) - c - dp)] for r, c, dp in zip(rows, comp, fix)
                        if header_angle(r) is not None])
        raw, done = np.median(np.abs(off), axis=0)
        if raw > HEADER_TOL:
            raise RuntimeError(f"pa_precess: LBT_PARA differs from the J2000 formula by a median of {raw:.3f} deg, and from the "
                               f"angle with precession by {done:.3f} deg. " +
                               ("LBT_PARA seems to include precession now" if done < min(raw, 0.2) else "Check ra_hours and dec_deg") +
                               '; pa_source "compute" does not use it')
    diffs = []
    for r, c, dp in zip(rows, comp, fix):
        h = header_angle(r)
        r["angle_computed"] = c
        if c is not None and h is not None:
            diffs.append((h - c + 180.0) % 360.0 - 180.0)
        if st["pa_source"] == "compute":
            r["angle"], r["angle_src"] = (c, "computed") if c is not None else (float("nan"), "none")
        elif h is not None:
            r["angle"], r["angle_src"] = h, "header"
        elif st["pa_source"] == "auto" and c is not None:
            r["angle"], r["angle_src"] = c, "computed"
        else:
            r["angle"], r["angle_src"] = float("nan"), "none"
        r["angle"], r["angle_computed"] = wrap(r["angle"] + dp), wrap(None if c is None else c + dp)
    from collections import Counter
    cnt = Counter(r["angle_src"] for r in rows)
    out = {"n_header": cnt.get("header", 0), "n_computed": cnt.get("computed", 0), "n_none": cnt.get("none", 0)}
    if have_coords:
        out["ut1"] = UT1_SOURCE
        out["precession_deg"] = [float(fix.min()), float(fix.max())] if len(fix) else []
    if diffs:
        d = np.array(diffs)
        out["header_minus_computed"] = {"median": float(np.median(d)), "max_abs": float(np.max(np.abs(d))), "n": int(d.size)}
    return out
