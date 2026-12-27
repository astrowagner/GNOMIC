#!/usr/bin/env python3
"""Check the precession correction, the bins at pauses, the shared backgrounds and the fast background median.

Usage
-----
    python3 check_precession_bins.py

Prints ``ALL OK``; an assertion fails otherwise.
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the checks."""
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers
    from gnomic_reduce import angles, background, products
    warnings.simplefilter("ignore")
    iers.conf.auto_download = False
    iers.conf.iers_degraded_accuracy = "ignore"
    lat, lng = 32.7014, -109.889
    for ra, dec, start in ((7.655033194, 5.224987556, "2026-12-19T07:31:27"), (11.030687978, 56.382426083, "2026-12-25T11:55:12")):
        t = Time(start) + np.linspace(0, 290, 9) * u.min
        z = SkyCoord(alt=np.full(9, 90 - 1e-6) * u.deg, az=np.zeros(9) * u.deg,
                     frame=AltAz(obstime=t, location=EarthLocation(lat=lat * u.deg, lon=lng * u.deg))).transform_to("icrs")
        true = SkyCoord(ra * 15 * u.deg, dec * u.deg).position_angle(SkyCoord(z.ra, z.dec)).deg
        rows = [dict(t_mid=x, pa=None) for x in t.isot]
        st = dict(ra_hours=ra, dec_deg=dec, lat=lat, lng=lng, pa_source="auto", pa_precess=True)
        out = angles.assign(rows, st)
        d = np.array([(r["angle"] - v + 180) % 360 - 180 for r, v in zip(rows, true)])
        assert np.abs(d).max() < 0.03, d
        assert "precession_deg" in out
        print(f"ok  angles within {np.abs(d).max():.3f} deg of astropy's zenith (correction {out['precession_deg'][0]:.2f} to {out['precession_deg'][1]:.2f})")

    # header angles: LBT_PARA as it is (J2000 formula), without coordinates, and repaired
    ra, dec = 11.030687978, 56.382426083
    iso = [f"2026-12-25T12:{m:02d}:00" for m in range(0, 60, 5)]
    raw = angles.computed_angles(iso, ra, dec, lat, lng)
    fix = angles.precession(iso, ra, dec, lat, lng)
    st = dict(ra_hours=ra, dec_deg=dec, lat=lat, lng=lng, pa_source="auto", pa_precess=True)
    head = lambda pa: [dict(t_mid=x, pa=float(p), pae=None) for x, p in zip(iso, pa)]
    rows = head(raw)
    angles.assign(rows, st)
    assert np.allclose([(r["angle"] - p - d + 180) % 360 - 180 for r, p, d in zip(rows, raw, fix)], 0, atol=1e-9)
    for pa, s, err in ((raw, dict(st, ra_hours=None), ValueError), (np.array(raw) + fix, st, RuntimeError), (np.array(raw) + 3, st, RuntimeError)):
        try:
            angles.assign(head(pa), s)
        except err as exc:
            assert ("seems to include" in str(exc)) == (abs(pa[0] - raw[0]) < 2 and err is RuntimeError), exc
        else:
            raise AssertionError(err)
    angles.assign(head(np.array(raw) + fix), dict(st, pa_source="compute"))
    angles.assign(head(raw), dict(st, ra_hours=None, pa_precess=False))
    # altitude and azimuth: the pole's direction for a star of the date
    now = SkyCoord(ra * 15 * u.deg, dec * u.deg).transform_to(AltAz(obstime=Time(iso), location=EarthLocation(lat=lat * u.deg, lon=lng * u.deg)))
    aa = np.array([angles.altaz_angle(a, z, lat) for a, z in zip(now.alt.deg, now.az.deg)]) + angles.north_turn(iso[6], ra, dec)
    d = (np.array(raw) + fix - aa + 180) % 360 - 180
    assert np.abs(d).max() < 0.03, d
    print(f"ok  header angles are corrected once, or the run stops; altitude and azimuth agree within {np.abs(d).max():.3f} deg")

    tt = np.concatenate([np.arange(25) * 6.0, 600 + np.arange(4) * 6.0, 900 + np.arange(30) * 6.0])
    g = products.bin_groups(tt, 10, 45.0)
    assert np.array_equal(np.concatenate(g), np.arange(59)) and max(np.ptp(tt[q]) for q in g) < 130 and [len(q) for q in g] == [13, 12, 4, 10, 10, 10], g
    from reduce_nomic import binning
    cube = np.random.default_rng(1).normal(size=(59, 8, 8)).astype(np.float32)
    keep = np.setdiff1d(np.arange(59), [3, 40])
    with products.bins_without_gaps(tt, 45.0):
        b, a, e = binning.prebin(cube, tt[keep] / 100, np.ones(57), dict(prebin=10, prebin_type="median"), index=keep)
    gg = products.bin_groups(tt[keep], 10, 45.0)
    assert len(b) == len(gg) and e.sum() == 57
    for q, x, ang in zip(gg, b, a):
        assert np.allclose(x, np.median(cube[keep[q]], axis=0), atol=1e-6) and abs(ang - (tt[keep[q]] / 100).mean()) < 1e-6
    holes = cube.copy()
    holes[:6, 2, 3] = np.nan
    holes[0, 5, 5] = np.nan
    with products.bins_without_gaps(tt, 45.0, 0.8):
        b2, _, _ = binning.prebin(holes, tt[keep] / 100, np.ones(57), dict(prebin=10, prebin_type="median"), index=keep)
    assert np.isnan(b2[0, 2, 3]) and np.isfinite(b2[0, 5, 5]) and np.isnan(b2).sum() == 1
    print("ok  bins do not bridge pauses, and hold the medians, angles and exposures of their own coadds")

    rng = np.random.default_rng(2)
    stack = rng.normal(6000, 30, (31, 120, 150)).astype(np.float32)
    stack[4, 10:12] = np.nan
    stars = [[(40.0 + 60 * (j % 2), 60.0 + j / 7, 1.0)] for j in range(31)]
    for js in (list(range(31)), list(range(0, 30)), [2, 5], [7]):
        ref = np.array(stack[js])
        for q, j in enumerate(js):
            ref[q][background.disk_mask((120, 150), [stars[j][0][:2]], 15.0)] = np.nan
        assert np.array_equal(background.median_background(js, stars, 15.0, stack), np.nanmedian(ref, axis=0), equal_nan=True)
    print("ok  fast background median equals numpy's nanmedian exactly")

    bgs = [[[100 + i]] if i != 5 else [[]] for i in range(31)]
    st2 = [[(40.0 if i < 16 else 100.0, 60.0)] for i in range(31)]
    background.share_backgrounds(bgs, 0, np.arange(31) * 1.2, st2, 12.0)
    assert bgs[5] == [[]] and len({q[0][0] for q in bgs if q[0]}) == 4 and not {bgs[i][0][0] for i in range(16) if i != 5} & {bgs[i][0][0] for i in range(16, 31)}
    print("ALL OK")


if __name__ == "__main__":
    main()
