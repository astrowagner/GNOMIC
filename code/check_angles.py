#!/usr/bin/env python3
"""Check parallactic angles against LBT_PARA and LBT_PAE, and against the telescope's altitude and azimuth.

For every file of a dataset (its JSON file in ``gnomic_reduce/config/datasets``), the angle is
computed at DATE-OBS and at DATE-END with reduce_nomic's formula (``gnomic_reduce.angles``),
from the file's own LBT_RA and LBT_DEC where present and else from the dataset's ``ra_hours``
and ``dec_deg``, and compared with LBT_PARA and LBT_PAE. The two agree because both take the J2000 coordinates as those of
the date; it does not show that they are right. So LBT_PARA, and the angle corrected for precession that the reduction uses,
are also compared with the angle from LBT_ALT and LBT_AZ at DATE-OBS, which needs neither coordinates nor time. Reads only
headers; writes one CSV.

Usage
-----
    python3 check_angles.py Castor_UT20261220 [--out angle_check_Castor_UT20261220.csv] [--workers 24]

Output
------
CSV (default ``<out root>/angle_check_<dataset>.csv``, never overwritten)
    One row per file: name, DATE-OBS, DATE-END, LBT_PARA, LBT_PAE, the coordinates used and
    their source, the computed angles and the differences (header minus computed, degrees,
    wrapped to (-180, 180]); the corrected angle at DATE-OBS, the angle from altitude and azimuth, both from the J2000
    north, and LBT_PARA and the corrected angle minus the latter. The medians and largest |differences| are printed; those
    from altitude and azimuth leave out files under 0.5 deg of the zenith.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnomic_reduce import angles, inventory  # noqa: E402
from gnomic_reduce.config import MAX_WORKERS, dataset_json_path, load_settings  # noqa: E402


def parse_ra_dec(ra, dec) -> Optional[Tuple[float, float]]:
    """Parse LBT_RA and LBT_DEC header values.

    Parameters
    ----------
    ra, dec : str or None
        Values as written: sexagesimal (RA in hours, '07:34:36.1'; Dec in degrees,
        '+31:53:18') or decimal (RA in hours when at most 24, else degrees; Dec in degrees).

    Returns
    -------
    coords : tuple of float or None
        (RA hours, Dec degrees), or None when either is missing or unparsable.
    """
    def sexa(v: str) -> float:
        """Sexagesimal text to a decimal number, sign kept."""
        s = v.strip()
        sign = -1.0 if s.startswith("-") else 1.0
        parts = [float(p) for p in s.lstrip("+-").replace(" ", ":").split(":") if p]
        return sign * sum(p / 60 ** k for k, p in enumerate(parts))
    try:
        if ra is None or dec is None:
            return None
        r = sexa(str(ra)) if ":" in str(ra) or " " in str(ra).strip() else float(ra)
        d = sexa(str(dec)) if ":" in str(dec) or " " in str(dec).strip() else float(dec)
        if ":" not in str(ra) and r > 24.0:
            r /= 15.0
        return r, d
    except (TypeError, ValueError):
        return None


def wrap(d: float) -> float:
    """Wrap an angle difference to (-180, 180].

    Parameters
    ----------
    d : float
        Degrees.

    Returns
    -------
    w : float
        Wrapped degrees.
    """
    return (d + 180.0) % 360.0 - 180.0


def main(argv: List[str]) -> int:
    """Run the check.

    Parameters
    ----------
    argv : list of str
        Arguments without the program name.

    Returns
    -------
    status : int
        0 on success, 2 when the output exists.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args(argv)
    st = load_settings(dataset_json_path(a.dataset), {"workers": a.workers})
    name = os.path.splitext(os.path.basename(a.dataset))[0]
    out = a.out or os.path.join(st["out_root"], f"angle_check_{name}.csv")
    if os.path.exists(out):
        print(f"{out} exists; nothing written", file=sys.stderr)
        return 2
    files = inventory.build(st)
    rows, diffs, alts = [], [], []
    for f in files:
        c = parse_ra_dec(f.ra_hdr, f.dec_hdr)
        src = "header" if c else "dataset"
        if c is None and st["ra_hours"] is not None:
            c = (float(st["ra_hours"]), float(st["dec_deg"]))
        if c is None:
            continue
        t = [f.date_obs, f.date_end or f.date_obs]
        comp = angles.computed_angles(t, c[0], c[1], st["lat"], st["lng"])
        d0 = wrap(f.pa - comp[0]) if f.pa is not None else None
        d1 = wrap(f.pae - comp[1]) if f.pae is not None else None
        diffs += [x for x in (d0, d1) if x is not None]
        aa = para_aa = fixed_aa = None
        fixed = wrap(comp[0] + float(angles.precession(t[:1], c[0], c[1], st["lat"], st["lng"])[0]))
        if f.alt is not None and f.az is not None:
            aa = wrap(angles.altaz_angle(f.alt, f.az, st["lat"]) + angles.north_turn(t[0], c[0], c[1]))
            para_aa = wrap(f.pa - aa) if f.pa is not None else None
            fixed_aa = wrap(fixed - aa)
            if para_aa is not None and f.alt < 89.5:
                alts.append((para_aa, fixed_aa))
        rows.append({"name": f.name, "date_obs": f.date_obs, "date_end": f.date_end, "lbt_para": f.pa,
                     "lbt_pae": f.pae, "ra_hours": c[0], "dec_deg": c[1], "coords_from": src,
                     "computed_obs": comp[0], "computed_end": comp[1], "diff_obs": d0, "diff_end": d1,
                     "corrected_obs": fixed, "altaz_obs": aa, "para_minus_altaz": para_aa, "corrected_minus_altaz": fixed_aa})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if diffs:
        d = np.array(diffs)
        print(f"{len(rows)} files, {d.size} header angles: header minus computed median {np.median(d):+.4f} deg, "
              f"max |{np.max(np.abs(d)):.4f}| deg")
    else:
        print(f"{len(rows)} files: no valid LBT_PARA or LBT_PAE to compare")
    if alts:
        d = np.array(alts)
        for name, k in (("LBT_PARA", 0), ("corrected for precession", 1)):
            print(f"{len(d)} files with altitude and azimuth: {name} minus their angle median {np.median(d[:, k]):+.3f} deg, "
                  f"from {d[:, k].min():+.3f} to {d[:, k].max():+.3f}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
