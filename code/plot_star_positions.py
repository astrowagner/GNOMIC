#!/usr/bin/env python3
"""Plot each aperture's star position against time for a reduction, by nod class.

Usage::

    python plot_star_positions.py REDUCTION_FOLDER [--tol 30] [--out FILE.png]

Reads ``work/state_coadd.json`` and ``work/state_stars.json`` (after ``--stop-after stars`` or
later). For each aperture (SX below, DX above) every coadd's image is classed as:

- **A** or **B**: within ``--tol`` px of that aperture's median position in the two largest
  nod positions of ``state_stars.json`` (the first is A, the larger-numbered B);
- **fixed**: a position repeated in 3 or more coadds to 1 px, with peak S/N under 250, and at
  no nod (a field feature, not the star);
- **off**: anything else (the star away from both nod positions).

Writes a 2 x 2 figure (detector X and Y against time, SX left, DX right) and prints the counts
per class and aperture. Read-only on the reduction; the figure goes to
``<REDUCTION_FOLDER>/inspect/star_positions_<UTC>.png`` unless ``--out`` is given.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import Counter

import numpy as np


def classify(P: np.ndarray, snr: np.ndarray, A: np.ndarray, B: np.ndarray, tol: float) -> np.ndarray:
    """Class every coadd's image per aperture.

    Parameters
    ----------
    P : ndarray, shape (n, 2, 2)
        Image positions (x, y) per coadd and aperture, NaN where missing; n is the number of
        coadds.
    snr : ndarray, shape (n, 2)
        Peak S/N of each image.
    A, B : ndarray, shape (2, 2)
        Each aperture's position at nod A and nod B, pixels.
    tol : float
        Largest distance from a nod position that still counts as at it, pixels.

    Returns
    -------
    cls : ndarray of str, shape (n, 2)
        "A", "B", "fixed", "off", or "none" where the image is missing.
    """
    n = P.shape[0]
    cls = np.full((n, 2), "none", dtype=object)
    for k in range(2):
        key = [tuple(np.round(p).astype(int)) if np.all(np.isfinite(p)) else None for p in P[:, k]]
        cnt = Counter(q for q in key if q is not None)
        for i in range(n):
            if key[i] is None:
                continue
            if np.hypot(*(P[i, k] - A[k])) < tol:
                cls[i, k] = "A"
            elif np.hypot(*(P[i, k] - B[k])) < tol:
                cls[i, k] = "B"
            elif cnt[key[i]] >= 3 and snr[i, k] < 250:
                cls[i, k] = "fixed"
            else:
                cls[i, k] = "off"
    return cls


def main(argv=None) -> int:
    """Run the plot from the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (default ``sys.argv[1:]``).

    Returns
    -------
    status : int
        0 on success, 2 when the state files are missing or there are fewer than two nod
        positions. Writes the figure [status 0].
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("reduction")
    ap.add_argument("--tol", type=float, default=30.0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    work = os.path.join(a.reduction, "work")
    try:
        rows = json.load(open(os.path.join(work, "state_coadd.json")))
        ss = json.load(open(os.path.join(work, "state_stars.json")))
    except OSError as e:
        print(f"cannot read the state files: {e}", file=sys.stderr)
        return 2
    rows = rows["rows"] if isinstance(rows, dict) else rows
    t = np.array([r["t_mid_s"] for r in rows]) / 60.0
    n = len(ss["stars"])
    P = np.full((n, 2, 2), np.nan)
    snr = np.full((n, 2), np.nan)
    for i, q in enumerate(ss["stars"]):
        if len(q) == 2:
            P[i] = np.array([s[:2] if s[2] > 0 else (np.nan, np.nan) for s in q])      # S/N 0: image not found
            snr[i] = [s[2] if s[2] > 0 else np.nan for s in q]
    nod = np.array(ss["nod"])
    sizes = sorted(((int((nod == j).sum()), j) for j in set(nod.tolist()) if j >= 0), reverse=True)
    if len(sizes) < 2:
        print("fewer than two nod positions; nothing to class against", file=sys.stderr)
        return 2
    ja, jb = sorted([sizes[0][1], sizes[1][1]])
    A = np.nanmedian(P[nod == ja], axis=0)
    B = np.nanmedian(P[nod == jb], axis=0)
    cls = classify(P, snr, A, B, a.tol)
    for k, nm in enumerate(("SX", "DX")):
        print(nm, {c: int((cls[:, k] == c).sum()) for c in ("A", "B", "off", "fixed", "none")})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "savefig.dpi": 400, "savefig.bbox": "tight"})
    vir = plt.get_cmap("viridis")
    style = {"A": (vir(0.15), "o", "Nod A"), "B": (vir(0.55), "s", "Nod B"),
             "off": (vir(0.85), "^", "Off Nod"), "fixed": ("0.55", "x", "Fixed Feature (Not a Star)")}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, constrained_layout=True)
    for k, nm in enumerate(("SX", "DX")):
        for j, (ci, lab) in enumerate(((0, "X"), (1, "Y"))):
            ax = axs[j, k]
            for c, (col, mk, name) in style.items():
                m = cls[:, k] == c
                ax.plot(t[m], P[m, k, ci], mk, ms=2.5, mew=0.6, color=col, mfc="none" if mk in "os^" else col,
                        label=name, ls="none")
            ax.set_ylabel(f"{nm} Detector {lab} (px)")
            if j == 1:
                ax.set_xlabel("Time Since First Coadd (min)")
            ax.margins(0.03)
        axs[0, k].set_title(f"{nm}: A {(cls[:, k] == 'A').sum()}, B {(cls[:, k] == 'B').sum()}, "
                            f"Off {(cls[:, k] == 'off').sum()}, Fixed {(cls[:, k] == 'fixed').sum()}", loc="left")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, markerscale=2, frameon=False)
    out = a.out or os.path.join(a.reduction, "inspect",
                                f"star_positions_{dt.datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if os.path.exists(out):
        print(f"{out} exists; nothing written", file=sys.stderr)
        return 2
    fig.savefig(out)
    print(f"figure: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
