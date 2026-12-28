#!/usr/bin/env python3
"""Weigh the noise of long nods against the time lost while the telescope moves and the loops close.

Usage
-----
    python3 nod_loss_tradeoff.py measure --config FILE [--out DIR]
    python3 nod_loss_tradeoff.py plot [--out DIR]

``FILE`` holds changes to ``CONFIG`` of ``noise_vs_time.py`` (paths, ``tile_arcsec``); ``{}`` for none.

Method
------
- **Data:** the 13-minute stare in low gain on Merak (files 328 to 526), one aperture at a time, with the pixels, region mask
  and ideal noise of ``noise_vs_time.py``.
- **Noise:** the mean of a block of settled time T minus that of the block that follows after a gap L, the time lost per nod.
  The background goes on drifting during the gap, and the difference holds that. ``pair`` uses one block on one side, as the
  figure of noise against time does; ``both`` subtracts the mean of the blocks before and after, which cancels a linear drift.
  With ``tile_arcsec``, the median of each tile is taken out of each difference (spatially filtered).
- **Cost of the loss:** at equal clock time only T / (T + L) of the time is settled, so the noise is multiplied by
  sqrt((T + L) / T). The result is relative to photon and read noise with no time lost.

Output files (in ``--out``)
---------------------------
nod_loss_total.csv, nod_loss_filtered.csv
    One row per method, settled time and time lost, without and with the spatial filter.
gnomic_nod_loss.png
    The figure.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_vs_frames as nvf  # noqa: E402
import noise_vs_time as nvt  # noqa: E402

SETTLED_S = (10, 15, 20, 30, 40, 50, 60, 75, 90, 105, 120, 140, 160, 180, 200, 220, 240)
LOST_S = (0, 5, 10, 13, 20, 30, 38, 50, 60, 75, 90, 105, 120, 150, 180, 210, 240)
STARTS = 24                  # start times per setting, spread over the run
MEASURED_S = {"one": 13.0, "both": (36.0, 40.0), "phase": (49.5, 133.5)}
# time lost per nod: AO, one side (star images, UT Dec 25); AO, both in turn (headers, UT Dec 27); AO and phase loop (loop_times.py, LMIRCam, UT Dec 21)

REAL_NODS = (("Real Nods, 136 s Over 60 s, Star's PSF", 31, 13), ("Real Nods, 136 s Over 60 s, Fizeau PSF", 23, 8))    # extra noise and error, percent (lowgain_fair_nods.py)


def gap_noise(run: Dict, one: float, settled: float, lost: float, both: bool, starts: int = STARTS) -> Optional[Tuple[float, int]]:
    """Measure the noise of a nod after its neighbors are subtracted, with a gap between the nods.

    Parameters
    ----------
    run : dict
        ``v`` (shape (n, npix), ADU), ``t`` (mid-times, s), ``dt`` (time per image, s), ``frames`` (per image), ``frame_s``
        (frame period, s) and, for the spatial filter, ``tile`` (shape (npix,)). ``cs``, where present, is the running sum of ``v``.
    one : float
        Photon and read noise of one frame, ADU.
    settled : float
        Settled time per nod, s.
    lost : float
        Time lost per nod, s.
    both : bool
        Whether to subtract the mean of the nods before and after instead of one neighbor.
    starts : int, default STARTS
        Start times, spread over the run.

    Returns
    -------
    ratio : float
        Noise of one nod over the ideal of the same settled time; white noise gives 1. None is returned in place of the pair
        if the run is too short.
    independent : int
        Differences that do not share a nod with more than their neighbor: nods that fit into the run, minus 1 (2 with ``both``).
    """
    k, g = int(round(settled / run["dt"])), int(round(lost / run["dt"]))
    n, blocks = len(run["t"]), 3 if both else 2
    need = blocks * k + (blocks - 1) * g
    if need > n or k < 1:
        return None
    cs = run["cs"] if "cs" in run else running_sum(run["v"])
    flat = nvt.tile_filter(run["tile"]) if "tile" in run and "flat" not in run else run.get("flat")
    sq = []
    for s in np.unique(np.linspace(0, n - need, starts).round().astype(int)):
        m = [(cs[s + i * (k + g) + k] - cs[s + i * (k + g)]) / k for i in range(blocks)]
        d = m[1] - 0.5 * (m[0] + m[2]) if both else m[1] - m[0]
        d = flat(d) if flat is not None else d
        sq.append(float(nvf.robust(d[None])[0]) ** 2 / (1.5 if both else 2.0))
    ideal = one ** 2 / (k * run["frames"])
    return float(np.sqrt(np.mean(sq) / ideal)), (n + g) // (k + g) - (blocks - 1)


def running_sum(v: np.ndarray) -> np.ndarray:
    """Return the running sum of ``v`` (shape (n, npix)) about its mean image, shape (n + 1, npix)."""
    return np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v - v.mean(0, dtype=np.float64), axis=0, dtype=np.float64)])


def table(runs: Sequence[Tuple[Dict, float]]) -> List[Dict]:
    """Measure every settled time and time lost, averaged over the runs.

    Parameters
    ----------
    runs : sequence of tuple
        ``(run, one)`` as for ``gap_noise``, one per aperture.

    Returns
    -------
    rows : list of dict
        ``method`` (``pair`` or ``both``), ``settled_s``, ``lost_s``, ``ratio`` (noise over ideal at equal settled time,
        quadratic mean of the runs), ``low`` and ``high`` (of single runs), ``at_clock`` (over ideal at equal clock time with
        no time lost) and ``independent``.
    """
    rows = []
    for method in ("pair", "both"):
        for T in SETTLED_S:
            for L in LOST_S:
                got = [gap_noise(r, one, T, L, method == "both") for r, one in runs]
                if any(q is None for q in got):
                    continue
                v = np.array([q[0] for q in got])
                ratio = float(np.sqrt(np.mean(v ** 2)))
                rows.append(dict(method=method, settled_s=T, lost_s=L, ratio=round(ratio, 4), low=round(float(v.min()), 4), high=round(float(v.max()), 4),
                                 at_clock=round(ratio * float(np.sqrt((T + L) / T)), 4), independent=min(q[1] for q in got)))
    return rows


def stare(cfg: Dict, out: str) -> List[Tuple[Dict, float]]:
    """Read the stare in low gain.

    Parameters
    ----------
    cfg : dict
        Configuration of ``noise_vs_time.py``; ``lowgain_calib`` is needed.
    out : str
        Folder with, or for, the samples of the run.

    Returns
    -------
    runs : list of tuple
        ``(run, one)`` for the lower and the upper aperture; ``one`` is the photon and read noise of one frame, ADU.
    """
    cfg = {**cfg, "lowgain": {"low_200": {"files": [[328, 526]]}}}
    whole = nvt.read_lowgain(cfg, out, "low_200", 8)[0]
    cal = dict(np.load(cfg["lowgain_calib"]))
    model = {k: {str(q): float(v) for q, v in zip((1, 2, 5, 6), cal[k])} for k in ("gain", "read_noise")}
    x, y = whole["xy"].T
    whole["level"] = whole["v"].mean(0, dtype=np.float64) - cal["zero"][y, x]
    ok = np.isfinite(whole["level"])
    whole = {**whole, "v": whole["v"][:, ok], "xy": whole["xy"][ok], **{k: whole[k][ok] for k in ("quad", "level", "upper")}}
    whole.update(nvt.tiles(cfg, whole["xy"][:, 0], whole["xy"][:, 1], whole["quad"], nvt.GEOSNAP_SCALE))
    runs = []
    for r in nvt.apertures(cfg, [whole]):
        r["cs"] = running_sum(r["v"])
        if "tile" in r:
            r["flat"] = nvt.tile_filter(r["tile"])
        runs.append((r, nvf.model_noise(r["level"], r["quad"], model)))
    return runs


def crossing(rows: Sequence[Dict], method: str, short: float, long: float, column: str = "at_clock") -> Optional[float]:
    """Find the time lost per nod from which long nods are better than short ones.

    Parameters
    ----------
    rows : sequence of dict
        Rows of ``table``.
    method : str
        ``pair`` or ``both``.
    short, long : float
        Settled times to compare, s.
    column : str, default "at_clock"
        Column to compare.

    Returns
    -------
    lost : float
        Time lost per nod, s, linearly interpolated; None if the curves do not cross where both are measured.
    """
    a, b = ({float(q["lost_s"]): float(q[column]) for q in rows if q["method"] == method and float(q["settled_s"]) == T} for T in (short, long))
    L = sorted(set(a) & set(b))
    d = np.array([b[q] - a[q] for q in L])
    for i in range(1, len(L)):
        if d[i - 1] > 0 >= d[i]:
            return float(L[i - 1] + (L[i] - L[i - 1]) * d[i - 1] / (d[i - 1] - d[i]))
    return None


def main(argv: Sequence[str]) -> int:
    """Run the measurement or the plot.

    Parameters
    ----------
    argv : sequence of str
        Arguments without the program name (module docstring).

    Returns
    -------
    status : int
        0 when done.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("measure", "plot"))
    ap.add_argument("--config", help="JSON file with changes to the configuration of noise_vs_time.py")
    ap.add_argument("--out", help="output folder; the default is that of noise_vs_time.py")
    a = ap.parse_args(argv)
    cfg = dict(nvt.CONFIG)
    if a.config:
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    out = a.out or cfg["out"]
    os.makedirs(out, exist_ok=True)
    if a.what == "plot":
        plot(out)
        return 0
    for name, tile in (("total", 0), ("filtered", 0.69)):
        rows = table(stare({**cfg, "tile_arcsec": tile}, out))
        nvt.write_rows(os.path.join(out, f"nod_loss_{name}.csv"), rows)
        for method in ("pair", "both"):
            print(name, method, "3-minute nods are better than 60 s nods from", crossing(rows, method, 60, 180), "s lost per nod")
    return 0


def plot(out: str) -> None:
    """Draw noise at equal clock time against settled time, and the cost of 60 s and 3-minute nods against the time lost.

    Parameters
    ----------
    out : str
        Folder of ``nod_loss_filtered.csv``; ``gnomic_nod_loss.png`` is replaced there.

    Notes
    -----
    Both panels are for low gain, spatially filtered. Color is the time lost per nod in both, which is the horizontal axis of
    the lower one; the symbols mark the same nods in both. The upper one subtracts the mean of both neighbors. Lines are thin and
    dotted where fewer than ``noise_vs_time.MIN_PAIRS`` differences are independent. The points (``REAL_NODS``) are for the
    fitted brightness of a source and not for single pixels; about 40 s were lost per nod in both of their nod times.
    """
    from gnomic_reduce.figures import style
    from matplotlib.collections import LineCollection
    plt = style()
    with open(os.path.join(out, "nod_loss_filtered.csv"), newline="") as fh:
        rows = [{k: v if k == "method" else float(v) for k, v in q.items()} for q in csv.DictReader(fh)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 8.0), constrained_layout=True)
    red = dict(color="red", lw=1.5, ls=(0, (5, 3)), zorder=2)
    lost = (13, 38, 60, 90, 120)
    marks = {60: ("D", "60 s Nods"), 180: ("^", "3-Minute Nods")}

    def shade(L):
        """Color of a time lost per nod ``L``, s: viridis, evenly spaced over ``lost``, for both panels."""
        return plt.get_cmap("viridis")(np.interp(L, lost + (150,), [0.85 * i / 4 for i in range(5)] + [0.95]))

    for L in lost:
        q = sorted((r for r in rows if r["method"] == "both" and r["lost_s"] == L and r["settled_s"] <= 180), key=lambda r: r["settled_s"])
        T, v, k = (np.array([r[c] for r in q]) for c in ("settled_s", "at_clock", "independent"))
        color = shade(L)
        firm = k >= nvt.MIN_PAIRS
        m = int(firm.sum())
        a.plot(T[:m], v[:m], color=color, lw=2, zorder=4)
        a.plot(T[m - 1:], v[m - 1:], color=color, lw=1.3, ls=":", zorder=4)
        j = int(np.argmin(v))
        a.plot(T[j], v[j], "o", color="white", mec=color, mew=1.6, ms=6, zorder=5)
        e = int(np.argmin(abs(T - 180)))
        for at, (mark, _) in marks.items():
            a.plot(at, v[T == at], mark, color=color, mec="black", mew=0.7, ms=6.5, zorder=6, clip_on=False)
        a.text(187, v[e], f"{v[e]:.1f}  ({L} s Lost per Nod)", color="black", ha="left", va="center", fontsize=7)
        print(f"{L} s lost: lowest {v[j]:.2f} at {T[j]:g} s; 60 s {v[T == 60][0]:.2f}, 180 s {v[e]:.2f}")
    a.plot([], [], "o", color="white", mec="black", mew=1.6, ms=6, label="Best Settled Time")
    for mark, name in marks.values():
        a.plot([], [], mark, color="#9A9A9A", mec="black", mew=0.7, ms=6.5, label=name)
    a.plot([], [], color="black", lw=1.3, ls=":", label="Fewer Than 3 Independent Nods")
    a.axvline(180, **red)
    a.text(174, 4.0, "3 min", color="#C00000", rotation=90, ha="right", va="top", fontsize=7)
    a.set(title="Low Gain, Spatially Filtered, Loss of Time Included", xlabel="Settled Time per Nod [s]", ylabel="Noise at Equal Clock Time / Ideal",
          xlim=(0, 250), ylim=(1, 4.2))
    for T, (mark, name) in marks.items():
        for method, lw in (("both", 3.0), ("pair", 1.2)):
            L = sorted({r["lost_s"] for r in rows if r["method"] == method and r["settled_s"] == T and 0 <= r["lost_s"] <= 150})
            best = [min(r["at_clock"] for r in rows if r["method"] == method and r["lost_s"] == q) for q in L]
            own = [next(r["at_clock"] for r in rows if r["method"] == method and r["lost_s"] == q and r["settled_s"] == T) for q in L]
            extra = 100 * (np.array(own) / best - 1)
            x = np.linspace(0, L[-1], 301)
            y = np.interp(x, L, extra)
            xy = np.stack([x, y], 1)
            b.add_collection(LineCollection(np.stack([xy[:-1], xy[1:]], 1), colors=shade(0.5 * (x[1:] + x[:-1])), linewidths=lw, zorder=4, capstyle="round"))
            if method == "both":
                q = np.array(lost, float)
                b.scatter(q, np.interp(q, L, extra), c=shade(q), marker=mark, s=40, edgecolors="black", linewidths=0.7, zorder=6, clip_on=False)
            print(T, method, "extra noise, percent:", {int(q): round(float(e), 1) for q, e in zip(L, extra)})
    for x, (label, v, e), mark in zip((37, 39), REAL_NODS, ("o", "s")):
        b.errorbar(x, v, e, color="black", marker=mark, ms=5, lw=1.2, capsize=2.5, ls="none", zorder=6, label=label)
    gray = "#4D4D4D"
    for mark, name in marks.values():
        b.plot([], [], mark, color="#9A9A9A", mec="black", mew=0.7, ms=6.5, label=name)
    b.plot([], [], color="#7F7F7F", lw=3.0, label="Thick: Both Neighbors Subtracted")
    b.plot([], [], color="#7F7F7F", lw=1.2, label="Thin: One Neighbor Subtracted")
    b.plot([], [], ls="none", label="Colors: Time Lost per Nod, as in (a)")
    b.axvline(MEASURED_S["one"], color=gray, lw=1.2, ls=(0, (5, 3)), zorder=2)
    b.axvspan(*MEASURED_S["both"], color="#D9D9D9", zorder=1)
    b.text(14.5, 52.5, "AO, One Side:\n13 s", color=gray, fontsize=7, ha="left", va="top")
    b.text(35, 47.5, "AO, Both in Turn:\n36 to 40 s", color=gray, fontsize=7, ha="right", va="top")
    for x in MEASURED_S["phase"]:
        b.axvline(x, color=gray, lw=1.4, ls=(0, (5, 3)), zorder=2)
    b.annotate("", xy=(MEASURED_S["phase"][1], 42.5), xytext=(MEASURED_S["phase"][0], 42.5), arrowprops=dict(arrowstyle="<->", color=gray, lw=1.2, shrinkA=0, shrinkB=0))
    b.text(sum(MEASURED_S["phase"]) / 2, 41.8, "AO and Phase Loop, Two Returns: 50 and 134 s", color=gray, fontsize=7, ha="center", va="top")
    b.set(title="Cost of 60 s and 3-Minute Nods", xlabel="Time Lost per Nod [s]", ylabel="Extra Noise Over the Best Nod Time [%]", xlim=(0, 150), ylim=(0, 55))
    for ax, letter in ((a, "a"), (b, "b")):
        ax.minorticks_on()
        ax.tick_params(which="both", top=True, right=True)
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.text(-0.075, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
    a.legend(loc="upper left", bbox_to_anchor=(0.3, 1.0), ncols=1, fontsize=7, frameon=False)
    b.legend(loc="upper right", bbox_to_anchor=(0.88, 0.71), fontsize=7, frameon=False)
    fig.savefig(os.path.join(out, "gnomic_nod_loss.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
