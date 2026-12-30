#!/usr/bin/env python3
"""Measure how KLIP-TPE's S/N depends on the high-pass filter width, with everything else fixed.

Usage
-----
    python3 sweep_filter.py REDUCTION WINNER_JSON OUT_CSV [klip-tpe-gnomic options]

Starts ``klip-tpe-gnomic REDUCTION`` with the given options (``--filter-max`` must reach the widest filter, ``--use-contrast`` gives each
annulus' contrast), replaces the liveness check by the sweep, and stops before the first evaluation. In each annulus every width is scored
on the same DRAWS sets of injected companions, for two base settings: the winner in WINNER_JSON (``winner``) and the same with 4 KL modes
on bins of 6 frames (``mild``). Every partition is used and has the same filter. Rows are written to OUT_CSV as they come, and the median
over the draws is printed. The run folder of ``--tag`` is otherwise empty.
"""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import klip_tpe.liveness as liveness

WIDTHS = (0, 19, 31, 45, 63, 81, 101, 131, 171, 221)
DRAWS = 6


def sweep(runner, log=print, **_):
    """Score every width in every annulus for both base settings, then exit.

    Parameters
    ----------
    runner : klip_tpe.runner.Runner
        The runner that KLIP-TPE built from the command line.
    log : callable, default print
        Takes one line of text.
    """
    space, names = runner.space, [p.name for p in runner.space.params]
    contrasts = runner.cfg.calibration.forced
    with open(OUT, "w", newline="") as fh:
        table = csv.writer(fh)
        table.writerow(("setting", "annulus", "r_in_px", "r_out_px", "contrast", "filter_px", "draw", "score", "raw_score"))
        for setting in ("winner", "mild"):
            for ia, (r_in, r_out) in enumerate(runner.cfg.zones):
                runner.ia = ia
                x0 = np.asarray(WINNER, float).copy()
                for i, n in enumerate(names):
                    if n.startswith("drop"):
                        x0[i] = 0
                    if setting == "mild" and n.startswith("bin_"):
                        x0[i] = 6
                    if setting == "mild" and n.startswith("k_klip_"):
                        x0[i] = 4
                x0 = runner._project(x0, is_random=False)
                base = space.decode(x0)
                if len(base.selected) != 4:
                    raise SystemExit(f"SWEEP expected all partitions, got {base.selected}")
                contrast = float(contrasts[ia])
                rng = np.random.default_rng(100 + ia)
                draws = [runner._draw_sources(base, contrast, rng) for _ in range(DRAWS)]
                for w in WIDTHS:
                    x = x0.copy()
                    for i, n in enumerate(names):
                        if n.startswith("filter_"):
                            x[i] = w
                    cfg = space.decode(x)
                    got = {p["filter"] for p in cfg.per_partition.values()}
                    if got != {w}:
                        raise SystemExit(f"SWEEP asked for filter {w}, got {got}")
                    tag = f"sweep_{setting}_a{ia}_f{w}"
                    with ThreadPoolExecutor(4) as pool:
                        clean = pool.submit(runner._reduce, cfg, None, tag=tag + "_clean")
                        inj = [pool.submit(runner._reduce, cfg, d, tag=f"{tag}_d{j}") for j, d in enumerate(draws)]
                        res = [runner._score_images(q.result(), clean.result(), d, cfg=cfg) for q, d in zip(inj, draws)]
                    s = np.array([r.score for r in res], float)
                    for j, r in enumerate(res):
                        table.writerow((setting, ia + 1, f"{r_in:.1f}", f"{r_out:.1f}", contrast, w, j, f"{r.score:.4f}", f"{r.raw_score:.4f}"))
                    fh.flush()
                    log(f"SWEEP {setting:6s} annulus {ia + 1} filter {w:3d}: median {np.nanmedian(s):6.2f}  mean {np.nanmean(s):6.2f}  "
                        f"error {np.nanstd(s, ddof=1) / np.sqrt(len(s)):.2f}")
    raise SystemExit(0)


if __name__ == "__main__":
    with open(sys.argv[2]) as fh:
        WINNER = json.load(fh)[0]["x"]
    OUT = sys.argv[3]
    liveness.check_live_dimensions = sweep
    from gnomic_reduce import kliptpe

    kliptpe.main([sys.argv[1]] + sys.argv[4:])
