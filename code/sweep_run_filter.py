#!/usr/bin/env python3
"""Score the settings behind a KLIP-TPE run's stitched image at several high-pass widths.

Usage
-----
    python3 sweep_run_filter.py PRODUCTS CHECKPOINT OUT_CSV

``PRODUCTS`` is a folder written by ``write_binned_products.py`` (one rotation, pixels binned already) and ``CHECKPOINT`` the run's
``checkpoint.json``. In each annulus the settings are those of the final injection grid, all but the filter fixed, and every width is
scored on the same sets of injected companions, taken from the run's validation. Products with the rotation reversed hold independent
residuals: a setting tuned to the noise of the true rotation loses its advantage there. Rows are written to ``OUT_CSV`` as they come.
"""
import csv
import json
import sys

import numpy as np

import klip_tpe.liveness as liveness
from klip_tpe.metrics import Source

PXSCALE, BIN, FWHM = 0.0537, 5, 5.382
"""float, int, float : plate scale (arcsec per binned px), pixels per block side, and the run's FWHM (binned px)."""
WIDTHS = {1: (5, 7, 9, 11, 13, 15, 21, 31), 2: (5, 7, 9, 11, 13, 15, 21, 31), 3: (9, 15, 21, 27, 31, 35, 41, 51), 4: (9, 15, 21, 27, 31, 35, 41, 51),
          5: (9, 15, 21, 27, 31, 35, 39), 6: (9, 15, 21, 27, 31)}
"""dict : widths tried in each annulus, binned px. The widest keep half a box between the annulus and the frame's edge."""
DRAWS = {1: 12, 2: 6, 3: 4, 4: 4, 5: 4, 6: 4}
"""dict : sets of injected companions in each annulus."""


def chosen(result):
    """Return the settings used for one annulus of the stitched image.

    Parameters
    ----------
    result : dict
        One entry of the checkpoint's ``results``.

    Returns
    -------
    config : dict
        ``selected`` and ``per_partition`` of the final grid's choice, or of the search's winner where the grid kept it.
    """
    grid = result.get("final_grid") or {}
    return grid.get("config") or result["winner_config"]


def sweep(runner, log=print, **_):
    """Score every width in every annulus, then exit.

    Parameters
    ----------
    runner : klip_tpe.runner.Runner
        The runner that KLIP-TPE built from the command line.
    log : callable, default print
        Takes one line of text.
    """
    space, names = runner.space, [p.name for p in runner.space.params]
    choices = {p.name.rsplit("_SX", 1)[0].rsplit("_DX", 1)[0]: list(p.choices) for p in space.params if getattr(p, "choices", None) and not p.name.startswith("drop")}
    parts = ["SX_A", "SX_B", "DX_A", "DX_B"]
    with open(OUT, "w", newline="") as fh:
        table = csv.writer(fh)
        table.writerow(("annulus", "contrast", "filter_px", "draw", "score", "raw_score"))
        for ia, result in enumerate(RESULTS):
            runner.ia, c = ia, chosen(result)
            draws = [[Source(*s) for s in d] for v in result["validation_table"] for d in v["trial_sources"]][:DRAWS[ia + 1]]
            for w in WIDTHS[ia + 1]:
                x = np.zeros(len(names))
                for i, n in enumerate(names):
                    if n.startswith("drop"):
                        continue
                    base, part = n[:-5], n[-4:]
                    v = w if base == "filter" else c["per_partition"][part][base]
                    x[i] = choices[base].index(v) if base in choices else v
                for k, p in enumerate(q for q in parts if q not in c["selected"]):
                    x[names.index(f"drop{k + 1}")] = parts.index(p) + 1
                cfg = space.decode(x)
                if sorted(cfg.selected) != sorted(c["selected"]) or {p["filter"] for p in cfg.per_partition.values()} != {w}:
                    raise SystemExit(f"annulus {ia + 1}: asked for {c['selected']} at {w}, got {cfg.selected}")
                clean = runner._reduce(cfg, None, tag=f"f{ia}_{w}_clean")
                res = [runner._score_images(runner._reduce(cfg, d, tag=f"f{ia}_{w}_{j}"), clean, d, cfg=cfg) for j, d in enumerate(draws)]
                for j, r in enumerate(res):
                    table.writerow((ia + 1, result["contrast"], w * BIN, j, f"{r.score:.4f}", f"{r.raw_score:.4f}"))
                fh.flush()
                log(f"SWEEP annulus {ia + 1} filter {w * BIN:3d} px: mean {np.nanmean([r.score for r in res]):.2f}", flush=True)
    raise SystemExit(0)


if __name__ == "__main__":
    with open(sys.argv[2]) as fh:
        saved = json.load(fh)
    RESULTS, OUT, EDGES = saved["results"], sys.argv[3], [saved["results"][0]["inrad"]] + [r["outrad"] for r in saved["results"]]
    liveness.check_live_dimensions = sweep
    from gnomic_reduce import kliptpe, products

    products.measure_fwhm = lambda *a, **k: FWHM
    kliptpe.MAX_OFFSET_PX /= BIN
    plain = kliptpe.star_offsets
    kliptpe.star_offsets = lambda cube, cen, radius=67.0: plain(cube, cen, radius / BIN)
    kliptpe.main([sys.argv[1], "--tag", "filter_sweep", "--no-show", "--workers", "1", "--pxscale", str(PXSCALE), "--ann-arcsec"]
                 + [f"{e * PXSCALE:.6f}" for e in EDGES] + ["--filter-min", "3", "--filter-max", "61", "--use-contrast"]
                 + [f"{r['contrast']:g}" for r in RESULTS])
