#!/usr/bin/env python3
"""Check that klip-tpe-gnomic links comb_type and mean_sub over the partitions.

Usage
-----
    python3 check_links.py

Needs klip-tpe. Outputs printed lines, and an AssertionError when a check fails.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the checks."""
    from klip_tpe.optimizers import History, make_optimizer
    from klip_tpe.runner import RunConfig
    from klip_tpe.space import Param, SearchSpace
    from gnomic_reduce.kliptpe import LINKS, add_comb_type, install

    assert RunConfig(ann_edges=[0, 10]).link_params == ["bin", "filter"]
    install(0.01074, "search", links=LINKS)
    cfg = RunConfig(ann_edges=[0, 10])
    assert cfg.link_params == list(LINKS), cfg.link_params
    assert RunConfig(ann_edges=[0, 10], link_params=["bin"]).link_params == ["bin"]          # a resumed run's own links are kept

    pids = ("SX_A", "SX_B", "DX_A", "DX_B")
    params = []
    for p in pids:
        params += [Param(f"bin_{p}", 1, 11, "int", base="bin", partition=p, default=11), Param(f"filter_{p}", 15, 101, "int", base="filter", partition=p, default=45),
                   Param(f"k_klip_{p}", 1, 20, "int", base="k_klip", partition=p, default=6),
                   Param(f"mean_sub_{p}", 0, 3, "categorical", choices=["none", "spatial", "temporal", "both"], default="none", base="mean_sub", partition=p)]
    space = SearchSpace(params)
    add_comb_type(space)
    rng, hist = np.random.default_rng(1), History(len(space.params))
    opt = make_optimizer("tpe", space, n_init=20, warmstart_tie=False, link_params=cfg.link_params)
    phases, seen, free = {}, {b: set() for b in LINKS}, 0
    for _ in range(400):
        pr = opt.ask(hist, rng, 1)[0]
        phases[pr.flags["phase"]] = phases.get(pr.flags["phase"], 0) + 1
        for b in LINKS:
            v = pr.x[space.dims_of_base(b)]
            assert len(v) == 4 and np.ptp(v) == 0, (b, v)
            seen[b].add(float(v[0]))
        free += np.ptp(pr.x[space.dims_of_base("k_klip")]) > 0
        c, s = pr.x[space.dims_of_base("comb_type")][0], pr.x[space.dims_of_base("mean_sub")][0]
        hist.append(pr.x, 5 + 2 * (c == 2) + 2 * (s == 1) + rng.normal(0, 0.5), pr.flags)
    last = hist.X[-100:]
    share = np.mean((last[:, space.dims_of_base("comb_type")[0]] == 2) & (last[:, space.dims_of_base("mean_sub")[0]] == 1))
    print("proposals by phase", phases, "; values tried", {b: len(v) for b, v in seen.items()}, "; k_klip free in", free, "of 400")
    print(f"share of the last 100 trials at the planted best of 12 combinations: {share:.2f}")
    assert len(seen["comb_type"]) == 3 and len(seen["mean_sub"]) == 4 and free > 300 and share > 0.4
    print("all checks passed")


if __name__ == "__main__":
    main()
