"""Per-query comparison at EQUAL PATHS (the Phase 1 headline protocol) plus what each query costs, reported three
ways and labelled: cold (training + estimation), warm (estimation with a cached policy), amortised over Q queries."""
import json
import time

import numpy as np

from . import suites
from .common import OUT, Clock, log, meta
from .equal_time import backend_pair
from .methods import BRIEF4, kind_of, make_runner, method_names, train_policy
from .report import rel_rmse

SEED0 = 424200


def main(args):
    be, be_np = backend_pair(args.backend)
    clock = Clock("wall" if (args.backend == "jax" and be.device != "cpu") else "cpu")
    Qs = [int(q) for q in args.queries.split(",")]
    rows = []
    for ci, cell in enumerate(suites.cells(args.suite)):
        if args.only and args.only not in cell.id:
            continue
        methods = method_names(cell.suite, cell, args.backend)
        methods = [m for m in methods if m != "rdpo_transfer"]
        theta, tr_c, tr_w = train_policy(cell, be)
        run = {m: make_runner(m, cell, be, be_np, theta) for m in methods}
        N = cell.anchor
        mu = cell.mu()
        R = args.reps or min(cell.reps, 16)
        row = {"cell": cell.id, "target": cell.target, "paths": N, "mu": mu, "rel_rmse": {}, "seconds_per_query": {},
               "train_seconds_once": tr_c}
        for m in methods:
            run[m](N, 1)
            ests, secs = [], []
            for r in range(R):
                c0 = clock.now()
                e, _ = run[m](N, SEED0 + 1000 * ci + r)
                secs.append(clock.now() - c0); ests.append(e)
            row["rel_rmse"][m] = rel_rmse(ests, mu); row["seconds_per_query"][m] = float(np.median(secs))
        cold = row["seconds_per_query"]["rdpo_cold"]; warm = row["seconds_per_query"]["rdpo_amortised"]
        row["rdpo_cost_accounting"] = {"cold_seconds": cold, "warm_seconds": warm, "train_seconds_once": tr_c,
                                       "amortised_seconds": {str(Q): tr_c / Q + warm for Q in Qs},
                                       "label": "cold = train + estimate; warm = cached policy; amortised(Q) = train/Q + warm"}
        rows.append(row)
        log(f"per_query {cell.id} " + " ".join(f"{m}={v:.4f}" for m, v in row["rel_rmse"].items()))
    summ = {}
    for v in ("rdpo_cold", "rdpo_amortised"):
        rs = [r for r in rows if all(m in r["rel_rmse"] for m in BRIEF4)]
        if rs:
            summ[v] = {"wins_vs_brief4": int(sum(r["rel_rmse"][v] < min(r["rel_rmse"][m] for m in BRIEF4) for r in rs)),
                       "cells": len(rs),
                       "median_ratio_best_baseline_over_rdpo": float(np.median(
                           [min(x for m, x in r["rel_rmse"].items() if not m.startswith("rdpo")) / r["rel_rmse"][v] for r in rs]))}
    out = {"meta": meta(be.info(), suite=args.suite, clock=clock.kind, protocol="equal paths"), "summary": summ, "cells": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"bench_per_query_{args.suite}_{args.backend}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ))
