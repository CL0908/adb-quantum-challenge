"""Summaries: relative RMSE per (cell, budget, method), M1 counts, JSON with a meta block."""
import json
import numpy as np

from . import suites
from .common import OUT, read_jsonl, meta
from .methods import BRIEF4

M1_TARGET_WINS = 10          # of 25 benchmark cells, vs the brief's four methods, at equal wall-clock
M1_DENSE_FACTOR = 2.0        # within 2x of twisting on dense threshold cells


def rel_rmse(ests, mu):
    e = np.asarray(ests, float)
    return float(np.sqrt(np.mean((e - mu) ** 2)) / abs(mu))


def load(args, what):
    from .equal_time import raw_path
    return read_jsonl(raw_path(args.suite, args.backend, what))


def m1_table(rows, suite):
    """rows: list of cell dicts (one budget). Counts vs the brief's four, vs all baselines, vs twist."""
    out = {}
    variants = ["rdpo_cold", "rdpo_amortised", "rdpo_transfer"]
    # a variant whose fixed cost alone exceeds the budget cannot deliver an answer in time: it loses the cell
    rows = [dict(r, rel_rmse={m: (float("inf") if r.get("over_budget", {}).get(m) else x) for m, x in r["rel_rmse"].items()})
            for r in rows]
    for v in variants:
        rs = [r for r in rows if v in r["rel_rmse"]]
        if not rs:
            continue
        o = {"cells": len(rs)}
        b4 = [r for r in rs if all(m in r["rel_rmse"] for m in BRIEF4)]
        if b4:
            o["wins_vs_brief4"] = int(sum(r["rel_rmse"][v] < min(r["rel_rmse"][m] for m in BRIEF4) for r in b4))
            o["cells_vs_brief4"] = len(b4)
        base = lambda r: [m for m in r["rel_rmse"] if not m.startswith("rdpo")]
        o["wins_vs_all_baselines"] = int(sum(r["rel_rmse"][v] < min(r["rel_rmse"][m] for m in base(r)) for r in rs))
        tw = [r for r in rs if "twist" in r["rel_rmse"]]
        if tw:
            ratio = np.array([r["rel_rmse"][v] / r["rel_rmse"]["twist"] for r in tw])
            o["vs_twist"] = {"cells": len(tw), "wins_ratio_lt_1": int((ratio < 1).sum()),
                             "within_2x": int((ratio <= M1_DENSE_FACTOR).sum()), "median_ratio": float(np.median(ratio)),
                             "worst_ratio": float(ratio.max())}
        by_t = {}
        for r in rs:
            if all(m in r["rel_rmse"] for m in BRIEF4):
                d = by_t.setdefault(r["target"], [0, 0])
                d[1] += 1; d[0] += int(r["rel_rmse"][v] < min(r["rel_rmse"][m] for m in BRIEF4))
        if by_t:
            o["wins_vs_brief4_by_target"] = {t: f"{a}/{b}" for t, (a, b) in by_t.items()}
        out[v] = o
    return out


def summarise_equal_time(args):
    tim = {(r["cell"], r["budget"]): r for r in load(args, "timing")}
    reps = {}
    for w in range(32):
        for r in load(args, f"reps_w{w}"):
            reps[(r["cell"], r["budget"], r["method"])] = r
    cells = suites.cells(args.suite)
    rows = []
    for ci, cell in enumerate(cells):
        mu = None
        for lab in args.budgets:
            t = tim.get((cell.id, lab))
            if t is None:
                continue
            mu = mu if mu is not None else cell.mu()
            row = {"cell": cell.id, "target": cell.target, "group": cell.group, "budget": lab, "S_seconds": t["S"],
                   "mu": mu, "reps": None, "rel_rmse": {}, "rel_bias": {}, "ci_coverage": {}, "size": t["size"],
                   "t_at_size_clock": t["t_at_size"], "first_call_s": {m: v["cpu"] for m, v in t["first_call_s"].items()},
                   "train": t["train"], "load_average": t["load_average"], "capped": t["capped"],
                   "over_budget": {m: bool(v) for m, v in t.get("cannot_fit_budget", {}).items() if v},
                   "t_at_size_over_S": {m: v / t["S"] for m, v in t["t_at_size"].items()}}
            for m in t["methods"]:
                r = reps.get((cell.id, lab, m))
                if not r:
                    continue
                e = np.array(r["est"])
                row["rel_rmse"][m] = rel_rmse(e, mu); row["rel_bias"][m] = float((e.mean() - mu) / abs(mu))
                row["reps"] = len(e)
                cis = [c for c in r["ci"] if c is not None]
                if cis:
                    row["ci_coverage"][m] = float(np.mean([lo <= mu <= hi for lo, hi in cis]))
            if row["rel_rmse"]:
                rows.append(row)
    summary = {}
    for lab in args.budgets:
        rl = [r for r in rows if r["budget"] == lab]
        if not rl:
            continue
        block = {"all_cells": m1_table(rl, args.suite)}
        # sensitivity: variance scales like 1/time, so rescale each method's RMSE to exactly S seconds
        # (rmse * sqrt(t_measured / S)); only differs from the raw table when a calibrated size missed S
        norm = [dict(r, rel_rmse={m: x * np.sqrt(max(r["t_at_size_over_S"].get(m, 1.0), 1e-9)) for m, x in r["rel_rmse"].items()})
                for r in rl]
        block["time_normalised"] = m1_table(norm, args.suite)
        if args.suite == "dense":
            block["dense_threshold_cells"] = block.pop("all_cells")
        if args.suite == "benchmark":
            block["M1_criterion"] = {"cells": len(rl), "required_wins_vs_brief4": M1_TARGET_WINS,
                                     "rdpo_cold_wins": block["all_cells"].get("rdpo_cold", {}).get("wins_vs_brief4"),
                                     "rdpo_amortised_wins": block["all_cells"].get("rdpo_amortised", {}).get("wins_vs_brief4")}
        summary[lab] = block
    from .equal_time import backend_pair
    be, _ = backend_pair(args.backend)
    out = {"meta": meta(be.info(), suite=args.suite, clock=args.clock, budgets=args.budgets, workers=args.workers),
           "protocol": {"description": "bench/equal_time.py docstring", "clock": args.clock,
                        "single_thread_timing": True, "everything_charged": True,
                        "rdpo_cold": "training charged", "rdpo_amortised": "policy trained once beforehand, not charged here (train seconds in `train`)",
                        "budgets": args.budgets, "seed_base": 424200},
           "M1": summary, "cells": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"bench_{args.suite}_{args.backend}.json"
    p.write_text(json.dumps(out, indent=1))
    for lab, blk in summary.items():
        print(f"[{args.suite}/{args.backend}/{lab}]", json.dumps({k: v for k, v in blk.items()}, default=str)[:900])
    return out
