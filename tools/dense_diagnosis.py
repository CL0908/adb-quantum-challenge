"""Why RDPO fails on the dense threshold cells of the M1 benchmark (docs/phase2/BENCH.md, "Dense cells").

For each named dense cell, four replications of:
  * exponential twisting at the path budget,
  * RDPO with the Phase 2 configuration (training + estimation inside the budget),
  * the same with `fallback_unreached` (estimate with the warm start when training never reached the target level),
  * the same with the overshoot check (`overshoot`: stop training when a batch estimate falls below 1/100 of the largest
    one so far, and estimate with the policy that drew the largest),
at two budgets: the paths RDPO trained in budget could afford in the equal-time run (from
results/phase2/bench_dense_numpy.json) and the suite's anchor of 16,384 paths.

For every RDPO fit it records whether training reached the level and, for its final policy, a fresh rollout of
16,384 paths: the share of paths that hit the event and the estimate those paths give, relative to the exact value.
A policy that hits the event on most paths while its estimate is far below the exact value has moved past the region
that carries the probability (its likelihood ratios are tiny): the second failure mode.

    python tools/dense_diagnosis.py [cell ...]        # default: band228-exceedance band412-exceedance

Writes results/phase2/dense_diagnosis.json. One thread; a few minutes per cell.
"""
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

from bench.suites import cells  # noqa: E402
from bench.variants import VARIANTS  # noqa: E402
from jointtail.backends import get_backend  # noqa: E402
from jointtail.backends.numpy_backend import default_cfg  # noqa: E402

SEEDS = range(4)
CHECK_PATHS = 16384
OUT = ROOT / "results" / "phase2" / "dense_diagnosis.json"


def policy_check(be, P, theta, mu, seed):
    pol = be.policy(P, theta=np.asarray(theta, float))
    r = pol.rollout(CHECK_PATHS, seed=10_000 + seed)
    g = np.exp(r.log_w) * r.f
    hits = r.f > 0
    return {"hit_share": float(hits.mean()), "estimate_rel": float(g.mean() / mu),
            "median_log10_weight_of_hits": float(np.median(r.log_w[hits]) / np.log(10)) if hits.any() else None}


def main(want):
    be = get_backend("numpy")
    eq = json.loads((ROOT / "results" / "phase2" / "bench_dense_numpy.json").read_text())
    sizes = {c["cell"]: c["size"] for c in eq["cells"]}
    out = {"meta": {"commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                             text=True).stdout.strip(),
                    "date": time.strftime("%Y-%m-%d"), "machine": platform.processor() or platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__, "seeds": list(SEEDS),
                    "check_paths": CHECK_PATHS, "clock": "process CPU time"},
           "cells": []}
    for c in cells("dense"):
        if c.id not in want:
            continue
        P, mu = c.problem(), c.mu()
        budgets = sorted({int(sizes[c.id]["rdpo_cold"]), c.anchor})
        cell = {"cell": c.id, "mu": mu, "equal_time_paths": sizes[c.id], "runs": []}
        tw = be.product(P)
        for B in budgets:
            errs = [float(np.atleast_1d(tw.estimate(B, seed=s).mean)[0] / mu - 1) for s in SEEDS]
            cell["runs"].append({"method": "twist", "paths": B, "rel_errors": errs})
            print(c.id, "twist", B, np.round(errs, 3).tolist(), flush=True)
            for name, kw in (("rdpo", {}), ("rdpo_fallback", VARIANTS["fallback"]), ("rdpo_overshoot", VARIANTS["overshoot"])):
                cfg = replace(default_cfg(P.target), **kw)
                fits = []
                for s in SEEDS:
                    t0 = time.process_time()
                    r = be.fit(P, B, seed=s, cfg=cfg)
                    fits.append({"rel_error": r["estimate"] / mu - 1, "seconds": time.process_time() - t0,
                                 "reached_level": r["reached_level"], "selected": r["log"].get("selected"),
                                 "overshoot_tripped": r.get("overshoot_tripped"),
                                 "final_policy": policy_check(be, P, r["theta"], mu, s)})
                cell["runs"].append({"method": name, "paths": B, "fits": fits})
                print(c.id, name, B,
                      [(round(f["rel_error"], 3), f["reached_level"], round(f["final_policy"]["hit_share"], 3))
                       for f in fits], flush=True)
        out["cells"].append(cell)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main(sys.argv[1:] or ["band228-exceedance", "band412-exceedance"])
