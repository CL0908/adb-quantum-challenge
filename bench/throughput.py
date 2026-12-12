"""Rollout throughput and cold-fit time of the backends on representative problems (CPU time, one thread)."""
import json
import time

import numpy as np

from .common import OUT, meta, log


def cpu_best(f, reps=3):
    best = np.inf
    for _ in range(reps):
        t0 = time.process_time(); f(); best = min(best, time.process_time() - t0)
    return best


def problems():
    from src.rdpo.problem import PortfolioProblem, adb_model
    from src.tensor.synthetic import SyntheticModel, topology
    return [("adb-base joint_exhaustion", PortfolioProblem(adb_model(), "joint_exhaustion", threshold=80e6)),
            ("adb-base exceedance", PortfolioProblem(adb_model(), "exceedance", threshold=80e6)),
            ("ring8 stop_loss", PortfolioProblem(SyntheticModel(8, topology("ring", 8)), "stop_loss")),
            ("complete7 exceedance", PortfolioProblem(SyntheticModel(7, topology("complete", 7)), "exceedance")),
            ("ring28 exceedance", PortfolioProblem(SyntheticModel(28, topology("ring", 28)), "exceedance"))]


def main(args):
    from jointtail.backends import get_backend
    bes = {"numpy-fast": get_backend("numpy", engine="fast"), "numpy": get_backend("numpy"), "jax": get_backend("jax")}
    if args.backend != "all":
        bes = {k: v for k, v in bes.items() if k == args.backend}
    rows = []
    N = args.n
    for name, P in problems():
        row = {"problem": name, "K": P.K, "n": P.n, "paths": N, "rollout_paths_per_s": {}, "fit_seconds": {}, "first_call_seconds": {}}
        for lab, be in bes.items():
            pol = be.policy(P)
            pol.theta = np.random.default_rng(1).normal(0, 0.3, pol.d)
            t0 = time.process_time(); pol.rollout(N, seed=0); row["first_call_seconds"][lab] = time.process_time() - t0
            row["rollout_paths_per_s"][lab] = N / cpu_best(lambda: pol.rollout(N, seed=1))
            be.fit(P, N, seed=0)                                  # compile every shape of a fit
            row["fit_seconds"][lab] = cpu_best(lambda: be.fit(P, N, seed=2), reps=2)
        rows.append(row)
        log(name, row["rollout_paths_per_s"], row["fit_seconds"])
    out = {"meta": meta({k: b.info() for k, b in bes.items()}, clock="cpu", note="steady state (jit warm); first-call = compile + run"),
           "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bench_throughput.json").write_text(json.dumps(out, indent=1))
