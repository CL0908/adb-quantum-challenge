"""Multi-seed validation: rerun the three samplers on fresh seeds and report how often each 95% interval contains
the exact value (coverage), with a Wilson interval for that share, and the spread of relative errors.

The exact value is known for the two-country model, so this is a direct check that an interval means what it says.
A calibrated 95% interval covers in about 95% of runs; one run alone can miss.
"""
import time

import numpy as np

from . import rdpo, sampler
from .model import TARGETS

METHODS = ("mc", "exponential_twisting", "rdpo")


def _wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(c - h, 0.0)), float(min(c + h, 1.0))]


def _summary(runs, exact):
    """runs: list of {method: {target: stats}} -> {target: {method: summary}} and a pooled line per method."""
    by_target, pooled = {}, {}
    for m in METHODS:
        pooled[m] = {"covered": 0, "intervals": 0, "max_abs_rel_error": 0.0}
    for k in TARGETS:
        x = exact[k]
        by_target[k] = {}
        for m in METHODS:
            v = np.array([r[m][k]["value"] for r in runs])
            cov = np.array([r[m][k]["ci95"][0] <= x <= r[m][k]["ci95"][1] for r in runs])
            unrel = int(sum(not r[m][k].get("interval_reliable", True) for r in runs))
            err = np.abs(v - x) / x if x else np.full(len(v), np.nan)
            hw = np.array([(r[m][k]["ci95"][1] - r[m][k]["ci95"][0]) / 2 for r in runs]) / x if x else err
            n, c = len(runs), int(cov.sum())
            by_target[k][m] = {"runs": n, "covered": c, "coverage": c / n, "coverage_ci95": _wilson(c, n),
                               "median_abs_rel_error": float(np.median(err)), "max_abs_rel_error": float(err.max()),
                               "median_rel_half_width": float(np.median(hw)),
                               "unreliable_intervals": unrel}
            pooled[m]["covered"] += c
            pooled[m]["intervals"] += n
            pooled[m]["max_abs_rel_error"] = max(pooled[m]["max_abs_rel_error"], float(err.max()))
    for m, p in pooled.items():
        p["coverage"] = p["covered"] / p["intervals"]
        p["coverage_ci95"] = _wilson(p["covered"], p["intervals"])
    return by_target, pooled


def validate(md, exact, paths, first_seed, seeds, time_limit_s, first_run_s=None, log=None):
    """Run up to `seeds` fresh seeds (first_seed, first_seed+1, ...) while the next run still fits in time_limit_s.

    first_run_s: expected seconds for one run (e.g. the main run's sampling time), so the time guard also applies
    to the first seed.
    """
    t0 = time.perf_counter()
    runs, per_run, stopped = [], first_run_s, False
    for j in range(seeds):
        if per_run is not None and (time.perf_counter() - t0) + per_run > time_limit_s:
            stopped = True
            break
        ts = time.perf_counter()
        s = sampler.compare(md, exact, paths=paths, seed=first_seed + j)
        runs.append({"mc": s["mc"], "exponential_twisting": s["twist"],
                     "rdpo": rdpo.fit_and_estimate(md, exact, paths=paths, seed=first_seed + j)})
        dt = time.perf_counter() - ts
        per_run = dt if per_run is None else max(per_run, dt)
        if log:
            log.info("validation seed %d done in %.2f s", first_seed + j, dt)
    out = {"requested_seeds": int(seeds), "runs": len(runs),
           "seeds": [int(first_seed), int(first_seed + len(runs) - 1)] if runs else [],
           "paths_per_run": int(paths), "time_limit_s": float(time_limit_s), "stopped_by_time_limit": stopped,
           "definition": "coverage = share of runs whose 95% interval contains the exact value (about 0.95 when "
                         "calibrated); coverage_ci95 is a Wilson interval for that share; read it with "
                         "median_rel_half_width (interval half-width / exact value): a very wide interval covers "
                         "without being informative; seeds differ from the main run's seed"}
    if runs:
        out["targets"], out["pooled"] = _summary(runs, exact)
    out["seconds"] = time.perf_counter() - t0
    return out
