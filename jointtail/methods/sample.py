"""Sampling estimators (reuse of the Phase 1 code): plain Monte Carlo, scrambled Sobol (RQMC), exponential twisting
(the fast product-form sampler of src/rdpo/tilt.py) and RDPO (Phase 2 table-driven engine, training charged)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.rdpo.problem import PortfolioProblem
from src.rdpo.train import rdpo_estimate, RDPOConfig
from src.rdpo.experiments_v2 import final_config
from src.rdpo.tilt import TiltSampler, tilt_estimate, _best_twist_sources

SAMPLERS = ("mc", "sobol", "twist", "rdpo")
THRESHOLD_ONLY = ("twist",)
DEFAULT_PATHS = 65536


@dataclass
class Budget:
    paths: int = DEFAULT_PATHS            # simulated terms (training included) for sampling methods
    seconds: Optional[float] = None       # wall-clock budget for sampling (overrides paths when given)
    exact_seconds: float = 60.0           # largest exact computation the router will start

    @classmethod
    def coerce(cls, b) -> "Budget":
        if b is None:
            return cls()
        if isinstance(b, Budget):
            return b
        if isinstance(b, (int, float)):
            return cls(paths=int(b))
        if isinstance(b, dict):
            known = {"paths", "seconds", "exact_seconds"}
            if set(b) - known:
                raise ValueError(f"unknown budget field(s) {sorted(set(b) - known)}")
            return cls(paths=int(b.get("paths", DEFAULT_PATHS)),
                       seconds=None if b.get("seconds") is None else float(b["seconds"]),
                       exact_seconds=float(b.get("exact_seconds", 60.0)))
        raise ValueError(f"cannot read a budget from {b!r}")

    def to_dict(self):
        return {"paths": self.paths, "seconds": self.seconds, "exact_seconds": self.exact_seconds}


def backend_hook(name="numpy"):
    """Optional accelerator hook (jointtail.backends.get_backend); None when absent -> the numpy engine below."""
    try:
        from jointtail.backends import get_backend  # type: ignore
        return get_backend(name)
    except Exception:
        return None


def gpu_present():
    b = backend_hook("jax")
    return bool(b is not None and (getattr(b, "is_gpu", False) or getattr(b, "device", "") == "gpu"))


def wilson(k, n, z=1.96):
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _indicator(target):
    return target in ("exceedance", "joint_attachment", "joint_exhaustion")


def _rng(seed):
    return np.random.default_rng(seed)


def _run_one(prob, how, paths, seed):
    rng = _rng(seed)
    if how in ("mc", "sobol"):
        r = rdpo_estimate(prob, paths, rng, RDPOConfig(engine="fast", warm_start=False, ce=False, pg=False, qmc=(how == "sobol")))
        return {"estimate": r["estimate"], "ci": tuple(r["ci"]), "paths": int(r["paths_used"]), "se": r["se"],
                "extra": {"dof": r["dof"]}}
    if how == "rdpo":
        from jointtail.backends.numpy_backend import default_cfg
        r = rdpo_estimate(prob, paths, rng, default_cfg(prob.target))
        return {"estimate": r["estimate"], "ci": tuple(r["ci"]), "paths": int(r["paths_used"]), "se": r["se"],
                "extra": {"n_params": r["n_params"], "ce_iters": r["ce_iters"], "pg_steps": r["pg_steps"],
                          "reached_level": r["reached_level"], "eta_warm": r["eta_warm"]}}
    if how == "twist":
        r = tilt_estimate(prob, rng, paths=paths, fit=False)
        return {"estimate": r["estimate"], "ci": tuple(r["ci"]), "paths": int(r["paths_used"]), "se": r["se"],
                "extra": {"rho2": r["rho2"], "eta": r["eta0"], "seconds_per_path": r["tau"]}}
    raise ValueError(f"unknown sampler {how!r}; choose from {SAMPLERS}")


def estimate(prob: PortfolioProblem, how: str, budget: Budget, seed: int = 0):
    """One sampled estimate of E[f] for the problem's target. Returns dict(estimate, ci, paths, se, extra)."""
    if how not in SAMPLERS:
        raise ValueError(f"unknown sampler {how!r}; choose from {SAMPLERS}")
    if how == "twist" and prob.target not in ("exceedance", "stop_loss"):
        raise ValueError("exponential twisting applies to threshold targets (exceedance, stop_loss)")
    t0 = time.perf_counter()
    if budget.seconds is not None:
        if how == "twist":
            r = tilt_estimate(prob, _rng(seed), seconds=budget.seconds, fit=False)
            out = {"estimate": r["estimate"], "ci": tuple(r["ci"]), "paths": int(r["paths_used"]), "se": r["se"],
                   "extra": {"rho2": r["rho2"], "eta": r["eta0"], "seconds_per_path": r["tau"]}}
        else:                                           # pilot (charged, discarded) to convert seconds into paths
            n0 = 4096
            _run_one(prob, how, n0, seed + 7919)
            tau = (time.perf_counter() - t0) / n0
            n = int(max(n0, 0.9 * (budget.seconds - (time.perf_counter() - t0)) / tau))
            out = _run_one(prob, how, n, seed)
            out["extra"]["seconds_per_path_pilot"] = tau
    else:
        out = _run_one(prob, how, int(budget.paths), seed)
    est, (lo, hi) = out["estimate"], out["ci"]
    if prob.target != "expected_loss" or True:
        out["ci"] = (max(lo, 0.0), min(hi, 1.0) if _indicator(prob.target) else hi)      # these targets are >= 0 (and <= 1)
        est, (lo, hi) = out["estimate"], out["ci"]
    if _indicator(prob.target) and est == 0.0 and hi == 0.0:      # no hit: the normal interval is degenerate
        out["ci"] = (0.0, min(1.0, 3.0 / max(out["paths"], 1)))
        out["extra"]["warning"] = "no path reached the event; upper bound = rule of three"
    out["extra"]["rel_se"] = float(out["se"] / abs(est)) if est else None
    return out


# ----------------------------------------------------------------------------------------------------
# state sampler: draws full terminal states (for contingency, quantiles, attribution)
# ----------------------------------------------------------------------------------------------------
class StateSampler(TiltSampler):
    """TiltSampler that returns the terminal (a, r) of every country, the likelihood ratios and the fired sources."""

    def __init__(self, prob, eta=0.0):
        super().__init__(prob, "twist")
        self.set_theta(self.twist_theta(eta))
        self.nz = [np.zeros(len(s["p"]), bool) for s in prob.src]
        for k, s in enumerate(prob.src):
            for _, inc in list(s["da"]) + list(s["dr"]):
                self.nz[k] |= np.asarray(inc) > 0

    def states(self, N, rng, fired=False):
        P, K = self.P, self.K
        A = np.zeros((P.n, N), dtype=np.int16); R = np.zeros((P.n, N), dtype=np.int16)
        logw = np.zeros(N)
        F = np.zeros((K, N), bool) if fired else None
        U = rng.random((K, N))
        for k in range(K):
            v = np.searchsorted(self.cdf[k], U[k])
            np.minimum(v, self.Vk[k] - 1, out=v)
            logw += self.lr[k][v]
            for i, inc in self.inc_a[k]:
                A[i] += inc[v]
            for i, inc in self.inc_r[k]:
                R[i] += inc[v]
            if fired:
                F[k] = self.nz[k][v]
        np.minimum(A, 4, out=A); np.minimum(R, 1, out=R)
        return A, R, np.exp(logw), F


def loss_samples(spec, N, seed):
    """N plain-MC draws of the total term loss in loss units (int array)."""
    prob = spec.to_problem(target="expected_loss")
    S = StateSampler(prob, 0.0)
    rng = _rng(seed)
    out = []
    left = N
    while left > 0:
        n = min(left, 32768)
        A, R, _, _ = S.states(n, rng)
        out.append((prob.a_u * A.astype(np.int64) + prob.r_u * R).sum(0))
        left -= n
    return np.concatenate(out)


def quantile_ci(sorted_x, p, z=1.96):
    """Order-statistic confidence interval of the p-quantile (distribution-free)."""
    n = len(sorted_x)
    lo = int(max(math.floor(n * p - z * math.sqrt(n * p * (1 - p))) - 1, 0))
    hi = int(min(math.ceil(n * p + z * math.sqrt(n * p * (1 - p))), n - 1))
    return float(sorted_x[lo]), float(sorted_x[hi])


def twist_eta(prob):
    return _best_twist_sources(prob) if prob.target in ("exceedance", "stop_loss") else 0.0
