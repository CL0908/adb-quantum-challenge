"""Backend interface for the sampling engines behind `jointtail` (numpy and jax).

A *backend* turns a `src.rdpo.problem.PortfolioProblem` (source form: K independent Poisson sources with finite
capped-increment laws, one target functional f) into *policies* that can be rolled out, scored and trained.
Everything crossing the interface is a host numpy array, so the router never sees a device array.

Conventions (identical for every backend)
-----------------------------------------
* Loss unit: 2.5e6 US$ (`UNIT`). A country state is the code s = 2a + r, a in 0..4 (earthquake quarters), r in 0..1.
* A *path* is one term: sources k = 0..K-1 are visited in order, outcome v_k is drawn from q_k(. | state).
* `log_w` is log(p(path) / q(path)); the unbiased estimator of E[f] is mean(exp(log_w) * f).
* Randomness: `rollout(..., seed=int)` is reproducible per backend, but the streams differ between backends
  (numpy: PCG64 `Generator.random((N, 1))` once per source; jax: threefry `uniform(key, (N, K))`). Pass the same
  uniform matrix `U` of shape (N, K) to get the *same paths* (up to float rounding of the CDF comparison) on every
  backend: path k-th outcome = #{cumsum(q_k) < U[:, k]} clipped to V_k - 1.
* All floating point is float64 (jax: `jax_enable_x64`), needed for rare-event weights.

Objects
-------
`Rollout`       paths of a policy: payoff f, log-weights, terminal losses, optional recorded actions.
`Policy`        a trainable, table-driven policy (see `Policy` protocol).
`Backend`       factory: `policy`, `product`, `fit`, `estimate_with`, `info`.

Objective API used by the router / trainers (all return host arrays, any batch size, internally padded):
    policy.ce_objective(acts, coef)  -> (value, grad)   value = -sum_j coef_j log q~_theta(path_j)  (convex in theta)
    policy.mix_grad(acts, coef)      -> grad            sum_j coef_j grad log q_theta(path_j)  (mixture policy)
    policy.chi2_objective(roll)      -> (log M2, grad)  Renyi-2 / chi^2 surrogate: log M2 = log mean (w f)^2 and its
                                                        REINFORCE gradient from a recorded rollout
"""
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

UNIT = 2.5e6


@dataclass
class Rollout:
    """N simulated terms. All arrays are numpy, length N."""
    f: np.ndarray                          # target payoff f(path)
    log_w: np.ndarray                      # log likelihood ratio log(p/q)
    score: np.ndarray                      # multilevel score (total loss, or min of the pair losses)
    loss: Optional[np.ndarray] = None      # terminal portfolio loss, units of 2.5m (None if the engine omits it)
    loss_i: Optional[np.ndarray] = None    # terminal loss of pair[0]
    loss_j: Optional[np.ndarray] = None    # terminal loss of pair[1]
    acts: Optional[np.ndarray] = None      # (N, K) recorded outcomes, when record=True

    @property
    def w(self) -> np.ndarray:
        return np.exp(self.log_w)

    @property
    def g(self) -> np.ndarray:
        """Weighted payoff w * f (mean = unbiased estimate of E[f])."""
        return np.exp(self.log_w) * self.f

    @property
    def n(self) -> int:
        return len(self.f)


@dataclass
class Estimate:
    """Mean of g = w f from `reps` independent replications of n paths each."""
    mean: np.ndarray            # (reps,)
    var: np.ndarray             # (reps,) per-path sample variance of g
    n: int                      # paths per replication
    seconds: float = 0.0

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(self.var / self.n)

    @property
    def rel_var(self) -> np.ndarray:
        return self.var / np.maximum(self.mean, 1e-300) ** 2


@runtime_checkable
class Policy(Protocol):
    problem: Any            # PortfolioProblem
    theta: np.ndarray       # (d,) parameters (host)
    d: int

    def rollout(self, n: int, *, seed: Optional[int] = None, rng=None, U=None, record: bool = False) -> Rollout: ...
    def estimate(self, n: int, *, seed: int = 0, reps: int = 1) -> Estimate: ...
    def ce_objective(self, acts, coef, theta=None): ...
    def mix_grad(self, acts, coef, theta=None): ...
    def chi2_objective(self, roll: Rollout, theta=None): ...


@runtime_checkable
class Backend(Protocol):
    name: str               # "numpy" | "jax"
    device: str             # "cpu" | "gpu:0" ...

    def info(self) -> dict: ...
    def policy(self, problem, *, cfg=None, theta=None) -> Policy: ...
    def product(self, problem, *, eta=None, theta=None): ...
    def fit(self, problem, budget: int, *, seed: int = 0, cfg=None, theta0=None) -> dict: ...
    def estimate_with(self, problem, theta, budget: int, *, seed: int = 0, cfg=None) -> dict: ...


def chi2_from_rollout(roll: Rollout):
    """chi^2 estimate  E[g^2]/E[g]^2 - 1  and log M2 = log E[g^2] from a rollout."""
    g = roll.g
    mu, m2 = g.mean(), (g ** 2).mean()
    return (m2 / mu ** 2 - 1.0 if mu > 0 else np.inf), (np.log(m2) if m2 > 0 else -np.inf)
