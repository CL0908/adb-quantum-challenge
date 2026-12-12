"""NumPy backend: the Phase 2 table-driven engine (`src.rdpo.fast.FastPolicy`) behind the backend interface.

Two rollout engines, same law and (with the same uniforms) the same paths, weights and payoffs:
  engine="grouped"  default. Paths are grouped by their *local state* (codes of the touched countries, the other
                    ends of their edges, target progress), the conditional law is computed once per distinct state
                    and every path is drawn by one binary search in a stacked table of cumulative laws. This is the
                    rollout of `addons/rdpo_engine.py`, extended to return log-weights and terminal losses.
  engine="fast"     `FastPolicy.rollout` unchanged (N x V logits per source). Bit-for-bit the Phase 1/2 engine; it
                    does not return terminal losses (`Rollout.loss* = None`).
Training (`fit`) runs the unchanged `src.rdpo.train.rdpo_estimate`; with engine="grouped" only its rollouts are
swapped, so the trained policy, the estimator and its unbiasedness are those of the Phase 2 engine.
"""
import contextlib
import time

import numpy as np

from .interface import Estimate, Rollout, UNIT
from src.rdpo.fast import FastPolicy


# ------------------------------------------------------------------------------------------------
# grouped rollout (rdpo_engine.py of the teammate, returning log-weights and losses)
# ------------------------------------------------------------------------------------------------
def _law(pol, k, tabs, S, Lt, Li, Lj):
    """q_k(. | state) for the given states: the table lookups of FastPolicy.rollout for a non-frozen source."""
    P, plan, src = pol.P, pol.plan[k], pol.P.src[k]
    psi_t, chi_t, h_t = tabs
    pi, pj = P.pair
    newS = {i: pol.next[k][i][S[:, i]] for i in plan["sites"]}
    lg = src["logp"][None, :].repeat(len(S), 0)
    for i in plan["fsites"]:
        lg += psi_t[i][newS[i]] - psi_t[i][S[:, i]][:, None]
    for e in plan["edges"]:
        i, j = P.edges[e]
        si = newS[i] if i in newS else S[:, i][:, None]
        sj = newS[j] if j in newS else S[:, j][:, None]
        lg += chi_t[e][si, sj] - chi_t[e][S[:, i], S[:, j]][:, None]
    ht = h_t[pol.blk[k]]
    if pol.pair_target:
        Lin = pol.loss_tab[newS[pi]] if pi in newS else Li[:, None]
        Ljn = pol.loss_tab[newS[pj]] if pj in newS else Lj[:, None]
        lg += ht[Lin, Ljn] - ht[Li, Lj][:, None]
    else:
        dL = sum(pol.loss_tab[newS[i]] - pol.loss_tab[S[:, i]][:, None] for i in plan["sites"])
        lg += ht[Lt[:, None] + dL] - ht[Lt][:, None]
    lg -= lg.max(1, keepdims=True)
    qt = np.exp(lg); qt /= qt.sum(1, keepdims=True)
    return (1 - pol.alpha) * qt + pol.alpha * src["p"][None, :]


def grouped_rollout(pol, N, rng=None, record=False, U=None, grad=None):
    """Same contract and same random stream as `FastPolicy.rollout`; returns the dict of FastPolicy plus
    log_w, Lt, Li, Lj."""
    P = pol.P
    S, Lt, Li, Lj = pol._init_state(N)
    logw = np.zeros(N)
    acts = np.zeros((N, P.K), dtype=np.int64) if record else None
    pi, pj = P.pair
    tabs = pol._tables()
    for k in range(P.K):
        plan, src = pol.plan[k], P.src[k]
        V = len(src["p"])
        u = rng.random((N, 1))[:, 0] if U is None else U[:, k]
        if plan["frozen"]:
            v = np.minimum(np.searchsorted(np.cumsum(src["p"]), u), V - 1)
        else:
            ends = sorted({i for e in plan["edges"] for i in P.edges[e]} | set(plan["sites"]))
            key = np.zeros(N, dtype=np.int64)
            for i in ends:
                key = key * 10 + S[:, i]
            key = (key * (P.F + 1) + Li) * (P.F + 1) + Lj if pol.pair_target else key * (P.Lmax + 1) + Lt
            _, rep, inv = np.unique(key, return_index=True, return_inverse=True)
            inv = inv.reshape(-1)
            q = _law(pol, k, tabs, S[rep], Lt[rep], Li[rep], Lj[rep])
            cdf = q.cumsum(1)
            cdf[:, -1] = np.maximum(cdf[:, -1], 1.0)
            v = np.minimum(np.searchsorted((cdf + np.arange(len(rep))[:, None]).ravel(), inv + u) - inv * V, V - 1)
            logw += src["logp"][v] - np.log(q[inv, v])
        for i in plan["sites"]:
            new = pol.next[k][i][S[:, i], v]
            Lt += pol.loss_tab[new] - pol.loss_tab[S[:, i]]
            S[:, i] = new
        if pi in plan["sites"]:
            Li = pol.loss_tab[S[:, pi]]
        if pj in plan["sites"]:
            Lj = pol.loss_tab[S[:, pj]]
        if record:
            acts[:, k] = v
    return {"f": P.payoff_from(Lt, Li, Lj), "w": np.exp(logw), "log_w": logw, "score": P.score_from(Lt, Li, Lj),
            "acts": acts, "Lt": Lt, "Li": Li, "Lj": Lj}


class GroupedPolicy(FastPolicy):
    """FastPolicy whose rollout is `grouped_rollout` (used inside `rdpo_estimate` through `use_policy_class`)."""

    def rollout(self, N, rng=None, record=False, grad=None, U=None):
        return grouped_rollout(self, N, rng, record=record, U=U)


def _source_warm_start(pol):
    """`src.rdpo.train._warm_start` with the twist optimised on the *source laws already in memory*
    (`_best_twist_sources`). The original, for model-built problems, rebuilds every source from the model
    (matrix exponentials, ~15 times) inside the charged time: ~40-60% of an RDPO fit on the benchmark and ring /
    complete problems. Same objective (eta T - Lambda(eta)), same bounded scalar search, so the same eta* to the
    optimiser tolerance; the estimator is unbiased for any eta (it only initialises theta)."""
    from src.rdpo.train import _best_twist_sources
    P = pol.P
    if P.target in ("exceedance", "stop_loss"):
        eta = _best_twist_sources(P)
        for b in range(getattr(pol, "stages", 1)):
            pol.theta[pol.off_h + b * pol.G] = eta * P.T
        return eta
    return None


@contextlib.contextmanager
def use_policy_class(cls, fast_warm_start=True):
    """Temporarily make `src.rdpo.train.rdpo_estimate` build `cls` (a FastPolicy subclass) instead of FastPolicy
    and (optionally) use the in-memory warm start. Not thread-safe (process-local); restored on exit."""
    import src.rdpo.fast as F
    import src.rdpo.train as T
    old, old_ws = F.FastPolicy, T._warm_start
    F.FastPolicy = cls
    if fast_warm_start:
        T._warm_start = _source_warm_start
    try:
        yield
    finally:
        F.FastPolicy, T._warm_start = old, old_ws


PHASE2_CE_ESS = 0.25


def default_cfg(target):
    """Phase 1 final configuration plus the Phase 2 refit rule: at the target level, keep refitting until a batch's
    weight ESS is >= 1/4 of the batch (found on the QCentroid Platform, where 1 seed in 50 of the solver's sampler
    stopped on a fit dominated by a few heavy paths; on the benchmark's joint-exhaustion cells it halves the RMSE)."""
    from dataclasses import replace
    from src.rdpo.experiments_v2 import final_config
    return replace(final_config(target), ce_ess=PHASE2_CE_ESS)


def _make_rng(seed, rng):
    return rng if rng is not None else np.random.default_rng(seed)


def estimate_fixed(draw, K, budget, rng, *, qmc=True, n_scrambles=8, batch=2 ** 16):
    """Unbiased estimate of E[f] from `budget` paths of a FIXED policy (no training). `draw(n, rng, U)` returns the
    weighted payoffs g = w f of n paths (U: optional (n, K) uniforms). Same estimator as stage 3 of
    `rdpo_estimate`: one randomized-QMC block (scrambled Sobol, variance estimated between scrambles) plus iid
    batches; combined with weights fixed in advance; Student-t interval with Welch-Satterthwaite dof."""
    from scipy.stats import qmc as _qmc, t as _t
    strata = []                                   # (n, sum, var_of_sum, dof)
    used = 0
    if qmc and budget >= n_scrambles * 64:
        m = int(np.floor(np.log2(budget / n_scrambles)))
        means = np.array([draw(2 ** m, rng, _qmc.Sobol(d=K, scramble=True, seed=rng).random(2 ** m)).mean()
                          for _ in range(n_scrambles)])
        n = n_scrambles * 2 ** m
        strata.append((n, n * means.mean(), n ** 2 * means.var(ddof=1) / n_scrambles, n_scrambles - 1)); used = n
    while used < budget:
        n = min(batch, budget - used)
        g = draw(n, rng, None)
        strata.append((n, g.sum(), n * g.var(ddof=1) if n > 1 else 0.0, max(n - 1, 1))); used += n
    n_tot = sum(st[0] for st in strata)
    est = sum(st[1] for st in strata) / n_tot
    contrib = [st[2] / n_tot ** 2 for st in strata]
    var = sum(contrib)
    se = float(np.sqrt(var))
    den = sum(c ** 2 / st[3] for c, st in zip(contrib, strata))
    dof = var ** 2 / den if den > 0 else float("inf")
    zq = float(_t.ppf(0.975, dof)) if np.isfinite(dof) and var > 0 else 1.96
    return {"estimate": float(est), "se": se, "ci": (float(est - zq * se), float(est + zq * se)), "dof": float(dof),
            "paths_used": int(used)}


# ------------------------------------------------------------------------------------------------
class NumpyPolicy:
    """Policy protocol around a FastPolicy / GroupedPolicy instance."""

    def __init__(self, problem, cfg=None, theta=None, engine="grouped"):
        self.problem = problem
        self.cfg = cfg if cfg is not None else default_cfg(problem.target)
        self.engine = engine
        cls = GroupedPolicy if engine == "grouped" else FastPolicy
        c = self.cfg
        self.pol = cls(problem, c.alpha, c.edge_features, c.relevance, value=c.value, stages=c.stages)
        if theta is not None:
            self.theta = theta
        self.d = self.pol.d

    @property
    def theta(self):
        return self.pol.theta

    @theta.setter
    def theta(self, th):
        th = np.asarray(th, float)
        assert th.shape == (self.pol.d,), (th.shape, self.pol.d)
        self.pol.theta = th.copy()

    def _with_theta(self, theta):
        if theta is not None:
            self.theta = theta

    def rollout(self, n, *, seed=None, rng=None, U=None, record=False):
        out = self.pol.rollout(n, _make_rng(seed, rng), record=record, U=U)
        lw = out["log_w"] if "log_w" in out else np.log(out["w"])
        return Rollout(f=out["f"], log_w=lw, score=out["score"], loss=out.get("Lt"), loss_i=out.get("Li"),
                       loss_j=out.get("Lj"), acts=out["acts"])

    def estimate(self, n, *, seed=0, reps=1, chunk=2 ** 17):
        t0 = time.perf_counter()
        means, varis = [], []
        for r in range(reps):
            rng = np.random.default_rng([seed, r])
            s = s2 = 0.0
            left = n
            while left > 0:
                m = min(left, chunk)
                g = self.rollout(m, rng=rng).g
                s += g.sum(); s2 += (g ** 2).sum(); left -= m
            mu = s / n
            means.append(mu); varis.append(max(s2 / n - mu ** 2, 0.0) * n / max(n - 1, 1))
        return Estimate(np.array(means), np.array(varis), n, time.perf_counter() - t0)

    # ---- objectives -----------------------------------------------------------------------------
    def ce_objective(self, acts, coef, theta=None):
        self._with_theta(theta)
        comp = self.pol.compile(np.asarray(acts))
        return self.pol.ce_from(comp, self.pol.aggregate(comp, np.asarray(coef, float)))

    def mix_grad(self, acts, coef, theta=None):
        self._with_theta(theta)
        comp = self.pol.compile(np.asarray(acts))
        return self.pol.mix_from(comp, self.pol.aggregate(comp, np.asarray(coef, float)))

    def chi2_objective(self, roll, theta=None):
        self._with_theta(theta)
        g = roll.g
        b = len(g)
        m2 = float((g ** 2).mean())
        if m2 <= 0.0:                         # no path reached the target: the objective is undefined, no direction
            return float("-inf"), np.zeros(self.d)
        coef = (g ** 2 / m2 - 1) / b
        return float(np.log(m2)), -self.mix_grad(roll.acts, coef)


class NumpyProduct:
    """Product-form (state-independent) sampler: exponential twist or fitted source tilt (`src.rdpo.tilt`)."""

    def __init__(self, problem, eta=None, theta=None):
        from src.rdpo.tilt import TiltSampler
        from src.rdpo.train import _best_twist_sources
        self.problem = problem
        self.S = TiltSampler(problem)
        if theta is not None:
            self.S.set_theta(theta)
            self.eta = None
        else:
            self.eta = (_best_twist_sources(problem) if problem.target in ("exceedance", "stop_loss") else 0.0) \
                if eta is None else eta
            self.S.set_theta(self.S.twist_theta(self.eta))

    @property
    def theta(self):
        return self.S.theta.copy()

    def rollout(self, n, *, seed=None, rng=None, U=None, record=False):
        assert U is None, "the product sampler draws its own uniforms"
        o = self.S.sample(n, _make_rng(seed, rng), record=record)
        return Rollout(f=o["f"], log_w=np.log(o["w"]), score=o["score"],
                       acts=None if o["acts"] is None else o["acts"].T.astype(np.int64))

    def estimate(self, n, *, seed=0, reps=1, chunk=2 ** 16):
        t0 = time.perf_counter()
        means, varis = [], []
        for r in range(reps):
            rng = np.random.default_rng([seed, r])
            s = s2 = 0.0; left = n
            while left > 0:
                m = min(left, chunk)
                o = self.S.sample(m, rng); g = o["w"] * o["f"]
                s += g.sum(); s2 += (g ** 2).sum(); left -= m
            mu = s / n
            means.append(mu); varis.append(max(s2 / n - mu ** 2, 0.0) * n / max(n - 1, 1))
        return Estimate(np.array(means), np.array(varis), n, time.perf_counter() - t0)


class NumpyBackend:
    name = "numpy"
    device = "cpu"

    def __init__(self, engine="grouped"):
        assert engine in ("grouped", "fast")
        self.engine = engine

    def info(self):
        import platform, scipy
        return {"backend": "numpy", "engine": self.engine, "device": "cpu", "numpy": np.__version__,
                "scipy": scipy.__version__, "python": platform.python_version()}

    def policy(self, problem, *, cfg=None, theta=None):
        return NumpyPolicy(problem, cfg, theta, self.engine)

    def product(self, problem, *, eta=None, theta=None):
        return NumpyProduct(problem, eta, theta)

    def _cls(self):
        return GroupedPolicy if self.engine == "grouped" else FastPolicy

    def fit(self, problem, budget, *, seed=0, cfg=None, theta0=None, rng=None):
        """Full RDPO estimate (training + estimation), everything inside `budget` paths. Returns the dict of
        `rdpo_estimate` plus `seconds`."""
        from dataclasses import replace
        from src.rdpo.train import rdpo_estimate
        cfg = cfg if cfg is not None else default_cfg(problem.target)
        if theta0 is not None:
            cfg = replace(cfg, theta0=np.asarray(theta0, float))
        t0 = time.perf_counter()
        with use_policy_class(self._cls(), fast_warm_start=self.engine == "grouped"):
            out = rdpo_estimate(problem, int(budget), _make_rng(seed, rng), cfg)
        out["seconds"] = time.perf_counter() - t0
        return out

    def estimate_with(self, problem, theta, budget, *, seed=0, cfg=None, rng=None, policy=None):
        """Estimation only with a fixed (cached) policy: no warm start, no training, and, when `policy` (a built
        handle from `self.policy(problem, cfg, theta)`) is passed, no table construction either. The policy is fixed
        before any path is drawn, so the estimate is unbiased; the whole budget is spent on the estimator."""
        t0 = time.perf_counter()
        cfg = cfg if cfg is not None else default_cfg(problem.target)
        pol = policy if policy is not None else self.policy(problem, cfg=cfg, theta=theta)
        rng = _make_rng(seed, rng)
        out = estimate_fixed(lambda n, r, U: pol.rollout(n, rng=r, U=U).g, problem.K, int(budget), rng, qmc=cfg.qmc,
                             n_scrambles=cfg.n_scrambles)
        out.update({"theta": np.asarray(pol.theta).tolist(), "seconds": time.perf_counter() - t0})
        return out
