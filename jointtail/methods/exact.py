"""Exact engines (reuse of the Phase 1 code): pair reduction, dense enumeration, junction (frontier variable
elimination) and the tilted MPS.

All loss-based engines expose the same small interface:  exceedance(T), stop_loss(T), expected_loss(), quantile(p)
(T in US$, quantile in US$ on the engine's loss grid) plus `info` (diagnostics). `ExactInfeasible` is raised when an
engine is not applicable or would exceed its budget; the router then falls through to the next one.
"""
from __future__ import annotations

import math
import time

import numpy as np

from src.rdpo.problem import PortfolioProblem, UNIT
from src.tensor.junction import junction_solve, pair_law, best_order, frontier_width
from src.tensor.synthetic import dense_term_distribution

A_OF, R_OF = np.arange(10) // 2, np.arange(10) % 2
MAX_DENSE_N = 6
MAX_JUNCTION_WIDTH = 4
JUNCTION_SEC_PER_UNIT = 4e-8            # measured: seconds ~ 4e-8 * edges * 10^(width+1) * (Tc + 1)
# Optional cap on a junction solve's working memory (MB); None = no cap. The solve holds about three float64 tables of
# 10^(width+1) x (Tc+1) entries (measured: 525 MB traced for width 4, 226 loss bins). A memory-limited host (the
# QCentroid executor has 512 MB) sets it; a solve over the cap raises ExactInfeasible and the router samples instead.
MAX_JUNCTION_MB = None
MPS_MAX_BOND = 128


class ExactInfeasible(Exception):
    pass


class Beyond(Exception):
    """The requested level lies beyond the loss range this law covers."""


# ----------------------------------------------------------------------------------------------------
class LossLaw:
    """Law of the total term loss on the grid of `unit` US$: exact pmf below Tc, overflow mass O = Pr(L >= Tc) and
    the first moment M = E[(L - Tc)+] of the overflow. Everything is a sum of non-negative terms."""

    def __init__(self, pmf, overflow=0.0, moment=0.0, unit=UNIT):
        self.pmf = np.asarray(pmf, float)
        self.O, self.M, self.unit = float(overflow), float(moment), unit
        self.Tc = len(self.pmf)
        self.l = np.arange(self.Tc, dtype=float)

    @property
    def max_covered(self):
        return (self.Tc - 1) * self.unit

    def exceedance(self, T):
        t = T / self.unit
        if t > self.Tc - 1 + 1e-9:
            if self.O == 0.0:                   # the pmf covers the whole support
                return 0.0
            raise Beyond
        return float(self.pmf[self.l > t + 1e-9].sum() + self.O)

    def stop_loss(self, T):
        t = T / self.unit
        if t > self.Tc - 1 + 1e-9:
            if self.O == 0.0:
                return 0.0
            raise Beyond
        return float(((self.l - t).clip(min=0) @ self.pmf + self.M + self.O * (self.Tc - t)) * self.unit)

    def expected_loss(self):
        return float((self.l @ self.pmf + self.M + self.O * self.Tc) * self.unit)

    def quantile(self, p):
        """Smallest grid loss (US$) l with Pr(L <= l) >= p."""
        c = np.cumsum(self.pmf)
        if c[-1] < p - 1e-13:
            raise Beyond
        return float(np.searchsorted(c, p - 1e-13) * self.unit)

    def cdf_points(self):
        return self.l * self.unit, np.cumsum(self.pmf)


# ----------------------------------------------------------------------------------------------------
# pair reduction (any pool size): joint law of two countries, marginals, expected loss
# ----------------------------------------------------------------------------------------------------
def _pair_law_general(prob, i, j):
    """Pair reduction for sources of any footprint (event tables); same algorithm as PortfolioProblem.exact_pair."""
    dist = np.zeros((10, 10)); dist[0, 0] = 1.0
    for src in prob.src:
        if i not in src["sites"] and j not in src["sites"]:
            continue
        new = np.zeros((10, 10))
        for v, pv in enumerate(src["p"]):
            if pv == 0:
                continue
            codes = []
            for site in (i, j):
                da = sum(inc[v] for s, inc in src["da"] if s == site)
                dr = sum(inc[v] for s, inc in src["dr"] if s == site)
                codes.append(2 * np.minimum(A_OF + da, 4) + np.minimum(R_OF + dr, 1))
            np.add.at(new, (codes[0][:, None].repeat(10, 1), codes[1][None, :].repeat(10, 0)), pv * dist)
        dist = new
    return dist


def pair_codes(spec, i, j):
    """Exact 10x10 joint law of the terminal codes (2a + r) of countries i, j."""
    prob = spec.to_problem(target="expected_loss")
    if hasattr(prob.model, "custom_sources"):
        return _pair_law_general(prob, i, j)
    return pair_law(prob, (i, j))


def country_laws(spec):
    """Exact marginal law (10 codes) of every country's term state (pair reduction with a neighbour)."""
    out = []
    for i in range(spec.n):
        j = 1 if i == 0 else 0
        out.append(pair_codes(spec, i, j).sum(1))
    return out


def loss_of_codes(spec):
    a_u = round(spec.eq_limit / 4 / UNIT); r_u = round(spec.rain_limit / UNIT)
    return (a_u * A_OF + r_u * R_OF) * UNIT


def expected_loss_exact(spec):
    """E[L] = sum of the countries' expected losses (marginals are exact and cheap for any n)."""
    L = loss_of_codes(spec)
    per = [float(m @ L) for m in country_laws(spec)]
    return float(sum(per)), per


def pair_value(spec, q):
    """Joint attachment / exhaustion of a pair: exact for any pool size."""
    i, j = spec.index(q.pair[0]), spec.index(q.pair[1])
    d = pair_codes(spec, i, j)
    L = loss_of_codes(spec)
    if q.type == "joint_attachment":
        return float(d[np.ix_(L > 0, L > 0)].sum())
    F = np.isclose(L, spec.full_limit)
    return float(d[np.ix_(F, F)].sum())


# ----------------------------------------------------------------------------------------------------
# loss engines
# ----------------------------------------------------------------------------------------------------
def dense_law(prob: PortfolioProblem):
    if hasattr(prob.model, "custom_sources"):
        return prob._dense_from_sources()
    return dense_term_distribution(prob.model).reshape(-1)


class DenseEngine:
    name = "dense"

    def __init__(self, spec):
        if spec.n > MAX_DENSE_N:
            raise ExactInfeasible(f"dense enumeration is limited to {MAX_DENSE_N} countries")
        t0 = time.perf_counter()
        self.spec, self.prob = spec, spec.to_problem(target="expected_loss")
        n = spec.n
        self.P = dense_law(self.prob)
        idx = np.arange(10 ** n)
        self.digits = np.stack([(idx // 10 ** (n - 1 - i)) % 10 for i in range(n)], 1)
        a, r = self.digits // 2, self.digits % 2
        self.Ls = self.prob.site_loss(a, r)                       # (10^n, n) loss units per country
        self.Ltot = self.Ls.sum(1)
        pmf = np.bincount(self.Ltot, weights=self.P, minlength=self.prob.Lmax + 1)
        self.law = LossLaw(pmf)
        self.info = {"states": int(10 ** n), "total_mass": float(self.P.sum()), "build_seconds": time.perf_counter() - t0}

    def exceedance(self, T): return self.law.exceedance(T)
    def stop_loss(self, T): return self.law.stop_loss(T)
    def expected_loss(self): return self.law.expected_loss()
    def quantile(self, p): return self.law.quantile(p)


class JunctionEngine:
    name = "junction"

    def __init__(self, spec, exact_seconds=60.0):
        model = spec.to_model()
        edges = [tuple(sorted(e)) for e in model.edges]
        if hasattr(model, "custom_sources") and any(len(set(s["sites"])) > 2 for s in model.custom_sources):
            raise ExactInfeasible("event footprints of more than two countries are not supported by the junction solver")
        self.spec = spec
        self.order = best_order(spec.n, edges)
        self.width = frontier_width(spec.n, edges, self.order)
        self.n_edges = len(edges)
        if self.width > MAX_JUNCTION_WIDTH:
            raise ExactInfeasible(f"frontier width {self.width} > {MAX_JUNCTION_WIDTH}")
        self.exact_seconds = exact_seconds
        self.law = None
        self.max_units = int(round(spec.max_loss / UNIT))
        self.info = {"frontier_width": self.width, "edges": self.n_edges, "solves": 0}

    def estimate_seconds(self, tc):
        return JUNCTION_SEC_PER_UNIT * max(self.n_edges, 1) * 10 ** (self.width + 1) * (tc + 1)

    def check_memory(self, tc):
        mb = junction_mb(self.width, tc)
        if MAX_JUNCTION_MB is not None and mb > MAX_JUNCTION_MB:
            raise ExactInfeasible(f"junction solve would need ~{mb:.0f} MB (> {MAX_JUNCTION_MB:.0f} MB)")

    def ensure(self, units):
        units = int(min(max(math.ceil(units - 1e-9), 1), self.max_units))
        if self.law is not None and self.law.Tc - 1 >= units:
            return self.law
        if self.estimate_seconds(units + 1) > self.exact_seconds:
            raise ExactInfeasible(f"junction solve would take ~{self.estimate_seconds(units + 1):.0f}s (> {self.exact_seconds:.0f}s)")
        self.check_memory(units + 1)
        prob = self.spec.to_problem(target="exceedance", threshold=units * UNIT)
        r = junction_solve(prob, self.order)
        self.law = LossLaw(r["pmf"], r["overflow_mass"], r["overflow_moment"])
        self.info["solves"] += 1
        self.info["solve_seconds"] = self.info.get("solve_seconds", 0.0) + r["seconds"]
        self.info["loss_bins"] = int(self.law.Tc)
        return self.law

    def exceedance(self, T): return self.ensure(T / UNIT).exceedance(min(T, self.spec.max_loss))
    def stop_loss(self, T): return self.ensure(T / UNIT).stop_loss(min(T, self.spec.max_loss)) if T < self.spec.max_loss else 0.0

    def expected_loss(self):
        return self.ensure(self.max_units).expected_loss()

    def quantile(self, p):
        units = max(8, int(2 * self.spec.n * 4))
        while True:
            law = self.ensure(units)
            try:
                return law.quantile(p)
            except Beyond:
                if units >= self.max_units:
                    return law.quantile(p)
                units *= 2


def junction_mb(width, tc):
    """Working memory (MB) of a junction solve with frontier width `width` and `tc` loss bins."""
    return 3 * 8 * 10 ** (width + 1) * (tc + 1) / 2 ** 20


def cut_width(n, edges, order):
    """Largest number of edges crossing a cut of the site order."""
    pos = {v: t for t, v in enumerate(order)}
    best = 0
    for c in range(1, n):
        best = max(best, sum(1 for i, j in edges if min(pos[i], pos[j]) < c <= max(pos[i], pos[j])))
    return best


def _with_timeout(seconds, fn):
    """Run fn(); raise ExactInfeasible after `seconds` (SIGALRM, main thread only; elsewhere the check between edges applies)."""
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        return fn()

    def handler(signum, frame):
        raise ExactInfeasible(f"MPS build exceeded {seconds:.0f}s")
    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


MPS_MAX_CUT = 10
MPS_SECONDS = 20.0


class MPSEngine:
    """Tilted matrix-product state (src/tensor/mps.py) with the data gauge of src/realdata/carec_pool.py; sites are
    re-ordered by the junction solver's elimination order (small cut width). Pointwise targets only."""
    name = "mps"

    def __init__(self, spec, exact_seconds=60.0, max_bond=MPS_MAX_BOND, tol=1e-12):
        if spec.events is not None:
            raise ExactInfeasible("MPS needs a tier-based pool (not an event table)")
        from src.tensor.mps import MPS
        t0 = time.perf_counter()
        model0 = spec.to_model()
        edges0 = [tuple(sorted(e)) for e in model0.edges]
        order = best_order(spec.n, edges0)
        cw = cut_width(spec.n, edges0, order)
        if cw > MPS_MAX_CUT:
            raise ExactInfeasible(f"cut width {cw} > {MPS_MAX_CUT}: MPS bond dimension would exceed budget")
        exact_seconds = min(exact_seconds, MPS_SECONDS)
        self.spec = spec.reordered(order)
        m = self.model = self.spec.to_model()
        from jointtail.spec import JointModel
        ind = JointModel(m.n, [], rain_mult=m.rain_mult, years=m.years, eq_limit=m.eq_limit, rain_limit=m.rain_limit,
                         tails=m.tails, rain_p=m.rain_p)
        g = [1.0 / np.maximum(ind.single_kernel(i)[0], 1e-300) for i in range(m.n)]

        def build():
            psi = MPS.product(m.n); psi.gauge = g
            for i in range(m.n):
                psi.T[i] = psi.T[i] * g[i][None, :, None]
                psi.apply_single(i, (m.single_kernel(i) / g[i][:, None]) * g[i][None, :])
            for (i, j) in sorted(m.edges):
                gij = np.kron(g[i], g[j])
                psi.apply_pair(i, j, (m.pair_kernel(i, j) / gij[:, None]) * gij[None, :], tol)
                if max(psi.bond_dims) > max_bond:
                    raise ExactInfeasible(f"MPS bond dimension exceeded {max_bond}")
            return psi
        psi = _with_timeout(exact_seconds, build)
        self.psi = psi
        self.exact_seconds = exact_seconds
        self.info = {"bond_dim": int(max(psi.bond_dims)), "build_seconds": time.perf_counter() - t0, "tol": tol}
        self._cache = {}

    def _t(self, T):
        from src.tensor.mps import targets_from_mps
        key = round(T, 3)
        if key not in self._cache:
            self._cache[key] = targets_from_mps(self.model, self.psi, T)
        return self._cache[key]

    def exceedance(self, T): return self._t(T)["exceedance_prob"]
    def stop_loss(self, T): return self._t(T)["stop_loss"]
    def expected_loss(self): return self._t(0.0)["expected_loss"]

    def quantile(self, p):
        lo, hi = 0, int(round(self.spec.max_loss / UNIT))
        while lo < hi:                       # smallest l with Pr(L > l) <= 1 - p
            mid = (lo + hi) // 2
            if self.exceedance(mid * UNIT) <= 1 - p + 1e-13:
                hi = mid
            else:
                lo = mid + 1
        return lo * UNIT


def make_engine(spec, how, exact_seconds=60.0):
    if how == "dense":
        return DenseEngine(spec)
    if how == "junction":
        return JunctionEngine(spec, exact_seconds)
    if how == "mps":
        return MPSEngine(spec, exact_seconds)
    raise ValueError(f"unknown exact engine {how!r}")


def choose_engine(spec, exact_seconds=60.0, allow=("dense", "junction", "mps")):
    """Router policy (steps 2-3): dense for n <= 6, junction for frontier width <= 4 within the time budget, MPS if
    its bond dimension stays within budget. Returns (engine, notes); engine is None when nothing exact fits."""
    notes = []
    for how in allow:
        try:
            if how == "dense" and spec.n > MAX_DENSE_N:
                continue
            return make_engine(spec, how, exact_seconds), notes
        except ExactInfeasible as e:
            notes.append(f"{how}: {e}")
    return None, notes


def applicable(spec, exact_seconds=60.0):
    """Names of the exact engines that apply to this spec (used by method='compare')."""
    out = []
    for how in ("dense", "junction", "mps"):
        try:
            make_engine(spec, how, exact_seconds)
            out.append(how)
        except ExactInfeasible:
            pass
    return out
