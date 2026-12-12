"""Contingency planning for a contingent financing facility of size F.

Setting: country i *draws* on the facility in a term when its term loss reaches its trigger level (any payout when no
trigger is given) and then draws its loss L_i. The facility covers the joint draws D = sum_i draw_i up to F; the
liquidity gap is max(0, D - F). The answer reports

  * value: Pr(at least two countries draw in the same term),
  * Pr(gap > 0), E[gap], the quantiles (50/90/99%) of the gap and its distribution,
  * the law of the number of drawing countries,
  * attribution of the joint tail (given gap > 0): which countries, which peril and which Poisson sources drive it.

Exact (dense enumeration, junction elimination with a common trigger) where available, otherwise Monte Carlo with
95% intervals (Wilson for probabilities, distribution-free for quantiles, a weighted bootstrap for attribution).
"""
from __future__ import annotations

import math

import numpy as np

from jointtail.methods import raw
from jointtail.methods import sample as S
from jointtail.methods.exact import (DenseEngine, JunctionEngine, ExactInfeasible, LossLaw, Beyond, UNIT)
from src.rdpo.problem import PortfolioProblem
from src.tensor.junction import junction_solve

QS = (0.5, 0.9, 0.99)


def trigger_units(spec, trigger):
    """Per-country trigger in loss units (a country draws when its loss >= trigger and > 0)."""
    t = np.ones(spec.n)
    for i, c in enumerate(spec.ids):
        v = trigger.get(c) if isinstance(trigger, dict) else trigger
        if v is not None:
            t[i] = max(math.ceil(v / UNIT - 1e-9), 1)
    return t


class _TableProblem(PortfolioProblem):
    """PortfolioProblem whose per-site loss is an arbitrary table of the 10 site codes (junction trick)."""

    def __init__(self, base, table, t_units):
        self.__dict__.update(base.__dict__)
        self._table = np.asarray(table, int)
        self.T = float(t_units)

    def site_loss(self, a, r):
        return self._table[2 * np.asarray(a) + np.asarray(r)]


def _gap_summary(D_law, F):
    """From a LossLaw of the joint draws: P(gap>0), E[gap], quantiles of the gap (US$)."""
    out = {"prob_gap": D_law.exceedance(F), "expected_gap": D_law.stop_loss(F)}
    q = {}
    for p in QS:
        try:
            q[f"p{int(p * 100)}"] = max(0.0, D_law.quantile(p) - F)
        except Beyond:
            q[f"p{int(p * 100)}"] = None
    out["gap_quantiles"] = q
    return out


# ----------------------------------------------------------------------------------------------------
def _dense(ctx, spec):
    eng = DenseEngine(spec)
    q = ctx.q
    tr = trigger_units(spec, q.trigger)
    Ls, P = eng.Ls, eng.P
    drawn = (Ls >= tr[None, :]) & (Ls > 0)
    dr = np.where(drawn, Ls, 0)
    D, cnt = dr.sum(1), drawn.sum(1)
    n = spec.n
    Dlaw = LossLaw(np.bincount(D, weights=P, minlength=spec.n * int(round(spec.full_limit / UNIT)) + 1))
    count_pmf = np.bincount(cnt, weights=P, minlength=n + 1)
    res = {"prob_two_or_more": float(count_pmf[2:].sum()), "count_pmf": count_pmf, **_gap_summary(Dlaw, q.facility),
           "expected_draws": float(Dlaw.expected_loss())}
    res["gap_distribution"] = _gap_pmf(Dlaw, q.facility)
    tail = P * (D * UNIT > q.facility)
    pt = float(tail.sum())
    if pt > 0:
        a_u, r_u = eng.prob.a_u, eng.prob.r_u
        a, r = eng.digits // 2, eng.digits % 2
        eq = np.where(drawn, a_u * a, 0); rn = np.where(drawn, r_u * r, 0)
        w = tail / pt
        Dm = float(w @ D)
        pair = (drawn * w[:, None]).T @ drawn
        iu = np.triu_indices(n, 1)
        order = np.argsort(-pair[iu])[:5]
        res["attribution"] = {
            "basis": "exact", "given": "liquidity gap > 0", "prob_given": pt,
            "countries": {c: {"prob_draw": float(w @ drawn[:, i]), "share_of_draws": float(w @ dr[:, i]) / Dm,
                              "share_of_eq": float(w @ eq[:, i]) / Dm, "share_of_rain": float(w @ rn[:, i]) / Dm}
                          for i, c in enumerate(spec.ids)},
            "peril_share": {"earthquake": float(w @ eq.sum(1)) / Dm, "rain": float(w @ rn.sum(1)) / Dm},
            "top_pairs": [{"pair": [spec.ids[iu[0][k]], spec.ids[iu[1][k]]], "prob_both_draw": float(pair[iu][k])} for k in order]}
    return res


def _gap_pmf(Dlaw, F, top=12):
    """Distribution of the liquidity gap as (gap in US$, probability) for the largest masses (rest lumped)."""
    d = Dlaw.l * UNIT
    p = Dlaw.pmf
    gap = np.maximum(d - F, 0.0)
    vals = np.unique(gap)
    mass = np.array([p[gap == v].sum() for v in vals])
    keep = mass > 1e-15
    return {"values": vals[keep].tolist(), "probs": mass[keep].tolist()} if len(vals) <= 2000 else {"note": "omitted (too many atoms)"}


def _junction(ctx, spec):
    q = ctx.q
    if isinstance(q.trigger, dict):
        raise ExactInfeasible("junction contingency needs one common trigger")
    eng = JunctionEngine(spec, ctx.budget.exact_seconds)
    a_u, r_u = round(spec.eq_limit / 4 / UNIT), round(spec.rain_limit / UNIT)
    codes = np.arange(10)
    lt = a_u * (codes // 2) + r_u * (codes % 2)
    tr = trigger_units(spec, q.trigger)[0]
    drawn_code = (lt >= tr) & (lt > 0)
    base = spec.to_problem(target="exceedance", threshold=UNIT)

    def law(table, units):
        if eng.estimate_seconds(units + 1) > ctx.budget.exact_seconds:
            raise ExactInfeasible("junction solve too large for the exact budget")
        eng.check_memory(units + 1)
        r = junction_solve(_TableProblem(base, table, units), eng.order)
        return LossLaw(r["pmf"], r["overflow_mass"], r["overflow_moment"])

    cnt = law(drawn_code.astype(int), spec.n)
    count_pmf = np.append(cnt.pmf, cnt.O)[: spec.n + 1]
    table = np.where(drawn_code, lt, 0)
    units = max(int(math.ceil(q.facility / UNIT)) + 1, 8)
    top = int(round(spec.max_loss / UNIT))
    while True:
        units = min(units, top)
        Dl = law(table, units)
        if Dl.O <= 0.0099 or units >= top:
            break
        units *= 2
    res = {"prob_two_or_more": float(count_pmf[2:].sum()), "count_pmf": count_pmf, **_gap_summary(Dl, q.facility),
           "expected_draws": None, "junction": {"frontier_width": eng.width, "loss_bins": int(Dl.Tc)}}
    return res


# ----------------------------------------------------------------------------------------------------
def _draw_arrays(prob, A, R, tr):
    L = prob.a_u * A.astype(np.int64) + prob.r_u * R           # (n, N) loss units
    drawn = (L >= tr[:, None]) & (L > 0)
    dr = np.where(drawn, L, 0)
    eq = np.where(drawn, prob.a_u * A, 0); rn = np.where(drawn, prob.r_u * R, 0)
    return drawn, dr, eq, rn


def _sample_metrics(ctx, spec, N, seed):
    q = ctx.q
    prob = spec.to_problem(target="expected_loss")
    S_ = S.StateSampler(prob, 0.0)
    rng = np.random.default_rng(seed)
    tr = trigger_units(spec, q.trigger)
    Ds, cnts = [], []
    left = N
    while left > 0:
        n = min(left, 32768)
        A, R, _, _ = S_.states(n, rng)
        drawn, dr, _, _ = _draw_arrays(prob, A, R, tr)
        Ds.append(dr.sum(0)); cnts.append(drawn.sum(0)); left -= n
    D = np.concatenate(Ds) * UNIT; cnt = np.concatenate(cnts)
    F = q.facility
    gap = np.maximum(D - F, 0.0)
    res = {}
    k2 = int((cnt >= 2).sum()); kg = int((gap > 0).sum())
    res["prob_two_or_more"] = k2 / N; res["prob_two_or_more_ci95"] = S.wilson(k2, N)
    res["prob_gap"] = kg / N; res["prob_gap_ci95"] = S.wilson(kg, N)
    se = gap.std(ddof=1) / math.sqrt(N)
    res["expected_gap"] = float(gap.mean()); res["expected_gap_ci95"] = (float(gap.mean() - 1.96 * se), float(gap.mean() + 1.96 * se))
    gs = np.sort(gap)
    res["gap_quantiles"] = {f"p{int(p * 100)}": float(gs[min(int(math.ceil(p * N)) - 1, N - 1)]) for p in QS}
    res["gap_quantiles_ci95"] = {f"p{int(p * 100)}": S.quantile_ci(gs, p) for p in QS}
    res["count_pmf"] = np.bincount(cnt, minlength=spec.n + 1) / N
    res["expected_draws"] = float(D.mean())
    return res


def _sample_attribution(ctx, spec, N, seed, B=100):
    """Self-normalised importance-sampling attribution of the joint tail {gap > 0}, with a bootstrap interval."""
    q = ctx.q
    F = q.facility
    if F >= spec.max_loss:
        return None
    prob_t = spec.to_problem(target="exceedance", threshold=max(F, UNIT))
    eta = S.twist_eta(prob_t)
    prob = spec.to_problem(target="expected_loss")
    S_ = S.StateSampler(prob, eta)
    rng = np.random.default_rng(seed)
    tr = trigger_units(spec, q.trigger)
    n = spec.n
    rows, W, Fired, Wall = [], [], [], []
    left = N
    while left > 0:
        m = min(left, 16384)
        A, R, w, Fk = S_.states(m, rng, fired=True)
        drawn, dr, eq, rn = _draw_arrays(prob, A, R, tr)
        D = dr.sum(0) * UNIT
        tail = D > F
        rows.append(np.vstack([drawn, dr, eq, rn, dr.sum(0)[None, :]]).astype(np.float32))
        W.append(w * tail); Wall.append(w); Fired.append(np.vstack([Fk, np.ones((1, m), bool)]).astype(np.float32))
        left -= m
    Z = np.hstack(rows); Wt = np.concatenate(W); Fz = np.hstack(Fired); Wa = np.concatenate(Wall)
    f_base = Fz @ Wa / Wa.sum()
    if (Wt > 0).sum() < 10:
        return {"basis": "mc", "note": "the joint tail was (almost) never reached; raise the budget", "tail_paths": int((Wt > 0).sum())}
    # plain weights (for the baseline firing frequencies) come from the same batch
    def stats(c):
        cw = c * Wt
        tot = cw.sum()
        s = Z @ cw / tot
        f = Fz @ cw / tot
        return s, f
    s0, f0 = stats(np.ones(Wt.size))
    boots = [stats(rng.multinomial(Wt.size, np.full(Wt.size, 1.0 / Wt.size)).astype(np.float64)) for _ in range(B)]
    bs = np.array([b[0] for b in boots]); bf = np.array([b[1] for b in boots])
    lo_s, hi_s = np.quantile(bs, [0.025, 0.975], axis=0); lo_f, hi_f = np.quantile(bf, [0.025, 0.975], axis=0)
    Dm = s0[4 * n]
    ci = lambda a, lo, hi: [float(lo[a]), float(hi[a])]
    countries = {}
    for i, c in enumerate(spec.ids):
        countries[c] = {"prob_draw": float(s0[i]), "prob_draw_ci95": ci(i, lo_s, hi_s),
                        "share_of_draws": float(s0[n + i] / Dm), "share_of_eq": float(s0[2 * n + i] / Dm),
                        "share_of_rain": float(s0[3 * n + i] / Dm)}
        sd = bs[:, n + i] / bs[:, 4 * n]
        countries[c]["share_of_draws_ci95"] = [float(np.quantile(sd, 0.025)), float(np.quantile(sd, 0.975))]
    eqs = bs[:, 2 * n:3 * n].sum(1) / bs[:, 4 * n]
    # sources: frequency of firing inside the tail versus unconditional (weights without the tail indicator)
    K = prob.K
    labels = _source_labels(spec, prob)
    srcs = sorted(range(K), key=lambda k: -f0[k])
    out_src = [{"source": labels[k], "prob_fired_given_tail": float(f0[k]), "ci95": ci(k, lo_f, hi_f),
                "prob_fired": float(f_base[k]), "lift": float(f0[k] / f_base[k]) if f_base[k] > 0 else None} for k in srcs[:8]]
    return {"basis": "mc (twisted importance sampling)", "given": "liquidity gap > 0", "paths": int(Wt.size),
            "tail_paths": int((Wt > 0).sum()), "countries": countries,
            "peril_share": {"earthquake": float(s0[2 * n:3 * n].sum() / Dm), "rain": float(s0[3 * n:4 * n].sum() / Dm),
                            "earthquake_ci95": [float(np.quantile(eqs, 0.025)), float(np.quantile(eqs, 0.975))]},
            "sources": out_src}


def _source_labels(spec, prob):
    ids = spec.ids
    out = []
    for s in prob.src:
        sites = "-".join(ids[i] for i in dict.fromkeys(s["sites"]))
        kind = {"eq1": "earthquake", "eq2": "shared earthquake", "rain1": "rain", "rain2": "shared rain"}.get(s["kind"], "event footprint")
        out.append(f"{kind} {sites}")
    return out


# ----------------------------------------------------------------------------------------------------
def compute(ctx):
    q = ctx.q
    spec = ctx.spec if q.years is None else ctx.spec.with_term(q.years)
    N = ctx.budget.paths
    res = None
    method = ctx.how
    if ctx.how in ("dense", "junction"):
        try:
            res = _dense(ctx, spec) if ctx.how == "dense" else _junction(ctx, spec)
        except ExactInfeasible as e:
            ctx.notes.append(f"{ctx.how}: {e}")
    exact = res is not None
    if res is None:
        res = _sample_metrics(ctx, spec, N, ctx.seed)
        method = "mc"
    if "attribution" not in res:
        res["attribution"] = _sample_attribution(ctx, spec, max(N // 2, 4096), ctx.seed + 1)
    extra = {k: v for k, v in res.items() if k not in ("prob_two_or_more", "prob_two_or_more_ci95")}
    extra.update({"facility": q.facility, "trigger": q.trigger, "years": spec.term_years,
                  "definition": "draw_i = L_i if L_i >= trigger_i (any payout when no trigger); gap = max(0, sum draw - facility)"})
    ci = None if exact else tuple(res["prob_two_or_more_ci95"])
    return raw(res["prob_two_or_more"], ci, exact, method, None if exact else N, extra)
