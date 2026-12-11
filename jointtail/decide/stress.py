"""Dependence stress: a grid over shared shares / multipliers returning a table of any inner question, plus the
model-free coupling bounds (LP over all joint laws with the marginals fixed, src/finance/analysis.lp_range) for
two-country pools.

Grid keys (all optional lists): eq_share (shared-earthquake conditional probability on every edge, the brief's 0.075),
rain_share (shared rain share on every edge), eq_multiplier, rain_multiplier (scale the spec's own values).
The headline value of the answer is the worst cell: the largest value of the inner question, or the smallest for
pooled_limit (a share delivered).
"""
from __future__ import annotations

import itertools

import numpy as np

from jointtail.methods import raw
from jointtail.methods.exact import country_laws, loss_of_codes, UNIT
from jointtail.questions import Question

BOUND_TYPES = ("exceedance", "stop_loss", "joint_attachment", "joint_exhaustion", "expected_loss")


def coupling_bounds(spec, inner: Question):
    """LP range of the inner question over ALL couplings of the two countries (marginals of `spec` fixed)."""
    from src.finance.analysis import lp_range, lp_range_component
    if spec.n != 2 or inner.type not in BOUND_TYPES:
        return None
    L = loss_of_codes(spec)
    p1, p2 = country_laws(spec)
    tot = L[:, None] + L[None, :]
    full = spec.full_limit
    if inner.type == "exceedance":
        f, scale = (tot > inner.threshold + 1e-6).astype(float), 1.0
    elif inner.type == "stop_loss":
        f, scale = np.maximum(tot - inner.threshold, 0.0) / 1e6, 1e6
    elif inner.type == "joint_attachment":
        f, scale = np.outer(L > 0, L > 0).astype(float), 1.0
    elif inner.type == "joint_exhaustion":
        f, scale = np.outer(np.isclose(L, full), np.isclose(L, full)).astype(float), 1.0
    else:
        f, scale = tot / 1e6, 1e6
    out = {"basis": "linear program over all joint laws with the pool's marginals fixed (src/finance/analysis.lp_range)"}
    for name, (lo, hi) in (("full_coupling", lp_range(p1, p2, f)),
                           ("eq_coupled_rain_independent", lp_range_component(p1, p2, f, "eq")),
                           ("rain_coupled_eq_independent", lp_range_component(p1, p2, f, "rain"))):
        out[name] = {"min": lo * scale, "max": hi * scale}
    out["independent_countries"] = float((np.outer(p1, p2) * f).sum() * scale)
    return out


def compute(ctx):
    from jointtail.router import solve
    spec, q = ctx.spec, ctx.q
    inner = q.inner_question()
    keys = list(q.grid)
    rows, answers = [], []
    for combo in itertools.product(*[q.grid[k] for k in keys]):
        cell = dict(zip(keys, combo))
        row = dict(cell)
        try:
            sp = spec.with_dependence(**cell)
            a = solve(sp, inner, budget=ctx.budget, method=ctx.method_req, seed=ctx.seed)
        except ValueError as e:
            row["error"] = str(e)
            rows.append(row)
            continue
        answers.append(a)
        row.update(value=a.value, ci95=None if a.ci95 is None else list(a.ci95), exact=a.exact, method=a.method,
                   seconds=a.seconds)
        if "per_limit" in a.extra:
            row["per_limit"] = a.extra["per_limit"]
        rows.append(row)
    if not answers:
        raise ValueError("every cell of the stress grid is infeasible: " + "; ".join(r.get("error", "") for r in rows[:2]))
    pick = min if inner.type == "pooled_limit" else max
    worst = pick(answers, key=lambda a: a.value)
    extra = {"inner": inner.to_dict(), "grid": q.grid, "table": rows,
             "worst_cell": {k: r[k] for r in rows if r.get("value") == worst.value for k in keys},
             "best_value": (max if inner.type == "pooled_limit" else min)(a.value for a in answers),
             "headline": "worst cell of the grid"}
    if spec.n == 2:
        try:
            extra["coupling_bounds"] = coupling_bounds(spec, inner)
        except Exception as e:                   # pragma: no cover (diagnostic only)
            extra["coupling_bounds_error"] = str(e)
    methods = sorted({a.method for a in answers})
    exact = all(a.exact for a in answers)
    paths = None if exact else sum(a.paths or 0 for a in answers)
    return raw(worst.value, None if exact else worst.ci95, exact, methods[0] if len(methods) == 1 else "mixed", paths, extra)
