"""Pooling decisions: what a shared limit delivers, and the capital needed for a target reliability.

* pooled_limit: for each shared limit, the share of expected claims paid, E[min(L, limit)] / E[L] (the pool pays at most
  `limit` per term); the expected payout given up (stop-loss at the limit), the capital saved against separate full
  covers, and Pr(L > limit) when exact. E[L] is always exact (country marginals); the stop-loss is exact or sampled.
* capital_for_reliability: the smallest shared limit (on the US$2.5m loss grid) whose payout covers the pool's term
  loss with probability >= p, i.e. the p-quantile of L: exact (dense / junction / MPS) or Monte Carlo with a
  distribution-free interval.
"""
from __future__ import annotations

import numpy as np

from jointtail.methods import raw
from jointtail.methods.exact import expected_loss_exact, Beyond, ExactInfeasible
from jointtail.methods import sample as S
from jointtail.questions import Question


def pooled_limit(ctx):
    spec, q = ctx.spec, ctx.q
    EL, _ = expected_loss_exact(spec)
    separate = spec.max_loss
    rows, paths = [], 0
    for k, lim in enumerate(q.limits):
        row = {"limit": lim, "capital_saving_vs_separate": separate - lim}
        if ctx.exact:
            SL = ctx.engine.stop_loss(lim)
            row.update(share=1 - SL / EL, ci95=None, shortfall=SL, prob_exceed=ctx.engine.exceedance(lim))
        else:
            prob = spec.to_problem(target="stop_loss", threshold=lim)
            r = S.estimate(prob, ctx.how, ctx.budget, ctx.seed + 101 * k)
            lo, hi = r["ci"]
            row.update(share=1 - r["estimate"] / EL, ci95=[1 - hi / EL, 1 - lo / EL], shortfall=r["estimate"],
                       shortfall_ci95=list(r["ci"]), prob_exceed=None, paths=r["paths"])
            paths += r["paths"]
        row["shortfall_per_usd_saved"] = row["shortfall"] / row["capital_saving_vs_separate"] if row["capital_saving_vs_separate"] > 0 else None
        rows.append(row)
    first = rows[0]
    extra = {"expected_loss": EL, "separate_cover_total": separate, "per_limit": rows,
             "definition": "share = E[min(L, limit)] / E[L] over the term"}
    return raw(first["share"], None if ctx.exact else tuple(first["ci95"]), ctx.exact, ctx.how, None if ctx.exact else paths, extra)


def capital_for_reliability(ctx):
    spec, q = ctx.spec, ctx.q
    p = q.reliability
    EL, _ = expected_loss_exact(spec)
    if ctx.exact:
        cap = ctx.engine.quantile(p)
        extra = {"reliability": p, "prob_exceed_capital": ctx.engine.exceedance(cap),
                 "expected_shortfall_at_capital": ctx.engine.stop_loss(cap), "expected_loss": EL,
                 "share_of_claims_paid": 1 - ctx.engine.stop_loss(cap) / EL, "grid_usd": 2.5e6}
        return raw(cap, None, True, ctx.how, None, extra)
    N = ctx.budget.paths
    L = np.sort(S.loss_samples(spec, N, ctx.seed)) * 2.5e6
    k = int(np.searchsorted(np.arange(1, N + 1) / N, p - 1e-13))
    cap = float(L[min(k, N - 1)])
    lo, hi = S.quantile_ci(L, p)
    extra = {"reliability": p, "expected_loss": EL, "grid_usd": 2.5e6,
             "prob_exceed_capital": float((L > cap).mean()), "expected_shortfall_at_capital": float(np.maximum(L - cap, 0).mean())}
    if p > 1 - 30.0 / N:
        extra["warning"] = "fewer than ~30 paths beyond the quantile: use more paths or an exact method"
    return raw(cap, (lo, hi), False, "mc", N, extra)


def layer_design(spec, attachments, **kw):
    """Expected loss and attachment / exhaustion probabilities of layers [a_k, a_{k+1}] of the pool loss (see decide.pricing)."""
    from jointtail.decide.pricing import tranche_table
    return tranche_table(spec, attachments, **kw)
