"""Decision outputs from the exact term-loss law: pooling, capital, contingency planning."""
import numpy as np

from .model import STATES, country_losses


def _loss_law(md, term_dist):
    L1, L2 = country_losses(md)
    return L1 + L2, term_dist


def _quantile(L, w, alpha):
    o = np.argsort(L, kind="stable")
    cdf = np.cumsum(w[o])
    i = int(np.searchsorted(cdf, alpha - 1e-12, side="left"))
    return float(L[o][min(i, len(L) - 1)])


def decisions(md, annual, term_dist, pool_limits, reliabilities, facility, gap_quantiles=(0.5, 0.9, 0.95, 0.99)):
    L, w = _loss_law(md, term_dist)
    mean = float(w @ L)
    pool = {}
    for X in pool_limits:
        paid = float(w @ np.minimum(L, X))
        pool[str(int(X))] = {"limit_usd": float(X), "expected_paid_usd": paid,
                             "payout_share": paid / mean if mean else 1.0,
                             "expected_unpaid_usd": mean - paid}
    cap = {}
    for a in reliabilities:
        q = _quantile(L, w, a)
        cap[str(a)] = {"reliability": float(a), "capital_usd": q, "capital_above_expected_usd": max(q - mean, 0.0)}
    L1, L2 = country_losses(md)
    both_term = float(w @ ((L1 > 0) & (L2 > 0)))
    both_year = float(annual @ ((L1 > 0) & (L2 > 0)))
    gap = np.maximum(L - facility, 0.0)
    gq = {str(a): _quantile(gap, w, a) for a in gap_quantiles}
    cont = {"facility_usd": float(facility),
            "prob_both_countries_draw_same_term": both_term,
            "prob_both_countries_draw_same_year": both_year,
            "prob_liquidity_gap": float(w @ (L > facility)),
            "expected_liquidity_gap_usd": float(w @ gap),
            "liquidity_gap_quantiles_usd": gq}
    return {"expected_loss_usd": mean, "pooled_limit": pool, "capital": cap, "contingency": cont}
