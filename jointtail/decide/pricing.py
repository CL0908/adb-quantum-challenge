"""Pricing: expected loss of tranches of the pool loss, the risk-margin loading anchored on the issued ADB notes, and
how the loading of a pooled tranche moves with the dependence (stress grid).

Anchor (results/finance.json, built by src/finance/analysis.py): the brief's tiers reproduce the issued expected loss
(2.296% / 2.011%) and the reported risk margin is 6.0%, i.e. a risk-margin multiple RM / EL of about 2.6-3.0. We apply
the mean multiple to a tranche's annual expected loss: indicative spread = EL * (1 + multiple). This is a transparent
anchor, not a re-pricing: no vendor model, no market data beyond the cited constants.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jointtail.questions import Question

FINANCE_JSON = Path(__file__).resolve().parents[2] / "results" / "finance.json"


def risk_margin_multiple():
    """(mean multiple, per-country multiples, source) of risk margin over expected loss."""
    try:
        r = json.loads(FINANCE_JSON.read_text())["anchor"]["ratios_computed_over_cited"]
        per = {c: float(v["risk_margin_over_cited_EL"]) for c, v in r.items()}
        src = "results/finance.json anchor (risk margin / cited expected loss)"
    except (OSError, KeyError, ValueError):
        from src.finance.analysis import CITED
        per = {c: CITED["risk_margin"][c] / CITED["initial_expected_loss"][c] for c in CITED["risk_margin"]}
        src = "src/finance/analysis.py cited constants"
    return float(np.mean(list(per.values()))), per, src


def default_layers(spec, k=4):
    return [spec.max_loss * i / k for i in range(k + 1)]


def tranche_table(spec, edges=None, method="auto", budget=None, seed=0, probabilities=True):
    """Expected loss per term and per year of the layers [edges[k], edges[k+1]] of the pool loss, with the
    attachment / exhaustion probabilities. Each number is a solved Answer (exact when available)."""
    from jointtail.router import solve
    edges = list(edges) if edges is not None else default_layers(spec)
    if sorted(edges) != edges or len(edges) < 2 or edges[0] < 0:
        raise ValueError("layer edges must be increasing and non-negative")
    sl, ans = {}, []
    for k, e in enumerate(edges):
        q = Question.expected_loss() if e == 0 else Question.stop_loss(e)
        a = solve(spec, q, budget=budget, method=method, seed=seed + k)
        sl[e] = a; ans.append(a)
    mult, _, _ = risk_margin_multiple()
    rows = []
    for k in range(len(edges) - 1):
        a, d = edges[k], edges[k + 1]
        lo, hi = sl[a], sl[d]
        el = lo.value - hi.value
        half = lambda x: 0.0 if x.ci95 is None else (x.ci95[1] - x.ci95[0]) / 2
        el_half = float(np.hypot(half(lo), half(hi)))
        row = {"attach": a, "detach": d, "width": d - a, "expected_loss_term": el,
               "expected_loss_term_ci95": None if el_half == 0 else [el - el_half, el + el_half],
               "expected_loss_year": el / spec.term_years,
               "expected_loss_rate": el / spec.term_years / (d - a),
               "indicative_spread": el / spec.term_years / (d - a) * (1 + mult),
               "risk_margin": el / spec.term_years / (d - a) * mult}
        if probabilities:
            pa = solve(spec, Question.exceedance(a), budget=budget, method=method, seed=seed + 50 + k) if a > 0 else None
            pe = solve(spec, Question.exceedance(d - 2.5e6), budget=budget, method=method, seed=seed + 80 + k)
            row["prob_attach"] = None if pa is None else pa.value
            row["prob_exhaust"] = pe.value
            ans += [x for x in (pa, pe) if x is not None]
        rows.append(row)
    return {"tranches": rows, "risk_margin_multiple": mult, "answers": ans}


def price(spec, tranches=None, stress=None, method="auto", budget=None, seed=0):
    """Pricing block: per-country bonds (expected loss of each country's own cover, from exact marginals), pool tranches,
    and - when `stress` is given (a grid, see decide.stress) - the tranche loading under each dependence setting."""
    from jointtail.methods.exact import expected_loss_exact
    mult, per_mult, src = risk_margin_multiple()
    EL, per = expected_loss_exact(spec)
    bonds = [{"country": c, "expected_loss_year": e / spec.term_years, "expected_loss_rate": e / spec.term_years / spec.full_limit,
              "indicative_spread": e / spec.term_years / spec.full_limit * (1 + mult)} for c, e in zip(spec.ids, per)]
    t0 = tranche_table(spec, tranches, method, budget, seed)
    out = {"risk_margin_multiple": mult, "multiple_by_country": per_mult, "anchor": src,
           "bonds": bonds, "tranches": t0["tranches"], "pool_expected_loss_term": EL}
    if stress:
        keys = list(stress)
        import itertools
        rows = []
        for combo in itertools.product(*[stress[k] for k in keys]):
            cell = dict(zip(keys, combo))
            try:
                tt = tranche_table(spec.with_dependence(**cell), tranches, method, budget, seed, probabilities=False)
            except ValueError as e:
                rows.append({**cell, "error": str(e)}); continue
            rows.append({**cell, "tranches": [{"attach": t["attach"], "detach": t["detach"],
                                              "expected_loss_rate": t["expected_loss_rate"],
                                              "indicative_spread": t["indicative_spread"]} for t in tt["tranches"]]})
        base = out["tranches"]
        for r in rows:
            if "tranches" in r:
                for t, b in zip(r["tranches"], base):
                    t["spread_vs_base"] = t["indicative_spread"] / b["indicative_spread"] if b["indicative_spread"] else None
        out["stress"] = {"grid": stress, "rows": rows}
    return out
