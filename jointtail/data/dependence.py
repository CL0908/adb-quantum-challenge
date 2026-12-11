"""Combine the trigger-level shared shares into interval inputs for the exact two-country model and bound the pool
payout probability with data constraints.

Inputs (written by `python -m jointtail.data.dependence rain|eq`):
  results/phase2/dependence_rain.json, results/phase2/dependence_eq.json.
Output of `... combine`: results/phase2/dependence_trigger.json (meta block with sources, licences, choices, seeds).

Two kinds of data-constrained range for Pr(L > US$80m) (L = total pool loss over the 3-year term):
  * structural: the exact common-shock model of src/ evaluated at bootstrap draws of the two shared shares
    (95% interval of the result) and at the corners of the 95% box of the two shares (worst case over the box);
  * coupling LP: all joint laws of the two countries' term states with the brief's marginals (as in
    src/finance/analysis.py) that also satisfy data intervals on the joint earthquake attachment and the joint rain
    trigger probabilities (the intervals implied by the shared-share boxes).  Model-free beyond those constraints.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from src.finance import analysis as A

from . import cache as C

BRIEF_EQ = 0.5 * (0.075 + 0.074)
BRIEF_RAIN = 0.25
N_PAIRS = 1000
SEED = 20261211
OUT_RAIN, OUT_EQ, OUT = C.RESULTS / "dependence_rain.json", C.RESULTS / "dependence_eq.json", C.RESULTS / "dependence_trigger.json"
CORE_EQ = ("bbox+0.0", "bbox+0.5", "bbox+1.0", "cities+2.0")


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def run_rain(B=300):
    from . import rain_grid as RG
    t0 = time.perf_counter()
    res = RG.analyse_rain(B=B)
    meta = {"description": "Rain sharing at trigger level from gridded daily rainfall (21-day index, 1-in-50 extrapolated)",
            "sources": {"gpcp": {"url": RG.GPCP_URL, "licence": "NOAA CDR, no constraints on access or use"},
                        "persiann": {"url": RG.PERSIANN_URL, "licence": "NOAA CDR, no constraints on access or use"},
                        "stations": {"url": "https://noaa-ghcn-pds.s3.amazonaws.com", "licence": "NOAA GHCN-Daily, public domain"}},
            "choices": "see jointtail/data/rain_grid.py docstring and docs/phase2/DATA.md", "bootstrap": B,
            "levels": list(RG.LEVELS), "trigger_q": RG.TRIGGER_Q, "window_days": RG.WINDOW, "runtime_s": round(time.perf_counter() - t0, 1)}
    _write(OUT_RAIN, {"meta": meta, "configs": res})
    return res


def run_eq(B=1000):
    from . import eq_trigger as EQ
    t0 = time.perf_counter()
    res = EQ.analyse(B=B)
    meta = {"description": "Earthquake sharing at trigger level: cat-in-a-box and ground-motion proxies, tuned to the brief's 3.883% / 3.925%",
            "source": "data/real/usgs_m55_central_asia_wide_1965_2016.csv (USGS NEIC via plotly/datasets mirror), declustered",
            "targets": EQ.TARGET, "designs": list(EQ.DESIGNS), "primary_design": EQ.PRIMARY, "bootstrap": B,
            "gmpe": "Boore, Joyner and Fumal 1997 (PGA) with Wells and Coppersmith 1994 rupture length; see eq_trigger.py",
            "runtime_s": round(time.perf_counter() - t0, 1)}
    _write(OUT_EQ, {"meta": meta, **res})
    return res


# ------------------------------------------------------------------------------------------------ exact model
def exact_metrics(share_eq, share_rain):
    """Pooling metrics of the exact model at shares (clipped to the model's feasible range)."""
    s_eq, s_r = float(np.clip(share_eq, 0.0, 0.999)), float(np.clip(share_rain, 0.0, 1.0))
    P = A.term_law(s_eq / BRIEF_EQ, s_r)
    m = A.metrics(P)
    return {k: m[k] for k in ("prob_exceed", "joint_attachment", "joint_exhaustion", "delivered_fraction", "shortfall", "expected_loss")}, P


def q95(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def propagate(eq_draws, rain_draws, n=N_PAIRS, seed=SEED):
    rng = np.random.default_rng(seed)
    e = rng.choice(np.asarray(eq_draws, float), n, replace=True)
    r = rng.choice(np.asarray(rain_draws, float), n, replace=True)
    rows = {k: [] for k in ("prob_exceed", "joint_attachment", "joint_exhaustion", "delivered_fraction")}
    for a, b in zip(e, r):
        m, _ = exact_metrics(a, b)
        for k in rows:
            rows[k].append(m[k])
    out = {k: {"median": float(np.median(v)), "ci95": q95(v), "min": float(np.min(v)), "max": float(np.max(v))} for k, v in rows.items()}
    out["shares"] = {"eq_median": float(np.median(e)), "eq_ci95": q95(e), "rain_median": float(np.median(r)), "rain_ci95": q95(r)}
    return out


def corners(eq_ci, rain_ci):
    vals = {}
    for en, e in (("lo", eq_ci[0]), ("hi", eq_ci[1])):
        for rn, r in (("lo", rain_ci[0]), ("hi", rain_ci[1])):
            vals[f"eq_{en}_rain_{rn}"] = exact_metrics(e, r)[0]
    return vals


# ------------------------------------------------------------------------------------------------ LP with data constraints
_a, _r = np.arange(10) // 2, np.arange(10) % 2
EQ_JOINT = np.outer(_a > 0, _a > 0).astype(float)
RAIN_JOINT = np.outer(_r == 1, _r == 1).astype(float)


def joint_probs(P):
    return float((P * EQ_JOINT).sum()), float((P * RAIN_JOINT).sum())


def pqd_rows(p1, p2):
    """Positive association of the two countries' losses: Pr(L1 >= x, L2 >= y) >= Pr(L1 >= x) Pr(L2 >= y) for every pair
    of loss levels (positive quadrant dependence), written as rows `-sum_{loss1>=x, loss2>=y} P <= -product`.  Shared
    shocks and common weather cannot make simultaneous losses less likely than under independence."""
    levels = np.unique(A.LOSS)
    rows, rhs = [], []
    for x in levels:
        for y in levels:
            ind = np.outer(A.LOSS >= x, A.LOSS >= y).astype(float)
            rows.append(-ind.ravel())
            rhs.append(-float(p1[A.LOSS >= x].sum() * p2[A.LOSS >= y].sum()))
    return np.array(rows), np.array(rhs)


def lp_constrained(p1, p2, f, eq_joint, rain_joint, pqd=False):
    """min/max of E[f] over couplings with the given marginals and interval constraints on the joint EQ attachment
    probability and the joint rain trigger probability (each given as (lo, hi)); `pqd` adds positive association."""
    n = 10
    Aeq = A._marginal_constraints(n)
    beq = np.concatenate([p1, p2])
    Aub = np.vstack([EQ_JOINT.ravel(), -EQ_JOINT.ravel(), RAIN_JOINT.ravel(), -RAIN_JOINT.ravel()])
    bub = np.array([eq_joint[1], -eq_joint[0], rain_joint[1], -rain_joint[0]])
    if pqd:
        R, b = pqd_rows(p1, p2)
        Aub, bub = np.vstack([Aub, R]), np.concatenate([bub, b])
    c = f.reshape(-1)
    lo = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    hi = linprog(-c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    if lo.status != 0 or hi.status != 0:
        return None
    return float(lo.fun), float(-hi.fun)


def lp_block(eq_ci, rain_ci):
    P0 = A.term_law()
    p1, p2 = P0.sum(1), P0.sum(0)
    # constraint intervals implied by the share boxes (the joint EQ probability depends on the EQ share only, the joint
    # rain probability on the rain share only; checked below by evaluating at the four corners)
    cs = [joint_probs(A.term_law(e / BRIEF_EQ if False else min(e, 0.999) / BRIEF_EQ, r)) for e in eq_ci for r in rain_ci]
    eq_joint = (min(c[0] for c in cs), max(c[0] for c in cs))
    rain_joint = (min(c[1] for c in cs), max(c[1] for c in cs))
    EL = float((P0 * A.LSUM).sum())
    objs = {"prob_exceed": A.OBJ["prob_exceed"], "joint_attachment": A.OBJ["joint_attachment"],
            "joint_exhaustion": A.OBJ["joint_exhaustion"], "shortfall_usd": np.maximum(A.LSUM - A.THRESH, 0)}
    out = {"constraints": {"joint_eq_attachment": list(eq_joint), "joint_rain_trigger": list(rain_joint)}}
    for name, pqd in (("targets", False), ("targets_positive_association", True)):
        out[name] = {}
        for k, f in objs.items():
            r = lp_constrained(p1, p2, f, eq_joint, rain_joint, pqd)
            out[name][k] = {"min": r[0], "max": r[1]} if r else None
        s = out[name]["shortfall_usd"]
        out[name]["delivered_fraction"] = {"min": 1 - s["max"] / EL, "max": 1 - s["min"] / EL}
    return out


# ------------------------------------------------------------------------------------------------ assemble
def combine(n=N_PAIRS):
    rain = json.loads(OUT_RAIN.read_text())
    eq = json.loads(OUT_EQ.read_text())
    fin = json.loads(Path("results/finance.json").read_text())
    pu = json.loads(Path("results/param_uncertainty.json").read_text())
    free = fin["coupling_bounds"]["targets"]
    mf = free["prob_exceed"]["full_coupling"]

    # ---- earthquake share sets (symmetric share = mean of the two directions)
    d = {name: eq["box"][name]["symmetric"] for name in eq["box"]}
    d.update({"gmpe": eq["gmpe"]["symmetric"], "gmpe_rho1": eq["gmpe_rho1"]["symmetric"], "gmpe_rho0": eq["gmpe_rho0"]["symmetric"]})
    pool = lambda names: [x for nm in names for x in d[nm]["draws"]]
    eq_sets = {"primary": ("box " + eq["meta"]["primary_design"], d[eq["meta"]["primary_design"]]["draws"]),
               "core_designs": ("bbox 0/0.5/1.0, cities+2.0, ground-motion proxy", pool(list(CORE_EQ) + ["gmpe"])),
               "all_designs": ("core designs plus the tight city boxes and ground-motion variants",
                               pool(list(d)))}
    # ---- rain share sets
    cf = rain["configs"]
    grid = [k for k in cf if k.startswith(("gpcp", "persiann"))]
    rain_sets = {"primary": ("GPCP 1 degree, area-mean index, +-10 days", cf["gpcp_mean_k10"]["draws_at_trigger"]),
                 "grid_variants": ("all GPCP and PERSIANN-CDR variants", [x for k in grid for x in cf[k]["draws_at_trigger"]]),
                 "all_sources": ("grid variants and the station network", [x for k in cf for x in cf[k]["draws_at_trigger"]])}

    ranges = {}
    for en, (elab, ed) in eq_sets.items():
        for rn, (rlab, rd) in rain_sets.items():
            key = f"eq_{en}__rain_{rn}"
            ci_e, ci_r = q95(ed), q95(rd)
            res = propagate(ed, rd, n)
            cor = corners(ci_e, ci_r)
            vals = [v["prob_exceed"] for v in cor.values()]
            res["box_corners_prob_exceed"] = {"min": float(min(vals)), "max": float(max(vals))}
            res["lp_data_constrained"] = lp_block(ci_e, ci_r)
            res["labels"] = {"earthquake": elab, "rain": rlab}
            res["shares_ci95"] = {"eq": ci_e, "rain": ci_r}
            lpx = res["lp_data_constrained"]["targets"]["prob_exceed"]
            lpp = res["lp_data_constrained"]["targets_positive_association"]["prob_exceed"]
            res["m2"] = {"model_free_range": [mf["min"], mf["max"]],
                         "structural_ci95": res["prob_exceed"]["ci95"], "structural_box": [min(vals), max(vals)],
                         "lp_range": [lpx["min"], lpx["max"]], "lp_range_positive_association": [lpp["min"], lpp["max"]],
                         "width_ratio_lp_positive_association": (lpp["max"] - lpp["min"]) / (mf["max"] - mf["min"]),
                         "width_ratio_structural_ci95": (res["prob_exceed"]["ci95"][1] - res["prob_exceed"]["ci95"][0]) / (mf["max"] - mf["min"]),
                         "width_ratio_lp": (lpx["max"] - lpx["min"]) / (mf["max"] - mf["min"]),
                         "narrower_than_model_free": bool((lpx["max"] - lpx["min"]) < (mf["max"] - mf["min"])
                                                          and (max(vals) - min(vals)) < (mf["max"] - mf["min"]))}
            ranges[key] = res

    # ---- headline table: shares at trigger level vs Phase 1
    p1 = pu["posteriors"]
    prim = eq["box"][eq["meta"]["primary_design"]]
    table = {"earthquake": {"brief": BRIEF_EQ, "phase1_loss_years": {"point": p1["earthquake"]["point"], "ci95": p1["earthquake"]["ci95"],
                                                                      "basis": "5 coincident loss years, Jeffreys Beta"},
                            "trigger_primary": {"design": eq["meta"]["primary_design"], "point": prim["symmetric"]["share"], "ci95": prim["symmetric"]["ci95"],
                                                "KG_to_TJ": [prim["KG"]["share"], prim["KG"]["share_ci95"]], "TJ_to_KG": [prim["TJ"]["share"], prim["TJ"]["share_ci95"]]},
                            "trigger_ground_motion": {"point": eq["gmpe"]["symmetric"]["share"], "ci95": eq["gmpe"]["symmetric"]["ci95"]},
                            "design_envelope_ci95": [min(q95(d[n_]["draws"])[0] for n_ in d), max(q95(d[n_]["draws"])[1] for n_ in d)],
                            "core_designs_ci95": q95(pool(list(CORE_EQ) + ["gmpe"]))},
             "rain": {"brief": BRIEF_RAIN, "phase1_stations_q20": {"point": p1["rain"]["point"], "ci95": p1["rain"]["ci95"], "basis": "48 stations pooled over neighbour pairs, 1-in-5-year level"},
                      "trigger_primary": {"config": "gpcp_mean_k10", "point": cf["gpcp_mean_k10"]["share_at_trigger"], "ci95": cf["gpcp_mean_k10"]["share_at_trigger_ci95"]},
                      "by_config": {k: {"point": v["share_at_trigger"], "ci95": v["share_at_trigger_ci95"], "years": v["years"]} for k, v in cf.items()},
                      "grid_variants_ci95": q95(rain_sets["grid_variants"][1])}}
    meta = {"description": "Trigger-level dependence of the Kyrgyz-Tajik bond: shared shares with intervals and data-constrained ranges for the pool payout probability",
            "milestone": "M2: both shared shares at trigger level with intervals; data-constrained range for Pr(L > 80m) narrower than the model-free range",
            "sources": {"rain_grid": rain["meta"]["sources"], "earthquake": eq["meta"]["source"], "gmpe": eq["meta"]["gmpe"],
                        "boundaries": "data/real/kg_tj_boundaries.geojson (Natural Earth derived, datasets/geo-countries)",
                        "finance": "results/finance.json (model-free coupling range), src/finance/analysis.py (exact term law, LP objectives)"},
            "licences": "GPCP and PERSIANN-CDR: NOAA CDR, no constraints on use; GHCN-Daily: public domain; USGS catalogue: public domain; Natural Earth: public domain",
            "choices": {"rain_index": "21-day sum of daily rainfall, area-weighted country mean over grid cells (cell to the country holding most of it)",
                        "rain_level": "annual exceedance 0.02 (1-in-50) by GEV (L-moments, shape in [-0.1, 0.3]); shares measured at q in 0.5..0.05 and extrapolated by expit(a + g ln q)",
                        "eq_boxes": "country bounding box with margin 0, 0.5, 1.0 degrees, and boxes around the main population centres (+-1, +-2 degrees); thresholds tuned to 3.883% / 3.925%",
                        "pairing": f"{n} independent draws of (eq share, rain share) with replacement from the bootstrap draws",
                        "symmetric_share": "mean of P(other triggers | own triggers) over the two directions; model multiplier m = share / 0.0745"},
            "seeds": {"pairing": SEED, "rain_bootstrap_base": 2026, "eq_bootstrap_base": 11}, "n_pairs": n,
            "model_free_range_prob_exceed": [mf["min"], mf["max"]]}
    out = {"meta": meta, "shares": table, "ranges": ranges}
    _write(OUT, out)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "combine"
    {"rain": run_rain, "eq": run_eq, "combine": combine}[what]()
