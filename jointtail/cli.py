"""Command line:  python -m jointtail ask <question> --pool <preset|spec.json> [...]
                  python -m jointtail ask --spec request.json          (jointtail-v1 input)
                  python -m jointtail adb-questions                    (the three M4 questions, end to end)
                  python -m jointtail presets
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .answer import Answer, plain
from .questions import Question
from .router import solve, solve_request, provenance
from .spec import PoolSpec, load_spec, presets

QTYPES = {"expected-loss": "expected_loss", "exceedance": "exceedance", "stop-loss": "stop_loss",
          "joint-attachment": "joint_attachment", "joint-exhaustion": "joint_exhaustion", "pooled-limit": "pooled_limit",
          "capital": "capital_for_reliability", "contingency": "contingency", "stress": "stress"}


def usd(x):
    if x is None:
        return "-"
    return f"US${x / 1e6:,.3f}m"


def pct(x, digits=4):
    return "-" if x is None else f"{100 * x:.{digits}g}%"


def _ci(a: Answer, fmt):
    return "exact" if a.ci95 is None else f"95% [{fmt(a.ci95[0])}, {fmt(a.ci95[1])}]"


def table(rows, header):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)] if rows else [len(h) for h in header]
    line = lambda r: "  ".join(str(c).rjust(w[i]) for i, c in enumerate(r))
    return "\n".join([line(header), "  ".join("-" * x for x in w)] + [line(r) for r in rows])


def format_answer(a: Answer) -> str:
    q, t = a.question, a.question["type"]
    head = [f"{t.replace('_', ' ')}  |  pool {a.extra.get('pool')} ({a.extra.get('n')} countries)"]
    foot = (f"method {a.method} ({'exact' if a.exact else 'sampled, ' + str(a.paths) + ' paths'}); "
            f"{a.seconds:.3g}s wall-clock; seed {a.provenance.get('seed')}")
    body = []
    if t in ("exceedance", "joint_attachment", "joint_exhaustion"):
        extra = f" (threshold {usd(q['threshold'])})" if t == "exceedance" else ""
        body.append(f"probability{extra}: {pct(a.value)}  [{_ci(a, pct)}]")
    elif t in ("expected_loss", "stop_loss", "capital_for_reliability"):
        lab = {"expected_loss": "expected loss per term", "stop_loss": f"stop-loss above {usd(q.get('threshold'))}",
               "capital_for_reliability": f"smallest shared limit covering the term loss with probability {q.get('reliability')}"}[t]
        body.append(f"{lab}: {usd(a.value)}  [{_ci(a, usd)}]")
    elif t == "pooled_limit":
        rows = [[usd(r["limit"]), pct(r["share"], 5) + ("" if not r.get("ci95") else f" [{pct(r['ci95'][0], 5)}, {pct(r['ci95'][1], 5)}]"),
                 usd(r["shortfall"]), usd(r["capital_saving_vs_separate"]), pct(r.get("prob_exceed"))] for r in a.extra["per_limit"]]
        body.append(f"expected loss per term {usd(a.extra['expected_loss'])}; separate full covers {usd(a.extra['separate_cover_total'])}")
        body.append(table(rows, ["limit", "share of claims paid", "payout given up", "capital saved", "Pr(L>limit)"]))
    elif t == "contingency":
        e = a.extra
        body.append(f"facility {usd(q['facility'])}; Pr(at least two countries draw in the term) = {pct(a.value)}  [{_ci(a, pct)}]")
        body.append(f"Pr(liquidity gap > 0) = {pct(e.get('prob_gap'))};  E[gap] = {usd(e.get('expected_gap'))}")
        gq = e["gap_quantiles"]
        body.append("gap quantiles  " + "  ".join(f"{k}: {usd(v)}" for k, v in gq.items()))
        att = e.get("attribution")
        if att and "countries" in att:
            rows = [[c, pct(v["prob_draw"], 3), pct(v["share_of_draws"], 3), pct(v["share_of_eq"], 3), pct(v["share_of_rain"], 3)]
                    for c, v in sorted(att["countries"].items(), key=lambda kv: -kv[1]["share_of_draws"])[:8]]
            body.append(f"attribution of the joint tail ({att['basis']}), given gap > 0:")
            body.append(table(rows, ["country", "Pr(draws)", "share of draws", "of which EQ", "of which rain"]))
            if att.get("sources"):
                body.append("sources: " + "; ".join(f"{s['source']} {pct(s['prob_fired_given_tail'], 3)}" for s in att["sources"][:4]))
    elif t == "stress":
        keys = list(a.question["grid"])
        rows = []
        for r in a.extra["table"]:
            val = r.get("error", "infeasible") if "value" not in r else (pct(r["value"]) if a.question["inner"]["type"] not in
                                                                         ("stop_loss", "expected_loss", "capital_for_reliability") else usd(r["value"]))
            rows.append([r[k] for k in keys] + [val, r.get("method", "-")])
        inner = a.extra["inner"]
        body.append(f"inner question: {inner['type']}" + (f" (threshold {usd(inner['threshold'])})" if "threshold" in inner else ""))
        body.append(table(rows, keys + ["value", "method"]))
        cb = a.extra.get("coupling_bounds")
        if cb:
            f = cb["full_coupling"]
            body.append(f"model-free range over all couplings: [{f['min']:.6g}, {f['max']:.6g}]; independent countries {cb['independent_countries']:.6g}")
    return "\n".join(head + body + [foot])


# ----------------------------------------------------------------------------------------------------
def _build_question(ns) -> Question:
    t = QTYPES[ns.question]
    if t == "expected_loss":
        return Question.expected_loss()
    if t in ("exceedance", "stop_loss"):
        if ns.threshold is None:
            raise SystemExit(f"{ns.question} needs --threshold")
        return getattr(Question, t)(ns.threshold)
    if t in ("joint_attachment", "joint_exhaustion"):
        return getattr(Question, t)(tuple(ns.pair) if ns.pair else None)
    if t == "pooled_limit":
        if not ns.limits:
            raise SystemExit("pooled-limit needs --limits")
        return Question.pooled_limit(ns.limits)
    if t == "capital_for_reliability":
        return Question.capital_for_reliability(ns.reliability if ns.reliability is not None else 0.99)
    if t == "contingency":
        if ns.facility is None:
            raise SystemExit("contingency needs --facility")
        return Question.contingency(ns.facility, ns.trigger, ns.years)
    grid = {k: v for k, v in (("eq_share", ns.eq_share), ("rain_share", ns.rain_share), ("eq_multiplier", ns.eq_multiplier),
                              ("rain_multiplier", ns.rain_multiplier)) if v}
    if not grid:
        raise SystemExit("stress needs at least one of --eq-share --rain-share --eq-multiplier --rain-multiplier")
    inner_t = QTYPES[ns.inner]
    inner = Question(inner_t, threshold=ns.threshold, pair=tuple(ns.pair) if ns.pair else None,
                     limits=tuple(ns.limits) if ns.limits else None, reliability=ns.reliability, facility=ns.facility,
                     trigger=ns.trigger, years=ns.years)
    return Question.stress(grid, inner)


def _default_pair(spec):
    return tuple(spec.ids[:2])


def cmd_ask(ns):
    t0 = time.perf_counter()
    if ns.spec:
        req = json.loads(Path(ns.spec).read_text())
        if ns.method:
            req["method"] = ns.method
        out = solve_request(req)
        answers = [Answer.from_dict(a) for a in out["answers"] if isinstance(a, dict)]
    else:
        if not ns.question:
            raise SystemExit("give a question (e.g. exceedance) or --spec file.json")
        spec = load_spec(ns.pool)
        if QTYPES[ns.question] in ("joint_attachment", "joint_exhaustion") and not ns.pair:
            ns.pair = list(_default_pair(spec))
        if ns.question == "stress" and QTYPES[ns.inner] in ("joint_attachment", "joint_exhaustion") and not ns.pair:
            ns.pair = list(_default_pair(spec))
        q = _build_question(ns)
        budget = {"paths": ns.paths}
        if ns.seconds:
            budget["seconds"] = ns.seconds
        a = solve(spec, q, budget=budget, method=ns.method or "auto", seed=ns.seed)
        out = {"schema": "jointtail-v1", "answers": [a.to_dict()] if not isinstance(a, list) else [x.to_dict() for x in a],
               "timing": {"total_seconds": time.perf_counter() - t0}, "provenance": provenance(ns.seed)}
        answers = [a] if not isinstance(a, list) else a
    if ns.json:
        print(json.dumps(plain(out), indent=2))
    else:
        print("\n\n".join(format_answer(a) for a in answers))
    return 0


ROOT = Path(__file__).resolve().parent.parent
ELT_DEMO = ROOT / "data" / "elt" / "central_asia_stochastic_elt.csv"
ELT_IDS = ["KG", "TJ", "UZ", "KZ", "TM"]


def _slim(a: Answer, drop=("gap_distribution",)):
    d = a.to_dict()
    for k in drop:
        d["extra"].pop(k, None)
    return d


def adb_questions(paths=65536, seed=0):
    """The three M4 questions of the ADB Quantum Challenge, answered end to end from one command.

    1. How large a shared (pooled) limit should a CAREC regional pool buy?  (10 countries; shares of expected claims paid,
       capital for 95 / 99 / 99.5% reliability, against separate covers, and against the independence assumption.)
    2. How much does the dependence assumption matter for the Kyrgyz-Tajik bond?  (stress of the shared-earthquake and
       shared-rain shares for the pool exceedance, joint exhaustion and the pooled limit; model-free coupling range; the
       loading of the pool tranches against the issued notes' risk margin.)
    3. Can the method take a vendor-style event loss table and plan a contingent facility?  (the demo event set of
       src/elt for the five Central Asian countries: exceedance, pooled limit, and a contingent facility with the
       probability of simultaneous draws, the liquidity-gap quantiles and the countries that drive the joint tail.)
    """
    from .decide import pricing
    t_all = time.perf_counter()
    b = {"paths": paths}
    out = {}
    # --- 1. pooled limit for CAREC ---------------------------------------------------------------
    carec = PoolSpec.from_preset("carec10")
    limits = [100e6, 150e6, 200e6, 300e6, 400e6]
    a_pool = solve(carec, Question.pooled_limit(limits), budget=b, seed=seed)
    indep = carec.with_dependence(eq_multiplier=0.0, rain_share=0.0)
    a_ind = solve(indep, Question.pooled_limit(limits), budget=b, seed=seed)
    caps = {str(p): solve(carec, Question.capital_for_reliability(p), budget=b, seed=seed) for p in (0.95, 0.99, 0.995)}
    caps_ind = {str(p): solve(indep, Question.capital_for_reliability(p), budget=b, seed=seed) for p in (0.95, 0.99, 0.995)}
    sep = carec.max_loss
    out["q1_carec_pooled_limit"] = {
        "question": "How large a shared limit should the ten-country CAREC pool buy, and what does it give up against separate covers?",
        "pool": {"preset": "carec10", "countries": carec.ids, "separate_covers_total_usd": sep, "term_years": carec.term_years},
        "pooled_limit": _slim(a_pool), "pooled_limit_independent_countries": _slim(a_ind),
        "capital_for_reliability": {k: _slim(v) for k, v in caps.items()},
        "capital_for_reliability_independent_countries": {k: _slim(v) for k, v in caps_ind.items()},
        "reading": [
            f"A shared limit of {usd(r['limit'])} (instead of {usd(sep)} of separate covers) pays {pct(r['share'], 4)} of expected claims "
            f"and leaves Pr(L > limit) = {pct(r['prob_exceed'], 3)}" for r in a_pool.extra["per_limit"]],
        "capital_reading": [
            f"Reliability {k}: smallest shared limit {usd(v.value)} with dependence, {usd(caps_ind[k].value)} if the countries were independent"
            for k, v in caps.items()]}
    # --- 2. dependence stress for the bond --------------------------------------------------------
    bond = PoolSpec.from_preset("adb-base")
    grid = {"eq_share": [0.075, 0.25, 0.48], "rain_share": [0.02, 0.25]}
    s_exc = solve(bond, Question.stress(grid, Question.exceedance(80e6)), budget=b, seed=seed)
    s_je = solve(bond, Question.stress(grid, Question.joint_exhaustion(("KG", "TJ"))), budget=b, seed=seed)
    s_pl = solve(bond, Question.stress(grid, Question.pooled_limit([80e6])), budget=b, seed=seed)
    px = pricing.price(bond, tranches=[0, 40e6, 80e6, 120e6, 160e6], stress=grid, budget=b, seed=seed)
    cb = s_exc.extra.get("coupling_bounds") or {}
    out["q2_bond_dependence_stress"] = {
        "question": "How much does the dependence assumption move the pool tail of the Kyrgyz-Tajik bond, the pooled limit and the loading?",
        "pool": {"preset": "adb-base", "grid": grid},
        "exceedance_80m": _slim(s_exc), "joint_exhaustion": _slim(s_je), "pooled_limit_80m": _slim(s_pl),
        "pricing": px,
        "reading": ([f"Pr(L > US$80m) over the grid: {pct(s_exc.extra['best_value'], 4)} to {pct(s_exc.value, 4)}"
                     + (f"; over ALL couplings: [{pct(cb['full_coupling']['min'], 3)}, {pct(cb['full_coupling']['max'], 3)}]" if cb else "")]
                    + [f"Shared US$80m limit keeps {pct(s_pl.value, 4)} (worst cell) to {pct(s_pl.extra['best_value'], 4)} of expected payouts"])}
    # --- 3. ELT input and a contingent facility -------------------------------------------------------
    if not ELT_DEMO.exists():
        raise ValueError(f"demo event set {ELT_DEMO} not found; build it with `python -m src.elt.demo`")
    elt = PoolSpec.from_elt(ELT_DEMO, ELT_IDS, name="central-asia-demo-elt")
    facility = 100e6
    a_c = solve(elt, Question.contingency(facility, trigger=35e6), budget=b, seed=seed)
    a_e = solve(elt, Question.exceedance(160e6), budget=b, seed=seed)
    a_p = solve(elt, Question.pooled_limit([100e6, 160e6, 240e6]), budget=b, seed=seed)
    a_k = solve(elt, Question.capital_for_reliability(0.99), budget=b, seed=seed)
    att = a_c.extra.get("attribution") or {}
    top = sorted(att.get("countries", {}).items(), key=lambda kv: -kv[1]["share_of_draws"])[:2]
    out["q3_elt_contingency"] = {
        "question": "From an event loss table (the public-data demo event set), what is the chance of simultaneous draws on a contingent facility, how large is the liquidity gap, and who drives it?",
        "pool": {"input": "data/elt/central_asia_stochastic_elt.csv", "countries": ELT_IDS, "events": len(elt.events),
                 "footprint_edges": [[e.a, e.b] for e in elt.edges], "note": "illustrative public-data event set, not a vendor model"},
        "contingency": _slim(a_c), "exceedance_160m": _slim(a_e), "pooled_limit": _slim(a_p), "capital_99": _slim(a_k),
        "reading": [f"Facility {usd(facility)}, draw trigger US$35m per country: Pr(at least two countries draw) = {pct(a_c.value, 4)}; "
                    f"Pr(gap > 0) = {pct(a_c.extra['prob_gap'], 4)}; 99% gap quantile {usd(a_c.extra['gap_quantiles']['p99'])}"]
                   + ([f"Joint tail driven by {', '.join(c for c, _ in top)} ({', '.join(pct(v['share_of_draws'], 3) for _, v in top)} of draws); "
                       f"earthquake share {pct(att['peril_share']['earthquake'], 4)}"] if top else [])}
    answers = [a_pool, a_ind, s_exc, s_je, s_pl, a_c, a_e, a_p, a_k]
    out["meta"] = {
        "description": "The three M4 questions of the ADB Quantum Challenge answered end to end by `python -m jointtail adb-questions`.",
        "command": f"python -m jointtail adb-questions --paths {paths} --seed {seed}",
        "units": "US$ and probabilities per 3-year term; shares are of expected claims paid",
        "engine": f"jointtail {__version__}", "commit": provenance(seed)["commit"], "seed": seed, "paths": paths,
        "methods_used": sorted({a.method for a in answers}),
        "all_exact": bool(all(a.exact for a in answers)),
        "runtime_s": time.perf_counter() - t_all,
        "inputs": {"carec10": "results/wp2_carec.json calibration (via jointtail/presets.json)",
                   "adb-base": "brief Table 1-3 (src/model)", "elt": "data/elt/central_asia_stochastic_elt.csv",
                   "risk_margin_anchor": "results/finance.json"},
        "caveats": ["Public proxies, not the bond's trigger definitions or payout history; indicative, not a re-pricing.",
                    "The ELT is an illustrative public-data event set, not a vendor model.",
                    "Capital for reliability is on the US$2.5m loss grid of the engine."]}
    return out


def cmd_adb(ns):
    out = adb_questions(ns.paths, ns.seed)
    path = Path(ns.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(out), indent=1))
    if ns.json:
        print(json.dumps(plain(out), indent=1))
    else:
        for k in ("q1_carec_pooled_limit", "q2_bond_dependence_stress", "q3_elt_contingency"):
            print(f"\n== {k}: {out[k]['question']}")
            for line in out[k]["reading"] + out[k].get("capital_reading", []):
                print("  -", line)
        print(f"\nwrote {path} ({out['meta']['runtime_s']:.1f}s; methods {out['meta']['methods_used']}; all exact: {out['meta']['all_exact']})")
    return 0


def cmd_presets(ns):
    print("\n".join(presets()))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m jointtail", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"jointtail {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer one question about a pool")
    a.add_argument("question", nargs="?", choices=sorted(QTYPES), help="question type")
    a.add_argument("--pool", default="adb-base", help="preset name (see `presets`), kind:n synthetic graph, or a spec .json file")
    a.add_argument("--spec", help="jointtail-v1 request file (portfolio + questions); overrides --pool and the question")
    a.add_argument("--threshold", type=float, help="US$ (exceedance, stop-loss)")
    a.add_argument("--pair", nargs=2, metavar="ID", help="two country ids (joint-attachment, joint-exhaustion)")
    a.add_argument("--limits", nargs="+", type=float, help="US$ shared limits (pooled-limit)")
    a.add_argument("--reliability", type=float, help="e.g. 0.99 (capital)")
    a.add_argument("--facility", type=float, help="US$ facility size (contingency)")
    a.add_argument("--trigger", type=float, help="per-country loss level that triggers a draw, US$ (contingency)")
    a.add_argument("--years", type=float, help="horizon in years (contingency; default the pool's term)")
    a.add_argument("--inner", choices=sorted(set(QTYPES) - {"stress"}), default="exceedance", help="inner question of a stress grid")
    a.add_argument("--eq-share", nargs="+", type=float, help="stress: shared-earthquake conditional probability (brief 0.075)")
    a.add_argument("--rain-share", nargs="+", type=float, help="stress: shared rain share (brief 0.25)")
    a.add_argument("--eq-multiplier", nargs="+", type=float)
    a.add_argument("--rain-multiplier", nargs="+", type=float)
    a.add_argument("--method", help="auto (default), compare, pair, dense, junction, mps, mc, sobol, twist, rdpo")
    a.add_argument("--paths", type=int, default=65536, help="path budget of sampling methods (training included)")
    a.add_argument("--seconds", type=float, help="wall-clock budget of sampling methods (overrides --paths)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--json", action="store_true", help="print the jointtail-v1 output instead of a table")
    a.set_defaults(fn=cmd_ask)
    m = sub.add_parser("adb-questions", help="answer the three M4 questions end to end and write results/phase2/adb_questions.json")
    m.add_argument("--out", default="results/phase2/adb_questions.json")
    m.add_argument("--paths", type=int, default=65536)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--json", action="store_true")
    m.set_defaults(fn=cmd_adb)
    pr = sub.add_parser("presets", help="list preset pools")
    pr.set_defaults(fn=cmd_presets)
    ns = p.parse_args(argv)
    try:
        return ns.fn(ns)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
