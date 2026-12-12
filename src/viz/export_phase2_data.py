"""Phase 2 progress against the organisers' four objectives: frontend/public/data/phase2.json (page /phase2/) and
docs/phase2/REPORT.md.

Every figure is read from committed results files; only labels and sentence frames are typed here.
Run: PYTHONPATH=. python -m src.viz.export_phase2_data
"""
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
P2 = R / "phase2"
OUT = ROOT / "frontend" / "public" / "data" / "phase2.json"
REPORT = ROOT / "docs" / "phase2" / "REPORT.md"
REPO = "https://github.com/CL0908/adb-quantum-challenge/blob/main/"

TARGETS = ["expected_loss", "joint_attachment", "exceedance", "stop_loss", "joint_exhaustion"]
TARGET_LABEL = {"expected_loss": "Expected loss", "joint_attachment": "Joint attachment", "exceedance": "Pool exceedance",
                "stop_loss": "Stop-loss", "joint_exhaustion": "Joint exhaustion"}
SOLVER_KEY = dict(zip(TARGETS, ["term_expected_principal_loss_usd", "term_joint_attachment_probability",
                                "term_portfolio_loss_exceedance_probability", "term_portfolio_stop_loss_usd",
                                "term_both_bonds_exhausted_probability"]))
SCEN_LABEL = {"adb-base": "Base", "adb-independent": "Independent", "adb-common-shock": "Common shock",
              "adb-rain-stress": "Rain stress", "adb-rain-cover": "Rain cover"}
BRIEF4 = ["mc", "sobol", "stratified", "importance"]
METHOD_LABEL = {"mc": "Monte Carlo", "sobol": "Sobol QMC", "stratified": "Stratified", "importance": "Importance (twist)",
                "smc": "SMC on twist", "twist": "Exponential twisting", "rdpo_cold": "RDPO (cold)",
                "rdpo_amortised": "RDPO (amortised)", "rdpo_transfer": "RDPO (transfer)"}
FILES = {
    "m1": "phase2/bench_benchmark_numpy.json", "m1_before": "phase2/archive/bench_benchmark_numpy_pre_ce_ess.json",
    "m2": "phase2/dependence_trigger.json", "m2_finance": "finance.json",
    "m3_platform": "phase2/platform/job_10102_validation.json", "m3_quantum": "phase2/quantum_stage.json",
    "m3_regional": "phase2/solver_regional.json", "m4": "phase2/adb_questions.json",
    "m3_job_quantum": "phase2/platform/job_10103_adb_base_quantum.json",
    "m3_job_regional": {"carec10": "phase2/platform/job_10104_carec10.json",
                        "asia-pacific28": "phase2/platform/job_10105_asia_pacific28.json"},
}
JOB_IDS = {"m3_job_quantum": 10103, "carec10": 10104, "asia-pacific28": 10105}
SUITES = ["dense", "scaling", "pools"]


def m1_dense_note(sd, variants=None):
    """Why the dense part fails (diagnosis in docs/phase2/BENCH.md, "Dense cells"); numbers from the suite and
    variant files."""
    rng = sd.get("exceedance_range")
    r = sd.get("twist_paths_per_rdpo_path")
    txt = ("On these graphs" + (f" (exceedance probabilities {rng[0]:.1e} to {rng[1]:.1e})" if rng else "")
           + (f" twisting runs {r:.0f} times as many paths as RDPO in the same CPU time (median), and" if r else "")
           + " RDPO's training either stops short of the target level or overshoots it")
    best = None
    for v in variants or []:
        dv = (v["suites"].get("dense") or {}).get("after", {}).get("rdpo_cold")
        if dv and dv.get("twist") and (best is None or dv["twist"]["median_ratio"] < best[1]["twist"]["median_ratio"]):
            best = (v, dv, v["suites"]["dense"]["before"]["rdpo_cold"])
    if best:
        v, a, b = best
        phrase = {"fallback": "warm-start fallback", "overshoot": "overshoot check", "both": "two training changes together"}
        txt += (f". With the {phrase[v['variant']]} the median gap to twisting falls from {b['twist']['median_ratio']:.0f}x to "
                f"{a['twist']['median_ratio']:.0f}x" + (f", with {a['twist']['within_2x']} of {a['twist']['cells']} cells within 2x"
                                                        if a['twist']['within_2x'] else ", still outside 2x in every cell"))
    return txt + "; see BENCH.md, \"Dense cells\"."


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def load(rel):
    p = R / rel
    return json.loads(p.read_text()) if p.exists() else None


def provenance(rel):
    log = git("log", "-1", "--format=%h %cs %ct", "--", f"results/{rel}")
    commit, date, ts = (log.split() + [None, None, None])[:3] if log else ("uncommitted", None, None)
    return {"file": f"results/{rel}", "url": REPO + f"results/{rel}", "commit": commit, "date": date,
            "ts": int(ts) if ts else None}


# ---------------------------------------------------------------------------------------------- M1
def m1():
    d, before = load(FILES["m1"]), load(FILES["m1_before"])
    blk = d["M1"]["auto"]
    cold, amo = blk["all_cells"]["rdpo_cold"], blk["all_cells"]["rdpo_amortised"]
    cells = []
    for c in d["cells"]:
        rr = c["rel_rmse"]
        best = min(BRIEF4, key=lambda m: rr[m])
        sc, t = c["cell"].split("|")
        cells.append({"scenario": sc, "scenario_label": SCEN_LABEL.get(sc, sc), "target": t,
                      "rel_rmse": {m: rr.get(m) for m in BRIEF4 + ["smc", "rdpo_cold", "rdpo_amortised"]},
                      "best_brief4": best, "ratio_cold": rr["rdpo_cold"] / rr[best],
                      "ratio_amortised": rr["rdpo_amortised"] / rr[best], "seconds": c["S_seconds"],
                      "coverage_cold": c["ci_coverage"]["rdpo_cold"], "reps": c["reps"]})
    out = {
        "provenance": [provenance(FILES["m1"]), provenance(FILES["m1_before"])],
        "machine": d["meta"]["machine"], "versions": d["meta"]["versions"], "protocol": d["protocol"],
        "criterion": {"cells": blk["M1_criterion"]["cells"], "required": blk["M1_criterion"]["required_wins_vs_brief4"],
                      "cold": cold["wins_vs_brief4"], "amortised": amo["wins_vs_brief4"],
                      "cold_time_normalised": blk.get("time_normalised", {}).get("rdpo_cold", {}).get("wins_vs_brief4"),
                      "cold_before": before["M1"]["auto"]["all_cells"]["rdpo_cold"]["wins_vs_brief4"] if before else None,
                      "amortised_before": before["M1"]["auto"]["all_cells"]["rdpo_amortised"]["wins_vs_brief4"] if before else None},
        "by_target": [{"target": t, "label": TARGET_LABEL[t], "cold": cold["wins_vs_brief4_by_target"][t],
                       "amortised": amo["wins_vs_brief4_by_target"][t]} for t in TARGETS],
        "vs_twist_cold": cold["vs_twist"], "vs_twist_amortised": amo["vs_twist"],
        "reps": d["cells"][0]["reps"], "cells": cells, "suites": {},
        "anchor_paths": d["cells"][0]["size"]["rdpo_cold"],
    }
    if before:
        bc = {c["cell"]: c for c in before["cells"]}
        out["before_after"] = [{"cell": c["scenario"] + "|" + c["target"], "label": c["scenario_label"],
                                "before": bc[c["scenario"] + "|" + c["target"]]["rel_rmse"]["rdpo_cold"],
                                "after": c["rel_rmse"]["rdpo_cold"]} for c in cells if c["target"] == "joint_exhaustion"]
    out["variants"] = m1_variants()
    pq = load("phase2/bench_per_query_benchmark_numpy.json")
    out["equal_paths"] = ({"provenance": provenance("phase2/bench_per_query_benchmark_numpy.json"), **pq["summary"]}
                          if pq else None)
    for s in SUITES:
        sd = load(f"phase2/bench_{s}_numpy.json")
        if not sd:
            out["suites"][s] = None
            continue
        b = next(iter(sd["M1"].values()))
        main = b.get("all_cells") or b.get("dense_threshold_cells") or {}
        out["suites"][s] = {"provenance": provenance(f"phase2/bench_{s}_numpy.json"),
                            "budget_s": next(iter(sd["M1"])), "cells": len(sd["cells"]),
                            "summary": main, "time_normalised": b.get("time_normalised"),
                            "rows": [{"cell": c["cell"], "rel_rmse": c["rel_rmse"], "seconds": c["S_seconds"]}
                                     for c in sd["cells"]],
                            "exceedance_range": [min(c["mu"] for c in sd["cells"] if c["target"] == "exceedance"),
                                                 max(c["mu"] for c in sd["cells"] if c["target"] == "exceedance")]
                            if any(c["target"] == "exceedance" for c in sd["cells"]) else None,
                            "twist_paths_per_rdpo_path": sorted(c["size"]["twist"] / c["size"]["rdpo_cold"]
                                                                for c in sd["cells"] if c["size"].get("twist"))[
                                len(sd["cells"]) // 2] if all(c["size"].get("twist") for c in sd["cells"]) else None}
    return out


# ---------------------------------------------------------------------- M1: training changes, before / after
VARIANT_ORDER = ["fallback", "overshoot", "both"]
VARIANT_LABEL = {"fallback": "Warm-start fallback", "overshoot": "Overshoot check", "both": "Both changes"}
VARIANT_WHAT = {
    "fallback": "if training never reaches the target level, estimate with the warm start it began from (the exponential twist)",
    "overshoot": "stop training when a training batch's estimate falls below 1/100 of the largest so far, and estimate with "
                 "the policy that drew the largest, from fresh paths",
    "both": "the two changes together"}
EQ_SUITES = ["benchmark", "dense", "scaling", "pools"]
RDPO_V = ["rdpo_cold", "rdpo_amortised", "rdpo_transfer"]


def _m1_brief(o):
    if not o:
        return None
    tw = o.get("vs_twist")
    return {"cells": o["cells"], "wins_vs_brief4": o.get("wins_vs_brief4"), "cells_vs_brief4": o.get("cells_vs_brief4"),
            "wins_vs_all": o["wins_vs_all_baselines"],
            "twist": {"median_ratio": tw["median_ratio"], "within_2x": tw["within_2x"], "cells": tw["cells"]} if tw else None}


def m1_variants():
    """Before / after of the two training changes (bench/variants.py: published budgets and seeds, baselines reused)."""
    out = []
    for v in VARIANT_ORDER:
        suites, provs = {}, []
        for s in EQ_SUITES:
            rel = f"phase2/variants/{s}_{v}.json"
            d = load(rel)
            if not d or d["cells_done"] < d["cells_total"]:
                suites[s] = None
                continue
            provs.append(provenance(rel))
            fi = [c["fit_info"]["rdpo_cold"] for c in d["cells"] if c["fit_info"].get("rdpo_cold")]

            def moved(m, sign):
                return sum(1 for c in d["cells"] if m in c["rel_rmse_after"] and
                           sign * (c["rel_rmse_after"][m] - c["rel_rmse_before"][m]) > 1e-9 * c["rel_rmse_before"][m])
            suites[s] = {"cells": d["cells_done"],
                         "before": {m: _m1_brief(d["M1_before"].get(m)) for m in RDPO_V if m in d["M1_before"]},
                         "after": {m: _m1_brief(d["M1_after"].get(m)) for m in RDPO_V if m in d["M1_after"]},
                         "cold_fits": sum(f["reps"] for f in fi), "cold_tripped": sum(f["overshoot_tripped"] for f in fi),
                         "cold_fallback": sum(f["warm_start_fallback"] for f in fi),
                         "budget_cut": sum(1 for c in d["cells"] for x in c["recalibrated"].values() if x),
                         "cold_better": moved("rdpo_cold", -1), "cold_worse": moved("rdpo_cold", 1),
                         "moved": {m: [moved(m, -1), moved(m, 1)] for m in RDPO_V},
                         "much_worse": [{"cell": c["cell"], "method": m, "before": c["rel_rmse_before"][m],
                                         "after": c["rel_rmse_after"][m], "budget_cut": bool(c["recalibrated"].get(m))}
                                        for c in d["cells"] for m in RDPO_V
                                        if m in c["rel_rmse_after"] and c["rel_rmse_after"][m] > 1.5 * c["rel_rmse_before"][m]],
                         "rows": [{"cell": c["cell"], "before": c["rel_rmse_before"].get("rdpo_cold"),
                                   "after": c["rel_rmse_after"].get("rdpo_cold"), "twist": c["rel_rmse_before"].get("twist")}
                                  for c in d["cells"]]}
        pq, th = load(f"phase2/variants/per_query_{v}.json"), load(f"phase2/variants/throughput_{v}.json")
        provs += [provenance(f"phase2/variants/{k}_{v}.json") for k, x in (("per_query", pq), ("throughput", th)) if x]
        out.append({"variant": v, "label": VARIANT_LABEL[v], "what": VARIANT_WHAT[v], "suites": suites,
                    "per_query": pq["summary"] if pq else None,
                    "fit_seconds": [{"problem": r["problem"], "before": r["fit_seconds_default"], "after": r["fit_seconds_variant"],
                                     "acted": r.get("change_acted")} for r in th["rows"]] if th else None,
                    "complete": all(suites.values()) and bool(pq) and bool(th), "provenance": provs})
    return out


# ---------------------------------------------------------------------------------------------- M2
def m2():
    d, fin = load(FILES["m2"]), load(FILES["m2_finance"])
    sh = d["shares"]
    eq, rain = sh["earthquake"], sh["rain"]
    rng = d["ranges"]
    mf = d["meta"]["model_free_range_prob_exceed"]
    brief_exc = fin["coupling_bounds"]["targets"]["prob_exceed"]["points"]["brief"]["value"]
    prim = rng["eq_primary__rain_primary"]
    widest = max(rng.values(), key=lambda r: r["prob_exceed"]["ci95"][1] - r["prob_exceed"]["ci95"][0])
    widest_key = next(k for k, v in rng.items() if v is widest)
    return {
        "provenance": [provenance(FILES["m2"]), provenance(FILES["m2_finance"])],
        "shares": {
            "earthquake": {"brief": eq["brief"], "phase1": eq["phase1_loss_years"],
                           "trigger": {"point": eq["trigger_primary"]["point"], "ci95": eq["trigger_primary"]["ci95"],
                                       "design": eq["trigger_primary"]["design"]},
                           "ground_motion": eq["trigger_ground_motion"], "design_envelope_ci95": eq["design_envelope_ci95"]},
            "rain": {"brief": rain["brief"], "phase1": rain["phase1_stations_q20"],
                     "trigger": {"point": rain["trigger_primary"]["point"], "ci95": rain["trigger_primary"]["ci95"],
                                 "config": rain["trigger_primary"]["config"]}},
        },
        "prob_exceed_80m": {"brief": brief_exc, "model_free": mf, "primary": prim["prob_exceed"],
                            "widest_variant": {"key": widest_key, **widest["prob_exceed"]},
                            "joint_exhaustion_primary": prim["joint_exhaustion"],
                            "joint_exhaustion_brief": load("exact.json")["scenarios"]["adb-base"]["values"][SOLVER_KEY["joint_exhaustion"]],
                            "delivered_fraction_primary": prim["delivered_fraction"]},
        "sources": d["meta"]["sources"], "choices": d["meta"]["choices"],
    }


# ---------------------------------------------------------------------------------------------- M3
def _close(a, b, rtol=1e-9):
    """Same structure and values; floats equal to rtol (the Platform and a local run differ only in the last bit)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or abs(a - b) <= rtol * max(abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], rtol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, rtol) for x, y in zip(a, b))
    return a == b


Q_FIELDS = ("amplitude", "amplitude_direct_loading", "amplitude_gain", "M", "tilt_eta_per_full_limit", "per_path_rel_variance")
Q_RUN_FIELDS = ("value", "ci95", "A_calls", "max_grover_power", "rounds", "covers_exact", "guard", "reported_value")


def platform_v030(q, reg):
    """Solver 0.3.0 jobs on the Platform against the local runs with the same library versions."""
    jq = load(FILES["m3_job_quantum"])
    if not jq:
        return None
    lq = q["scenarios"]["adb-base"]["quantum"]["targets"]
    n = ok = 0
    be, slow = [], []
    for t, v in jq["quantum"]["targets"].items():
        for k in Q_FIELDS:
            n += 1; ok += _close(v[k], lq[t][k])
        for r, lr in zip(v["runs"], lq[t]["runs"]):
            for k in Q_RUN_FIELDS:
                n += 1; ok += _close(r[k], lr[k])
        be.append(v["runs"][0]["break_even_seconds_per_A"] * 1e6)
        slow.append(v["rdpo_seconds_per_path"] / lq[t]["rdpo_seconds_per_path"])
    jobs = [{"job": JOB_IDS["m3_job_quantum"], "what": "adb-base, quantum stage", "provenance": provenance(FILES["m3_job_quantum"]),
             "total_s": jq["timing"]["total_s"], "quantum_s": jq["timing"]["quantum_s"], "fields": n, "matching": ok}]
    local = {r["pool"]: r for r in reg["runs"].values()}
    for pool, rel in FILES["m3_job_regional"].items():
        j = load(rel)
        if not j:
            continue
        la = local[pool]["answers"]
        keys = ("value", "ci95", "exact", "method", "paths")
        m = sum(all(_close(a[k], b[k]) for k in keys) for a, b in zip(j["answers"], la))
        jobs.append({"job": JOB_IDS[pool], "what": pool, "pool": pool, "n": j["inputs_used"]["n"], "provenance": provenance(rel),
                     "total_s": j["timing"]["total_s"], "questions": len(j["answers"]),
                     "exact": sum(a["exact"] for a in j["answers"]), "skipped": len(j["skipped"]),
                     "fields": len(la), "matching": m})
    slow.sort()
    return {"solver_version": jq["solver"]["version"], "git_commit": jq["solver"]["git_commit"], "runtime": jq["solver"]["runtime"],
            "jobs": jobs, "break_even_us": [min(be), max(be)], "rdpo_slowdown": slow[len(slow) // 2]}


def m3():
    job, q, reg = load(FILES["m3_platform"]), load(FILES["m3_quantum"]), load(FILES["m3_regional"])
    v = job["validation"]
    platform = {"job": 10102, "provenance": provenance(FILES["m3_platform"]), "solver_version": job["solver"]["version"],
                "runtime": job["solver"]["runtime"], "seeds": v["runs"], "seconds_one_run": job["timing"]["sampling_s"],
                "seconds_total": job["timing"]["total_s"],
                "pooled": {m: {k: v["pooled"][m][k] for k in ("covered", "intervals", "coverage", "coverage_ci95",
                                                              "max_abs_rel_error")} for m in v["pooled"]},
                "median_half_width": {t: {m: v["targets"][SOLVER_KEY[t]][m]["median_rel_half_width"] for m in v["pooled"]}
                                      for t in TARGETS}}
    rows, acc, rep = [], {}, {}
    for sc, s in q["scenarios"].items():
        for t in TARGETS:
            qt = s["quantum"]["targets"][SOLVER_KEY[t]]
            ideal = qt["runs"][0]
            rows.append({"scenario": sc, "target": t, "amplitude": qt["amplitude"], "gain": qt["amplitude_gain"],
                         "covers": ideal["covers_exact"], "rel_error": ideal["rel_error"], "a_calls": ideal["A_calls"],
                         "rdpo_paths": ideal["classical_paths_same_half_width"]["rdpo"],
                         "mc_paths": ideal["classical_paths_same_half_width"]["mc"],
                         "break_even_us": ideal["break_even_seconds_per_A"] * 1e6})
            for r in qt["runs"]:
                acc.setdefault(r["two_qubit_error"], []).append(r["guard"] == "accepted")
                rep.setdefault(r["two_qubit_error"], []).append(r["reported_rel_error"])
    by_t = {t: [r for r in rows if r["target"] == t] for t in TARGETS}
    quantum = {"provenance": provenance(FILES["m3_quantum"]), "solver": q["meta"]["solver"],
               "definition": next(iter(q["scenarios"].values()))["quantum"]["definition"],
               "eps_rel": next(iter(q["scenarios"].values()))["quantum"]["eps_rel"],
               "ideal_covered": sum(r["covers"] for r in rows), "cases": len(rows),
               "ideal_max_rel_error": max(r["rel_error"] for r in rows),
               "per_target": [{"target": t, "label": TARGET_LABEL[t],
                               "ratio": [min(r["rdpo_paths"] / r["a_calls"] for r in by_t[t]),
                                         max(r["rdpo_paths"] / r["a_calls"] for r in by_t[t])],
                               "mc_ratio": [min(r["mc_paths"] / r["a_calls"] for r in by_t[t]),
                                            max(r["mc_paths"] / r["a_calls"] for r in by_t[t])],
                               "gain": [min(r["gain"] for r in by_t[t]), max(r["gain"] for r in by_t[t])],
                               "a_calls": [min(r["a_calls"] for r in by_t[t]), max(r["a_calls"] for r in by_t[t])]}
                              for t in TARGETS],
               "break_even_us": [min(r["break_even_us"] for r in rows), max(r["break_even_us"] for r in rows)],
               "noise": [{"p2": p, "accepted": sum(a), "cases": len(a), "max_reported_rel_error": max(rep[p])}
                         for p, a in sorted(acc.items())],
               "rows": rows}
    st = load("structured.json")
    if st:
        ex = st["scaling"][0]["exceedance"]
        quantum["ft_seconds_per_call"] = ex["qae_runtime_s"] / ex["qae_calls"]
        quantum["ft_source"] = provenance("structured.json")
        quantum["ft_logical_qubits"] = st["scaling"][0]["A"]["logical_qubits"]
        quantum["ft_toffoli_per_A"] = st["scaling"][0]["A"]["toffoli"]
        quantum["ft_physical_qubits"] = ex["qae_phys_qubits"]
    regional = {"provenance": provenance(FILES["m3_regional"]), "solver": reg["meta"]["solver"],
                "runs": [{"dataset": k, "pool": r["pool"], "n": r["n"], "wall_s": r["wall_s"], "peak_rss_mb": r["peak_rss_mb"],
                          "questions": len(r["answers"]), "exact": sum(a["exact"] for a in r["answers"]),
                          "answers": [{"type": a["question"]["type"], "method": a["method"], "exact": a["exact"],
                                       "value": a["value"] if isinstance(a["value"], (int, float)) else None,
                                       "ci95": a["ci95"], "seconds": a["seconds"]} for a in r["answers"]]}
                         for k, r in reg["runs"].items()]}
    gpu = []
    for f in sorted(P2.glob("bench_*_jax.json")):
        dev = json.loads(f.read_text())["meta"].get("backend", {}).get("device")
        gpu.append({"file": f"results/phase2/{f.name}", "device": dev})
    return {"platform": platform, "quantum": quantum, "regional": regional, "platform_v030": platform_v030(q, reg),
            "accelerator_runs": gpu, "gpu_run": any(g["device"] not in (None, "cpu") for g in gpu)}


# ---------------------------------------------------------------------------------------------- M4
def m4():
    d = load(FILES["m4"])
    q1, q2, q3 = d["q1_carec_pooled_limit"], d["q2_bond_dependence_stress"], d["q3_elt_contingency"]
    lim = q1["pooled_limit"]["extra"]["per_limit"]
    cap = {k: {"dependent": v["value"], "independent": q1["capital_for_reliability_independent_countries"][k]["value"]}
           for k, v in q1["capital_for_reliability"].items()}
    exc_tab = q2["exceedance_80m"]["extra"]["table"]
    pl_tab = q2["pooled_limit_80m"]["extra"]["table"]
    jx_tab = q2["joint_exhaustion"]["extra"]["table"]
    c = q3["contingency"]["extra"]
    att = c["attribution"]["countries"]
    top = sorted(att.items(), key=lambda kv: -kv[1]["share_of_draws"])[:2]
    return {
        "provenance": [provenance(FILES["m4"])], "command": d["meta"]["command"], "all_exact": d["meta"]["all_exact"],
        "runtime_s": d["meta"]["runtime_s"], "methods_used": d["meta"]["methods_used"],
        "q1": {"question": q1["question"], "countries": q1["pool"]["countries"],
               "separate_total": q1["pool"]["separate_covers_total_usd"], "expected_loss": q1["pooled_limit"]["extra"]["expected_loss"],
               "limits": [{"limit": x["limit"], "share": x["share"], "prob_exceed": x["prob_exceed"]} for x in lim],
               "capital": cap},
        "q2": {"question": q2["question"], "grid": q2["pool"]["grid"],
               "exceedance": [{"eq_share": r["eq_share"], "rain_share": r["rain_share"], "value": r["value"]} for r in exc_tab],
               "pooled_80m": [{"eq_share": r["eq_share"], "rain_share": r["rain_share"], "value": r["value"]} for r in pl_tab],
               "joint_exhaustion": [{"eq_share": r["eq_share"], "rain_share": r["rain_share"], "value": r["value"]} for r in jx_tab],
               "model_free": load(FILES["m2"])["meta"]["model_free_range_prob_exceed"],
               "spreads": [{"country": b["country"], "el_rate": b["expected_loss_rate"], "spread": b["indicative_spread"]}
                           for b in q2["pricing"]["bonds"]], "risk_margin_multiple": q2["pricing"]["risk_margin_multiple"]},
        "q3": {"question": q3["question"], "countries": q3["pool"]["countries"], "events": q3["pool"]["events"],
               "note": q3["pool"]["note"], "facility": q3["contingency"]["question"]["facility"],
               "trigger": q3["contingency"]["question"]["trigger"], "prob_two_or_more": q3["contingency"]["value"],
               "prob_gap": c["prob_gap"], "expected_gap": c["expected_gap"], "gap_p99": c["gap_quantiles"]["p99"],
               "drivers": [{"country": k, "share": v["share_of_draws"]} for k, v in top],
               "earthquake_share": c["attribution"]["peril_share"]["earthquake"]},
    }


# ---------------------------------------------------------------------------------------------- report
def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def musd(x):
    return f"US${x / 1e6:,.0f}m" if x >= 1e7 else f"US${x / 1e6:,.1f}m"


def report(o):
    a, b, c, d = o["m1"], o["m2"], o["m3"], o["m4"]
    cr = a["criterion"]
    L = [f"# Phase 2 report: progress against the four objectives",
         "",
         f"Generated by `PYTHONPATH=. python -m src.viz.export_phase2_data` from the results files listed under each "
         f"section (data as of {o['asof']['date']}, commit {o['asof']['commit']}). Do not edit numbers by hand: rerun "
         f"the script. The same numbers feed the site's Phase 2 page (`/phase2/`).",
         "",
         "## 1. Benchmark against classical methods (M1)",
         "",
         f"Equal CPU time, everything charged: each baseline gets as many paths as it can run in the time RDPO needs "
         f"to train and estimate at {a['anchor_paths']:,} paths ({a['reps']} replications per cell, one thread, "
         f"{a['machine']['cpu']}). Relative RMSE against exact values.",
         "",
         f"* **RDPO trained inside the budget (cold) beats the best of the brief's four methods in {cr['cold']} of "
         f"{cr['cells']} cells** (milestone: {cr['required']}); {cr['cold_time_normalised']} of {cr['cells']} when each "
         f"run is normalised to the same time. With a policy trained once and reused (amortised): {cr['amortised']} of "
         f"{cr['cells']}.",
         f"* Before the Phase 2 refit rule (keep refitting at the target level until the weights are spread): "
         f"{cr['cold_before']} of {cr['cells']} cold, {cr['amortised_before']} amortised.",
         "* By target: " + "; ".join(f"{t['label']} {t['cold']} cold, {t['amortised']} amortised" for t in a["by_target"]) + ".",
         f"* Against exponential twisting on the {a['vs_twist_cold']['cells']} threshold cells: median RMSE ratio "
         f"{a['vs_twist_cold']['median_ratio']:.2f} (cold), {a['vs_twist_amortised']['median_ratio']:.2f} (amortised); "
         f"within 2x in {a['vs_twist_cold']['within_2x']}/{a['vs_twist_cold']['cells']} cells.",
         *([f"* At equal paths instead of equal time (the Phase 1 protocol), cold RDPO beats the best of the four in "
            f"{a['equal_paths']['rdpo_cold']['wins_vs_brief4']} of {a['equal_paths']['rdpo_cold']['cells']} cells (median "
            f"{a['equal_paths']['rdpo_cold']['median_ratio_best_baseline_over_rdpo']:.1f}x lower RMSE), amortised in "
            f"{a['equal_paths']['rdpo_amortised']['wins_vs_brief4']}: the gap to equal time is the cost of training and "
            f"of RDPO's slower paths."] if a.get("equal_paths") else []),
         "* Where RDPO does not win: expected loss and joint attachment are common events, where Sobol and stratified "
         "sampling are cheap and already accurate; RDPO's training cost does not pay off there.",
         ""]
    if a.get("before_after"):
        L += ["Joint exhaustion, relative RMSE of cold RDPO before and after the refit rule:", "",
              "| scenario | before | after |", "|---|---|---|"]
        L += [f"| {r['label']} | {pct(r['before'], 2)} | {pct(r['after'], 2)} |" for r in a["before_after"]]
        L += [""]
    for s in SUITES:
        sd = a["suites"].get(s)
        if not sd:
            L += [f"* `{s}` suite: not finished yet in this report."]
            continue
        cold = sd["summary"].get("rdpo_cold", {})
        tw = cold.get("vs_twist") or {}
        bud = "each cell's budget is RDPO's time at its anchor" if sd["budget_s"] == "auto" else f"{sd['budget_s']} s budget"
        L += [f"* `{s}` suite ({sd['cells']} cells, {bud}): cold RDPO best of all methods in "
              f"{cold.get('wins_vs_all_baselines', '-')}/{cold.get('cells', '-')}; against twisting median ratio "
              f"{tw.get('median_ratio', float('nan')):.2f}, within 2x in {tw.get('within_2x', '-')}/{tw.get('cells', '-')}."]
    dn = (a["suites"].get("dense") or {}).get("summary", {}).get("rdpo_cold", {}).get("vs_twist")
    if dn:
        ok = dn["within_2x"] == dn["cells"]
        L += ["", f"**Milestone M1.** Benchmark part {'met' if cr['cold'] >= cr['required'] else 'not met'} "
              f"({cr['cold']} of {cr['cells']} against {cr['required']} required). Dense part (within 2x of twisting on the "
              f"dense threshold cells) {'met' if ok else 'not met'}: {dn['within_2x']} of {dn['cells']}."
              + ("" if ok else " " + m1_dense_note(a["suites"]["dense"], a.get("variants")))]
    dg = load("phase2/dense_diagnosis.json")
    if dg:
        med = lambda xs: float(np.median(xs))
        L += ["", "Dense diagnosis (`tools/dense_diagnosis.py`, four seeds; median absolute relative error; the last two "
              "columns are a fresh rollout of the final RDPO policy):", "",
              "| cell | paths | twisting | RDPO | runs that reached the level | RDPO with warm-start fallback | RDPO with overshoot check (fired) | share of paths hitting the event | its estimate / exact |",
              "|---|---|---|---|---|---|---|---|---|"]
        for dc in dg["cells"]:
            by = {}
            for r in dc["runs"]:
                by.setdefault(r["paths"], {})[r["method"]] = r
            for B, m in sorted(by.items()):
                tw = m["twist"]["rel_errors"]; rd = m["rdpo"]["fits"]; fb = m["rdpo_fallback"]["fits"]
                ov = m.get("rdpo_overshoot", {}).get("fits")
                L += [f"| {dc['cell']} | {B:,} | {pct(med(np.abs(tw)), 1)} | {pct(med([abs(f['rel_error']) for f in rd]), 1)} | "
                      f"{sum(f['reached_level'] for f in rd)} of {len(rd)} | {pct(med([abs(f['rel_error']) for f in fb]), 1)} | "
                      + (f"{pct(med([abs(f['rel_error']) for f in ov]), 1)} ({sum(bool(f.get('overshoot_tripped')) for f in ov)} of {len(ov)}) | " if ov else "- | ")
                      + f"{pct(med([f['final_policy']['hit_share'] for f in rd]), 1)} | "
                      f"{med([f['final_policy']['estimate_rel'] for f in rd]):.2g} |"]
        out_files = [provenance("phase2/dense_diagnosis.json")]
    else:
        out_files = []
    L += variants_report(a.get("variants") or [])
    L += ["", "Sources: " + ", ".join(f"[`{p['file']}`]({p['url']})" for p in
                                      [*a["provenance"], *[sd["provenance"] for sd in a["suites"].values() if sd],
                                       *[p for v in a.get("variants") or [] for p in v["provenance"]],
                                       *([a["equal_paths"]["provenance"]] if a.get("equal_paths") else []), *out_files])
          + "; details in `docs/phase2/BENCH.md`.", ""]

    eq, rn, pe = b["shares"]["earthquake"], b["shares"]["rain"], b["prob_exceed_80m"]
    L += ["## 2. Extreme events across borders (M2)", "",
          "Trigger-level dependence of the two countries, from public data (gridded rainfall, the USGS catalogue with "
          "a ground-motion proxy), each with a bootstrap interval:", "",
          "| shared share | brief | Phase 1 (loss records / stations) | Phase 2 trigger level (95% CI) |", "|---|---|---|---|",
          f"| earthquake | {pct(eq['brief'])} | {pct(eq['phase1']['point'], 0)} [{pct(eq['phase1']['ci95'][0], 0)}, {pct(eq['phase1']['ci95'][1], 0)}] | "
          f"{pct(eq['trigger']['point'])} [{pct(eq['trigger']['ci95'][0])}, {pct(eq['trigger']['ci95'][1])}] |",
          f"| rain | {pct(rn['brief'])} | {pct(rn['phase1']['point'])} [{pct(rn['phase1']['ci95'][0])}, {pct(rn['phase1']['ci95'][1])}] | "
          f"{pct(rn['trigger']['point'])} [{pct(rn['trigger']['ci95'][0], 2)}, {pct(rn['trigger']['ci95'][1])}] |", "",
          f"* Pool payout probability Pr(L > US$80m): brief {pct(pe['brief'], 2)}; over all couplings of the brief's "
          f"marginals [{pct(pe['model_free'][0])}, {pct(pe['model_free'][1], 2)}]; **constrained by the data: median "
          f"{pct(pe['primary']['median'], 2)}, 95% range [{pct(pe['primary']['ci95'][0], 2)}, {pct(pe['primary']['ci95'][1], 2)}]**, "
          f"and [{pct(pe['widest_variant']['ci95'][0], 2)}, {pct(pe['widest_variant']['ci95'][1], 2)}] under the widest set "
          f"of design variants. The milestone asked for a range narrower than the model-free one.",
          f"* Joint exhaustion under the data-constrained law: median {pe['joint_exhaustion_primary']['median']:.2e} "
          f"(brief model {pe['joint_exhaustion_brief']:.2e} is inside its 95% range [{pe['joint_exhaustion_primary']['ci95'][0]:.2e}, "
          f"{pe['joint_exhaustion_primary']['ci95'][1]:.2e}]).",
          "* These are public proxies of the triggers, not the bond's calculation-agent definitions: indicative, not a "
          "re-pricing.", "",
          "Sources: " + ", ".join(f"[`{p['file']}`]({p['url']})" for p in b["provenance"]) + "; method in `docs/phase2/DATA.md`.", ""]

    pl, qu, rg = c["platform"], c["quantum"], c["regional"]
    rd = pl["pooled"]["rdpo"]
    tw = pl["pooled"]["exponential_twisting"]
    L += ["## 3. Feasibility and scalability (M3)", "",
          f"* **QCentroid Platform.** The solver runs as a Platform job (1/4 vCPU, 512 MB, 2-minute limit; Python "
          f"{pl['runtime']['python']}, numpy {pl['runtime']['numpy']}, scipy {pl['runtime']['scipy']}). Job {pl['job']} "
          f"(solver {pl['solver_version']}) re-ran the three samplers on {pl['seeds']} fresh seeds of the base case: RDPO's "
          f"intervals contained the exact value {rd['covered']} times in {rd['intervals']} (Wilson 95% "
          f"[{pct(rd['coverage_ci95'][0])}, {pct(rd['coverage_ci95'][1])}]), worst relative error {pct(rd['max_abs_rel_error'])}; "
          f"exponential twisting {tw['covered']}/{tw['intervals']}, worst {pct(tw['max_abs_rel_error'])}. One full run "
          f"took {pl['seconds_one_run']:.1f} s. A local run with the same library versions reproduces the job exactly.",
          f"* **Regional pools on the Platform.** From solver 0.3.0 the build carries the jointtail library: "
          + "; ".join(f"{r['pool']} ({r['n']} countries): {r['questions']} questions in {r['wall_s']:.1f} s, "
                      f"{r['exact']} exact, peak {r['peak_rss_mb']:.0f} MB" for r in rg["runs"])
          + " (local run with the Platform's library versions; an exact solve over 150 MB of working memory is sampled "
            "instead).",
          *([f"* **Solver {c['platform_v030']['solver_version']} on the Platform.** "
             + "; ".join(f"{'Job' if i == 0 else 'job'} {j['job']} ({j['what']}): {j['total_s']:.1f} s"
                         + (f", {j['exact']} of {j['questions']} exact, {j['skipped']} skipped" if "questions" in j else
                            f" (quantum stage {j['quantum_s']:.1f} s)")
                         + f", {j['matching']} of {j['fields']} {'answers' if 'questions' in j else 'fields'} equal to the local run"
                         for i, j in enumerate(c["platform_v030"]["jobs"]))
             + f". RDPO is about {c['platform_v030']['rdpo_slowdown']:.1f} times slower per path on the Platform's 1/4 vCPU, "
               f"so there one application of the state preparation would have to take "
               f"{c['platform_v030']['break_even_us'][0]:.0f}-{c['platform_v030']['break_even_us'][1]:.0f} microseconds "
               f"to break even (base case)."] if c.get("platform_v030") else []),
          f"* **Guarded quantum stage (emulated).** Every job also runs Q-RDPO's amplitude-estimation stage on a CPU "
          f"emulation (no quantum hardware): tilted product-form loading with the amplitude exact from all 100^3 paths, "
          f"iterative amplitude estimation to {pct(qu['eps_rel'], 0)} relative half-width, a depolarising-noise sweep and "
          f"a guard that falls back to RDPO. Noise-free, it covers the exact value in {qu['ideal_covered']} of "
          f"{qu['cases']} cases (worst error {pct(qu['ideal_max_rel_error'], 2)}).",
          "", "| target | amplitude gain from tilting | RDPO paths per oracle call, same accuracy | plain-MC paths per oracle call |",
          "|---|---|---|---|"]
    L += [f"| {t['label']} | {t['gain'][0]:.1f}-{t['gain'][1]:.1f}x | {t['ratio'][0]:.2f}-{t['ratio'][1]:.2f} | "
          f"{t['mc_ratio'][0]:.3g}-{t['mc_ratio'][1]:.3g} |" for t in qu["per_target"]]
    L += ["",
          f"  Against plain Monte Carlo the ideal algorithm needs far fewer oracle calls than samples (the quadratic "
          f"speed-up); against RDPO, whose per-path variance is already small, the ratio is "
          f"{min(t['ratio'][0] for t in qu['per_target']):.2f}-{max(t['ratio'][1] for t in qu['per_target']):.1f}, and below one "
          f"for joint exhaustion. To break even with RDPO on this machine one application of the state preparation "
          f"would have to take {qu['break_even_us'][0]:.0f}-{qu['break_even_us'][1]:.0f} microseconds"
          + (f"; the Phase 1 fault-tolerant estimate is about {qu['ft_seconds_per_call']:.2f} s per call "
             f"({qu['ft_logical_qubits']} logical qubits, {qu['ft_toffoli_per_A']} Toffoli gates per call, "
             f"~{qu['ft_physical_qubits']:,} physical qubits)" if "ft_seconds_per_call" in qu else "")
          + ". The guard accepts "
          + ", ".join(f"{n['accepted']}/{n['cases']} " + ("without noise" if n["p2"] == 0 else f"at two-qubit error {n['p2']:g}")
                      for n in qu["noise"])
          + f"; the reported value stays within {pct(max(n['max_reported_rel_error'] for n in qu['noise']), 1)} of the "
            f"exact one. No quantum advantage is claimed for this bond.",
          ("* GPU: a GPU run is recorded in " + ", ".join(g["file"] for g in c["accelerator_runs"] if g["device"] != "cpu")
           if c["gpu_run"] else
           "* GPU: no GPU was available to the team in this phase; the jax backend ran on CPU only ("
           + ", ".join(f"`{g['file']}`" for g in c["accelerator_runs"]) + "), so its GPU path is untested."),
          "", "Sources: " + ", ".join(f"[`{p['file']}`]({p['url']})" for p in (pl["provenance"], qu["provenance"], rg["provenance"],
                                                                               *[j["provenance"] for j in (c.get("platform_v030") or {}).get("jobs", [])]))
          + "; deployment in `docs/phase2/SOLVER.md`.", ""]

    q1, q2, q3 = d["q1"], d["q2"], d["q3"]
    ex = [r["value"] for r in q2["exceedance"]]
    pl80 = [r["value"] for r in q2["pooled_80m"]]
    L += ["## 4. Real decisions (M4)", "",
          f"Three ADB questions answered end to end by one command (`{d['command']}`, {d['runtime_s']:.0f} s, "
          f"{'all exact' if d['all_exact'] else 'partly sampled'}: {', '.join(d['methods_used'])}).", "",
          f"1. *{q1['question']}* The ten countries' separate covers total {musd(q1['separate_total'])}; expected loss "
          f"{musd(q1['expected_loss'])} per term. A shared limit of "
          + "; ".join(f"{musd(x['limit'])} pays {pct(x['share'])} of expected claims "
                      f"(Pr(L > limit) {pct(x['prob_exceed'], 2)})" for x in q1["limits"][:3])
          + ". For 99% reliability the pool needs "
          f"{musd(q1['capital']['0.99']['dependent'])} with dependence against {musd(q1['capital']['0.99']['independent'])} "
          f"if the countries were independent.",
          f"2. *{q2['question']}* Over the plausible grid of shared shares, Pr(L > US$80m) runs from {pct(min(ex), 2)} to "
          f"{pct(max(ex), 2)} (all couplings: [{pct(q2['model_free'][0])}, {pct(q2['model_free'][1], 2)}]); a shared "
          f"US$80m limit keeps {pct(min(pl80))}-{pct(max(pl80))} of expected payouts. Indicative spreads at the issued "
          f"notes' risk-margin multiple ({q2['risk_margin_multiple']:.2f}x expected loss): "
          + ", ".join(f"{s['country']} {pct(s['spread'], 2)}" for s in q2["spreads"]) + ".",
          f"3. *{q3['question']}* For a {musd(q3['facility'])} facility drawn when a country's loss reaches "
          f"{musd(q3['trigger'])}: Pr(at least two countries draw in the same term) = {pct(q3['prob_two_or_more'], 2)}, "
          f"Pr(liquidity gap) = {pct(q3['prob_gap'], 2)}, 99% gap quantile {musd(q3['gap_p99'])}; the joint tail is driven by "
          + " and ".join(f"{x['country']} ({pct(x['share'])} of draws)" for x in q3["drivers"])
          + f", {pct(q3['earthquake_share'])} earthquake. ({q3['note']}.)",
          "", "Sources: " + ", ".join(f"[`{p['file']}`]({p['url']})" for p in d["provenance"]) + "; API in "
          "`docs/phase2/JOINTTAIL.md`.", ""]
    return "\n".join(L) + "\n"


def variants_report(vs):
    vs = [v for v in vs if any(v["suites"].values())]
    if not vs:
        return []
    L = ["", "### Two training changes for the dense cells, before and after", "",
         "Each change reruns the RDPO columns of every suite with the change switched on, at the published budgets and "
         "seeds, with the baselines' published runs reused (`python -m bench variant`, protocol in `bench/variants.py`). "
         "Equal time is checked: where the changed RDPO costs more than the published one did, its budget is cut until "
         "it fits.",
         ""]
    L += [f"* **{v['label']}**: {v['what']}." for v in vs]

    def cell(v, s, m, key):
        sd = v["suites"].get(s)
        if not sd or not sd["after"].get(m):
            return "-"
        return key(sd["after"][m])

    first = next(v for v in vs if v["suites"].get("dense") or v["suites"].get("benchmark"))
    def before(s, m, key):
        sd = first["suites"].get(s)
        return key(sd["before"][m]) if sd and sd["before"].get(m) else "-"
    wins4 = lambda o: f"{o['wins_vs_brief4']}/{o['cells_vs_brief4']}"
    w2 = lambda o: f"{o['twist']['within_2x']}/{o['twist']['cells']} (median {o['twist']['median_ratio']:.3g}x)" if o["twist"] else "-"
    allw = lambda o: f"{o['wins_vs_all']}/{o['cells']}"
    rows = [("benchmark", "rdpo_cold", "cold: wins against the best of the brief's four", wins4),
            ("benchmark", "rdpo_amortised", "amortised: wins against the best of the brief's four", wins4),
            ("dense", "rdpo_cold", "cold: within 2x of twisting (median RMSE ratio)", w2),
            ("dense", "rdpo_amortised", "amortised: within 2x of twisting", w2),
            ("dense", "rdpo_transfer", "transfer: within 2x of twisting", w2),
            ("scaling", "rdpo_cold", "cold: within 2x of twisting", w2),
            ("scaling", "rdpo_amortised", "amortised: within 2x of twisting", w2),
            ("pools", "rdpo_cold", "cold: best of all methods", allw),
            ("pools", "rdpo_cold", "cold: within 2x of twisting", w2),
            ("pools", "rdpo_amortised", "amortised: within 2x of twisting", w2)]
    L += ["", "| suite | measure | before | " + " | ".join(v["label"] for v in vs) + " |",
          "|---|---|---|" + "---|" * len(vs)]
    for s, m, lab, key in rows:
        L += [f"| {s} | {lab} | {before(s, m, key)} | " + " | ".join(cell(v, s, m, key) for v in vs) + " |"]
    pqs = [v for v in vs if v.get("per_query")]
    if pqs:
        pb = pqs[0]["per_query"]
        L += [f"| benchmark, equal paths | cold: wins against the best of the brief's four | "
              f"{pb['rdpo_cold']['wins_vs_brief4_before']}/{pb['rdpo_cold']['cells']} | "
              + " | ".join(f"{v['per_query']['rdpo_cold']['wins_vs_brief4_after']}/{v['per_query']['rdpo_cold']['cells']}"
                           if v.get("per_query") else "-" for v in vs) + " |"]
    L += ["", "Where each change acted (all four equal-time suites; a fit the change does not touch reproduces the "
          "published estimates exactly, so a cell counts as better or worse when its relative RMSE moved at all):", ""]
    for v in vs:
        ss = [x for x in v["suites"].values() if x]
        fits, n = sum(x["cold_fits"] for x in ss), sum(x["cells"] for x in ss)
        acted = []
        if v["variant"] in ("fallback", "both"):
            acted.append(f"the fallback was used in {sum(x['cold_fallback'] for x in ss)}")
        if v["variant"] in ("overshoot", "both"):
            acted.append(f"the check fired in {sum(x['cold_tripped'] for x in ss)}")
        mv = {m: [sum(x["moved"][m][k] for x in ss) for k in (0, 1)] for m in RDPO_V}
        worse = [w for x in ss for w in x["much_worse"]]
        L += [f"* {v['label']}: " + " and ".join(acted) + f" of {fits} fits trained in budget. Relative RMSE lower / "
              f"higher than published, of {n} cells: trained in budget {mv['rdpo_cold'][0]} / {mv['rdpo_cold'][1]}, "
              f"reused policy {mv['rdpo_amortised'][0]} / {mv['rdpo_amortised'][1]}, transferred policy "
              f"{mv['rdpo_transfer'][0]} / {mv['rdpo_transfer'][1]}. Budgets cut to keep equal time: "
              f"{sum(x['budget_cut'] for x in ss)} columns (policies the change altered that cost more per path)."
              + ("".join(f" More than 1.5x worse: {w['cell']}, {w['method'].replace('rdpo_', '')}, "
                         f"{pct(w['before'], 1)} to {pct(w['after'], 1)}" + (" (budget cut)" if w["budget_cut"] else "") + "."
                         for w in worse))
              + ("".join(f" Cold fit of {f['problem']} at 16,384 paths: {f['before']:.1f} s to {f['after']:.1f} s."
                         for f in v.get("fit_seconds") or [] if f.get("acted")))]
    return L


def main():
    o = {"m1": m1(), "m2": m2(), "m3": m3(), "m4": m4()}
    provs = [p for k in ("m1", "m2", "m4") for p in o[k]["provenance"]] + \
            [o["m3"][k]["provenance"] for k in ("platform", "quantum", "regional")] + \
            [j["provenance"] for j in (o["m3"].get("platform_v030") or {}).get("jobs", [])] + \
            [sd["provenance"] for sd in o["m1"]["suites"].values() if sd] + \
            ([o["m1"]["equal_paths"]["provenance"]] if o["m1"].get("equal_paths") else []) + \
            ([provenance("phase2/dense_diagnosis.json")] if load("phase2/dense_diagnosis.json") else []) + \
            [p for v in o["m1"].get("variants", []) for p in v["provenance"]]
    dated = [p for p in provs if p["date"]]
    latest = max(dated, key=lambda p: p["ts"]) if dated else {"date": None, "commit": None}
    o["asof"] = {"date": latest["date"], "commit": latest["commit"], "uncommitted": [p["file"] for p in provs if not p["date"]]}
    OUT.write_text(json.dumps(o, indent=1))
    REPORT.write_text(report(o))
    return o


if __name__ == "__main__":
    o = main()
    print("wrote", OUT, "and", REPORT, "asof", o["asof"])
