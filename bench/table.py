"""Markdown tables from results/phase2/bench_*.json, written between <!-- BEGIN:name --> / <!-- END:name -->
markers of a document (no number in docs/phase2/BENCH.md is typed by hand).   python -m bench.table docs/phase2/BENCH.md"""
import json
import re
import sys
from pathlib import Path

from .common import OUT, ROOT

BRIEF4 = ["mc", "sobol", "stratified", "importance"]


def load(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, d=3):
    return "-" if x is None else (f"{x:.{d}g}")


def m1_table():
    rows = ["| suite | backend | budget | variant | wins vs brief's four | wins vs all baselines | vs twisting (median ratio, within 2x, wins) |",
            "|---|---|---|---|---|---|---|"]
    for suite in ("benchmark", "dense", "scaling", "pools"):
        for be in ("numpy", "jax", "numpy-fast"):
            d = load(f"bench_{suite}_{be}.json")
            if not d:
                continue
            for lab, blk in d["M1"].items():
              for kind, t in (("", blk.get("all_cells") or blk.get("dense_threshold_cells") or {}),
                              (" (time-normalised)", blk.get("time_normalised", {}) if suite in ("dense", "scaling", "pools") else {})):
                for v, o in t.items():
                    tw = o.get("vs_twist")
                    rows.append(f"| {suite} | {be} | {lab if lab == 'auto' else lab + ' s'} | {v}{kind} | "
                                + (f"{o['wins_vs_brief4']}/{o['cells_vs_brief4']}" if "wins_vs_brief4" in o else "-") + f" | "
                                f"{o['wins_vs_all_baselines']}/{o['cells']} | "
                                + (f"{tw['median_ratio']:.2f}, {tw['within_2x']}/{tw['cells']}, {tw['wins_ratio_lt_1']}/{tw['cells']}" if tw else "-") + " |")
    return "\n".join(rows)


def cells_table(suite, backend, methods):
    d = load(f"bench_{suite}_{backend}.json")
    if not d:
        return "(not run)"
    hdr = "| cell | budget s | " + " | ".join(methods) + " |"
    rows = [hdr, "|" + "---|" * (len(methods) + 2)]
    for r in d["cells"]:
        rr = r["rel_rmse"]
        best = min(v for m, v in rr.items() if m in methods)
        rows.append(f"| {r['cell']} | {fmt(r['S_seconds'])} | " + " | ".join(
            ("**" + fmt(rr[m]) + "**" if m in rr and rr[m] == best else fmt(rr.get(m))) for m in methods) + " |")
    return "\n".join(rows)


def throughput_table():
    d = load("bench_throughput.json")
    if not d:
        return "(not run)"
    rows = ["| problem | K | rollout paths/s numpy-fast | numpy (grouped) | jax (CPU) | cold fit s (16384 paths) numpy-fast | numpy | jax |",
            "|---|---|---|---|---|---|---|---|"]
    for r in d["rows"]:
        p, f = r["rollout_paths_per_s"], r["fit_seconds"]
        rows.append(f"| {r['problem']} | {r['K']} | {p['numpy-fast']:.3g} | {p['numpy']:.3g} | {p['jax']:.3g} | "
                    f"{f['numpy-fast']:.3g} | {f['numpy']:.3g} | {f['jax']:.3g} |")
    return "\n".join(rows)


def per_query_table(backend="numpy"):
    d = load(f"bench_per_query_benchmark_{backend}.json")
    if not d:
        return "(not run)"
    s = d["summary"]
    rows = ["| variant | wins vs brief's four (equal paths) | median (best baseline RMSE / RDPO RMSE) |", "|---|---|---|"]
    for v, o in s.items():
        rows.append(f"| {v} | {o['wins_vs_brief4']}/{o['cells']} | {o['median_ratio_best_baseline_over_rdpo']:.2f} |")
    cs = [r["rdpo_cost_accounting"] for r in d["cells"]]
    import numpy as np
    med = lambda k: float(np.median([c[k] for c in cs]))
    rows += ["", f"Median seconds per query over the 25 cells (CPU time, {d['meta']['backend'].get('backend')}): cold (train + estimate) "
             f"{med('cold_seconds'):.3g} s, warm (cached policy) {med('warm_seconds'):.3g} s, training once {med('train_seconds_once'):.3g} s; "
             "amortised over Q = " + ", ".join(f"{q}: {float(np.median([c['amortised_seconds'][q] for c in cs])):.3g} s" for q in cs[0]['amortised_seconds']) + "."]
    return "\n".join(rows)


def variants_table(suite, method="rdpo_cold"):
    """Per-cell relative RMSE of one RDPO column, published (before) vs each training change (results/phase2/variants)."""
    names = [("fallback", "warm-start fallback"), ("overshoot", "overshoot check"), ("both", "both")]
    ds = {v: load(f"variants/{suite}_{v}.json") for v, _ in names}
    ds = {v: d for v, d in ds.items() if d and d["cells_done"]}
    if not ds:
        return "(not run)"
    first = next(iter(ds.values()))
    has_twist = any("twist" in c["rel_rmse_before"] for c in first["cells"])
    rows = ["| cell | " + ("twisting | " if has_twist else "") + "before | " + " | ".join(l for v, l in names if v in ds) + " |",
            "|---|" + ("---|" if has_twist else "") + "---|" + "---|" * len(ds)]
    by = {v: {(c["cell"], c["budget"]): c for c in d["cells"]} for v, d in ds.items()}
    for c in first["cells"]:
        k = (c["cell"], c["budget"])
        after = []
        for v in ds:
            x = by[v].get(k)
            if x is None or method not in x["rel_rmse_after"]:
                after.append("-")
                continue
            cut = "*" if x["recalibrated"].get(method) else ""
            after.append(fmt(x["rel_rmse_after"][method]) + cut)
        rows.append(f"| {c['cell']} | " + (f"{fmt(c['rel_rmse_before'].get('twist'))} | " if has_twist else "")
                    + f"{fmt(c['rel_rmse_before'].get(method))} | " + " | ".join(after) + " |")
    rows += ["", "\\* budget cut to keep equal time (the changed policy is slower per path)."]
    return "\n".join(rows)


def variants_text():
    """What the two training changes did, counted from results/phase2/variants (no number typed here)."""
    import numpy as np
    V = [("fallback", "Warm-start fallback"), ("overshoot", "Overshoot check"), ("both", "Both changes")]
    S = ["benchmark", "dense", "scaling", "pools"]
    d = {(v, s): load(f"variants/{s}_{v}.json") for v, _ in V for s in S}
    if not any(d.values()):
        return "(not run)"
    out = []
    for v, lab in V:
        ds = {s: d[(v, s)] for s in S if d[(v, s)]}
        if not ds:
            continue
        fits = sum(c["fit_info"].get("rdpo_cold", {}).get("reps", 0) for x in ds.values() for c in x["cells"])
        fired = sum(c["fit_info"].get("rdpo_cold", {}).get("overshoot_tripped", 0) for x in ds.values() for c in x["cells"])
        fb = sum(c["fit_info"].get("rdpo_cold", {}).get("warm_start_fallback", 0) for x in ds.values() for c in x["cells"])
        moved = {m: [0, 0] for m in ("rdpo_cold", "rdpo_amortised", "rdpo_transfer")}
        worse = []
        for s, x in ds.items():
            for c in x["cells"]:
                for m in moved:
                    if m in c["rel_rmse_after"] and m in c["rel_rmse_before"]:
                        a, b = c["rel_rmse_after"][m], c["rel_rmse_before"][m]
                        if a < b * (1 - 1e-9):
                            moved[m][0] += 1
                        elif a > b * (1 + 1e-9):
                            moved[m][1] += 1
                            if a > 1.5 * b:
                                worse.append(f"{c['cell']} ({m.replace('rdpo_', '')}, {b:.3g} to {a:.3g})")
        parts = [f"**{lab}** ({', '.join(ds)} done): "
                 + (f"the check fired in {fired}" if v != "fallback" else "") + (" and " if v == "both" else "")
                 + (f"the fallback was used in {fb}" if v != "overshoot" else "") + f" of {fits} fits trained in budget."]
        parts.append("Relative RMSE lower / higher than published: " + "; ".join(
            f"{m.replace('rdpo_', '')} {a} / {b}" for m, (a, b) in moved.items()) + " cells.")
        dn = ds.get("dense")
        if dn:
            parts.append("Dense, ratio to twisting's RMSE (median, within 2x): " + "; ".join(
                f"{m.replace('rdpo_', '')} {dn['M1_before'][m]['vs_twist']['median_ratio']:.1f} to "
                f"{dn['M1_after'][m]['vs_twist']['median_ratio']:.1f}, {dn['M1_before'][m]['vs_twist']['within_2x']} to "
                f"{dn['M1_after'][m]['vs_twist']['within_2x']} of {dn['M1_after'][m]['vs_twist']['cells']}"
                for m in ("rdpo_cold", "rdpo_amortised", "rdpo_transfer") if m in dn["M1_after"]) + ".")
        bm = ds.get("benchmark")
        if bm:
            parts.append("Benchmark, wins against the brief's four: " + "; ".join(
                f"{m.replace('rdpo_', '')} {bm['M1_before'][m]['wins_vs_brief4']} to {bm['M1_after'][m]['wins_vs_brief4']} of "
                f"{bm['M1_after'][m]['cells_vs_brief4']}" for m in ("rdpo_cold", "rdpo_amortised") if m in bm["M1_after"]) + ".")
        if worse:
            parts.append("More than 1.5x worse: " + ", ".join(worse) + ".")
        out.append("* " + " ".join(parts))
    return "\n".join(out)


BLOCKS = {
    "m1": m1_table,
    "benchmark_numpy": lambda: cells_table("benchmark", "numpy", ["mc", "sobol", "stratified", "importance", "twist", "smc", "rdpo_cold", "rdpo_amortised"]),
    "benchmark_jax": lambda: cells_table("benchmark", "jax", ["mc", "sobol", "stratified", "importance", "twist", "twist_dev", "smc", "rdpo_cold", "rdpo_amortised"]),
    "dense_numpy": lambda: cells_table("dense", "numpy", ["twist", "rdpo_cold", "rdpo_transfer", "rdpo_amortised"]),
    "scaling_numpy": lambda: cells_table("scaling", "numpy", ["twist", "rdpo_cold", "rdpo_transfer", "rdpo_amortised"]),
    "pools_numpy": lambda: cells_table("pools", "numpy", ["mc", "twist", "rdpo_cold", "rdpo_amortised"]),
    "throughput": throughput_table,
    "per_query_numpy": lambda: per_query_table("numpy"),
    "per_query_jax": lambda: per_query_table("jax"),
    "variants_text": variants_text,
    "variants_dense_cold": lambda: variants_table("dense", "rdpo_cold"),
    "variants_dense_amortised": lambda: variants_table("dense", "rdpo_amortised"),
    "variants_scaling_cold": lambda: variants_table("scaling", "rdpo_cold"),
    "variants_pools_cold": lambda: variants_table("pools", "rdpo_cold"),
}


def main(path):
    p = Path(path)
    txt = p.read_text()
    for name, fn in BLOCKS.items():
        # an empty block has a single newline between its markers, so the body is optional
        pat = re.compile(rf"(<!-- BEGIN:{name} -->)\n(?:(.*?)\n)?(<!-- END:{name} -->)", re.S)
        if pat.search(txt):
            txt = pat.sub(lambda m: m.group(1) + "\n" + fn() + "\n" + m.group(3), txt)
    p.write_text(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "docs" / "phase2" / "BENCH.md"))
