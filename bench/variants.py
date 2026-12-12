"""Before / after runs of a change to RDPO training, paired with the published equal-time run.

    python -m bench variant --suite dense --variant fallback          # timing, replications, summary
    python -m bench variant --suite per_query --variant overshoot
    python -m bench variant --suite throughput --variant both

A variant is a set of RDPOConfig overrides on top of the Phase 2 default (`VARIANTS`). For an equal-time suite it
reuses the published run (results/raw/phase2_<suite>_numpy_*.jsonl) and changes only the RDPO columns:

  * every RDPO variant (cold, amortised, transfer) runs at the SAME path budget the published run calibrated for it,
    with the SAME seeds, so each cell is a paired comparison and the baselines (their sizes and replications) are
    the published ones. The amortised and transfer policies are retrained with the variant.
  * equal time is checked, not assumed: a policy's cost per path depends on where it sends the paths (the grouped
    engine computes one law per distinct local state), so a variant can be slower at the same budget. The variant and
    the published configuration (its policies, where stored) are timed back to back at that budget (process CPU time,
    interleaved, median of 2); the ratio of the published configuration's time now to its time in the published run
    corrects for the load of the machine now (more repeats where a run takes milliseconds). Where the change provably
    leaves the computation as published (the policy it reuses is unchanged and it did not act in any timed fit), the
    cost is the published cost and nothing is cut. Otherwise, if the variant needs more time than the published configuration
    did at that budget (8% tolerance; the published time is the cell's time S, or a little more where its own
    calibration overran S), its budget is cut until it fits (`calibrate_rdpo`), and that cell is no longer paired
    path for path. A variant that is faster keeps the published budget (it could have run more paths: conservative
    for the variant).

Writes results/raw/phase2_<suite>_numpy_<variant>_{timing,reps_w*}.jsonl and results/phase2/variants/<suite>_<variant>.json.
"""
import json
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np

from . import suites
from .common import OUT, RAW, Clock, append_jsonl, read_jsonl, log, meta
from .equal_time import calibrate_rdpo, timed
from .methods import BRIEF4, kind_of, make_runner, train_policy

VARIANTS = {
    "fallback": {"fallback_unreached": True},
    "overshoot": {"overshoot": 0.01},
    "both": {"fallback_unreached": True, "overshoot": 0.01},
}
SEED0 = 424200
TOL = 0.08
VOUT = OUT / "variants"


class VariantBackend:
    """The numpy backend with RDPOConfig overrides applied to every fit (cold, transfer, amortised training)."""

    def __init__(self, be, overrides):
        self.be, self.overrides = be, dict(overrides)

    def __getattr__(self, k):
        return getattr(self.be, k)

    def fit(self, problem, budget, *, seed=0, cfg=None, theta0=None, rng=None):
        from jointtail.backends.numpy_backend import default_cfg
        cfg = replace(cfg if cfg is not None else default_cfg(problem.target), **self.overrides)
        return self.be.fit(problem, budget, seed=seed, cfg=cfg, theta0=theta0, rng=rng)

    def info(self):
        return dict(self.be.info(), variant=self.overrides)


def backends(variant):
    from jointtail.backends import get_backend
    be_np = get_backend("numpy")
    return VariantBackend(be_np, VARIANTS[variant]), be_np


def raw(suite, variant, what, backend="numpy"):
    return RAW / f"phase2_{suite}_{backend}_{variant}_{what}.jsonl" if variant else RAW / f"phase2_{suite}_{backend}_{what}.jsonl"


def published(suite):
    tim = {(r["cell"], r["budget"]): r for r in read_jsonl(raw(suite, None, "timing"))}
    reps = {}
    for w in range(32):
        for r in read_jsonl(raw(suite, None, f"reps_w{w}")):
            reps[(r["cell"], r["budget"], r["method"])] = r
    return tim, reps


def med(x):
    return float(np.median(x))


# ------------------------------------------------------------------------------------------------
def run_timing(args):
    be, be_np = backends(args.variant)
    clock = Clock("cpu")
    tim, _ = published(args.suite)
    done = {(r["cell"], r["budget"]) for r in read_jsonl(raw(args.suite, args.variant, "timing"))}
    for ci, cell in enumerate(suites.cells(args.suite)):
        for (cid, lab), t in tim.items():
            if cid != cell.id or (cid, lab) in done or (args.only and args.only not in cid):
                continue
            methods = [m for m in t["methods"] if kind_of(m) == "rdpo"]
            train, theta_am, theta_tr = {}, None, None
            if "rdpo_amortised" in methods:
                paths = t["train"]["amortised"]["paths"]
                theta_am, c, w = train_policy(cell, be, paths=paths)
                train["amortised"] = {"paths": paths, "cpu_seconds": c, "wall_seconds": w}
            if "rdpo_transfer" in methods:
                theta_tr, c, w = train_policy(cell, be, seed=777, neighbour=True)
                train["transfer"] = {"cpu_seconds": c, "wall_seconds": w, "neighbour": "dependence m x 1.2"}
            run = {m: _runner_with_info(m, cell, be, be_np, theta_am if m == "rdpo_amortised" else theta_tr) for m in methods}
            ref = {m: make_runner(m, cell, be_np, be_np, t["theta_amortised"] if m == "rdpo_amortised" else t["theta_transfer"])
                   for m in methods}                                      # the published configuration and policies
            S, secs, size, load_ratio, recal, identical = t["S"], {}, {}, {}, {}, {}
            n_t = 2 if S >= 0.5 else int(min(15, np.ceil(1.0 / S)))      # more repeats where a run takes milliseconds

            def time_var(m, n, seed0, info):
                out = []
                for r in range(n_t):
                    c0 = clock.now(); run[m](n, seed0 + r, info); out.append(clock.now() - c0)
                return out
            for m in methods:
                n0, info = t["size"][m], []
                run[m](min(2048, n0), 1, []); ref[m](min(2048, n0), 1)  # warm caches
                tv, tr = [], []
                for r in range(n_t):
                    tr.append(timed(ref[m], n0, 100 + r, clock)[0])
                    c0 = clock.now(); run[m](n0, 100 + r, info); tv.append(clock.now() - c0)
                # the change leaves the computation exactly as published when the policy it reuses is unchanged and it
                # did not act in any timed fit: then the cost is the published cost and no budget is cut (timing noise)
                th_pub = t["theta_amortised"] if m == "rdpo_amortised" else t["theta_transfer"]
                th_var = theta_am if m == "rdpo_amortised" else theta_tr
                same_policy = th_pub is None or th_var is None or np.array_equal(np.asarray(th_pub), np.asarray(th_var))
                acted = any(f["overshoot_tripped"] or f["selected"] == "warm_start_fallback" for f in info)
                identical[m] = bool(same_policy and not acted)
                load_ratio[m] = med(tr) / t["t_at_size"][m]
                target = max(S, t["t_at_size"][m]) * load_ratio[m]
                n, recal[m] = n0, False
                if not identical[m] and med(tv) > target * (1 + TOL) and not t.get("cannot_fit_budget", {}).get(m):
                    n, _ = calibrate_rdpo(lambda B, seed, m=m: run[m](B, seed, []), target,
                                          int(max(256, n0 * target / med(tv))), clock)
                    n = min(n, n0)
                    recal[m] = n < n0
                    tv = time_var(m, n, 110, [])
                size[m], secs[m] = n, med(tv) / load_ratio[m]           # time on the published run's footing
            rec = {"cell": cid, "idx": ci, "budget": lab, "S": t["S"], "variant": args.variant,
                   "overrides": VARIANTS[args.variant], "methods": methods, "size": size,
                   "published_size": {m: t["size"][m] for m in methods}, "recalibrated": recal, "load_ratio": load_ratio,
                   "identical_to_published": identical, "timing_repeats": n_t,
                   "t_at_size": secs, "published_t_at_size": {m: t["t_at_size"][m] for m in methods},
                   "cannot_fit_budget": {m: v for m, v in t.get("cannot_fit_budget", {}).items() if m in methods},
                   "train": train, "theta_amortised": theta_am, "theta_transfer": theta_tr,
                   "load_average": list(__import__("os").getloadavg())}
            append_jsonl(raw(args.suite, args.variant, "timing"), rec)
            log(f"variant timing {args.suite}/{args.variant} {cid} [{lab}] " +
                " ".join(f"{m}={rec['size'][m]}{'*' if recal[m] else ''}:{secs[m]:.2f}s(pub {rec['published_t_at_size'][m]:.2f}s,"
                         f" load x{load_ratio[m]:.2f})" for m in methods) + f" S={S:.2f}s")


def run_reps(args):
    tim = {(r["cell"], r["budget"]): r for r in read_jsonl(raw(args.suite, args.variant, "timing"))}
    _, pub = published(args.suite)
    cells = suites.cells(args.suite)
    jobs = []
    for ci, cell in enumerate(cells):
        for (cid, lab), t in sorted(tim.items()):
            if cid == cell.id:
                for m in t["methods"]:
                    jobs.append((ci, cell, lab, m, t))
    i, W = (0, 1) if not args.shard else map(int, args.shard.split("/"))
    done = set()
    for w in range(32):
        done |= {r["id"] for r in read_jsonl(raw(args.suite, args.variant, f"reps_w{w}"))}
    jobs = [j for k, j in enumerate(jobs) if k % W == i and f"{j[1].id}|{j[2]}|{j[3]}" not in done]
    be, be_np = backends(args.variant)
    clock = Clock("cpu")
    log(f"variant reps {args.suite}/{args.variant} shard {i}/{W}: {len(jobs)} jobs")
    for ci, cell, lab, m, t in jobs:
        theta = t["theta_amortised"] if m == "rdpo_amortised" else t["theta_transfer"]
        runner = _runner_with_info(m, cell, be, be_np, theta)
        R = len(pub[(cell.id, lab, m)]["est"])                     # as many replications as the published run
        runner(min(2048, t["size"][m]), 1, [])
        ests, cis, cpu_s, info = [], [], [], []
        for rep in range(R):
            c0 = clock.now()
            e, ci_ = runner(t["size"][m], SEED0 + 1000 * ci + rep, info)
            cpu_s.append(clock.now() - c0)
            ests.append(float(e)); cis.append(None if ci_ is None else [float(ci_[0]), float(ci_[1])])
        append_jsonl(raw(args.suite, args.variant, f"reps_w{i}"),
                     {"id": f"{cell.id}|{lab}|{m}", "cell": cell.id, "budget": lab, "method": m, "size": t["size"][m],
                      "est": ests, "ci": cis, "sec_clock": cpu_s, "fit_info": info,
                      "load": __import__("os").getloadavg()[0]})
        log(f"variant reps {cell.id}|{lab}|{m} size={t['size'][m]} mean sec={np.mean(cpu_s):.3f}")


def _runner_with_info(m, cell, be, be_np, theta):
    """The method of `make_runner`; the fitted variants (cold, transfer) also record what training did in `info`."""
    if m not in ("rdpo_cold", "rdpo_transfer"):
        r0 = make_runner(m, cell, be, be_np, theta)
        return lambda size, seed, info: r0(size, seed)
    P = cell.problem()
    th0 = np.asarray(theta) if m == "rdpo_transfer" else None

    def run(size, seed, info):
        r = be.fit(P, int(size), seed=int(seed), theta0=th0)
        info.append({"reached_level": r["reached_level"], "overshoot_tripped": r.get("overshoot_tripped"),
                     "selected": r["log"].get("selected")})
        return float(r["estimate"]), tuple(r["ci"])
    return run


def launch(args):
    base = [sys.executable, "-m", "bench", "variant", "--suite", args.suite, "--variant", args.variant, "--phase", "reps"]
    procs = [subprocess.Popen(base + ["--shard", f"{i}/{args.workers}"]) for i in range(args.workers)]
    for p in procs:
        p.wait()
    if any(p.returncode for p in procs):
        raise SystemExit("a worker failed")


# ------------------------------------------------------------------------------------------------
def summarise(args):
    from .report import m1_table, rel_rmse
    tim, pub = published(args.suite)
    vt = {(r["cell"], r["budget"]): r for r in read_jsonl(raw(args.suite, args.variant, "timing"))}
    vr = {}
    for w in range(32):
        for r in read_jsonl(raw(args.suite, args.variant, f"reps_w{w}")):
            vr[(r["cell"], r["budget"], r["method"])] = r
    before, after, cells_out = [], [], []
    for cell in suites.cells(args.suite):
        for (cid, lab), t in tim.items():
            if cid != cell.id or (cid, lab) not in vt:
                continue
            mu = cell.mu()
            v = vt[(cid, lab)]
            over = {m: bool(x) for m, x in t.get("cannot_fit_budget", {}).items() if x}
            rb = {m: rel_rmse(pub[(cid, lab, m)]["est"], mu) for m in t["methods"] if (cid, lab, m) in pub}
            ra = {m: (rel_rmse(vr[(cid, lab, m)]["est"], mu) if kind_of(m) == "rdpo" else x)
                  for m, x in rb.items() if kind_of(m) != "rdpo" or (cid, lab, m) in vr}
            if any(kind_of(m) == "rdpo" and m not in ra for m in rb):
                continue                                              # replications still running
            base = dict(cell=cid, target=cell.target, group=cell.group, budget=lab, over_budget=over)
            before.append(dict(base, rel_rmse=rb)); after.append(dict(base, rel_rmse=ra))
            fit_info = {m: vr[(cid, lab, m)].get("fit_info") for m in v["methods"] if vr[(cid, lab, m)].get("fit_info")}
            cells_out.append({"cell": cid, "target": cell.target, "budget": lab, "S_seconds": t["S"], "mu": mu,
                              "size": v["size"], "published_size": v["published_size"], "recalibrated": v["recalibrated"],
                              "rel_rmse_before": rb, "rel_rmse_after": ra,
                              "rel_bias_after": {m: float((np.mean(vr[(cid, lab, m)]["est"]) - mu) / abs(mu)) for m in v["methods"]},
                              "t_at_size_over_S": {m: v["t_at_size"][m] / t["S"] for m in v["methods"]},
                              "published_t_at_size_over_S": {m: v["published_t_at_size"][m] / t["S"] for m in v["methods"]},
                              "train_cpu_seconds": {k: x["cpu_seconds"] for k, x in v["train"].items()},
                              "published_train_cpu_seconds": {k: x["cpu_seconds"] for k, x in t["train"].items()},
                              "fit_info": {m: {"reps": len(fi), "reached_level": sum(bool(f["reached_level"]) for f in fi),
                                               "overshoot_tripped": sum(bool(f["overshoot_tripped"]) for f in fi),
                                               "warm_start_fallback": sum(f["selected"] == "warm_start_fallback" for f in fi)}
                                           for m, fi in fit_info.items()},
                              "reps": len(vr[(cid, lab, v["methods"][0])]["est"])})
    out = {"meta": meta({"backend": "numpy", "variant": VARIANTS[args.variant]}, suite=args.suite, variant=args.variant),
           "protocol": __doc__.strip().split("\n\n")[1].strip() if __doc__ else "",
           "overrides": VARIANTS[args.variant], "cells_done": len(cells_out), "cells_total": len(tim),
           "M1_before": m1_table(before, args.suite) if before else {},
           "M1_after": m1_table(after, args.suite) if after else {}, "cells": cells_out}
    VOUT.mkdir(parents=True, exist_ok=True)
    p = VOUT / f"{args.suite}_{args.variant}.json"
    p.write_text(json.dumps(out, indent=1))
    for k in ("M1_before", "M1_after"):
        print(f"[{args.suite}/{args.variant}] {k}", json.dumps(out[k], default=str)[:700])
    return out


# ------------------------------------------------------------------------------------------------
def per_query(args):
    """Equal paths (Phase 1 protocol): RDPO cold and amortised retrained with the variant; same seeds and paths as
    the published per-query run, whose baseline accuracies are reused."""
    from .report import rel_rmse
    pub = json.loads((OUT / "bench_per_query_benchmark_numpy.json").read_text())
    be, be_np = backends(args.variant)
    clock = Clock("cpu")
    rows = []
    by_id = {c.id: (ci, c) for ci, c in enumerate(suites.cells("benchmark"))}
    for prow in pub["cells"]:
        ci, cell = by_id[prow["cell"]]
        theta, tr_c, _ = train_policy(cell, be)
        N, mu = prow["paths"], prow["mu"]
        R = min(cell.reps, 16)
        row = {"cell": cell.id, "target": cell.target, "paths": N, "rel_rmse_before": prow["rel_rmse"],
               "rel_rmse_after": dict(prow["rel_rmse"]), "seconds_per_query_after": {}}
        for m in ("rdpo_cold", "rdpo_amortised"):
            run = make_runner(m, cell, be, be_np, theta)
            run(N, 1)
            ests, secs = [], []
            for r in range(R):
                c0 = clock.now(); e, _ = run(N, SEED0 + 1000 * ci + r); secs.append(clock.now() - c0); ests.append(e)
            row["rel_rmse_after"][m] = rel_rmse(ests, mu); row["seconds_per_query_after"][m] = med(secs)
        rows.append(row)
        log(f"variant per_query {args.variant} {cell.id} cold {prow['rel_rmse']['rdpo_cold']:.4f}->{row['rel_rmse_after']['rdpo_cold']:.4f}")

    def wins(key, v):
        return int(sum(r[key][v] < min(r[key][m] for m in BRIEF4) for r in rows))
    summ = {v: {"wins_vs_brief4_before": wins("rel_rmse_before", v), "wins_vs_brief4_after": wins("rel_rmse_after", v),
                "cells": len(rows)} for v in ("rdpo_cold", "rdpo_amortised")}
    out = {"meta": meta({"backend": "numpy", "variant": VARIANTS[args.variant]}, suite="per_query", variant=args.variant),
           "overrides": VARIANTS[args.variant], "summary": summ, "cells": rows}
    VOUT.mkdir(parents=True, exist_ok=True)
    (VOUT / f"per_query_{args.variant}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ))


def throughput(args):
    """Cold-fit CPU time at 16,384 paths on the throughput problems, published default vs the variant (rollout speed
    does not depend on training and is not re-measured). `change_acted` says whether the change did anything in that
    fit; where it did not, the two fits are the same computation and their times differ by timing noise only."""
    from .throughput import cpu_best, problems
    from jointtail.backends import get_backend
    be0 = get_backend("numpy")
    be, _ = backends(args.variant)
    rows = []
    for name, P in problems():
        be0.fit(P, args.n, seed=0)
        r = be.fit(P, args.n, seed=2)
        rows.append({"problem": name, "paths": args.n,
                     "fit_seconds_default": cpu_best(lambda: be0.fit(P, args.n, seed=2), reps=3),
                     "fit_seconds_variant": cpu_best(lambda: be.fit(P, args.n, seed=2), reps=3),
                     "change_acted": bool(r.get("overshoot_tripped")) or r["log"].get("selected") == "warm_start_fallback"})
        log(rows[-1])
    out = {"meta": meta({"backend": "numpy", "variant": VARIANTS[args.variant]}, suite="throughput", variant=args.variant),
           "overrides": VARIANTS[args.variant], "rows": rows}
    VOUT.mkdir(parents=True, exist_ok=True)
    (VOUT / f"throughput_{args.variant}.json").write_text(json.dumps(out, indent=1))


def main(args):
    if args.suite == "per_query":
        return per_query(args)
    if args.suite == "throughput":
        return throughput(args)
    if args.phase in ("all", "timing"):
        run_timing(args)
    if args.phase in ("all", "reps"):
        if args.phase == "all" and args.workers > 1:
            launch(args)
        else:
            run_reps(args)
    if args.phase in ("all", "summary"):
        summarise(args)
