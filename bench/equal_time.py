"""Equal wall-clock protocol (Phase 1 audit, extended to backends and amortisation).

  1. Timing pass, ONE process, nothing of ours in parallel. Per cell and budget: every method is timed back to back
     (interleaved repeats, medians) on the chosen clock; baselines get N_eq = (S - a) / b paths from a two-point
     linear fit t(N) = a + b N (fixed costs not charged per path); RDPO gets the path budget B whose measured fit
     time is S (anchored: B = anchor, S = its own time, exactly the Phase 1 protocol; or explicit seconds: B from a
     two-point fit of its time, verified by timing). Everything is charged: policy construction, training,
     twist optimisation, selection, RQMC. Every N is verified by timing the method at N.
  2. Replications: >= `reps` runs of every method at its calibrated size, the same seeds for every method, in
     `--workers` processes (each process is single-threaded). Accuracy = relative RMSE against the exact value.
  3. Summary -> results/phase2/bench_<suite>_<backend>.json (meta block, protocol, cells, M1 table).

RDPO variants (never mixed in one column):
  rdpo_cold       policy trained inside the budget (training charged). This is the headline for M1.
  rdpo_amortised  policy trained once beforehand on the *same* problem (independent seed, `train_seconds` recorded and
                  reported separately), the budget is spent on estimation only. Valid for repeated queries.
  rdpo_transfer   policy trained on a neighbouring scenario (dependence x 1.2), then fitted inside the budget (warm
                  start); neighbour training not charged. Scaling / dense suites only.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import suites
from .common import RAW, OUT, Clock, append_jsonl, read_jsonl, log, meta
from .methods import kind_of, make_runner, method_names, train_policy

CAP = 2 ** 24
SEED0 = 424200


def backend_pair(name, engine=None):
    from jointtail.backends import get_backend
    be_np = get_backend("numpy")
    if name == "numpy":
        return be_np, be_np
    if name == "numpy-fast":
        return get_backend("numpy", engine="fast"), be_np
    if name == "jax":
        return get_backend("jax"), be_np
    raise ValueError(name)


def raw_path(suite, backend, what):
    return RAW / f"phase2_{suite}_{backend}_{what}.jsonl"


def med(x):
    return float(np.median(x))


def timed(runner, size, seed, clock):
    c0, w0 = clock.now(), time.perf_counter()
    runner(size, seed)
    return clock.now() - c0, time.perf_counter() - w0


def fit_linear(n1, t1, n2, t2):
    b = max((t2 - t1) / (n2 - n1), 1e-12)
    return max(t1 - b * n1, 0.0), b


def n_eq(S, a, b, mult=8):
    n = int((S - a) / b)
    n = max(n // mult * mult, 1024)
    return min(n, CAP), n >= CAP


def calibrate_rdpo(runner, S, B, clock, tag="", max_iter=5, tol=0.08):
    """Find the path budget whose fit takes S seconds (training is not linear in B: fixed cost + saturating
    training + per-path cost), by bracketing / secant on measured times. Returns (B, cannot_fit): cannot_fit is True
    when even the smallest budget exceeds S (fixed cost alone is over the budget); then B = that smallest budget."""
    pts = []
    B = int(max(B, 256))
    for it in range(max_iter):
        T = timed(runner, B, 90 + it, clock)[0]
        pts.append((B, T))
        if abs(T / S - 1) < tol:
            break
        lo = [p for p in pts if p[1] < S]
        hi = [p for p in pts if p[1] >= S]
        if lo and hi:
            (bl, tl), (bh, th) = max(lo), min(hi, key=lambda p: p[0])
            if bh - bl <= max(1, 0.02 * bl):
                break
            B = int(bl + (S - tl) * (bh - bl) / max(th - tl, 1e-9))
        else:
            B = int(B * float(np.clip(S / max(T, 1e-4), 0.25, 4.0)))
        B = max(B, 256)
        if B == pts[-1][0]:
            break
    under = [p for p in pts if p[1] <= S * (1 + tol)]
    best = max(under, key=lambda p: p[0]) if under else min(pts, key=lambda p: p[1])
    return best[0], (not under)


def budget_seconds(label):
    return None if label == "auto" else float(label)


# ------------------------------------------------------------------------------------------------
def timing_cell(args, cell, ci, be, be_np, clock):
    methods = method_names(cell.suite, cell, args.backend)
    done = {(r["cell"], r["budget"]) for r in read_jsonl(raw_path(args.suite, args.backend, "timing"))}
    pending = [lab for lab in args.budgets if (cell.id, lab) not in done]
    if not pending:
        return
    tr_c = tr_w = 0.0
    theta_am = theta_tr = None
    train = {}
    if "rdpo_amortised" in methods:
        theta_am, tr_c, tr_w = train_policy(cell, be, paths=args.train_paths or cell.anchor)
        train["amortised"] = {"paths": args.train_paths or cell.anchor, "cpu_seconds": tr_c, "wall_seconds": tr_w}
    if "rdpo_transfer" in methods:
        theta_tr, c2, w2 = train_policy(cell, be, seed=777, neighbour=True)
        train["transfer"] = {"cpu_seconds": c2, "wall_seconds": w2, "neighbour": "dependence m x 1.2"}
    run = {m: make_runner(m, cell, be, be_np, theta_am if m == "rdpo_amortised" else theta_tr) for m in methods}
    B0 = cell.anchor
    jaxy = args.backend == "jax"
    # warm-up (compile, caches) and first-call time of every method
    first = {}
    for m in methods:
        sz = 2048 if kind_of(m) == "paths" else (B0 // 8 if jaxy else 2048)
        c, w = timed(run[m], sz, 1, clock)
        first[m] = {"cpu": c, "wall": w, "size": sz}
    for lab in pending:
        S_fixed = budget_seconds(lab)
        reps = args.timing_reps
        raw = {m: [] for m in methods}
        anchored = [m for m in methods if S_fixed is None or kind_of(m) == "paths"]
        for r in range(reps):                                  # interleaved repeats at the anchor size
            for m in anchored:
                raw[m].append(timed(run[m], B0, 10 + r, clock)[0])
        t_anchor = {m: med(v) for m, v in raw.items() if v}
        S = t_anchor["rdpo_cold"] if S_fixed is None else S_fixed
        sizes, capped, fits = {}, {}, {}
        for m in methods:
            if kind_of(m) == "paths":
                n2 = 8 * B0
                t2 = med([timed(run[m], n2, 50 + r, clock)[0] for r in range(3)])
                a, b = fit_linear(B0, t_anchor[m], n2, t2)
                sizes[m], capped[m] = n_eq(S, a, b)
                fits[m] = [a, b]
            elif S_fixed is None and m in ("rdpo_cold", "rdpo_transfer"):
                sizes[m], capped[m] = B0, False
            else:
                lo, hi = (B0 // 8, B0 // 2) if m != "rdpo_amortised" else (B0, 4 * B0)
                t_lo = med([timed(run[m], lo, 70 + r, clock)[0] for r in range(2)])
                t_hi = t_anchor[m] if (hi == B0 and m in t_anchor) else med([timed(run[m], hi, 80 + r, clock)[0] for r in range(2)])
                c, tfix = None, None
                cc = max((t_hi - t_lo) / (hi - lo), 0.3 * t_hi / hi)
                tf = max(t_lo - cc * lo, 0.0)
                B = int(max(512, (0.97 * S - tf) / cc))
                sizes[m], capped[m] = min(B, CAP), B >= CAP
                fits[m] = [tf, cc]
        over = {}
        if S_fixed is not None:                                 # iterate the RDPO sizes until the measured time is S
            for m in methods:
                if kind_of(m) == "rdpo":
                    sizes[m], over[m] = calibrate_rdpo(run[m], S, sizes[m], clock, tag=m)
        verify = {}
        for m in methods:
            timed(run[m], sizes[m], 95, clock)                  # warm shape (jit compile for this size)
        for r in range(3 if S_fixed is None else 2):
            for m in methods:
                verify.setdefault(m, []).append(timed(run[m], sizes[m], 100 + r, clock))
        rec = {"cell": cell.id, "idx": ci, "budget": lab, "S": S, "clock": clock.kind, "anchor": B0, "methods": methods,
               "size": sizes, "capped": capped, "cannot_fit_budget": over if S_fixed is not None else {}, "fit_a_b": fits, "t_anchor": t_anchor,
               "t_at_size": {m: med([v[0] for v in vs]) for m, vs in verify.items()},
               "t_at_size_wall": {m: med([v[1] for v in vs]) for m, vs in verify.items()},
               "first_call_s": first, "train": train, "theta_amortised": theta_am, "theta_transfer": theta_tr,
               "load_average": list(__import__("os").getloadavg()), "backend": args.backend}
        append_jsonl(raw_path(args.suite, args.backend, "timing"), rec)
        log(f"timing {args.suite}/{args.backend} {cell.id} [{lab}] S={S:.3f}s sizes=" +
            " ".join(f"{m}={sizes[m]}" for m in methods) + f" load={rec['load_average'][0]:.1f}")


def run_timing(args):
    cells = suites.cells(args.suite)
    be, be_np = backend_pair(args.backend)
    clock = Clock(args.clock)
    for ci, cell in enumerate(cells):
        if args.only and args.only not in cell.id:
            continue
        timing_cell(args, cell, ci, be, be_np, clock)


# ------------------------------------------------------------------------------------------------
def make_jobs(args):
    tim = {(r["cell"], r["budget"]): r for r in read_jsonl(raw_path(args.suite, args.backend, "timing"))}
    cells = suites.cells(args.suite)
    jobs = []
    for ci, cell in enumerate(cells):
        for lab in args.budgets:
            r = tim.get((cell.id, lab))
            if r is None:
                continue
            for m in r["methods"]:
                jobs.append({"id": f"{cell.id}|{lab}|{m}", "ci": ci, "cell": cell.id, "budget": lab, "method": m,
                             "size": r["size"][m]})
    return jobs, tim, cells


def run_reps(args):
    jobs, tim, cells = make_jobs(args)
    i, W = (0, 1) if not args.shard else map(int, args.shard.split("/"))
    done = set()
    for w in range(32):
        done |= {r["id"] for r in read_jsonl(raw_path(args.suite, args.backend, f"reps_w{w}"))}
    jobs = [j for k, j in enumerate(jobs) if k % W == i and j["id"] not in done]
    be, be_np = backend_pair(args.backend)
    clock = Clock(args.clock)
    log(f"reps shard {i}/{W}: {len(jobs)} jobs")
    for j in jobs:
        cell = cells[j["ci"]]
        r = tim[(cell.id, j["budget"])]
        theta = r["theta_amortised"] if j["method"] == "rdpo_amortised" else r["theta_transfer"]
        runner = make_runner(j["method"], cell, be, be_np, theta)
        R = args.reps or cell.reps
        runner(j["size"], 1)                               # compile / warm
        ests, cis, cpu_s, wall_s = [], [], [], []
        for rep in range(R):
            c0, w0 = clock.now(), time.perf_counter()
            e, ci = runner(j["size"], SEED0 + 1000 * j["ci"] + rep)
            cpu_s.append(clock.now() - c0); wall_s.append(time.perf_counter() - w0)
            ests.append(float(e)); cis.append(None if ci is None else [float(ci[0]), float(ci[1])])
        append_jsonl(raw_path(args.suite, args.backend, f"reps_w{i}"),
                     {"id": j["id"], "cell": j["cell"], "budget": j["budget"], "method": j["method"], "size": j["size"],
                      "est": ests, "ci": cis, "sec_clock": cpu_s, "sec_wall": wall_s, "load": __import__("os").getloadavg()[0]})
        log(f"reps {j['id']} size={j['size']} mean sec={np.mean(cpu_s):.3f}")


def launch_workers(args):
    """Run the replication phase in `args.workers` single-threaded subprocesses (no fork after jax import)."""
    base = [sys.executable, "-m", "bench", "equal_time", "--suite", args.suite, "--backend", args.backend,
            "--budgets", ",".join(args.budgets), "--phase", "reps", "--clock", args.clock]
    if args.reps:
        base += ["--reps", str(args.reps)]
    procs = [subprocess.Popen(base + ["--shard", f"{i}/{args.workers}"]) for i in range(args.workers)]
    for p in procs:
        p.wait()
    if any(p.returncode for p in procs):
        raise SystemExit("a worker failed")


def main(args):
    if args.phase in ("all", "timing"):
        run_timing(args)
    if args.phase in ("all", "reps"):
        if args.phase == "all" and args.workers > 1:
            launch_workers(args)
        else:
            run_reps(args)
    if args.phase in ("all", "summary"):
        from .report import summarise_equal_time
        summarise_equal_time(args)
