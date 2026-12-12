"""QCentroid entry point: exact targets, sampled comparison and decision outputs for ADB disaster-risk bonds.

run(input_data, solver_params, extra_arguments) -> JSON-serialisable dict.
"""
import os

# The executor has 1/4 vCPU: multithreaded BLAS only contends there (measured locally under load: 20x slower).
# These act only if numpy is not loaded yet; _blas_single_thread() also limits libraries that already are.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import ctypes  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

try:
    from . import schema
    from .engine import model as em, sampler, rdpo, decisions as dec, validate, quantum
except ImportError:  # flat layout (hosted repository root)
    import schema
    from engine import model as em, sampler, rdpo, decisions as dec, validate, quantum

log = logging.getLogger("qcentroid-user-log")
NAME, VERSION = "adb-drb-joint-tail", "0.3.0"
TARGET_KEYS = em.TARGETS


def _blas_single_thread():
    """Set every OpenBLAS already loaded in this process (numpy's and scipy's) to one thread; returns their names."""
    try:
        with open("/proc/self/maps") as fh:
            paths = sorted({ln.split()[-1] for ln in fh if "openblas" in ln.lower() and ln.split()[-1].startswith("/")})
    except OSError:
        return []
    done = []
    for path in paths:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                    "openblas_set_num_threads64_", "openblas_set_num_threads"):
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn(1)
                done.append(Path(path).name)
                break
    return done


_BLAS_LIMITED = []


def _runtime():
    """Library versions: the RDPO fit (L-BFGS-B) differs slightly between scipy releases, so results are tied to them."""
    import numpy
    import scipy
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "blas_single_thread": list(_BLAS_LIMITED)}


def _build_info():
    info = Path(__file__).resolve().parent / "BUILD_INFO.json"
    return json.loads(info.read_text()) if info.is_file() else {}


def _commit():
    here = Path(__file__).resolve().parent
    info = _build_info()
    if info:
        return info.get("git_commit")
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True,
                             text=True, timeout=2)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _params(sp):
    sp = dict(sp or {})
    p = {"compare": bool(sp.get("compare", True)), "paths": int(sp.get("paths", 16384)),
         "seed": int(sp.get("seed", 0)), "decisions": bool(sp.get("decisions", True)),
         "facility_usd": float(sp.get("facility_usd", 40e6)),
         "pool_limits_usd": [float(x) for x in sp.get("pool_limits_usd", [80e6, 100e6, 120e6])],
         "reliabilities": [float(x) for x in sp.get("reliabilities", [0.95, 0.99])],
         "validation_seeds": int(sp.get("validation_seeds", 0)),
         "validation_time_s": float(sp.get("validation_time_s", 60.0)),
         "quantum": bool(sp.get("quantum", True)), "quantum_eps_rel": float(sp.get("quantum_eps_rel", 0.01)),
         "quantum_noise_p2": [float(x) for x in sp.get("quantum_noise_p2", [0.0, 1e-5, 1e-4, 1e-3])],
         "quantum_gates_per_A": int(sp.get("quantum_gates_per_A", 250))}
    if not 16 <= p["paths"] <= 20_000_000:
        raise ValueError("solver_params.paths must be in 16..20000000")
    for a in p["reliabilities"]:
        if not 0 < a < 1:
            raise ValueError("solver_params.reliabilities must lie in (0, 1)")
    if not 0 <= p["validation_seeds"] <= 1000:
        raise ValueError("solver_params.validation_seeds must be in 0..1000")
    if not 0 < p["validation_time_s"] <= 3600:
        raise ValueError("solver_params.validation_time_s must be in (0, 3600]")
    if not 1e-4 <= p["quantum_eps_rel"] <= 0.5:
        raise ValueError("solver_params.quantum_eps_rel must be in [0.0001, 0.5]")
    if not p["quantum_noise_p2"] or len(p["quantum_noise_p2"]) > 8 or any(not 0 <= x < 0.5 for x in p["quantum_noise_p2"]):
        raise ValueError("solver_params.quantum_noise_p2 must be 1..8 two-qubit error rates in [0, 0.5)")
    if not 1 <= p["quantum_gates_per_A"] <= 1_000_000:
        raise ValueError("solver_params.quantum_gates_per_A must be in 1..1000000")
    return p


JT_MAX_JUNCTION_MB = 150      # working-memory cap per exact junction solve (the executor has 512 MB)
JT_EXACT_SECONDS = 10.0       # largest exact solve the router may start (estimated on a desktop core)
JT_TIME_LIMIT_S = 75.0        # stop starting new questions after this (the executor stops jobs at 120 s)


def _jointtail(prob, pr, t_all):
    """n-country portfolios (schema jointtail-v1): answered by the vendored jointtail library (exact where the router
    can, sampled with intervals otherwise), with a memory cap on exact solves and a time guard between questions."""
    try:
        import jointtail
        from jointtail import router
        from jointtail.methods import exact as jt_exact
    except ImportError as e:
        raise NotImplementedError(
            f"{len(prob.countries) or 'n'}-country input needs the 'jointtail' library, which is not in this build "
            "(tools/build_solver.py vendors it)") from e
    if prob.schema != "jointtail-v1":
        raise NotImplementedError("portfolios of more than two countries use the jointtail-v1 schema "
                                  "(see datasets/jointtail-v1-carec10.json); the adb_drb track is two-country")
    req = prob.raw
    if not prob.questions:
        raise ValueError("questions: give at least one question for a jointtail-v1 portfolio")
    jt_exact.MAX_JUNCTION_MB = JT_MAX_JUNCTION_MB
    budget = {"paths": int(prob.budget.get("paths", pr["paths"])),
              "exact_seconds": float(prob.budget.get("exact_seconds", JT_EXACT_SECONDS))}
    if prob.budget.get("seconds") is not None:
        budget["seconds"] = float(prob.budget["seconds"])
    if not 16 <= budget["paths"] <= 2_000_000:
        raise ValueError("budget.paths must be in 16..2000000 for jointtail-v1 portfolios")
    budget["exact_seconds"] = min(max(budget["exact_seconds"], 0.0), 60.0)
    seed = int(prob.seed if prob.seed is not None else pr["seed"])
    method = req.get("method", "auto")
    t0 = time.perf_counter()
    pf = req["portfolio"]
    if isinstance(pf, dict) and ("elt" in pf or "ylt" in pf):
        raise ValueError("portfolio: ELT/YLT file inputs are not available on the Platform; give countries and edges")
    spec = jointtail.PoolSpec.from_dict(pf) if isinstance(pf, dict) else jointtail.PoolSpec.from_preset(str(pf))
    t_spec = time.perf_counter() - t0
    log.info("jointtail %s: pool %s, %d countries, %d questions", jointtail.__version__, spec.name, spec.n,
             len(prob.questions))
    answers, skipped = [], []
    for k, q in enumerate(prob.questions):
        if time.perf_counter() - t_all > JT_TIME_LIMIT_S:
            skipped.append({"question": q, "reason": f"time guard: {JT_TIME_LIMIT_S:.0f} s used"})
            continue
        a = router.solve(spec, q, budget=budget, method=method, seed=seed + k)
        d = a.to_dict() if method != "compare" else [x.to_dict() for x in a]
        answers.append(d)
        for x in (d if isinstance(d, list) else [d]):
            log.info("  %s: %s %s (%s, %.2f s)", q.get("type"), x.get("value") if not isinstance(x.get("value"), dict)
                     else "table", "exact" if x.get("exact") else x.get("ci95"), x.get("method"), x.get("seconds", 0))
    bi = _build_info()
    return {"schema": "jointtail-v1", "answers": answers, "skipped": skipped,
            "inputs_used": {"pool": spec.name, "countries": list(spec.ids), "n": spec.n, "budget": budget,
                            "method": method, "seed": seed, "portfolio": spec.to_dict(),
                            "solver_params": pr, "guards": {"max_junction_mb": JT_MAX_JUNCTION_MB,
                                                            "time_limit_s": JT_TIME_LIMIT_S}},
            "timing": {"spec_s": t_spec, "total_s": time.perf_counter() - t_all},
            "solver": {"name": NAME, "version": VERSION, "git_commit": _commit(),
                       "source": bi.get("source", "github.com/CL0908/adb-quantum-challenge"), "runtime": _runtime(),
                       "engine": f"jointtail {jointtail.__version__}"}}


def _answers(prob, md, term, annual, exact, pr):
    """jointtail-v1: answer each requested question from the exact law."""
    out = []
    for q in prob.questions:
        t0 = time.perf_counter()
        ty = q["type"]
        thr = float(q.get("threshold", md.threshold))
        f = em.target_table(md, thr)
        extra = {}
        if ty == "expected_loss":
            v = float(term @ f[0])
        elif ty == "exceedance":
            v = float(term @ f[2])
        elif ty == "stop_loss":
            v = float(term @ f[3])
        elif ty == "joint_attachment":
            v = float(term @ f[1])
        elif ty == "joint_exhaustion":
            v = float(term @ f[4])
        else:
            d = dec.decisions(md, annual, term, [float(x) for x in q.get("limits", pr["pool_limits_usd"])],
                              [float(q.get("reliability", 0.99))] if ty == "capital_for_reliability" else pr["reliabilities"],
                              float(q.get("facility", pr["facility_usd"])))
            key = {"pooled_limit": "pooled_limit", "capital_for_reliability": "capital", "contingency": "contingency"}[ty]
            extra = d[key]
            v = None
        out.append({"question": q, "value": v, "ci95": None, "exact": True, "method": "exact-two-country",
                    "paths": None, "seconds": time.perf_counter() - t0, "extra": extra,
                    "provenance": {"engine": f"{NAME} {VERSION}", "commit": _commit(), "seed": prob.seed}})
    return out


def run(input_data: dict, solver_params: dict = None, extra_arguments: dict = None) -> dict:
    t_all = time.perf_counter()
    if not _BLAS_LIMITED:
        _BLAS_LIMITED.extend(_blas_single_thread() or ["none found"])
    # parameters may also come inside the input JSON; the solver_params argument wins on a clash
    from_input, from_arg = schema.input_solver_params(input_data), dict(solver_params or {})
    pr = _params({**from_input, **from_arg})
    pr_source = {"input_data": sorted(from_input), "argument": sorted(from_arg)}
    prob = schema.parse(input_data)
    log.info("parsed input: schema=%s countries=%s", prob.schema, list(prob.countries))
    if prob.external:
        return _jointtail(prob, pr, t_all)
    if prob.schema == "jointtail-v1":
        pr["paths"] = int(prob.budget.get("paths", pr["paths"]))
        if prob.seed is not None:
            pr["seed"] = int(prob.seed)
    md = prob.model
    t_parse = time.perf_counter() - t_all

    t0 = time.perf_counter()
    annual, term, exact = em.solve_exact(md)
    t_exact = time.perf_counter() - t0
    log.info("exact targets computed in %.4f s", t_exact)
    for k in TARGET_KEYS:
        log.info("  %s = %.10g", k, exact[k])

    samples, t_sample = None, 0.0
    if pr["compare"]:
        t0 = time.perf_counter()
        samples = sampler.compare(md, exact, paths=pr["paths"], seed=pr["seed"])
        log.info("plain MC and exponential twisting (%d paths) in %.3f s", pr["paths"], time.perf_counter() - t0)
        t1 = time.perf_counter()
        samples["rdpo"] = rdpo.fit_and_estimate(md, exact, paths=pr["paths"], seed=pr["seed"])
        log.info("RDPO-lite (%d paths per target, training charged) in %.3f s", pr["paths"], time.perf_counter() - t1)
        for k in TARGET_KEYS:
            r = samples["rdpo"][k]
            log.info("  RDPO %s: rel. error %.4f, ESS %.0f, interval %s", k, r["rel_error"], r["ess"],
                     "ok" if r["interval_reliable"] else "unreliable")
        t_sample = time.perf_counter() - t0

    qst, t_q = None, 0.0
    if pr["quantum"]:
        t0 = time.perf_counter()
        try:
            qst = quantum.quantum_stage(md, annual, term, exact, rdpo=(samples or {}).get("rdpo"),
                                        eps_rel=pr["quantum_eps_rel"], noise_p2=pr["quantum_noise_p2"],
                                        gates_per_a=pr["quantum_gates_per_A"], seed=pr["seed"])
            for k, q in qst["targets"].items():
                for r in q.get("runs", []):
                    log.info("quantum %s p2=%g: rel. error %.4f, %d A calls, %s", k, r["two_qubit_error"],
                             r["rel_error"], r["A_calls"], r.get("guard", "no classical guard"))
        except Exception as e:   # optional stage: never lose the main result to it
            log.exception("quantum stage failed")
            qst = {"error": f"{type(e).__name__}: {e}"}
        t_q = time.perf_counter() - t0

    val, t_val = None, 0.0
    if pr["validation_seeds"] > 0:
        t0 = time.perf_counter()
        val = validate.validate(md, exact, pr["paths"], pr["seed"] + 1, pr["validation_seeds"],
                                pr["validation_time_s"], first_run_s=t_sample or None, log=log)
        t_val = time.perf_counter() - t0
        for m, q in val.get("pooled", {}).items():
            log.info("validation %s: coverage %.3f over %d intervals, max rel. error %.4f", m, q["coverage"],
                     q["intervals"], q["max_abs_rel_error"])

    t0 = time.perf_counter()
    decs = (dec.decisions(md, annual, term, pr["pool_limits_usd"], pr["reliabilities"], pr["facility_usd"])
            if pr["decisions"] else None)
    t_dec = time.perf_counter() - t0

    out = {k: float(exact[k]) for k in TARGET_KEYS}
    out["estimates"] = {}
    for k in TARGET_KEYS:
        e = {"exact": float(exact[k])}
        if samples:
            e["mc"] = samples["mc"][k]
            e["exponential_twisting"] = {**samples["twist"][k], "theta_x_threshold": samples["twist_theta_k"][k]}
            e["rdpo"] = samples["rdpo"][k]
        out["estimates"][k] = e
    if qst is not None:
        out["quantum"] = qst
    if val is not None:
        out["validation"] = val
    if decs is not None:
        out["decisions"] = decs
    if prob.schema == "jointtail-v1":
        out["schema"] = "jointtail-v1"
        out["answers"] = _answers(prob, md, term, annual, exact, pr)
    out["inputs_used"] = {
        "schema": prob.schema, "name": prob.name, "countries": list(prob.countries),
        "term_years": md.years, "earthquake_annual_exceedance_probabilities":
            {c: list(t) for c, t in zip(prob.countries, md.tails)},
        "earthquake_conditional_trigger_probabilities":
            {f"{prob.countries[1]}_given_{prob.countries[0]}": md.cond[0],
             f"{prob.countries[0]}_given_{prob.countries[1]}": md.cond[1]},
        "earthquake_common_rate_multiplier": md.m,
        "earthquake_sublimit_usd": list(md.eq_limit), "precipitation_sublimit_usd": list(md.rain_limit),
        "precipitation_annual_trigger_probability": list(md.rain_q),
        "precipitation_common_rate_share": md.rain_share, "precipitation_rate_multiplier": md.rain_mult,
        "portfolio_threshold_usd": md.threshold, "terms_source": prob.terms_source,
        "solver_params": pr, "solver_params_set_in": pr_source}
    log.info("terms: tiers from %s, conditional from %s", prob.terms_source.get("tiers"),
             prob.terms_source.get("conditional"))
    out["timing"] = {"parse_s": t_parse, "exact_s": t_exact, "sampling_s": t_sample,
                     "decisions_s": t_dec, "quantum_s": t_q, "validation_s": t_val, "total_s": time.perf_counter() - t_all}
    bi = _build_info()
    out["solver"] = {"name": NAME, "version": VERSION, "git_commit": _commit(),
                     "source": bi.get("source", "github.com/CL0908/adb-quantum-challenge"),
                     "runtime": _runtime(),
                     "methods": {"exact": "closed form on the 100-state annual law (reference)",
                                 "mc": "plain Monte Carlo, Wilson interval for probabilities",
                                 "exponential_twisting": "one tilt of the total loss, defensive mixture; ESS flag",
                                 "rdpo": "learned state-dependent sampler (multilevel cross-entropy), training "
                                         "charged, conservative interval (wider of batch-means t and i.i.d.); ESS flag",
                                 "quantum": "guarded iterative amplitude estimation on a tilted product-form loading, "
                                            "emulated on CPU (no quantum hardware); falls back to RDPO when its "
                                            "interval disagrees"}}
    log.info("done in %.3f s", out["timing"]["total_s"])
    return out
