"""Router: solve(spec, question, budget=None, method="auto", seed=0) -> Answer.

Policy for method="auto" (docs/phase2/ARCHITECTURE.md):
  1. pair / small-subset targets (joint attachment, joint exhaustion) and the expected loss -> exact pair reduction
     (any pool size);
  2. n <= 6 -> dense enumeration;
  3. frontier width <= 4 (junction) within the exact time budget, or an MPS bond dimension within budget -> exact;
  4. otherwise sample: exponential twisting for threshold targets on CPU (RDPO when a GPU backend is present), plain
     Monte Carlo for quantile / contingency questions. RDPO and Sobol on request.
method="compare" returns a list with one Answer per applicable method on the same budget and seed.
Every Answer charges the full wall-clock (model build, exact build or training included) and records its provenance.
"""
from __future__ import annotations

import subprocess
import time
from functools import lru_cache
from pathlib import Path

from . import __version__
from .answer import Answer
from .methods import Ctx, raw, SAMPLE_METHODS, ALL_METHODS
from .methods import exact as E
from .methods import sample as S
from .questions import Question
from .spec import PoolSpec, load_spec

PAIR_TYPES = ("joint_attachment", "joint_exhaustion", "expected_loss")
LOSS_TYPES = ("exceedance", "stop_loss", "pooled_limit", "capital_for_reliability", "contingency")
THRESHOLD_TYPES = ("exceedance", "stop_loss", "pooled_limit")


@lru_cache(maxsize=1)
def commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def provenance(seed):
    return {"engine": f"jointtail {__version__}", "commit": commit(), "seed": int(seed)}


def coerce_question(q) -> Question:
    if isinstance(q, Question):
        return q
    if isinstance(q, dict):
        return Question.from_dict(q)
    raise ValueError(f"not a question: {q!r}")


def _sampler_for(q, spec):
    """Default sampling method for a question type."""
    if q.type in THRESHOLD_TYPES:
        return "rdpo" if S.gpu_present() else "twist"
    if q.type in ("capital_for_reliability", "contingency"):
        return "mc"
    return "rdpo" if q.type.startswith("joint") else "mc"        # pair targets inside large pools: RDPO


def _validate_sampler(how, q):
    if how == "twist" and q.type not in THRESHOLD_TYPES and q.type != "expected_loss":
        raise ValueError("exponential twisting applies to threshold questions (exceedance, stop_loss, pooled_limit)")
    if q.type in ("capital_for_reliability", "contingency") and how != "mc":
        raise ValueError(f"{q.type} is sampled by plain Monte Carlo only (method='mc'); got {how!r}")
    if how == "twist" and q.type == "expected_loss":
        raise ValueError("exponential twisting applies to threshold questions")


def plan(spec: PoolSpec, q: Question, budget: S.Budget, method="auto"):
    """Choose how to answer. Returns (how, engine, notes)."""
    notes = []
    if method != "auto":
        if method not in ALL_METHODS:
            raise ValueError(f"unknown method {method!r}; choose from auto, compare, {', '.join(ALL_METHODS)}")
        if method in SAMPLE_METHODS:
            _validate_sampler(method, q)
            return method, None, notes
        if method == "pair":
            if q.type not in PAIR_TYPES:
                raise ValueError("the pair reduction answers expected_loss, joint_attachment and joint_exhaustion")
            return "pair", None, notes
        if q.type not in LOSS_TYPES:
            raise ValueError(f"{method} does not apply to a {q.type} question")
        try:
            return method, E.make_engine(spec, method, budget.exact_seconds), notes
        except E.ExactInfeasible as e:
            raise ValueError(f"method {method!r} is not feasible for this pool: {e}")
    if q.type in PAIR_TYPES:
        return "pair", None, notes
    allow = ("dense", "junction") if q.type == "contingency" else ("dense", "junction", "mps")
    eng, notes = E.choose_engine(spec, budget.exact_seconds, allow)
    if eng is not None:
        return eng.name, eng, notes
    return _sampler_for(q, spec), None, notes


def _compute(ctx: Ctx):
    q, spec = ctx.q, ctx.spec
    t = q.type
    if t == "stress":
        from .decide import stress
        return stress.compute(ctx)
    if t == "pooled_limit":
        from .decide import pooling
        return pooling.pooled_limit(ctx)
    if t == "capital_for_reliability":
        from .decide import pooling
        return pooling.capital_for_reliability(ctx)
    if t == "contingency":
        from .decide import contingency
        return contingency.compute(ctx)
    # scalar targets
    if ctx.how == "pair" or (ctx.exact and t == "expected_loss"):
        if t == "expected_loss":
            v, per = E.expected_loss_exact(spec)
            return raw(v, None, True, "pair", None, {"per_country": dict(zip(spec.ids, per))})
        return raw(E.pair_value(spec, q), None, True, "pair", None, {"pair": list(q.pair)})
    if ctx.exact:
        eng = ctx.engine
        v = eng.exceedance(q.threshold) if t == "exceedance" else eng.stop_loss(q.threshold)
        return raw(v, None, True, ctx.how, None, {"engine": dict(eng.info)})
    prob = spec.to_problem(q)
    r = S.estimate(prob, ctx.how, ctx.budget, ctx.seed)
    return raw(r["estimate"], r["ci"], False, ctx.how, r["paths"], dict(r["extra"], se=r["se"]))


def _solve_one(spec, q, budget, method, seed, t0) -> Answer:
    how, eng, notes = plan(spec, q, budget, method)
    ctx = Ctx(spec, q, how, budget, seed, eng, notes, method)
    try:
        r = _compute(ctx)
    except E.ExactInfeasible as e:                     # an exact engine ran out of budget at query time
        if method != "auto":
            raise ValueError(f"method {method!r} is not feasible: {e}")
        notes.append(f"{how}: {e}")
        ctx = Ctx(spec, q, _sampler_for(q, spec), budget, seed, None, notes, method)
        r = _compute(ctx)
        eng = None
    extra = dict(r["extra"])
    extra.setdefault("pool", spec.name)
    extra["n"] = spec.n
    if ctx.notes:
        extra["router_notes"] = list(ctx.notes)
    if eng is not None and getattr(eng, "info", None):
        extra.setdefault("engine", dict(eng.info))
    bk = S.backend_hook()
    extra["backend"] = getattr(bk, "name", "numpy") if bk is not None else "numpy"
    if q.type == "stress":
        extra.setdefault("method_requested", method)
    return Answer(question=q.to_dict(), value=r["value"], ci95=r["ci95"], exact=r["exact"], method=r["method"],
                  paths=r["paths"], seconds=time.perf_counter() - t0, extra=extra, provenance=provenance(seed))


def compare_methods(spec, q, budget):
    out = []
    if q.type == "stress":
        return ["auto"]
    if q.type in PAIR_TYPES:
        out.append("pair")
    if q.type in LOSS_TYPES:
        for how in E.applicable(spec, budget.exact_seconds):
            if how == "mps" and q.type == "contingency":
                continue
            out.append(how)
    for how in SAMPLE_METHODS:
        try:
            _validate_sampler(how, q)
            out.append(how)
        except ValueError:
            pass
    return out


def solve(spec, question, budget=None, method="auto", seed=0):
    """Answer `question` about `spec`. `spec`: PoolSpec | preset name | dict | JSON path; `question`: Question | dict;
    `budget`: Budget | dict | int paths (e.g. {"paths": 65536, "seconds": 5, "exact_seconds": 60})."""
    t0 = time.perf_counter()
    spec = load_spec(spec)
    q = coerce_question(question)
    b = S.Budget.coerce(budget)
    if method == "compare":
        res = []
        for how in compare_methods(spec, q, b):
            t1 = time.perf_counter()
            try:
                res.append(_solve_one(spec, q, b, how, seed, t1))
            except ValueError:
                continue
        return res
    return _solve_one(spec, q, b, method, seed, t0)


def solve_request(req: dict) -> dict:
    """Run a jointtail-v1 request: {"schema", "portfolio", "questions", "budget", "method", "seed"} -> output envelope
    {"schema", "answers", "timing", "provenance"}."""
    t0 = time.perf_counter()
    if not isinstance(req, dict):
        raise ValueError("a jointtail-v1 request is a JSON object")
    schema = req.get("schema", "jointtail-v1")
    if schema != "jointtail-v1":
        raise ValueError(f"unsupported schema {schema!r} (expected jointtail-v1)")
    if "portfolio" not in req:
        raise ValueError("the request needs a 'portfolio'")
    unknown = set(req) - {"schema", "portfolio", "questions", "budget", "method", "seed", "question"}
    if unknown:
        raise ValueError(f"unknown request field(s) {sorted(unknown)}")
    spec = PoolSpec.from_dict(req["portfolio"]) if isinstance(req["portfolio"], dict) else load_spec(req["portfolio"])
    qs = req.get("questions") or ([req["question"]] if "question" in req else None)
    if not qs:
        raise ValueError("the request needs a non-empty 'questions' list")
    method, seed, budget = req.get("method", "auto"), int(req.get("seed", 0)), req.get("budget")
    answers, per = [], []
    for k, q in enumerate(qs):
        t1 = time.perf_counter()
        a = solve(spec, q, budget=budget, method=method, seed=seed + k)
        answers.append(a.to_dict() if method != "compare" else [x.to_dict() for x in a])
        per.append(time.perf_counter() - t1)
    return {"schema": "jointtail-v1", "answers": answers,
            "timing": {"total_seconds": time.perf_counter() - t0, "per_question_seconds": per},
            "provenance": provenance(seed)}
