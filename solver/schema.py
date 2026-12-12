"""Input adapter: platform JSON -> a validated Problem.

Tracks: "adb_drb" (the Platform datasets) and "jointtail-v1" (the library contract).
Only this file knows about input formats.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

try:
    from .engine.model import Model
    from .engine.terms import DEFAULT_COND, DEFAULT_TIERS, canon
except ImportError:  # flat layout: engine/ sits next to this file
    from engine.model import Model
    from engine.terms import DEFAULT_COND, DEFAULT_TIERS, canon

KNOWN_TRACKS = ("adb_drb",)
PRESETS = {"adb-base": {}, "adb-independent": {"m": 0.0, "rain_share": 0.0},
           "adb-common-shock": {"m": 2.0}, "adb-rain-stress": {"rain_mult": 2.0},
           "adb-rain-cover": {"eq_limit": (60e6, 60e6), "rain_limit": (20e6, 20e6)}}
QUESTION_TYPES = ("expected_loss", "exceedance", "stop_loss", "joint_attachment", "joint_exhaustion",
                  "pooled_limit", "capital_for_reliability", "contingency")


@dataclass
class Problem:
    schema: str
    name: str
    countries: tuple
    model: Model
    terms_source: dict = field(default_factory=dict)
    questions: list = field(default_factory=list)
    budget: dict = field(default_factory=dict)
    seed: int = None
    raw: dict = field(default_factory=dict)
    external: bool = False      # more than two countries: needs jointtail


def _num(x, name, lo=None, hi=None, lo_open=False, hi_open=False):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name}: expected a finite number, got {x!r}")
    if lo is not None and (x < lo or (lo_open and x == lo)):
        raise ValueError(f"{name}: must be {'>' if lo_open else '>='} {lo}, got {x}")
    if hi is not None and (x > hi or (hi_open and x == hi)):
        raise ValueError(f"{name}: must be {'<' if hi_open else '<='} {hi}, got {x}")
    return float(x)


def _pair(x, name, **kw):
    if isinstance(x, (list, tuple)):
        if len(x) != 2:
            raise ValueError(f"{name}: expected 2 values (one per country), got {len(x)}")
        return tuple(_num(v, f"{name}[{i}]", **kw) for i, v in enumerate(x))
    v = _num(x, name, **kw)
    return (v, v)


def _tiers(x, name):
    if not isinstance(x, (list, tuple)) or len(x) != 4:
        raise ValueError(f"{name}: expected 4 tier exceedance probabilities (>=25%, 50%, 75%, 100%)")
    t = tuple(_num(v, f"{name}[{i}]", lo=0, hi=1, lo_open=True, hi_open=True) for i, v in enumerate(x))
    if not all(t[i] > t[i + 1] for i in range(3)):
        raise ValueError(f"{name}: tier probabilities must be strictly decreasing")
    return t


def _unwrap(d):
    if isinstance(d, str):
        d = json.loads(d)
    if not isinstance(d, dict):
        raise ValueError("input_data must be a JSON object")
    if "track" not in d and "schema" not in d:
        for key in ("data", "input", "input_data", "dataset", "payload"):
            if isinstance(d.get(key), dict):
                return _unwrap(d[key])
        if len(d) == 1 and isinstance(next(iter(d.values())), dict):
            return _unwrap(next(iter(d.values())))
    return d


def _load_terms_file(path):
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        p = (base / path)
        if p.is_file():
            return json.loads(p.read_text())
    return None


def _resolve_terms(d, codes):
    """Return (tiers[2], cond[2], source dict). Inputs override embedded defaults."""
    src = {"tiers": "embedded brief defaults", "conditional": "embedded brief defaults"}
    terms = {}
    if isinstance(d.get("terms"), dict):
        terms.update(d["terms"])
    if d.get("terms_file"):
        loaded = _load_terms_file(d["terms_file"])
        if isinstance(loaded, dict):
            terms = {**loaded, **terms}
            src["terms_file"] = f"loaded {d['terms_file']}"
        else:
            src["terms_file"] = f"{d['terms_file']} not available; using embedded defaults"
    for k in ("earthquake_annual_exceedance_probabilities", "earthquake_conditional_trigger_probabilities"):
        if k in d:
            terms[k] = d[k]
    ex = terms.get("earthquake_annual_exceedance_probabilities", terms.get("annual_exceedance_probabilities"))
    cp = terms.get("earthquake_conditional_trigger_probabilities", terms.get("conditional_trigger_probabilities"))

    tiers = []
    for i, c in enumerate(codes):
        if ex is None:
            if c not in DEFAULT_TIERS:
                raise ValueError(f"no earthquake terms for country {c!r}: provide "
                                 "earthquake_annual_exceedance_probabilities")
            tiers.append(DEFAULT_TIERS[c])
        else:
            if isinstance(ex, dict):
                m = {canon(k): v for k, v in ex.items()}
                if c not in m:
                    raise ValueError(f"earthquake_annual_exceedance_probabilities: missing country {c}")
                tiers.append(_tiers(m[c], f"exceedance[{c}]"))
            elif isinstance(ex, list) and len(ex) == len(codes):
                tiers.append(_tiers(ex[i], f"exceedance[{c}]"))
            else:
                raise ValueError("earthquake_annual_exceedance_probabilities: use {country: [4 values]} or one list per country")
            src["tiers"] = "input"
    a, b = codes
    if cp is None:
        if (a, b) not in DEFAULT_COND:
            raise ValueError("no conditional trigger probabilities for these countries: provide "
                             "earthquake_conditional_trigger_probabilities")
        cond = (DEFAULT_COND[(a, b)], DEFAULT_COND[(b, a)])
    else:
        src["conditional"] = "input"
        if isinstance(cp, dict):
            m = {}
            for k, v in cp.items():
                if isinstance(v, dict):                       # {"KGZ": {"TJK": 0.075}}
                    for k2, v2 in v.items():
                        m[(canon(k), canon(k2))] = v2
                else:                                         # {"TJK_given_KGZ": 0.075} or "TJK|KGZ"
                    for sep in ("_given_", "|", "/"):
                        if sep in k:
                            x, y = k.split(sep, 1)
                            m[(canon(y), canon(x))] = v
                            break
            if (a, b) not in m or (b, a) not in m:
                raise ValueError("earthquake_conditional_trigger_probabilities: need both directions "
                                 f"({b} given {a}) and ({a} given {b})")
            cond = (m[(a, b)], m[(b, a)])
        elif isinstance(cp, (list, tuple)) and len(cp) == 2:
            cond = tuple(cp)                                  # [Pr(b|a), Pr(a|b)]
        else:
            raise ValueError("earthquake_conditional_trigger_probabilities: unsupported shape")
        cond = tuple(_num(v, "conditional trigger probability", lo=0, hi=1) for v in cond)
    return tuple(tiers), cond, src


def _parse_adb_drb(d):
    countries = d.get("countries")
    if not isinstance(countries, list) or not all(isinstance(c, str) for c in countries):
        raise ValueError("countries: expected a list of country codes")
    codes = tuple(canon(c) for c in countries)
    if len(set(codes)) != len(codes) or len(codes) < 2:
        raise ValueError("countries: need at least two distinct country codes")
    if len(codes) > 2:
        return Problem("adb_drb", d.get("name", "adb_drb"), codes, None, raw=d, external=True)
    years = d.get("term_years", 3)
    if isinstance(years, bool) or not isinstance(years, int) or not 1 <= years <= 10:
        raise ValueError(f"term_years: expected an integer in 1..10, got {years!r}")
    tiers, cond, src = _resolve_terms(d, codes)
    md = Model(
        tails=tiers, cond=cond,
        m=_num(d.get("earthquake_common_rate_multiplier", 1.0), "earthquake_common_rate_multiplier", lo=0),
        rain_q=_pair(d.get("precipitation_annual_trigger_probability", 0.02),
                     "precipitation_annual_trigger_probability", lo=0, hi=1, hi_open=True),
        rain_mult=_num(d.get("precipitation_rate_multiplier", 1.0), "precipitation_rate_multiplier", lo=0),
        rain_share=_num(d.get("precipitation_common_rate_share", 0.25), "precipitation_common_rate_share", lo=0, hi=1),
        eq_limit=_pair(d["earthquake_sublimit_usd"] if "earthquake_sublimit_usd" in d else 70e6,
                       "earthquake_sublimit_usd", lo=0, lo_open=True),
        rain_limit=_pair(d.get("precipitation_sublimit_usd", 10e6), "precipitation_sublimit_usd", lo=0),
        threshold=_num(d.get("portfolio_threshold_usd", 80e6), "portfolio_threshold_usd", lo=0),
        years=years)
    return Problem("adb_drb", str(d.get("name", d.get("scenario", "adb_drb"))), codes, md, terms_source=src, raw=d)


def _parse_jointtail(d):
    pf = d.get("portfolio", {})
    if not isinstance(pf, dict):
        raise ValueError("portfolio: expected an object")
    qs = d.get("questions", [])
    if not isinstance(qs, list):
        raise ValueError("questions: expected a list")
    for q in qs:
        if not isinstance(q, dict) or q.get("type") not in QUESTION_TYPES:
            raise ValueError(f"questions: unknown question {q!r}; types: {', '.join(QUESTION_TYPES)}")
    budget = d.get("budget", {}) or {}
    seed = d.get("seed")
    if "preset" in pf:
        name = pf["preset"]
        if name in PRESETS:
            kw = {"tails": (DEFAULT_TIERS["KGZ"], DEFAULT_TIERS["TJK"]),
                  "cond": (DEFAULT_COND[("KGZ", "TJK")], DEFAULT_COND[("TJK", "KGZ")])}
            kw.update(PRESETS[name])
            return Problem("jointtail-v1", name, ("KGZ", "TJK"), Model(**kw),
                           {"tiers": "preset", "conditional": "preset"}, qs, budget, seed, d)
        return Problem("jointtail-v1", str(name), (), None, questions=qs, budget=budget, seed=seed, raw=d, external=True)
    cs, edges = pf.get("countries"), pf.get("edges", [])
    if not isinstance(cs, list) or not cs:
        raise ValueError("portfolio: give a preset or a countries list")
    if len(cs) != 2 or len(edges) > 1:
        return Problem("jointtail-v1", "custom", tuple(str(c.get("id")) for c in cs), None,
                       questions=qs, budget=budget, seed=seed, raw=d, external=True)
    ids = tuple(canon(c.get("id", i)) for i, c in enumerate(cs))
    e = edges[0] if edges else {"eq_conditional": [0.0, 0.0], "eq_multiplier": 1.0, "rain_shared": 0.0}
    md = Model(
        tails=tuple(_tiers(c.get("eq_exceedance"), f"{i}.eq_exceedance") for i, c in zip(ids, cs)),
        cond=tuple(_pair(e.get("eq_conditional", [0.0, 0.0]), "eq_conditional", lo=0, hi=1)),
        m=_num(e.get("eq_multiplier", 1.0), "eq_multiplier", lo=0),
        rain_q=tuple(_num(c.get("rain_prob", 0.02), "rain_prob", lo=0, hi=1, hi_open=True) for c in cs),
        rain_mult=_num(pf.get("rain_multiplier", 1.0), "rain_multiplier", lo=0),
        rain_share=_num(e.get("rain_shared", 0.25), "rain_shared", lo=0, hi=1),
        eq_limit=tuple(_num(c.get("eq_limit", 70e6), "eq_limit", lo=0, lo_open=True) for c in cs),
        rain_limit=tuple(_num(c.get("rain_limit", 10e6), "rain_limit", lo=0) for c in cs),
        threshold=_num(pf.get("threshold_usd", 80e6), "threshold_usd", lo=0),
        years=int(pf.get("term_years", 3)))
    return Problem("jointtail-v1", "custom", ids, md, {"tiers": "input", "conditional": "input"}, qs, budget, seed, d)


def input_solver_params(input_data):
    """Optional `solver_params` object inside the input JSON (the Platform's no-code job wizard takes custom input
    but has no field for solver parameters)."""
    sp = _unwrap(input_data).get("solver_params", {})
    if not isinstance(sp, dict):
        raise ValueError("solver_params in the input must be a JSON object")
    return sp


def parse(input_data):
    d = _unwrap(input_data)
    if d.get("schema") == "jointtail-v1":
        return _parse_jointtail(d)
    track = d.get("track")
    if track == "adb_drb":
        return _parse_adb_drb(d)
    raise ValueError(f"unknown track {track!r} (schema {d.get('schema')!r}); "
                     f"supported: tracks {list(KNOWN_TRACKS)} or schema 'jointtail-v1'")
