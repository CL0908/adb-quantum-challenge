"""PoolSpec: the portfolio to analyse (countries, perils, tiers, limits, dependence edges, term).

A thin, typed facade over the Phase 1 model code. A spec reduces to the source form used everywhere in
`src/` (`src.tensor.synthetic.SyntheticModel` for tier-based pools, `src.elt.convert.ELTModel` for event
loss tables) via `to_model()`, and to a `src.rdpo.problem.PortfolioProblem` for one target via `to_problem()`.

jointtail-v1 spec (also accepted by `PoolSpec.from_dict`):

    {"term_years": 3,
     "rain_multiplier": 1.0,
     "countries": [{"id": "KG", "eq_exceedance": [p25, p50, p75, p100], "eq_limit": 70e6,
                    "rain_prob": 0.02, "rain_limit": 10e6}, ...],
     "edges": [{"a": "KG", "b": "TJ", "eq_conditional": [0.075, 0.074], "eq_multiplier": 1.0, "rain_shared": 0.25}]}

* `eq_exceedance`: annual probabilities that the earthquake payout reaches 25/50/75/100% of `eq_limit`.
* An edge shares earthquakes (rate c = multiplier * 0.5 * (P(b|a) Lam_a + P(a|b) Lam_b), or the explicit
  annual `eq_rate`) and rain triggers (rate rain_shared * min(mu_a, mu_b) / max_degree).
* `{"elt": {...}}` / `{"ylt": {...}}` build the pool from an event / year loss table instead.
* All countries of one pool share the same `eq_limit` and `rain_limit` (the Phase 1 engine works on one loss grid
  of US$2.5m units); `to_model()` raises ValueError otherwise.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from src.model.poisson_fit import TAILS, P_TJ_GIVEN_KG, P_KG_GIVEN_TJ, compound_poisson_rates
from src.rdpo.problem import PortfolioProblem, ADB_SCENARIOS, UNIT
from src.tensor.synthetic import SyntheticModel, topology
from src.tensor.junction import dense_topology

from .questions import Question

BRIEF_EQ_SHARE = P_TJ_GIVEN_KG          # 0.075: the brief's conditional probability of a shared earthquake
PRESET_FILE = Path(__file__).with_name("presets.json")
ADB_PRESETS = tuple(ADB_SCENARIOS)
REGIONAL_PRESETS = ("carec10", "asia-pacific28")
SYNTHETIC_KINDS = ("ring", "chain", "complete", "star")
TARGET_OF = {"expected_loss": "expected_loss", "exceedance": "exceedance", "stop_loss": "stop_loss",
             "joint_attachment": "joint_attachment", "joint_exhaustion": "joint_exhaustion"}


# ----------------------------------------------------------------------------------------------------
# the model built from a spec (same source structure as SyntheticModel; heterogeneous parameters)
# ----------------------------------------------------------------------------------------------------
@dataclass
class JointModel(SyntheticModel):
    """SyntheticModel with per-country tiers and rain probabilities and per-edge shared rates."""
    tails: list = field(default_factory=list)
    rain_p: list = field(default_factory=list)
    shared_eq: dict = field(default_factory=dict)       # edge -> annual shared-earthquake rate (before multiplier)
    edge_mult: dict = field(default_factory=dict)
    edge_rain: dict = field(default_factory=dict)       # edge -> rain_shared share

    def __post_init__(self):
        self.lam, self.Lam = [], []
        for t in self.tails:
            l, L = compound_poisson_rates(np.asarray(t, float))
            self.lam.append(l); self.Lam.append(L)
        self.w = [l / L for l, L in zip(self.lam, self.Lam)]
        self.mu = [-math.log(1 - p) * self.rain_mult for p in self.rain_p]
        deg = np.zeros(self.n, int)
        for i, j in self.edges:
            deg[i] += 1; deg[j] += 1
        self.maxdeg = max(int(deg.max()) if self.n else 0, 1)
        self.c = {e: self.edge_mult.get(e, 1.0) * self.shared_eq[e] for e in self.edges}
        self.cr = {(i, j): self.edge_rain.get((i, j), self.rain_shared) * min(self.mu[i], self.mu[j]) / self.maxdeg
                   for i, j in self.edges}
        self.solo_eq = [self.Lam[i] - sum(v for e, v in self.c.items() if i in e) for i in range(self.n)]
        self.solo_rain = [self.mu[i] - sum(v for e, v in self.cr.items() if i in e) for i in range(self.n)]
        if min(self.solo_eq) < -1e-15 or min(self.solo_rain) < -1e-15:
            raise ValueError("infeasible dependence: the shared-event rates exceed a country's total rate "
                             "(lower eq_multiplier / eq_share or rain_share)")
        self.solo_eq = [max(v, 0.0) for v in self.solo_eq]
        self.solo_rain = [max(v, 0.0) for v in self.solo_rain]


# ----------------------------------------------------------------------------------------------------
@dataclass
class Country:
    id: str
    eq_exceedance: Optional[tuple] = None
    eq_limit: float = 70e6
    rain_prob: float = 0.02
    rain_limit: float = 10e6

    def __post_init__(self):
        self.id = str(self.id)
        self.eq_limit, self.rain_limit, self.rain_prob = float(self.eq_limit), float(self.rain_limit), float(self.rain_prob)
        if self.eq_exceedance is not None:
            t = tuple(float(x) for x in self.eq_exceedance)
            if len(t) != 4 or not all(0 < a < 1 for a in t) or any(t[k] < t[k + 1] for k in range(3)):
                raise ValueError(f"country {self.id}: eq_exceedance must be 4 decreasing probabilities in (0, 1)")
            self.eq_exceedance = t
        if not 0 <= self.rain_prob < 1:
            raise ValueError(f"country {self.id}: rain_prob must be in [0, 1)")

    def to_dict(self):
        d = {"id": self.id, "eq_limit": self.eq_limit, "rain_prob": self.rain_prob, "rain_limit": self.rain_limit}
        if self.eq_exceedance is not None:
            d["eq_exceedance"] = list(self.eq_exceedance)
        return d


@dataclass
class Edge:
    a: str
    b: str
    eq_conditional: Optional[tuple] = None      # (P(b hit | a hit), P(a hit | b hit))
    eq_rate: Optional[float] = None             # explicit annual rate of shared earthquakes (alternative)
    eq_multiplier: float = 1.0
    rain_shared: float = 0.25

    def __post_init__(self):
        self.a, self.b = str(self.a), str(self.b)
        if self.a == self.b:
            raise ValueError("an edge needs two different countries")
        if self.eq_conditional is not None:
            self.eq_conditional = tuple(float(x) for x in self.eq_conditional)
            if len(self.eq_conditional) != 2:
                raise ValueError("eq_conditional is a pair [P(b|a), P(a|b)]")
        if self.eq_rate is not None:
            self.eq_rate = float(self.eq_rate)
        if self.eq_conditional is None and self.eq_rate is None:
            self.eq_conditional = (P_TJ_GIVEN_KG, P_KG_GIVEN_TJ)
        self.eq_multiplier, self.rain_shared = float(self.eq_multiplier), float(self.rain_shared)
        if self.eq_multiplier < 0 or not 0 <= self.rain_shared <= 1:
            raise ValueError("eq_multiplier must be >= 0 and rain_shared in [0, 1]")

    def to_dict(self):
        d = {"a": self.a, "b": self.b, "eq_multiplier": self.eq_multiplier, "rain_shared": self.rain_shared}
        if self.eq_conditional is not None:
            d["eq_conditional"] = list(self.eq_conditional)
        if self.eq_rate is not None:
            d["eq_rate"] = self.eq_rate
        return d


@dataclass
class PoolSpec:
    countries: list
    edges: list = field(default_factory=list)
    term_years: float = 3.0
    rain_multiplier: float = 1.0
    name: str = "custom"
    events: Optional[list] = None               # event loss table: [{"rate": r, "payout": {country: [eq_steps, rain]}}]
    eq_limit_elt: float = 70e6                  # (ELT specs) US$ limits of the cover
    rain_limit_elt: float = 10e6

    def __post_init__(self):
        self.countries = [c if isinstance(c, Country) else Country(**c) for c in self.countries]
        self.edges = [e if isinstance(e, Edge) else Edge(**e) for e in self.edges]
        self.term_years, self.rain_multiplier = float(self.term_years), float(self.rain_multiplier)
        ids = [c.id for c in self.countries]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate country ids")
        if len(ids) < 2:
            raise ValueError("a pool needs at least two countries")
        for e in self.edges:
            if e.a not in ids or e.b not in ids:
                raise ValueError(f"edge {e.a}-{e.b} refers to an unknown country")
        if self.events is None:
            miss = [c.id for c in self.countries if c.eq_exceedance is None]
            if miss:
                raise ValueError(f"countries {miss} have no eq_exceedance (and the spec has no event table)")
        self._cache = {}

    # --- basics -------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.countries)

    @property
    def ids(self) -> list:
        return [c.id for c in self.countries]

    def index(self, cid) -> int:
        try:
            return self.ids.index(str(cid))
        except ValueError:
            raise ValueError(f"unknown country {cid!r}; the pool has {self.ids}")

    @property
    def eq_limit(self) -> float:
        return self._common("eq_limit")

    @property
    def rain_limit(self) -> float:
        return self._common("rain_limit")

    def _common(self, attr):
        if self.events is not None:
            return self.eq_limit_elt if attr == "eq_limit" else self.rain_limit_elt
        vals = {getattr(c, attr) for c in self.countries}
        if len(vals) != 1:
            raise ValueError(f"countries have different {attr} {sorted(vals)}; the engine needs one common limit per peril")
        return vals.pop()

    @property
    def full_limit(self) -> float:
        """Maximum term loss of one country (US$)."""
        return self.eq_limit + self.rain_limit

    @property
    def max_loss(self) -> float:
        return self.n * self.full_limit

    # --- dict / JSON ------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"name": self.name, "term_years": self.term_years, "rain_multiplier": self.rain_multiplier,
             "countries": [c.to_dict() for c in self.countries], "edges": [e.to_dict() for e in self.edges]}
        if self.events is not None:
            d["events"] = self.events
            d["eq_limit"], d["rain_limit"] = self.eq_limit_elt, self.rain_limit_elt
        return d

    def to_json(self, path=None, **kw) -> str:
        s = json.dumps(self.to_dict(), indent=kw.pop("indent", 1), **kw)
        if path is not None:
            Path(path).write_text(s)
        return s

    @classmethod
    def from_dict(cls, d: dict) -> "PoolSpec":
        d = dict(d)
        if "portfolio" in d and "schema" in d:           # a whole jointtail-v1 request
            d = dict(d["portfolio"])
        if "preset" in d:
            base = cls.from_preset(d.pop("preset"))
            return base.with_dependence(**{k: d.pop(k) for k in list(d) if k in
                                           ("eq_share", "rain_share", "eq_multiplier", "rain_multiplier")}) if d else base
        if "elt" in d or "ylt" in d:
            return cls._from_table(d)
        known = {"name", "term_years", "rain_multiplier", "countries", "edges", "events", "eq_limit", "rain_limit", "schema"}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown spec field(s) {sorted(extra)}")
        if "countries" not in d:
            raise ValueError("a spec needs a 'preset', an 'elt'/'ylt' table or a list of 'countries'")
        return cls(countries=d["countries"], edges=d.get("edges", []), term_years=d.get("term_years", 3.0),
                   rain_multiplier=d.get("rain_multiplier", 1.0), name=d.get("name", "custom"), events=d.get("events"),
                   eq_limit_elt=d.get("eq_limit", 70e6), rain_limit_elt=d.get("rain_limit", 10e6))

    @classmethod
    def from_json(cls, path_or_text) -> "PoolSpec":
        p = Path(str(path_or_text)) if len(str(path_or_text)) < 4096 else None
        text = p.read_text() if p is not None and p.exists() else str(path_or_text)
        return cls.from_dict(json.loads(text))

    # --- presets and builders -----------------------------------------------------------------------
    @classmethod
    def from_preset(cls, name: str) -> "PoolSpec":
        name = str(name)
        if name in ADB_PRESETS:
            kw = dict(ADB_SCENARIOS[name])
            return cls._adb(name, m=kw.get("m", 1.0), rain_mult=kw.get("rain_mult", 1.0),
                            rain_shared=kw.get("rain_shared", 0.25), eq_limit=kw.get("eq_limit", 70e6),
                            rain_limit=kw.get("rain_limit", 10e6))
        if name in REGIONAL_PRESETS:
            data = json.loads(PRESET_FILE.read_text())
            if name not in data:
                raise ValueError(f"preset file {PRESET_FILE} lacks {name!r}; run `python -m jointtail.spec` to rebuild it")
            return cls.from_dict(data[name])
        if name.replace("-", ":").split(":")[0] in SYNTHETIC_KINDS or name.startswith("band") or name.startswith("ladder"):
            kind, _, n = name.replace("-", ":").partition(":")
            try:
                return cls.synthetic(kind, int(n))
            except ValueError as e:
                raise ValueError(f"bad synthetic preset {name!r} (use kind:n, e.g. ring:12, band3:28): {e}")
        raise ValueError(f"unknown preset {name!r}; available: {', '.join(presets())}")

    @classmethod
    def _adb(cls, name, m=1.0, rain_mult=1.0, rain_shared=0.25, eq_limit=70e6, rain_limit=10e6):
        cs = [Country(c, tuple(TAILS[c]), eq_limit, 0.02, rain_limit) for c in ("KG", "TJ")]
        e = Edge("KG", "TJ", (P_TJ_GIVEN_KG, P_KG_GIVEN_TJ), None, m, rain_shared)
        return cls(cs, [e], 3.0, rain_mult, name)

    @classmethod
    def synthetic(cls, kind: str, n: int, eq_multiplier=1.0, rain_shared=0.25, rain_multiplier=1.0,
                  eq_limit=70e6, rain_limit=10e6) -> "PoolSpec":
        """n countries alternating the Kyrgyz / Tajik tiers on a dependence graph (ring, chain, complete, star,
        band<k>, ladder, ladder-diag, ladder-xdiag); the brief's shared-event structure on every edge."""
        if n < 2:
            raise ValueError("n must be >= 2")
        edges = dense_topology(kind, n)
        cs = [Country(f"C{i + 1:02d}", tuple(TAILS["KG" if i % 2 == 0 else "TJ"]), eq_limit, 0.02, rain_limit) for i in range(n)]
        es = []
        for i, j in edges:
            pij = P_TJ_GIVEN_KG if i % 2 == 0 else P_KG_GIVEN_TJ
            pji = P_KG_GIVEN_TJ if i % 2 == 0 else P_TJ_GIVEN_KG
            es.append(Edge(cs[i].id, cs[j].id, (pij, pji), None, eq_multiplier, rain_shared))
        return cls(cs, es, 3.0, rain_multiplier, f"{kind}:{n}")

    @classmethod
    def _from_table(cls, d):
        spec = d.get("elt") or d.get("ylt")
        from src.elt.convert import read_elt, read_ylt
        ids = list(spec["countries"])
        eq_limit = float(spec.get("eq_limit", 70e6))
        if "elt" in d:
            ev = read_elt(spec["path"], ids, eq_limit)
        else:
            ev = read_ylt(spec["path"], ids, int(spec["n_years"]), eq_limit)
        return cls.from_events(ev, ids, spec.get("term_years", 3.0), eq_limit, float(spec.get("rain_limit", 10e6)),
                               spec.get("name", "elt" if "elt" in d else "ylt"))

    @classmethod
    def from_events(cls, events, ids, term_years=3.0, eq_limit=70e6, rain_limit=10e6, name="elt") -> "PoolSpec":
        evs = []
        for e in events:
            if isinstance(e, dict):
                evs.append({"rate": float(e["rate"]), "payout": {str(k): [int(v[0]), int(v[1])] for k, v in e["payout"].items()}})
            else:
                evs.append({"rate": float(e.rate), "payout": {ids[c]: [int(v[0]), int(v[1])] for c, v in e.payout.items()}})
        spec = cls([Country(c, None, eq_limit, 0.0, rain_limit) for c in ids], [], term_years, 1.0, name, evs, eq_limit, rain_limit)
        m = spec.to_model()                     # derives the dependence edges (footprints) from the events
        spec.edges = [Edge(ids[i], ids[j]) for i, j in m.edges]
        spec._cache = {}
        return spec

    @classmethod
    def from_elt(cls, path, countries, eq_limit=70e6, rain_limit=10e6, term_years=3.0, name="elt") -> "PoolSpec":
        """Event loss table CSV (event_id, rate, country, eq_steps | loss_usd, rain) -> spec."""
        from src.elt.convert import read_elt
        return cls.from_events(read_elt(path, list(countries), eq_limit), list(countries), term_years, eq_limit, rain_limit, name)

    @classmethod
    def from_ylt(cls, path, countries, n_years, eq_limit=70e6, rain_limit=10e6, term_years=3.0, name="ylt") -> "PoolSpec":
        """Year loss table CSV (year, event_id, country, eq_steps | loss_usd, rain) of `n_years` simulated years -> spec."""
        from src.elt.convert import read_ylt
        return cls.from_events(read_ylt(path, list(countries), n_years, eq_limit), list(countries), term_years, eq_limit, rain_limit, name)

    # --- variants -----------------------------------------------------------------------------------
    def with_dependence(self, eq_share=None, rain_share=None, eq_multiplier=None, rain_multiplier=None) -> "PoolSpec":
        """Stress copy. `eq_share` is the shared-earthquake conditional probability on every edge (the brief's 0.075,
        i.e. eq_multiplier = eq_share / 0.075); `rain_share` the shared rain share on every edge; the multipliers
        scale the spec's own values."""
        if self.events is not None:
            raise ValueError("dependence stress is defined for tier-based pools, not event tables")
        es = []
        for e in self.edges:
            m, rs = e.eq_multiplier, e.rain_shared
            if eq_share is not None:
                m = float(eq_share) / BRIEF_EQ_SHARE
            if eq_multiplier is not None:
                m = m * float(eq_multiplier)
            if rain_share is not None:
                rs = float(rain_share)
            es.append(replace(e, eq_multiplier=m, rain_shared=rs))
        rm = self.rain_multiplier * (float(rain_multiplier) if rain_multiplier is not None else 1.0)
        return PoolSpec(list(self.countries), es, self.term_years, rm, self.name)

    def with_term(self, years) -> "PoolSpec":
        return replace(self, term_years=float(years))

    def reordered(self, order) -> "PoolSpec":
        """The same pool with countries listed in `order` (indices); used to give MPS a small-bandwidth site order."""
        return PoolSpec([self.countries[i] for i in order], list(self.edges), self.term_years, self.rain_multiplier, self.name, self.events,
                        self.eq_limit_elt, self.rain_limit_elt)

    def __eq__(self, other):          # the name is a label, not part of the model
        return isinstance(other, PoolSpec) and {**self.to_dict(), "name": ""} == {**other.to_dict(), "name": ""}

    # --- reduction to the src objects ------------------------------------------------------------------
    def edge_index(self) -> list:
        return [tuple(sorted((self.index(e.a), self.index(e.b)))) for e in self.edges]

    def to_model(self):
        """`SyntheticModel`-compatible model (tier-based pools) or `ELTModel` (event tables); cached."""
        if "model" in self._cache:
            return self._cache["model"]
        eq_limit, rain_limit = self.eq_limit, self.rain_limit
        if self.events is not None:
            from src.elt.convert import ELTModel, Event
            pos = {c: i for i, c in enumerate(self.ids)}
            evs = [Event(e["rate"], {pos[c]: (int(v[0]), int(v[1])) for c, v in e["payout"].items()}) for e in self.events]
            model = ELTModel(self.n, evs, years=self.term_years, eq_limit=eq_limit, rain_limit=rain_limit)
        else:
            idx = self.edge_index()
            if len(set(idx)) != len(idx):
                raise ValueError("duplicate edges")
            lam = []
            tails = [c.eq_exceedance for c in self.countries]
            Lam = [compound_poisson_rates(np.asarray(t))[1] for t in tails]
            shared, mult, rain = {}, {}, {}
            for (i, j), e in zip(idx, self.edges):
                a_first = self.index(e.a) == i
                if e.eq_rate is not None:
                    shared[(i, j)] = e.eq_rate
                else:
                    pa, pb = e.eq_conditional if a_first else e.eq_conditional[::-1]
                    shared[(i, j)] = 0.5 * (pa * Lam[i] + pb * Lam[j])
                mult[(i, j)], rain[(i, j)] = e.eq_multiplier, e.rain_shared
            model = JointModel(self.n, idx, m=1.0, rain_mult=self.rain_multiplier, rain_shared=0.25, years=self.term_years,
                               eq_limit=eq_limit, rain_limit=rain_limit, tails=[list(t) for t in tails],
                               rain_p=[c.rain_prob for c in self.countries], shared_eq=shared, edge_mult=mult, edge_rain=rain)
        a_u, r_u = eq_limit / 4 / UNIT, rain_limit / UNIT
        if abs(a_u - round(a_u)) > 1e-9 or abs(r_u - round(r_u)) > 1e-9:
            raise ValueError("eq_limit / 4 and rain_limit must be multiples of US$2.5m (the engine's loss unit)")
        self._cache["model"] = model
        return model

    def to_problem(self, question=None, target=None, threshold=None, pair=None) -> PortfolioProblem:
        """The `PortfolioProblem` for a question's target. Composite questions (pooled_limit, capital, contingency,
        stress) get a carrier problem (expected_loss, or stop_loss at their largest limit)."""
        q = question
        if isinstance(q, dict):
            q = Question.from_dict(q)
        tgt, thr, pr = target, threshold, pair
        if q is not None:
            if tgt is None:
                tgt = TARGET_OF.get(q.type, "expected_loss")
            if thr is None:
                thr = q.threshold
            if pr is None and q.pair is not None:
                pr = q.pair
        tgt = tgt or "expected_loss"
        pair_idx = (0, 1) if pr is None else (self.index(pr[0]), self.index(pr[1]))
        return PortfolioProblem(self.to_model(), tgt, threshold=thr, pair=pair_idx)


def presets() -> list:
    """Names accepted by `PoolSpec.from_preset` (synthetic graphs are `kind:n`)."""
    return list(ADB_PRESETS) + list(REGIONAL_PRESETS) + ["ring:12", "chain:10", "complete:6", "band3:28", "ring:50"]


def load_spec(x) -> PoolSpec:
    """A PoolSpec from a spec object, a preset name, a dict (jointtail-v1 portfolio) or a JSON file / text."""
    if isinstance(x, PoolSpec):
        return x
    if isinstance(x, dict):
        return PoolSpec.from_dict(x)
    s = str(x)
    p = Path(s)
    if p.suffix == ".json" and p.exists():
        return PoolSpec.from_dict(json.loads(p.read_text()))
    if s.lstrip().startswith("{"):
        return PoolSpec.from_dict(json.loads(s))
    return PoolSpec.from_preset(s)


# ----------------------------------------------------------------------------------------------------
# rebuild presets.json from the stored Phase 1 calibrations (results/wp2_*.json); run once, commit the output
# ----------------------------------------------------------------------------------------------------
def rebuild_presets(root=None, path=PRESET_FILE):
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    out = {}
    car = json.loads((root / "results/wp2_carec.json").read_text())["calibration"]
    order = car["order"]
    cs = [Country(c, tuple(car["tails"][c]), 70e6, car["rain_p"][c], 10e6) for c in order]
    es = [Edge(a, b, None, car["shared_rate"][f"{a}-{b}"], 1.0, 0.25) for a, b in car["edges"]]
    out["carec10"] = PoolSpec(cs, es, 3.0, 1.0, "carec10").to_dict()
    ap = json.loads((root / "results/wp2_asia_pacific.json").read_text())["calibration"]
    from src.realdata import eq_check
    years = eq_check.YEARS[1] - eq_check.YEARS[0] + 1
    order, b = ap["order"], ap["b"]
    m1 = [ap["m1"][c] for c in order]; r55 = [ap["rate55"][c] for c in order]
    tier = np.mean([np.log10(TAILS[c][0] / TAILS[c]) / b for c in ("KG", "TJ")], axis=0)
    tails = [1 - np.exp(-r55[i] * 10 ** (-b * (m1[i] + tier - 5.5))) for i in range(len(order))]
    pos = {c: i for i, c in enumerate(order)}
    shared = {}
    for k, v in ap["n_both"].items():
        x, y = k.split("-"); i, j = sorted((pos[x], pos[y]))
        shared[(i, j)] = v / years * 10 ** (-b * (max(m1[i], m1[j]) - 5.5))
    lam = [-math.log(1 - t[0]) for t in tails]
    for i in range(len(order)):                      # feasibility rescaling of src/realdata/asia_pacific_pool.py
        tot = sum(v for e, v in shared.items() if i in e)
        if tot > 0.95 * lam[i]:
            f = 0.95 * lam[i] / tot
            for e in shared:
                if i in e:
                    shared[e] *= f
    cs = [Country(c, tuple(float(x) for x in tails[i]), 70e6, 0.02, 10e6) for i, c in enumerate(order)]
    es = [Edge(order[i], order[j], None, float(r), 1.0, float(ap["rain_share"])) for (i, j), r in sorted(shared.items())]
    out["asia-pacific28"] = PoolSpec(cs, es, 3.0, 1.0, "asia-pacific28").to_dict()
    Path(path).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    rebuild_presets()
    print("wrote", PRESET_FILE)
