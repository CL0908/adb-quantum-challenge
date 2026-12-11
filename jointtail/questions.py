"""Questions: what to ask of a pool (the contract of docs/phase2/ARCHITECTURE.md, "Questions")."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

TYPES = {
    "expected_loss": "US$ per term",
    "exceedance": "probability",
    "stop_loss": "US$",
    "joint_attachment": "probability",
    "joint_exhaustion": "probability",
    "pooled_limit": "share of expected claims paid (per limit)",
    "capital_for_reliability": "US$",
    "contingency": "probability of >= 2 simultaneous draws (liquidity-gap table in extra)",
    "stress": "worst value of the inner question over the grid (table in extra)",
}
STRESS_KEYS = ("eq_share", "rain_share", "eq_multiplier", "rain_multiplier")


def _num(x, name):
    try:
        return float(x)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a number, got {x!r}")


@dataclass
class Question:
    type: str
    threshold: Optional[float] = None          # US$ (exceedance, stop_loss)
    pair: Optional[tuple] = None               # two country ids (joint_*)
    limits: Optional[tuple] = None             # US$ (pooled_limit)
    reliability: Optional[float] = None        # in (0, 1) (capital_for_reliability)
    facility: Optional[float] = None           # US$ (contingency)
    trigger: Any = None                        # contingency: loss level per country (US$ number, or {id: US$}); None = any payout
    years: Optional[float] = None              # contingency: horizon (None = the spec's term)
    grid: Optional[dict] = None                # stress: {"eq_share": [...], "rain_share": [...], ...}
    inner: Optional[dict] = None               # stress: Question.to_dict() of the inner question

    def __post_init__(self):
        if self.type not in TYPES:
            raise ValueError(f"unknown question type {self.type!r}; choose from {sorted(TYPES)}")
        t = self.type
        if t in ("exceedance", "stop_loss"):
            if self.threshold is None:
                raise ValueError(f"{t} needs a threshold (US$)")
            self.threshold = _num(self.threshold, "threshold")
            if self.threshold < 0:
                raise ValueError("threshold must be >= 0")
        if t in ("joint_attachment", "joint_exhaustion"):
            if self.pair is None or len(self.pair) != 2 or self.pair[0] == self.pair[1]:
                raise ValueError(f"{t} needs a pair of two different country ids")
            self.pair = (str(self.pair[0]), str(self.pair[1]))
        if t == "pooled_limit":
            if not self.limits:
                raise ValueError("pooled_limit needs a non-empty list of limits (US$)")
            self.limits = tuple(_num(x, "limit") for x in self.limits)
            if min(self.limits) <= 0:
                raise ValueError("limits must be > 0")
        if t == "capital_for_reliability":
            self.reliability = _num(self.reliability, "reliability")
            if not 0 < self.reliability < 1:
                raise ValueError("reliability must be in (0, 1)")
        if t == "contingency":
            self.facility = _num(self.facility, "facility")
            if self.facility < 0:
                raise ValueError("facility must be >= 0")
            if isinstance(self.trigger, dict):
                self.trigger = {str(k): _num(v, "trigger") for k, v in self.trigger.items()}
            elif self.trigger is not None:
                self.trigger = _num(self.trigger, "trigger")
            if self.years is not None:
                self.years = _num(self.years, "years")
                if self.years <= 0:
                    raise ValueError("years must be > 0")
        if t == "stress":
            if not self.grid or not self.inner:
                raise ValueError("stress needs a grid and an inner question")
            bad = [k for k in self.grid if k not in STRESS_KEYS]
            if bad:
                raise ValueError(f"unknown stress parameter(s) {bad}; choose from {list(STRESS_KEYS)}")
            self.grid = {k: [float(x) for x in (v if isinstance(v, (list, tuple)) else [v])] for k, v in self.grid.items()}
            if isinstance(self.inner, Question):
                self.inner = self.inner.to_dict()
            if self.inner.get("type") in ("stress",):
                raise ValueError("a stress question cannot be nested")

    @property
    def unit(self):
        return TYPES[self.type]

    def inner_question(self) -> "Question":
        return Question.from_dict(self.inner)

    def to_dict(self) -> dict:
        d = {"type": self.type}
        for k in ("threshold", "pair", "limits", "reliability", "facility", "trigger", "years", "grid", "inner"):
            v = getattr(self, k)
            if v is not None:
                d[k] = list(v) if isinstance(v, tuple) else v
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Question":
        d = dict(d)
        t = d.pop("type", None) or d.pop("question", None)
        allowed = {"threshold", "pair", "limits", "reliability", "facility", "trigger", "years", "grid", "inner"}
        extra = set(d) - allowed
        if extra:
            raise ValueError(f"unknown question field(s) {sorted(extra)}")
        return cls(type=t, **d)

    # --- constructors -------------------------------------------------------------------------
    @classmethod
    def expected_loss(cls): return cls("expected_loss")
    @classmethod
    def exceedance(cls, threshold): return cls("exceedance", threshold=threshold)
    @classmethod
    def stop_loss(cls, threshold): return cls("stop_loss", threshold=threshold)
    @classmethod
    def joint_attachment(cls, pair): return cls("joint_attachment", pair=tuple(pair))
    @classmethod
    def joint_exhaustion(cls, pair): return cls("joint_exhaustion", pair=tuple(pair))
    @classmethod
    def pooled_limit(cls, limits): return cls("pooled_limit", limits=tuple(limits))
    @classmethod
    def capital_for_reliability(cls, reliability): return cls("capital_for_reliability", reliability=reliability)

    @classmethod
    def contingency(cls, facility, trigger=None, years=None):
        return cls("contingency", facility=facility, trigger=trigger, years=years)

    @classmethod
    def stress(cls, grid, inner):
        return cls("stress", grid=dict(grid), inner=inner.to_dict() if isinstance(inner, Question) else dict(inner))


expected_loss = Question.expected_loss
exceedance = Question.exceedance
stop_loss = Question.stop_loss
joint_attachment = Question.joint_attachment
joint_exhaustion = Question.joint_exhaustion
pooled_limit = Question.pooled_limit
capital_for_reliability = Question.capital_for_reliability
contingency = Question.contingency
stress = Question.stress
