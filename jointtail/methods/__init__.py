"""Exact (`exact`) and sampling (`sample`) methods behind the router, and the context passed to question handlers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .sample import Budget

EXACT_METHODS = ("pair", "dense", "junction", "mps")
SAMPLE_METHODS = ("mc", "sobol", "twist", "rdpo")
ALL_METHODS = EXACT_METHODS + SAMPLE_METHODS


@dataclass
class Ctx:
    """What a question handler gets: the pool, the question, the chosen method and (for exact loss engines) the engine."""
    spec: Any
    q: Any
    how: str                       # method label of the answer
    budget: Budget
    seed: int
    engine: Optional[Any] = None   # exact loss engine (dense | junction | mps) when how is one of them
    notes: list = field(default_factory=list)
    method_req: str = "auto"      # the method the caller asked for (stress passes it to its inner solves)

    @property
    def exact(self) -> bool:
        return self.how in EXACT_METHODS


def raw(value, ci95, exact, method, paths, extra=None):
    return {"value": value, "ci95": ci95, "exact": exact, "method": method, "paths": paths, "extra": extra or {}}
