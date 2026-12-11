"""Answer: what every solve returns (contract of docs/phase2/ARCHITECTURE.md, "Core types")."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def plain(x):
    """Recursively convert numpy / tuples / non-finite floats to JSON-safe python objects."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


@dataclass
class Answer:
    question: dict                          # Question.to_dict()
    value: float                            # in the question's unit (probability, or US$)
    ci95: Optional[tuple]                   # None when exact
    exact: bool
    method: str                             # dense | pair | junction | mps | mc | sobol | twist | rdpo
    paths: Optional[int]                    # simulated terms used (None when exact)
    seconds: float                          # wall-clock, everything charged (training included)
    extra: dict = field(default_factory=dict)       # diagnostics; tables for list-valued questions
    provenance: dict = field(default_factory=dict)  # {"engine": "jointtail <version>", "commit": sha|None, "seed": int}

    def to_dict(self) -> dict:
        return plain({"question": self.question, "value": self.value,
                      "ci95": None if self.ci95 is None else list(self.ci95), "exact": self.exact,
                      "method": self.method, "paths": self.paths, "seconds": self.seconds,
                      "extra": self.extra, "provenance": self.provenance})

    @classmethod
    def from_dict(cls, d: dict) -> "Answer":
        return cls(question=d["question"], value=d["value"],
                   ci95=None if d.get("ci95") is None else tuple(d["ci95"]), exact=d["exact"], method=d["method"],
                   paths=d.get("paths"), seconds=d["seconds"], extra=d.get("extra", {}), provenance=d.get("provenance", {}))

    def __str__(self):
        ci = "exact" if self.ci95 is None else f"95% [{self.ci95[0]:.4g}, {self.ci95[1]:.4g}]"
        return f"{self.question.get('type')}: {self.value:.6g} ({ci}; {self.method}; {self.seconds:.3g}s)"
