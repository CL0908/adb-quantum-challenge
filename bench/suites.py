"""Cells of the four suites. A cell knows how to build its problem(s) and its exact reference value."""
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .common import ROOT

SCRATCH = ROOT / "results" / "raw" / "phase2_cache"


@dataclass
class Cell:
    id: str
    suite: str
    target: str
    mu: Callable                 # () -> exact reference value
    problem: Callable            # (m=1.0) -> PortfolioProblem   (m: dependence multiplier for neighbour policies)
    anchor: int                  # RDPO path budget of the Phase 1 anchored protocol
    threshold: bool              # exceedance / stop_loss
    brief: Optional[Callable] = None     # () -> brief baseline problem bundle (benchmark suite only)
    scenario: Optional[str] = None
    neighbour: bool = False      # a neighbouring scenario (m x 1.2) exists for transfer
    group: str = ""
    reps: int = 8


def _benchmark():
    from src.rdpo import experiments_equal_time as eq
    out = []
    for sc, t in eq.CELLS_A:
        out.append(Cell(id=f"{sc}|{t}", suite="benchmark", target=t,
                        mu=(lambda sc=sc, t=t: eq.adb_objects(sc, t)[0].exact_dense()),
                        problem=(lambda m=1.0, sc=sc, t=t: eq.adb_objects(sc, t)[0]), anchor=eq.B_ADB,
                        threshold=t in ("exceedance", "stop_loss"), scenario=sc, group="benchmark", reps=24))
    return out


def _pools():
    from src.rdpo import experiments_equal_time as eq
    SCRATCH.mkdir(parents=True, exist_ok=True)
    eq.POOL_CACHE = SCRATCH
    refs = None
    out = []
    for case, t, thr in eq.CELLS_B:
        def mu(case=case, t=t, thr=thr):
            return eq.pool_refs()[case][f"{t}|{thr}"]
        out.append(Cell(id=eq.cell_id_b(case, t, thr), suite="pools", target=t, mu=mu,
                        problem=(lambda m=1.0, case=case, t=t, thr=thr: eq.pool_problem(case, t, thr)),
                        anchor=eq.B_POOL, threshold=t in ("exceedance", "stop_loss"), scenario=case, group=case, reps=6))
    return out


def _v3(family):
    from src.rdpo import experiments_v3 as v3
    out = []
    for cid, fam, kind, n, target, mu, v2s in v3.cells():
        if fam != family:
            continue
        out.append(Cell(id=cid, suite=family, target=target, mu=(lambda mu=mu: mu),
                        problem=(lambda m=1.0, fam=fam, kind=kind, n=n, target=target: v3.problem(fam, kind, n, target, m)),
                        anchor=16384, threshold=True, neighbour=True, group=f"{kind}{n}", reps=8))
    return out


def cells(suite):
    warnings.simplefilter("ignore")
    if suite == "benchmark":
        return _benchmark()
    if suite == "pools":
        return _pools()
    if suite in ("scaling", "dense"):
        return _v3(suite)
    raise ValueError(suite)


DEFAULT_BUDGETS = {"benchmark": ["auto"], "pools": ["auto"], "scaling": ["2.0"], "dense": ["2.0"]}
