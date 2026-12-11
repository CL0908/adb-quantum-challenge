"""Policy cache and amortisation accounting.

RDPO's weak point at equal wall-clock is the training it pays for on every query. A trained policy is reusable:
the same problem asked again (another threshold query on the same pool, another seed, a bigger budget) needs no
training, and a *neighbouring* scenario (dependence m x 1.2, another rate) starts from a transferred policy
(`results/rdpo_v2_transfer.json`: error x1.8 to x84 lower at small budgets).

`problem_fingerprint(P)`     hash of everything the policy depends on: graph, limits, source laws, target, threshold,
                             pair. Two problems with equal fingerprints have the same exact value function.
`structure_key(P)`           the same without the source laws: problems with equal structure share the layout of theta,
                             so a policy of one can warm-start the other.
`PolicyCache`                in-memory (and optional on-disk) store keyed by (fingerprint, policy config).
`Amortised`                  query driver: hit -> estimation only; near hit -> transfer warm start; miss -> train.
                             Records train seconds once and the per-query cost both ways (`QueryCost`).

Accounting (always labelled, never mixed):
    cold_s         training + estimation for THIS query, nothing amortised (what a first query pays)
    warm_s         estimation only (policy served from the cache)
    amortised_s(Q) train_s / Q + warm_s     (training charged once, spread over Q queries)
"""
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np


def _arr_hash(h, a):
    a = np.ascontiguousarray(np.asarray(a))
    h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())


def structure_key(P, cfg=None):
    """Hash of the policy layout: graph, limits, source kinds/sites, target, pair (and policy config)."""
    h = hashlib.sha1()
    h.update(json.dumps([P.target, P.n, P.edges, P.a_u, P.r_u, [list(s["sites"]) for s in P.src],
                         [len(s["p"]) for s in P.src], list(P.pair)], default=str).encode())
    if cfg is not None:
        h.update(json.dumps([cfg.alpha, cfg.edge_features, cfg.relevance, cfg.value, cfg.stages], default=str).encode())
    return h.hexdigest()[:16]


def problem_fingerprint(P, cfg=None):
    """Structure + the exact source laws + the threshold. Source laws are rounded to 12 digits."""
    h = hashlib.sha1(structure_key(P, cfg).encode())
    for s in P.src:
        _arr_hash(h, np.round(s["p"], 12))
    if P.target in ("exceedance", "stop_loss"):
        h.update(repr(float(P.T)).encode())
    return h.hexdigest()[:16]


def _distance(P, Q):
    """L1 distance between source laws of two problems with the same structure."""
    return float(sum(np.abs(a["p"] - b["p"]).sum() for a, b in zip(P.src, Q.src)))


@dataclass
class Entry:
    fingerprint: str
    structure: str
    theta: np.ndarray
    train_seconds: float
    train_paths: int
    backend: str
    meta: dict = field(default_factory=dict)
    problem: object = None          # kept in memory only (for nearest-neighbour transfer)
    handle: object = None           # built policy (tables compiled), memory only


class PolicyCache:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.mem = {}
        self.hits = self.misses = self.transfers = 0
        if path:
            os.makedirs(path, exist_ok=True)

    def _file(self, fp):
        return os.path.join(self.path, f"{fp}.npz") if self.path else None

    def get(self, P, cfg=None) -> Optional[Entry]:
        fp = problem_fingerprint(P, cfg)
        e = self.mem.get(fp)
        if e is None and self.path and os.path.exists(self._file(fp)):
            z = np.load(self._file(fp), allow_pickle=False)
            e = Entry(fp, str(z["structure"]), z["theta"], float(z["train_seconds"]), int(z["train_paths"]),
                      str(z["backend"]), json.loads(str(z["meta"])))
            self.mem[fp] = e
        if e is not None:
            self.hits += 1
        else:
            self.misses += 1
        return e

    def put(self, P, theta, train_seconds, train_paths, backend, cfg=None, meta=None) -> Entry:
        fp = problem_fingerprint(P, cfg)
        e = Entry(fp, structure_key(P, cfg), np.asarray(theta, float).copy(), float(train_seconds), int(train_paths),
                  backend, dict(meta or {}), P)
        self.mem[fp] = e
        if self.path:
            np.savez(self._file(fp), structure=e.structure, theta=e.theta, train_seconds=e.train_seconds,
                     train_paths=e.train_paths, backend=backend, meta=json.dumps(e.meta, default=str))
        return e

    def nearest(self, P, cfg=None) -> Optional[Entry]:
        """Cached policy of the same structure whose source laws are closest (same d, so theta transfers)."""
        sk = structure_key(P, cfg)
        best, bd = None, np.inf
        for e in self.mem.values():
            if e.structure == sk and e.problem is not None:
                d = _distance(P, e.problem)
                if d < bd:
                    best, bd = e, d
        if best is not None:
            self.transfers += 1
        return best

    def __len__(self):
        return len(self.mem)


@dataclass
class QueryCost:
    """Cost of one answered query, with the three accountings side by side."""
    mode: str                       # "cold" | "warm" | "transfer"
    train_seconds: float            # charged once when the policy was trained (0 when taken from the cache)
    estimate_seconds: float         # this query's own time
    cold_seconds: float             # train + estimate (what a first query pays)
    warm_seconds: float             # estimate only
    amortised_over: int = 1         # number of queries the training is spread over

    @property
    def amortised_seconds(self):
        return self.train_seconds / max(self.amortised_over, 1) + self.estimate_seconds

    def to_dict(self):
        d = asdict(self); d["amortised_seconds"] = self.amortised_seconds
        return d


class Amortised:
    """RDPO query driver with a policy cache. `ask` returns (estimate dict, QueryCost)."""

    def __init__(self, backend, cache: Optional[PolicyCache] = None, train_paths=16384):
        self.backend, self.cache, self.train_paths = backend, cache or PolicyCache(), train_paths
        self.queries = 0

    def train(self, P, *, seed=0, cfg=None, paths=None, theta0=None):
        """Train once and cache; returns the entry. The training run also yields an estimate (not used)."""
        paths = paths or self.train_paths
        t0 = time.perf_counter()
        r = self.backend.fit(P, paths, seed=seed, cfg=cfg, theta0=theta0)
        sec = time.perf_counter() - t0
        return self.cache.put(P, r["theta"], sec, paths, self.backend.name, cfg, {"estimate": r["estimate"]})

    def ask(self, P, budget, *, seed=0, cfg=None, allow_transfer=True):
        self.queries += 1
        e = self.cache.get(P, cfg)
        t0 = time.perf_counter()
        if e is not None:
            if e.handle is None:
                e.handle = self.backend.policy(P, cfg=cfg, theta=e.theta)
            r = self.backend.estimate_with(P, e.theta, budget, seed=seed, cfg=cfg, policy=e.handle)
            est_s = time.perf_counter() - t0
            warm = est_s
            cost = QueryCost("warm", e.train_seconds, est_s, e.train_seconds + est_s, warm, self.queries)
            return r, cost
        near = self.cache.nearest(P, cfg) if allow_transfer else None
        r = self.backend.fit(P, budget, seed=seed, cfg=cfg, theta0=None if near is None else near.theta)
        est_s = time.perf_counter() - t0
        self.cache.put(P, r["theta"], est_s, budget, self.backend.name, cfg, {"estimate": r["estimate"]})
        mode = "transfer" if near is not None else "cold"
        return r, QueryCost(mode, 0.0, est_s, est_s, float("nan"), 1)
