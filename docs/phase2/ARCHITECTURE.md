# Phase 2 architecture (Deep Development, 2 Dec 2026 – 22 Jan 2027)

This is the contract every Phase 2 module is built against. Phase 1 code under `src/` stays where it is
(the papers and the site import it); Phase 2 adds a clean public layer on top of it.

## Goals, mapped to the organisers' four objectives

| Objective (organisers' email) | Where it lives | Milestone |
|---|---|---|
| 1 Benchmark against classical | `bench/`, `jointtail/backends/` | M1: equal wall-clock, RDPO ≥ 10/25 benchmark cells vs the brief's four methods; within 2× of twisting on dense threshold cells |
| 2 Extreme events across borders | `jointtail/data/`, `jointtail/spec.py` (multi-peril, multi-country, ELT input) | M2: both shared shares at trigger level with intervals; data-constrained range for Pr(L > 80m) narrower than [0, 9.0%] |
| 3 Feasibility and scalability | `solver/` (QCentroid), `jointtail/backends/jax_*`, quantum emulation | M3: solver runs as a Platform job; GPU/CPU scaling table; guarded quantum run or emulation |
| 4 Real decisions | `jointtail/decide/` (pricing, pooling, contingency planning, stress) | M4: three ADB questions answered end to end from one command |

## Layout

```
jointtail/                  public library (facade over src/)
  __init__.py               PoolSpec, Question, Answer, solve, load_spec, presets
  spec.py                   PoolSpec: countries, perils, tiers, limits, dependence edges, term; JSON in/out;
                            builders from_preset("adb-base" | brief scenarios | "carec10" | "asia-pacific28"),
                            from_dict, from_elt(path, …), from_ylt(path, …); to_problem() -> src PortfolioProblem/ELTModel
  questions.py              Question dataclass + constructors (see "Questions")
  answer.py                 Answer dataclass + to_dict()
  router.py                 solve(spec, question, budget=None, method="auto", seed=0) -> Answer
  methods/exact.py          dense enumeration (n ≤ 6), pair reduction, frontier variable elimination, tilted MPS
  methods/sample.py         plain MC, scrambled Sobol, exponential twisting, RDPO (Phase 2 engine), cutset
  decide/pricing.py         expected loss, risk loading under dependence ranges, spread sensitivity
  decide/pooling.py         shared-limit payout share, capital for a target reliability, layer design
  decide/contingency.py     contingency planning: chance and size of simultaneous draws on contingent financing,
                            liquidity gap quantiles per year, which country/peril drives the joint tail
  decide/stress.py          dependence stress sweeps (shared shares, multipliers) and coupling bounds
  backends/                 numpy (default) and jax (GPU when available) rollouts behind one interface
  data/                     trigger-level dependence: gridded rain, earthquake cat-in-a-box proxy, caching
  cli.py                    `python -m jointtail ask <question> --pool <preset|spec.json> [...]`
solver/                     QCentroid solver package (copied into the hosted solver repository)
  qcentroid.py              run(input_data, solver_params, extra_arguments) -> dict   (name/signature fixed)
  schema.py                 adapter: platform JSON <-> PoolSpec + questions; default schema "jointtail-v1"
  datasets/*.json           sample inputs (brief base + 4 scenarios, CAREC 10, Asia–Pacific 28)
  Launcher.ipynb            run/test in the LaunchPad
  requirements.txt, README.md
bench/                      objective-1 harness: per-query and equal wall-clock, CPU and GPU, JSON to results/phase2/
tests/phase2/               tests for everything above
```

## Core types

```python
@dataclass
class Answer:
    question: dict            # Question.to_dict()
    value: float              # in the question's unit (probability, or US$)
    ci95: tuple[float, float] | None   # None when exact
    exact: bool
    method: str               # "dense" | "pair" | "junction" | "mps" | "mc" | "sobol" | "twist" | "rdpo" | "cutset"
    paths: int | None         # simulated terms used (None when exact)
    seconds: float            # wall-clock, everything charged (training included)
    extra: dict               # method diagnostics (rel_var, ess, bond_dim, frontier_width, ...)
    provenance: dict          # {"engine": "jointtail <version>", "commit": <git sha or None>, "seed": int}
```

### Questions (`questions.py`)

| type | parameters | unit |
|---|---|---|
| `expected_loss` | — | US$ per term |
| `exceedance` | `threshold` (US$) | probability |
| `stop_loss` | `threshold` (US$) | US$ |
| `joint_attachment` | `pair` (country ids) | probability |
| `joint_exhaustion` | `pair` | probability |
| `pooled_limit` | `limits` (list of US$) | share of expected claims paid, per limit |
| `capital_for_reliability` | `reliability` (e.g. 0.95, 0.99) | US$ |
| `contingency` | `facility` (US$), `trigger` (per-country loss level), `years` | probabilities and liquidity-gap quantiles |
| `stress` | `grid` over shared shares / multipliers, inner question | table |

### Router policy (`router.solve`, `method="auto"`)
1. Pair or small-subset target → exact pair reduction.
2. n ≤ 6 → dense enumeration.
3. Frontier width ≤ 4 (junction) or MPS bond dimension within budget → exact.
4. Otherwise sample: exponential twisting for threshold targets on CPU unless a GPU backend is present;
   RDPO for joint / pair-in-large targets; plain MC only if asked.
`method="compare"` returns every applicable method on the same budget and seed (used by `bench/`).
Every Answer reports its method, exactness and full wall-clock; nothing is hidden.

## Data contract: `jointtail-v1` (default solver input/output until the Platform schema is known)

Input:
```json
{
  "schema": "jointtail-v1",
  "portfolio": {"preset": "adb-base"},
  "questions": [{"type": "exceedance", "threshold": 80000000},
                {"type": "joint_exhaustion", "pair": ["KG", "TJ"]}],
  "budget": {"paths": 65536},
  "method": "auto",
  "seed": 0
}
```
`portfolio` may instead be a full spec: `{"term_years": 3, "countries": [{"id": "KG", "eq_exceedance": [..4 tiers..],
"eq_limit": 70e6, "rain_prob": 0.02, "rain_limit": 10e6}], "edges": [{"a": "KG", "b": "TJ", "eq_conditional":
[0.075, 0.074], "eq_multiplier": 1.0, "rain_shared": 0.25}]}`, or `{"elt": {...}}` / `{"ylt": {...}}`.
`schema.py` must also accept a brief-shaped input (Table 1 exceedances, conditional trigger probabilities,
precipitation probability and shared share, scenario name) because the Platform datasets are likely in the
brief's terms. When the Platform's exact schema is known (use case › Technical details), only `schema.py` changes.

Output: `{"schema": "jointtail-v1", "answers": [Answer.to_dict(), ...], "timing": {...}, "provenance": {...}}`.

## Rules
* Never type a result number by hand in papers/site; results go to `results/phase2/*.json` with a `meta` block.
* Exact references wherever they exist; every estimate has a 95% interval and charged wall-clock.
* No secrets or personal data in the repo (sandbox credentials, CVs, emails).
* Phase 1 tests must keep passing; new tests under `tests/phase2/`.
