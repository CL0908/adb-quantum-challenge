# jointtail: API guide

`jointtail/` is the public layer of Phase 2: a thin, typed facade over the Phase 1 code in `src/` (exact references, RDPO,
exponential twisting, junction elimination, tilted MPS). It adds no new algorithm; it chooses the right one, charges full
wall-clock and returns one `Answer` type. Contract: `docs/phase2/ARCHITECTURE.md`.

```python
from jointtail import PoolSpec, Question, solve

spec = PoolSpec.from_preset("adb-base")                  # the brief's Kyrgyz-Tajik pair
a = solve(spec, Question.exceedance(80e6))               # Answer: value, ci95 (None if exact), exact, method, paths, seconds, extra, provenance
print(a)                                                 # exceedance: ... (exact; dense; ...s)
a.to_dict()                                              # JSON-serialisable
```

## PoolSpec (`jointtail/spec.py`)

| Builder | What |
|---|---|
| `PoolSpec.from_preset(name)` | `adb-base`, `adb-independent`, `adb-common-shock`, `adb-rain-stress`, `adb-rain-cover` (brief Table 4), `carec10`, `asia-pacific28` (data-calibrated pools of `src/realdata`, stored in `jointtail/presets.json`), synthetic graphs `ring:12`, `chain:10`, `complete:6`, `star:8`, `band3:28`, `ladder:20` |
| `PoolSpec.synthetic(kind, n, ...)` | n countries alternating the Kyrgyz/Tajik tiers on a dependence graph |
| `PoolSpec.from_dict(d)` | the `jointtail-v1` portfolio (below); also `{"preset": ...}`, `{"elt": ...}`, `{"ylt": ...}` |
| `PoolSpec.from_elt(path, countries)` / `from_ylt(path, countries, n_years)` | event / year loss table CSV (see `src/elt/convert.py` for the format); events are stored in the spec, so it round-trips through JSON |
| `spec.to_dict()`, `to_json(path)`, `from_json(path)` | JSON round trip |
| `spec.to_model()`, `spec.to_problem(question)` | the `src` objects (`SyntheticModel`-compatible model / `ELTModel`, `PortfolioProblem`) |
| `spec.with_dependence(eq_share=, rain_share=, eq_multiplier=, rain_multiplier=)` | stress copy; `eq_share` is the shared-earthquake conditional probability (brief: 0.075) |

Full spec:
```json
{"term_years": 3, "rain_multiplier": 1.0,
 "countries": [{"id": "KG", "eq_exceedance": [0.03883, 0.02331, 0.0179, 0.01184], "eq_limit": 70e6, "rain_prob": 0.02, "rain_limit": 10e6},
               {"id": "TJ", "eq_exceedance": [0.03925, 0.01743, 0.01332, 0.01043], "eq_limit": 70e6, "rain_prob": 0.02, "rain_limit": 10e6}],
 "edges": [{"a": "KG", "b": "TJ", "eq_conditional": [0.075, 0.074], "eq_multiplier": 1.0, "rain_shared": 0.25}]}
```
`eq_exceedance`: annual probabilities that the earthquake payout reaches 25/50/75/100% of `eq_limit`. An edge shares
earthquakes at rate `eq_multiplier * 0.5 (P(b|a) Lam_a + P(a|b) Lam_b)` (or an explicit annual `eq_rate`) and rain triggers at
`rain_shared * min(mu_a, mu_b) / max_degree`. All countries of a pool share one `eq_limit` and one `rain_limit` (multiples of the
engine's US$2.5m loss unit); infeasible dependence (shared rates above a country's total rate) raises `ValueError`.

## Questions (`jointtail/questions.py`)

`Question.expected_loss()`, `.exceedance(T)`, `.stop_loss(T)`, `.joint_attachment((a, b))`, `.joint_exhaustion((a, b))`,
`.pooled_limit([limits])`, `.capital_for_reliability(p)`, `.contingency(facility, trigger=None, years=None)`,
`.stress(grid, inner)`. `Question.from_dict` / `to_dict` mirror the JSON `{"type": ..., ...}`.

List-valued questions return one headline number in `value` and the table in `extra`:

* `pooled_limit`: `value` = share of expected claims paid, E[min(L, limit)] / E[L], at the first limit; `extra["per_limit"]` has the
  share, the payout given up, the capital saved against separate covers and Pr(L > limit) for every limit.
* `capital_for_reliability`: smallest shared limit (on the US$2.5m grid) whose payout covers the term loss with probability >= p.
* `contingency`: a country *draws* its loss when it reaches the `trigger` (any payout if none) and the facility covers the joint
  draws up to `facility`. `value` = Pr(at least two countries draw in the term); `extra` has Pr(gap > 0), E[gap], gap quantiles
  (p50/p90/p99), the law of the number of drawing countries, and `attribution` (which countries, perils and Poisson sources dominate
  the tail given gap > 0). Exact where dense enumeration or junction elimination applies, else Monte Carlo with intervals.
* `stress`: cartesian grid over `eq_share`, `rain_share`, `eq_multiplier`, `rain_multiplier`; `extra["table"]` has the inner answer in
  every cell, `value` is the worst cell; for two-country pools `extra["coupling_bounds"]` is the model-free LP range over all couplings
  with the marginals fixed (`src/finance/analysis.py`).

## Router (`jointtail/router.py`)

`solve(spec, question, budget=None, method="auto", seed=0)`; `spec` can be a `PoolSpec`, preset name, dict or JSON path;
`budget` is `{"paths": 65536, "seconds": None, "exact_seconds": 60}`.

Auto policy: (1) pair targets and the expected loss -> exact pair reduction (any n); (2) n <= 6 -> dense enumeration;
(3) frontier width <= 4 within `exact_seconds` -> junction elimination, else a tilted MPS if the cut width and bond dimension fit;
(4) otherwise sample: exponential twisting for threshold questions (RDPO if a GPU backend is registered), plain Monte Carlo for
quantile / contingency questions. Why an exact engine was skipped is in `extra["router_notes"]`.

Methods: `pair`, `dense`, `junction`, `mps` (exact) and `mc`, `sobol`, `twist`, `rdpo` (sampling, 95% interval, training charged).
`method="compare"` returns a list with one `Answer` per applicable method on the same budget and seed. Every Answer times
everything it does with `time.perf_counter` (model build, exact build, training) and records
`provenance = {"engine": "jointtail <version>", "commit": <git sha or None>, "seed": int}`.

An optional accelerator hook `jointtail.backends.get_backend(name)` is probed once per solve and ignored when absent; the numpy
engine of `src/rdpo` is the default.

## Decisions (`jointtail/decide/`)

* `pricing.price(spec, tranches=None, stress=None)`: expected loss of layers of the pool loss, per-country bond expected loss from
  exact marginals, the risk-margin multiple read from `results/finance.json` (anchor on the issued ADB notes) and the indicative
  spread `EL * (1 + multiple)`; with `stress`, the loading of every layer under each dependence setting.
* `pooling.pooled_limit` / `capital_for_reliability` / `layer_design`, `contingency.compute`, `stress.compute`: the handlers behind
  the questions above.

## Command line

```bash
python -m jointtail ask exceedance --pool adb-base --threshold 80e6
python -m jointtail ask pooled-limit --pool carec10 --limits 80e6 100e6 120e6
python -m jointtail ask contingency --pool adb-base --facility 40e6 [--trigger 35e6] [--years 1]
python -m jointtail ask stress --pool adb-base --inner exceedance --threshold 80e6 --eq-share 0.075 0.25 0.48 --rain-share 0.02 0.25
python -m jointtail ask capital --pool carec10 --reliability 0.99
python -m jointtail ask exceedance --pool ring:50 --threshold 300e6 --method rdpo --paths 65536 --seed 1
python -m jointtail ask exceedance --pool adb-base --threshold 80e6 --method compare --json
python -m jointtail ask --spec request.json [--json]            # jointtail-v1 input
python -m jointtail adb-questions                               # the three M4 questions, writes results/phase2/adb_questions.json
python -m jointtail presets
```
`--json` prints the `jointtail-v1` output `{"schema", "answers": [Answer.to_dict(), ...], "timing", "provenance"}`; without it a
readable table. `jointtail.solve_request(request_dict)` is the same entry point for programs (the solver package uses it).

`adb-questions` answers, end to end and from one command: (1) the pooled limit (and capital for 95 / 99 / 99.5% reliability) of the
ten-country CAREC pool against separate covers and against independence; (2) how the Kyrgyz-Tajik pool tail, the shared limit and the
tranche loading move with the shared-earthquake and shared-rain shares, with the model-free range; (3) an event loss table (the demo
event set of `src/elt`) turned into a contingent-facility plan: simultaneous-draw probability, liquidity-gap quantiles, drivers.
The output carries a `meta` block (command, units, seed, commit, runtime, inputs, caveats).

## Caveats

All real-data pools use public proxies (epicentre distance, reported losses, station rain), not the bond's trigger definitions or
payout history: indicative, not a re-pricing. The event table of question 3 is an illustrative public-data event set, not a vendor
model. Capital for reliability lives on the engine's US$2.5m loss grid. The tilted MPS and cutset code of Phase 1 are used only
where listed; `cutset` conditioning (exploratory in `src/tensor/cutset.py`) is not wired into the router.

## Tests

`python -m pytest tests/phase2/test_jointtail_*.py` (about 1.5 minutes): spec round trips and equality with the Phase 1 models,
Table 5 for all five scenarios against `results/exact.json`, exact engines against each other and against stored references,
router decisions, unbiasedness of the four samplers (within 3 sigma), contingency exact vs sampled, stress and coupling bounds,
pricing, CLI smoke tests and the M4 command.
