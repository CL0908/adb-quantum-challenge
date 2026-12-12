# ADB disaster-risk bond solver (QCentroid)


`qcentroid.py` exposes `run(input_data, solver_params, extra_arguments)`. It solves the two-country
(Kyrgyz Republic, Tajikistan) earthquake + precipitation bond portfolio exactly and returns the five
benchmark targets, a sampled comparison with intervals, and decision outputs.

## What it computes
Compound-Poisson earthquake rates fitted to the tier probabilities, a 25-state CTMC with a shared-event
rate, matrix exponential (one year), an independent/shared precipitation law, and a capped three-year
convolution. The targets are exact (matches the brief's Table 5 to machine precision).
The sampled comparison uses plain Monte Carlo and exponential twisting (defensive mixture, tilt chosen by a
short charged pilot) on the same path budget, with normal 95% intervals.

## Input (`track: "adb_drb"`)
`countries`, `term_years`, `earthquake_sublimit_usd`, `precipitation_sublimit_usd`,
`earthquake_common_rate_multiplier`, `precipitation_annual_trigger_probability`,
`precipitation_common_rate_share`, `precipitation_rate_multiplier`, `portfolio_threshold_usd`.
The earthquake terms are not part of the dataset (it only names `terms_file`); the brief's values are
embedded. They are overridden by `earthquake_annual_exceedance_probabilities` (`{"KGZ": [4 values], "TJK": [4 values]}`),
`earthquake_conditional_trigger_probabilities` (`{"TJK_given_KGZ": 0.075, "KGZ_given_TJK": 0.074}`) or an inline
`terms` object with the same keys. `inputs_used.terms_source` says which were used.
Also accepted: `{"schema": "jointtail-v1", ...}`. Two-country portfolios use the built-in exact model; larger ones
(presets `carec10`, `asia-pacific28`, or a `countries` + `edges` list) go to the vendored `jointtail` library, which
answers exactly where it can and samples with intervals otherwise (`datasets/jointtail-v1-*.json`). An exact solve
is capped at 150 MB of working memory and about 10 s, and no new question starts after 75 s.

## solver_params
`compare` (true), `paths` (16384), `seed` (0), `decisions` (true), `facility_usd` (40e6),
`pool_limits_usd` ([80e6, 100e6, 120e6]), `reliabilities` ([0.95, 0.99]),
`validation_seeds` (0 = off), `validation_time_s` (60), `quantum` (true), `quantum_eps_rel` (0.01),
`quantum_noise_p2` ([0, 1e-5, 1e-4, 1e-3]), `quantum_gates_per_A` (250).

Parameters can also be put inside the input JSON as a `solver_params` object (the Platform's job wizard accepts
custom input but has no field for solver parameters); the `solver_params` argument wins on a clash, and
`inputs_used.solver_params_set_in` records where each came from. `datasets/validate-adb-base.json` is the base case
with `{"validation_seeds": 20, "validation_time_s": 75}`.

Multi-seed validation: `{"validation_seeds": 20}` reruns plain MC, exponential twisting and RDPO on seeds
`seed+1 ... seed+20` at the same path budget and adds a `validation` block: per target and method, the share of runs
whose 95% interval contains the exact value (`coverage`, with a Wilson `coverage_ci95`), the median interval
half-width relative to the exact value, the median and maximum relative error and the number of intervals flagged
unreliable; `pooled` gives each method's coverage over all targets. It stops before a run that would pass
`validation_time_s` (`stopped_by_time_limit`), so on a slow executor it completes fewer seeds rather than time out.
Coverage alone can flatter a method: plain MC usually sees no joint exhaustion at all, and its Wilson interval
"covers" the exact value only because its upper end is several times that value, so read coverage with the
half-width.

## Guarded quantum stage (emulated)
`engine/quantum.py` runs the quantum estimation stage of Q-RDPO (Algorithm 2 of the proposal) on a CPU emulation;
no quantum hardware or quantum SDK is involved. Per target it (1) builds the amplitude a = mu/M that a
state-preparation circuit A would encode, loading each year in a product-form law tilted on the two countries'
uncapped losses (the tilt maximises a; M is exact from all 100^3 paths), (2) runs iterative amplitude estimation
(Clopper-Pearson, 100 shots per round) to a relative half-width of `quantum_eps_rel`, sampling each round from the
exact output law of Q^k A, with optional global depolarising noise (`quantum_noise_p2`, `quantum_gates_per_A`
two-qubit gates per application of A; the estimator is not told about the noise), and (3) accepts the quantum
interval only if it overlaps the RDPO interval, otherwise reports RDPO. The `quantum` block gives, per target, the
amplitude with and without the tilt, and per noise level the estimate and interval, the number of applications of
A, the classical paths plain MC and RDPO need for the same half-width, the guard decision, and the time one
application of A would have to take to break even with RDPO on this machine. It takes about a second.

## Output
Top level: the five `term_*` targets (exact). `estimates` (per target: `exact`, `mc`, `exponential_twisting` with
`value`, `ci95`, `rel_error`, `paths`, `seconds`), `decisions` (pooled-limit payout share, capital for 95/99%
reliability, contingency: probability both countries draw in the same term and liquidity-gap quantiles),
`quantum` (guarded amplitude estimation, emulated; see above), `validation` (only when `validation_seeds` > 0),
`inputs_used`, `timing`, `solver`.

## Limits
Designed for 1/4 vCPU, 512 MB: the default call takes a few seconds and about 130 MB (the quantum stage enumerates
the 100^3 annual paths once; `quantum: false` saves that).
Only numpy and scipy are imported. The twisted interval for the rarest target (both bonds exhausted,
about 4e-6 in the independent scenario) is optimistic at the default budget; use the exact value.

## Changes in 0.2.0

* **RDPO-lite** (`engine/rdpo.py`): the learned, state-dependent importance sampler (soft-value policy per year,
  multilevel cross-entropy, defensive mixture), trained inside the same path budget with training charged, reported
  under `estimates.<target>.rdpo` with a batch-means Student-t interval, its effective sample size and an
  `interval_reliable` flag. On the base case it estimates the joint-exhaustion probability (3.2e-5) to well under 1%
  relative error with 16,384 paths, where plain Monte Carlo usually sees zero or one event.
* Plain Monte Carlo probabilities use a **Wilson** interval (never below zero).
* Exponential twisting reports its effective sample size and flags its interval as unreliable when ESS < 100 (one
  tilt of the total loss is not built for joint events).
* `solver.git_commit` is now the GitHub source commit the build came from (`github/main` in the hosted repository).

## Changes in 0.2.1

* RDPO interval: the wider of the batch-means Student-t and the i.i.d. normal interval (coverage 94-99% per target
  over 150 runs, against 91-98% for batch means alone). The 0.2.0 Platform run missed the exact joint-exhaustion
  value by 0.02% of its value; the conservative interval covers it.

## Changes in 0.2.2

* RDPO stop-loss: trained with the same multilevel schedule as the exceedance probability (stop-loss pays only above
  the threshold), with the last fit on the excess itself. Over 40 seeds per scenario its relative error falls from
  0.8-4.0% to about 0.45% (exponential twisting: 1.0-1.9%), with 95-97.5% interval coverage. In the 0.2.0 Platform
  run it had been the one target where RDPO was less accurate than twisting.

## Changes in 0.2.3

* RDPO training: once the target level is reached, it keeps refitting until a batch at that level has well-spread
  weights (weight ESS at least a quarter of the batch). Before, a fit dominated by a few heavy paths could miss part of
  the event: on 1 seed in 50 the joint-exhaustion estimate was off by 95% (ESS 10, flagged unreliable). Over 50 seeds
  per scenario the worst joint-exhaustion error is now 0.95% (base) and 1.35% (independent), against 95% and 5.9%.
* `solver.runtime` reports the Python, numpy and scipy versions. The fitted sampler depends slightly on the scipy
  release (L-BFGS-B), so `requirements.txt` now pins the versions the Platform runs (numpy 2.3.3, scipy 1.16.2);
  a local run with these reproduces the Platform output exactly.

## Changes in 0.2.4

* `validation_seeds` / `validation_time_s` solver parameters: multi-seed validation of all three samplers against the
  exact values (coverage with a Wilson interval, interval width, error spread), time-guarded. Off by default.
  With the Platform's libraries, 20 seeds on the base case: RDPO covers 97% of 100 intervals (Wilson 92-99%) with a
  worst relative error of 1.9%; exponential twisting covers 96% with a worst error of 14.5%, and its joint-exhaustion
  interval is flagged unreliable in 18 of 20 runs.

## Changes in 0.2.5

* Solver parameters can be given inside the input JSON (`solver_params` object), so a Platform job started from
  custom input can turn on validation; `datasets/validate-adb-base.json` does this for the base case.

## Changes in 0.3.0

* Portfolios of more than two countries: `jointtail` and the parts of `src/` it imports are vendored into the build,
  with a memory cap on exact solves and a time guard; examples for the 10-country CAREC and 28-country Asia-Pacific
  pools in `datasets/`.
* BLAS runs on one thread (the executor has 1/4 vCPU; under load, multithreaded BLAS made the 28-country example 20
  times slower). `solver.runtime.blas_single_thread` lists the libraries limited.
* Guarded quantum stage (`engine/quantum.py`, on by default, `quantum: false` turns it off): tilted product-form
  loading, iterative amplitude estimation emulated on CPU with optional depolarising noise, and a guard that falls
  back to RDPO. On the five brief datasets (`results/phase2/quantum_stage.json`, Platform library versions): the
  noise-free estimate covers the exact value for all 25 targets; for the same half-width RDPO needs 0.45-18 times as
  many paths as the ideal algorithm needs applications of A (joint exhaustion 0.45-0.96: RDPO's per-path variance is
  already close to zero), so one application of A would have to take some tens of microseconds to break even
  (`break_even_seconds_per_A`, which scales with this machine's RDPO time). With noise the
  guard accepts 24 of 25 estimates at a two-qubit error of 1e-5, 7 of 25 at 1e-4 and none at 1e-3, and the reported
  value stays within 1.6% of the exact one.
