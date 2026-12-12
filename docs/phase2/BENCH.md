# Objective 1: benchmark against classical, equal wall-clock (M1)

Everything below is produced by `python -m bench ...` and written to `results/phase2/bench_*.json` (each file has a
`meta` block: machine, threads, library versions, commit, load average). The tables in this file are generated from those
files by `python -m bench.table docs/phase2/BENCH.md`; no number here is typed by hand.

## What was built

| piece | where |
|---|---|
| backend interface (rollout, log-weights, CE / chi2 objectives and gradients, fit, estimate with a fixed policy) | `jointtail/backends/interface.py` |
| numpy backend: the Phase 2 `FastPolicy` engine, plus a state-grouped rollout (7x-8x faster, same paths) | `jointtail/backends/numpy_backend.py` |
| jax backend: `lax.scan` over sources, vectorised over paths, `vmap` over replications and scenarios, float64, autodiff objectives, product-form (twist) sampler | `jointtail/backends/jax_backend.py` |
| policy cache keyed by problem fingerprint, transfer to neighbouring scenarios, cold / warm / amortised cost accounting | `jointtail/backends/cache.py` |
| harness | `bench/` (`equal_time`, `per_query`, `throughput`, `table`) |
| tests (21, < 1 min on a quiet CPU) | `tests/phase2/test_backends.py` |

```python
from jointtail.backends import get_backend, Amortised, PolicyCache
be = get_backend("auto")                    # JOINTTAIL_BACKEND=numpy|jax overrides; auto = jax iff an accelerator is visible
pol = be.policy(problem)                    # table-driven RDPO policy of a src.rdpo PortfolioProblem
roll = pol.rollout(65536, seed=1)           # Rollout: f, log_w, loss, loss_i, loss_j, score, acts (host numpy arrays)
est = pol.estimate(1_000_000, seed=1, reps=8)    # mean / var / se of w*f, `reps` independent replications (vmap on jax)
v, g = pol.ce_objective(acts, coef)         # -sum c log q~_theta(path), gradient (convex in theta)
g = pol.mix_grad(acts, coef)                # sum c grad log q_theta(path)  (mixture policy)
logM2, g = pol.chi2_objective(roll)         # Renyi-2 / chi2 surrogate and its REINFORCE gradient
out = be.fit(problem, 16384, seed=0)        # train + estimate inside a path budget: estimate, se, ci, theta, ...
out = be.estimate_with(problem, theta, 65536, seed=3, policy=handle)   # fixed policy, estimation only (unbiased)
tw = be.product(problem)                    # exponential twist (state-independent) sampler, same interface
am = Amortised(be, PolicyCache("cache_dir"))  # query driver: hit -> no training, near hit -> transfer, miss -> train
r, cost = am.ask(problem, 16384)            # cost: cold_seconds, warm_seconds, amortised_seconds (labelled)
```

Same RNG semantics everywhere: pass the same `(N, K)` uniform matrix `U` to any backend and you get the same paths
(outcome k = number of cumulative probabilities below `U[:, k]`); the tests check identical outcomes, payoffs and
log-weights to 1e-9 between the Phase 2 engine, the grouped engine and jax. With a `seed`, numpy uses PCG64 per call
and jax threefry (`jax.random.PRNGKey(seed)`, `fold_in` per chunk and replication); the streams differ, the laws are equal.

Design decisions that matter for the numbers:

* **Warm start.** In the Phase 2 engine, a fit on a model-built problem rebuilds every source from the model (matrix
  exponentials, about 15 times) to find the twist `eta*` that initialises the policy. That is charged to every fit and
  is 40-60% of a fit on the two-country benchmark and the ring / complete problems. The backends optimise the same
  objective on the source laws already in memory (`_source_warm_start`): same `eta*` to the optimiser tolerance, and the
  estimator is unbiased for any `eta*` (it only initialises theta). `numpy-fast` keeps the original.
* **Objectives on a CPU.** The jax objectives replay every elite path through the scan (the right shape for an
  accelerator). On a CPU the numpy compressed replay (unique local states per step) is 10-20x cheaper per L-BFGS
  evaluation, so `JaxPolicy.objectives = "auto"` uses the device only on accelerators (`JOINTTAIL_JAX_OBJECTIVE=jax|numpy`
  overrides). Both are tested against each other and against finite differences.
* **Shapes.** jit recompiles per shape: path counts are padded to a 1.25-ladder, objective batches to powers of two. The first
  call of a shape costs 2-4 s of compilation (`first_call_s` in the JSON); `get_backend("jax")` enables the persistent
  compilation cache (`JOINTTAIL_JAX_CACHE`). Timings below are steady state.

## Protocol

`python -m bench equal_time --suite benchmark|pools|scaling|dense --backend numpy|jax|numpy-fast --budgets auto|<seconds>,...`

1. One timing process (nothing of ours in parallel; the machine itself was shared, the load average of every record is in
   the JSON). Methods are timed back to back with interleaved repeats and medians, on the process CPU clock
   (`--clock cpu`, default on a CPU: robust to other jobs on the box; `--clock wall` is the default on accelerators).
   Baselines get `N_eq = (S - a) / b` paths from a two-point fit `t(N) = a + b N`; RDPO gets the path budget whose fit time
   is `S`. `S = auto` is the Phase 1 rule (S = the RDPO fit at its anchor budget, 16,384 / 65,536 paths); a number of seconds
   is the v3 rule (the budget is calibrated by timing). Every size is verified by timing the method at that size.
2. Replications (24 benchmark, 8 scaling / dense, 4-6 pools; same seeds for every method) in two single-thread worker
   processes; accuracy is the relative RMSE against the exact value.
3. Everything is charged: twist optimisation, table construction, training, RQMC. Source laws (problem construction) are
   given to all methods and not charged, as in Phase 1.

RDPO variants, never mixed in one column: **`rdpo_cold`** (training inside the budget; the M1 headline),
**`rdpo_amortised`** (policy trained once before on the same problem with an independent seed; the budget buys estimation
only; its training seconds are recorded separately in `train` and are *not* in the budget; valid for repeated queries),
**`rdpo_transfer`** (policy of a neighbouring scenario, dependence x 1.2, as warm start of a normal fit; neighbour
training not charged; scaling / dense only). Baselines: the brief's four (`mc`, `sobol`, `stratified`, `importance`),
`smc` (SMC on the optimal twist), `twist` (exponential twisting with the fast product-form sampler, for threshold targets;
stronger than the Phase 1 pool baseline), and on `--backend jax` also `twist_dev` (twisting on the same device as RDPO).

M1 criteria: `rdpo_cold` beats the best of the brief's four in >= 10 of the 25 benchmark cells at equal wall-clock; and is
within 2x of twisting on the dense threshold cells.

## Results on this CPU (4 vCPU shared with other jobs; single thread; process CPU time)

Phase 1 (`results/equal_time.json`, FastPolicy engine, CPU time): RDPO kept 5/25 benchmark cells and 4/9 pool cells.

### M1 table

<!-- BEGIN:m1 -->
| suite | backend | budget | variant | wins vs brief's four | wins vs all baselines | vs twisting (median ratio, within 2x, wins) |
|---|---|---|---|---|---|---|
| benchmark | numpy | auto | rdpo_cold | 11/25 | 7/25 | 1.00, 10/10, 5/10 |
| benchmark | numpy | auto | rdpo_amortised | 16/25 | 16/25 | 0.24, 10/10, 10/10 |
| benchmark | jax | auto | rdpo_cold | 6/25 | 4/25 | 1.38, 8/10, 0/10 |
| benchmark | jax | auto | rdpo_amortised | 13/25 | 12/25 | 0.54, 9/10, 9/10 |
| dense | numpy | 2.0 s | rdpo_cold | - | 0/10 | 63.33, 0/10, 0/10 |
| dense | numpy | 2.0 s | rdpo_amortised | - | 0/10 | 52.51, 0/10, 0/10 |
| dense | numpy | 2.0 s | rdpo_transfer | - | 0/10 | 59.45, 0/10, 0/10 |
| dense | numpy | 2.0 s | rdpo_cold (time-normalised) | - | 0/10 | 68.82, 0/10, 0/10 |
| dense | numpy | 2.0 s | rdpo_amortised (time-normalised) | - | 0/10 | 51.56, 0/10, 0/10 |
| dense | numpy | 2.0 s | rdpo_transfer (time-normalised) | - | 0/10 | 24.38, 0/10, 0/10 |
| scaling | numpy | 2.0 s | rdpo_cold | - | 3/16 | 14.30, 3/16, 3/16 |
| scaling | numpy | 2.0 s | rdpo_amortised | - | 6/16 | 1.40, 11/16, 6/16 |
| scaling | numpy | 2.0 s | rdpo_transfer | - | 2/16 | 5.73, 4/16, 2/16 |
| scaling | numpy | 2.0 s | rdpo_cold (time-normalised) | - | 2/16 | 13.93, 3/16, 2/16 |
| scaling | numpy | 2.0 s | rdpo_amortised (time-normalised) | - | 6/16 | 1.45, 11/16, 6/16 |
| scaling | numpy | 2.0 s | rdpo_transfer (time-normalised) | - | 2/16 | 5.18, 3/16, 2/16 |
| pools | numpy | auto | rdpo_cold | - | 2/9 | 3.95, 1/7, 0/7 |
| pools | numpy | auto | rdpo_amortised | - | 4/9 | 1.35, 4/7, 2/7 |
| pools | numpy | auto | rdpo_cold (time-normalised) | - | 2/9 | 3.40, 1/7, 0/7 |
| pools | numpy | auto | rdpo_amortised (time-normalised) | - | 3/9 | 1.62, 4/7, 1/7 |
<!-- END:m1 -->

### Benchmark suite, relative RMSE at equal time (numpy backend; best per row in bold)

<!-- BEGIN:benchmark_numpy -->
| cell | budget s | mc | sobol | stratified | importance | twist | smc | rdpo_cold | rdpo_amortised |
|---|---|---|---|---|---|---|---|---|---|
| adb-base|expected_loss | 0.0477 | 0.00232 | **0.000122** | 0.000899 | 0.00209 | - | 0.0029 | 0.00277 | 0.0011 |
| adb-base|joint_attachment | 0.0351 | 0.00578 | **0.000774** | 0.00386 | 0.00668 | - | 0.00942 | 0.00344 | 0.00172 |
| adb-base|exceedance | 0.0518 | 0.0093 | 0.00172 | 0.005 | 0.00708 | 0.00364 | 0.00655 | 0.00236 | **0.000623** |
| adb-base|stop_loss | 0.0518 | 0.0167 | 0.0022 | 0.00725 | 0.00841 | 0.00278 | 0.00304 | 0.00228 | **0.000639** |
| adb-base|joint_exhaustion | 0.0564 | 0.185 | 0.191 | 0.122 | 0.0528 | - | 0.0257 | 0.00621 | **0.00104** |
| adb-independent|expected_loss | 0.0467 | 0.00185 | **7.81e-05** | 0.001 | 0.00216 | - | 0.00248 | 0.0018 | 0.000503 |
| adb-independent|joint_attachment | 0.0449 | 0.00677 | 0.00156 | 0.00446 | 0.0051 | - | 0.011 | 0.00331 | **0.00034** |
| adb-independent|exceedance | 0.0431 | 0.0139 | 0.00269 | 0.00651 | 0.00579 | 0.00342 | 0.00495 | 0.00353 | **0.000474** |
| adb-independent|stop_loss | 0.0441 | 0.0189 | 0.00403 | 0.00852 | 0.00746 | 0.00238 | 0.00288 | 0.00312 | **0.000426** |
| adb-independent|joint_exhaustion | 0.0455 | 0.798 | 0.689 | 0.395 | 0.126 | - | 0.0586 | 0.00245 | **0.00102** |
| adb-common-shock|expected_loss | 0.0479 | 0.00232 | **0.000121** | 0.000892 | 0.00155 | - | 0.00359 | 0.00252 | 0.000777 |
| adb-common-shock|joint_attachment | 0.0367 | 0.00622 | **0.00123** | 0.00247 | 0.00663 | - | 0.00814 | 0.00311 | 0.00145 |
| adb-common-shock|exceedance | 0.0506 | 0.00786 | 0.00138 | 0.00522 | 0.00578 | 0.00239 | 0.00561 | 0.00233 | **0.000517** |
| adb-common-shock|stop_loss | 0.0487 | 0.00996 | 0.00189 | 0.00489 | 0.00678 | 0.00215 | 0.00308 | 0.00188 | **0.000539** |
| adb-common-shock|joint_exhaustion | 0.0534 | 0.144 | 0.132 | 0.0641 | 0.0342 | - | 0.035 | 0.0179 | **0.00152** |
| adb-rain-stress|expected_loss | 0.045 | 0.0031 | **0.000137** | 0.00128 | 0.00169 | - | 0.00364 | 0.00263 | 0.000842 |
| adb-rain-stress|joint_attachment | 0.0402 | 0.00396 | **0.000791** | 0.00261 | 0.00593 | - | 0.00651 | 0.00362 | 0.00149 |
| adb-rain-stress|exceedance | 0.0525 | 0.0119 | 0.00246 | 0.00556 | 0.00518 | 0.00257 | 0.00491 | 0.00187 | **0.000692** |
| adb-rain-stress|stop_loss | 0.0532 | 0.013 | 0.00265 | 0.00665 | 0.00567 | 0.00208 | 0.00364 | 0.00242 | **0.000819** |
| adb-rain-stress|joint_exhaustion | 0.0592 | 0.116 | 0.119 | 0.101 | 0.044 | - | 0.0201 | 0.00579 | **0.00131** |
| adb-rain-cover|expected_loss | 0.045 | 0.00208 | **0.000144** | 0.000819 | 0.00214 | - | 0.0037 | 0.00338 | 0.00172 |
| adb-rain-cover|joint_attachment | 0.0362 | 0.00532 | **0.00102** | 0.0029 | 0.0052 | - | 0.0081 | 0.00363 | 0.00186 |
| adb-rain-cover|exceedance | 0.0545 | 0.0163 | 0.00396 | 0.00556 | 0.00741 | 0.0028 | 0.00462 | 0.00297 | **0.000948** |
| adb-rain-cover|stop_loss | 0.0554 | 0.0147 | 0.00282 | 0.00638 | 0.00741 | 0.00196 | 0.00345 | 0.00227 | **0.000595** |
| adb-rain-cover|joint_exhaustion | 0.0579 | 0.183 | 0.181 | 0.119 | 0.056 | - | 0.0172 | 0.00273 | **0.000935** |
<!-- END:benchmark_numpy -->

### Benchmark suite on the jax backend (CPU)

<!-- BEGIN:benchmark_jax -->
| cell | budget s | mc | sobol | stratified | importance | twist | twist_dev | smc | rdpo_cold | rdpo_amortised |
|---|---|---|---|---|---|---|---|---|---|---|
| adb-base|expected_loss | 0.0621 | 0.00222 | **7.44e-05** | 0.000816 | 0.00178 | - | - | 0.0029 | 0.00349 | 0.00582 |
| adb-base|joint_attachment | 0.0664 | 0.00423 | **0.000663** | 0.00229 | 0.0056 | - | - | 0.00826 | 0.00476 | 0.00492 |
| adb-base|exceedance | 0.0747 | 0.00715 | 0.00176 | 0.00507 | 0.00513 | 0.00283 | 0.0035 | 0.00477 | 0.00284 | **0.00165** |
| adb-base|stop_loss | 0.0852 | 0.00798 | 0.00173 | 0.00413 | 0.00448 | **0.00169** | 0.0017 | 0.00313 | 0.00362 | 0.0037 |
| adb-base|joint_exhaustion | 0.0811 | 0.204 | 0.14 | 0.101 | 0.0575 | - | - | **0.0237** | 0.0306 | 0.0488 |
| adb-independent|expected_loss | 0.0599 | 0.00198 | **8.36e-05** | 0.000676 | 0.00176 | - | - | 0.0025 | 0.00235 | 0.00104 |
| adb-independent|joint_attachment | 0.0543 | 0.00594 | **0.00118** | 0.00374 | 0.00535 | - | - | 0.00784 | 0.00549 | 0.00142 |
| adb-independent|exceedance | 0.0603 | 0.0127 | 0.00281 | 0.00619 | 0.0048 | 0.00326 | 0.00299 | 0.0059 | 0.0049 | **0.00116** |
| adb-independent|stop_loss | 0.0571 | 0.0183 | 0.00407 | 0.0112 | 0.00749 | 0.00214 | 0.00271 | 0.0026 | 0.00264 | **0.00145** |
| adb-independent|joint_exhaustion | 0.0658 | 0.612 | 0.578 | 0.215 | 0.135 | - | - | 0.0327 | **0.00244** | 0.00261 |
| adb-common-shock|expected_loss | 0.0545 | 0.00201 | **8e-05** | 0.000757 | 0.00152 | - | - | 0.00292 | 0.00308 | 0.00289 |
| adb-common-shock|joint_attachment | 0.0447 | 0.00538 | **0.00112** | 0.0022 | 0.00581 | - | - | 0.00743 | 0.00434 | 0.00425 |
| adb-common-shock|exceedance | 0.0623 | 0.00764 | **0.00149** | 0.00431 | 0.00544 | 0.00255 | 0.00379 | 0.00491 | 0.003 | 0.0021 |
| adb-common-shock|stop_loss | 0.0578 | 0.00917 | 0.00132 | 0.00599 | 0.00616 | 0.00213 | 0.00233 | 0.00313 | 0.00268 | **0.00119** |
| adb-common-shock|joint_exhaustion | 0.0704 | 0.153 | 0.115 | 0.0724 | 0.0334 | - | - | 0.0247 | 0.0183 | **0.00174** |
| adb-rain-stress|expected_loss | 0.051 | 0.00218 | **9.84e-05** | 0.00107 | 0.0016 | - | - | 0.00294 | 0.00366 | 0.00149 |
| adb-rain-stress|joint_attachment | 0.0639 | 0.00388 | **0.000693** | 0.00243 | 0.00543 | - | - | 0.00587 | 0.00357 | 0.00195 |
| adb-rain-stress|exceedance | 0.0673 | 0.0102 | 0.0018 | 0.00472 | 0.00536 | 0.00316 | 0.00316 | 0.00424 | 0.00352 | **0.00121** |
| adb-rain-stress|stop_loss | 0.0747 | 0.012 | 0.00169 | 0.0059 | 0.00461 | 0.00156 | 0.00239 | 0.00358 | 0.00333 | **0.000817** |
| adb-rain-stress|joint_exhaustion | 0.0771 | 0.118 | 0.0994 | 0.0825 | 0.0376 | - | - | 0.0154 | 0.00981 | **0.00231** |
| adb-rain-cover|expected_loss | 0.0587 | 0.00174 | **0.000101** | 0.000741 | 0.00163 | - | - | 0.00303 | 0.00355 | 0.00126 |
| adb-rain-cover|joint_attachment | 0.0541 | 0.00509 | **0.000638** | 0.00254 | 0.00398 | - | - | 0.00492 | 0.00506 | 0.00172 |
| adb-rain-cover|exceedance | 0.0632 | 0.0124 | 0.00379 | 0.00618 | 0.00617 | 0.00257 | 0.00197 | 0.00335 | 0.00388 | **0.000948** |
| adb-rain-cover|stop_loss | 0.0721 | 0.0123 | 0.00275 | 0.00758 | 0.00676 | 0.00202 | 0.00235 | 0.00311 | 0.0034 | **0.000697** |
| adb-rain-cover|joint_exhaustion | 0.0802 | 0.167 | 0.155 | 0.0857 | 0.0498 | - | - | 0.0143 | 0.00359 | **0.00173** |
<!-- END:benchmark_jax -->

### Dense threshold cells (budget 2 s)

<!-- BEGIN:dense_numpy -->
| cell | budget s | twist | rdpo_cold | rdpo_transfer | rdpo_amortised |
|---|---|---|---|---|---|
| band228-exceedance | 2 | **0.0174** | 13.2 | 1 | 1 |
| band228-stop_loss | 2 | **0.0211** | 0.99 | 1 | 1 |
| band320-exceedance | 2 | **0.00992** | 1.97 | 0.858 | 0.195 |
| band320-stop_loss | 2 | **0.0134** | 3.06 | 0.8 | 0.0559 |
| band412-exceedance | 2 | **0.00377** | 0.121 | 0.048 | 0.012 |
| band412-stop_loss | 2 | **0.00419** | 0.162 | 0.0615 | 0.0135 |
| band420-exceedance | 2 | **0.00808** | 4.73 | 0.981 | 1 |
| band420-stop_loss | 2 | **0.0125** | 0.82 | 1 | 1.43 |
| ladder-xdiag28-exceedance | 2 | **0.0162** | 0.991 | 1 | 1 |
| ladder-xdiag28-stop_loss | 2 | **0.0169** | 0.997 | 1 | 1 |
<!-- END:dense_numpy -->

### Scaling threshold cells (budget 2 s)

<!-- BEGIN:scaling_numpy -->
| cell | budget s | twist | rdpo_cold | rdpo_transfer | rdpo_amortised |
|---|---|---|---|---|---|
| ring2-exceedance | 2 | 0.000624 | **9.67e-05** | 0.00015 | 0.000106 |
| ring2-stop_loss | 2 | 0.00036 | 0.000133 | **9.44e-05** | 9.72e-05 |
| ring8-exceedance | 2 | **0.00136** | 0.00837 | 0.00565 | 0.00193 |
| ring8-stop_loss | 2 | **0.000712** | 0.00621 | 0.00646 | 0.00232 |
| ring16-exceedance | 2 | **0.00597** | 0.374 | 0.0216 | 0.007 |
| ring16-stop_loss | 2 | **0.00572** | 0.398 | 0.0112 | 0.00785 |
| ring20-exceedance | 2 | **0.00617** | 0.914 | 0.11 | 0.0128 |
| ring20-stop_loss | 2 | **0.00562** | 0.769 | 0.036 | 0.00814 |
| ring28-exceedance | 2 | **0.0188** | 0.922 | 1 | 1 |
| ring28-stop_loss | 2 | **0.0178** | 0.89 | 1 | 1 |
| complete4-exceedance | 2 | 0.00164 | 0.00158 | 0.00192 | **0.000925** |
| complete4-stop_loss | 2 | 0.000748 | 0.00245 | 0.00244 | **0.000591** |
| complete6-exceedance | 2 | 0.0021 | 0.0297 | 0.0106 | **0.00151** |
| complete6-stop_loss | 2 | **0.00163** | 0.0228 | 0.0144 | 0.00236 |
| complete7-exceedance | 2 | 0.00243 | 0.0487 | 0.018 | **0.00129** |
| complete7-stop_loss | 2 | **0.00234** | 0.0339 | 0.0198 | 0.00564 |
<!-- END:scaling_numpy -->

### Data-calibrated pools (auto budget)

<!-- BEGIN:pools_numpy -->
| cell | budget s | mc | twist | rdpo_cold | rdpo_amortised |
|---|---|---|---|---|---|
| carec|exceedance|240 | 4.76 | 0.0103 | **0.000952** | 0.00295 | 0.00295 |
| carec|exceedance|500 | 18 | 1 | 0.00387 | 0.00813 | **0.00344** |
| carec|stop_loss|240 | 4.41 | 0.019 | **0.000686** | 0.00663 | 0.002 |
| carec|stop_loss|500 | 14.3 | 1 | 0.00452 | 0.00509 | **0.00188** |
| carec|joint_exhaustion|None | 0.337 | 0.412 | - | 0.00357 | **0.00294** |
| asia_pacific|exceedance|450 | 14.4 | 0.013 | **0.000592** | 0.00304 | 0.0016 |
| asia_pacific|exceedance|850 | 38.6 | 1 | **0.00124** | 0.00717 | 0.00168 |
| asia_pacific|stop_loss|850 | 24.6 | 1 | **0.00167** | 0.00658 | 0.00209 |
| asia_pacific|joint_exhaustion|None | 0.474 | 1.11 | - | 0.00558 | **0.00272** |
<!-- END:pools_numpy -->

### Speed of the backends (one thread, CPU time)

<!-- BEGIN:throughput -->
| problem | K | rollout paths/s numpy-fast | numpy (grouped) | jax (CPU) | cold fit s (16384 paths) numpy-fast | numpy | jax |
|---|---|---|---|---|---|---|---|
| adb-base joint_exhaustion | 6 | 4.03e+05 | 2.88e+06 | 1.24e+06 | 0.0749 | 0.0516 | 0.0682 |
| adb-base exceedance | 6 | 4.63e+05 | 2.86e+06 | 1.19e+06 | 0.0695 | 0.0482 | 0.0632 |
| ring8 stop_loss | 32 | 6.09e+04 | 2.32e+05 | 2.1e+05 | 1.31 | 1.31 | 1.31 |
| complete7 exceedance | 56 | 1.45e+04 | 7.82e+04 | 7.79e+04 | 9 | 7.2 | 6.12 |
| ring28 exceedance | 112 | 1.53e+04 | 3.97e+04 | 3.6e+04 | 11.1 | 10.1 | 14.6 |
<!-- END:throughput -->

### Per query at equal paths, and what a query costs (cold / warm / amortised)

<!-- BEGIN:per_query_numpy -->
| variant | wins vs brief's four (equal paths) | median (best baseline RMSE / RDPO RMSE) |
|---|---|---|
| rdpo_cold | 21/25 | 5.55 |
| rdpo_amortised | 24/25 | 12.35 |

Median seconds per query over the 25 cells (CPU time, numpy): cold (train + estimate) 0.0483 s, warm (cached policy) 0.0148 s, training once 0.0486 s; amortised over Q = 1: 0.063 s, 10: 0.0193 s, 100: 0.0153 s.
<!-- END:per_query_numpy -->

## How to read it

Each row is one cell: a scenario and a target of the two-country bond. Every method gets the same CPU time S, the time
RDPO needs to train and estimate at 16,384 paths in that cell, and the table gives its relative RMSE against the exact value
over the replications; bold is the smallest. `rdpo_cold` pays for its training inside S. `rdpo_amortised` reuses a policy
from the cache, which is what a repeated query on the same portfolio costs (the per-query table, when filled, prices cold,
warm and amortised queries separately). `smc` and `twist` are extra baselines: they are reported, but the milestone counts
only cells where `rdpo_cold` beats the best of the brief's four methods (`mc`, `sobol`, `stratified`, `importance`).

The counts, the comparison with exponential twisting and the before/after figures are computed from these files in
[`REPORT.md`](REPORT.md) (generated by `python -m src.viz.export_phase2_data`), so they are not repeated here.

* **Where RDPO wins.** Joint exhaustion, the rarest target, in every scenario, most stop-loss cells and some exceedance cells. These
  are the cells where most plain or quasi-random paths never reach the event.
* **Where it loses.** Expected loss and joint attachment. These are common events: Sobol and stratified sampling are already
  accurate at the same time, and RDPO's training takes a large share of S. RDPO is not the tool for them, and the solver
  does not need it there (the exact solver answers them).
* **The Phase 2 refit rule.** The first numpy table, kept in `results/phase2/archive/bench_benchmark_numpy_pre_ce_ess.json`
  (raw records in `results/raw/phase2_pre_ce_ess/`), showed rare large errors on joint exhaustion: a fit dominated by a
  few heavy paths misses part of the event. RDPO now keeps refitting at the target level until the weights of a batch have an
  effective sample size of at least a quarter of the batch (`ce_ess = 0.25`, the default in
  `jointtail/backends/numpy_backend.default_cfg`; `0` restores the Phase 1 rule). Every joint-exhaustion error fell; the
  amortised count is slightly lower than before, and both versions are reported.
* **The jax table** was run before the refit rule, on CPU, and is kept as a record of the backend's agreement; it is not
  used for the milestone. No GPU run has been made yet (see below).
* **Per query at equal paths** is the Phase 1 protocol (every method gets the same number of paths, training
  included): there RDPO wins most cells, and a cached policy nearly all. The distance between that table and the
  equal-time one is the cost of training and of RDPO's slower paths; the per-query line prices a query cold, warm
  and amortised over many queries on the same portfolio.
* **Speed of the backends.** The grouped numpy engine is the fastest CPU rollout on every problem; the jax backend on a
  CPU is slower than it, so its value depends on an accelerator, which has not been run (see below). Cold fits on the
  larger pools take several times the 2 s budget of the dense and scaling suites, which is why RDPO trained in budget
  cannot keep up there.

### Pool-size scaling

Not part of the M1 criterion, but the same story by pool size: RDPO trained in budget is the best method only on the
smallest pools and falls further behind twisting as the ring grows, failing outright on the largest one; a reused
(amortised) policy stays within 2x of twisting in most cells, but it fails on the largest ring too (the policy it
reuses comes from the same training). The counts are in `REPORT.md`.

### Data-calibrated pools

Also outside the M1 criterion. On the CAREC and Asia-Pacific pools RDPO trained in budget wins the joint-exhaustion
cells, where twisting does not apply and plain Monte Carlo is far off, and loses the exceedance and stop-loss cells to
twisting; a reused policy is close to twisting there and wins some of them.

### Dense cells

The dense suite fails the second half of M1 (within 2x of twisting on the dense threshold cells): at 2 s per cell
exponential twisting is the most accurate method in every cell, and RDPO trained in budget is often off by its whole
value. `tools/dense_diagnosis.py` (output `results/phase2/dense_diagnosis.json`, table in `REPORT.md`) reruns two of
the cells with four seeds, at the paths RDPO could afford in the equal-time run and at the suite's anchor, and checks
each final policy on a fresh rollout.

* **The trained policy overshoots.** The final policy lands on the event on a sizeable share of its paths, yet the
  estimate it gives is far below the exact value: it has moved past the region that carries the probability, and the
  likelihood ratios of its hits are tiny. Its 95% range then misses the exact value. The refit rule does not cure this
  (the same failure appears with it switched off), and it lengthens training when the batches stay degenerate.
* **Where training works, it does not fit in the budget.** On the less rare cell, RDPO trained at the anchor is far
  more accurate per path than twisting, but that training takes many times the 2 s budget; at the paths that fit in
  2 s it is biased low.
* **Short budgets add a further problem.** At the few thousand paths that fit in 2 s, training also stops before its
  level check passes. Estimating with the warm start in that case (`fallback_unreached`, off by default) brings the
  error back to that of twisting with the same number of paths, which is still far behind twisting with the paths it
  runs in the same time.

Phase 1 pointed the same way on these graphs: RDPO ahead of twisting per path at much larger budgets
(`results/dense_exact.json`), behind it at equal CPU time (`results/equal_time.json`). What this changes for the
product: the jointtail router already
sends large dense pools to the exact junction solver or to twisting rather than to RDPO (`docs/phase2/JOINTTAIL.md`);
RDPO is the tool for the bond-scale joint targets, where it wins.

### Two training changes, before and after

Two changes aimed at the two failure modes above, both off by default (`RDPOConfig.fallback_unreached`,
`RDPOConfig.overshoot` in `src/rdpo/train.py`):

* **Warm-start fallback.** If training never reaches the target level, estimate with the warm start (the exponential
  twist RDPO begins from) instead of the policy fitted to a lower level.
* **Overshoot check.** Every training batch's mean of `w f` is an unbiased estimate from the policy that drew it. When
  a batch with at least 10 paths in the event falls below 1/100 of the largest batch mean so far, training stops and
  the policy that drew the largest is used, with fresh paths only (training batches are not recycled then). The
  threshold was set from the band228 trajectory in the diagnosis (within one fit the batch estimates fall from
  0.1-0.8 of the exact value to about 1e-9) before any suite was rerun, and was not changed afterwards.

`python -m bench variant --suite benchmark|dense|scaling|pools|per_query|throughput --variant fallback|overshoot|both`
reruns the RDPO columns of a suite with the change on, at the published budgets and seeds, and reuses the published
replications of the classical methods (protocol in `bench/variants.py`; output `results/phase2/variants/`). A fit the
change does not touch reproduces the published estimates exactly, so every difference below comes from the change.
Equal time is checked rather than assumed: the changed and the published configuration are timed back to back, and a
changed policy that is slower per path has its budget cut to the published time (marked \*).

<!-- BEGIN:variants_text -->
* **Warm-start fallback** (benchmark, dense, scaling, pools done): the fallback was used in 59 of 862 fits trained in budget. Relative RMSE lower / higher than published: cold 9 / 0; amortised 0 / 0; transfer 0 / 0 cells. Dense, ratio to twisting's RMSE (median, within 2x): cold 63.3 to 18.8, 0 to 0 of 10; amortised 52.5 to 52.5, 0 to 0 of 10; transfer 59.5 to 59.5, 0 to 0 of 10. Benchmark, wins against the brief's four: cold 11 to 11 of 25; amortised 16 to 16 of 25.
* **Overshoot check** (benchmark, dense, scaling, pools done): the check fired in 5 of 862 fits trained in budget. Relative RMSE lower / higher than published: cold 4 / 0; amortised 6 / 2; transfer 7 / 0 cells. Dense, ratio to twisting's RMSE (median, within 2x): cold 63.3 to 63.3, 0 to 0 of 10; amortised 52.5 to 12.0, 0 to 0 of 10; transfer 59.5 to 35.5, 0 to 0 of 10. Benchmark, wins against the brief's four: cold 11 to 11 of 25; amortised 16 to 16 of 25. More than 1.5x worse: ladder-xdiag28-stop_loss (amortised, 1 to 2.9).
* **Both changes** (benchmark, dense, scaling, pools done): the check fired in 5 and the fallback was used in 59 of 862 fits trained in budget. Relative RMSE lower / higher than published: cold 12 / 0; amortised 7 / 1; transfer 7 / 0 cells. Dense, ratio to twisting's RMSE (median, within 2x): cold 63.3 to 18.8, 0 to 0 of 10; amortised 52.5 to 11.9, 0 to 0 of 10; transfer 59.5 to 31.8, 0 to 0 of 10. Benchmark, wins against the brief's four: cold 11 to 11 of 25; amortised 16 to 16 of 25. More than 1.5x worse: ladder-xdiag28-stop_loss (amortised, 1 to 3.05).
<!-- END:variants_text -->

How to read it:

* **The fallback acts only where training fails to reach the level** (almost only on the dense cells at 2 s), and
  there it never made a cell worse: the warm start is a policy RDPO already had, estimated without bias. It narrows
  the dense gap to twisting several-fold but closes it in no cell.
* **The overshoot check needs more training batches than 2 s allows**, so it rarely fires in a fit trained in budget.
  It fires in the longer training of the reused and transferred policies and of the largest rings, where it shortens
  training and mostly improves the estimate (on the largest ring it brings the reused policy within 2x of twisting).
  The policy it falls back to can have a heavier tail and cost more per path, which is how it made the reused
  policy worse on the ladder cells; it needs a guard on that before it can be a default.
* **Neither change touches the benchmark, the regional pools or the equal-path comparison**: there training reaches
  the level and its batch estimates do not collapse, so the fits are the published ones exactly.
* **What remains on dense graphs is cost per path.** With the fallback RDPO is more accurate per path than twisting
  on band228 (diagnosis table in `REPORT.md`), but twisting runs hundreds of times as many paths in the same CPU time.

Dense cells, RDPO trained in budget (relative RMSE; twisting for reference):

<!-- BEGIN:variants_dense_cold -->
| cell | twisting | before | warm-start fallback | overshoot check | both |
|---|---|---|---|---|---|
| band228-exceedance | 0.0174 | 13.2 | 0.134 | 13.2 | 0.134 |
| band228-stop_loss | 0.0211 | 0.99 | 0.161 | 0.99 | 0.161 |
| band320-exceedance | 0.00992 | 1.97 | 0.554 | 1.97 | 0.554 |
| band320-stop_loss | 0.0134 | 3.06 | 0.25 | 3.06 | 0.25 |
| band412-exceedance | 0.00377 | 0.121 | 0.121 | 0.121 | 0.121 |
| band412-stop_loss | 0.00419 | 0.162 | 0.162 | 0.162 | 0.162 |
| band420-exceedance | 0.00808 | 4.73 | 0.109 | 4.73 | 0.109 |
| band420-stop_loss | 0.0125 | 0.82 | 0.356 | 0.82 | 0.356 |
| ladder-xdiag28-exceedance | 0.0162 | 0.991 | 0.156 | 0.991 | 0.156 |
| ladder-xdiag28-stop_loss | 0.0169 | 0.997 | 0.322 | 0.997 | 0.322 |

\* budget cut to keep equal time (the changed policy is slower per path).
<!-- END:variants_dense_cold -->

Dense cells, policy reused (trained once at 16,384 paths, not charged):

<!-- BEGIN:variants_dense_amortised -->
| cell | twisting | before | warm-start fallback | overshoot check | both |
|---|---|---|---|---|---|
| band228-exceedance | 0.0174 | 1 | 1 | 0.0768* | 0.0521* |
| band228-stop_loss | 0.0211 | 1 | 1 | 0.087* | 0.067* |
| band320-exceedance | 0.00992 | 0.195 | 0.195 | 0.195 | 0.195 |
| band320-stop_loss | 0.0134 | 0.0559 | 0.0559 | 0.0559 | 0.0559 |
| band412-exceedance | 0.00377 | 0.012 | 0.012 | 0.012 | 0.012 |
| band412-stop_loss | 0.00419 | 0.0135 | 0.0135 | 0.0135 | 0.0135 |
| band420-exceedance | 0.00808 | 1 | 1 | 0.795* | 0.809* |
| band420-stop_loss | 0.0125 | 1.43 | 1.43 | 0.284 | 0.284 |
| ladder-xdiag28-exceedance | 0.0162 | 1 | 1 | 1.17* | 0.474* |
| ladder-xdiag28-stop_loss | 0.0169 | 1 | 1 | 2.9* | 3.05* |

\* budget cut to keep equal time (the changed policy is slower per path).
<!-- END:variants_dense_amortised -->

Pool-size scaling, RDPO trained in budget:

<!-- BEGIN:variants_scaling_cold -->
| cell | twisting | before | warm-start fallback | overshoot check | both |
|---|---|---|---|---|---|
| ring2-exceedance | 0.000624 | 9.67e-05 | 9.67e-05 | 9.67e-05 | 9.67e-05 |
| ring2-stop_loss | 0.00036 | 0.000133 | 0.000133 | 0.000133 | 0.000133 |
| ring8-exceedance | 0.00136 | 0.00837 | 0.00837 | 0.00837 | 0.00837 |
| ring8-stop_loss | 0.000712 | 0.00621 | 0.00621 | 0.00621 | 0.00621 |
| ring16-exceedance | 0.00597 | 0.374 | 0.374 | 0.374 | 0.374 |
| ring16-stop_loss | 0.00572 | 0.398 | 0.398 | 0.235 | 0.235 |
| ring20-exceedance | 0.00617 | 0.914 | 0.914 | 0.914 | 0.914 |
| ring20-stop_loss | 0.00562 | 0.769 | 0.769 | 0.686 | 0.686 |
| ring28-exceedance | 0.0188 | 0.922 | 0.922 | 0.89 | 0.89 |
| ring28-stop_loss | 0.0178 | 0.89 | 0.816 | 0.75 | 0.662 |
| complete4-exceedance | 0.00164 | 0.00158 | 0.00158 | 0.00158 | 0.00158 |
| complete4-stop_loss | 0.000748 | 0.00245 | 0.00245 | 0.00245 | 0.00245 |
| complete6-exceedance | 0.0021 | 0.0297 | 0.0297 | 0.0297 | 0.0297 |
| complete6-stop_loss | 0.00163 | 0.0228 | 0.0228 | 0.0228 | 0.0228 |
| complete7-exceedance | 0.00243 | 0.0487 | 0.0487 | 0.0487 | 0.0487 |
| complete7-stop_loss | 0.00234 | 0.0339 | 0.0339 | 0.0339 | 0.0339 |

\* budget cut to keep equal time (the changed policy is slower per path).
<!-- END:variants_scaling_cold -->

Data-calibrated pools, RDPO trained in budget:

<!-- BEGIN:variants_pools_cold -->
| cell | twisting | before | warm-start fallback | overshoot check | both |
|---|---|---|---|---|---|
| carec|exceedance|240 | 0.000952 | 0.00295 | 0.00295 | 0.00295 | 0.00295 |
| carec|exceedance|500 | 0.00387 | 0.00813 | 0.00813 | 0.00813 | 0.00813 |
| carec|stop_loss|240 | 0.000686 | 0.00663 | 0.00663 | 0.00663 | 0.00663 |
| carec|stop_loss|500 | 0.00452 | 0.00509 | 0.00509 | 0.00509 | 0.00509 |
| carec|joint_exhaustion|None | - | 0.00357 | 0.00357 | 0.00357 | 0.00357 |
| asia_pacific|exceedance|450 | 0.000592 | 0.00304 | 0.00304 | 0.00304 | 0.00304 |
| asia_pacific|exceedance|850 | 0.00124 | 0.00717 | 0.00717 | 0.00717 | 0.00717 |
| asia_pacific|stop_loss|850 | 0.00167 | 0.00658 | 0.00658 | 0.00658 | 0.00658 |
| asia_pacific|joint_exhaustion|None | - | 0.00558 | 0.00558 | 0.00558 | 0.00558 |

\* budget cut to keep equal time (the changed policy is slower per path).
<!-- END:variants_pools_cold -->

## Running on the sandbox GPU (Phase 2 credits)

Nothing in the code is CPU specific; `get_backend("auto")` selects jax when an accelerator is visible. Exact commands:

```bash
git clone <repo> && cd adb-quantum-challenge
pip install -r requirements.txt -r requirements-phase2.txt
pip install -U "jax[cuda12]"            # CUDA wheel; use the TPU / other wheel the sandbox provides
python -c "import jax; print(jax.devices())"          # must list a GPU device
python -m pytest -q tests/phase2/test_backends.py     # agreement with numpy on the device (float64)

# 1. speed of the kernels (writes results/phase2/bench_throughput.json)
python -m bench throughput

# 2. the equal wall-clock tables on the device: wall clock, ONE worker (the device is shared), jax backend
for s in benchmark dense scaling pools; do
  python -m bench equal_time --suite $s --backend jax --clock wall --workers 1
done
python -m bench per_query --backend jax

# 3. same numbers for the numpy backend on the host of that machine, for the CPU-vs-GPU table
for s in benchmark dense scaling pools; do python -m bench equal_time --suite $s --backend numpy --clock wall --workers 2; done
python -m bench.table docs/phase2/BENCH.md
```

Notes for the run. (i) Baselines (`mc`, `sobol`, `stratified`, `importance`, `smc`, `twist`) always run on the host CPU; `twist_dev`
is the same twisting on the device, the fair same-hardware comparison for RDPO-on-GPU; report both. (ii) `--clock wall` is
required on a GPU (process time does not see device time); the harness converts every result to host arrays, which synchronises
the device. (iii) float64 is used throughout (rare-event weights); if the device has slow fp64, report the fp64 throughput as it is rather than switching to float32. (iv) Training objectives run on the device on accelerators; if their per-evaluation
latency dominates (many tiny kernel launches), `JOINTTAIL_JAX_OBJECTIVE=numpy` keeps the objectives on the host while rollouts
stay on the device. (v) `XLA_PYTHON_CLIENT_PREALLOCATE=false` avoids grabbing the whole device; the rollout chunk
(`JaxPolicy.chunk`, 2^17 paths) bounds memory at about `chunk x 25 x 8` bytes per live array. (vi) The first call of each shape
compiles (seconds); `first_call_s` reports it and the persistent cache removes it for later runs.

What to expect (not yet measured, an estimate to be replaced by the table): the rollout is memory-bound elementwise work on
`N x V` arrays per source, so the device advantage grows with N (use `--budgets 5,20` with long budgets, and pools / dense
suites, rather than the 0.06 s benchmark budget where launch latency dominates); training is latency-bound (K sequential
steps per objective evaluation), so cold fits gain less than the rollouts. The amortised variant is where a GPU helps most:
a cached policy turns a query into one large rollout.
