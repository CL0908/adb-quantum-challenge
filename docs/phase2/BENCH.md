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
<!-- END:m1 -->

### Benchmark suite, relative RMSE at equal time (numpy backend; best per row in bold)

<!-- BEGIN:benchmark_numpy -->
<!-- END:benchmark_numpy -->

### Benchmark suite on the jax backend (CPU)

<!-- BEGIN:benchmark_jax -->
<!-- END:benchmark_jax -->

### Dense threshold cells (budget 2 s)

<!-- BEGIN:dense_numpy -->
<!-- END:dense_numpy -->

### Scaling threshold cells (budget 2 s)

<!-- BEGIN:scaling_numpy -->
<!-- END:scaling_numpy -->

### Data-calibrated pools (auto budget)

<!-- BEGIN:pools_numpy -->
<!-- END:pools_numpy -->

### Speed of the backends (one thread, CPU time)

<!-- BEGIN:throughput -->
<!-- END:throughput -->

### Per query at equal paths, and what a query costs (cold / warm / amortised)

<!-- BEGIN:per_query_numpy -->
<!-- END:per_query_numpy -->

## How to read it

READING_PLACEHOLDER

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
