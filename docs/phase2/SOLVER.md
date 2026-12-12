# Deploying the solver on QCentroid

The solver is built from `solver/` into a flat tree, `build/qcentroid-solver/`, that is copied into the
root of the hosted solver repository (`solver-adb-quantum-challenge-team-05`). The hosted repo starts with
`.gitignore`, `README.md`, `qcentroid.py` (template) and `requirements.txt` (empty). Keep `.gitignore`; our `README.md` replaces theirs, but paste their "entrypoint rules" section at the top of it first.

## What the tree contains
`qcentroid.py` (replaces the template; same typed `run` signature), `schema.py`, `engine/`, `datasets/`,
`Launcher.ipynb`, `requirements.txt` (numpy, scipy), `README.md`, `BUILD_INFO.json` (commit id), and from 0.3.0
`jointtail/` plus the modules of `src/` it imports (for portfolios of more than two countries).
Imports are package-relative with a flat fallback, so they work with the repository root on `sys.path`.

## Steps
1. Open the LaunchPad (JupyterLab) terminal in the solver repository folder.
2. Fetch our code:
   ```
   git remote add github https://github.com/CL0908/adb-quantum-challenge.git
   git fetch github main
   git checkout github/main -- solver tools docs/phase2 results/exact.json src requirements.txt
   ```
   (or clone the GitHub repository into a scratch folder and work from there).
3. Build and self-check (needs numpy, scipy): `python tools/build_solver.py`. It runs every dataset in an
   isolated interpreter and fails above 400 MB peak memory or 60 s.
4. Copy the tree into the repository root, keeping their files we do not replace:
   `cp -r build/qcentroid-solver/* .`  (do not delete `.gitignore`; first save their README's entrypoint-rules section to paste into the new README.md).
   Merge `requirements.txt`: keep any lines already there and make sure `numpy>=1.26` and `scipy>=1.11` are listed (the platform stack is older than our repo: tested with numpy 2.3.3 and scipy 1.16.2).
   Do not commit the scratch `solver/`, `tools/`, `src/` folders; only the copied tree.
5. In the Git panel: stage, commit, push.
6. Platform: Solvers > Repositories > Pull & build (wait for the build to succeed).
7. Jobs > Run job: choose the TEAM-05 solver (`solver-adb-quantum-challenge-team-05`) and a dataset
   (e.g. `adb-base`). The executor is 1/4 vCPU, 512 MB, max 2 minutes; a default job (sampling, RDPO and the
   quantum stage) takes a few seconds and about 130 MB.

Local test in the LaunchPad: open `Launcher.ipynb` and run all cells.

## Reading Raw results
The result is one JSON object. The five `term_*` keys at the top are the exact targets (compare with the
brief's Table 5). `estimates.<target>` holds `exact`, `mc` and `exponential_twisting`, each with `value`,
`ci95`, `rel_error`, `paths` and `seconds` (twisting seconds include its pilot). `decisions` has
`pooled_limit` (payout share for 80/100/120m shared limits), `capital` (95%/99%) and `contingency`
(probability both countries draw in the same term, liquidity-gap quantiles for `facility_usd`, default 40m).
`quantum` is the guarded amplitude-estimation stage (emulated on CPU, see below). `inputs_used` lists every resolved parameter and whether the earthquake terms were embedded defaults or came
from the input. `timing` and `solver` (name, version, commit) close the object. Logs appear in the
dashboard under the `qcentroid-user-log` logger.

Solver parameters: `compare`, `paths`, `seed`, `decisions`, `facility_usd`, `pool_limits_usd`, `reliabilities`,
`validation_seeds` (multi-seed coverage check, off by default), `validation_time_s` (its time cap, 60 s), and the
quantum stage's `quantum` (on), `quantum_eps_rel` (0.01), `quantum_noise_p2` and `quantum_gates_per_A`.
The job wizard has no field for them: put them in the input JSON as a `solver_params` object (Jobs → Run job →
Custom input), e.g. paste `solver/datasets/validate-adb-base.json`.

## Troubleshooting
* `ModuleNotFoundError: engine` or `schema`: the tree was not copied to the repository root, or `engine/`
  has no `__init__.py`.
* `ModuleNotFoundError: scipy`: `requirements.txt` was overwritten without numpy and scipy.
* `ValueError: unknown track`: the dataset `track` is not `adb_drb` (or schema `jointtail-v1`).
* `no earthquake terms for country`: countries other than KGZ and TJK need
  `earthquake_annual_exceedance_probabilities` and `earthquake_conditional_trigger_probabilities` in the input.
* `NotImplementedError` on three or more countries: the `adb_drb` track is two-country; give larger portfolios in the
  `jointtail-v1` schema (`datasets/jointtail-v1-carec10.json`, `datasets/jointtail-v1-asia-pacific28.json`). If it
  says jointtail is missing, the tree was copied without its `jointtail/` and `src/` folders.
* Timeout or memory kill: lower `solver_params.paths` or set `compare` to false.
* Terms: the dataset only names `terms_file`; the brief's values are embedded and reported in
  `inputs_used.terms_source`.


## Updating the deployed solver

From 0.3.0 the tree also carries `jointtail/` and the parts of `src/` it imports, so build it in a scratch clone (not
in the hosted repository, whose root would otherwise mix the full sources with the vendored subset). In the LaunchPad
terminal, inside the hosted repository:

```bash
rm -rf /tmp/adbq && git clone -q --depth 1 https://github.com/CL0908/adb-quantum-challenge.git /tmp/adbq
```

```bash
(cd /tmp/adbq && python tools/build_solver.py)
```

```bash
rm -rf engine jointtail src datasets solver tools build && cp -r /tmp/adbq/build/qcentroid-solver/. .
```

```bash
git add -A && git commit -m "Solver 0.3.0" && git push origin HEAD
```

The build step prints a table of datasets with their time and peak memory and must end without "FAIL". Then
Platform › Solvers › Repositories › **Pull & build**, and run a job with the team-05 solver.

## Platform evidence

`results/phase2/platform/job_10102_validation.json` is the raw output of Platform job 10102 (solver 0.2.5, base case,
`validation_seeds` 20, 1/4 vCPU, Python 3.11.18, numpy 2.3.3, scipy 1.16.2). A local run of
`solver/datasets/validate-adb-base.json` with the same numpy and scipy reproduces every estimate and every field of
its `validation` block exactly.

## Portfolios of more than two countries

Input in the `jointtail-v1` schema with a preset (`carec10`, `asia-pacific28`, the brief's scenarios, synthetic
`ring:12`-style pools) or a `countries` + `edges` list goes to the vendored `jointtail` router: exact answers where
the pair reduction, dense enumeration or junction solver fits, sampling with intervals otherwise. Two guards keep a
job inside the executor: an exact junction solve may use at most 150 MB of working memory and is estimated to take at
most 10 s (`budget.exact_seconds`, up to 60), else that question is sampled and `extra.router_notes` says why; and no
new question starts after 75 s (`skipped` lists any). With BLAS limited to one thread, the 10-country example takes
about a second and the 28-country one about three seconds at about 270 MB peak (build check, desktop core).

## Quantum stage (M3: guarded emulation)

From 0.3.0 every job also runs the quantum estimation stage of Q-RDPO (`solver/engine/quantum.py`, about one second):
the amplitude a tilted product-form state preparation would encode (exact, from all 100^3 paths), iterative amplitude
estimation emulated from the exact output law of each Grover power, a depolarising noise sweep, and the guard that
falls back to RDPO when the quantum interval disagrees. `tools/quantum_stage.py` runs it on the five brief datasets
with the Platform's library versions and writes `results/phase2/quantum_stage.json`. No quantum hardware is used;
the output counts how many applications of A the ideal algorithm needs and how fast each would have to be to break
even with RDPO, and the noise sweep shows where the guard stops trusting the quantum estimate.
