"""Method registry: every method is a callable (size, seed) -> (estimate, ci or None) plus its sizing rule.

size is a number of paths for the path-based baselines and the product-form samplers (twist), and the total path
budget B (training included) for the RDPO variants.

Everything an estimator needs to run is built *inside* the timed call (problem construction excluded, as in the
Phase 1 audit: source laws are given to all methods): the twist optimisation, policy tables and training are charged.
"""
import numpy as np

BRIEF4 = ["mc", "sobol", "stratified", "importance"]


def method_names(suite, cell, backend_name):
    ms = []
    if suite == "benchmark":
        ms += BRIEF4 + ["smc"]
    elif suite == "pools":
        ms += ["mc"] if not cell.threshold else ["mc"]
    if cell.threshold:
        ms += ["twist"]
        if backend_name.startswith("jax"):
            ms += ["twist_dev"]
    ms += ["rdpo_cold", "rdpo_amortised"]
    if cell.neighbour:
        ms += ["rdpo_transfer"]
    return ms


def kind_of(method):
    return "rdpo" if method.startswith("rdpo") else "paths"


class Runner:
    def __init__(self, fn, kind):
        self.fn, self.kind = fn, kind

    def __call__(self, size, seed):
        return self.fn(int(size), int(seed))


def make_runner(method, cell, be, be_np, theta=None):
    """be: the backend under test; be_np: the numpy backend (baselines on the host); theta: policy for the
    amortised / transfer variants."""
    P = cell.problem()
    suite = cell.suite
    if method in ("mc", "sobol", "stratified", "importance", "smc") and suite == "benchmark":
        from src.rdpo import experiments_equal_time as eq
        fn = eq.adb_fn(method, cell.scenario, cell.target)
        return Runner(lambda N, seed: (float(fn(N, np.random.default_rng(seed))), None), "paths")
    if method == "mc" and suite == "pools":
        from src.rdpo import experiments_equal_time as eq
        case = cell.scenario
        t, thr = cell.id.split("|")[1], cell.id.split("|")[2]
        thr = None if thr == "None" else int(thr)
        fn = eq.pool_fn("mc", case, t, thr)
        return Runner(lambda N, seed: (float(fn(N, np.random.default_rng(seed))), None), "paths")
    if method in ("twist", "twist_dev"):
        b = be_np if method == "twist" else be

        def run(N, seed, b=b):
            e = b.product(P).estimate(N, seed=seed)
            return float(e.mean[0]), (float(e.mean[0] - 1.96 * e.se[0]), float(e.mean[0] + 1.96 * e.se[0]))
        return Runner(run, "paths")
    if method == "rdpo_cold":
        def run(B, seed):
            r = be.fit(P, B, seed=seed)
            return float(r["estimate"]), tuple(r["ci"])
        return Runner(run, "rdpo")
    if method == "rdpo_amortised":
        assert theta is not None
        handle = be.policy(P, theta=np.asarray(theta))       # the cache keeps the built policy (tables), not just theta

        def run(B, seed):
            r = be.estimate_with(P, theta, B, seed=seed, policy=handle)
            return float(r["estimate"]), tuple(r["ci"])
        return Runner(run, "rdpo")
    if method == "rdpo_transfer":
        assert theta is not None
        def run(B, seed):
            r = be.fit(P, B, seed=seed, theta0=theta)
            return float(r["estimate"]), tuple(r["ci"])
        return Runner(run, "rdpo")
    raise KeyError(method)


def train_policy(cell, be, seed=987654, paths=None, neighbour=False):
    """Train a policy once (cold, everything the backend does) and return (theta, train_cpu_seconds, wall_seconds).
    neighbour=True trains on the neighbouring scenario (dependence x 1.2) -> transfer."""
    import time
    P = cell.problem(1.2) if neighbour else cell.problem()
    t0c, t0w = time.process_time(), time.perf_counter()
    r = be.fit(P, paths or cell.anchor, seed=seed)
    return list(map(float, r["theta"])), time.process_time() - t0c, time.perf_counter() - t0w
