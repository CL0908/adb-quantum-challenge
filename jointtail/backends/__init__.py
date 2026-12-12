"""Sampling backends for `jointtail` (see `interface.py` for the contract).

    from jointtail.backends import get_backend
    be = get_backend("auto")            # numpy on CPU, jax when an accelerator is present (override: JOINTTAIL_BACKEND)
    pol = be.policy(problem)            # table-driven RDPO policy
    roll = pol.rollout(65536, seed=1)   # Rollout(f, log_w, loss, ...)
    out = be.fit(problem, 16384)        # train + estimate inside a path budget, everything charged
"""
import os

from .interface import Backend, Estimate, Policy, Rollout, UNIT, chi2_from_rollout
from .cache import Amortised, PolicyCache, QueryCost, problem_fingerprint, structure_key

_INSTANCES = {}


def _setup_jax_cache():
    d = os.environ.get("JOINTTAIL_JAX_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "jointtail", "jax"))
    try:
        import jax
        os.makedirs(d, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", d)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    except Exception:           # cache is an optimisation only
        pass


def jax_available() -> bool:
    try:
        import jax  # noqa: F401
        return True
    except Exception:
        return False


def accelerator_present() -> bool:
    try:
        import jax
        return any(d.platform != "cpu" for d in jax.devices())
    except Exception:
        return False


def get_backend(name: str = "auto", **kw):
    """Return a backend object.

    name: "numpy" | "jax" | "auto".  "auto" = env JOINTTAIL_BACKEND if set, else "jax" when a GPU/TPU is visible to
    jax, else "numpy" (measured on CPU: results/phase2/bench_throughput.json; the jax port is for accelerators).
    numpy kwargs: engine="grouped" (default) | "fast" (the Phase 2 FastPolicy rollout, bit-for-bit).
    """
    if name == "auto":
        name = os.environ.get("JOINTTAIL_BACKEND") or ("jax" if accelerator_present() else "numpy")
    key = (name, tuple(sorted(kw.items())))
    if key in _INSTANCES:
        return _INSTANCES[key]
    if name == "numpy":
        from .numpy_backend import NumpyBackend
        be = NumpyBackend(**kw)
    elif name == "jax":
        from .jax_backend import JaxBackend     # first: the QCentroid build has no jax port, so this fails before jax loads
        _setup_jax_cache()
        be = JaxBackend(**kw)
    else:
        raise ValueError(f"unknown backend '{name}' (numpy | jax | auto)")
    _INSTANCES[key] = be
    return be
