"""Shared helpers: threading, clocks, run metadata, resumable jsonl."""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "phase2"


def single_thread():
    """Pin BLAS / OpenMP / XLA-CPU to one thread. Must run before numpy / jax are imported."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    flags = os.environ.get("XLA_FLAGS", "")
    if "intra_op_parallelism_threads" not in flags:
        os.environ["XLA_FLAGS"] = (flags + " --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").strip()


def cpu_model():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return None


def meta(backend_info, **extra):
    import numpy, scipy
    m = {"machine": {"cpu": cpu_model(), "cores": os.cpu_count(), "platform": platform.platform()},
         "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
         "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__},
         "backend": backend_info, "commit": git_commit(), "load_average_at_write": list(os.getloadavg()),
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import jax
        m["versions"]["jax"] = jax.__version__
    except Exception:
        pass
    m.update(extra)
    return m


class Clock:
    """`cpu`: process CPU time (immune to other jobs on a shared machine; one thread). `wall`: perf_counter (use on
    accelerators, where the device time is not CPU time)."""

    def __init__(self, kind="cpu"):
        assert kind in ("cpu", "wall")
        self.kind = kind
        self.now = time.process_time if kind == "cpu" else time.perf_counter


def read_jsonl(path):
    path = Path(path)
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def append_jsonl(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)
