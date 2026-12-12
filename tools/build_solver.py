"""Build the flat QCentroid solver tree (build/qcentroid-solver/) and check it.

The tree is exactly what goes into the root of the hosted solver repository. Besides the solver it vendors the
`jointtail` library (without its data-download and GPU modules) and the modules of `src/` it imports, so n-country
portfolios (schema jointtail-v1) run on the Platform too. The check runs every dataset in a fresh isolated
interpreter (python -I, cwd = the tree) and fails above 400 MB peak RSS or 60 s wall time per dataset.

    python tools/build_solver.py            # build + check
    python tools/build_solver.py --no-check
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "solver"
OUT = ROOT / "build" / "qcentroid-solver"
MAX_RSS_MB, MAX_SECONDS = 400, 60
JT_SKIP = ("data", "jax_backend.py", "cli.py", "__main__.py")     # network fetchers, GPU port, command line

# imports every jointtail module the router can reach and prints the source files of jointtail and src it loaded
CLOSURE = r"""
import json, sys
import jointtail, jointtail.router
from jointtail.methods import exact, sample
from jointtail.decide import pricing, pooling, contingency, stress
from jointtail.backends import numpy_backend, cache, interface
files = sorted({m.__file__ for n, m in list(sys.modules.items())
                if n.split('.')[0] in ('src', 'jointtail') and getattr(m, '__file__', None)})
print(json.dumps(files))
"""

CHILD = r"""
import json, os, resource, sys, time
sys.path.insert(0, os.getcwd())
t0 = time.perf_counter()
from qcentroid import run
out = run(json.load(open(sys.argv[1])), {})
json.dumps(out)
bad = [m for m in ("jax", "matplotlib", "qiskit", "torch") if m in sys.modules]
print(json.dumps({"seconds": time.perf_counter() - t0,
                  "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "heavy_imports": bad, "keys": sorted(out)}))
"""


def git_commit():
    """Commit of the GitHub source the build came from.

    In the hosted repository the sources are checked out from the `github` remote, so its HEAD is the hosted
    repository's own commit; prefer `github/main` there, and fall back to HEAD in the GitHub checkout itself.
    """
    for ref, label in (("github/main", "github/main"), ("HEAD", "HEAD")):
        try:
            r = subprocess.run(["git", "rev-parse", "--short", ref], cwd=ROOT, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None, None
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip(), label
    return None, None


def build():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")
    for f in ("qcentroid.py", "schema.py", "Launcher.ipynb", "requirements.txt", "README.md"):
        shutil.copy2(SRC / f, OUT / f)
    shutil.copytree(SRC / "engine", OUT / "engine", ignore=ignore)
    shutil.copytree(SRC / "datasets", OUT / "datasets", ignore=ignore)
    vendor_jointtail()
    sha, ref = git_commit()
    (OUT / "BUILD_INFO.json").write_text(json.dumps({"git_commit": sha, "ref": ref,
                                                     "source": "github.com/CL0908/adb-quantum-challenge"}) + "\n")
    return sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file())


def vendor_jointtail():
    """Copy jointtail (minus JT_SKIP) and the src modules it imports, keeping package paths."""
    r = subprocess.run([sys.executable, "-c", CLOSURE], cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    if r.returncode != 0:
        raise SystemExit("could not import jointtail to vendor it:\n" + r.stderr)
    files = {Path(f).resolve() for f in json.loads(r.stdout.strip().splitlines()[-1])}
    files |= {p.resolve() for p in (ROOT / "jointtail").rglob("*.py") if not any(s in p.parts or p.name == s for s in JT_SKIP)}
    for f in sorted(files):
        rel = f.relative_to(ROOT)
        if rel.parts[0] == "jointtail" and any(s in rel.parts or rel.name == s for s in JT_SKIP):
            continue
        for parent in list(rel.parents)[:-1]:                    # package __init__ files on the way
            init = ROOT / parent / "__init__.py"
            if init.is_file():
                (OUT / parent).mkdir(parents=True, exist_ok=True)
                shutil.copy2(init, OUT / parent / "__init__.py")
        (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, OUT / rel)
    shutil.copy2(ROOT / "jointtail" / "presets.json", OUT / "jointtail" / "presets.json")


def check():
    rows, ok = [], True
    for ds in sorted([*(OUT / "datasets").glob("adb-*.json"), *(OUT / "datasets").glob("jointtail-*.json")]):
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ds)], cwd=OUT, capture_output=True, text=True,
                           timeout=MAX_SECONDS)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            raise SystemExit(f"{ds.name}: solver failed")
        info = json.loads(r.stdout.strip().splitlines()[-1])
        good = wall <= MAX_SECONDS and info["rss_mb"] <= MAX_RSS_MB and not info["heavy_imports"]
        ok &= good
        rows.append((ds.stem, wall, info["rss_mb"], info["heavy_imports"], good))
    print(f"{'dataset':<18}{'wall s':>8}{'peak MB':>9}  status")
    for n, w, m, h, g in rows:
        print(f"{n:<18}{w:>8.2f}{m:>9.1f}  {'ok' if g else 'FAIL ' + str(h)}")
    if not ok:
        raise SystemExit(f"limits exceeded (>{MAX_RSS_MB} MB, >{MAX_SECONDS} s, or heavy imports)")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    files = build()
    print(f"built {OUT.relative_to(ROOT)}: {len(files)} files")
    for f in files:
        print("  ", f)
    if not a.no_check:
        check()
