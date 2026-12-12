"""Run the QCentroid solver on its regional-pool datasets (more than two countries) and store the answers with time
and peak memory of each run (results/phase2/solver_regional.json).

Each dataset runs in a fresh interpreter, like a Platform job. Run it with the Platform's numpy and scipy:
    python tools/solver_regional.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["jointtail-v1-carec10", "jointtail-v1-asia-pacific28"]

CHILD = r"""
import json, resource, sys, time
sys.path.insert(0, sys.argv[2])
t0 = time.perf_counter()
from solver.qcentroid import run
out = run(json.load(open(sys.argv[1])), {})
out["_wall_s"] = time.perf_counter() - t0
out["_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(json.dumps(out))
"""


def main(out_path=ROOT / "results" / "phase2" / "solver_regional.json"):
    res = {"meta": {"command": "python tools/solver_regional.py",
                    "note": "each dataset in a fresh interpreter with the solver's default parameters; wall time "
                            "includes imports; peak memory is the process's maximum resident set"},
           "runs": {}}
    for n in DATASETS:
        ds = ROOT / "solver" / "datasets" / f"{n}.json"
        r = subprocess.run([sys.executable, "-c", CHILD, str(ds), str(ROOT)], capture_output=True, text=True,
                           timeout=300, cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(r.stderr)
        o = json.loads(r.stdout.strip().splitlines()[-1])
        res["meta"].setdefault("solver", {k: o["solver"][k] for k in ("name", "version", "runtime", "engine")})
        res["runs"][n] = {"pool": o["inputs_used"]["pool"], "countries": o["inputs_used"]["countries"],
                          "n": o["inputs_used"]["n"], "budget": o["inputs_used"]["budget"],
                          "guards": o["inputs_used"]["guards"], "wall_s": o["_wall_s"],
                          "peak_rss_mb": o["_peak_rss_mb"], "skipped": o["skipped"],
                          "answers": [{"question": a["question"], "value": a["value"], "ci95": a["ci95"],
                                       "exact": a["exact"], "method": a["method"], "paths": a["paths"],
                                       "seconds": a["seconds"], "router_notes": a["extra"].get("router_notes", [])}
                                      for a in o["answers"]]}
        print(n, "%.2f s, %.0f MB" % (o["_wall_s"], o["_peak_rss_mb"]), flush=True)
    out_path.write_text(json.dumps(res, indent=1))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
