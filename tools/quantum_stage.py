"""Run the solver's guarded quantum stage on the five brief datasets and store it (results/phase2/quantum_stage.json).

Run it with the Platform's numpy and scipy (solver/requirements.txt) so the numbers match a Platform job:
    OMP_NUM_THREADS=1 python tools/quantum_stage.py
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solver.qcentroid import run  # noqa: E402

NAMES = ["adb-base", "adb-independent", "adb-common-shock", "adb-rain-stress", "adb-rain-cover"]


def main(out_path=ROOT / "results" / "phase2" / "quantum_stage.json"):
    res = {"meta": {"command": "python tools/quantum_stage.py", "threads": os.environ.get("OMP_NUM_THREADS"),
                    "note": "local run of the QCentroid solver with its default parameters (seed 0, 16,384 paths); "
                            "with the pinned numpy and scipy a Platform job returns the same numbers"},
           "scenarios": {}}
    for n in NAMES:
        d = json.loads((ROOT / "solver" / "datasets" / f"{n}.json").read_text())
        t0 = time.perf_counter()
        o = run(d, {}, {})
        res["meta"].setdefault("solver", {k: o["solver"][k] for k in ("name", "version", "runtime")})
        res["scenarios"][n] = {
            "exact": {k: o[k] for k in o["estimates"]},
            "rdpo": {k: {x: v["rdpo"][x] for x in ("value", "ci95", "rel_error", "paths", "seconds")}
                     for k, v in o["estimates"].items()},
            "quantum": o["quantum"], "seconds_total": time.perf_counter() - t0,
            "seconds_quantum": o["timing"]["quantum_s"]}
        print(n, "quantum stage %.2f s" % o["timing"]["quantum_s"], flush=True)
    out_path.write_text(json.dumps(res, indent=1))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
