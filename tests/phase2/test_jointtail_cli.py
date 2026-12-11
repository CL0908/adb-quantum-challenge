"""CLI smoke tests (in-process and through `python -m jointtail`), and the M4 end-to-end command."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jointtail.cli import main

ROOT = Path(__file__).resolve().parents[2]


def run(capsys, *args):
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_exceedance_table_and_json(capsys):
    code, out, _ = run(capsys, "ask", "exceedance", "--pool", "adb-base", "--threshold", "80e6")
    assert code == 0 and "1.205%" in out and "exact" in out and "dense" in out
    code, out, _ = run(capsys, "ask", "exceedance", "--pool", "adb-base", "--threshold", "80e6", "--json")
    d = json.loads(out)
    assert d["schema"] == "jointtail-v1" and d["answers"][0]["value"] == pytest.approx(0.0120467209, rel=1e-8)
    assert set(d) >= {"answers", "timing", "provenance"}


def test_pooled_limit_carec(capsys):
    code, out, _ = run(capsys, "ask", "pooled-limit", "--pool", "carec10", "--limits", "80e6", "100e6", "120e6")
    assert code == 0 and "US$80.000m" in out and "junction" in out
    d = json.loads(run(capsys, "ask", "pooled-limit", "--pool", "carec10", "--limits", "80e6", "100e6", "120e6", "--json")[1])
    shares = [r["share"] for r in d["answers"][0]["extra"]["per_limit"]]
    assert shares == sorted(shares) and len(shares) == 3


def test_contingency_and_stress(capsys):
    code, out, _ = run(capsys, "ask", "contingency", "--pool", "adb-base", "--facility", "40e6")
    assert code == 0 and "liquidity gap" in out and "attribution" in out and "KG" in out
    code, out, _ = run(capsys, "ask", "stress", "--pool", "adb-base", "--inner", "exceedance", "--threshold", "80e6",
                       "--eq-share", "0.075", "0.25", "0.48", "--rain-share", "0.02", "0.25")
    assert code == 0 and "0.48" in out and "model-free range" in out and out.count("dense") >= 6


def test_other_questions_and_methods(capsys):
    assert run(capsys, "ask", "joint-exhaustion", "--pool", "adb-base")[0] == 0           # default pair = first two countries
    assert run(capsys, "ask", "capital", "--pool", "ring:6", "--reliability", "0.95")[0] == 0
    code, out, _ = run(capsys, "ask", "exceedance", "--pool", "adb-base", "--threshold", "80e6", "--method", "rdpo", "--paths", "4096")
    assert code == 0 and "rdpo" in out and "95%" in out
    code, out, _ = run(capsys, "ask", "exceedance", "--pool", "adb-base", "--threshold", "80e6", "--method", "compare", "--paths", "2048", "--json")
    assert [a["method"] for a in json.loads(out)["answers"]][:3] == ["dense", "junction", "mps"]


def test_spec_file_input(tmp_path, capsys):
    req = {"schema": "jointtail-v1", "portfolio": {"preset": "adb-base"}, "budget": {"paths": 2048}, "seed": 1,
           "questions": [{"type": "exceedance", "threshold": 80e6}, {"type": "joint_exhaustion", "pair": ["KG", "TJ"]},
                         {"type": "pooled_limit", "limits": [80e6, 100e6]}]}
    f = tmp_path / "req.json"
    f.write_text(json.dumps(req))
    code, out, _ = run(capsys, "ask", "--spec", f, "--json")
    d = json.loads(out)
    assert code == 0 and len(d["answers"]) == 3 and d["provenance"]["seed"] == 1
    code, out, _ = run(capsys, "ask", "--spec", f)
    assert code == 0 and "pooled limit" in out
    pool = tmp_path / "pool.json"
    from jointtail import PoolSpec
    PoolSpec.from_preset("ring:5").to_json(pool)
    code, out, _ = run(capsys, "ask", "exceedance", "--pool", pool, "--threshold", "100e6")
    assert code == 0 and "5 countries" in out


def test_errors_are_clean(capsys):
    assert run(capsys, "ask", "exceedance", "--pool", "nowhere", "--threshold", "1e6")[0] == 2
    with pytest.raises(SystemExit):
        main(["ask", "exceedance", "--pool", "adb-base"])               # missing threshold


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "jointtail", "ask", "exceedance", "--pool", "adb-base", "--threshold", "80e6"],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "1.205%" in r.stdout
    r = subprocess.run([sys.executable, "-m", "jointtail", "presets"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert "carec10" in r.stdout


def test_adb_questions_end_to_end(tmp_path, capsys):
    if not (ROOT / "data/elt/central_asia_stochastic_elt.csv").exists():
        pytest.skip("demo event set not built")
    out = tmp_path / "adb.json"
    code, text, _ = run(capsys, "adb-questions", "--out", out)
    assert code == 0 and out.exists() and "q3_elt_contingency" in text
    d = json.loads(out.read_text())
    assert set(d) == {"q1_carec_pooled_limit", "q2_bond_dependence_stress", "q3_elt_contingency", "meta"}
    m = d["meta"]
    assert {"engine", "commit", "seed", "runtime_s", "methods_used", "caveats"} <= set(m) and m["all_exact"]
    shares = [r["share"] for r in d["q1_carec_pooled_limit"]["pooled_limit"]["extra"]["per_limit"]]
    assert shares == sorted(shares)
    caps = d["q1_carec_pooled_limit"]["capital_for_reliability"]
    assert caps["0.95"]["value"] <= caps["0.99"]["value"] <= caps["0.995"]["value"]
    q2 = d["q2_bond_dependence_stress"]
    assert q2["exceedance_80m"]["extra"]["coupling_bounds"]["full_coupling"]["max"] == pytest.approx(0.0898217, rel=1e-5)
    assert q2["exceedance_80m"]["value"] > 0.03 and 0 < d["q3_elt_contingency"]["contingency"]["value"] < 1
    json.dumps(d, allow_nan=False)
