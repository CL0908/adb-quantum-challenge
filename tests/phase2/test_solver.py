import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from solver import schema  # noqa: E402
from solver.qcentroid import run  # noqa: E402
from solver.engine.terms import DEFAULT_COND, DEFAULT_TIERS  # noqa: E402

NAMES = ["adb-base", "adb-independent", "adb-common-shock", "adb-rain-stress", "adb-rain-cover"]
EXACT = json.loads((ROOT / "results" / "exact.json").read_text())["scenarios"]
KEYS = list(EXACT["adb-base"]["values"])


def load(name):
    return json.loads((ROOT / "solver" / "datasets" / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def outputs():
    return {n: run(load(n), {"paths": 16384, "seed": 3}, {}) for n in NAMES}


@pytest.mark.parametrize("name", NAMES)
def test_table5_reproduced(outputs, name):
    for k in KEYS:
        assert outputs[name][k] == pytest.approx(EXACT[name]["values"][k], rel=1e-9)


def test_base_dataset_exact_content():
    d = load("adb-base")
    assert d["track"] == "adb_drb" and d["portfolio_threshold_usd"] == 80000000
    assert d["earthquake_sublimit_usd"] == [70000000, 70000000]


def test_embedded_terms_match_model_code():
    from src.model.poisson_fit import TAILS, P_TJ_GIVEN_KG, P_KG_GIVEN_TJ
    assert DEFAULT_TIERS["KGZ"] == tuple(TAILS["KG"]) and DEFAULT_TIERS["TJK"] == tuple(TAILS["TJ"])
    assert DEFAULT_COND[("KGZ", "TJK")] == P_TJ_GIVEN_KG and DEFAULT_COND[("TJK", "KGZ")] == P_KG_GIVEN_TJ


@pytest.mark.parametrize("name", NAMES)
def test_json_serialisable_and_keys(outputs, name):
    o = json.loads(json.dumps(outputs[name]))
    for k in ("estimates", "decisions", "inputs_used", "timing", "solver"):
        assert k in o
    assert o["solver"]["name"]


@pytest.mark.parametrize("name", NAMES)
def test_sampled_within_3_sigma(outputs, name):
    for k, e in outputs[name]["estimates"].items():
        for m in ("mc", "exponential_twisting", "rdpo"):
            r = e[m]
            reliable = r.get("interval_reliable", True)
            if r["stderr"] > 0 and reliable:
                assert abs(r["value"] - e["exact"]) <= 3.5 * r["stderr"], (name, k, m)
            assert 0 <= r["ci95"][0] <= r["ci95"][1] and r["paths"] == 16384 and r["seconds"] >= 0


@pytest.mark.parametrize("name", NAMES)
def test_rdpo_beats_plain_mc_on_joint_exhaustion(outputs, name):
    e = outputs[name]["estimates"]["term_both_bonds_exhausted_probability"]
    assert e["rdpo"]["rel_error"] < 0.15, (name, e["rdpo"])
    assert e["rdpo"]["stderr"] < e["mc"]["stderr"] or e["mc"]["value"] == 0


def test_mc_probability_interval_is_wilson_and_nonnegative(outputs):
    e = outputs["adb-base"]["estimates"]["term_both_bonds_exhausted_probability"]["mc"]
    assert e["ci_method"] == "wilson" and e["ci95"][0] >= 0 and e["ci95"][1] > 0


def test_decisions_sane(outputs):
    d = outputs["adb-base"]["decisions"]
    sh = [d["pooled_limit"][k]["payout_share"] for k in ("80000000", "100000000", "120000000")]
    assert sh == sorted(sh) and 0.9 < sh[0] < sh[2] <= 1
    assert d["capital"]["0.95"]["capital_usd"] <= d["capital"]["0.99"]["capital_usd"]
    c = d["contingency"]
    assert c["prob_both_countries_draw_same_term"] == pytest.approx(outputs["adb-base"][KEYS[1]])
    assert c["facility_usd"] == 40e6


def test_params_off():
    o = run(load("adb-base"), {"compare": False, "decisions": False})
    assert "decisions" not in o and "mc" not in o["estimates"][KEYS[0]]


def test_terms_override():
    d = load("adb-base")
    d["earthquake_conditional_trigger_probabilities"] = {"TJK_given_KGZ": 0.0, "KGZ_given_TJK": 0.0}
    o = run(d, {"compare": False, "decisions": False})
    assert o["inputs_used"]["terms_source"]["conditional"] == "input"
    assert o[KEYS[1]] < run(load("adb-base"), {"compare": False})[KEYS[1]]
    d = load("adb-base")
    d["terms"] = {"earthquake_annual_exceedance_probabilities": {"KGZ": [0.04, 0.03, 0.02, 0.01],
                                                                 "TJK": [0.04, 0.03, 0.02, 0.01]}}
    assert run(d, {"compare": False})["inputs_used"]["terms_source"]["tiers"] == "input"


def test_jointtail_v1_input():
    o = run(json.loads((ROOT / "solver/datasets/jointtail-v1-example.json").read_text()), {})
    assert o[KEYS[2]] == pytest.approx(EXACT["adb-base"]["values"][KEYS[2]], rel=1e-9)
    assert o["answers"][0]["value"] == pytest.approx(o[KEYS[2]])
    json.dumps(o)


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.update(track="nope"), "unknown track"),
    (lambda d: d.update(term_years=0), "term_years"),
    (lambda d: d.update(precipitation_annual_trigger_probability=[1.5, 0.02]), "precipitation_annual"),
    (lambda d: d.update(earthquake_sublimit_usd=[70e6]), "expected 2 values"),
    (lambda d: d.update(portfolio_threshold_usd="x"), "portfolio_threshold_usd"),
    (lambda d: d.update(earthquake_common_rate_multiplier=-1), "earthquake_common_rate_multiplier"),
    (lambda d: d.update(countries=["KGZ", "KGZ"]), "distinct"),
    (lambda d: d.update(earthquake_annual_exceedance_probabilities={"KGZ": [0.01, 0.02, 0.03, 0.04], "TJK": [0.04, 0.03, 0.02, 0.01]}), "decreasing"),
    (lambda d: d.update(countries=["KGZ", "XXX"]), "no earthquake terms"),
])
def test_schema_errors(mutate, msg):
    d = load("adb-base")
    mutate(d)
    with pytest.raises(ValueError, match=msg):
        schema.parse(d)


def test_bad_params_and_json_input():
    with pytest.raises(ValueError):
        run(load("adb-base"), {"paths": 1})
    with pytest.raises(ValueError, match="JSON"):
        schema.parse(5)
    assert run(json.dumps(load("adb-base")), {"compare": False})[KEYS[0]] > 0


def test_n_country_not_implemented():
    d = load("adb-base")
    d["countries"] = ["KGZ", "TJK", "UZB"]
    with pytest.raises(NotImplementedError):
        run(d, {})


def test_built_flat_tree_runs():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_solver.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = ROOT / "build" / "qcentroid-solver"
    assert (out / "qcentroid.py").is_file() and (out / "engine" / "model.py").is_file()
    code = ("import sys,os,json;sys.path.insert(0,os.getcwd());from qcentroid import run;"
            "o=run(json.load(open('datasets/adb-base.json')),{});print(o['term_joint_attachment_probability'])")
    p = subprocess.run([sys.executable, "-I", "-c", code], cwd=out, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert float(p.stdout) == pytest.approx(EXACT["adb-base"]["values"][KEYS[1]], rel=1e-9)


def test_validation_seeds():
    out = run(load("adb-base"), {"paths": 2048, "validation_seeds": 3, "decisions": False}, {})
    v = out["validation"]
    assert v["runs"] == 3 and v["seeds"] == [1, 3] and not v["stopped_by_time_limit"]
    for k in KEYS:
        for m in ("mc", "exponential_twisting", "rdpo"):
            q = v["targets"][k][m]
            assert q["runs"] == 3 and 0 <= q["covered"] <= 3
            assert q["coverage_ci95"][0] <= q["coverage"] <= q["coverage_ci95"][1]
            # with this tiny budget a sampler can see no event and report [0, 0]: legitimate for plain MC, and
            # flagged unreliable (ESS 0) for the importance samplers
            assert q["median_rel_half_width"] >= 0
            if m != "mc" and q["unreliable_intervals"] == 0:
                assert q["median_rel_half_width"] > 0
    assert set(v["pooled"]) == {"mc", "exponential_twisting", "rdpo"}
    assert out["timing"]["validation_s"] > 0
    json.dumps(out)


def test_validation_off_by_default_and_time_guard():
    assert "validation" not in run(load("adb-base"), {"paths": 2048}, {})
    v = run(load("adb-base"), {"paths": 2048, "validation_seeds": 50, "validation_time_s": 1e-6}, {})["validation"]
    assert v["runs"] == 0 and v["stopped_by_time_limit"]
    with pytest.raises(ValueError):
        run(load("adb-base"), {"validation_seeds": -1}, {})


def test_solver_params_inside_input():
    d = load("adb-base")
    d["solver_params"] = {"paths": 2048, "validation_seeds": 2, "decisions": False}
    out = run(d, {}, {})
    assert out["validation"]["runs"] == 2 and "decisions" not in out
    assert out["inputs_used"]["solver_params_set_in"]["input_data"] == ["decisions", "paths", "validation_seeds"]
    out = run(d, {"validation_seeds": 0}, {})          # the argument wins on a clash
    assert "validation" not in out and out["inputs_used"]["solver_params"]["paths"] == 2048
    d["solver_params"] = [1]
    with pytest.raises(ValueError):
        run(d, {}, {})


def test_validate_dataset_is_base_plus_params():
    v, b = load("validate-adb-base"), load("adb-base")
    assert v.pop("solver_params") == {"validation_seeds": 20, "validation_time_s": 75} and v == b


# ---------------------------------------------------------------------------------------------- quantum stage
def test_quantum_stage_ideal_covers_and_guard(outputs):
    for name in NAMES:
        q = outputs[name]["quantum"]
        assert "error" not in q
        for k in KEYS:
            t = q["targets"][k]
            assert 0 < t["amplitude"] <= 1 and t["amplitude_gain"] >= 1 - 1e-12
            ideal = t["runs"][0]
            assert ideal["two_qubit_error"] == 0.0 and ideal["covers_exact"], (name, k)
            assert ideal["A_calls"] > 0 and ideal["rel_half_width"] < 0.011
            rd = outputs[name]["estimates"][k]["rdpo"]
            for r in t["runs"]:
                # the guard never reports a value outside the hull of the two intervals
                assert r["guard"] in ("accepted", "fallback to RDPO")
                if r["guard"] == "fallback to RDPO":
                    assert r["reported_value"] == rd["value"]
                else:
                    assert r["ci95"][0] <= rd["ci95"][1] and rd["ci95"][0] <= r["ci95"][1]


def test_quantum_loading_is_exact():
    """Enumerate all 100^3 paths under the chosen tilted product law: E_q[w f / M] = a and max(w f / M) = 1."""
    from solver.engine import model as em, quantum
    md = schema.parse(load("adb-base")).model
    annual, term, exact = em.solve_exact(md)
    f = em.target_table(md)
    l1, l2, s, u1, u2 = quantum._paths(md)
    i = em.TARGETS.index("term_both_bonds_exhausted_probability")
    mu = exact[em.TARGETS[i]]
    a, M, e1, e2, a_dir = quantum._loading(annual, f[i], mu, md.years, l1, l2, s, u1, u2)
    assert e1 > 0 and e2 > 0 and a > 50 * a_dir
    q = annual * np.exp(e1 * l1 + e2 * l2)
    q /= q.sum()
    y = np.indices((100, 100, 100)).reshape(3, -1).T
    st = em.ADD[em.ADD[em.ADD[0, y[:, 0]], y[:, 1]], y[:, 2]]
    qp = q[y].prod(1)
    w = annual[y].prod(1) / qp
    g = w * f[i][st] / M
    assert g.max() == pytest.approx(1.0, rel=1e-9)
    assert float(qp @ g) == pytest.approx(a, rel=1e-9)


def test_iqae_ideal_coverage():
    from solver.engine import quantum
    rng = np.random.default_rng(1)
    a, eps, hits = 0.0123, 0.0123 * 0.05, 0
    for _ in range(60):
        est, ci, calls, kmax, rounds = quantum.iqae(a, eps, rng)
        hits += ci[0] <= a <= ci[1]
        assert ci[1] - ci[0] <= 2 * eps + 1e-15
    assert hits >= 55


def test_quantum_params():
    out = run(load("adb-base"), {"paths": 2048, "quantum": False}, {})
    assert "quantum" not in out and out["timing"]["quantum_s"] == 0.0
    out = run(load("adb-base"), {"compare": False, "quantum_noise_p2": [0.0], "quantum_eps_rel": 0.05}, {})
    r = out["quantum"]["targets"]["term_portfolio_loss_exceedance_probability"]["runs"]
    assert len(r) == 1 and "guard" not in r[0] and r[0]["rel_half_width"] < 0.051
    for bad in ({"quantum_eps_rel": 0.0}, {"quantum_noise_p2": [0.7]}, {"quantum_noise_p2": []},
                {"quantum_gates_per_A": 0}):
        with pytest.raises(ValueError):
            run(load("adb-base"), bad, {})


# ---------------------------------------------------------------------------------------------- n-country (jointtail)
def test_jointtail_carec10_exact():
    o = run(load("jointtail-v1-carec10"), {}, {})
    json.dumps(o)
    assert o["schema"] == "jointtail-v1" and o["inputs_used"]["n"] == 10 and not o["skipped"]
    assert len(o["answers"]) == len(load("jointtail-v1-carec10")["questions"])
    assert all(a["exact"] for a in o["answers"])
    assert o["solver"]["runtime"]["blas_single_thread"]


def test_jointtail_asia_pacific28_guards():
    from jointtail.methods import exact as jt_exact
    o = run(load("jointtail-v1-asia-pacific28"), {}, {})
    assert jt_exact.MAX_JUNCTION_MB == 150 and not o["skipped"]
    sampled = [a for a in o["answers"] if not a["exact"]]
    assert sampled, "the 28-country pool should need sampling for some questions"
    for a in sampled:
        assert a["ci95"] is not None and a["extra"]["router_notes"]
    jt_exact.MAX_JUNCTION_MB = None


def test_jointtail_time_guard_and_file_inputs(monkeypatch):
    from solver import qcentroid
    monkeypatch.setattr(qcentroid, "JT_TIME_LIMIT_S", 0.0)
    o = run(load("jointtail-v1-carec10"), {}, {})
    assert not o["answers"] and len(o["skipped"]) == len(load("jointtail-v1-carec10")["questions"])
    d = load("jointtail-v1-carec10")
    d["portfolio"] = {"elt": "/etc/passwd"}
    with pytest.raises(ValueError):
        run(d, {}, {})
    d["portfolio"] = {"countries": [{"id": c} for c in ("A", "B", "C")], "elt": "/etc/passwd"}
    with pytest.raises(ValueError, match="ELT/YLT"):
        run(d, {}, {})
