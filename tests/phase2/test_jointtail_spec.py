"""PoolSpec: presets reduce exactly to the Phase 1 models, JSON round trip, validation, event tables."""
import json
from pathlib import Path

import numpy as np
import pytest

from jointtail import PoolSpec, Question, load_spec, presets
from jointtail.spec import JointModel
from src.rdpo.problem import PortfolioProblem, adb_model, ADB_SCENARIOS
from src.tensor.synthetic import SyntheticModel, topology

ROOT = Path(__file__).resolve().parents[2]


def _same_sources(m1, m2):
    P1, P2 = PortfolioProblem(m1, "expected_loss"), PortfolioProblem(m2, "expected_loss")
    assert P1.K == P2.K
    return max(float(np.abs(a["p"] - b["p"]).max()) for a, b in zip(P1.src, P2.src))


@pytest.mark.parametrize("name", list(ADB_SCENARIOS))
def test_brief_scenarios_match_phase1_model(name):
    spec = PoolSpec.from_preset(name)
    assert spec.ids == ["KG", "TJ"]
    assert _same_sources(spec.to_model(), adb_model(name)) < 1e-14


@pytest.mark.parametrize("kind,n", [("ring", 7), ("complete", 5), ("chain", 9), ("star", 6)])
def test_synthetic_graphs_match_phase1_model(kind, n):
    assert _same_sources(PoolSpec.synthetic(kind, n).to_model(), SyntheticModel(n, topology(kind, n))) < 1e-14


def test_preset_syntax_and_list():
    assert PoolSpec.from_preset("ring:12").n == 12
    assert PoolSpec.from_preset("band3:28").n == 28
    assert {"adb-base", "carec10", "asia-pacific28"} <= set(presets())
    with pytest.raises(ValueError):
        PoolSpec.from_preset("nowhere")


def test_carec_preset_matches_stored_calibration():
    cal = json.loads((ROOT / "results/wp2_carec.json").read_text())["calibration"]
    spec = PoolSpec.from_preset("carec10")
    assert spec.ids == cal["order"]
    m = spec.to_model()
    for i, c in enumerate(spec.ids):
        assert np.allclose(m.tails[i], cal["tails"][c]) and m.rain_p[i] == pytest.approx(cal["rain_p"][c])
    assert [list(map(str, e)) for e in [(spec.ids[i], spec.ids[j]) for i, j in m.edges]] == cal["edges"]


def test_asia_pacific_preset():
    spec = PoolSpec.from_preset("asia-pacific28")
    ref = json.loads((ROOT / "results/wp2_asia_pacific.json").read_text())["calibration"]
    assert spec.n == 28 and spec.ids == ref["order"] and len(spec.edges) == len(ref["edges"])
    assert spec.to_model().n == 28


@pytest.mark.parametrize("name", ["adb-rain-cover", "carec10", "ring:5"])
def test_json_round_trip(name):
    spec = PoolSpec.from_preset(name)
    again = PoolSpec.from_dict(json.loads(spec.to_json()))
    assert again == spec
    assert _same_sources(again.to_model(), spec.to_model()) == 0.0


def test_full_spec_from_dict():
    d = {"term_years": 3, "countries": [
        {"id": "KG", "eq_exceedance": [0.03883, 0.02331, 0.0179, 0.01184], "eq_limit": 70e6, "rain_prob": 0.02, "rain_limit": 10e6},
        {"id": "TJ", "eq_exceedance": [0.03925, 0.01743, 0.01332, 0.01043], "eq_limit": 70e6, "rain_prob": 0.02, "rain_limit": 10e6}],
        "edges": [{"a": "KG", "b": "TJ", "eq_conditional": [0.075, 0.074], "eq_multiplier": 1.0, "rain_shared": 0.25}]}
    assert _same_sources(PoolSpec.from_dict(d).to_model(), adb_model("adb-base")) < 1e-14
    assert PoolSpec.from_dict({"preset": "adb-base"}) == PoolSpec.from_preset("adb-base")
    assert load_spec(d) == PoolSpec.from_dict(d)


def test_validation_errors():
    base = PoolSpec.from_preset("adb-base").to_dict()
    bad = json.loads(json.dumps(base)); bad["countries"][0]["eq_exceedance"] = [0.01, 0.02, 0.03, 0.04]
    with pytest.raises(ValueError):
        PoolSpec.from_dict(bad)
    bad = json.loads(json.dumps(base)); bad["edges"][0]["b"] = "ZZ"
    with pytest.raises(ValueError):
        PoolSpec.from_dict(bad)
    bad = json.loads(json.dumps(base)); bad["countries"][1]["eq_limit"] = 60e6
    with pytest.raises(ValueError, match="common limit"):
        PoolSpec.from_dict(bad).to_model()
    with pytest.raises(ValueError):
        PoolSpec.from_dict({"countries": base["countries"], "edges": [], "bogus": 1})
    with pytest.raises(ValueError, match="infeasible"):
        PoolSpec.from_preset("adb-base").with_dependence(eq_share=50.0).to_model()


def test_with_dependence_semantics():
    s = PoolSpec.from_preset("adb-base")
    assert s.with_dependence(eq_share=0.48).edges[0].eq_multiplier == pytest.approx(0.48 / 0.075)
    assert s.with_dependence(rain_share=0.02).edges[0].rain_shared == 0.02
    assert s.with_dependence(rain_multiplier=2.0) == PoolSpec.from_preset("adb-rain-stress")
    assert s.with_dependence(eq_multiplier=2.0) == PoolSpec.from_preset("adb-common-shock")


def test_to_problem_targets():
    s = PoolSpec.from_preset("adb-base")
    p = s.to_problem(Question.exceedance(80e6))
    assert p.target == "exceedance" and p.T == pytest.approx(32.0)
    p = s.to_problem(Question.joint_exhaustion(("TJ", "KG")))
    assert p.target == "joint_exhaustion" and p.pair == (1, 0)
    assert s.to_problem(Question.pooled_limit([80e6])).target == "expected_loss"


def test_event_table_spec(tmp_path):
    csv = tmp_path / "elt.csv"
    csv.write_text("event_id,rate,country,eq_steps,rain\n"
                   "E1,0.02,AA,2,0\nE1,0.02,BB,1,0\nE2,0.01,AA,4,0\nE3,0.03,BB,0,1\nE4,0.02,CC,3,0\nE4,0.02,AA,1,0\n")
    spec = PoolSpec.from_elt(csv, ["AA", "BB", "CC"], name="toy")
    assert spec.n == 3 and spec.events and {frozenset((e.a, e.b)) for e in spec.edges} == {frozenset(("AA", "BB")), frozenset(("AA", "CC"))}
    again = PoolSpec.from_dict(json.loads(spec.to_json()))
    assert again == spec
    via_dict = PoolSpec.from_dict({"elt": {"path": str(csv), "countries": ["AA", "BB", "CC"]}})
    assert via_dict.events == spec.events or len(via_dict.events) == len(spec.events)
    # the spec reduces to the same exact law as the converter used directly
    from src.elt.convert import ELTModel, read_elt
    ref = PortfolioProblem(ELTModel(3, read_elt(csv, ["AA", "BB", "CC"])), "exceedance", threshold=30e6).exact_dense()
    assert spec.to_problem(Question.exceedance(30e6)).exact_dense() == pytest.approx(ref, rel=1e-12)
