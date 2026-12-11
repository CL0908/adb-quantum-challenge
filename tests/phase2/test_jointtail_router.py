"""Router policy, Answer contract, provenance, JSON round trips, requests."""
import json
import time

import numpy as np
import pytest

from jointtail import Answer, PoolSpec, Question, solve, solve_request
from jointtail.answer import plain
from jointtail.questions import TYPES


def test_router_picks_exact_where_it_should():
    ex = Question.exceedance(80e6)
    assert solve("adb-base", Question.joint_exhaustion(("KG", "TJ"))).method == "pair"          # pair target
    assert solve("ring:50", Question.joint_exhaustion(("C01", "C02"))).method == "pair"         # pair target, any size
    assert solve("adb-base", Question.expected_loss()).method == "pair"
    assert solve("adb-base", ex).method == "dense"                                               # n <= 6
    assert solve("ring:12", Question.exceedance(200e6)).method == "junction"                     # frontier width 2
    assert solve("carec10", Question.exceedance(100e6)).method == "junction"
    assert solve("ring:50", Question.exceedance(300e6)).exact


def test_router_samples_otherwise():
    a = solve("complete:8", Question.exceedance(200e6), budget={"paths": 4096})
    assert not a.exact and a.method == "twist" and a.ci95 is not None and a.paths >= 4096
    assert any("junction" in n for n in a.extra["router_notes"])
    # exact budget too small -> sampling, with the reason recorded
    a = solve("band4:28", Question.exceedance(300e6), budget={"paths": 4096, "exact_seconds": 0.1})
    assert a.method == "twist"
    # capital and contingency fall back to plain MC when nothing exact fits
    b = solve("complete:8", Question.capital_for_reliability(0.9), budget={"paths": 20000, "exact_seconds": 0.1})
    assert b.method == "mc" and b.ci95 is not None
    assert solve("complete:8", Question.contingency(150e6), budget={"paths": 20000}).method == "mc"


def test_forced_methods_and_errors():
    q = Question.exceedance(80e6)
    for m in ("dense", "junction", "mps", "mc", "sobol", "twist", "rdpo"):
        assert solve("adb-base", q, budget=2048, method=m).method == m
    with pytest.raises(ValueError):
        solve("adb-base", q, method="pair")
    with pytest.raises(ValueError):
        solve("ring:12", q, method="dense")
    with pytest.raises(ValueError):
        solve("adb-base", Question.joint_exhaustion(("KG", "TJ")), method="twist")
    with pytest.raises(ValueError):
        solve("adb-base", q, method="bogus")
    with pytest.raises(ValueError):
        solve("adb-base", Question.capital_for_reliability(0.9), method="rdpo")


def test_compare_runs_every_applicable_method_on_one_budget():
    res = solve("adb-base", Question.exceedance(80e6), budget={"paths": 4096}, method="compare", seed=3)
    assert [a.method for a in res] == ["dense", "junction", "mps", "mc", "sobol", "twist", "rdpo"]
    exact = res[0].value
    assert all(a.provenance["seed"] == 3 for a in res)
    assert all(abs(a.value - exact) < 0.02 for a in res)
    pair = solve("adb-base", Question.joint_exhaustion(("KG", "TJ")), budget={"paths": 4096}, method="compare")
    assert [a.method for a in pair] == ["pair", "mc", "sobol", "rdpo"]


def test_answer_contract_and_provenance():
    a = solve("adb-base", Question.exceedance(80e6))
    d = a.to_dict()
    assert set(d) == {"question", "value", "ci95", "exact", "method", "paths", "seconds", "extra", "provenance"}
    assert d["ci95"] is None and d["paths"] is None and d["exact"] is True
    assert d["provenance"]["engine"].startswith("jointtail ") and d["provenance"]["seed"] == 0 and "commit" in d["provenance"]
    json.dumps(d, allow_nan=False)
    s = solve("adb-base", Question.exceedance(80e6), budget=4096, method="mc", seed=5).to_dict()
    assert isinstance(s["ci95"], list) and len(s["ci95"]) == 2 and s["paths"] == 4096 and s["provenance"]["seed"] == 5
    assert Answer.from_dict(json.loads(json.dumps(s))).to_dict() == s


def test_all_question_types_serialise():
    qs = [Question.expected_loss(), Question.exceedance(80e6), Question.stop_loss(80e6), Question.joint_attachment(("KG", "TJ")),
          Question.joint_exhaustion(("KG", "TJ")), Question.pooled_limit([80e6, 100e6]), Question.capital_for_reliability(0.95),
          Question.contingency(40e6), Question.stress({"eq_share": [0.075, 0.25]}, Question.exceedance(80e6))]
    assert {q.type for q in qs} == set(TYPES)
    for q in qs:
        assert Question.from_dict(json.loads(json.dumps(q.to_dict()))).to_dict() == q.to_dict()
        d = solve("adb-base", q).to_dict()
        assert json.loads(json.dumps(d, allow_nan=False)) == d


def test_wall_clock_is_charged_in_full():
    t0 = time.perf_counter()
    a = solve("adb-base", Question.exceedance(80e6), budget=8192, method="rdpo")
    outer = time.perf_counter() - t0
    assert 0.3 * outer <= a.seconds <= outer + 1e-3 and a.extra.get("n_params")      # training is inside the reported time
    t0 = time.perf_counter()
    b = solve("carec10", Question.exceedance(100e6))
    assert b.seconds >= 0.8 * (time.perf_counter() - t0) - 0.2


def test_seconds_budget_for_sampling():
    t0 = time.perf_counter()
    a = solve("complete:7", Question.exceedance(200e6), budget={"seconds": 1.0}, method="twist")
    assert time.perf_counter() - t0 < 4.0 and a.paths > 1000
    a = solve("adb-base", Question.exceedance(80e6), budget={"seconds": 1.5}, method="mc")
    assert a.paths > 4096


def test_solve_request_jointtail_v1():
    req = {"schema": "jointtail-v1", "portfolio": {"preset": "adb-base"},
           "questions": [{"type": "exceedance", "threshold": 80000000}, {"type": "joint_exhaustion", "pair": ["KG", "TJ"]}],
           "budget": {"paths": 4096}, "method": "auto", "seed": 7}
    out = solve_request(req)
    assert out["schema"] == "jointtail-v1" and len(out["answers"]) == 2 and out["provenance"]["seed"] == 7
    assert out["answers"][0]["value"] == pytest.approx(0.0120467209, rel=1e-8)
    assert out["answers"][1]["method"] == "pair"
    assert {"total_seconds", "per_question_seconds"} <= set(out["timing"])
    json.dumps(out, allow_nan=False)
    with pytest.raises(ValueError):
        solve_request({"schema": "other", "portfolio": {"preset": "adb-base"}, "questions": []})
    with pytest.raises(ValueError):
        solve_request({"portfolio": {"preset": "adb-base"}})


def test_plain_converts_numpy():
    d = plain({"a": np.float64(1.5), "b": (np.int64(2), np.array([1.0, np.nan])), "c": np.bool_(True)})
    assert d == {"a": 1.5, "b": [2, [1.0, None]], "c": True}
