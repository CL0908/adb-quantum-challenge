"""Exact answers: the brief's Table 5, cross-checks between exact engines, stored references."""
import json
from pathlib import Path

import numpy as np
import pytest

from jointtail import PoolSpec, Question, solve
from src.model.scenarios import REFERENCE, SCENARIOS

ROOT = Path(__file__).resolve().parents[2]
EXACT = json.loads((ROOT / "results/exact.json").read_text())["scenarios"]
KEYS = ["term_expected_principal_loss_usd", "term_joint_attachment_probability", "term_portfolio_loss_exceedance_probability",
        "term_portfolio_stop_loss_usd", "term_both_bonds_exhausted_probability"]
FMT = [(1e-6, 2), (100, 3), (100, 3), (1, 0), (100, 4)]      # how Table 5 prints each target


def questions():
    return [Question.expected_loss(), Question.joint_attachment(("KG", "TJ")), Question.exceedance(80e6),
            Question.stop_loss(80e6), Question.joint_exhaustion(("KG", "TJ"))]


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_table5_reproduced_exactly(name):
    for k, (q, key, (scale, dec)) in enumerate(zip(questions(), KEYS, FMT)):
        a = solve(name, q)
        assert a.exact and a.ci95 is None and a.paths is None
        assert a.value == pytest.approx(EXACT[name]["values"][key], rel=1e-9, abs=1e-15), (name, key)
        assert round(a.value * scale, dec) == pytest.approx(round(REFERENCE[name][k] * scale, dec), abs=10 ** -dec / 2)


def test_exact_methods_agree_on_a_small_pool():
    ring = PoolSpec.from_preset("ring:6")
    for q in (Question.exceedance(150e6), Question.stop_loss(150e6)):
        assert solve(ring, q, method="junction").value == pytest.approx(solve(ring, q, method="dense").value, rel=1e-9)
    chain = PoolSpec.from_preset("chain:6")                     # small bond dimension: MPS is cheap on chains
    for q in (Question.exceedance(150e6), Question.stop_loss(150e6)):
        vals = {m: solve(chain, q, method=m).value for m in ("dense", "junction", "mps")}
        assert vals["junction"] == pytest.approx(vals["dense"], rel=1e-9)
        assert vals["mps"] == pytest.approx(vals["dense"], rel=1e-6)


def test_expected_loss_and_pair_agree_with_dense():
    spec = PoolSpec.from_preset("ring:5")
    el = solve(spec, Question.expected_loss())
    assert el.method == "pair" and el.exact
    assert el.value == pytest.approx(spec.to_problem(Question.expected_loss()).exact_dense(), rel=1e-10)
    pair = ("C01", "C02")
    for kind in ("joint_attachment", "joint_exhaustion"):
        a = solve(spec, getattr(Question, kind)(pair))
        assert a.value == pytest.approx(spec.to_problem(getattr(Question, kind)(pair)).exact_dense(), rel=1e-10)


def test_junction_handles_large_pools_exactly():
    cal = json.loads((ROOT / "results/wp2_carec.json").read_text())
    a = solve("carec10", Question.exceedance(cal["T_moderate"] * 1e6))
    assert a.method == "junction" and a.exact
    assert a.value == pytest.approx(cal["references"][f"exceedance|{cal['T_moderate']}"], rel=1e-7)
    assert solve("carec10", Question.stop_loss(cal["T_moderate"] * 1e6)).value == pytest.approx(cal["references"][f"stop_loss|{cal['T_moderate']}"], rel=1e-7)
    assert solve("carec10", Question.expected_loss()).value == pytest.approx(cal["references"]["expected_loss|None"], rel=1e-9)
    assert solve("carec10", Question.joint_exhaustion(("KG", "TJ"))).value == pytest.approx(cal["references"]["joint_exhaustion|None"], rel=1e-9)
    assert solve("carec10", Question.joint_attachment(("KG", "TJ"))).value == pytest.approx(cal["references"]["joint_attachment|None"], rel=1e-9)


def test_event_table_exact_matches_stored_demo_results():
    elt = ROOT / "data/elt/central_asia_stochastic_elt.csv"
    if not elt.exists():
        pytest.skip("demo event set not built")
    ref = json.loads((ROOT / "results/elt_demo.json").read_text())["exact"]
    spec = PoolSpec.from_elt(elt, ["KG", "TJ", "UZ", "KZ", "TM"])
    assert solve(spec, Question.exceedance(160e6)).value == pytest.approx(ref["exceedance|160"], rel=1e-9)
    assert solve(spec, Question.expected_loss()).value == pytest.approx(ref["expected_loss|None"], rel=1e-9)
    assert solve(spec, Question.joint_exhaustion(("KG", "TJ"))).value == pytest.approx(ref["joint_exhaustion|None"], rel=1e-9)


def test_pooled_limit_matches_finance_json():
    fin = json.loads((ROOT / "results/finance.json").read_text())["pooling"]["brief"]["shared"]
    a = solve("adb-base", Question.pooled_limit([80e6, 100e6, 120e6]))
    for row, key in zip(a.extra["per_limit"], ("80m", "100m", "120m")):
        assert row["share"] == pytest.approx(fin[key]["delivered_fraction"], rel=1e-9)
        assert row["shortfall"] == pytest.approx(fin[key]["expected_payout_given_up"], rel=1e-9)
        assert row["prob_exceed"] == pytest.approx(fin[key]["prob_exceed_limit"], rel=1e-9)
    assert a.value == a.extra["per_limit"][0]["share"]


def test_capital_for_reliability_is_a_quantile():
    spec = PoolSpec.from_preset("ring:6")
    for p in (0.9, 0.99):
        a = solve(spec, Question.capital_for_reliability(p))
        cap = a.value
        assert solve(spec, Question.exceedance(cap)).value <= 1 - p + 1e-12
        assert solve(spec, Question.exceedance(cap - 2.5e6)).value > 1 - p
        assert a.method in ("dense", "junction")
    q = Question.capital_for_reliability(0.99)
    assert solve(spec, q, method="junction").value == solve(spec, q, method="dense").value
    chain = PoolSpec.from_preset("chain:6")
    assert solve(chain, q, method="mps").value == solve(chain, q, method="dense").value
