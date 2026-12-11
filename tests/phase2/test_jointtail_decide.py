"""Decision modules: pooling, contingency (exact vs sampled), stress and coupling bounds, pricing."""
import json
from pathlib import Path

import numpy as np
import pytest

from jointtail import PoolSpec, Question, solve
from jointtail.decide import pricing

ROOT = Path(__file__).resolve().parents[2]


# --- pooling ------------------------------------------------------------------------------------------
def test_pooled_limit_is_monotone_and_bounded():
    a = solve("carec10", Question.pooled_limit([50e6, 100e6, 200e6, 800e6]))
    shares = [r["share"] for r in a.extra["per_limit"]]
    assert shares == sorted(shares) and 0 < shares[0] < 1 and shares[-1] == pytest.approx(1.0, abs=1e-12)
    assert a.extra["per_limit"][0]["capital_saving_vs_separate"] == pytest.approx(750e6)


def test_capital_for_reliability_covers_with_probability_p():
    spec = PoolSpec.from_preset("ring:5")
    caps = [solve(spec, Question.capital_for_reliability(p)).value for p in (0.5, 0.9, 0.99, 0.999)]
    assert caps == sorted(caps)
    a = solve(spec, Question.capital_for_reliability(0.99))
    assert a.extra["prob_exceed_capital"] <= 0.01 + 1e-12 and a.extra["reliability"] == 0.99


def test_dependence_raises_the_capital_needed():
    dep = PoolSpec.from_preset("ring:8")
    ind = dep.with_dependence(eq_multiplier=0.0, rain_share=0.0)
    q = Question.capital_for_reliability(0.99)
    assert solve(dep, q).value >= solve(ind, q).value


# --- contingency --------------------------------------------------------------------------------------
def test_contingency_exact_structure_adb():
    a = solve("adb-base", Question.contingency(40e6))
    assert a.exact and a.method == "dense"
    e = a.extra
    assert a.value == pytest.approx(solve("adb-base", Question.joint_attachment(("KG", "TJ"))).value, rel=1e-10)     # no trigger: both pay
    assert sum(e["count_pmf"]) == pytest.approx(1.0, abs=1e-12) and e["count_pmf"][2] == pytest.approx(a.value)
    q = e["gap_quantiles"]
    assert q["p50"] <= q["p90"] <= q["p99"]
    assert e["prob_gap"] == pytest.approx(solve("adb-base", Question.exceedance(40e6)).value, rel=1e-10)          # draws = losses
    assert e["expected_gap"] == pytest.approx(solve("adb-base", Question.stop_loss(40e6)).value, rel=1e-9)
    att = e["attribution"]
    assert att["basis"] == "exact" and set(att["countries"]) == {"KG", "TJ"}
    assert sum(c["share_of_draws"] for c in att["countries"].values()) == pytest.approx(1.0)
    assert att["peril_share"]["earthquake"] + att["peril_share"]["rain"] == pytest.approx(1.0)


def test_contingency_trigger_and_years():
    base = solve("adb-base", Question.contingency(40e6, trigger=35e6))
    assert base.value < solve("adb-base", Question.contingency(40e6)).value
    short = solve("adb-base", Question.contingency(40e6, years=1))
    assert short.value < solve("adb-base", Question.contingency(40e6)).value and short.extra["years"] == 1.0
    per = solve("adb-base", Question.contingency(40e6, trigger={"KG": 35e6, "TJ": 17.5e6}))
    assert base.value <= per.value
    assert solve("adb-base", Question.contingency(200e6)).extra["prob_gap"] == 0.0


def test_contingency_junction_matches_dense_and_sampling():
    spec = PoolSpec.from_preset("ring:6")
    q = Question.contingency(60e6, trigger=17.5e6)
    d = solve(spec, q, method="dense")
    j = solve(spec, q, method="junction")
    assert j.value == pytest.approx(d.value, rel=1e-9)
    for k in ("prob_gap", "expected_gap"):
        assert j.extra[k] == pytest.approx(d.extra[k], rel=1e-9)
    assert j.extra["gap_quantiles"] == d.extra["gap_quantiles"]
    assert np.allclose(j.extra["count_pmf"], d.extra["count_pmf"], atol=1e-12)
    s = solve(spec, q, budget={"paths": 60000}, method="mc", seed=4)
    assert not s.exact and s.ci95[0] <= d.value <= s.ci95[1]
    lo, hi = s.extra["prob_gap_ci95"]; assert lo <= d.extra["prob_gap"] <= hi
    lo, hi = s.extra["expected_gap_ci95"]; assert lo <= d.extra["expected_gap"] <= hi
    for k, (lo, hi) in s.extra["gap_quantiles_ci95"].items():
        assert lo <= d.extra["gap_quantiles"][k] <= hi, k
    assert np.abs(np.array(s.extra["count_pmf"]) - np.array(d.extra["count_pmf"])).max() < 0.01


def test_contingency_attribution_exact_vs_sampled():
    q = Question.contingency(40e6)
    ex = solve("adb-base", q).extra["attribution"]
    sm = solve("adb-base", q, budget={"paths": 60000}, method="mc", seed=2).extra["attribution"]
    assert "twisted" in sm["basis"] and sm["tail_paths"] > 100
    for c in ("KG", "TJ"):
        lo, hi = sm["countries"][c]["share_of_draws_ci95"]
        w = (hi - lo) / 2
        assert lo - w <= ex["countries"][c]["share_of_draws"] <= hi + w
        lo, hi = sm["countries"][c]["prob_draw_ci95"]
        w = (hi - lo) / 2
        assert lo - w <= ex["countries"][c]["prob_draw"] <= hi + w
    assert sm["peril_share"]["earthquake"] == pytest.approx(ex["peril_share"]["earthquake"], abs=0.02)
    names = [s["source"] for s in sm["sources"]]
    assert any("shared earthquake" in n for n in names) and all(s["lift"] is None or s["lift"] > 0 for s in sm["sources"])


def test_contingency_on_event_table_exact():
    elt = ROOT / "data/elt/central_asia_stochastic_elt.csv"
    if not elt.exists():
        pytest.skip("demo event set not built")
    spec = PoolSpec.from_elt(elt, ["KG", "TJ", "UZ", "KZ", "TM"])
    a = solve(spec, Question.contingency(100e6, trigger=35e6))
    assert a.exact and a.method == "dense" and 0 < a.value < 1
    assert a.extra["attribution"]["basis"] == "exact"
    top = max(a.extra["attribution"]["countries"].items(), key=lambda kv: kv[1]["share_of_draws"])[0]
    assert top in ("KG", "TJ")


# --- stress ---------------------------------------------------------------------------------------------
def test_stress_table_equals_separate_solves():
    grid = {"eq_share": [0.075, 0.25, 0.48], "rain_share": [0.02, 0.25]}
    a = solve("adb-base", Question.stress(grid, Question.exceedance(80e6)))
    rows = a.extra["table"]
    assert len(rows) == 6 and a.exact
    base = PoolSpec.from_preset("adb-base")
    for r in rows:
        want = solve(base.with_dependence(eq_share=r["eq_share"], rain_share=r["rain_share"]), Question.exceedance(80e6)).value
        assert r["value"] == pytest.approx(want, rel=1e-12)
    assert a.value == max(r["value"] for r in rows)
    brief = [r for r in rows if r["eq_share"] == 0.075 and r["rain_share"] == 0.25][0]
    assert brief["value"] == pytest.approx(0.0120467209, rel=1e-8)             # the brief's base case
    both = [r for r in rows if r["eq_share"] == 0.48 and r["rain_share"] == 0.25][0]["value"]
    fin = json.loads((ROOT / "results/finance.json").read_text())["pooling"]["both_from_data"]["shared"]["80m"]["prob_exceed_limit"]
    assert both == pytest.approx(fin, rel=0.02)                                 # same setting as the finance analysis (6.4x, 25%)


def test_stress_coupling_bounds_contain_every_cell():
    grid = {"eq_share": [0.075, 0.48], "rain_share": [0.02, 0.25]}
    for inner in (Question.exceedance(80e6), Question.joint_exhaustion(("KG", "TJ")), Question.joint_attachment(("KG", "TJ")), Question.stop_loss(80e6)):
        a = solve("adb-base", Question.stress(grid, inner))
        cb = a.extra["coupling_bounds"]["full_coupling"]
        assert all(cb["min"] - 1e-12 <= r["value"] <= cb["max"] + 1e-12 for r in a.extra["table"])
    fin = json.loads((ROOT / "results/finance.json").read_text())["coupling_bounds"]["targets"]["prob_exceed"]["full_coupling"]
    a = solve("adb-base", Question.stress(grid, Question.exceedance(80e6)))
    assert a.extra["coupling_bounds"]["full_coupling"]["max"] == pytest.approx(fin["max"], rel=1e-9)
    assert solve("ring:5", Question.stress({"eq_share": [0.075]}, Question.exceedance(100e6))).extra.get("coupling_bounds") is None


def test_stress_pooled_limit_reports_worst_share_and_infeasible_cells():
    a = solve("adb-base", Question.stress({"eq_share": [0.075, 0.48]}, Question.pooled_limit([80e6])))
    shares = [r["value"] for r in a.extra["table"]]
    assert a.value == min(shares) and shares[1] < shares[0]
    b = solve("adb-base", Question.stress({"eq_share": [0.075, 5.0]}, Question.exceedance(80e6)))
    assert "error" in b.extra["table"][1] and b.value == b.extra["table"][0]["value"]


def test_stress_sampled_cells_carry_intervals():
    a = solve("complete:8", Question.stress({"eq_share": [0.0375, 0.075]}, Question.exceedance(200e6)), budget={"paths": 4096})
    assert not a.exact and a.method == "twist" and a.ci95 is not None
    assert all(r["ci95"] is not None for r in a.extra["table"])
    assert a.extra["table"][1]["value"] > a.extra["table"][0]["value"] * 0.95


# --- pricing --------------------------------------------------------------------------------------------
def test_pricing_anchor_and_tranches():
    mult, per, src = pricing.risk_margin_multiple()
    fin = json.loads((ROOT / "results/finance.json").read_text())["anchor"]["ratios_computed_over_cited"]
    assert mult == pytest.approx(np.mean([fin[c]["risk_margin_over_cited_EL"] for c in fin])) and 2 < mult < 4
    spec = PoolSpec.from_preset("adb-base")
    p = pricing.price(spec, tranches=[0, 40e6, 80e6, 120e6, 160e6], stress={"eq_share": [0.075, 0.48]})
    assert sum(t["expected_loss_term"] for t in p["tranches"]) == pytest.approx(p["pool_expected_loss_term"], rel=1e-9)
    assert [t["attach"] for t in p["tranches"]] == [0, 40e6, 80e6, 120e6]
    assert p["tranches"][0]["prob_exhaust"] > p["tranches"][-1]["prob_exhaust"]
    assert p["bonds"][0]["indicative_spread"] == pytest.approx(p["bonds"][0]["expected_loss_rate"] * (1 + mult))
    # country bonds keep their expected loss under dependence; the upper pool layers load with it
    rows = p["stress"]["rows"]
    top = [r["tranches"][2]["indicative_spread"] for r in rows]
    assert top[1] > top[0]
    json.dumps(p, allow_nan=False)
