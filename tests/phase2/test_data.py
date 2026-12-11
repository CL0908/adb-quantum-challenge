"""Offline tests for jointtail.data (cached small files only; no network)."""
import math

import numpy as np
import pytest

from jointtail.data import cache as C
from jointtail.data import dependence as D
from jointtail.data import eq_trigger as EQ
from jointtail.data import rain_grid as RG


def test_cell_weights_partition_the_countries():
    lat = np.arange(35.5, 44, 1.0); lon = np.arange(66.5, 81, 1.0)
    w = RG.cell_weights(lat, lon, "majority")
    for c in ("KG", "TJ"):
        assert abs(w[c].sum() - 1) < 1e-12
    assert not ((w["KG"] > 0) & (w["TJ"] > 0)).any()          # a cell belongs to one country
    f = RG.cell_weights(lat, lon, "fractional")
    assert ((f["KG"] > 0) & (f["TJ"] > 0)).any()               # fractional weights share border cells


def test_rolling_sum_matches_naive_and_handles_gaps():
    rng = np.random.default_rng(0)
    x = rng.gamma(0.5, 4, 200)
    r = RG.rolling_sum(x, 21)
    assert np.isnan(r[:20]).all()
    assert abs(r[50] - x[30:51].sum()) < 1e-9
    x2 = x.copy(); x2[40:42] = np.nan                        # 2 missing days of 21: rescaled, not NaN
    assert np.isfinite(RG.rolling_sum(x2, 21)[50])
    x2[30:50] = np.nan
    assert np.isnan(RG.rolling_sum(x2, 21)[50])


def test_gev_levels_increase_and_are_sane():
    rng = np.random.default_rng(1)
    am = rng.gumbel(60, 15, 40)
    lv = RG.gev_levels(am, (0.5, 0.1, 0.02))
    assert lv[0.5] < lv[0.1] < lv[0.02]
    assert abs(lv[0.5] - (60 - 15 * math.log(math.log(2)))) < 8       # Gumbel median


def _blocks(rho, years=40, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for y in range(years):
        base = rng.gamma(2, 10, 365)
        z = rng.gamma(2, 10, 365)
        out[y] = {"KG": base, "TJ": rho * base + (1 - rho) * z}
    return out


def test_share_is_high_for_identical_series_and_low_for_independent():
    hi = RG.rain_share({y: {"KG": v["KG"], "TJ": v["KG"]} for y, v in _blocks(1).items()}, levels=(0.5, 0.2, 0.1), B=10, seed=0)
    assert hi["levels"]["0.5"]["share"] == 1.0
    lo = RG.rain_share(_blocks(0.0, seed=3), levels=(0.5, 0.2, 0.1), B=10, seed=0)
    assert lo["levels"]["0.5"]["share"] < 0.8
    assert 0 <= lo["share_at_trigger"] <= 1


def test_share_curve_fit_recovers_constant_and_decay():
    qs = [0.5, 0.2, 0.1, 0.05]
    a, g = RG.fit_share_curve(qs, [500] * 4, [1000] * 4)
    assert g == pytest.approx(0, abs=0.05)
    n = [2000] * 4
    k = [round(n_ * RG.curve_at(0.5, 0.8, q)) for n_, q in zip(n, qs)]
    a2, g2 = RG.fit_share_curve(qs, k, n)
    assert g2 == pytest.approx(0.8, abs=0.1)


def test_cached_gpcp_index_shape_and_ranges():
    if not RG.GPCP_NPZ.exists():
        pytest.skip("cached GPCP subset not present")
    cal, idx, meta = RG.build_index("gpcp")
    assert "licence" in meta and "source" in meta
    for c in ("KG", "TJ"):
        v = idx[c][np.isfinite(idx[c])]
        assert len(v) > 9000 and v.min() >= 0 and v.max() < 400
    bl = RG.annual_blocks(cal, idx, last_year=2025)
    assert len(bl) >= 25


def test_eq_threshold_tuning_inverts_gutenberg_richter():
    rate55, b = 0.8, 0.9
    m = EQ.tuned_threshold(rate55, b, 0.03883)
    assert rate55 * 10 ** (-b * (m - 5.5)) == pytest.approx(-math.log(1 - 0.03883), rel=1e-9)


def test_jeffreys_interval_brackets_point():
    lo, hi = EQ.jeffreys(2, 10)
    assert lo < 0.2 < hi


def test_pga_decreases_with_distance_and_grows_with_magnitude():
    d = np.array([10.0, 50.0, 200.0])
    p = EQ.pga_median(np.array([7.0, 7.0, 7.0]), d)
    assert p[0] > p[1] > p[2] > 0
    assert EQ.pga_median(np.array([7.5]), np.array([50.0]))[0] > EQ.pga_median(np.array([6.5]), np.array([50.0]))[0]
    assert 0.1 < EQ.pga_median(np.array([7.0]), np.array([10.0]))[0] < 0.8        # M7 at 10 km: of the order of 0.3 g


def test_catalogue_boxes_and_estimates():
    cat = EQ.load_catalogue()
    assert 150 < len(cat["mag"]) < 400 and cat["mag"].min() >= 5.5
    kg = EQ.box_members(cat, "KG", "bbox+0.5")
    assert kg.sum() > 20
    e = EQ.box_estimates(cat, "bbox+0.5")
    for c in ("KG", "TJ"):
        assert 0 <= e[c]["share"] <= 1 and 6.0 < e["threshold_M"][c] < 8.5
    assert 0.5 < e["b"] < 1.5


def test_gmpe_shares_small_and_in_unit_interval():
    cat = EQ.load_catalogue()
    g = EQ.gmpe_analysis(cat, B=5, K=60, seed=3)
    assert 0 <= g["symmetric"]["share"] <= 0.5
    assert g["pga_level_g"]["KG"] > 0.03


def test_exact_model_is_monotone_in_the_shares():
    lo, _ = D.exact_metrics(0.0, 0.0)
    hi, _ = D.exact_metrics(0.9, 0.9)
    assert hi["prob_exceed"] > lo["prob_exceed"] and hi["joint_attachment"] > lo["joint_attachment"]
    brief, _ = D.exact_metrics(D.BRIEF_EQ, D.BRIEF_RAIN)
    assert brief["prob_exceed"] == pytest.approx(0.012046720907534038, rel=1e-6)      # equals results/finance.json brief value


def test_data_constrained_lp_is_inside_the_model_free_range():
    P0 = D.A.term_law()
    p1, p2 = P0.sum(1), P0.sum(0)
    free = D.A.lp_range(p1, p2, D.A.OBJ["prob_exceed"])
    eqj, rj = D.joint_probs(D.A.term_law(0.3 / D.BRIEF_EQ, 0.2))
    out = D.lp_constrained(p1, p2, D.A.OBJ["prob_exceed"], (eqj * 0.8, eqj * 1.2), (rj * 0.8, rj * 1.2))
    assert free[0] - 1e-9 <= out[0] <= out[1] <= free[1] + 1e-9
    assert out[1] - out[0] < free[1] - free[0]


def test_positive_association_lower_bound_is_independence_for_joint_attachment():
    P0 = D.A.term_law()
    p1, p2 = P0.sum(1), P0.sum(0)
    f = D.A.OBJ["joint_attachment"]
    ind = float((np.outer(p1, p2) * f).sum())
    r = D.lp_constrained(p1, p2, f, (0.0, 1.0), (0.0, 1.0), pqd=True)
    assert r[0] == pytest.approx(ind, rel=1e-6)           # the indicator of a joint event is supermodular
    q = D.lp_constrained(p1, p2, D.A.OBJ["prob_exceed"], (0.0, 1.0), (0.0, 1.0), pqd=True)
    assert 0 < q[0] <= float((np.outer(p1, p2) * D.A.OBJ["prob_exceed"]).sum()) <= q[1]
    assert q[1] <= D.A.lp_range(p1, p2, D.A.OBJ["prob_exceed"])[1] + 1e-9


def test_cache_roundtrip(tmp_path):
    p = tmp_path / "x.npz"
    C.save_npz(p, {"source": "s", "licence": "l"}, a=np.arange(3))
    meta, arrs = C.load_npz(p)
    assert meta["licence"] == "l" and arrs["a"].tolist() == [0, 1, 2]


def test_cached_files_carry_provenance_and_stay_small():
    total = 0
    for p in C.DATA.glob("*"):
        total += p.stat().st_size
        if p.suffix == ".npz":
            meta, _ = C.load_npz(p)
            assert meta.get("source") and meta.get("licence")
    assert total < 20e6
