"""Sampled answers are unbiased (within 3 sigma of the exact value), with honest intervals."""
import numpy as np
import pytest

from jointtail import Question, solve

REPS, PATHS = 6, 8192


def _z(estimates, ses, exact):
    est = np.asarray(estimates)
    se_mean = np.sqrt(np.sum(np.square(ses))) / len(est)
    return (est.mean() - exact) / se_mean


def _run(spec, q, how, exact, paths=PATHS, reps=REPS):
    reps = min(reps, 4) if how == "rdpo" else reps                 # RDPO charges its training: keep the suite fast
    ans = [solve(spec, q, budget={"paths": paths}, method=how, seed=100 + r) for r in range(reps)]
    ses = [(a.ci95[1] - a.ci95[0]) / (2 * 1.96) for a in ans]
    cover = np.mean([a.ci95[0] <= exact <= a.ci95[1] for a in ans])
    return _z([a.value for a in ans], ses, exact), cover, ans


@pytest.mark.parametrize("how", ["mc", "sobol", "twist", "rdpo"])
def test_exceedance_unbiased(how):
    exact = solve("adb-base", Question.exceedance(80e6)).value
    z, cover, ans = _run("adb-base", Question.exceedance(80e6), how, exact)
    assert abs(z) < 3, (how, z)
    assert cover >= 0.4
    assert all(a.method == how and not a.exact and a.paths >= PATHS * 0.99 for a in ans)


@pytest.mark.parametrize("how", ["mc", "sobol", "twist", "rdpo"])
def test_stop_loss_unbiased(how):
    exact = solve("adb-base", Question.stop_loss(80e6)).value
    z, _, _ = _run("adb-base", Question.stop_loss(80e6), how, exact)
    assert abs(z) < 3, (how, z)


def test_rdpo_joint_exhaustion_unbiased_and_beats_mc():
    q = Question.joint_exhaustion(("KG", "TJ"))
    exact = solve("adb-base", q).value                      # 3.2e-5: plain MC at 8k paths sees no hit
    z, cover, ans = _run("adb-base", q, "rdpo", exact, reps=4)
    assert abs(z) < 3
    mc = solve("adb-base", q, budget={"paths": 1024}, method="mc")        # P(no hit) = 97%: the interval must not collapse
    assert mc.value == 0.0 and mc.ci95 == (0.0, pytest.approx(3 / 1024, rel=0.05)) and "warning" in mc.extra


def test_expected_loss_unbiased():
    exact = solve("adb-base", Question.expected_loss()).value
    for how in ("mc", "sobol", "rdpo"):
        z, _, _ = _run("adb-base", Question.expected_loss(), how, exact, paths=4096, reps=6)
        assert abs(z) < 3, (how, z)


def test_sampled_pooled_limit_and_capital_agree_with_exact():
    q = Question.pooled_limit([80e6, 100e6])
    ex = solve("adb-base", q)
    smp = solve("adb-base", q, budget={"paths": 16384}, method="twist")
    assert not smp.exact
    for e, s in zip(ex.extra["per_limit"], smp.extra["per_limit"]):
        lo, hi = s["ci95"]
        half = (hi - lo) / 2
        assert lo - half <= e["share"] <= hi + half
    cap = solve("ring:6", Question.capital_for_reliability(0.95)).value
    s = solve("ring:6", Question.capital_for_reliability(0.95), budget={"paths": 50000}, method="mc")
    assert s.ci95[0] <= cap <= s.ci95[1] or abs(s.value - cap) <= 2.5e6


def test_sampling_on_a_pool_where_exact_exists_in_large_n():
    exact = solve("ring:12", Question.exceedance(200e6)).value
    a = solve("ring:12", Question.exceedance(200e6), budget={"paths": 16384}, method="twist", seed=1)
    assert abs(a.value - exact) < 4 * (a.ci95[1] - a.ci95[0]) / 2
