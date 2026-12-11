"""Backends: numpy (Phase 2 engine) and jax agree path for path with the same uniforms, objectives agree with the
numpy replay and with finite differences, estimates are unbiased against exact references, cache and accounting."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jointtail.backends import (Amortised, PolicyCache, QueryCost, get_backend, problem_fingerprint, structure_key)
from jointtail.backends.interface import Rollout
from jointtail.backends.jax_backend import bucket, bucket_pow2, estimate_scenarios
from src.rdpo.experiments_v2 import final_config
from src.rdpo.problem import PortfolioProblem, adb_model
from src.tensor.synthetic import SyntheticModel, topology

NP = get_backend("numpy")
JX = get_backend("jax")


def adb(target, scenario="adb-base"):
    return PortfolioProblem(adb_model(scenario), target, threshold=80e6)


def ring(n, target):
    return PortfolioProblem(SyntheticModel(n, topology("ring", n)), target)


def pair_of(P, backend, theta_seed=1, scale=0.4, device_objectives=True):
    pol = backend.policy(P, cfg=final_config(P.target))
    if backend.name == "jax" and device_objectives:
        pol.pol.objectives = "jax"          # exercise the autodiff objectives (on a CPU the default replays in numpy)
    pol.theta = np.random.default_rng(theta_seed).normal(0, scale, pol.d)
    return pol


CASES = [(adb, ("joint_exhaustion",)), (adb, ("exceedance",)), (adb, ("stop_loss",)), (adb, ("expected_loss",)),
         (lambda t: ring(3, t), ("exceedance",)), (lambda t: ring(3, t), ("joint_exhaustion",))]


@pytest.mark.parametrize("mk,args", CASES)
def test_engines_same_paths_same_uniforms(mk, args):
    P = mk(*args)
    th = np.random.default_rng(1).normal(0, 0.4, NP.policy(P).d)
    U = np.random.default_rng(9).random((4096, P.K))
    outs = {}
    for lab, be in (("fast", get_backend("numpy", engine="fast")), ("grouped", NP), ("jax", JX)):
        pol = be.policy(P)
        pol.theta = th
        outs[lab] = pol.rollout(4096, U=U, record=True)
    for lab in ("grouped", "jax"):
        assert (outs[lab].acts == outs["fast"].acts).all(), lab
        assert (outs[lab].f == outs["fast"].f).all(), lab
        assert np.max(np.abs(outs[lab].log_w - outs["fast"].log_w)) < 1e-9, lab
    assert np.array_equal(outs["jax"].loss, outs["grouped"].loss)
    assert np.array_equal(outs["jax"].loss_i, outs["grouped"].loss_i)


def test_numpy_default_engine_is_bit_for_bit_estimator():
    P = adb("joint_exhaustion")
    a = NP.fit(P, 4096, seed=5)
    b = get_backend("numpy", engine="fast").fit(P, 4096, seed=5)
    assert a["estimate"] == b["estimate"] and np.array_equal(a["theta"], b["theta"])


@pytest.mark.parametrize("mk,args", [(adb, ("exceedance",)), (lambda t: ring(3, t), ("joint_exhaustion",)),
                                     (lambda t: ring(3, t), ("stop_loss",))])
def test_objectives_match_numpy_and_finite_differences(mk, args):
    P = mk(*args)
    a, b = pair_of(P, NP), pair_of(P, JX)
    r = a.rollout(3000, seed=2, record=True)
    c = np.random.default_rng(3).random(3000); c /= c.sum()
    va, ga = a.ce_objective(r.acts, c)
    vb, gb = b.ce_objective(r.acts, c)
    assert abs(va - vb) < 1e-9 and np.max(np.abs(ga - gb)) < 1e-10
    assert np.max(np.abs(a.mix_grad(r.acts, c) - b.mix_grad(r.acts, c))) < 1e-10
    ca, gca = a.chi2_objective(r)
    cb, gcb = b.chi2_objective(r)
    if (r.g > 0).any():
        assert abs(ca - cb) < 1e-12 and np.max(np.abs(gca - gcb)) < 1e-10
    else:
        assert ca == cb == -np.inf and not gca.any() and not gcb.any()
    # finite differences of the jax CE objective along a random direction
    th, d = b.theta.copy(), np.random.default_rng(4).normal(size=b.d)
    h = 1e-6
    fd = (b.ce_objective(r.acts, c, theta=th + h * d)[0] - b.ce_objective(r.acts, c, theta=th - h * d)[0]) / (2 * h)
    assert abs(fd - gb @ d) < 1e-6 * max(1, abs(fd))


def test_padding_does_not_change_objectives():
    P = adb("exceedance")
    b = pair_of(P, JX)
    r = b.rollout(1000, seed=1, record=True)               # 1000 rows are padded to 1024 inside
    c = np.ones(1000) / 1000
    v1, g1 = b.ce_objective(r.acts, c)
    v2, g2 = b.ce_objective(np.concatenate([r.acts, r.acts[:24]]), np.concatenate([c, np.zeros(24)]))
    assert abs(v1 - v2) < 1e-12 and np.max(np.abs(g1 - g2)) < 1e-12


@pytest.mark.parametrize("target", ["joint_exhaustion", "stop_loss"])
def test_jax_estimate_unbiased_for_any_policy(target):
    P = adb(target, "adb-common-shock")
    mu = P.exact_dense()
    pol = pair_of(P, JX, scale=0.3)
    e = pol.estimate(300_000, seed=11, reps=4)
    assert e.mean.shape == (4,)
    z = (e.mean.mean() - mu) / (np.sqrt((e.var / e.n).sum()) / 4)
    assert abs(z) < 4.5, (target, z, e.mean, mu)
    # same policy on the numpy backend: same law
    pn = pair_of(P, NP, scale=0.3)
    en = pn.estimate(300_000, seed=12, reps=2)
    se = np.sqrt(e.var.mean() / e.n / 4 + en.var.mean() / en.n / 2)
    assert abs(e.mean.mean() - en.mean.mean()) < 5 * se


def test_fit_jax_valid_interval():
    P = adb("exceedance")
    mu = P.exact_dense()
    r = JX.fit(P, 8192, seed=3)
    assert abs(r["estimate"] - mu) < 4.5 * r["se"] + 1e-12
    assert r["paths_used"] == 8192


def test_scenarios_vmap():
    Ps = [adb("exceedance", s) for s in ("adb-base", "adb-common-shock")]
    hs = [pair_of(P, JX, scale=0.3) for P in Ps]
    e = estimate_scenarios(hs, 200_000, seed=3, reps=2)
    assert e.mean.shape == (2, 2)
    for s, P in enumerate(Ps):
        mu = P.exact_dense()
        se = np.sqrt(e.var[s] / e.n).mean() / np.sqrt(2)
        assert abs(e.mean[s].mean() - mu) < 4.5 * se, (s, e.mean[s], mu)


def test_product_sampler_jax_and_numpy():
    P = adb("exceedance")
    mu = P.exact_dense()
    for be in (NP, JX):
        pr = be.product(P)
        e = pr.estimate(400_000, seed=3, reps=2)
        assert abs(e.mean.mean() - mu) < 4.5 * np.sqrt(e.var.mean() / e.n / 2), be.name
        r = pr.rollout(50_000, seed=4)
        assert abs(r.w.mean() - 1) < 0.05


def test_bucket_ladder():
    assert bucket(1) == 256 and bucket(256) == 256 and bucket(257) == 320
    assert all(bucket(n) >= n and bucket(n) <= 1.26 * max(n, 256) for n in (300, 1000, 5000, 70000, 3_000_000))
    assert bucket(16384) == 16384 and bucket_pow2(1000) == 1024


def test_fingerprint_and_cache(tmp_path):
    P0, P1 = adb("exceedance"), adb("exceedance", "adb-common-shock")
    cfg = final_config("exceedance")
    assert problem_fingerprint(P0, cfg) == problem_fingerprint(adb("exceedance"), cfg)
    assert problem_fingerprint(P0, cfg) != problem_fingerprint(P1, cfg)
    assert structure_key(P0, cfg) == structure_key(P1, cfg)               # same layout: transfer possible
    assert problem_fingerprint(P0, cfg) != problem_fingerprint(PortfolioProblem(adb_model(), "exceedance", threshold=60e6), cfg)
    cache = PolicyCache(str(tmp_path))
    assert cache.get(P0, cfg) is None
    cache.put(P0, np.arange(3.0), 1.5, 1000, "numpy", cfg)
    assert np.array_equal(PolicyCache(str(tmp_path)).get(P0, cfg).theta, np.arange(3.0))   # disk round trip
    assert cache.nearest(P1, cfg).fingerprint == problem_fingerprint(P0, cfg)


def test_amortised_query_driver_and_accounting():
    be = NP
    P = adb("joint_exhaustion")
    mu = P.exact_dense()
    am = Amortised(be, PolicyCache(), train_paths=8192)
    r1, c1 = am.ask(P, 8192, seed=1)
    assert c1.mode == "cold" and c1.train_seconds == 0.0 and c1.cold_seconds == c1.estimate_seconds
    r2, c2 = am.ask(P, 8192, seed=2)                                      # served from the cache: no training
    assert c2.mode == "warm" and c2.train_seconds > 0
    assert c2.cold_seconds == pytest.approx(c2.train_seconds + c2.estimate_seconds)
    assert c2.amortised_seconds == pytest.approx(c2.train_seconds / am.queries + c2.estimate_seconds)
    assert abs(r2["estimate"] - mu) < 5 * r2["se"] + 1e-12
    r3, c3 = am.ask(adb("joint_exhaustion", "adb-common-shock"), 8192, seed=3)   # neighbour: transfer warm start
    assert c3.mode == "transfer"
    q = QueryCost("warm", 10.0, 1.0, 11.0, 1.0, amortised_over=100)
    assert q.amortised_seconds == pytest.approx(1.1) and q.to_dict()["amortised_seconds"] == pytest.approx(1.1)


def test_default_cpu_objective_path_matches():
    P = adb("exceedance")
    a, b = pair_of(P, JX, device_objectives=False), pair_of(P, JX)
    r = a.rollout(2000, seed=7, record=True)
    c = np.random.default_rng(3).random(2000); c /= c.sum()
    (va, ga), (vb, gb) = a.ce_objective(r.acts, c), b.ce_objective(r.acts, c)
    assert abs(va - vb) < 1e-9 and np.max(np.abs(ga - gb)) < 1e-10


def test_get_backend():
    assert get_backend("numpy").name == "numpy" and get_backend("jax").name == "jax"
    assert get_backend("auto").name in ("numpy", "jax")
    with pytest.raises(ValueError):
        get_backend("cuda")
    info = JX.info()
    assert info["x64"] and "device" in info and NP.info()["backend"] == "numpy"
