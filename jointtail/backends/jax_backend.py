"""JAX backend: vectorised, jit-compiled RDPO rollouts and CE / chi^2 objectives (CPU now, GPU unchanged).

The policy of `src.rdpo.fast.FastPolicy` is a set of table lookups. Here the tables are packed once into padded
arrays (`compile_tables`) and one source step is a pure function of (state, uniforms); a path is `lax.scan` over the
K sources, N paths are vectorised (leading axis), replications and scenarios are `vmap` axes. Training objectives are
the *same* functions evaluated on recorded actions and differentiated with `jax.grad`, so there is no hand-written
gradient to get wrong (tests compare with the numpy replay).

Design points
-------------
* float64 everywhere (`jax_enable_x64`), codes int32.
* RNG: `jax.random.PRNGKey(seed)` (threefry); N x K uniforms per call, `fold_in` per chunk / replication. The same
  uniform matrix `U` can be passed instead; then paths, weights and payoffs equal the numpy backend's (tested).
* Shapes are bucketed (`bucket`): any N is padded to the next value of 2^a * {1, 1.25, 1.5, 1.75} so that a query
  recompiles at most a handful of times; padded rows are dropped (iid rows) or carry zero coefficient (objectives).
* Large N is processed in chunks (`chunk`, default 2^17 paths) to bound memory (N x V x 8 bytes per step).
* First call of each shape compiles; set `jax_compilation_cache_dir` (done in `get_backend`) to reuse across processes.
  Reported timings separate `compile` from steady-state.
* Training (`fit`) reuses `src.rdpo.train.rdpo_estimate` unchanged: `JaxPolicy` is a `FastPolicy` subclass whose
  rollout and objective methods run on the device, injected through `use_policy_class`.
"""
import functools
import math
import os
import time

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax

from .interface import Estimate, Rollout, UNIT
from .numpy_backend import default_cfg, estimate_fixed, use_policy_class, _make_rng
from src.rdpo.fast import FastPolicy, PSI, CHI, A_OF, R_OF
from src.rdpo.policy import NPSI, NCHI

NEG = -1e30
_ACCEL = any(d.platform != "cpu" for d in jax.devices())
_LADDER = (1.0, 1.25, 1.5, 1.75)


def bucket_pow2(n, minimum=256):
    """Next power of two >= n (coarse grid, for training objectives where recompiles are the dominant cost)."""
    return 1 << max(int(math.ceil(math.log2(max(int(n), minimum)))), 0)


def bucket(n, minimum=256):
    """Smallest 2^a * {1, 1.25, 1.5, 1.75} >= n (and >= minimum)."""
    n = max(int(n), minimum)
    a = max(int(math.floor(math.log2(n))) - 1, 0)
    for e in (a, a + 1, a + 2):
        for m in _LADDER:
            v = int(round(m * 2 ** e))
            if v >= n and (m * 2 ** e) == v:
                return v
    return 2 ** int(math.ceil(math.log2(n)))


# ------------------------------------------------------------------------------------------------
# packing a FastPolicy into padded arrays
# ------------------------------------------------------------------------------------------------
def compile_tables(pol):
    """(static, tabs): hashable static ints + dict of numpy arrays describing policy structure and source laws."""
    P = pol.P
    K, n = P.K, P.n
    Vk = np.array([len(s["p"]) for s in P.src])
    Vmax = int(Vk.max())
    E = len(P.edges) if pol.edge_features else 0
    Emax = max([len(pl["edges"]) for pl in pol.plan] + [0])
    p = np.zeros((K, Vmax)); logp = np.full((K, Vmax), NEG)
    sites = np.full((K, 2), -1, dtype=np.int32); fmask = np.zeros((K, 2), dtype=bool)
    nxt = np.zeros((K, 2, 10, Vmax), dtype=np.int32)
    nxt[:] = np.arange(10)[None, None, :, None]
    eplan = np.full((K, max(Emax, 1)), -1, dtype=np.int32)
    frozen = np.zeros(K, dtype=bool)
    for k, (src, pl) in enumerate(zip(P.src, pol.plan)):
        V = Vk[k]
        p[k, :V] = src["p"]; logp[k, :V] = src["logp"]
        for s, i in enumerate(pl["sites"]):
            assert s < 2
            sites[k, s] = i; fmask[k, s] = i in pl["fsites"]
            nxt[k, s, :, :V] = pol.next[k][i]
        frozen[k] = pl["frozen"]
        for m, e in enumerate(pl["edges"]):
            eplan[k, m] = e
    ed = np.array(P.edges if E else [(0, 0)], dtype=np.int32).reshape(-1, 2)
    if pol.pair_target:
        H = pol.Htab                                   # (F+1, F+1, G)
    else:
        H = pol.Htab[:, None, :]                       # (Lmax+1, 1, G)
    pi, pj = P.pair
    lt = pol.loss_tab.astype(np.int64)
    # theta-independent index structure: per source, for every combination of the (up to) two touched sites' codes
    # (key = c0 * 10 + c1) the loss increment of every outcome, the new losses of the pair countries (-1: untouched),
    # and for every edge slot the new codes of its two ends over the grid of their old codes.
    dL = np.zeros((K, 100, Vmax), dtype=np.int32)
    LinT = np.full((K, 100, Vmax), -1, dtype=np.int32); LjnT = np.full((K, 100, Vmax), -1, dtype=np.int32)
    EM = eplan.shape[1]
    NI = np.zeros((K, EM, 10, 10, Vmax), dtype=np.int32); NJ = np.zeros((K, EM, 10, 10, Vmax), dtype=np.int32)
    eI = np.zeros((K, EM), dtype=np.int32); eJ = np.zeros((K, EM), dtype=np.int32)
    CI, CJ = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")
    for k in range(K):
        for c0 in range(10):
            for c1 in range(10):
                key = c0 * 10 + c1
                for s, c in ((0, c0), (1, c1)):
                    if sites[k, s] < 0:
                        continue
                    dL[k, key] += lt[nxt[k, s, c]] - lt[c]
                    if sites[k, s] == pi:
                        LinT[k, key] = lt[nxt[k, s, c]]
                    if sites[k, s] == pj:
                        LjnT[k, key] = lt[nxt[k, s, c]]
        for m in range(EM):
            e = eplan[k, m]
            if e < 0:
                continue
            i, j = ed[e]
            eI[k, m], eJ[k, m] = i, j
            for end, grid, out in ((i, CI, NI), (j, CJ, NJ)):
                slot = [s for s in range(2) if sites[k, s] == end]
                if slot:
                    out[k, m] = nxt[k, slot[0]][grid]                    # (10, 10, Vmax)
                else:
                    out[k, m] = np.broadcast_to(grid[..., None], (10, 10, Vmax))
    tabs = {"p": p, "logp": logp, "sites": sites, "fmask": fmask, "nxt": nxt, "eplan": eplan, "frozen": frozen,
            "blk": pol.blk.astype(np.int32), "Vk": Vk.astype(np.int32), "dL": dL, "LinT": LinT, "LjnT": LjnT,
            "NI": NI, "NJ": NJ, "eI": eI, "eJ": eJ,
            "H": H.astype(float), "PSI": PSI, "CHI": CHI, "loss_tab": pol.loss_tab.astype(np.int32),
            "alpha": np.float64(pol.alpha), "T": np.float64(P.T)}
    pi, pj = P.pair
    vcls = tuple(sorted(set(int(v) for v in Vk)))
    tabs["cls"] = np.array([vcls.index(int(v)) for v in Vk], dtype=np.int32)
    static = (P.target, n, K, Vmax, E, tabs["eplan"].shape[1], pol.stages, pol.G, bool(pol.pair_target),
              int(pi), int(pj), int(P.F), pol.off_edge, pol.off_h, vcls)
    return static, tabs


def stack_tabs(tab_list):
    """Stack the tabs of same-structure problems on a leading scenario axis (vmap input)."""
    keys = tab_list[0].keys()
    for t in tab_list:
        for k in keys:
            if t[k].shape != tab_list[0][k].shape:
                raise ValueError(f"cannot stack scenarios: shape of '{k}' differs {t[k].shape} vs {tab_list[0][k].shape}")
    return {k: np.stack([t[k] for t in tab_list]) for k in keys}


# ------------------------------------------------------------------------------------------------
# kernels (built once per static structure)
# ------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def build_kernels(static):
    (target, n, K, Vmax, E, Emax, stages, G, pair, pi, pj, F, off_edge, off_h, vcls) = static

    def theta_tables(tabs, theta):
        """theta -> per-source lookup tables (K, ...) and the progress table; one pass per call, outside the scan."""
        th_psi = theta[:n * NPSI].reshape(n, NPSI)
        psi_t = th_psi @ tabs["PSI"].T                                       # (n, 10)
        if E:
            th_e = theta[off_edge: off_edge + E * NCHI].reshape(E, NCHI)
            chi_t = jnp.einsum("abc,ec->eab", tabs["CHI"], th_e)             # (E, 10, 10)
        else:
            chi_t = jnp.zeros((1, 10, 10))
        th_h = theta[off_h: off_h + stages * G].reshape(stages, G)
        h_t = jnp.einsum("abg,sg->sab", tabs["H"], th_h)                     # (stages, A, B)
        sites, nxt = tabs["sites"], tabs["nxt"]
        sc = jnp.maximum(sites, 0)                                           # (K, 2)
        codes = jnp.arange(10)
        Tpsi = psi_t[sc[:, :, None, None], nxt] - psi_t[sc[:, :, None], codes[None, None, :]][..., None]
        Tpsi = jnp.where((tabs["fmask"] & (sites >= 0))[:, :, None, None], Tpsi, 0.0)       # (K, 2, 10, V)
        ee = jnp.maximum(tabs["eplan"], 0)[:, :, None, None, None]                         # (K, EM, 1, 1, 1)
        ci, cj = jnp.meshgrid(codes, codes, indexing="ij")
        Tedge = chi_t[ee, tabs["NI"], tabs["NJ"]] - chi_t[ee[..., 0], ci[None, None], cj[None, None]][..., None]
        Tedge = jnp.where((tabs["eplan"] >= 0)[:, :, None, None, None], Tedge, 0.0)
        Tedge = Tedge.reshape(Tedge.shape[0], Tedge.shape[1], 100, Tedge.shape[-1])       # (K, EM, 100, V)
        return {"Tpsi": Tpsi, "Tedge": Tedge, "h_t": h_t}

    def source_law(tabs, tt, S, Lt, x):
        """Logits (incl. log p), mixed law q and the per-site codes of one source step."""
        sites, loss_tab = x["sites"], tabs["loss_tab"]
        N = S.shape[0]
        c0, c1 = S[:, jnp.maximum(sites[0], 0)], S[:, jnp.maximum(sites[1], 0)]
        key = c0 * 10 + c1
        lg = x["logp"][None, :] + x["Tpsi"][0][c0] + x["Tpsi"][1][c1]
        for m in range(Emax):
            lg = lg + x["Tedge"][m][S[:, x["eI"][m]] * 10 + S[:, x["eJ"][m]]]
        Lt_new = Lt[:, None] + x["dL"][key]
        ht = tt["h_t"][x["blk"]]
        if pair:
            Li, Lj = loss_tab[S[:, pi]], loss_tab[S[:, pj]]
            a, b = x["LinT"][key], x["LjnT"][key]
            Lin, Ljn = jnp.where(a >= 0, a, Li[:, None]), jnp.where(b >= 0, b, Lj[:, None])
            lg = lg + ht[Lin, Ljn] - ht[Li, Lj][:, None]
        else:
            lg = lg + ht[Lt_new, 0] - ht[Lt, 0][:, None]
        lg = jnp.where(x["frozen"], x["logp"][None, :], lg)
        m = lg.max(1, keepdims=True)
        qt = jnp.exp(lg - m); qt = qt / qt.sum(1, keepdims=True)
        a_ = tabs["alpha"]
        q = jnp.where(x["frozen"], x["p"][None, :], (1 - a_) * qt + a_ * x["p"][None, :])
        return lg, q, (c0, c1), Lt_new

    def slice_x(x, Vc):
        y = dict(x)
        for k in ("p", "logp"):
            y[k] = x[k][:Vc]
        for k in ("nxt", "Tpsi", "Tedge", "dL", "LinT", "LjnT"):
            y[k] = x[k][..., :Vc]
        return y

    def pack_xs(tabs, tt):
        x = {k: tabs[k] for k in ("p", "logp", "sites", "frozen", "blk", "Vk", "dL", "LinT", "LjnT", "eI", "eJ", "nxt", "cls")}
        x.update({"Tpsi": tt["Tpsi"], "Tedge": tt["Tedge"]})
        return x

    def update_state(S, x, codes, v, idx):
        for s in range(2):
            sc = jnp.maximum(x["sites"][s], 0)
            nc = x["nxt"][s][codes[s], v]
            S = S.at[:, sc].set(jnp.where(x["sites"][s] >= 0, nc, S[:, sc]))
        return S

    def terminal(tabs, S, Lt):
        loss_tab = tabs["loss_tab"]
        Li, Lj = loss_tab[S[:, pi]], loss_tab[S[:, pj]]
        if target == "expected_loss":
            f = Lt * UNIT
        elif target == "joint_attachment":
            f = ((Li > 0) & (Lj > 0)).astype(jnp.float64)
        elif target == "exceedance":
            f = (Lt > tabs["T"]).astype(jnp.float64)
        elif target == "stop_loss":
            f = jnp.maximum(Lt - tabs["T"], 0.0) * UNIT
        else:
            f = ((Li == F) & (Lj == F)).astype(jnp.float64)
        score = jnp.minimum(Li, Lj).astype(jnp.float64) if target in ("joint_attachment", "joint_exhaustion") \
            else Lt.astype(jnp.float64)
        return f, score, Li, Lj

    def rollout(tabs, theta, U, record):
        """U: (N, K) uniforms. Returns dict (f, log_w, score, Lt, Li, Lj[, acts])."""
        tt = theta_tables(tabs, theta)
        N = U.shape[0]
        idx = jnp.arange(N)
        S0 = jnp.zeros((N, n), dtype=jnp.int32); Lt0 = jnp.zeros(N, dtype=jnp.int32)

        def make_branch(Vc):
            def br(S, Lt, logw, x, u):
                xs = slice_x(x, Vc)
                lg, q, codes, Lt_new = source_law(tabs, tt, S, Lt, xs)
                cum = jnp.cumsum(q, 1)
                v = jnp.minimum((cum < u[:, None]).sum(1), x["Vk"] - 1)
                lq = jnp.log(q[idx, v])
                logw = logw + jnp.where(x["frozen"], 0.0, xs["logp"][v] - lq)
                return update_state(S, xs, codes, v, idx), Lt_new[idx, v], logw, v
            return br
        branches = [make_branch(Vc) for Vc in vcls]

        def body(carry, xu):
            S, Lt, logw = carry
            x, u = xu
            S, Lt, logw, v = lax.switch(x["cls"], branches, S, Lt, logw, x, u)
            return (S, Lt, logw), (v if record else None)

        (S, Lt, logw), acts = lax.scan(body, (S0, Lt0, jnp.zeros(N)), (pack_xs(tabs, tt), U.T))
        f, score, Li, Lj = terminal(tabs, S, Lt)
        out = {"f": f, "log_w": logw, "score": score, "Lt": Lt, "Li": Li, "Lj": Lj}
        if record:
            out["acts"] = acts.T
        return out

    def replay(tabs, theta, acts, coef):
        """Per-step log-probabilities of recorded actions. Returns (ce, mix): ce = -sum_j c_j log q~(path_j) (tilted,
        unmixed), mix = sum_j c_j log q(path_j) (mixture policy)."""
        tt = theta_tables(tabs, theta)
        N = acts.shape[0]
        idx = jnp.arange(N)
        S0 = jnp.zeros((N, n), dtype=jnp.int32); Lt0 = jnp.zeros(N, dtype=jnp.int32)

        def make_branch(Vc):
            def br(S, Lt, ce, mix, x, v):
                xs = slice_x(x, Vc)
                lg, q, codes, Lt_new = source_law(tabs, tt, S, Lt, xs)
                m = lg.max(1)
                lse = m + jnp.log(jnp.exp(lg - m[:, None]).sum(1))
                act = ~x["frozen"]
                ce = ce - jnp.where(act, coef * (lg[idx, v] - lse), 0.0).sum()
                mix = mix + jnp.where(act, coef * jnp.log(q[idx, v]), 0.0).sum()
                return update_state(S, xs, codes, v, idx), Lt_new[idx, v], ce, mix
            return br
        branches = [make_branch(Vc) for Vc in vcls]

        def body(carry, xv):
            S, Lt, ce, mix = carry
            x, v = xv
            S, Lt, ce, mix = lax.switch(x["cls"], branches, S, Lt, ce, mix, x, v)
            return (S, Lt, ce, mix), None

        (S, Lt, ce, mix), _ = lax.scan(body, (S0, Lt0, 0.0, 0.0), (pack_xs(tabs, tt), acts.T))
        return ce, mix

    def est_chunk(tabs, theta, key, n_paths):
        U = jax.random.uniform(key, (n_paths, K), dtype=jnp.float64)
        o = rollout(tabs, theta, U, False)
        g = jnp.exp(o["log_w"]) * o["f"]
        return g.sum(), (g * g).sum()

    j_roll = jax.jit(rollout, static_argnums=(3,))
    j_ce = jax.jit(jax.value_and_grad(lambda th, tabs, acts, coef: replay(tabs, th, acts, coef)[0]))
    j_mixg = jax.jit(jax.grad(lambda th, tabs, acts, coef: replay(tabs, th, acts, coef)[1]))
    j_est = jax.jit(est_chunk, static_argnums=(3,))
    return {"rollout_raw": rollout, "est_raw": est_chunk, "rollout": j_roll, "ce": j_ce, "mixg": j_mixg, "est": j_est,
            "static": static}


def device_tabs(tabs):
    return {k: jnp.asarray(v) for k, v in tabs.items()}


def _key(seed):
    return jax.random.PRNGKey(int(seed) % (2 ** 63 - 1))


# ------------------------------------------------------------------------------------------------
class JaxPolicy(FastPolicy):
    """FastPolicy (plan, layout of theta, transfer, training bookkeeping) with device rollouts and objectives.
    Duck-types what `rdpo_estimate` needs, so the unchanged trainer drives it."""

    chunk = 2 ** 17
    # Objectives (CE / chi^2 gradients) on the device (`jax`) or via the numpy compressed-state replay (`numpy`:
    # unique local states per step, much cheaper per L-BFGS evaluation on a CPU). "auto": device only on accelerators.
    objectives = os.environ.get("JOINTTAIL_JAX_OBJECTIVE", "auto")

    @property
    def _dev_obj(self):
        return self.objectives == "jax" or (self.objectives == "auto" and _ACCEL)

    def __init__(self, prob, alpha=0.05, edge_features=True, relevance=True, value="linear", n_knots=10, stages=1):
        super().__init__(prob, alpha, edge_features, relevance, value=value, n_knots=n_knots, stages=stages)
        self.static, tabs = compile_tables(self)
        self.dtabs = device_tabs(tabs)
        self.k = build_kernels(self.static)
        self.K = prob.K

    def _th(self):
        return jnp.asarray(self.theta, dtype=jnp.float64)

    # ---- rollout -------------------------------------------------------------------------------------
    def rollout(self, N, rng=None, record=False, grad=None, U=None, seed=None):
        if U is None:
            if seed is None:
                seed = int(rng.integers(0, 2 ** 62))
            key = _key(seed)
            nb = bucket(N)
            U = jax.random.uniform(key, (nb, self.K), dtype=jnp.float64)
        else:
            U = np.asarray(U, float)
            nb = bucket(len(U)) if len(U) != bucket(len(U)) else len(U)
            if nb != len(U):
                U = np.concatenate([U, np.full((nb - len(U), self.K), 0.5)])
            U = jnp.asarray(U)
        o = self.k["rollout"](self.dtabs, self._th(), U, bool(record))
        o = {k: np.asarray(v)[:N] for k, v in o.items()}
        return {"f": o["f"], "w": np.exp(o["log_w"]), "log_w": o["log_w"], "score": o["score"],
                "acts": o["acts"].astype(np.int64) if record else None, "Lt": o["Lt"], "Li": o["Li"], "Lj": o["Lj"]}

    # ---- objectives (same names as FastPolicy's compressed training API) ---------------------------------
    def compile(self, acts):
        if not self._dev_obj:
            return super().compile(acts)
        acts = np.asarray(acts)
        nb = bucket_pow2(len(acts))
        pad = np.zeros((nb, acts.shape[1]), dtype=np.int32)
        pad[:len(acts)] = acts
        return {"acts": jnp.asarray(pad), "n": len(acts), "nb": nb}

    def aggregate(self, comp, coef):
        if not self._dev_obj:
            return super().aggregate(comp, coef)
        c = np.zeros(comp["nb"]); c[:comp["n"]] = coef
        return jnp.asarray(c)

    def ce_from(self, comp, c):
        if not self._dev_obj:
            return super().ce_from(comp, c)
        v, g = self.k["ce"](self._th(), self.dtabs, comp["acts"], c)
        return float(v), np.asarray(g)

    def mix_from(self, comp, c):
        if not self._dev_obj:
            return super().mix_from(comp, c)
        return np.asarray(self.k["mixg"](self._th(), self.dtabs, comp["acts"], c))


class JaxPolicyHandle:
    """Policy protocol around JaxPolicy."""

    def __init__(self, problem, cfg=None, theta=None):
        self.problem = problem
        self.cfg = cfg if cfg is not None else default_cfg(problem.target)
        c = self.cfg
        self.pol = JaxPolicy(problem, c.alpha, c.edge_features, c.relevance, value=c.value, stages=c.stages)
        self.d = self.pol.d
        if theta is not None:
            self.theta = theta

    @property
    def theta(self):
        return self.pol.theta

    @theta.setter
    def theta(self, th):
        th = np.asarray(th, float)
        assert th.shape == (self.pol.d,)
        self.pol.theta = th.copy()

    def _with_theta(self, theta):
        if theta is not None:
            self.theta = theta

    def rollout(self, n, *, seed=None, rng=None, U=None, record=False):
        if U is None and seed is None and rng is None:
            seed = 0
        o = self.pol.rollout(n, rng, record=record, U=U, seed=seed)
        return Rollout(f=o["f"], log_w=o["log_w"], score=o["score"], loss=o["Lt"], loss_i=o["Li"], loss_j=o["Lj"],
                       acts=o["acts"])

    def estimate(self, n, *, seed=0, reps=1, chunk=None):
        """`reps` independent replications of n paths: vmap over replication keys, chunked over paths."""
        t0 = time.perf_counter()
        chunk = chunk or self.pol.chunk
        pol, k = self.pol, self.pol.k
        th = pol._th()
        per = max(min(n, max(chunk // max(reps, 1), 256)), 1)
        vm = _vmapped_est(pol.static, per)
        s = np.zeros(reps); s2 = np.zeros(reps); left = n; c = 0
        base = _key(seed)
        while left > 0:
            m = min(left, per)
            if m != per:                       # remainder: run a (smaller) bucketed kernel and keep m rows
                vmr = _vmapped_est(pol.static, bucket(m), m)
            else:
                vmr = vm
            keys = jax.vmap(lambda r: jax.random.fold_in(jax.random.fold_in(base, c), r))(jnp.arange(reps))
            a, b = vmr(pol.dtabs, th, keys)
            s += np.asarray(a); s2 += np.asarray(b); left -= m; c += 1
        mu = s / n
        var = np.maximum(s2 / n - mu ** 2, 0.0) * n / max(n - 1, 1)
        return Estimate(mu, var, n, time.perf_counter() - t0)

    def ce_objective(self, acts, coef, theta=None):
        self._with_theta(theta)
        comp = self.pol.compile(acts)
        return self.pol.ce_from(comp, self.pol.aggregate(comp, np.asarray(coef, float)))

    def mix_grad(self, acts, coef, theta=None):
        self._with_theta(theta)
        comp = self.pol.compile(acts)
        return self.pol.mix_from(comp, self.pol.aggregate(comp, np.asarray(coef, float)))

    def chi2_objective(self, roll, theta=None):
        self._with_theta(theta)
        g = roll.g
        b = len(g)
        m2 = float((g ** 2).mean())
        if m2 <= 0.0:                         # no path reached the target: the objective is undefined, no direction
            return float("-inf"), np.zeros(self.d)
        coef = (g ** 2 / m2 - 1) / b
        return float(np.log(m2)), -self.mix_grad(roll.acts, coef)


@functools.lru_cache(maxsize=64)
def _vmapped_est(static, n_paths, n_keep=None):
    """jit(vmap over replication keys) of the fused estimate kernel (sum g, sum g^2) for `n_paths` paths; with
    n_keep < n_paths only the first n_keep iid rows are used."""
    kern = build_kernels(static)
    K = static[2]

    def one(tabs, theta, key):
        U = jax.random.uniform(key, (n_paths, K), dtype=jnp.float64)
        o = kern["rollout_raw"](tabs, theta, U, False)
        g = jnp.exp(o["log_w"]) * o["f"]
        if n_keep is not None:
            g = g[:n_keep]
        return g.sum(), (g * g).sum()
    return jax.jit(jax.vmap(one, in_axes=(None, None, 0)))


@functools.lru_cache(maxsize=64)
def _vmapped_scen(static, n_paths):
    kern = build_kernels(static)
    K = static[2]

    def one(tabs, theta, key):
        U = jax.random.uniform(key, (n_paths, K), dtype=jnp.float64)
        o = kern["rollout_raw"](tabs, theta, U, False)
        g = jnp.exp(o["log_w"]) * o["f"]
        return g.sum(), (g * g).sum()
    over_reps = jax.vmap(one, in_axes=(None, None, 0))
    return jax.jit(jax.vmap(over_reps, in_axes=(0, 0, 0)))


def estimate_scenarios(handles, n, *, seed=0, reps=1):
    """vmap over scenarios (policies of identical structure, e.g. the same graph with different dependence m) and
    over replications. Returns Estimate with mean/var of shape (S, reps)."""
    t0 = time.perf_counter()
    statics = {h.pol.static for h in handles}
    if len(statics) != 1:
        raise ValueError("scenarios must share the policy structure")
    static = statics.pop()
    tabs = {k: jnp.asarray(v) for k, v in stack_tabs([_np_tabs(h.pol) for h in handles]).items()}
    th = jnp.stack([h.pol._th() for h in handles])
    keys = jnp.stack([jax.vmap(lambda r: jax.random.fold_in(_key(seed + s), r))(jnp.arange(reps))
                      for s in range(len(handles))])
    a, b = _vmapped_scen(static, bucket(n))(tabs, th, keys) if bucket(n) == n else _scen_exact(static, n)(tabs, th, keys)
    a, b = np.asarray(a), np.asarray(b)
    mu = a / n
    var = np.maximum(b / n - mu ** 2, 0.0) * n / max(n - 1, 1)
    return Estimate(mu, var, n, time.perf_counter() - t0)


def _scen_exact(static, n):
    return _vmapped_scen(static, n)


def _np_tabs(pol):
    return compile_tables(pol)[1]


# ------------------------------------------------------------------------------------------------
# product-form sampler (exponential twist / fitted tilt) on the device
# ------------------------------------------------------------------------------------------------
class JaxProduct:
    """State-independent sampler q = prod_k q_k: tables from `src.rdpo.tilt.TiltSampler` (so twist and fitted-tilt
    parameters are shared with the numpy backend), sampling and weights on the device."""

    def __init__(self, problem, eta=None, theta=None):
        from .numpy_backend import NumpyProduct
        np_prod = NumpyProduct(problem, eta, theta)
        self.problem, self.eta, S = problem, np_prod.eta, np_prod.S
        P = problem
        K, Vmax, n = P.K, S.Vmax, P.n
        cdf = np.ones((K, Vmax)); lr = np.zeros((K, Vmax))
        for k in range(K):
            cdf[k, :S.Vk[k]] = S.cdf[k]; lr[k, :S.Vk[k]] = S.lr[k, :S.Vk[k]]
        ia = np.zeros((K, 2, Vmax), dtype=np.int32); ir = np.zeros((K, 2, Vmax), dtype=np.int32)
        sa = np.zeros((K, 2), dtype=np.int32); sr = np.zeros((K, 2), dtype=np.int32)
        for k, s in enumerate(P.src):
            V = len(s["p"])
            for m, (i, inc) in enumerate(s["da"]):
                sa[k, m] = i; ia[k, m, :V] = inc
            for m, (i, inc) in enumerate(s["dr"]):
                sr[k, m] = i; ir[k, m, :V] = inc
        self.static = (P.target, n, K, int(P.a_u), int(P.r_u), int(P.pair[0]), int(P.pair[1]), int(P.F))
        self.tabs = {k: jnp.asarray(v) for k, v in dict(cdf=cdf, lr=lr, ia=ia, ir=ir, sa=sa, sr=sr, Vk=S.Vk,
                                                       T=np.float64(P.T)).items()}
        self.K = K
        self._theta = S.theta.copy()

    @property
    def theta(self):
        return self._theta.copy()

    def _kern(self):
        return _product_kernel(self.static)

    def rollout(self, n, *, seed=0, rng=None, U=None, record=False):
        if seed is None:
            seed = int(rng.integers(0, 2 ** 62)) if rng is not None else 0
        nb = bucket(n)
        Uj = jax.random.uniform(_key(seed), (nb, self.K), dtype=jnp.float64) if U is None else \
            jnp.asarray(np.concatenate([U, np.full((nb - len(U), self.K), .5)]) if nb != len(U) else U)
        o = self._kern()(self.tabs, Uj)
        o = {k: np.asarray(v)[:n] for k, v in o.items()}
        return Rollout(f=o["f"], log_w=o["log_w"], score=o["score"], loss=o["Lt"], loss_i=o["Li"], loss_j=o["Lj"])

    def estimate(self, n, *, seed=0, reps=1, chunk=2 ** 18):
        t0 = time.perf_counter()
        kern = _product_est(self.static)
        means, varis = [], []
        per = min(n, chunk)
        for r in range(reps):
            s = s2 = 0.0; left = n; c = 0
            while left > 0:
                m = min(left, per)
                a, b = kern(self.tabs, jax.random.fold_in(jax.random.fold_in(_key(seed), r), c), bucket(m), m)
                s += float(a); s2 += float(b); left -= m; c += 1
            mu = s / n
            means.append(mu); varis.append(max(s2 / n - mu ** 2, 0.0) * n / max(n - 1, 1))
        return Estimate(np.array(means), np.array(varis), n, time.perf_counter() - t0)


@functools.lru_cache(maxsize=32)
def _product_raw(static):
    (target, n, K, a_u, r_u, pi, pj, F) = static

    def raw(tabs, U):
        N = U.shape[0]
        A0 = jnp.zeros((N, n), dtype=jnp.int32); R0 = jnp.zeros((N, n), dtype=jnp.int32)

        def body(carry, x):
            A, R, lw = carry
            u, cdf, lr, ia, ir, sa, sr, Vk = x
            v = jnp.minimum((cdf[None, :] < u[:, None]).sum(1), Vk - 1)
            lw = lw + lr[v]
            for m in range(2):
                A = A.at[:, sa[m]].add(ia[m][v]); R = R.at[:, sr[m]].add(ir[m][v])
            return (A, R, lw), None

        (A, R, lw), _ = lax.scan(body, (A0, R0, jnp.zeros(N)),
                                 (U.T, tabs["cdf"], tabs["lr"], tabs["ia"], tabs["ir"], tabs["sa"], tabs["sr"],
                                  tabs["Vk"]))
        Ls = a_u * jnp.minimum(A, 4) + r_u * jnp.minimum(R, 1)
        Lt = Ls.sum(1); Li, Lj = Ls[:, pi], Ls[:, pj]
        if target == "expected_loss":
            f = Lt * UNIT
        elif target == "joint_attachment":
            f = ((Li > 0) & (Lj > 0)).astype(jnp.float64)
        elif target == "exceedance":
            f = (Lt > tabs["T"]).astype(jnp.float64)
        elif target == "stop_loss":
            f = jnp.maximum(Lt - tabs["T"], 0.0) * UNIT
        else:
            f = ((Li == F) & (Lj == F)).astype(jnp.float64)
        score = jnp.minimum(Li, Lj).astype(jnp.float64) if target in ("joint_attachment", "joint_exhaustion") \
            else Lt.astype(jnp.float64)
        return {"f": f, "log_w": lw, "score": score, "Lt": Lt, "Li": Li, "Lj": Lj}
    return raw


@functools.lru_cache(maxsize=32)
def _product_kernel(static):
    return jax.jit(_product_raw(static))


@functools.lru_cache(maxsize=32)
def _product_est(static):
    raw = _product_raw(static)
    K = static[2]

    def est(tabs, key, nb, keep):
        U = jax.random.uniform(key, (nb, K), dtype=jnp.float64)
        o = raw(tabs, U)
        g = (jnp.exp(o["log_w"]) * o["f"])[:keep]
        return g.sum(), (g * g).sum()
    return jax.jit(est, static_argnums=(2, 3))


# ------------------------------------------------------------------------------------------------
class JaxBackend:
    name = "jax"

    def __init__(self, device=None):
        devs = jax.devices()
        self.dev = devs[0]
        self.device = f"{self.dev.platform}:{self.dev.id}" if self.dev.platform != "cpu" else "cpu"

    def info(self):
        import platform
        return {"backend": "jax", "device": self.device, "jax": jax.__version__, "jaxlib": __import__("jaxlib").__version__,
                "x64": bool(jax.config.jax_enable_x64), "devices": [str(d) for d in jax.devices()],
                "python": platform.python_version(), "numpy": np.__version__}

    def policy(self, problem, *, cfg=None, theta=None):
        return JaxPolicyHandle(problem, cfg, theta)

    def product(self, problem, *, eta=None, theta=None):
        return JaxProduct(problem, eta, theta)

    def fit(self, problem, budget, *, seed=0, cfg=None, theta0=None, rng=None):
        from dataclasses import replace
        from src.rdpo.train import rdpo_estimate
        cfg = cfg if cfg is not None else default_cfg(problem.target)
        if theta0 is not None:
            cfg = replace(cfg, theta0=np.asarray(theta0, float))
        t0 = time.perf_counter()
        with use_policy_class(JaxPolicy):
            out = rdpo_estimate(problem, int(budget), _make_rng(seed, rng), cfg)
        out["seconds"] = time.perf_counter() - t0
        return out

    def estimate_with(self, problem, theta, budget, *, seed=0, cfg=None, rng=None, policy=None):
        """Estimation only with a fixed policy (see NumpyBackend.estimate_with); rollouts run on the device."""
        t0 = time.perf_counter()
        cfg = cfg if cfg is not None else default_cfg(problem.target)
        pol = policy if policy is not None else self.policy(problem, cfg=cfg, theta=theta)
        rng = _make_rng(seed, rng)

        def draw(n, r, U):
            o = pol.pol.rollout(n, r, U=U)
            return o["w"] * o["f"]
        out = estimate_fixed(draw, problem.K, int(budget), rng, qmc=cfg.qmc, n_scrambles=cfg.n_scrambles)
        out.update({"theta": np.asarray(pol.theta).tolist(), "seconds": time.perf_counter() - t0})
        return out

    def warmup(self, problem, cfg=None, sizes=(256,)):
        """Compile the kernels for the given bucketed sizes (so that later timings are steady-state)."""
        h = self.policy(problem, cfg=cfg)
        t0 = time.perf_counter()
        for s in sizes:
            h.rollout(s, seed=0, record=True)
        return time.perf_counter() - t0
