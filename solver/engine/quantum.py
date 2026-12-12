"""Guarded quantum amplitude-estimation stage (Q-RDPO, Algorithm 2 of the proposal), emulated with numpy.

No quantum hardware and no quantum SDK are used. For each target the stage

1. Loading. Builds the amplitude a = mu / M that a state-preparation circuit A would encode. The term
   is loaded year by year in a product-form law q (state independent, so A is a tensor product of
   small exact rotations followed by reversible arithmetic), tilted on the two countries' uncapped
   annual losses: q(y) ~ p(y) exp(eta1 l1(y) + eta2 l2(y)). The path weight w = p/q then depends only
   on the summed losses, A writes g = w f / M in [0, 1] onto one qubit, and M = max over paths of
   w f is computed exactly by enumerating all 100^3 annual paths. (eta1, eta2) is chosen on a grid to
   maximise a (eta = 0 is direct loading, a = mu / max f).
2. Estimation. Runs iterative amplitude estimation (Grinko et al. 2021, Clopper-Pearson variant) on
   that amplitude. A round with k Grover iterations measures '1' with probability sin^2((2k+1) theta),
   a = sin^2 theta: this is the exact output law of the ideal circuit Q^k A, so the counts of A
   applications are exact for the algorithm. Noise: a global depolarising channel with two-qubit error
   p2 and G two-qubit gates per application of A keeps the ideal state with probability
   lam^(2k+1), lam = (1 - p2)^G, and otherwise returns a uniformly random bit. The estimator is not
   told about the noise (unmitigated hardware).
3. Guard. The quantum interval is accepted only if it overlaps the classical RDPO interval; otherwise
   the stage reports the classical value (Algorithm 2, step 6). Nothing here claims an advantage: the
   output says how many applications of A the ideal algorithm needs, how many classical paths reach
   the same half-width, and how fast one application of A would have to be to break even.
"""
import time

import numpy as np
from scipy.stats import beta as beta_dist

from .model import ADD, N_STATES, STATES, TARGETS, target_table

ETA_GRID = np.linspace(0.0, 16.0, 33)     # tilt per unit of a country's full limit
SHOTS = 100
MAX_ROUNDS = 2000
Z95 = 1.959963984540054


# ---------------------------------------------------------------------------------------------- loading
def _paths(md):
    """All 100^3 annual paths, reduced to unique (terminal state, summed loss of country 1, of country 2).
    A country's summed uncapped loss is fixed by its summed tier steps (0..4 per year) and rain triggers (0..1)."""
    a, b, r1, r2 = STATES.T
    F1, F2 = md.eq_limit[0] + md.rain_limit[0], md.eq_limit[1] + md.rain_limit[1]
    l1 = (md.eq_limit[0] * a / 4 + md.rain_limit[0] * r1) / F1       # uncapped annual loss / full limit
    l2 = (md.eq_limit[1] * b / 4 + md.rain_limit[1] * r2) / F2
    R = md.years + 1                                                 # rain-trigger sums 0..years
    E = 4 * md.years + 1                                             # tier-step sums 0..4*years
    c1, c2 = a * R + r1, b * R + r2                                  # per-year increments of the two codes
    s, k1, k2 = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    for _ in range(md.years):
        s = ADD[s[:, None], np.arange(N_STATES)[None, :]].ravel()
        k1 = (k1[:, None] + c1[None, :]).ravel()
        k2 = (k2[:, None] + c2[None, :]).ravel()
    key = (s * (E * R) + k1) * (E * R) + k2
    del s, k1, k2
    key = np.unique(key)
    k2 = key % (E * R)
    k1 = (key // (E * R)) % (E * R)
    s = key // (E * R) ** 2
    u1 = (md.eq_limit[0] * (k1 // R) / 4 + md.rain_limit[0] * (k1 % R)) / F1
    u2 = (md.eq_limit[1] * (k2 // R) / 4 + md.rain_limit[1] * (k2 % R)) / F2
    return l1, l2, s, u1, u2


def _loading(p, f, mu, years, l1, l2, s, u1, u2):
    """Best product-form tilt on the grid: returns (a, M, eta1, eta2, a_direct)."""
    fv = f[s]
    pos = fv > 0
    fv, u1, u2 = fv[pos], u1[pos], u2[pos]
    logf = np.log(fv)
    best = (-1.0, None, 0.0, 0.0)
    a_direct = mu / float(fv.max())
    for e1 in ETA_GRID:
        for e2 in ETA_GRID:
            logz = np.log(float(p @ np.exp(e1 * l1 + e2 * l2)))    # w = exp(years*logz - eta.u)
            logM = float(np.max(logf - e1 * u1 - e2 * u2)) + years * logz
            a = mu * np.exp(-logM)
            if a > best[0]:
                best = (a, float(np.exp(logM)), float(e1), float(e2))
    return best[0], best[1], best[2], best[3], a_direct


# ---------------------------------------------------------------------------------------------- IQAE
def _find_next_k(k, th_l, th_u, up, r=2):
    K_i = 4 * k + 2
    K_max = int(np.floor(np.pi / max(th_u - th_l, 1e-300)))
    K = K_max - (K_max - 2) % 4
    while K >= r * K_i:
        lo, hi = (K * th_l) % (2 * np.pi), (K * th_u) % (2 * np.pi)
        if lo <= np.pi and hi <= np.pi and lo <= hi:
            return (K - 2) // 4, True
        if lo >= np.pi and hi >= np.pi and lo <= hi:
            return (K - 2) // 4, False
        K -= 4
    return k, up


def _cp(n1, n, alpha):
    lo = 0.0 if n1 == 0 else beta_dist.ppf(alpha / 2, n1, n - n1 + 1)
    hi = 1.0 if n1 == n else beta_dist.ppf(1 - alpha / 2, n1 + 1, n - n1)
    return lo, hi


def iqae(a, eps, rng, alpha=0.05, shots=SHOTS, lam=1.0):
    """Iterative amplitude estimation of a to absolute half-width eps (confidence 1 - alpha when lam = 1).
    lam < 1: global depolarising noise per application of A. Returns (estimate, [lo, hi], A calls, max k, rounds)."""
    th = np.arcsin(np.sqrt(a))
    T = int(np.ceil(np.log2(np.pi / (8 * eps)))) + 1
    th_l, th_u, k, up = 0.0, np.pi / 2, 0, True
    n1_acc = n_acc = 0
    calls = kmax = rounds = 0
    while rounds < MAX_ROUNDS and np.sin(th_u) ** 2 - np.sin(th_l) ** 2 > 2 * eps:
        k_new, up = _find_next_k(k, th_l, th_u, up)
        if k_new != k:
            n1_acc = n_acc = 0
        k = k_new
        K = 4 * k + 2
        keep = lam ** (2 * k + 1)
        prob = keep * np.sin((2 * k + 1) * th) ** 2 + (1 - keep) / 2
        n1 = int(rng.binomial(shots, prob))
        n1_acc += n1
        n_acc += shots
        calls += shots * (2 * k + 1)
        kmax, rounds = max(kmax, k), rounds + 1
        a_lo, a_hi = _cp(n1_acc, n_acc, alpha / T)
        if up:
            ph_lo, ph_hi = np.arccos(1 - 2 * a_lo), np.arccos(1 - 2 * a_hi)
        else:
            ph_lo, ph_hi = 2 * np.pi - np.arccos(1 - 2 * a_hi), 2 * np.pi - np.arccos(1 - 2 * a_lo)
        base_l = np.floor(K * th_l / (2 * np.pi)) * 2 * np.pi
        base_u = np.floor(K * th_u / (2 * np.pi)) * 2 * np.pi
        new_l, new_u = (base_l + ph_lo) / K, (base_u + ph_hi) / K
        th_l, th_u = max(th_l, new_l), min(th_u, new_u)
        if th_l > th_u:   # inconsistent rounds (noise): keep a valid, if wrong, bracket
            th_l, th_u = th_u, th_l
    lo, hi = float(np.sin(th_l) ** 2), float(np.sin(th_u) ** 2)
    return 0.5 * (lo + hi), [lo, hi], int(calls), int(kmax), int(rounds)


# ---------------------------------------------------------------------------------------------- stage
def quantum_stage(md, annual, term, exact, rdpo=None, eps_rel=0.01, noise_p2=(0.0, 1e-5, 1e-4, 1e-3),
                  gates_per_a=250, seed=0, threshold=None):
    """Guarded Q-RDPO emulation for the five targets. rdpo: the solver's RDPO block (classical stage and guard)."""
    t0 = time.perf_counter()
    f = target_table(md, threshold)
    l1, l2, s, u1, u2 = _paths(md)
    rng = np.random.default_rng(seed + 7919)
    out = {}
    for i, k in enumerate(TARGETS):
        mu = float(exact[k])
        if mu <= 0:
            out[k] = {"skipped": "exact value is zero"}
            continue
        a, M, e1, e2, a_dir = _loading(annual, f[i], mu, md.years, l1, l2, s, u1, u2)
        # classical paths for the same relative half-width: plain MC (exact variance) and RDPO (this run)
        var_mc = float(term @ f[i] ** 2) - mu * mu
        rho2_mc = var_mc / mu ** 2
        cl = (rdpo or {}).get(k)
        rho2_rdpo = float(cl["paths"] * (cl["stderr"] / cl["value"]) ** 2) if cl and cl["value"] > 0 else None
        sec_per_path = float(cl["seconds"] / cl["paths"]) if cl else None
        runs = []
        for p2 in noise_p2:
            lam = (1.0 - p2) ** gates_per_a
            est, ci, calls, kmax, rounds = iqae(a, eps_rel * a, rng, lam=lam)
            val, ci_mu = est * M, [ci[0] * M, ci[1] * M]
            h_rel = max((ci_mu[1] - ci_mu[0]) / 2 / mu, 1e-300)
            n_mc = Z95 ** 2 * rho2_mc / h_rel ** 2
            n_rdpo = Z95 ** 2 * rho2_rdpo / h_rel ** 2 if rho2_rdpo is not None else None
            r = {"two_qubit_error": p2, "survival_per_A": lam, "value": val, "ci95": ci_mu,
                 "rel_error": abs(val - mu) / mu, "covers_exact": bool(ci_mu[0] <= mu <= ci_mu[1]),
                 "rel_half_width": h_rel, "A_calls": calls, "max_grover_power": kmax, "rounds": rounds,
                 "classical_paths_same_half_width": {"mc": n_mc, "rdpo": n_rdpo}}
            if cl:
                lo, hi = cl["ci95"]
                ok = bool(ci_mu[0] <= hi and lo <= ci_mu[1])
                r["guard"] = "accepted" if ok else "fallback to RDPO"
                r["reported_value"] = val if ok else float(cl["value"])
                r["reported_rel_error"] = abs(r["reported_value"] - mu) / mu
                if n_rdpo:
                    r["break_even_seconds_per_A"] = n_rdpo * sec_per_path / calls
            runs.append(r)
        out[k] = {"amplitude": a, "amplitude_direct_loading": a_dir, "amplitude_gain": a / a_dir,
                  "M": M, "tilt_eta_per_full_limit": [e1, e2],
                  "per_path_rel_variance": {"mc": rho2_mc, "rdpo": rho2_rdpo},
                  "rdpo_seconds_per_path": sec_per_path, "runs": runs}
    return {"definition": ("Q-RDPO guarded amplitude estimation, emulated on CPU (no quantum hardware or SDK): "
                           "product-form tilted loading, amplitude a = mu/M exact from all 100^3 paths, iterative "
                           "amplitude estimation (Clopper-Pearson, 100 shots per round) to relative half-width "
                           f"{eps_rel:g}; noise = global depolarising, {gates_per_a} two-qubit gates per application "
                           "of A; guard = quantum interval must overlap the RDPO interval, else RDPO is reported"),
            "eps_rel": eps_rel, "two_qubit_gates_per_A": gates_per_a, "shots_per_round": SHOTS,
            "targets": out, "seconds": time.perf_counter() - t0}
