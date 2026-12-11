"""Exact two-country ADB disaster-risk-bond model (vendored, numpy + scipy only).

Earthquake: compound-Poisson rates fitted to the tier exceedance probabilities, a 25-state
CTMC on (tier steps of country 1, tier steps of country 2) with a shared-event rate, matrix
exponential for one year. Rain: independent/shared Poisson triggers (4-outcome law).
Term: capped convolution of the annual 100-state law.
State s = ((a*5 + b)*2 + r1)*2 + r2.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

N_STATES = 100
STATES = np.array([(a, b, r1, r2) for a in range(5) for b in range(5)
                   for r1 in range(2) for r2 in range(2)])

TARGETS = [
    "term_expected_principal_loss_usd",
    "term_joint_attachment_probability",
    "term_portfolio_loss_exceedance_probability",
    "term_portfolio_stop_loss_usd",
    "term_both_bonds_exhausted_probability",
]


@dataclass(frozen=True)
class Model:
    tails: tuple              # ((4 tiers), (4 tiers))
    cond: tuple               # (Pr(2|1), Pr(1|2))
    m: float = 1.0            # shared-earthquake multiplier
    rain_q: tuple = (0.02, 0.02)
    rain_mult: float = 1.0
    rain_share: float = 0.25
    eq_limit: tuple = (70e6, 70e6)
    rain_limit: tuple = (10e6, 10e6)
    threshold: float = 80e6
    years: int = 3


def compound_poisson_rates(t):
    t1, t2, t3, t4 = t
    p0, p1, p2, p3 = 1 - t1, t1 - t2, t2 - t3, t3 - t4
    if min(p0, p1, p2, p3) <= 0:
        raise ValueError("earthquake exceedance probabilities must be strictly decreasing in (0, 1)")
    Lam = -np.log(p0)
    l1 = p1 / p0
    l2 = p2 / p0 - l1 ** 2 / 2
    l3 = p3 / p0 - l1 * l2 - l1 ** 3 / 6
    l4 = Lam - l1 - l2 - l3
    return np.array([l1, l2, l3, l4]), Lam


def encode(a, b, r1, r2):
    return ((a * 5 + b) * 2 + r1) * 2 + r2


def eq_generator(md):
    lam1, L1 = compound_poisson_rates(md.tails[0])
    lam2, L2 = compound_poisson_rates(md.tails[1])
    w1, w2 = lam1 / L1, lam2 / L2
    c = md.m * 0.5 * (md.cond[0] * L1 + md.cond[1] * L2)
    if c > min(L1, L2) + 1e-15:
        raise ValueError("shared earthquake rate exceeds a country's total rate; lower the multiplier")
    G = np.zeros((25, 25))
    for a in range(5):
        for b in range(5):
            i = a * 5 + b
            for k in range(1, 5):
                G[i, min(a + k, 4) * 5 + b] += (L1 - c) * w1[k - 1]
                G[i, a * 5 + min(b + k, 4)] += (L2 - c) * w2[k - 1]
                for j in range(1, 5):
                    G[i, min(a + k, 4) * 5 + min(b + j, 4)] += c * w1[k - 1] * w2[j - 1]
            G[i, i] -= G[i].sum()
    return G, c


def eq_annual(md):
    G, _ = eq_generator(md)
    return expm(G)[0].reshape(5, 5)


def rain_annual(md):
    mu1, mu2 = (-np.log(1 - q) * md.rain_mult for q in md.rain_q)
    cr = md.rain_share * min(mu1, mu2)
    P00 = np.exp(-(mu1 + mu2 - cr))
    P10 = np.exp(-mu2) - P00
    P01 = np.exp(-mu1) - P00
    P11 = 1 - P00 - P10 - P01
    return np.array([[P00, P01], [P10, P11]])


def annual_distribution(md):
    return np.einsum("ab,rs->abrs", eq_annual(md), rain_annual(md)).reshape(-1)


def _add_table():
    T = np.empty((N_STATES, N_STATES), dtype=np.int64)
    for s, (a, b, r1, r2) in enumerate(STATES):
        for y, (da, db, d1, d2) in enumerate(STATES):
            T[s, y] = encode(min(a + da, 4), min(b + db, 4), min(r1 + d1, 1), min(r2 + d2, 1))
    return T


ADD = _add_table()


def term_distribution(p, years=3):
    dist = np.zeros(N_STATES)
    dist[0] = 1.0
    for _ in range(int(years)):
        dist = np.bincount(ADD.ravel(), weights=(dist[:, None] * p[None, :]).ravel(), minlength=N_STATES)
    return dist


def country_losses(md, states=STATES):
    a, b, r1, r2 = states.T
    L1 = md.eq_limit[0] * a / 4 + md.rain_limit[0] * r1
    L2 = md.eq_limit[1] * b / 4 + md.rain_limit[1] * r2
    return L1, L2


def target_table(md, threshold=None):
    """(5, 100) matrix of target functions over the capped term states."""
    T = md.threshold if threshold is None else threshold
    L1, L2 = country_losses(md)
    L = L1 + L2
    F1, F2 = md.eq_limit[0] + md.rain_limit[0], md.eq_limit[1] + md.rain_limit[1]
    return np.array([
        L,
        ((L1 > 0) & (L2 > 0)).astype(float),
        (L > T).astype(float),
        np.maximum(L - T, 0.0),
        (np.isclose(L1, F1) & np.isclose(L2, F2)).astype(float),
    ])


def exact_targets(md, term_dist, threshold=None):
    f = target_table(md, threshold)
    return {k: float(term_dist @ f[i]) for i, k in enumerate(TARGETS)}


def solve_exact(md):
    p = annual_distribution(md)
    d = term_distribution(p, md.years)
    return p, d, exact_targets(md, d)
