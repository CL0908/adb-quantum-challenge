"""Light samplers on the annual 100-state law: plain Monte Carlo and exponential twisting.

Twisting tilts the annual law by exp(theta * annual_loss), mixed with the untilted law (defensive), and corrects each path with the exact
likelihood ratio, so the estimate stays unbiased for every theta. theta is chosen per target from a
short pilot (charged to the reported time). All estimates carry a normal 95% interval.
"""
import time

import numpy as np

from .model import ADD, TARGETS, annual_distribution, country_losses, target_table

CHUNK = 1 << 17
K_GRID = (0.0, 1.0, 2.0, 3.0, 4.0)


def _draw(rng, cdf, n, years):
    u = rng.random((n, years))
    return np.minimum(np.searchsorted(cdf, u, side="right"), len(cdf) - 1)


def _term_state(idx):
    s = np.zeros(idx.shape[0], dtype=np.int64)
    for y in range(idx.shape[1]):
        s = ADD[s, idx[:, y]]
    return s


class _Acc:
    def __init__(self):
        self.n, self.s1, self.s2 = 0, np.zeros(len(TARGETS)), np.zeros(len(TARGETS))

    def add(self, vals):  # vals (n, 5)
        self.n += vals.shape[0]
        self.s1 += vals.sum(0)
        self.s2 += (vals ** 2).sum(0)

    def result(self):
        mean = self.s1 / self.n
        var = np.maximum(self.s2 / self.n - mean ** 2, 0.0) * self.n / max(self.n - 1, 1)
        return mean, np.sqrt(var / self.n)


def _mixture(p, ell, theta, alpha=0.25):
    """Defensive mixture alpha*p + (1-alpha)*tilted(p): bounded weights keep intervals calibrated."""
    w = p * np.exp(theta * (ell - ell.max()))
    q = w / w.sum()
    mix = alpha * p + (1 - alpha) * q
    return mix, p / mix


def _run(md, p, ell, f, theta, n, seed, years):
    rng = np.random.default_rng(seed)
    if theta == 0.0:
        cdf, ratio = np.cumsum(p), None
    else:
        mix, ratio = _mixture(p, ell, theta)
        cdf = np.cumsum(mix)
    acc, done = _Acc(), 0
    while done < n:
        m = min(CHUNK, n - done)
        idx = _draw(rng, cdf, m, years)
        s = _term_state(idx)
        wgt = np.ones(m) if ratio is None else ratio[idx].prod(1)
        acc.add(f[:, s].T * wgt[:, None])
        done += m
    return acc.result()


def _pack(est, se, exact, n, seconds):
    out = {}
    for i, k in enumerate(TARGETS):
        e, s, x = float(est[i]), float(se[i]), exact[k]
        out[k] = {"value": e, "ci95": [e - 1.96 * s, e + 1.96 * s], "stderr": s,
                  "rel_error": abs(e - x) / x if x else float("nan"),
                  "paths": int(n), "seconds": float(seconds)}
    return out


def compare(md, exact, paths=16384, seed=0, threshold=None):
    """Return {"mc": {target: stats}, "twist": {...}, "twist_theta_k": {...}}."""
    p = annual_distribution(md)
    L1, L2 = country_losses(md)
    ell = L1 + L2
    f = target_table(md, threshold)
    T = md.threshold if threshold is None else threshold
    scale = max(T, 1.0)
    years = md.years

    t0 = time.perf_counter()
    est, se = _run(md, p, ell, f, 0.0, paths, seed, years)
    mc = _pack(est, se, exact, paths, time.perf_counter() - t0)

    t0 = time.perf_counter()
    pilot_n = max(1024, paths // 8)
    score = np.full((len(K_GRID), len(TARGETS)), np.inf)
    for g, k in enumerate(K_GRID):
        est_p, se_p = _run(md, p, ell, f, k / scale, pilot_n, seed + 1000 + g, years)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(est_p > 0, se_p / est_p, np.inf)
        score[g] = rel
    best = score.argmin(0)
    cache, est, se, ks = {}, np.zeros(len(TARGETS)), np.zeros(len(TARGETS)), {}
    for i, k in enumerate(TARGETS):
        g = int(best[i])
        if g not in cache:
            cache[g] = _run(md, p, ell, f, K_GRID[g] / scale, paths, seed + 1, years)
        est[i], se[i] = cache[g][0][i], cache[g][1][i]
        ks[k] = K_GRID[g]
    tw = _pack(est, se, exact, paths, time.perf_counter() - t0)
    return {"mc": mc, "twist": tw, "twist_theta_k": ks}
