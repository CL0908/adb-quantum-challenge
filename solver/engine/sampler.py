"""Light samplers on the annual 100-state law: plain Monte Carlo and exponential twisting (RDPO is in rdpo.py).

Twisting tilts the annual law by exp(theta * annual_loss), mixed with the untilted law (defensive), and corrects each path with the exact
likelihood ratio, so the estimate stays unbiased for every theta. theta is chosen per target from a
short pilot (charged to the reported time). Plain Monte Carlo frequencies carry a Wilson 95% interval; weighted
estimates carry a normal interval plus the effective sample size of w*f and a reliability flag (ESS >= 100):
a single tilt of the total loss is not built for joint events, and its interval can then be too narrow.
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
        with np.errstate(divide="ignore", invalid="ignore"):
            ess = np.where(self.s2 > 0, self.s1 ** 2 / self.s2, 0.0)   # effective sample size of w*f
        return mean, np.sqrt(var / self.n), ess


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


INDICATOR = {"term_joint_attachment_probability", "term_portfolio_loss_exceedance_probability",
             "term_both_bonds_exhausted_probability"}


def _wilson(phat, n, z=1.96):
    """Wilson score interval for a plain Monte Carlo frequency (never below 0, never empty at 0 hits)."""
    den = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / den
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return [float(max(centre - half, 0.0)), float(min(centre + half, 1.0))]


def _pack(est, se, exact, n, seconds, ess=None, plain=False):
    out = {}
    for i, k in enumerate(TARGETS):
        e, s, x = float(est[i]), float(se[i]), exact[k]
        if plain and k in INDICATOR:
            ci, kind = _wilson(e, n), "wilson"
        else:
            ci, kind = [max(e - 1.96 * s, 0.0), e + 1.96 * s], "normal"
        out[k] = {"value": e, "ci95": ci, "ci_method": kind, "stderr": s,
                  "rel_error": abs(e - x) / x if x else float("nan"),
                  "paths": int(n), "seconds": float(seconds)}
        if ess is not None:
            out[k]["ess"] = float(ess[i])
            out[k]["interval_reliable"] = bool(ess[i] >= 100)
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
    est, se, _ = _run(md, p, ell, f, 0.0, paths, seed, years)
    mc = _pack(est, se, exact, paths, time.perf_counter() - t0, plain=True)

    t0 = time.perf_counter()
    pilot_n = max(1024, paths // 8)
    score = np.full((len(K_GRID), len(TARGETS)), np.inf)
    for g, k in enumerate(K_GRID):
        est_p, se_p, _ = _run(md, p, ell, f, k / scale, pilot_n, seed + 1000 + g, years)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(est_p > 0, se_p / est_p, np.inf)
        score[g] = rel
    best = score.argmin(0)
    cache, est, se, ess, ks = {}, np.zeros(len(TARGETS)), np.zeros(len(TARGETS)), np.zeros(len(TARGETS)), {}
    for i, k in enumerate(TARGETS):
        g = int(best[i])
        if g not in cache:
            cache[g] = _run(md, p, ell, f, K_GRID[g] / scale, paths, seed + 1, years)
        est[i], se[i], ess[i] = cache[g][0][i], cache[g][1][i], cache[g][2][i]
        ks[k] = K_GRID[g]
    tw = _pack(est, se, exact, paths, time.perf_counter() - t0, ess=ess)
    return {"mc": mc, "twist": tw, "twist_theta_k": ks}
