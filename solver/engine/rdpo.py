"""RDPO-lite: a learned, state-dependent importance sampler for the two-country term (numpy + scipy only).

A scenario is three annual draws x_t from the annual 100-state law p, accumulated with capping (ADD).
The zero-variance sampler is the Doob transform q*(x | s) = p(x) V_{t+1}(s + x) / V_t(s). RDPO learns it
as a soft-value policy

    q_t(x | s) = (1 - alpha) * softmax_x( log p(x) + theta_t . [phi(s + x) - phi(s)] ) + alpha * p(x),

with one parameter vector per year t and compact features phi (country tier indicators, rain triggers,
joint indicators, target progress). theta is fitted by multilevel cross-entropy (weighted maximum
likelihood, concave in theta) inside the path budget; the defensive mixture bounds every per-year
likelihood ratio by 1/alpha. The final estimate uses a fixed policy on fresh paths, so it is unbiased, and
all training paths and time are charged.
"""
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t

from .model import ADD, N_STATES, STATES, TARGETS, annual_distribution, country_losses, target_table

ALPHA = 0.10       # defensive share: every per-year likelihood ratio <= 1/ALPHA
RHO = 0.1          # elite fraction for the multilevel schedule
MIN_ELITE = 20
RIDGE = 1e-3


def _features(md, threshold):
    a, b, r1, r2 = STATES.T
    L1, L2 = country_losses(md)
    L = L1 + L2
    lmax = float(L.max())
    cols = [(a >= k) for k in range(1, 5)] + [r1 == 1] + [(b >= k) for k in range(1, 5)] + [r2 == 1]
    cols += [(L1 > 0) & (L2 > 0), (a == 4) & (b == 4), (r1 == 1) & (r2 == 1), L > threshold,
             np.maximum(L - threshold, 0.0) / max(lmax - threshold, 1.0), L / lmax]
    return np.stack([np.asarray(c, dtype=float) for c in cols], axis=1)        # (100, d)


def _scores(md, threshold):
    """Multilevel score per target (larger = closer to the event); None = fit on f directly."""
    L1, L2 = country_losses(md)
    F1, F2 = md.eq_limit[0] + md.rain_limit[0], md.eq_limit[1] + md.rain_limit[1]
    return {
        "term_expected_principal_loss_usd": None,
        "term_joint_attachment_probability": None,
        "term_portfolio_loss_exceedance_probability": L1 + L2,
        # same schedule as the exceedance probability (stop-loss pays only above the threshold); the last fit is on
        # the excess itself. Fitting on the excess from the start sees ~1% non-zero paths and was 2x worse than twisting
        "term_portfolio_stop_loss_usd": L1 + L2,
        # total shortfall to joint exhaustion: one more trigger in either country is progress (a min() of the two
        # ratios is flat once both earthquake sub-limits are paid, and the schedule then stalls)
        "term_both_bonds_exhausted_probability": 1.0 - ((F1 - L1) + (F2 - L2)) / (F1 + F2),
    }


class _Policy:
    def __init__(self, p, D, years):
        self.p, self.logp, self.D, self.years = p, np.log(np.maximum(p, 1e-300)), D, years
        self.theta = np.zeros((years, D.shape[2]))

    def tables(self):
        """Per year: (tilted softmax P_t, mixture Q_t), each (100 states, 100 outcomes)."""
        out = []
        for t in range(self.years):
            logit = self.logp[None, :] + self.D @ self.theta[t]
            logit -= logit.max(1, keepdims=True)
            P = np.exp(logit)
            P /= P.sum(1, keepdims=True)
            out.append((P, (1 - ALPHA) * P + ALPHA * self.p[None, :]))
        return out

    def sample(self, n, rng):
        tabs = self.tables()
        s = np.zeros(n, dtype=np.int64)
        logw = np.zeros(n)
        S, X = np.empty((self.years, n), dtype=np.int64), np.empty((self.years, n), dtype=np.int64)
        for t, (_, Q) in enumerate(tabs):
            cdf = np.cumsum(Q, axis=1)
            u = rng.random(n) * cdf[:, -1][s]
            x = np.minimum((cdf[s] < u[:, None]).sum(1), N_STATES - 1)
            logw += self.logp[x] - np.log(Q[s, x])
            S[t], X[t] = s, x
            s = ADD[s, x]
        return s, np.exp(logw), S, X

    def fit(self, S, X, c):
        """Weighted cross-entropy: maximise sum_i c_i sum_t log P_t(x_ti | s_ti) over theta (concave)."""
        yrs, d = self.years, self.D.shape[2]
        W = np.zeros((yrs, N_STATES, N_STATES))
        for t in range(yrs):
            np.add.at(W[t], (S[t], X[t]), c)
        tot = W.sum()
        if tot <= 0:
            return
        W /= tot
        Wrow = W.sum(2)                                                    # (yrs, 100)
        WD = np.einsum("tsx,sxd->td", W, self.D)

        def obj(flat):
            th = flat.reshape(yrs, d)
            val, grad = RIDGE * 0.5 * (flat @ flat), RIDGE * th.copy()
            for t in range(yrs):
                logit = self.logp[None, :] + self.D @ th[t]
                m = logit.max(1, keepdims=True)
                lse = (m[:, 0] + np.log(np.exp(logit - m).sum(1)))
                P = np.exp(logit - lse[:, None])
                val -= (W[t] * logit).sum() - Wrow[t] @ lse
                grad[t] -= WD[t] - np.einsum("s,sx,sxd->d", Wrow[t], P, self.D)
            return val, grad.ravel()

        res = minimize(obj, self.theta.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        self.theta = res.x.reshape(yrs, d)


N_BATCHES = 16
FIT_ESS = 0.25     # at the target level, keep refitting until the batch's weight ESS is >= this share of the batch


def _ess(y):
    s2 = float((y ** 2).sum())
    return float(y.sum()) ** 2 / s2 if s2 > 0 else 0.0


def _estimate(w, fv):
    """Mean of w*f with a conservative 95% interval (wider of batch-means Student-t and i.i.d. normal)."""
    y = w * fv
    n = len(y)
    mean = float(y.mean())
    nb = min(N_BATCHES, n)
    bm = np.array([b.mean() for b in np.array_split(y, nb)])
    se_b = float(bm.std(ddof=1) / np.sqrt(nb)) if nb > 1 else float("nan")
    se_i = float(y.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    # conservative: the wider of a batch-means t interval and the i.i.d. normal interval
    # (coverage 94-99% per target over 150 runs; batch-means alone 91-98%)
    half = max(float(student_t.ppf(0.975, nb - 1)) * se_b, 1.96 * se_i)
    se = max(se_b, se_i)
    ess = float(y.sum() ** 2 / (y ** 2).sum()) if (y ** 2).sum() > 0 else 0.0
    return mean, se, half, ess


def fit_and_estimate(md, exact, paths=16384, seed=0, threshold=None):
    """RDPO-lite per target inside a total budget of `paths` simulated terms (training charged)."""
    T = md.threshold if threshold is None else threshold
    p = annual_distribution(md)
    phi = _features(md, T)
    D = phi[ADD] - phi[:, None, :]                                          # (100, 100, d)
    f = target_table(md, T)
    scores = _scores(md, T)
    batch = max(1000, paths // 16)
    out = {}
    for i, k in enumerate(TARGETS):
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + 7919 * (i + 1))
        pol = _Policy(p, D, md.years)
        used, sc = 0, scores[k]
        reached = sc is None
        for _ in range(8):
            if used + batch > paths // 2:
                break
            s, w, S, X = pol.sample(batch, rng)
            used += batch
            if sc is None:
                c = w * f[i][s]
            else:
                v = sc[s]
                target_level = 1.0 if k == "term_both_bonds_exhausted_probability" else np.nextafter(T, np.inf)
                pos = np.sort(v[v > 0])[::-1]
                if pos.size == 0:
                    break
                # elite level: the (1 - RHO) quantile, or higher if a higher level still has MIN_ELITE paths
                # (scores are discrete; without this the schedule stalls on a level most paths already reach)
                gamma = max(float(np.quantile(v, 1 - RHO)), float(pos[min(MIN_ELITE, pos.size) - 1]))
                gamma = min(gamma, target_level)
                c = w * (f[i][s] if gamma >= target_level else (v >= gamma).astype(float))
                if gamma >= target_level:
                    # stop only once a batch at the target level has well-spread weights: a fit dominated by a few
                    # heavy paths can miss part of the event (seen as ESS ~10 and a 95% error on 1 seed in 50)
                    if reached and _ess(c) >= FIT_ESS * batch:
                        pol.fit(S, X, c)
                        break
                    reached = True
            if c.sum() <= 0:
                break
            pol.fit(S, X, c)
            if sc is None and used >= 2 * batch:
                break
        n_final = paths - used
        s, w, _, _ = pol.sample(n_final, rng)
        mean, se, half, ess = _estimate(w, f[i][s])
        x = exact[k]
        out[k] = {"value": mean, "ci95": [max(mean - half, 0.0), mean + half], "ci_method": f"max(batch-means t({N_BATCHES - 1}), iid normal)",
                  "stderr": se,
                  "rel_error": abs(mean - x) / x if x else float("nan"), "paths": int(paths),
                  "training_paths": int(used), "ess": ess, "interval_reliable": bool(ess >= 100),
                  "level_reached": bool(reached), "seconds": time.perf_counter() - t0}
    return out
