"""Earthquake dependence at trigger level: a cat-in-a-box proxy and a ground-motion proxy.

The bond pays on earthquakes whose parameters (magnitude, depth, location) fall in a geographic box ("cat-in-a-box")
and, per public reports, the boxes of the two countries span the border. The boxes, thresholds and depth rules are not
public. We build open proxies and tune each country's attachment so that the annual attachment probability equals the
brief's Table 1 value (3.883% Kyrgyzstan, 3.925% Tajikistan); the shared share is then the share of one country's
triggering events that also trigger the other.

Data: the open catalogue cached in data/real/ (USGS NEIC significant earthquakes M >= 5.5, 1965-2016, from the plotly
datasets mirror; no depth, so intermediate-depth Hindu Kush events cannot be excluded by depth; a variant removes
the Hindu Kush nest by area). Gardner and Knopoff (1974) declustering.

Estimators (all with bootstrap over whole years, 95% percentile intervals):
  * box: spatial fraction P(epicentre in the other box | epicentre in own box, M >= 5.5) under the usual assumption
    that location is independent of magnitude above the completeness (checked by a logistic slope in magnitude, which
    is the `trend` variant), times the Gutenberg-Richter factor for unequal thresholds.  `direct` counts events above
    the tuned thresholds (a handful per country in 52 years, Jeffreys interval) and is reported for comparison.
  * gmpe: catalogue epicentres with magnitudes redrawn from a truncated Gutenberg-Richter law (M 5.5-8.0), median
    peak ground acceleration at each country's population centres from Boore, Joyner and Fumal (1997, Seismol. Res.
    Lett. 68, 128-153; PGA, all mechanisms, Vs30 = 400 m/s; a Western North America relation, applied to Central Asia
    as a stand-in), rupture-distance correction from Wells and Coppersmith (1994, Bull. Seismol. Soc. Am. 84, 974-1002,
    subsurface rupture length); a country triggers when the largest median PGA at its centres exceeds a level tuned to
    the brief's annual probability.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from . import cache as C
from . import rain_grid as RG

TARGET = {"KG": 0.03883, "TJ": 0.03925}          # brief Table 1, attachment (25%) tier, annual
BRIEF_SHARE = {"KG": 0.075, "TJ": 0.074}         # brief: P(other triggers | own triggers)
YEARS = (1965, 2016)
CITIES = {
    "KG": {"Bishkek": (42.87, 74.59), "Osh": (40.53, 72.80), "Jalal-Abad": (40.93, 72.98), "Karakol": (42.49, 78.39),
           "Naryn": (41.43, 75.99)},
    "TJ": {"Dushanbe": (38.56, 68.77), "Khujand": (40.28, 69.62), "Kulob": (37.91, 69.78), "Khorog": (37.49, 71.55),
           "Bokhtar": (37.84, 68.78)}}
HINDU_KUSH_NEST = (35.5, 37.2, 69.5, 72.0)       # lat0, lat1, lon0, lon1: intermediate-depth zone (area proxy for depth)
DESIGNS = ("bbox+0.0", "bbox+0.5", "bbox+1.0", "cities+1.0", "cities+2.0")
PRIMARY = "bbox+0.5"


# ------------------------------------------------------------------------------------------------ catalogue
def load_catalogue(name="usgs_m55_central_asia_wide_1965_2016.csv", decluster=True):
    from src.realdata import eq_check as EQ
    rows = []
    for l in (C.REAL / name).read_text().splitlines():
        if not l or l.startswith(("#", "Date")):
            continue
        d, la, lo, m = l.split(",")
        try:
            t = datetime.strptime(d, "%m/%d/%Y")
        except ValueError:
            t = datetime.fromisoformat(d[:19].replace("Z", ""))
        if YEARS[0] <= t.year <= YEARS[1]:
            rows.append((t, float(la), float(lo), float(m)))
    rows.sort()
    if decluster:
        rows = EQ.decluster(rows)
    return {"year": np.array([r[0].year for r in rows]), "lat": np.array([r[1] for r in rows]),
            "lon": np.array([r[2] for r in rows]), "mag": np.array([r[3] for r in rows]),
            "n_raw": None}


def in_hindu_kush(cat):
    a, b, c, d = HINDU_KUSH_NEST
    return (cat["lat"] >= a) & (cat["lat"] <= b) & (cat["lon"] >= c) & (cat["lon"] <= d)


def subset(cat, keep):
    return {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in cat.items()}


# ------------------------------------------------------------------------------------------------ boxes
_BBOX = None


def country_bbox():
    global _BBOX
    if _BBOX is None:
        _BBOX = {}
        for c, rings in RG.country_polygons().items():
            pts = np.vstack(rings)
            _BBOX[c] = (pts[:, 1].min(), pts[:, 1].max(), pts[:, 0].min(), pts[:, 0].max())
    return _BBOX


def box_members(cat, country, design):
    """Boolean array: epicentre in the country's box under `design`."""
    kind, mar = design.split("+")
    mar = float(mar)
    if kind == "bbox":
        a, b, c, d = country_bbox()[country]
        return (cat["lat"] >= a - mar) & (cat["lat"] <= b + mar) & (cat["lon"] >= c - mar) & (cat["lon"] <= d + mar)
    out = np.zeros(len(cat["lat"]), bool)
    for la, lo in CITIES[country].values():
        out |= (np.abs(cat["lat"] - la) <= mar) & (np.abs(cat["lon"] - lo) <= mar)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def gr_b(mag, w=None, mc=5.5, dm=0.1):
    """Aki-Utsu maximum-likelihood b with binning correction; w = bootstrap weights."""
    w = np.ones_like(mag) if w is None else w
    sel = mag >= mc
    mean = (w[sel] * mag[sel]).sum() / w[sel].sum()
    return math.log10(math.e) / (mean - (mc - dm / 2))


def tuned_threshold(rate55, b, p_target, mc=5.5):
    """Magnitude m with annual probability 1-exp(-rate(M>=m)) = p_target, rate from a Gutenberg-Richter law."""
    lam = -math.log(1 - p_target)
    return mc + math.log10(max(rate55, 1e-12) / lam) / b


def jeffreys(k, n, level=0.95):
    from scipy.stats import beta
    a = (1 - level) / 2
    return (float(beta.ppf(a, k + .5, n - k + .5)), float(beta.ppf(1 - a, k + .5, n - k + .5)))


def _logit_fit(x, y, w, prior_sd=1.0, iters=30):
    """Weighted logistic regression y ~ a + s x with a N(0, prior_sd^2) prior on the slope s (per magnitude unit)."""
    beta_ = np.array([math.log((np.sum(w * y) + .5) / (np.sum(w * (1 - y)) + .5)), 0.0])
    X = np.column_stack([np.ones_like(x), x])
    P = np.diag([0.0, 1.0 / prior_sd ** 2])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta_))
        g = X.T @ (w * (y - p)) - P @ beta_
        H = (X * (w * p * (1 - p))[:, None]).T @ X + P + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta_ = beta_ + step
        if np.abs(step).max() < 1e-8:
            break
    return beta_


def box_estimates(cat, design, w=None):
    """Point estimates for one design (weights w = bootstrap counts per event). Returns a dict."""
    n = len(cat["mag"])
    w = np.ones(n) if w is None else w
    nyr = YEARS[1] - YEARS[0] + 1
    b = gr_b(cat["mag"], w)
    inb = {c: box_members(cat, c, design) for c in ("KG", "TJ")}
    out = {"b": b}
    thr, rate55 = {}, {}
    for c in inb:
        rate55[c] = float((w * inb[c]).sum() / nyr)
        thr[c] = tuned_threshold(rate55[c], b, TARGET[c])
    out["rate_M55"], out["threshold_M"] = rate55, thr
    for c, o in (("KG", "TJ"), ("TJ", "KG")):
        sel = inb[c]
        y = inb[o][sel].astype(float)
        ww = w[sel]
        x = cat["mag"][sel] - 5.5
        frac = float((ww * y).sum() / max(ww.sum(), 1e-12))
        gr = 10 ** (-b * max(0.0, thr[o] - thr[c]))                   # unequal thresholds
        slope_fit = _logit_fit(x, y, ww)
        m_eval = max(thr[c], 5.5) - 5.5
        p_trend = 1 / (1 + math.exp(-(slope_fit[0] + slope_fit[1] * m_eval)))
        # direct count above the tuned thresholds
        hit = sel & (cat["mag"] >= thr[c])
        both = hit & inb[o] & (cat["mag"] >= thr[o])
        out[c] = {"spatial_fraction": frac, "share": min(1.0, frac * gr), "share_trend": min(1.0, p_trend * gr),
                  "trend_slope": float(slope_fit[1]), "n_events_box_M55": float(ww.sum()),
                  "direct_events": float((w * hit).sum()), "direct_shared": float((w * both).sum())}
    return out


def box_analysis(cat, design, B=1000, seed=0):
    est = box_estimates(cat, design)
    rng = np.random.default_rng(seed)
    yrs = np.arange(YEARS[0], YEARS[1] + 1)
    idx = np.searchsorted(yrs, cat["year"])
    draws = {c: {"share": [], "share_trend": []} for c in ("KG", "TJ")}
    thr = {c: [] for c in ("KG", "TJ")}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(yrs), len(yrs)), minlength=len(yrs))
        e = box_estimates(cat, design, cnt[idx].astype(float))
        for c in draws:
            draws[c]["share"].append(e[c]["share"]); draws[c]["share_trend"].append(e[c]["share_trend"])
            thr[c].append(e["threshold_M"][c])
    ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    out = {"design": design, "b": est["b"], "threshold_M": est["threshold_M"], "rate_M55_per_year": est["rate_M55"],
           "threshold_M_ci95": {c: ci(thr[c]) for c in thr}, "bootstrap": B}
    for c in ("KG", "TJ"):
        e = est[c]
        k, n = round(e["direct_shared"]), round(e["direct_events"])
        out[c] = {"share": e["share"], "share_ci95": ci(draws[c]["share"]),
                  "share_trend": e["share_trend"], "share_trend_ci95": ci(draws[c]["share_trend"]),
                  "trend_slope_per_magnitude": e["trend_slope"], "events_in_box_M55": e["n_events_box_M55"],
                  "direct": {"events": n, "shared": k, "jeffreys_ci95": jeffreys(k, n) if n else None}}
    # symmetric summary: mean of the two directions; model multiplier m = share / brief
    brief = 0.5 * (BRIEF_SHARE["KG"] + BRIEF_SHARE["TJ"])
    sym = [0.5 * (a + b) for a, b in zip(draws["KG"]["share"], draws["TJ"]["share"])]
    out["symmetric"] = {"share": 0.5 * (est["KG"]["share"] + est["TJ"]["share"]), "ci95": ci(sym),
                        "m": 0.5 * (est["KG"]["share"] + est["TJ"]["share"]) / brief, "m_ci95": [x / brief for x in ci(sym)],
                        "draws": [float(x) for x in sym]}
    return out


# ------------------------------------------------------------------------------------------------ GMPE proxy
BJF97 = {"b1all": -0.242, "b2": 0.527, "b5": -0.778, "bv": -0.371, "va": 1396.0, "h": 5.57, "vs30": 400.0}


def pga_median(mag, d_epi_km):
    """Median PGA (g), BJF97 all-mechanism form with a rupture-length correction of the distance (see module doc)."""
    L = 10 ** (-2.44 + 0.59 * mag)
    rjb = np.maximum(d_epi_km - 0.25 * L, 0.0)
    r = np.sqrt(rjb ** 2 + BJF97["h"] ** 2)
    return np.exp(BJF97["b1all"] + BJF97["b2"] * (mag - 6.0) + BJF97["b5"] * np.log(r) + BJF97["bv"] * np.log(BJF97["vs30"] / BJF97["va"]))


def _hav(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def gmpe_events(cat, K=300, seed=0, mmax=8.0):
    """Synthetic event set: each catalogue epicentre with K magnitudes from a truncated GR law; returns the
    per-country maximum median PGA array [n_events, K] and the draw of magnitudes (the b-value is set by the caller)."""
    rng = np.random.default_rng(seed)
    return rng.random((len(cat["mag"]), K))


SIGMA_LN = 0.52          # BJF97 PGA total standard deviation (natural log units)
RHO_EVENT = 0.5          # share of the variance that is common to all sites in one event (assumption, tested 0 and 1)


def gmpe_analysis(cat, B=300, K=300, seed=1, sigma=SIGMA_LN, rho=RHO_EVENT):
    nyr = YEARS[1] - YEARS[0] + 1
    n = len(cat["mag"])
    U = gmpe_events(cat, K, seed)
    rng0 = np.random.default_rng(seed + 3)
    eta = rng0.standard_normal((n, K))                        # event term, common to both countries
    eps = {c: rng0.standard_normal((len(CITIES[c]), n, K)) for c in CITIES}      # site terms

    def pga_country(mag_draw):
        out = {}
        for c in ("KG", "TJ"):
            best = np.zeros_like(mag_draw)
            for k, (la, lo) in enumerate(CITIES[c].values()):
                d = _hav(cat["lat"], cat["lon"], la, lo)[:, None]
                z = math.sqrt(rho) * eta + math.sqrt(1 - rho) * eps[c][k]
                best = np.maximum(best, pga_median(mag_draw, d) * np.exp(sigma * z))
            out[c] = best
        return out

    def run(w):
        b = gr_b(cat["mag"], w)
        beta_ = b * math.log(10)
        mag = 5.5 - np.log(1 - U * (1 - math.exp(-beta_ * (8.0 - 5.5)))) / beta_
        pg = pga_country(mag)
        wt = np.repeat(w[:, None], U.shape[1], 1) / U.shape[1]          # each synthetic event carries w/K
        lam_all = w.sum() / nyr                                         # M >= 5.5 event rate (per year)
        res = {}
        lev = {}
        for c in pg:
            v = pg[c].ravel(); ww = wt.ravel()
            o = np.argsort(-v); cs = np.cumsum(ww[o]) / w.sum()          # P(PGA >= v) among M>=5.5 events
            target_p = -math.log(1 - TARGET[c]) / lam_all               # needed exceedance prob among M>=5.5 events
            lev[c] = float(v[o][min(np.searchsorted(cs, target_p), len(v) - 1)])
        trig = {c: pg[c] >= lev[c] for c in pg}
        for c, o in (("KG", "TJ"), ("TJ", "KG")):
            den = (wt * trig[c]).sum()
            res[c] = float((wt * (trig[c] & trig[o])).sum() / den) if den > 0 else float("nan")
        return res, lev, b

    est, lev, b = run(np.ones(n))
    rng = np.random.default_rng(seed + 7)
    yrs = np.arange(YEARS[0], YEARS[1] + 1)
    idx = np.searchsorted(yrs, cat["year"])
    draws = {"KG": [], "TJ": []}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(yrs), len(yrs)), minlength=len(yrs))
        r, _, _ = run(cnt[idx].astype(float))
        draws["KG"].append(r["KG"]); draws["TJ"].append(r["TJ"])
    ci = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]
    sym = [0.5 * (a + b_) for a, b_ in zip(draws["KG"], draws["TJ"])]
    brief = 0.5 * (BRIEF_SHARE["KG"] + BRIEF_SHARE["TJ"])
    return {"model": "BJF97 PGA, Vs30=400, Wells-Coppersmith rupture-length distance correction",
            "sigma_ln": sigma, "event_term_variance_share": rho,
            "pga_level_g": lev, "b": b, "bootstrap": B, "K_magnitudes_per_epicentre": K,
            "KG": {"share": est["KG"], "share_ci95": ci(draws["KG"])}, "TJ": {"share": est["TJ"], "share_ci95": ci(draws["TJ"])},
            "symmetric": {"share": 0.5 * (est["KG"] + est["TJ"]), "ci95": ci(sym), "m": 0.5 * (est["KG"] + est["TJ"]) / brief,
                          "m_ci95": [x / brief for x in ci(sym)], "draws": [float(x) for x in sym]}}


def analyse(B=1000, seed=11, B_gmpe=300):
    cat = load_catalogue()
    cat_nohk = subset(cat, ~in_hindu_kush(cat))
    out = {"catalogue": {"file": "data/real/usgs_m55_central_asia_wide_1965_2016.csv", "years": list(YEARS),
                         "events_declustered": int(len(cat["mag"])), "events_in_hindu_kush_nest": int(in_hindu_kush(cat).sum())},
           "box": {}, "box_no_hindu_kush": {}, "gmpe": None}
    for i, d in enumerate(DESIGNS):
        out["box"][d] = box_analysis(cat, d, B, seed + i)
        out["box_no_hindu_kush"][d] = box_analysis(cat_nohk, d, B, seed + 50 + i)
    out["gmpe"] = gmpe_analysis(cat, B_gmpe, 300, seed + 100)
    out["gmpe_no_hindu_kush"] = gmpe_analysis(cat_nohk, B_gmpe, 300, seed + 200)
    out["gmpe_median_only"] = gmpe_analysis(cat, B_gmpe, 300, seed + 300, sigma=0.0)
    out["gmpe_rho0"] = gmpe_analysis(cat, B_gmpe, 300, seed + 400, rho=0.0)
    out["gmpe_rho1"] = gmpe_analysis(cat, B_gmpe, 300, seed + 500, rho=1.0)
    return out


if __name__ == "__main__":
    import json
    o = analyse()
    for d in DESIGNS:
        s = o["box"][d]
        print(d, {c: (round(s[c]["share"], 3), [round(x, 3) for x in s[c]["share_ci95"]]) for c in ("KG", "TJ")}, s["threshold_M"])
    print(json.dumps({k: o["gmpe"][k] for k in ("pga_level_g", "KG", "TJ")}, indent=1))
