"""Rain dependence at trigger level from gridded daily precipitation.

Public reports describe the bond's rain cover as a parametric index: gridded daily rainfall (snow-adjusted) summed
over a rolling window of up to 21 days, compared with a level of about 1-in-50-year annual exceedance, per country.
Neither the grid, the snow adjustment, the weights nor the level definition is public; this module builds the closest
open proxy and states every choice.

Sources (open, no registration; both on the AWS Open Data programme):
  * GPCP Daily CDR v1.3, 1 degree, 1996-10-01 onward (NOAA, University of Maryland); licence: no constraints on use.
    https://noaa-cdr-precip-gpcp-daily-pds.s3.amazonaws.com
  * PERSIANN-CDR v1r1, 0.25 degree, 1983-01-01 onward, 60S-60N (NOAA, UC Irvine CHRS); licence: no constraints on use.
    https://noaa-cdr-precip-persiann-pds.s3.amazonaws.com
  * Stations (comparison): NOAA GHCN-Daily via the cached files in data/real/ghcn (src/realdata/rain_check.py).

Choices (all stated in docs/phase2/DATA.md):
  * Country index on day t: area-weighted mean over the country's grid cells of the sum of daily rainfall over days
    t-20..t (21 days).  Weights: cos(latitude) x share of the cell inside the country polygon; a cell that straddles
    the border is given to the country holding most of it (`assign="majority"`, default) or split (`"fractional"`).
    Variant: maximum over cells.  Snow adjustment is not available (no temperature or snow product used): the index
    counts all precipitation; a warm-season variant (Apr-Sep) is reported as a sensitivity.
  * Level: the annual-maximum 21-day index is fitted by a GEV (maximum likelihood) per country; the level of annual
    exceedance probability q is its (1-q) quantile.
  * An event of a country is a run of exceedance days (runs closer than 21 days are merged); it is shared when the
    other country's index exceeds its own level of the same q within +-k days of the event (default k = 10).
  * Because the record (29 or 43 years) holds fewer than one 1-in-50 event, the share at q = 0.02 is obtained by
    extrapolating share(q) = c q^g (the Ledford-Tawn power law for conditional exceedance) fitted by binomial
    likelihood to the empirical shares at q in {0.5..0.05}; intervals come from a bootstrap over whole years.
"""
from __future__ import annotations

import io
import json
import math
import threading
from pathlib import Path

import numpy as np

from . import cache as C

GPCP_URL = "https://noaa-cdr-precip-gpcp-daily-pds.s3.amazonaws.com"
PERSIANN_URL = "https://noaa-cdr-precip-persiann-pds.s3.amazonaws.com"
GPCP_NPZ = C.DATA / "gpcp_daily_kgtj_box.npz"
PERSIANN_NPZ = C.DATA / "persiann_daily_kgtj_cells.npz"
WINDOW = 21


# --------------------------------------------------------------------------------------------- geometry
def country_polygons():
    gj = json.loads((C.REAL / "kg_tj_boundaries.geojson").read_text())
    polys = {}
    for f in gj["features"]:
        g = f["geometry"]
        rings = [p[0] for p in g["coordinates"]] if g["type"] == "MultiPolygon" else [g["coordinates"][0]]
        polys[f["properties"]["ISO3166-1-Alpha-2"]] = [np.array(r) for r in rings]
    return polys


def inside_fraction(lat_edges, lon_edges, rings, n=6):
    """Fraction of each cell (given as edge arrays [nlat+1], [nlon+1]) inside the polygon, by n x n sub-sampling."""
    from matplotlib.path import Path as MPath
    la = (lat_edges[:-1, None] + (np.arange(n) + 0.5) / n * np.diff(lat_edges)[:, None]).ravel()
    lo = (lon_edges[:-1, None] + (np.arange(n) + 0.5) / n * np.diff(lon_edges)[:, None]).ravel()
    pts = np.array([(x, y) for y in la for x in lo])
    inside = np.zeros(len(pts), bool)
    for r in rings:
        inside |= MPath(r).contains_points(pts)
    return inside.reshape(len(la), len(lo)).reshape(len(lat_edges) - 1, n, len(lon_edges) - 1, n).mean(axis=(1, 3))


def cell_weights(lat_c, lon_c, assign="majority"):
    """{country: weight matrix [nlat, nlon]} (sums to 1 per country). See module docstring for `assign`."""
    dlat, dlon = abs(lat_c[1] - lat_c[0]), abs(lon_c[1] - lon_c[0])
    le = np.append(lat_c - dlat / 2, lat_c[-1] + dlat / 2) if lat_c[1] > lat_c[0] else None
    if le is None:                                 # descending latitudes
        le = np.append(lat_c + dlat / 2, lat_c[-1] - dlat / 2)
        le = le[::-1]
        flip = True
    else:
        flip = False
    lo_e = np.append(lon_c - dlon / 2, lon_c[-1] + dlon / 2)
    polys = country_polygons()
    frac = {c: inside_fraction(le, lo_e, polys[c]) for c in ("KG", "TJ")}
    if flip:
        frac = {c: f[::-1] for c, f in frac.items()}
    if assign == "majority":
        win = frac["KG"] >= frac["TJ"]
        frac = {"KG": np.where(win, frac["KG"], 0.0) * (frac["KG"] >= 0.5),
                "TJ": np.where(~win, frac["TJ"], 0.0) * (frac["TJ"] >= 0.5)}
        # a cell that is mostly inside one country is used with weight 1 (shape of the border is below its resolution)
        frac = {c: (f > 0).astype(float) for c, f in frac.items()}
    w = {}
    for c, f in frac.items():
        x = f * np.cos(np.radians(lat_c))[:, None]
        w[c] = x / x.sum()
    return w


# --------------------------------------------------------------------------------------------- fetching
_NC_LOCK = threading.Lock()      # the HDF5 library is not thread-safe: download in parallel, parse one file at a time


def _nc_from_bytes(raw):
    import netCDF4
    return netCDF4.Dataset("mem.nc", memory=raw)


def _dates(first, last):
    import datetime as dt
    d0, d1 = dt.date.fromisoformat(first), dt.date.fromisoformat(last)
    return [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]


def fetch_gpcp(first="1996-10-01", last="2026-06-30", workers=12):
    """Download daily GPCP files (about 0.3 MB each, global), keep the study box, cache a small NPZ."""
    days = _dates(first, last)
    lat0, lat1, lon0, lon1 = *C.BOX["lat"], *C.BOX["lon"]

    def one(d):
        key = f"data/{d.year}/gpcp_v01r03_daily_d{d:%Y%m%d}_c"
        # the creation stamp in the file name varies; list the day's key once
        lst = C.http_get(f"{GPCP_URL}/?list-type=2&max-keys=1&prefix={key}").decode()
        if "<Key>" not in lst:
            return d, None
        k = lst.split("<Key>")[1].split("</Key>")[0]
        raw = C.http_get(f"{GPCP_URL}/{k}")
        with _NC_LOCK:
            nc = _nc_from_bytes(raw)
            lab, lob = np.array(nc["lat_bounds"][:]), np.array(nc["lon_bounds"][:])
            latc, lonc = lab.mean(1), lob.mean(1)
            i = np.where((latc > lat0) & (latc < lat1))[0]
            j = np.where((lonc > lon0) & (lonc < lon1))[0]
            x = np.array(nc["precip"][0, i[0]:i[-1] + 1, j[0]:j[-1] + 1].filled(np.nan), dtype=np.float32)
            nc.close()
        x[x < 0] = np.nan
        return d, (latc[i], lonc[j], x)

    res = C.parallel(one, days, workers)
    ok = [(d, v) for d, v in res if v is not None]
    latc, lonc = ok[0][1][0], ok[0][1][1]
    pr = np.stack([v[2] for _, v in ok]).astype(np.float16)
    dates = np.array([int(f"{d:%Y%m%d}") for d, _ in ok], np.int32)
    meta = {"source": GPCP_URL, "product": "GPCP Daily CDR v01r03, 1 degree, mm/day",
            "licence": "NOAA CDR; no constraints on data access or use",
            "citation": "Adler et al. 2017, GPCP Daily Analysis C-ATBD; Huffman et al. 2001, GPCP 1DD",
            "box": C.BOX, "n_days": int(len(dates)), "missing_days": int(len(days) - len(ok))}
    C.save_npz(GPCP_NPZ, meta, dates=dates, lat=latc, lon=lonc, pr=pr)
    return meta


def fetch_persiann(first="1983-01-01", last="2026-06-30", workers=12):
    """Download daily PERSIANN-CDR files (about 1 MB each, 60S-60N), keep the cells inside Kyrgyzstan and Tajikistan."""
    days = _dates(first, last)
    state = {}

    def one(d):
        try:
            lst = C.http_get(f"{PERSIANN_URL}/?list-type=2&max-keys=1&prefix=data/{d.year}/PERSIANN-CDR_v01r01_{d:%Y%m%d}_c").decode()
            if "<Key>" not in lst:
                return d, None
            k = lst.split("<Key>")[1].split("</Key>")[0]
            raw = C.http_get(f"{PERSIANN_URL}/{k}")
        except Exception:                                  # noqa: BLE001
            return d, None
        with _NC_LOCK:
            nc = _nc_from_bytes(raw)
            if "idx" not in state:
                lat, lon = np.array(nc["lat"][:]), np.array(nc["lon"][:])
                la = np.where((lat > C.BOX["lat"][0]) & (lat < C.BOX["lat"][1]))[0]
                lo = np.where((lon > C.BOX["lon"][0]) & (lon < C.BOX["lon"][1]))[0]
                state["idx"] = (la, lo, lat[la], lon[lo])
            la, lo = state["idx"][0], state["idx"][1]
            x = np.asarray(nc["precipitation"][0, lo[0]:lo[-1] + 1, la[0]:la[-1] + 1].filled(np.nan).T, np.float32)
            nc.close()
        return d, x

    res = C.parallel(one, days, workers)
    ok = [(d, v) for d, v in res if v is not None]
    la, lo, latc, lonc = state["idx"]
    w = cell_weights(latc, lonc, "majority")
    keep = {c: np.argwhere(w[c] > 0) for c in w}
    cells = np.concatenate([keep["KG"], keep["TJ"]])
    cc = np.array([0] * len(keep["KG"]) + [1] * len(keep["TJ"]), np.int8)           # 0 = KG, 1 = TJ
    X = np.stack([v for _, v in ok])                                                   # [T, lat, lon]
    vals = X[:, cells[:, 0], cells[:, 1]]
    q = np.where(np.isfinite(vals), np.clip(np.round(vals * 100), 0, 65534), 65535).astype(np.uint16)
    meta = {"source": PERSIANN_URL, "product": "PERSIANN-CDR v01r01, 0.25 degree, mm/day stored in 0.01 mm (65535 = missing)",
            "licence": "NOAA CDR; no constraints on data access or use",
            "citation": "Ashouri et al. 2015, Bull. Amer. Meteor. Soc. 96, 69-83, doi:10.1175/BAMS-D-13-00068.1",
            "box": C.BOX, "n_days": len(ok), "missing_days": len(days) - len(ok),
            "cells": "grid cells whose centre is inside the KG or TJ polygon (data/real/kg_tj_boundaries.geojson)"}
    C.save_npz(PERSIANN_NPZ, meta, dates=np.array([int(f"{d:%Y%m%d}") for d, _ in ok], np.int32),
               lat=latc[cells[:, 0]], lon=lonc[cells[:, 1]], country=cc, pr=q)
    return meta


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "gpcp"
    print(json.dumps((fetch_gpcp if which == "gpcp" else fetch_persiann)(*sys.argv[2:]), indent=1))


# =============================================================================================== analysis
LEVELS = (0.5, 0.33, 0.2, 0.14, 0.1, 0.07, 0.05)      # annual exceedance probabilities used to measure the share
TRIGGER_Q = 0.02                                       # 1-in-50 years
GAP = 21                                               # runs of exceedance days closer than this are one event


def load_cells(source="gpcp", assign="majority"):
    """dates (datetime64[D]) and, per country, (cell array [T, n] in mm/day with NaN gaps, normalised weights [n])."""
    if source == "gpcp":
        meta, z = C.load_npz(GPCP_NPZ)
        pr = z["pr"].astype(np.float32)
        w = cell_weights(z["lat"], z["lon"], assign)
        out = {}
        for c in w:
            m = w[c].ravel() > 0
            out[c] = (pr.reshape(len(pr), -1)[:, m], w[c].ravel()[m] / w[c].ravel()[m].sum())
    else:
        meta, z = C.load_npz(PERSIANN_NPZ)
        pr = z["pr"].astype(np.float32)
        pr[pr == 65535] = np.nan
        pr /= 100.0
        out = {}
        for k, c in enumerate(("KG", "TJ")):
            m = z["country"] == k
            wt = np.cos(np.radians(z["lat"][m]))
            out[c] = (pr[:, m], wt / wt.sum())
    d = z["dates"]
    dates = np.array([f"{x // 10000:04d}-{x // 100 % 100:02d}-{x % 100:02d}" for x in d], dtype="datetime64[D]")
    return dates, out, meta


def _full_calendar(dates, arrs):
    """Reindex to a gap-free daily calendar (NaN where a day is missing)."""
    cal = np.arange(dates[0], dates[-1] + 1, dtype="datetime64[D]")
    pos = (dates - dates[0]).astype(int)
    out = []
    for a in arrs:
        b = np.full((len(cal),) + a.shape[1:], np.nan, np.float32)
        b[pos] = a
        out.append(b)
    return cal, out


def rolling_sum(x, window=WINDOW, min_valid=0.85):
    """Rolling sum over `window` days along axis 0 of the window ending on each day; days with fewer than
    min_valid x window valid values give NaN; gaps are filled by the mean of the valid days in the window."""
    ok = np.isfinite(x)
    s = np.cumsum(np.where(ok, x, 0.0), axis=0, dtype=np.float64)
    n = np.cumsum(ok, axis=0, dtype=np.float64)
    s = np.concatenate([np.zeros((1,) + x.shape[1:]), s]); n = np.concatenate([np.zeros((1,) + x.shape[1:]), n])
    sw = s[window:] - s[:-window]; nw = n[window:] - n[:-window]
    out = np.full(x.shape, np.nan, np.float64)
    out[window - 1:] = np.where(nw >= min_valid * window, sw * window / np.maximum(nw, 1), np.nan)
    return out


def build_index(source="gpcp", agg="mean", assign="majority", window=WINDOW):
    """Country trigger index per day: {'KG': array, 'TJ': array} on a daily calendar, plus the dates and metadata."""
    dates, cells, meta = load_cells(source, assign)
    cal, arrs = _full_calendar(dates, [cells["KG"][0], cells["TJ"][0]])
    idx = {}
    for c, a in zip(("KG", "TJ"), arrs):
        w = cells[c][1]
        if agg == "mean":
            idx[c] = rolling_sum(np.nansum(a * w, axis=1) / np.where(np.isfinite(a).any(1), 1, np.nan), window)
        else:                                         # maximum over cells of the 21-day sum
            idx[c] = np.nanmax(rolling_sum(a, window), axis=1)
    return cal, idx, meta


def annual_blocks(cal, idx, season=None, first_year=None, last_year=None):
    """Split into calendar-year blocks of both indices; years with fewer than 330 valid days (or incomplete) are dropped."""
    yrs = cal.astype("datetime64[Y]").astype(int) + 1970
    mon = cal.astype("datetime64[M]").astype(int) % 12 + 1
    blocks = {}
    for y in np.unique(yrs):
        if (first_year and y < first_year) or (last_year and y > last_year):
            continue
        m = yrs == y
        if m.sum() < 360:
            continue
        a = {c: idx[c][m].copy() for c in idx}
        if season is not None:
            sm = np.isin(mon[m], season)
            for c in a:
                a[c][~sm] = np.nan
        if min(np.isfinite(a[c]).sum() for c in a) < (330 if season is None else 150):
            continue
        blocks[int(y)] = a
    return blocks


def gev_levels(annual_max, qs, kappa_range=(-0.3, 0.1)):
    """Levels of annual exceedance probability q from a GEV fitted by L-moments (Hosking, Wallis and Wood 1985),
    shape clipped to xi in [-0.1, 0.3] (kappa = -xi) because 29-43 annual maxima cannot pin the shape down."""
    from math import gamma, log
    x = np.sort(np.asarray(annual_max, float))
    n = len(x)
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = ((i - 1) / (n - 1) * x).mean()
    b2 = ((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x).mean()
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    t3 = l3 / l2
    z = 2 / (3 + t3) - log(2) / log(3)
    k = float(np.clip(7.8590 * z + 2.9554 * z * z, *kappa_range))
    if abs(k) < 1e-6:
        k = 1e-6
    alpha = l2 * k / ((1 - 2 ** (-k)) * gamma(1 + k))
    xi = l1 + alpha * (gamma(1 + k) - 1) / k
    return {q: float(xi + alpha / k * (1 - (-log(1 - q)) ** k)) for q in qs}


def _clusters(exc):
    """Start/end indices of events (exceedance days merged when closer than GAP days) in a padded stitched boolean array."""
    d = np.flatnonzero(exc)
    if d.size == 0:
        return np.array([], int), np.array([], int)
    br = np.flatnonzero(np.diff(d) >= GAP)
    starts = np.concatenate([[d[0]], d[br + 1]]); ends = np.concatenate([d[br], [d[-1]]])
    return starts, ends


def share_counts(blocks, years, thr, k=10):
    """(events of the rarer country, shared events) per level for the chosen years (with repetition allowed)."""
    pad = np.full(GAP + 2 * k + 5, np.nan)
    X = np.concatenate([np.concatenate([blocks[y]["KG"], pad]) for y in years])
    Y = np.concatenate([np.concatenate([blocks[y]["TJ"], pad]) for y in years])
    res = {}
    for q, (ux, uy) in thr.items():
        ex, ey = X > ux, Y > uy
        out = {}
        for nm, a, b in (("KG", ex, ey), ("TJ", ey, ex)):
            s, e = _clusters(a)
            cs = np.concatenate([[0], np.cumsum(b)])
            lo, hi = np.clip(s - k, 0, len(b)), np.clip(e + k + 1, 0, len(b))
            out[nm] = (len(s), int(((cs[hi] - cs[lo]) > 0).sum()))
        rare = "KG" if out["KG"][0] <= out["TJ"][0] else "TJ"
        res[q] = (out[rare][0], out[rare][1], out["KG"][0], out["TJ"][0])
    return res


def fit_share_curve(levels, kk, nn):
    """MLE of s(q) = expit(a + g ln q), g in [0, 3], by binomial likelihood over the levels; returns (a, g)."""
    from scipy.optimize import minimize
    lq = np.log(np.array(levels, float)); kk = np.array(kk, float); nn = np.array(nn, float)

    def nll(p):
        s = np.clip(1 / (1 + np.exp(-(p[0] + p[1] * lq))), 1e-9, 1 - 1e-9)
        return -(kk * np.log(s) + (nn - kk) * np.log(1 - s)).sum() + 0.5 * (p[1] / 3.0) ** 2 * 0.01
    best = None
    for g0 in (0.0, 1.0):
        r = minimize(nll, [-1.0, g0], bounds=[(-12, 12), (0, 3)], method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(best.x[1])


def curve_at(a, g, q):
    return float(1 / (1 + math.exp(-(a + g * math.log(q)))))


def rain_share(blocks, levels=LEVELS, k=10, B=400, seed=0, min_events=2):
    """Empirical shares at `levels`, the extrapolated share at the 1-in-50 trigger level, bootstrap over years."""
    years = sorted(blocks)
    qs = tuple(sorted(set(levels) | {TRIGGER_Q, 0.1, 0.05}))
    out_lv = tuple(l for l in levels)

    def levels_for(yrs):
        am = {c: np.array([np.nanmax(blocks[y][c]) for y in yrs]) for c in ("KG", "TJ")}
        th = {c: gev_levels(am[c], qs) for c in am}
        return {q: (th["KG"][q], th["TJ"][q]) for q in qs}, th

    def one(yrs):
        thr, th = levels_for(yrs)
        cnt = share_counts(blocks, yrs, {q: thr[q] for q in out_lv}, k)
        use = [q for q in out_lv if cnt[q][0] >= 1]
        a, g = fit_share_curve([q for q in use], [cnt[q][1] for q in use], [cnt[q][0] for q in use]) if len(use) >= 3 else (np.nan, np.nan)
        return cnt, (a, g), th

    cnt, (a, g), th = one(years)
    est = {"years": [years[0], years[-1], len(years)],
           "levels": {str(q): {"events_rarer": cnt[q][0], "shared": cnt[q][1], "events_KG": cnt[q][2], "events_TJ": cnt[q][3],
                               "share": cnt[q][1] / cnt[q][0] if cnt[q][0] else None,
                               "jeffreys_ci95": _jeffreys(cnt[q][1], cnt[q][0]) if cnt[q][0] else None,
                               "threshold_KG": th["KG"].get(q), "threshold_TJ": th["TJ"].get(q)} for q in out_lv},
           "curve": {"a": a, "g": g}, "share_at_trigger": curve_at(a, g, TRIGGER_Q)}
    rng = np.random.default_rng(seed)
    draws, per = [], {str(q): [] for q in out_lv}
    gs = []
    for _ in range(B):
        yy = list(rng.choice(years, len(years), replace=True))
        c2, (a2, g2), _ = one(yy)
        if not np.isfinite(a2):
            continue
        draws.append(curve_at(a2, g2, TRIGGER_Q)); gs.append(g2)
        for q in out_lv:
            per[str(q)].append(c2[q][1] / c2[q][0] if c2[q][0] else np.nan)
    pc = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]
    for q in out_lv:
        est["levels"][str(q)]["bootstrap_ci95"] = pc(per[str(q)])
    est["share_at_trigger_ci95"] = pc(draws)
    est["curve"]["g_ci95"] = pc(gs)
    est["bootstrap"] = {"B": B, "kept": len(draws), "seed": seed}
    est["draws_at_trigger"] = [float(x) for x in draws]
    return est


def _jeffreys(k, n):
    from scipy.stats import beta
    return [float(beta.ppf(.025, k + .5, n - k + .5)), float(beta.ppf(.975, k + .5, n - k + .5))]


def station_index(window=WINDOW):
    """21-day index from the cached GHCN-Daily stations of data/real (comparison with the grid): per station the
    rolling 21-day sum divided by the station's median annual maximum; country index = mean over reporting stations."""
    from src.realdata import rain_check as RC
    st = RC.select_stations()
    cal = np.arange(np.datetime64("1951-01-01"), np.datetime64("2024-01-01"), dtype="datetime64[D]")
    idx = {}
    for c in ("KG", "TJ"):
        cols = []
        for sid in st[c]:
            d = RC.station_prcp(sid)
            x = np.full(len(cal), np.nan, np.float32)
            for key, v in d.items():
                x[(np.datetime64(f"{key[:4]}-{key[4:6]}-{key[6:]}") - cal[0]).astype(int)] = v
            r = rolling_sum(x, window, min_valid=0.8)
            yrs = cal.astype("datetime64[Y]").astype(int) + 1970
            am = [np.nanmax(r[yrs == y]) for y in np.unique(yrs) if np.isfinite(r[yrs == y]).sum() > 300]
            if len(am) < 15:
                continue
            cols.append(r / np.median(am))
        a = np.array(cols).T
        idx[c] = np.where(np.isfinite(a).any(1), np.nanmean(np.where(np.isfinite(a), a, np.nan), axis=1), np.nan)
    return cal, idx, {"source": "NOAA GHCN-Daily (cached in data/real/ghcn)", "stations": st}


def analyse_rain(B=300, seed=2026, configs=None):
    """Run the rain-sharing configurations; returns a JSON-ready dict (see docs/phase2/DATA.md for the reading)."""
    cfg = configs or [
        ("gpcp_mean_k10", dict(source="gpcp", agg="mean", assign="majority", k=10, season=None)),
        ("gpcp_mean_k0", dict(source="gpcp", agg="mean", assign="majority", k=0, season=None)),
        ("gpcp_mean_k21", dict(source="gpcp", agg="mean", assign="majority", k=21, season=None)),
        ("gpcp_max_cell_k10", dict(source="gpcp", agg="max", assign="majority", k=10, season=None)),
        ("gpcp_mean_fractional_k10", dict(source="gpcp", agg="mean", assign="fractional", k=10, season=None)),
        ("gpcp_mean_warm_season_k10", dict(source="gpcp", agg="mean", assign="majority", k=10, season=(4, 5, 6, 7, 8, 9))),
        ("persiann_mean_k10", dict(source="persiann", agg="mean", assign="majority", k=10, season=None)),
        ("persiann_max_cell_k10", dict(source="persiann", agg="max", assign="majority", k=10, season=None)),
        ("stations_mean_k10", dict(source="stations", agg="mean", assign="-", k=10, season=None))]
    out = {}
    for i, (name, c) in enumerate(cfg):
        if c["source"] == "stations":
            cal, idx, meta = station_index()
            first, last = None, None
        else:
            try:
                cal, idx, meta = build_index(c["source"], c["agg"], c["assign"])
            except FileNotFoundError:
                continue
            first, last = None, 2025
        bl = annual_blocks(cal, idx, c["season"], first, last)
        if c["source"] == "stations":
            bl = {y: v for y, v in bl.items() if y <= 1995}                # years in which both countries report
        res = rain_share(bl, k=c["k"], B=B, seed=seed + i)
        res["config"] = {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in c.items()}
        out[name] = res
    return out
