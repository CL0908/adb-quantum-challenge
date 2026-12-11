# Trigger-level dependence data (objective 2, milestone M2)

Code: `jointtail/data/` (`cache.py`, `rain_grid.py`, `eq_trigger.py`, `dependence.py`). Tests: `tests/phase2/test_data.py`
(offline, a few seconds). Results: `results/phase2/dependence_rain.json`, `dependence_eq.json`, `dependence_trigger.json`
(the last carries a `meta` block with sources, licences, choices and seeds). Rebuild with
`python -m jointtail.data.dependence rain|eq|combine` (about 8, 1 and 4 minutes).

## 1. Data access

| Source | Host | Status | Use |
|---|---|---|---|
| GPCP Daily CDR v1.3, 1 degree, 1996-10 to 2026-06 | `noaa-cdr-precip-gpcp-daily-pds.s3.amazonaws.com` | reached | primary gridded rain |
| PERSIANN-CDR v1r1, 0.25 degree, 1983 to 2026-06 | `noaa-cdr-precip-persiann-pds.s3.amazonaws.com` | reached | finer grid, longer record |
| NOAA GHCN-Daily stations | `noaa-ghcn-pds.s3.amazonaws.com` | reached (cached in `data/real/ghcn`) | station comparison |
| Earthquake catalogue M >= 5.5, 1965-2016 | `raw.githubusercontent.com` (plotly/datasets mirror of USGS NEIC) | reached (cached in `data/real/`) | cat-in-a-box, ground-motion proxy |
| ERA5 (NCAR mirror) | `nsf-ncar-era5.s3.amazonaws.com` | reachable, not used | global half-month files of 30-180 MB per variable, no regional subsetting: tens of GB for 40 years |
| ERA5 (ARCO zarr) | `storage.googleapis.com` (`gcp-public-data-arco-era5`) | reachable, not used | one global chunk per hour: about 20 GB for the 21-day index |
| ERA5 (`era5-pds`) | `era5-pds.s3.amazonaws.com` | 403 (bucket closed) | - |
| CHIRPS daily (0.05 degree) | `data.chc.ucsb.edu` | **blocked** (proxy 403 CONNECT) | would be the best open grid for this index |
| USGS ComCat (depth, 2017-2026, ShakeMap) | `earthquake.usgs.gov` | **blocked** | depth rule of the box, catalogue after 2016 |
| NOAA NCEI GPCP daily | `www.ncei.noaa.gov` | **blocked** | (GPCP was taken from the AWS mirror instead) |
| USGS OPeNDAP | `opendap.cr.usgs.gov` | **blocked** | - |

Hosts to allow for the next iteration: `data.chc.ucsb.edu` (CHIRPS), `earthquake.usgs.gov` (ComCat with depth and
2017-2026, ShakeMap grids). MSWEP needs registration and was not tried.

Cached derived files (`data/phase2/`, 9 MB, headers in `SOURCES.txt` and in each file's `meta`): GPCP subset
35-44N, 66-81E (135 cells, 10,865 days) and PERSIANN-CDR cells inside Kyrgyzstan and Tajikistan (15,887 days, uint16).
The daily files were streamed through memory (about 3 GB for GPCP and 16 GB for PERSIANN-CDR, more than the "small
download" target, which the one-file-per-day layout forces); no raw file is kept. Licences: NOAA CDR, "no constraints on
data access or use"; GHCN-Daily and USGS public domain.

## 2. Methods

**Rain** (`rain_grid.py`). Public reports describe the cover as gridded daily rainfall (snow-adjusted) summed over up to
21 days, per country, at a level of about 1-in-50 years. The grid, snow adjustment and weights are not public. Choices:
index on day t = area-weighted (cos latitude) mean over a country's cells of the 21-day rainfall sum; a cell goes to the
country holding most of it (variants: fractional split, maximum over cells, April-September only; population weights
and the snow adjustment are not available). Level of annual exceedance q = GEV on the annual maxima fitted by L-moments
(shape limited to -0.1..0.3). An event is a run of exceedance days (runs less than 21 days apart merged); it is shared
when the other country exceeds its own level of the same q within +-k days (k = 10; 0 and 21 reported). Share = shared
events of the rarer country over its events (the brief's definition). The record holds 29 (GPCP) or 40 (PERSIANN)
complete years, so fewer than one 1-in-50 event per country: shares are measured at q = 0.5, 0.33, 0.2, 0.14, 0.1,
0.07, 0.05 and extrapolated to q = 0.02 with share(q) = expit(a + g ln q), g in [0, 3] (a conditional-exceedance power
law; g = 0 is asymptotic dependence). Intervals: bootstrap over whole years (300 draws, thresholds re-fitted); Jeffreys
intervals per level are in the JSON. Stations: the same pipeline on the 21-day sums of the cached GHCN stations (index
normalised by each station's median annual maximum, mean over stations), common years 1951-1995.

**Earthquakes** (`eq_trigger.py`). Catalogue: 251 declustered (Gardner-Knopoff) M >= 5.5 main shocks, 1965-2016, no depth.
Box proxy: each country's bounding box widened by 0, 0.5 or 1.0 degree, or boxes of +-1 / +-2 degrees around its five
main population centres (public reports say the boxes span borders; the real boxes are not public). The attachment
magnitude of each country is tuned so the annual probability equals the brief's 3.883% / 3.925% (Gutenberg-Richter
extrapolation, b = 0.78 by Aki-Utsu; thresholds M 7.3-7.7 for the country boxes). Because only 0-2 catalogue events
exceed such thresholds in 52 years, the share is the spatial fraction P(epicentre in the other box | in own box,
M >= 5.5) (assumes location independent of magnitude; a logistic slope check is reported as `share_trend`) times the
Gutenberg-Richter factor for unequal thresholds; the direct count is also stored. Ground-motion proxy: catalogue
epicentres with magnitudes redrawn from a truncated Gutenberg-Richter law (5.5-8.0); PGA at each country's population
centres from Boore, Joyner and Fumal (1997, SRL 68) with a Wells and Coppersmith (1994) rupture-length correction,
lognormal scatter 0.52 (half of the variance common to both countries); a country triggers when the largest PGA at its
centres exceeds a level tuned to the same annual probability (0.13 g Kyrgyzstan, 0.14 g Tajikistan). Variants without
the Hindu Kush deep nest (depth proxy), median-only motion, and event-term shares 0 and 1. Bootstrap over years (1000
draws box, 300 ground motion). BJF97 is a Western North American relation used as a stand-in.

**Combination** (`dependence.py`). Draws of (earthquake share, rain share) are paired at random (1000 pairs) and passed
through the exact two-country model of `src/` (`term_law`, `metrics`; model multiplier m = share / 0.0745). Two ranges
for Pr(L > US$80m): the 95% interval of the exact model over the draws (and its worst case over the corners of the two
95% boxes), and a coupling LP (as in `src/finance/analysis.py`: all joint laws with the brief's marginals) with data
constraints added: the joint earthquake-attachment probability and the joint rain-trigger probability must lie in the
intervals implied by the share boxes; a second LP also imposes positive quadrant dependence (shared shocks cannot make
joint losses rarer than under independence).

## 3. Results

Shared shares (point, 95% interval). Rain: share of the smaller country's trigger events that the other country shares.
Earthquake: P(other country triggers | one does), mean of the two directions.

| | Brief | Phase 1 (proxy) | Trigger level, primary | Other trigger-level variants |
|---|---|---|---|---|
| Earthquake | 7.5% / 7.4% | 55% (25-83%) from 5 coincident loss years | **37% (28-46%)**, country box +0.5 deg | ground-motion proxy 1.8% (0.6-4.5%); tight city boxes +-1 deg 0% (no joint events); city boxes +-2 deg 20% (11-29%); boxes +0/+1 deg 40% / 43%; design envelope 0-53% |
| Rain | 25% | 2.7% (0.5-6.9%), stations, 1-in-5-year level | **9% (0-65%)**, GPCP area mean, +-10 days | PERSIANN area mean 45% (1-66%); PERSIANN max over cells 4% (0-41%); GPCP max over cells 61% (1-88%); GPCP fractional 32%; April-September 55%; +-0 days 1% (0-56%); stations (21-day) 0% (0-0.1%); all grid variants 0-79% |

Pr(L > US$80m) (brief 1.2%; Phase 1 posterior 3.8%, 2.1-5.3%; model-free over all couplings 0-9.0%):

| Evidence used | Exact model, 95% interval (median) | Coupling LP with data constraints | LP plus positive association |
|---|---|---|---|
| primary shares (box +0.5, GPCP) | 2.3-3.3% (2.8%) | 0-6.2% | 0.4-6.1% |
| core earthquake designs, all rain variants | 0.9-3.6% (2.8%) | 0-6.6% | 0.4-6.5% |
| all designs and all rain sources | 0.7-3.5% (2.4%) | 0-6.5% | 0.4-6.4% |

Other targets, all designs and all sources, exact model 95% intervals: joint attachment 2.8-9.6%, joint exhaustion
4e-6 to 2.3e-4, share of expected payout kept by a shared US$80m limit 91.5-98.3% (median 94.1%). Coupling LP bounds
(positive association): joint attachment 2.7-16.4%, joint exhaustion up to 0.19%, delivered fraction 77-98%.

**M2.** Both shares are estimated at trigger level with intervals, and every data-constrained range is narrower than the
model-free [0, 9.0%] (exact-model intervals 0.7-3.5%, i.e. about 31% of its width; LP 0.4-6.4%, 67%). The meaning is
narrow: the exact-model interval inherits the common-shock structure of the model, and the LP only tightens the upper
end.

## 4. Limitations (stated plainly)

* The earthquake share is set mainly by the box geometry, which is not public: 0% to 43% across plausible boxes, 1.8%
  from ground motion. The data constrain where epicentres fall, not where the bond's boxes are. Neither the brief's
  7.5% nor the box result is "the" trigger-level value; the design envelope is the honest interval.
* The catalogue stops in 2016, has no depth, and the attachment magnitudes (M 7.3-7.7) lie 1.8 units above the data, so
  the tuning rests on a Gutenberg-Richter extrapolation. Declustering and the independence of location and magnitude
  are assumptions (logistic slopes are negative: larger events are somewhat less often shared).
* The rain record (29 or 40 years) contains no 1-in-50 event; the share at that level is an extrapolation with a
  one-parameter tail law, and the 95% intervals reach 0 and 65% or more. The shares at 1-in-2 to 1-in-5 (about 40-60%
  on grids) are measured; they fall with rarity in the central fit (g about 0.8) but not in several variants.
* 1-degree GPCP smooths storms, which raises cross-border sharing; PERSIANN-CDR at 0.25 degree and its cell maximum
  gives much lower shares (4%). The two are both satellite-gauge products, not gauge analyses; ground-truth stations
  see almost no sharing at 21 days (0 of 11 at the 1-in-5 level), as in Phase 1. We cannot say which resolution matches
  the bond's grid. No snow adjustment, no population weights, no knowledge of the real level definition.
* The bootstrap resamples years only; model-form uncertainty is in the variants, not in the intervals. Earthquake and
  rain draws are paired independently. BJF97 is a stand-in for a Central Asian attenuation relation.
* Not a re-pricing; indicative ranges for stress testing, as in Phase 1.
