# /// script
# requires-python = ">=3.12"
# ///
"""Build the blackboard messages; every quote is cut verbatim from an artifact. Usage: mkmsgs.py <seatdir>"""
import json
import sys

S = sys.argv[1]
REL = "groups/scout/seat-1"
DATA = "<public data dir>/train.npz"
cache = {}


def text(fn):
    if fn not in cache:
        cache[fn] = open(f"{S}/{fn}", encoding="utf-8").read()
    return cache[fn]


def q(fn, start, end):
    t = text(fn)
    i = t.index(start)
    j = t.index(end, i) + len(end)
    s = t[i:j]
    assert "\n" not in s and 6 <= len(s) <= 300, (fn, start, len(s))
    return s


def msg(n, fn, script, subtask, result, rationale, quotes, tags):
    assert len(subtask) <= 300 and len(result) <= 2400, (n, len(subtask), len(result))
    assert len(quotes) <= 8
    m = {"kind": "fact", "author": "scout.1", "round": 1, "subtask": subtask, "result": result,
         "rationale": rationale,
         "evidence": {"artifact": f"{REL}/{fn}", "command": f"uv run {REL}/{script} {DATA} {REL}", "quotes": quotes},
         "tags": tags}
    json.dump(m, open(f"{S}/msg{n}.json", "w", encoding="utf-8"), indent=1)
    print(n, len(result))


f = "01_structure.txt"
msg(1, f, "recon.py",
    "Is the public dev file (train.npz) complete and clean: shapes, missing values, duplicates, stale values, outliers?",
    "train.npz holds features [1500, 40, 12] float32, fwd_returns [1500, 40] float32, day_index 0..1499 consecutive, scored_from 0. "
    "No NaN, no inf, no exact zeros in features or returns; no repeated day in either array; no return at or below -1 "
    "(range -0.1442 to +0.1629). Returns are effectively continuous (59,982 distinct values in 60,000 cells, no cell equal to the "
    "previous day's). Every feature is stored on a coarse grid: only about 12,900-14,800 distinct values per 60,000 cells "
    "so a few tens of cells per feature repeat the previous day by rounding alone. "
    "No two assets are near-duplicates (pairwise return correlation between 0.051 and 0.380). Robust outliers (|x - median| > 6 scaled MAD): "
    "none in ten of the features; 31 cells in returns (max 8.76); 56 cells in f08 (max 14.4); 1,783 cells in f05 (max 33.9). "
    "The f05 outliers are whole days, not cells (see the f05 burst message from this seat). Nothing in the file looks like a data error "
    "that needs repair: no fill values, no stuck series, no split-like jumps.",
    "Computed by recon.py on the public file only; output in 01_structure.txt. No references.",
    [q(f, "features: NaN count", "inf count 0"),
     q(f, "fwd_returns exact zeros", "of 60000"),
     q(f, "fwd_returns min", "values <= -1: 0"),
     q(f, "feature f03: unchanged", "of 60000"),
     q(f, "fwd_returns: unchanged", "of 60000"),
     q(f, "max pairwise return correlation", "min 0.0511"),
     q(f, "f05: cells with robust", "33.92"),
     q(f, "f08: cells with robust", "14.38")],
    ["data-quality", "structure", "missingness", "outliers"])

f = "02_feature_distributions.txt"
msg(2, f, "recon.py",
    "How are the 12 anonymised features scaled and distributed, how persistent is each, which are redundant, and what turnover does a one-feature rank book imply?",
    "Scale: 11 features are roughly unit-variance and near-Gaussian (pooled std 0.94-1.01, excess kurtosis within +/-0.2); exceptions f05 "
    "(std 2.57, excess kurtosis 35.0) and f08 (excess kurtosis 3.9). None is cross-sectionally standardised per day: daily means and stds vary. "
    "Persistence (cross-sectional rank autocorrelation at lag 1 / 5 / 20): f00 0.970/0.881/0.624; f07 0.957/0.831/0.512; f10 0.959/0.835/0.518; "
    "f01 0.936/0.749/0.339; f11 0.911/0.656/0.211; f06 0.880/0.561/0.103; f03 0.878/0.556/0.123; f02 0.771/0.315/0.006; f08 0.590/0.083/-0.005; "
    "f04, f05 and f09 have no rank persistence at all (lag-1 0.009, 0.001, 0.007). "
    "Turnover of a gross-1 book with weights proportional to demeaned rank of ONE feature, unsmoothed (hard limit 0.5): f00 0.202, f10 0.239, f07 0.245, "
    "f01 0.301, f11 0.357, f06 0.419, f03 0.423 (this is the incumbent's construction), f02 0.590, f08 0.789, f04 1.324, f09 1.327, f05 1.330. "
    "So f02, f04, f05, f08, f09 cannot be traded as a raw daily rank book inside the limit. "
    "Redundancy: after removing daily means the features are mutually uncorrelated (|r| < 0.05) except the pair f03-f06, r = 0.705; "
    "the smallest eigenvalue of the feature correlation matrix is 0.294. "
    "f09 is different in kind: 78.9% of its variance is a common daily level shared by all 40 assets (asset fixed effect 0.01%), and that level "
    "drifts across 300-day blocks (-0.35 to +0.54) while its cross-sectional part has no persistence. For the other features the common-day share is "
    "2-3% and the asset-fixed-effect share is 0.06-5.5% (largest f10 5.5%, f00 4.9%, f07 3.5%, f01 2.6%).",
    "Computed by recon.py on the public file only; output in 02_feature_distributions.txt. These are measurements of the features, not scores. No references.",
    [q(f, "f05: mean 0.0177", "exkurt 34.999"),
     q(f, "f09: common-day share", "residual share 0.2107"),
     q(f, "f01: ts-acf lag1", "lag20 0.3386"),
     q(f, "f05: ts-acf lag1", "lag20 0.0064"),
     q(f, "f03: mean daily turnover", "0.4227"),
     q(f, "f05: mean daily turnover", "1.3304"),
     q(f, "pair f03 f06", "0.7055"),
     q(f, "f09: block means", "0.4053")],
    ["features", "persistence", "turnover", "collinearity", "f09", "f03", "f06"])

f = "03_returns.txt"
msg(3, f, "recon.py",
    "What do dev-split returns look like: tails, factor structure, volatility clustering, serial dependence, regime changes?",
    "Level and tails: pooled daily return std 209 bp, mean -0.7 bp, excess kurtosis 1.92, skew -0.05; 111 cells beyond 4 per-asset std where a normal "
    "gives 3.8. Per-asset daily vol 152-279 bp (ratio 1.84), stable over time (rank correlation of per-asset vol between first and last 300-day "
    "block 0.87). "
    "Factor structure: exactly one common factor. Mean pairwise correlation 0.197; the first eigenvalue carries 22.4% of the correlation matrix and it "
    "is the only one above the Marchenko-Pastur noise edge; betas to the equal-weight market 0.65-1.28; after removing the daily cross-sectional mean "
    "the largest eigenvalue is 1.40 (no sector-like blocks). Market vol 15.1% annualised; cross-sectional dispersion 184 bp per day on average. "
    "No volatility clustering: autocorrelation of squared returns, of |market return| and of daily dispersion is inside the noise band at lags 1, 5, 20 "
    "(e.g. dispersion lag-1 0.0001). "
    "No regime change in the return process across five 300-day blocks: mean asset vol 203-208 bp, dispersion 182-185 bp, mean pairwise correlation "
    "0.175-0.219, market vol 89-101 bp; the market drifts from -6.9 bp/day (days 300-599) to +7.1 bp/day (days 1200-1499), irrelevant to a "
    "dollar-neutral book. "
    "Serial dependence: time-series autocorrelation of single-asset returns is at most 0.016 in absolute value at the lags measured (1, 2, 3, 5, 10, 20). Cross-sectionally there is "
    "a weak positive relation between past and next returns (continuation, not reversal): daily rank IC of the past-L-day return against the next "
    "return is 0.009 (t 2.2) for L=1, 0.018 (t 4.4) for L=5, 0.016 (t 3.9) for L=10, 0.008 (t 2.0) for L=20 and not distinguishable from zero for "
    "L=60-250. Per-asset mean returns: 5 of 40 assets have |t| > 2 (2 expected).",
    "Computed by recon.py on the public file only; output in 03_returns.txt. Rank ICs are descriptive statistics of the dev data, not evaluator scores. No references.",
    [q(f, "pooled: mean -0.695", "exkurt 1.918"),
     q(f, "cells beyond 4 per-asset", "3.8)"),
     q(f, "mean pairwise return correlation between assets", "0.1949)"),
     q(f, "Marchenko-Pastur upper edge", "above it: 1"),
     q(f, "lag 1: autocorrelation of |market return|", "-0.0007"),
     q(f, "past 5-day return vs next return", "days 1495"),
     q(f, "days 300-599: market mean", "0.2194"),
     q(f, "rolling 60-day mean dispersion", "1.11)")],
    ["returns", "tails", "factor-structure", "volatility", "autocorrelation", "regimes", "momentum"])

f = "04_timing_and_leakage.txt"
msg(4, f, "recon.py",
    "Which features are related to the next-day return on the dev split, how strongly, how stably, and how fast does the relation decay with the age of the feature?",
    "Mean daily cross-sectional rank IC of features[t] against fwd_returns[t] over 1500 days (standard error under no relation 0.0041): "
    "f01 +0.0583 (t 14.3); f05 +0.0370 (t 8.5); f03 +0.0246 (t 5.9); f06 +0.0120 (t 2.9); the other eight are inside +/-0.0032 (|t| < 0.8): "
    "f00, f02, f04, f07, f08, f09, f10, f11. All four signs are positive. "
    "By 300-day block: f01 0.065/0.056/0.052/0.062/0.057 (stable); f05 0.042/0.037/0.045/0.026/0.036 (stable); "
    "f03 0.024/0.033/0.029/0.033/0.005 (the last block is low); f06 -0.002/0.028/0.019/0.013/0.002. "
    "Decay with age (IC of features[t] against the return s rows after its label): f01 0.054 at s=1, 0.046 at s=5, 0.033 at s=10, 0.023 at s=20 "
    "(t 5.6): slow. f03 0.025 at s=1, 0.021 at s=3, 0.0135 at s=5, 0.010 at s=10, 0.001 at s=20. f05: 0.037 at s=0 and 0.008 (t 1.9) at s=1: "
    "it is a one-day relation; an f05 value one day old carries almost nothing. "
    "The same map at negative shifts (returns already realised) is nearly symmetric for f01 (0.055 at s=-1, 0.026 at s=-20) and f03: these features "
    "co-move with a slowly varying expected-return component, they are not echoes of the last return. "
    "Size of the whole effect: pooled OLS of the day-demeaned label on all 12 day-demeaned features has in-sample R^2 0.0083; fitted on days 0-749 it "
    "gives R^2 0.0066 on days 750-1499, and the two half-sample coefficient vectors correlate 0.94. Standardised coefficients (bp of next-day return "
    "per cross-sectional std, full sample): f05 12.1, f01 10.8, f03 5.0; every other feature below 1.2 in absolute value, f06 -0.6 (its IC comes "
    "through f03).",
    "Computed by recon.py on the public file only; output in 04_timing_and_leakage.txt. Rank ICs and R^2 are descriptive statistics of dev data that "
    "every seat can see; they are not evaluator scores and say nothing about net-of-cost performance. No references.",
    [q(f, "f01: rank IC mean", "t 14.26"),
     q(f, "f05: rank IC mean", "t 8.48"),
     q(f, "f03: rank IC mean 0.02461", "0.0325 0.0050"),
     q(f, "f06: rank IC mean", "t 2.92"),
     q(f, "under no relation the daily rank IC", "0.00413"),
     q(f, "pooled in-sample R^2", "0.008287"),
     q(f, "fit on days 0-749", "0.006555"),
     q(f, "correlation between the 12 coefficients", "0.9357")],
    ["information-coefficient", "f01", "f03", "f05", "f06", "signal-decay", "stability"])

f = "08_f05_bursts_f08_tail.txt"
msg(5, f, "recon3.py",
    "Why is f05 so heavy-tailed (excess kurtosis 35), and is its relation to the next-day return the same on all days?",
    "f05 has two kinds of day. On 84 of 1500 days (5.6%) the whole cross-section of f05 is about ten times wider: daily cross-sectional std 7.2-13.5 "
    "on those days against 0.65-1.36 on all others, with nothing in between. Within a day f05 is Gaussian in both cases (excess kurtosis -0.24 and "
    "-0.14 after dividing by the day's std), so the pooled kurtosis of 35 is entirely this day-level scale switch, not cell outliers. All 40 assets "
    "take part. "
    "The relation to the label is concentrated on those days: f05 rank IC against the next-day return is 0.263 (t 16.3) on the 84 burst days and "
    "0.024 (t 5.5) on the other 1416. A gross-1 book proportional to demeaned f05 has a mean same-row gross return of 60.0 bp on burst days against "
    "5.0 bp on other days (before any cost; such a book turns over about 1.33 per day); 41.7% of that book's summed return comes from the 5.6% of "
    "days. The effect lasts one day: on burst days the IC against the return one row later is 0.016 (t 1.0), and against the return already realised "
    "-0.021 (t -1.3). "
    "Timing of bursts: they look unpredictable from what was measured. Gaps between bursts have median 12 days (max 76); 4 adjacent pairs where 4.7 "
    "are expected under independence; the burst indicator is uncorrelated with the previous day's f05 scale (-0.013), the previous row's return "
    "dispersion (-0.053), the f09 level (-0.016) and the f08 scale (-0.008). No burst falls in days 0-33 or 1470-1499. A burst is, however, "
    "observable at the close of the day it happens (it is in features[t]), before the weights for that day are chosen. Other features do not change "
    "scale on burst days. On burst days the f03 rank IC is -0.0005 (0.026 otherwise) and f01's is 0.047 (0.059 otherwise); with 84 days these two "
    "differences are within noise. "
    "Processing consequence: the whole-file std of f05 is 2.574 but 1.005 on non-burst days, so a z-score using one global std shrinks f05 on "
    "ordinary days by a factor 0.39; ranking f05 within the day removes the scale switch altogether.",
    "Computed by recon3.py on the public file only; output in 08_f05_bursts_f08_tail.txt. The threshold 3 on the daily std separates two clearly "
    "disjoint groups (max 1.36 vs min 7.15). ICs and gross returns are descriptive dev statistics, not evaluator scores. No references.",
    [q(f, "burst days: 84 of 1500", "max 1.36"),
     q(f, "f05 rank IC against the label on burst days", "days 84"),
     q(f, "f05 rank IC against the label on the other days", "days 1416"),
     q(f, "f05[t] on burst days against the return 1 row(s)", "days 84"),
     q(f, "same-row return of a gross-1 book", "36.8 bp)"),
     q(f, "share of the summed same-row return", "0.4171"),
     q(f, "gaps between consecutive burst days", "last 1469"),
     q(f, "pooled std of f05 over the whole file", "0.390")],
    ["f05", "regime", "heavy-tails", "event-days", "scaling", "information-coefficient"])

f = "06_f09_and_conditioning.txt"
msg(6, f, "recon2.py",
    "Is there a usable state variable in the dev features (f09's common level or any feature's daily mean) that changes how well f01/f03/f05 relate to returns? And do f06 or past returns add anything beyond f01, f03, f05?",
    "f09: its daily cross-sectional mean (std 0.83, range -2.75 to +2.80) is a persistent common series (autocorrelation 0.93 at lag 1, 0.72 at lag 5, "
    "0.30 at lag 20, -0.03 at lag 120; 159 sign runs, the longest 100 days). The residual of f09 after removing that mean has std 0.43 and no "
    "persistence (0.009). The level is unrelated to the next market return (0.006) and to return dispersion (-0.009), weakly negative with |market "
    "return| (-0.073). As a conditioning variable for the three predictive features the evidence is weak: f01's IC is 0.066 on the 854 days with "
    "positive f09 level and 0.049 on the 646 others (t of the difference 2.07); f03 0.020 vs 0.030 (t -1.16); f05 0.037 vs 0.037 (t 0.07). "
    "A full scan of daily IC of each of the 12 features against the daily mean of each of the 12 features finds 6 of 144 correlations outside the "
    "95% band where 7.2 are expected by chance; the f01-by-f09 cell (0.065) is one of those 6. So the f09 interaction is not distinguishable from a "
    "multiple-comparison artefact on this sample. "
    "f03 and f06 (r 0.70): f03 with f06 regressed out keeps IC 0.019 (t 4.6); f06 with f03 regressed out has IC -0.007 (t -1.6); the equal-weight "
    "average of the two standardised features has IC 0.019, below f03 alone (0.025). The cross-correlation is symmetric in time (0.631 vs 0.632 at "
    "one day), so neither leads the other. "
    "f03 stability in 150-day blocks: 0.023 0.025 0.048 0.018 0.032 0.026 0.029 0.036 0.013 -0.003 (block s.e. 0.013); days 0-1199 give 0.0295 and "
    "days 1200-1499 give 0.0050, t of the difference 2.36, for a block chosen after looking. f01 over the same ten blocks stays between 0.050 and 0.070, "
    "f05 between 0.022 and 0.052. "
    "Shape: mean day-demeaned next-day return by rank quintile is monotone for f01 (-14.8, -7.7, 2.6, 4.7, 15.2 bp) and f05 (-7.8, -3.9, -0.9, 3.3, "
    "9.4 bp); for f03 it sits in the top quintile (-4.7, -1.4, -1.8, -0.3, +8.3 bp; s.e. 1.7 bp each). "
    "Past returns beyond the features: the past-5-day return has rank IC 0.018 (t 4.4) raw, 0.011 (t 2.8) after removing f01 within the day and 0.0105 "
    "(t 2.5) after removing f01, f03 and f05; past-2-day 0.010 (t 2.5); past-20-day falls to 0.0005 (t 0.1).",
    "Computed by recon2.py on the public file only; output in 06_f09_and_conditioning.txt. Descriptive dev statistics, not evaluator scores. "
    "The 144-cell scan is reported in full so that the single f09 interaction is not read out of its multiple-comparison context. No references.",
    [q(f, "daily cross-sectional mean of f09: std", "lag120 -0.0333"),
     q(f, "daily rank IC of f01 vs daily mean of f09", "t of difference 2.07"),
     q(f, "cells with |correlation| > 0.0506", "expected by chance)"),
     q(f, "f03 with f06 removed", "t 4.55"),
     q(f, "f06 with f03 removed", "t -1.60"),
     q(f, "f03 rank IC days 0-1199", "2.36"),
     q(f, "f03: Q1 -4.69", "Q5 8.28"),
     q(f, "past 5-day return: raw rank IC", "(t 2.54)")],
    ["f09", "conditioning", "regime", "f03", "f06", "momentum", "multiple-comparisons", "nonlinearity"])

f = "07_assets_and_traps.txt"
msg(7, f, "recon2.py",
    "Which ways of using the dev file would look predictive in-sample without being so (leakage and snooping traps specific to this dataset)?",
    "1. Per-asset mean returns learned from the whole dev file are circular. The full-file per-asset mean return, used as a constant signal, shows a "
    "daily rank IC of 0.029 (t 7.1) against the same file's returns, as large as f03's real relation. Estimated on days 0-749 and applied to days "
    "750-1499 it gives 0.0026 (t 0.4). The asset means are only weakly persistent (Spearman between halves 0.13; between thirds 0.19-0.24). Any "
    "candidate whose fit() stores per-asset intercepts, per-asset biases or asset-specific models will show this in-sample gain on the dev score, "
    "since fit() receives all 1500 dev days before dev scoring. "
    "2. The persistent part of asset mean returns is already in f01: across the 40 assets, the full-file mean return correlates 0.63 with the "
    "asset's mean f01 (0.008 with mean f03). "
    "3. Per-asset feature-return relations do not differ beyond noise: the per-asset time-series Spearman of f01 with the label has std across assets "
    "0.0277 against 0.0258 expected from noise alone (39 of 40 positive); f03 0.0286 (28 of 40 positive); f05 0.0282 (37 of 40). Asset-specific "
    "coefficients would be fitted to noise. "
    "4. Fixed asset attributes are not rewarded: across assets, vol vs mean return -0.07, beta vs mean return 0.14 (95% band about 0.31). Asset vol "
    "is highly predictable (per-asset vol from days 0-749 against |next return| on days 750-1499: rank IC 0.149, t 26), so vol-based sizing is "
    "estimable out of sample, but no feature predicts the size of the next move (24 tests, all |IC| <= 0.012, largest |t| 2.7). "
    "5. Nothing else in the timing structure: cross-asset lead-lag correlations (1600 ordered pairs) have std 0.0247 against 0.0258 for pure noise, "
    "7 cells beyond 3 noise std where 4.3 are expected; no periodicity modulo 5 or 21 in market return, dispersion, or the f01/f05 IC (ANOVA p from "
    "0.10 to 0.80); the daily mean of f01, f03, f05 or f09 does not predict the market return (|t| <= 1.8), which a dollar-neutral book could not "
    "earn anyway.",
    "Computed by recon2.py on the public file only; output in 07_assets_and_traps.txt. Item 1 is a measured example of the in-sample trap described "
    "in CANDIDATE.md (fit sees all dev days). Descriptive dev statistics, not evaluator scores. No references.",
    [q(f, "daily rank IC of the FULL-FILE per-asset mean return", "t 7.12"),
     q(f, "daily rank IC of the per-asset mean return of days 0-749", "t 0.43"),
     q(f, "correlation across the 40 assets of mean return", "spearman 0.1263"),
     q(f, "correlation across assets of full-file mean return with full-file mean of f01", "0.0077"),
     q(f, "f01: per-asset time-series spearman", "39 of 40"),
     q(f, "for scale: per-asset vol", "t 26.10"),
     q(f, "lead-lag correlations: mean", "4.3 expected)"),
     q(f, "modulo 5, f01 rank IC", "0.3432")],
    ["leakage", "data-snooping", "in-sample", "asset-fixed-effects", "lead-lag", "seasonality", "negative-result"])

f = "04_timing_and_leakage.txt"
msg(8, f, "recon.py",
    "Does any dev feature contain information from after the decision time (look-ahead), is any built from past returns, and are features pre-normalised with whole-file statistics?",
    "Look-ahead: no feature shows the signature of containing its own label or later returns. The regression of each day-demeaned feature on the label "
    "and the two following returns gives R^2 of 0.0092 for f01, 0.0043 for f05, 0.0018 for f03, 0.0007 for f06 and at most 0.00013 for the other "
    "eight (noise level 0.00005); these four are the features with a genuine forward relation, and for f01, f03 and f06 the relation to returns already "
    "realised is equally large (f01: R^2 0.028 on the 20 previous returns, largest coefficient at lag 1; timing map symmetric: IC 0.055 at shift -1, "
    "0.058 at shift 0, 0.054 at shift +1), which is what a slow-moving characteristic looks like and not what a leaked label looks like (a leaked "
    "label would peak sharply at one shift). f05 peaks sharply at shift 0 (IC 0.037; 0.006 at -1; 0.008 at +1): it is a genuine one-day-ahead "
    "relation by the file's stated timing, and the only feature whose value depends entirely on the row alignment being exactly as documented. A "
    "candidate that mis-indexes by one row (pairs features_hist[s] with returns_hist[s-1] or [s+1]) loses f05 completely and keeps most of f01. "
    "Built from past returns: none of f00, f02, f04, f05, f07-f11 is explained by the previous 20 returns (R^2 <= 0.0006, noise 0.0003); f03 0.0018, "
    "f06 0.0010, f01 0.028. So no feature is a disguised momentum or reversal series. "
    "Whole-file normalisation: no feature has pooled mean exactly 0 and std exactly 1 in the dev file beyond what its construction gives (f10 pooled "
    "std 1.00001 and f11 1.00005, means 0.045 and 0.007; f09 mean 0.121, std 0.936), and none is standardised per day (daily cross-sectional std of "
    "the unit-scale features other than f08 and f09 ranges about 0.63-1.42). No edge effect: feature and return scales in the first and last 20 days match the middle of "
    "the file, except f05 (std 1.01 and 0.99 against 2.60), which is the absence of burst days in those windows. "
    "Common components: the daily mean of every feature except f04 and f05 is highly autocorrelated (0.63-0.98), and none of the daily means "
    "correlates with the same-row market return beyond 0.072 (f04, band 0.051).",
    "Computed by recon.py on the public file only; output in 04_timing_and_leakage.txt (sections TIMING MAP, IS ANY FEATURE BUILT FROM PAST RETURNS, "
    "FULL-SAMPLE NORMALISATION CHECK, EDGE EFFECTS). This cannot rule out look-ahead in how the features were built upstream; it shows that the file "
    "carries no detectable trace of one. No references.",
    [q(f, "f01: R^2 on 20 past returns", "next two returns 0.00920"),
     q(f, "f05: R^2 on 20 past returns", "next two returns 0.00428"),
     q(f, "f10: R^2 on 20 past returns", "next two returns 0.00001"),
     q(f, "R^2 expected from pure noise", "future ones"),
     q(f, "  f05  -0.0062", "-0.0021"),
     q(f, "  f01   0.0263", "0.0229"),
     q(f, "f05: std first 20 days", "0.9862"),
     q(f, "f10: daily cross-sectional mean ranges", "pooled std 1.00001")],
    ["leakage", "look-ahead", "timing", "alignment", "normalisation", "f05", "f01"])
