"""scout.1: build the blackboard message files post/F1.json ... post/F9.json.

Every quote is taken from the evidence bundle by line prefix, so it is verbatim by construction;
the script also checks the host's limits (lengths, quote boundaries) before anything is posted.
Message ids of already posted messages are read from post/ids.json ({"F4": "M000004", ...}).

  uv run --no-project --python 3.12 python -I groups/scout/seat-1/post/build.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEAT = os.path.dirname(HERE)
REL = "groups/scout/seat-1"
CMD = "uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/scout/seat-1/run_all.py"

ids = {}
if os.path.exists(os.path.join(HERE, "ids.json")):
    with open(os.path.join(HERE, "ids.json"), encoding="utf-8") as fh:
        ids = json.load(fh)


def ref(key):
    return ids.get(key, "<" + key + ">")


class Bundle:
    def __init__(self, name):
        self.name = name
        with open(os.path.join(SEAT, "facts", name), encoding="utf-8") as fh:
            self.text = fh.read()
        self.lines = self.text.split("\n")

    def q(self, prefix, upto=None):
        """The unique line whose stripped text starts with `prefix`; cut after `upto` if given."""
        hits = [ln.strip() for ln in self.lines if ln.strip().startswith(prefix)]
        hits = list(dict.fromkeys(hits))
        if len(hits) != 1:
            raise SystemExit(f"{self.name}: prefix {prefix!r} matches {len(hits)} distinct lines")
        s = hits[0]
        if upto is not None:
            i = s.find(upto)
            if i < 0:
                raise SystemExit(f"{self.name}: {upto!r} not in line {s!r}")
            s = s[: i + len(upto)]
        return s


def check_quote(text, qt, where):
    if not (6 <= len(qt) <= 300):
        raise SystemExit(f"{where}: quote length {len(qt)}: {qt!r}")
    i = text.find(qt)
    if i < 0:
        raise SystemExit(f"{where}: quote not verbatim: {qt!r}")
    before = text[i - 1] if i > 0 else "\n"
    after = text[i + len(qt)] if i + len(qt) < len(text) else "\n"
    if before.isalnum() or before in "+-._":
        raise SystemExit(f"{where}: quote starts inside a token ({before!r}): {qt!r}")
    if after.isalnum() or after in "_":
        raise SystemExit(f"{where}: quote ends inside a token ({after!r}): {qt!r}")
    if after == "." and i + len(qt) + 1 < len(text) and text[i + len(qt) + 1].isdigit():
        raise SystemExit(f"{where}: quote cuts a decimal: {qt!r}")
    if not (qt[0].isalnum() or qt[0] in "+-|("):
        raise SystemExit(f"{where}: quote starts on {qt[0]!r}: {qt!r}")
    if not qt[-1].isalnum():
        raise SystemExit(f"{where}: quote ends on {qt[-1]!r}: {qt!r}")


MSGS = {}

# ---------------------------------------------------------------------------------------------- F1
b = Bundle("F1_structure_quality.txt")
MSGS["F1"] = dict(
    bundle=b,
    subtask="What is in the public dev file train.npz: shape, coverage, missing or non-finite values, duplicates, stale values, "
            "storage precision, ties, feature scales, and are there data errors?",
    result=(
        "train.npz: features [1500, 40, 12] float32, fwd_returns [1500, 40] float32, day_index 0..1499 strictly consecutive, "
        "scored_from 0, the same 40 assets every day. Coverage is complete: 0 NaN, 0 inf and 0 exact zeros in the 720,000 feature "
        "cells and the 60,000 return cells. No duplicated day (features or returns), no two assets with the same return series, "
        "no two identical features, no return <= -1. Stale values: the share of cells equal to the previous day's value is at most "
        "0.0011 for any feature and 0 for returns. No feature is a copy or a shifted copy of the returns (largest pooled |corr| with "
        "the label 0.06). No start-of-sample burn-in: on days 0-4 the cross-sectional sd of the unit-scale features is 0.88-1.16, as "
        "later. No drift in scale: pooled sd by 250-day block is 0.94-1.04 for the unit-scale features and 2.07%-2.13% for returns. "
        "Precision: every feature value survives a round trip through float16 unchanged, so features carry about 3 significant "
        "digits (about 13,000 distinct values per feature in 60,000 cells); returns are full float32 (59,982 distinct). Measured "
        "consequence: two assets have exactly the same value of a feature on 98 to 137 of the 1500 days (f09: 325 days), so a "
        "within-day rank meets a tie on 7-9% of days. Scales (the dictionary promises none): nine features (f00-f04, f06, f07, f10, "
        "f11) have pooled sd 0.98-1.01 and excess kurtosis within +/-0.2. Three differ. f05: pooled sd 2.57, range -36.2..+34.2, "
        "excess kurtosis +35, 2018 cells beyond 5 robust sd. f08: sd 0.99 but excess kurtosis +3.9, range -9.7..+12.4; its large "
        "values are real and decay at the feature's own autocorrelation (the day after a |value|>4 the value has the same sign in "
        "100% of cases, at 0.60 of its size), so they are shocks of the process, not bad ticks. f09: mean +0.12, and 78.9% of its "
        "variance is one component common to all assets on the day (within-day sd 0.43). For every other feature the common daily "
        "component is 2.1-2.8% of variance, which is what 40 independent assets give (1/40). I found no data error: no isolated bad "
        "cell, no unit change, no missing block."
    ),
    rationale="Measured by s01_structure.py, s02_distributions.py, s13_misc.py, s07_regimes.py and s05_anomalies.py on train.npz only; "
              "the artifact is the verbatim concatenation of their outputs, rebuilt by run_all.py. No references.",
    refs=[],
    quotes=[
        b.q("features: nan=0 inf=0 of 720000 cells"),
        b.q("day_index: first=0 last=1499 strictly_consecutive=True"),
        b.q("f05: every value survives a round trip through float16 unchanged: True"),
        b.q("f09: tied values=377 in 60000 cells; days with at least one tie=325 of 1500"),
        b.q("f05   +0.0177    2.5743"),
        b.q("f09    0.0001   0.7892    0.2107"),
        b.q("share where the next day's value has the same sign: 1.000; mean of next/current ratio: +0.602"),
        b.q("duplicate feature days (identical [N,F] panel on two days): 0"),
    ],
    tags=["data-quality", "structure", "missingness", "precision", "float16", "ties", "scales", "tails"],
)

# ---------------------------------------------------------------------------------------------- F2
b = Bundle("F2_returns.txt")
MSGS["F2"] = dict(
    bundle=b,
    subtask="How are the daily returns (the labels) distributed in the dev split, and how do they depend on each other across the 40 "
            "assets and over time: factors, clusters, betas, autocorrelation, lead-lag, volatility clustering, momentum or reversal?",
    result=(
        "Size and tails: pooled daily sd 2.09% (33% annualised), mean -0.7 bp per day. Per-asset daily sd runs from 1.52% to 2.79% "
        "(ratio 1.84); the ordering is a fixed property of the assets (Spearman +0.956 between days 0-749 and 750-1499) and each "
        "asset's sd is constant over 250-day blocks (largest/smallest block ratio: median 1.15, max 1.26). Tails are fat: 51 of 60,000 "
        "market-demeaned standardised returns lie beyond 5 sd; a Student-t fit gives 6.5 degrees of freedom; the equal-weight market "
        "itself is close to normal (excess kurtosis +0.06). Across assets: exactly one common factor. Mean pairwise correlation "
        "+0.197 (min +0.05, max +0.38); first eigenvalue 8.95 of 40 (22.4%), second 1.08, below the pure-noise edge 1.35; the "
        "equal-weight market is 20.7% of pooled variance. Betas run from 0.65 to 1.28 and are stable (+0.83 between halves). After "
        "the market is removed the 780 residual correlations have sd 0.027 against 0.026 for pure noise: no sectors or clusters. "
        "Over time: market lag-1 autocorrelation -0.012; mean lag-1 autocorrelation of market-demeaned asset returns +0.007 (95% "
        "band +/-0.008). No lead-lag between assets: across the 1600 ordered pairs the lag-1 cross-correlation in the first half and "
        "in the second half correlate +0.012 (sd 0.025); 6 exceed 3 sd (4.3 expected). No volatility clustering: lag-1 "
        "autocorrelation of |market-demeaned return| is -0.003 and of the daily cross-sectional dispersion 0.000. Past returns do "
        "rank the next return across assets, as continuation, not reversal: mean daily Spearman IC of the past 5-day return with the "
        "label +0.018 (t=+4.4), positive at every lookback from 1 to 252 days. That is the features' persistent effect seen through "
        "returns: against the label with the fitted effect of f01, f03, f05 and f07*f10 removed the same IC is +0.008 (t=+1.9), and "
        "the residual label has lag-1 autocorrelation +0.002. Past 63-day volatility ranks the size of the next move (IC with "
        "|demeaned return| +0.12, t=+30) only because assets differ in fixed volatility; it does not rank the signed return (-0.004)."
    ),
    rationale="Measured by s02_distributions.py, s03_time_dependence.py, s08_cross_section.py, s13_misc.py and s12_late_and_residual.py "
              "on train.npz only; the artifact concatenates their outputs. No references.",
    refs=[],
    quotes=[
        b.q("per-asset daily vol: min=0.01517 median=0.02113 max=0.02792 ratio_max_min=1.84"),
        b.q("largest eigenvalues of the correlation matrix: 8.951 1.080"),
        b.q("pairwise correlations of market residuals: mean=-0.0248", upto="max=+0.0524"),
        b.q("market-demeaned asset returns, mean ACF: lag1=+0.0068"),
        b.q("abs market-demeaned returns, mean ACF:"),
        b.q("past   5-day return: mean_IC=+0.01834"),
        b.q("5   +0.01834(+4.43)", upto="+0.00804"),
        b.q("Student-t fitted to the market-demeaned standardised label: degrees of freedom=6.45 scale=0.831"),
    ],
    tags=["returns", "volatility", "fat-tails", "market-factor", "correlation", "autocorrelation", "momentum", "heteroskedasticity"],
)

# ---------------------------------------------------------------------------------------------- F3
b = Bundle("F3_feature_persistence.txt")
MSGS["F3"] = dict(
    bundle=b,
    subtask="How persistent is each of the 12 features over time, and how much does the cross-sectional ordering of each feature "
            "change from one day to the next, raw and after exponential smoothing?",
    result=(
        "Per-asset lag-1 autocorrelation (mean over the 40 assets), with the implied AR(1) half-life in days: f00 0.976 (29), f10 "
        "0.967 (20), f07 0.966 (20), f01 0.948 (13), f11 0.926 (9), f06 0.898 (6.5), f03 0.896 (6.3), f02 0.797 (3.1), f08 0.600 "
        "(1.4); f04 and f05 are serially independent (0.006, 0.007). Lags 2 to 126 follow the AR(1) power law for all of these. f09 "
        "is two things: one component common to all assets with autocorrelation 0.933 at lag 1 and still +0.21 at lag 63 (an AR(1) "
        "would be at +0.01), plus an asset-specific part that is serially independent (rank autocorrelation of f09 across days "
        "+0.007). Day-to-day change of the ordering, measured as the mean L1 distance between consecutive demeaned unit-gross rank "
        "vectors (the construction of the incumbent's weights; 0 = same ordering, about 1.4 = unrelated ordering): f00 0.20, f10 "
        "0.24, f07 0.24, f01 0.30, f11 0.36, f06 0.42, f03 0.42, f02 0.59, f08 0.79, f04 1.32, f09 1.33, f05 1.33. For scale, "
        "PROBLEM.md caps average turnover at 0.5. A causal per-asset EMA of the feature before ranking shrinks the distance; raw, "
        "then half-life 2, 5, 10, 21 days: f01 0.301, 0.136, 0.090, 0.066, 0.047; f03 0.423, 0.190, 0.125, 0.091, 0.065; f05 1.330, "
        "0.606, 0.359, 0.232, 0.150. What the same EMA does to the relation with the label (mean daily Spearman IC; raw, then "
        "half-life 2, 5, 10, 21): f01 0.058, 0.054, 0.052, 0.046, 0.038; f03 0.025, 0.024, 0.019, 0.014, 0.008; f05 0.037, 0.030, "
        "0.026, 0.022, 0.020. The slow decay for f05 is not persistence: f05 has no memory, and its EMA is dominated for days by the "
        "last burst day (see the f05 message). These distances are properties of the features computed by my script; they are not "
        "evaluator metrics and no trading rule was scored."
    ),
    rationale="Measured by s03_time_dependence.py (autocorrelations, rank vectors) and s10_shape.py (IC of smoothed features) on "
              "train.npz only; the artifact concatenates their outputs. No references.",
    refs=[],
    quotes=[
        b.q("f00   +0.976  +0.953  +0.886  +0.786  +0.600  +0.202  -0.008"),
        b.q("f03   +0.896  +0.801  +0.573  +0.336  +0.100  -0.003  -0.022"),
        b.q("f09   +0.933  +0.879  +0.721  +0.513  +0.288  +0.206  -0.058"),
        b.q("f03: mean_L1_change_per_day=0.4227"),
        b.q("f05: mean_L1_change_per_day=1.3304"),
        b.q("f01  0.301 0.136 0.090 0.066 0.047 0.034"),
        b.q("f01  +0.0583(t=+14.3) +0.0558(t=+13.7)", upto="+0.0375"),
        b.q("f03  +0.0246(t= +5.9) +0.0259(t= +6.3)", upto="+0.0082"),
    ],
    tags=["features", "persistence", "autocorrelation", "half-life", "rank-stability", "turnover", "smoothing", "ema"],
)

# ---------------------------------------------------------------------------------------------- F4
b = Bundle("F4_feature_label_relation.txt")
MSGS["F4"] = dict(
    bundle=b,
    subtask="Which of the 12 features rank the next-day return across assets in the dev split, how strongly, for how many days "
            "ahead, and is the relation linear and proportional to the asset's volatility?",
    result=(
        "Mean daily cross-sectional Spearman IC with the label over 1500 days (se 0.0041): f01 +0.058 (t=+14.3), f05 +0.037 "
        "(t=+8.5), f03 +0.025 (t=+5.9), f06 +0.012 (t=+2.9); the other eight lie between -0.003 and +0.003 (|t|<0.8). f06 has "
        "nothing of its own: its cross-sectional correlation with f03 is +0.70, and in a joint regression its slope is -0.6 bp "
        "(t=-0.5) while f03 keeps +5.1 bp (t=+4.6). Every other pair of features is uncorrelated (|r|<0.05). Joint pooled regression "
        "of the market-demeaned label on all 12 features, in bp per unit of feature with day-clustered t: f01 +10.8 (t=+13.9), f03 "
        "+5.1 (t=+4.6), f05 +4.7 (t=+17.4), every other |t|<1.5; R2 0.83%, sd of the fitted part 17 bp against 186 bp for the "
        "label. By third of the period the slopes are f01 11.3, 9.5, 11.8; f03 5.4, 5.9, 3.8; f05 4.6, 5.3, 4.4. Shape: decile means "
        "of the label rise monotonically with f01 (-18.7 bp in the lowest decile, +20.1 bp in the highest) and with f03 (-7.7, "
        "+11.8). Horizon: the IC of a feature observed L days earlier decays like the feature's own autocorrelation. At L = 0, 1, 5, "
        "10, 21: f01 0.058, 0.054, 0.046, 0.033, 0.021; f03 0.025, 0.025, 0.014, 0.010, 0.001; f05 0.037 then 0.008 at L=1, a "
        "one-day relation. With the sum of the next 21 labels f01 has IC 0.158. Scaling: the effect in bp is proportional to the "
        "asset's own volatility rather than equal for all assets. Regressing the label on the fitted part s and on s x (relative "
        "idiosyncratic volatility - 1) gives a ratio of 1.03 (se 0.27), where 1 means proportional and 0 means equal bp; t=+3.9 "
        "against 0. By half the ratio is 0.63 and 1.48. Idiosyncratic volatility runs from 1.37% to 2.51% a day across assets "
        "(1.83x) and is a stable property of the asset. "
        "A fifth relation exists only as an interaction (f07*f10) and f05's relation sits mostly on a few days; both have their own "
        "messages. These are measures of dependence in dev data, in-sample; no trading rule was scored."
    ),
    rationale="Measured by s04_feature_return.py (IC, horizons), s08_cross_section.py (feature correlations, joint regression), "
              "s10_shape.py (deciles, ageing) and s12_late_and_residual.py (volatility scaling) on train.npz only; the artifact "
              "concatenates their outputs. No references.",
    refs=[],
    quotes=[
        b.q("f01  +0.05831  0.00409  +14.26"),
        b.q("f05  +0.03703  0.00437   +8.48"),
        b.q("f03  +0.02461  0.00415   +5.93"),
        b.q("largest |mean cross-sectional correlation| pairs (t from 30 blocks of 50 days): f03-f06:+0.7013", upto="f03-f06:+0.7013"),
        b.q("f01           +10.831              0.781  +13.86"),
        b.q("f06            -0.578              1.079   -0.54"),
        b.q("f01 (all days, se about 2.4): -18.7"),
        b.q("label on fitted part s and s x (v_i - 1): slope=+0.994", upto="ratio=+1.03"),
    ],
    tags=["features", "information-coefficient", "f01", "f03", "f05", "f06", "horizon", "linearity", "volatility-scaling", "collinearity"],
)

# ---------------------------------------------------------------------------------------------- F5
b = Bundle("F5_f05_burst_days.txt")
MSGS["F5"] = dict(
    bundle=b,
    subtask="Why does f05 have extreme tails (range +/-36, excess kurtosis 35), when do its large values occur, can they be "
            "anticipated, and how do they relate to the next-day return?",
    result=(
        "f05 is a mixture by DAY, not by cell. On 84 of the 1500 days (5.6%) the whole cross-section of f05 is scaled up: its "
        "cross-sectional sd is 7.1 to 13.5 (mean 9.9) on those days and 0.65 to 1.36 on the other 1416, with no day in between; "
        "within a day the shape is normal in both cases. Those days hold 94.6% of all cells with |f05|>3 and 85.6% of f05's sum of "
        "squares. They arrive like independent draws: gaps between them have mean 17.3 and median 12 days (geometric: 17.9 and 12), "
        "4 adjacent pairs (4.7 expected), autocorrelation of the burst indicator -0.009 at lag 1, 9 to 20 per 250-day block, no "
        "pattern in day_index mod 5 or mod 21. Nothing measured on the day before differs (sd of f05, |market return|, f09's common "
        "component), and on the burst day the other eleven features have their usual cross-sectional mean and sd (largest |t| 1.9). "
        "A burst day is recognisable at decision time from features[t] alone. Relation to the label: the slope of the "
        "market-demeaned label on f05 is the same on both kinds of day, +4.9 bp per unit on burst days (day-clustered t=+17.1) and "
        "+3.9 on other days (t=+5.0), and it stays linear into the tails (bucket means -70 bp where f05 is about -15, +79 bp where "
        "it is about +15). Because f05 is ten times larger on burst days, the part of the label it explains has sd 48.9 bp there "
        "(label sd 193 bp, R2 6.4%) against 3.9 bp on other days (R2 0.04%). Daily Spearman IC of f05: +0.263 on burst days (t=+16.3, "
        "positive on 95% of them), +0.024 on other days (t=+5.5). Burst days carry 88% of f05's total cross-sectional covariance "
        "with the label and 40% of the sum of its daily ICs. The relation lasts one day: for burst days the IC with fwd_returns[t+1] "
        "is +0.016 (t=+1.0), with the sum over t+1..t+10 +0.028 (t=+1.5), and with the return already realised on the burst day "
        "-0.021 (t=-1.3). The slope is stable by third of the period (4.8, 5.5, 4.5 bp per unit). Two mechanical consequences: a "
        "within-day rank or z-score of f05 removes the scale that separates the two kinds of day, and any pooled or rolling sd of "
        "f05 is dominated by burst days (pooled sd 2.57 against 0.99 on ordinary days)."
    ),
    rationale="Measured by s06_f05_bursts.py and s05_anomalies.py on train.npz only; the artifact concatenates their outputs. "
              f"Extends {ref('F4')} (f05's mean IC of +0.037 and its one-day horizon) by showing where that relation sits, and "
              f"{ref('F1')} (f05's tails).",
    refs=[ref("F4"), ref("F1")],
    quotes=[
        b.q("burst day := cross-sectional sd of f05 > 3. burst days: 84 of 1500 (0.0560)"),
        b.q("gaps between consecutive burst days: mean=17.29 median=12.0 min=1 max=76", upto="max=76"),
        b.q("Spearman IC with the label: burst days mean=+0.2632"),
        b.q("Spearman IC with the label: other days mean=+0.0236"),
        b.q("pooled slope of the market-demeaned label on f05, burst days: +4.907", upto="sd of label=192.96 bp"),
        b.q("pooled slope of the market-demeaned label on f05, other days: +3.921", upto="sd of label=185.89 bp"),
        b.q("h= +1     +0.0164     +0.96"),
        b.q("sum over days of sum_i f05c[t,i]*label[t,i]: burst days share = 0.8823"),
    ],
    tags=["f05", "burst-days", "regime", "tails", "scale-mixture", "event-days", "information-coefficient", "normalisation"],
)

# ---------------------------------------------------------------------------------------------- F6
b = Bundle("F6_f07_f10_interaction.txt")
MSGS["F6"] = dict(
    bundle=b,
    subtask="Do any features relate to the next-day return only in combination (an interaction), although each alone shows "
            "nothing, and what was scanned to find out?",
    result=(
        "Yes, one pair. f07 and f10 each show nothing alone (mean daily Spearman IC -0.003 and -0.001, t=-0.6 and -0.2), but their "
        "PRODUCT ranks the label: IC of f07*f10 +0.027 (t=+6.4), as large as f03's. In a pooled regression next to f01, f03, f05, "
        "f07 and f10 the product has a slope of +5.8 bp per unit (day-clustered t=+7.3), i.e. 5.7 bp per cross-sectional sd against "
        "10.9 for f01 and 4.4 for f03, and it is uncorrelated with the other informative features (|r|<0.03). The form is bilinear: "
        "the slope of the label on f07 goes from -8.4 bp (t=-5.0) in the lowest within-day quintile of f10 to +7.7 bp (t=+4.4) in "
        "the highest, and the same holds for f10 by quintile of f07 (-6.2 to +8.2). Tercile cell means of the label in bp: low f07 "
        "+5.7 (low f10) and -4.2 (high f10); high f07 -7.8 and +7.3. Sign agreement alone gives IC +0.019 (t=+4.5). The product is "
        "persistent because both factors are (lag-1 autocorrelation 0.97 each): its rank autocorrelation is 0.90 at lag 1 and 0.45 "
        "at lag 10; observed L days earlier its IC is 0.027, 0.026, 0.021, 0.014 at L = 0, 1, 5, 10; the day-to-day L1 change of its "
        "rank vector is 0.35, and 0.10 after an EMA of half-life 5 days (IC then 0.023). By third of the period the slope is +6.0 "
        "(t=+4.6), +7.6 (t=+5.6), +4.2 (t=+3.0); by 250-day block the IC is 0.036, 0.034, 0.022, 0.038, 0.028, 0.003: weak in the "
        "last block (see the stability message). How it was found: a scan of the products of all 66 pairs and the 12 squares gave "
        "|t|>3 only for f07*f10 (+6.4) and for the square of f08 (+3.1). A shape-free check (3x3 within-day tercile cells, Wald "
        "test with 8 df, on the label after all linear effects are removed) gives p=4.6e-06 for (f07, f10); the next smallest p of "
        "the 66 pairs is 0.038 and the other 65 are indistinguishable from uniform (KS p=0.99). Adding the product to f01, f03 and "
        "f05 raises the mean daily IC of a least-squares combination fitted on one half and judged on the other from 0.080 to "
        "0.088. Dependence measured in dev data; no trading rule was scored."
    ),
    rationale="Measured by s11_interaction.py (the interaction in detail) and s14_scans.py (shape-free pair scan) on train.npz only; "
              f"the artifact concatenates their outputs. Extends {ref('F4')}, where f07 and f10 are among the eight features with no "
              f"linear relation, and uses {ref('F3')} for the persistence of f07 and f10.",
    refs=[ref("F4"), ref("F3")],
    quotes=[
        b.q("f07*f10 (raw values)             mean_IC=+0.02683"),
        b.q("f07                              mean_IC=-0.00254"),
        b.q("f07*f10  slope=  +5.763 bp per unit (t= +7.31)", upto="bp per one sd=+5.67"),
        b.q("slope on f07 by quintile of f10: q1:-8.40(t=-5.0)", upto="q5:+7.66"),
        b.q("smallest p-values: f07,f10:chi2=39.1,p=4.6e-06", upto="f04,f08:chi2=16.3,p=0.038"),
        b.q("f07*f10 mean IC by 250-day block: +0.0361(t=+3.5)", upto="+0.0026"),
        b.q("rank autocorrelation of f07*f10 at lag L:"),
        b.q("f01,f03,f05,f07*f10                in-sample IC=+0.0876"),
    ],
    tags=["interaction", "f07", "f10", "product", "non-linear", "pair-scan", "information-coefficient", "persistence"],
)

# ---------------------------------------------------------------------------------------------- F7
b = Bundle("F7_stability_regimes.txt")
MSGS["F7"] = dict(
    bundle=b,
    subtask="Are the relations between the features and the next-day return stable across the dev period, and is there a regime "
            "variable or a structural change, especially in the last days of dev next to the held-out data?",
    result=(
        "Stable throughout: f01 (mean daily IC +0.059 in days 0-1249, +0.056 in days 1250-1499; 125-day window means 0.040 to "
        "0.078) and f05 (+0.037, +0.036). Weak at the end: f03 has IC +0.028 in days 0-1249 and +0.007 in days 1250-1499 (t of the "
        "difference -1.9; slope +5.1 bp, t=+6.1, then +1.5 bp, t=+0.8); the product f07*f10 has +0.032 then +0.003 (t=-2.7; slope "
        "+6.4, t=+7.4, then +3.0, t=+1.6). The two signals are uncorrelated and the two t-values combine to -3.2. Caution: I picked "
        "the last 250 days after looking at the blocks. Scanning every split day from 250 to 1250 the most negative t is -2.5 for "
        "f03 (day 1190) and -2.9 for f07*f10 (day 1240); neither CUSUM statistic (1.07, 1.08) reaches the 5% value 1.36. Dev data "
        "cannot say whether this continues after day 1499. A candidate state variable: c[t], the cross-sectional mean of f09 "
        "(lag-1 autocorrelation 0.93, 100-day block means from -0.68 to +1.39, high in days 1000-1100 and 1300-1499). In pooled "
        "regressions the slope of f01 rises with c (interaction t=+2.6), that of f03 falls (t=-2.1), and that of f06, f03's noisy "
        "copy, falls (t=-2.8). With the cross-sectional mean of each of the other 11 features in place of c, every |t| is below "
        "1.5. With a time trend or a late-period dummy added, the c interactions keep |t| 1.8 to 2.7. In each half separately the "
        "signs agree but only 3 of 6 reach |t|>1.9. For f07*f10 there is no c interaction (t=-0.7): its late weakness goes with "
        "time (late dummy t=-2.5), not with c (t=-0.3). So dev cannot separate 'c is a state' from 'f03 and f07*f10 fade late'; "
        "both readings are post hoc. A wider scan of 23 day-level states by 12 features gives 19 of 275 |t|>2 (12.5 expected by "
        "chance) and 3 above 3 (0.7 expected), none on c. f02 has no mean relation but is unstable: slope +3.0 bp (t=+2.6) in days "
        "0-749 and -0.6 (t=-0.5) after; dispersion across 250-day blocks p=0.006 and across assets p=0.002, uncorrected for the 13 "
        "signals scanned. Not found: periodicity in day_index mod 5 (market, dispersion, ICs), volatility regimes (return sd by "
        "250-day block 2.07% to 2.13%), drift in feature scale, start-of-sample burn-in."
    ),
    rationale="Measured by s07_regimes.py, s12_late_and_residual.py, s15_regime_c.py, s10_shape.py, s14_scans.py and s16_f02.py on "
              f"train.npz only; the artifact concatenates their outputs. Tests the stability of the relations reported in {ref('F4')} "
              f"(f01, f03, f05) and {ref('F6')} (f07*f10); {ref('F5')} covers f05's burst days, which are a different kind of regime.",
    refs=[ref("F4"), ref("F6"), ref("F5")],
    quotes=[
        b.q("f03          +0.0282        +0.0069           -1.88"),
        b.q("f07*f10      +0.0317        +0.0026           -2.70"),
        b.q("f03: most negative t = -2.50 at split day 1190"),
        b.q("f03      days 0-1249: +5.144 (t=+6.09) | days 1250-1499: +1.545", upto="+1.545"),
        b.q("f03: x*c alone: -1.668 (t=-2.12) | with x*time: x*c -1.538", upto="x*late -2.810"),
        b.q("f03 slope x state, t by state: f00:-1.19"),
        b.q("f07*f10  const=+0.0323 late=-0.0283(t=-2.47) c_high=-0.0036", upto="c_high=-0.0036"),
        b.q("cells: 275 (excluding f05 x xssd_f05); |t|>2: 19", upto="largest |t| = 3.62"),
    ],
    tags=["stability", "regime", "structural-break", "f03", "f07*f10", "f09", "f02", "decay", "conditioning"],
)

# ---------------------------------------------------------------------------------------------- F8
b = Bundle("F8_leakage.txt")
MSGS["F8"] = dict(
    bundle=b,
    subtask="In what ways could a careless candidate leak information or fool itself on the dev split (alignment of features and "
            "returns, in-sample fitting through fit(), memorisation, selection among features), and how large is each effect?",
    result=(
        "1. Alignment. returns_hist[s] is the label of features_hist[s] and has one row fewer. Pairing features[s+1] with returns[s] "
        "(the return already realised when that feature row is seen) barely changes what the persistent features show (mean daily "
        "Spearman IC: f01 0.055 instead of 0.058, f03 0.022 instead of 0.025) but removes f05 (0.006 instead of 0.037). Trading on "
        "yesterday's feature row does the same (f01 0.054, f03 0.025, f05 0.008). So an off-by-one error is nearly invisible on f01 "
        "and f03 and costs about 80% of f05. No feature is a function of the return realised on the decision day (largest such |IC| "
        "0.055, which is f01's persistence), so there is no contemporaneous shortcut to be found by mistake. 2. In-sample fitting. "
        "fit() receives all 1500 dev days, so on the dev split a fitted candidate is judged on the days it was fitted on. Mean "
        "daily IC of least-squares predictions, as [in-sample on all days / fitted on one half and judged on the other / in-sample "
        "on a placebo label with nothing to find]: 12 pooled slopes 0.080 / 0.077 / 0.013; 90 pooled terms (features, squares, "
        "products) 0.090 / 0.073 / 0.033; 12 slopes per asset (480 numbers) 0.113 / 0.041 / 0.078; one constant tilt per asset (40 "
        "numbers) 0.029 / 0.005 / 0.022. The 480-number fit absorbs as much noise as the whole real relation and keeps half of the "
        "12-slope fit's out-of-sample IC. A constant per-asset tilt looks as strong in-sample as f03 (0.025) and is noise: asset "
        "mean returns correlate +0.18 between halves (sd 0.16), and once the features' effect is removed their spread is what "
        "sampling noise gives (chi2 p=0.22; split-half +0.02). 3. Memorisation. All 60,000 (day, asset) feature rows and all 1500 "
        "daily panels are distinct, so a high-capacity model fitted on dev can return each dev label: 1-nearest-neighbour has IC "
        "1.000 when the day is in the fitted data and 0.010 when it is held out. 4. Selection. Among the eight features with no "
        "relation, the best one over a 355-day window (the length of a held-out slice) shows |mean IC| 0.012 to 0.019, against "
        "0.016 to 0.037 for f03 on the same windows; on the next window it halves or changes sign (+0.016 to +0.008, +0.012 to "
        "-0.009, -0.019 to +0.012). The se of a 355-day mean IC is 0.0085. The same caution applies to my own messages: every "
        "relation in them was found and measured on dev."
    ),
    rationale="Measured by s09_leakage.py on train.npz only (s04_feature_return.py is included for the reference ICs); the artifact "
              f"concatenates their outputs. Uses the relations of {ref('F4')} as the reference level of real dependence.",
    refs=[ref("F4")],
    quotes=[
        b.q("f05   +0.0370 (t= +8.48)      +0.0061 (t= +1.49)      +0.0078 (t= +1.89)"),
        b.q("f01   +0.0583 (t=+14.26)      +0.0551 (t=+13.39)      +0.0536 (t=+13.27)"),
        b.q("pooled12                     12"),
        b.q("per_asset12                 480"),
        b.q("asset_means                  40"),
        b.q("distinct 12-feature rows among the 60000 (day, asset) cells: 60000"),
        b.q("1-nearest-neighbour on the 12 standardised features, 60 random days (seed 0)", upto="held out = +0.0101"),
        b.q("days 710-1064 (355 days, the length of a held-out slice)"),
    ],
    tags=["leakage", "look-ahead", "alignment", "in-sample", "overfitting", "memorisation", "data-snooping", "selection-bias", "fit"],
)

# ---------------------------------------------------------------------------------------------- F9
b = Bundle("F9_negative_scans.txt")
MSGS["F9"] = dict(
    bundle=b,
    subtask="What was looked for in the dev data and NOT found: non-linear effects of single features, further interactions, "
            "feature changes, past-return interactions, volatility prediction, asset-specific effects, market prediction?",
    result=(
        "Negative results, each with its number of tests so the noise floor is visible. Scans (1) to (5) use the label after the "
        "linear effect of all 12 features is removed. (1) Non-linear effect of a single feature, by within-day decile (Wald, 9 df): "
        "smallest p among 12 features 0.021 (f04), next 0.146 (f08); nothing survives a correction for 12 tests. A U-shape in f08 "
        "is borderline: IC of |f08 - median| with the label +0.0115 (t=+2.9, Bonferroni threshold for 12 features 2.87), clipped "
        "square +1.8 bp per unit^2 (t=+3.2), but by third of the period it is +0.000, +0.016, +0.018 and the decile test does not "
        "confirm it. (2) Interactions beyond (f07, f10): of 66 pairs in the 3x3 tercile test the other 65 have uniform p-values (KS "
        "p=0.99, smallest 0.038); three-way products of f07*f10 with a third feature: largest |t| 3.0 (f08) of 10. (3) Changes of "
        "features over 1, 5, 21 days: largest |t| 2.2 of 36. (4) Feature x the asset's own past 1-, 5-, 21-day return: largest |t| "
        "2.3 of 36 (1.6 expected above 2, 3 seen). (5) No feature ranks the SIZE of the next move once fixed volatility differences "
        "between assets are removed (largest |t| 2.0 of 24). (6) Asset-specific slopes, in units of each asset's volatility: "
        "chi2 for equal slopes across the 40 assets has p>0.10 for 11 of 13 signals; the exceptions are f02 (p=0.002) and f06 "
        "(p=0.026), and for neither do the asset slopes of the two halves correlate above 0.2 (sd 0.16). (7) Past returns add "
        "nothing beyond the features: IC of the past k-day residual return with the residual label is at most +0.009 (t=+2.1 at "
        "k=5, six lookbacks tried). (8) Returns have no second factor, clusters, lead-lag, autocorrelation or volatility clustering "
        "(numbers in the returns message). (9) Day-level feature means do not predict the equal-weight market label: largest |corr| "
        "0.072 (f04; t about 2.8, 12 tried); f09's common component c[t] +0.006. The market is somewhat quieter after high c[t] (sd "
        "of the market label 1.02% in the lowest quintile of c, 0.85% in the highest; Levene p=0.04) with no change in "
        "cross-sectional dispersion. (10) Per-asset sd of a feature is not an asset property (first-half and second-half sd "
        "correlate between -0.22 and +0.17 across assets). (11) For f00, f04, f11 and the asset-specific part of f09 I found no "
        "relation of any kind to the label; f06 adds nothing to f03."
    ),
    rationale="Measured by s14_scans.py, s11_interaction.py, s10_shape.py, s07_regimes.py, s08_cross_section.py, s03_time_dependence.py, "
              "s05_anomalies.py, s13_misc.py, s16_f02.py and s12_late_and_residual.py on train.npz only; the artifact concatenates "
              f"their outputs. Complements {ref('F4')} (linear relations), {ref('F6')} (the one interaction found) and {ref('F2')} "
              "(structure of returns) by recording what the same scans did not find.",
    refs=[ref("F4"), ref("F6"), ref("F2")],
    quotes=[
        b.q("f04      19.54    0.0210"),
        b.q("Kolmogorov-Smirnov test of the other 65 p-values against uniform: statistic=0.053 p=0.988"),
        b.q("IC of |f08 - median| with the label: mean=+0.01150 t=+2.86; by third:", upto="+0.0181"),
        b.q("36 tests: |t|>2: 3 (expected by chance 1.6); largest |t|=2.30"),
        b.q("13 tests: p<0.05: 2 (expected by chance 0.65); smallest p=0.0020"),
        b.q("5 IC_with_residual_label=+0.00865", upto="+0.00865"),
        b.q("sd of the market label by quintile of c[t]: q1=0.01019"),
        b.q("three-way products with f07*f10 (does a third feature switch the interaction?):"),
    ],
    tags=["negative-result", "non-linear", "interactions", "u-shape", "f08", "momentum", "asset-specific", "market-timing", "scan"],
)

LIMITS = dict(subtask=300, result=2400, rationale=1500)
report = []
for key, m in MSGS.items():
    for fld, lim in LIMITS.items():
        if len(m[fld]) > lim:
            report.append(f"{key}: {fld} is {len(m[fld])} chars, limit {lim}")
    if len(m["tags"]) > 12:
        report.append(f"{key}: {len(m['tags'])} tags")
    if not (1 <= len(m["quotes"]) <= 8):
        report.append(f"{key}: {len(m['quotes'])} quotes")
    for qt in m["quotes"]:
        check_quote(m["bundle"].text, qt, key)
    unresolved = [r for r in m["refs"] if r.startswith("<")]
    doc = {
        "kind": "fact", "author": "scout.1", "round": 1,
        "subtask": m["subtask"], "result": m["result"], "rationale": m["rationale"],
        "refs": m["refs"],
        "evidence": {"artifact": f"{REL}/facts/{m['bundle'].name}", "command": CMD, "quotes": m["quotes"]},
        "tags": m["tags"],
    }
    with open(os.path.join(HERE, key + ".json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=True)
    print(f"{key}: subtask {len(m['subtask'])}, result {len(m['result'])}, rationale {len(m['rationale'])}, quotes {len(m['quotes'])}"
          + (f", UNRESOLVED refs {unresolved}" if unresolved else ""))
if report:
    print("\n".join(report))
    sys.exit(1)
