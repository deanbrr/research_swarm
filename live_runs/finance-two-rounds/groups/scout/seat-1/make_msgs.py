"""Builds the blackboard message files; quotes are pulled verbatim from the recon outputs."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REL = "groups/scout/seat-1/"
CMD = "uv run --no-project --with numpy --with scipy python -I groups/scout/seat-1/{0}.py <public data dir>/train.npz > groups/scout/seat-1/{0}.txt"
TXT = {n: open(os.path.join(HERE, n + ".txt"), encoding="utf-8").read().splitlines() for n in ("recon1", "recon2", "recon3")}


def q(name, section, prefix, upto=None):
    """the first line starting with `prefix` after the header line containing `section`; optionally cut after `upto`"""
    lines = TXT[name]
    start = next(i for i, l in enumerate(lines) if section in l)
    line = next(l for l in lines[start + 1:] if l.startswith(prefix)).strip()
    if upto is not None:
        line = line[: line.index(upto) + len(upto)]
    assert 6 <= len(line) <= 300, (len(line), line)
    return line


def msg(n, name, subtask, result, rationale, quotes, tags, refs=()):
    m = {"kind": "fact", "author": "scout.1", "round": 1, "subtask": subtask, "result": result,
         "rationale": rationale, "refs": ["file:" + REL + name + ".txt"] + list(refs),
         "evidence": {"artifact": REL + name + ".txt", "command": CMD.format(name), "quotes": quotes},
         "tags": tags}
    assert len(subtask) <= 300 and len(result) <= 2400 and len(rationale) <= 1500 and len(quotes) <= 8, n
    os.makedirs(os.path.join(HERE, "msgs"), exist_ok=True)
    with open(os.path.join(HERE, "msgs", f"m{n:02d}.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)


NOTE = " All numbers are descriptive statistics computed on the public dev file by the seat's script, not evaluator scores."

msg(1, "recon1",
    "Dev data structure, coverage and missingness: is train.npz complete and clean (NaN, inf, duplicates, stale rows, gaps)?",
    "train.npz holds features [1500,40,12] float32, fwd_returns [1500,40] float32, day_index 0..1499 consecutive, scored_from 0. "
    "No NaN or inf anywhere; no exact zeros in returns or features; no day whose feature panel or return row repeats the previous day. "
    "Each feature has only about 12.9k-14.8k distinct values among 60,000 cells: the features are stored at half precision "
    "(recon2.txt: features survive a float16 round trip unchanged, returns do not; returns have 59,982 distinct values). "
    "Cell-level repeats of the previous day's value occur at a rate of 0.0001-0.0011 per feature, the rate expected from that quantisation, "
    "so no stale-value or forward-fill pattern was found. No missing-data mask, no calendar and no asset metadata exist in the file." + NOTE,
    "recon1.py section 1 produced the quoted lines of recon1.txt; the float16 round-trip line is in recon2.txt section A (file ref).",
    [q("recon1", "1 STRUCTURE", "day_index consecutive"), q("recon1", "1 STRUCTURE", "NaN count features"),
     q("recon1", "1 STRUCTURE", "NaN count fwd_returns"), q("recon1", "1 STRUCTURE", "exact zeros in fwd_returns"),
     q("recon1", "1 STRUCTURE", "feature f00"), q("recon1", "1 STRUCTURE", "feature f05"),
     q("recon1", "1 STRUCTURE", "days whose whole feature panel"), q("recon1", "1 STRUCTURE", "days whose return row")],
    ["data-quality", "missingness", "structure", "float16"], ["file:" + REL + "recon2.txt"])

msg(2, "recon1",
    "Dev split returns: distribution, tails, cross-sectional dependence, autocorrelation and volatility clustering of fwd_returns?",
    "Pooled daily returns: std 2.09%, skew -0.05, excess kurtosis 1.92; 0.96% of cells beyond 3 sd (normal 0.27%), largest |z| 7.8, range -14.4% to +16.3%. "
    "Per-asset daily vol runs 1.52%-2.79% (ratio 1.84). Equal-weight market: daily std 0.95%, mean -0.7 bp/day. "
    "Cross-section: mean pairwise correlation 0.197 (min 0.05, max 0.38); the first eigenvalue of the correlation matrix carries 22.4% and the next seven 2.4-2.7% each; "
    "after removing the daily cross-sectional mean the top eigenvalue share is 3.5% (flat spectrum), i.e. one common factor and no visible sector blocks. "
    "Time: lag-1..21 autocorrelations of the market, of single assets and of cross-sectionally demeaned assets are inside the +/-0.051 band "
    "except market lag 10 = -0.065; autocorrelation of |market return|, of the daily cross-sectional dispersion and of |demeaned asset return| is inside the band at every lag tested except |market| lag 5 = +0.057 (two exceedances among 36 cells), "
    "so there is no volatility clustering. Cross-sectional rank autocorrelation of returns is small and positive: +0.009 (t 2.2) at lag 1, +0.012 (t 2.8) at lag 2, zero by lag 10. "
    "recon2.txt section G adds: by 250-day block the market daily std is 0.0088-0.0099 and the mean cross-sectional dispersion 0.0182-0.0186; 60-day rolling pooled std has max/min 1.12; "
    "per-asset vol and beta rank-persist between halves (Spearman 0.96 and 0.83), per-asset mean return does not (0.13, p 0.44)." + NOTE,
    "recon1.py sections 3-5 produced the quoted lines of recon1.txt; the block/half comparisons are in recon2.txt section G (file ref).",
    [q("recon1", "3 RETURN MARGINALS", "pooled returns: skew"), q("recon1", "3 RETURN MARGINALS", "share of |z|>3", "max |z| = 7.79"),
     q("recon1", "3 RETURN MARGINALS", "per-asset daily vol: min"), q("recon1", "4 CROSS-SECTIONAL", "pairwise return correlation"),
     q("recon1", "4 CROSS-SECTIONAL", "top 8 eigenvalue shares of return"), q("recon1", "4 CROSS-SECTIONAL", "top 8 eigenvalue shares after"),
     q("recon1", "5 TIME DEPENDENCE", "lag  1: market_acf"), q("recon1", "cross-sectional (rank) autocorrelation", "lag  2:")],
    ["returns", "tails", "autocorrelation", "volatility-clustering", "correlation"], ["file:" + REL + "recon2.txt"])

msg(3, "recon1",
    "Dev split features: scaling, tails, common components, persistence over time and correlation between the 12 features?",
    "Scaling: ten features are roughly unit-normal pooled (std 0.94-1.01, |skew| < 0.12, excess kurtosis < 0.2). Exceptions: f05 has pooled std 2.57, range -36..+34, excess kurtosis 35; "
    "f08 has excess kurtosis 3.9 and range -9.7..+12.4. Features are NOT cross-sectionally standardised: the daily cross-sectional mean has std 0.15-0.17 over days (about 1/sqrt(40)) "
    "for ten features (f05: 0.375, a consequence of its scale). f09 is different: its daily cross-sectional mean has std 0.83 while its average within-day std is only 0.43, so f09 is mostly a market-wide (common to all assets) series; "
    "its within-day ranking has no persistence (rank autocorrelation 0.01 at lag 1). "
    "Persistence (per-asset lag-1 / lag-5 / lag-21 autocorrelation): f00 0.98/0.89/0.60, f07 0.97/0.84/0.48, f10 0.97/0.84/0.48, f01 0.95/0.77/0.32, f11 0.93/0.67/0.19, "
    "f06 0.90/0.58/0.08, f03 0.90/0.57/0.10, f02 0.80/0.32/0.00, f08 0.60/0.08/-0.02; f04 and f05 are serially independent (0.01/0.00/0.00). "
    "Between-feature dependence: the only correlated pair is f03-f06 (mean daily cross-sectional Spearman +0.677); every other pair is within +/-0.045. "
    "Share of pooled variance that is between assets (fixed asset effects) is at most 5.5% (f10) and 5% (f00), in line with their slow decay." + NOTE,
    "recon1.py sections 2, 6 and 7 produced the quoted lines of recon1.txt.",
    [q("recon1", "2 FEATURE MARGINALS", "f05"), q("recon1", "2 FEATURE MARGINALS", "f08"),
     q("recon1", "per-day cross-sectional mean and std", "f09"), q("recon1", "per-day cross-sectional mean and std", "f03"),
     q("recon1", "6 FEATURE PERSISTENCE", "f09"), q("recon1", "6 FEATURE PERSISTENCE", "f04"), q("recon1", "6 FEATURE PERSISTENCE", "f01"),
     q("recon1", "7 FEATURE-FEATURE", "largest |corr| feature pairs")],
    ["features", "scaling", "persistence", "f09", "f05", "collinearity"])

msg(4, "recon2",
    "Which of the 12 features are related to the next-day return on the dev split, how strongly, and is the relation stable across sub-periods?",
    "Mean daily cross-sectional Spearman between features[t] and fwd_returns[t] (the tradable label), 1500 days, standard error about 0.0041: "
    "f01 +0.058 (t 14.3), f05 +0.037 (t 8.5), f03 +0.025 (t 5.9), f06 +0.012 (t 2.9). The other eight (f00, f02, f04, f07, f08, f09, f10, f11) lie between -0.0025 and +0.0031, |t| < 1. "
    "Stability by third (days 0-499 / 500-999 / 1000-1499): f01 0.059/0.054/0.062; f05 0.042/0.039/0.031; f03 0.028/0.032/0.014; f06 0.011/0.020/0.005. "
    "By 250-day block f03 reads 0.022 0.034 0.032 0.033 0.021 0.007 (block standard error about 0.010), i.e. the incumbent's feature is weakest in the last 250 dev days; f01 stays 0.049-0.068 in all six blocks. "
    "Noise floor for comparison: among the eight null features single 250-day block means reach +0.028 (f02) and -0.027 (f10). "
    "Quintile means of next-day demeaned return (bp): f01 -14.8/-7.7/+2.6/+4.7/+15.3 (monotone), f05 -7.9/-3.8/-1.0/+3.3/+9.4 (monotone), f03 -4.7/-1.4/-1.9/-0.4/+8.3 (the top quintile carries most of it). "
    "Jointly (per-day cross-sectional OLS on within-day z-scores, recon3.txt section F): f01 +11.2 bp per sd (t 11.8), f05 +5.8 (t 6.1), f03 +5.2 (t 4.0), all with the same sign and similar size in both halves; "
    "every other coefficient has |t| <= 1.4 on the full period. Daily IC series of f01, f03 and f05 are mutually uncorrelated (|corr| <= 0.053) and serially uncorrelated (recon3.txt section D). "
    "Per asset, the time-series relation is positive for 39/40 (f01), 37/40 (f03), 39/40 (f05) with across-asset spread equal to sampling noise (recon3.txt section E)." + NOTE,
    "recon2.py sections C and E produced the quoted lines of recon2.txt; the joint regression, IC co-movement and per-asset figures are in recon3.txt sections D-F (file ref).",
    [q("recon2", "C LABEL IC", "f01", "+0.0620( +8.7)"), q("recon2", "C LABEL IC", "f05", "+0.0311( +4.1)"),
     q("recon2", "C LABEL IC", "f03"), q("recon2", "C LABEL IC", "f06", "+0.0051( +0.7)"),
     q("recon2", "C LABEL IC", "standard error of a mean daily IC"),
     q("recon2", "E MONOTONICITY", "f01"), q("recon2", "E MONOTONICITY", "f03"), q("recon2", "E MONOTONICITY", "f05")],
    ["information-coefficient", "f01", "f03", "f05", "stability", "null-features"], ["file:" + REL + "recon3.txt"])

msg(5, "recon3",
    "What are the extreme values of f05 on the dev split: data errors, heavy tails or a regime, and how do they interact with the label?",
    "f05's heavy tail is a day-level scale switch, not cell-level outliers. On 84 of 1500 days (5.6%) the whole cross-section of f05 is about 10 times wider: "
    "cross-sectional std 7.1-13.5 (mean 9.9) on those days against a mean of 0.99 (max 1.36) on the other 1416 days, with no day in between (none between 1.5 and 3). "
    "The burst days are scattered (first at day 34, last at 1469, median gap 12, 9-20 per 250-day block), not serially dependent (P(burst | burst the day before) 0.048 vs 0.056 unconditional), "
    "and no other feature changes scale on them (ratios 0.98-1.02). After per-day z-scoring f05 is close to normal on both kinds of day (excess kurtosis -0.14 and -0.24). "
    "The label relation differs sharply: mean daily Spearman of f05 with the next-day return is +0.263 (t 16.3, n 84) on burst days and +0.024 (t 5.5, n 1416) on the others. "
    "Burst days hold 86% of the pooled sum of squares of raw f05, so any pooled, un-normalised statistic of f05 is determined by them: pooled Pearson correlation with the demeaned next-day return is +0.064 raw and +0.035 after per-day z-scoring. "
    "A burst is identifiable from the feature row of the day itself (its cross-sectional spread), i.e. from information available at the close. "
    "f05 is serially independent, and its relation to returns exists only at the label offset (offset +1 day: +0.008, see recon2.txt section B). "
    "Returns on burst days: mean |market return| 0.0088 vs 0.0075, cross-sectional dispersion 0.0191 vs 0.0183. On burst days f01 keeps its relation (+0.047) while f03 shows none (-0.0005, n 84, noisy)." + NOTE,
    "recon3.py section A produced the quoted lines of recon3.txt; the offset profile of f05 is in recon2.txt section B (file ref).",
    [q("recon3", "A f05 BURST DAYS", "per-day cross-sectional std of f05"), q("recon3", "A f05 BURST DAYS", "days with xs std of f05 > 3"),
     q("recon3", "A f05 BURST DAYS", "xs std of f05 on burst days"), q("recon3", "A f05 BURST DAYS", "label IC of f05"),
     q("recon3", "A f05 BURST DAYS", "pooled Pearson corr of f05"), q("recon3", "A f05 BURST DAYS", "share of the pooled sum of squares"),
     q("recon3", "A f05 BURST DAYS", "P(burst at t | burst at t-1)"), q("recon3", "A f05 BURST DAYS", "burst days per 250-day block")],
    ["f05", "outliers", "regime", "scale-switch", "normalisation"], ["file:" + REL + "recon2.txt"])

msg(6, "recon2",
    "How fast would a book built on each single feature change from day to day (feature persistence against the turnover limit of 0.5), and do f03 and f06 carry separate information?",
    "Own computation of sum|w[t]-w[t-1]| for rank-minus-mean-rank weights scaled to gross 1 (the incumbent's construction applied to each feature; a property of the feature's persistence, not the evaluator's turnover metric): "
    "f00 0.20, f10 0.24, f07 0.24, f01 0.30, f11 0.36, f06 0.42, f03 0.42 (median 0.415, 95th percentile 0.56), f02 0.59, f08 0.79, f04 1.32, f05 1.33, f09 1.33. "
    "So the three label-related features differ by a factor of four in day-to-day change: f01 0.30, f03 0.42, f05 1.33 (f05 is serially independent). "
    "f03 vs f06: cross-sectional Spearman +0.677 on the same day, +0.61 at one day's lead or lag, +0.39 at five days, symmetric in both directions; their daily label-IC series correlate +0.68. "
    "f06 residualised on f03 within the day has label IC -0.0066 (t -1.6); f03 residualised on f06 keeps +0.0190 (t 4.5). On the dev split f06 therefore shows no relation to the label beyond what it shares with f03." + NOTE,
    "recon2.py sections J and I produced the quoted lines of recon2.txt.",
    [q("recon2", "J DAILY CHANGE", "f01:"), q("recon2", "J DAILY CHANGE", "f03:"), q("recon2", "J DAILY CHANGE", "f05:"),
     q("recon2", "J DAILY CHANGE", "f00:"), q("recon2", "I DO FEATURES ECHO", "f03 vs f06 lead/lag"),
     q("recon2", "I DO FEATURES ECHO", "daily IC series of f03 and f06"), q("recon2", "I DO FEATURES ECHO", "IC of f06 residualised on f03")],
    ["turnover", "persistence", "f03", "f06", "redundancy"])

msg(7, "recon3",
    "Lead/lag structure on the dev split: do features relate to past and future returns beyond the label, and do past returns alone predict the next-day cross-section?",
    "Mean daily cross-sectional Spearman of feature[t] with fwd_returns[t+h]. f01 is nearly symmetric around the label: h=-21 +0.023, -10 +0.037, -5 +0.050, -1 +0.055, 0 +0.058, +1 +0.054, +5 +0.046, +10 +0.033, +21 +0.021, about zero at +/-63. "
    "f03 is narrower: -5 +0.014, -1 +0.022, 0 +0.025, +1 +0.025, +5 +0.014, +10 +0.010, zero by +/-21. f05 is a spike at h=0 only (+0.037; -1 +0.006, +1 +0.008). "
    "Consequences that are facts about the data: (a) f01 and f03 are as correlated with returns already realised as with the label, so they co-move with trailing returns "
    "(f01 vs trailing 21-day return: +0.155; f03 vs trailing 5-day return: +0.036, recon2.txt section I); (b) for f01 and f03 a one-day misalignment between features and labels changes the measured relation by about 5% (f01) and 11% (f03), "
    "whereas for f05 it removes it, so only f05 reveals an off-by-one alignment error. "
    "Returns alone: the trailing W-day mean return has label IC +0.009 (t 2.2) for W=1, +0.018 (t 4.4) for W=5, +0.009 (t 2.0) for W=21, +0.005 for W=63, +0.008 for W=126, +0.007 for W=252. "
    "After residualising on f01 within the day: W=5 keeps +0.011 (t 2.8), W=21 falls to -0.0001 and W=63 to -0.0015. The W=5 figure is unstable by half: +0.009 in the first half, +0.028 in the second." + NOTE,
    "recon3.py sections B and C produced the quoted lines of recon3.txt; the feature vs trailing-return table is in recon2.txt section I (file ref).",
    [q("recon3", "B LONG LEAD/LAG", "f01", "h=+21:+0.0210"), q("recon3", "B LONG LEAD/LAG", "f03", "h=+21:+0.0011"),
     q("recon3", "B LONG LEAD/LAG", "f05", "h=+1:+0.0078"),
     q("recon3", "C RETURNS-ONLY", "W=  1:", "IC=+0.0064 (t=+1.5)"), q("recon3", "C RETURNS-ONLY", "W=  5:", "IC=+0.0114 (t=+2.8)"),
     q("recon3", "C RETURNS-ONLY", "W= 21:", "IC=-0.0001 (t=-0.0)"), q("recon3", "C RETURNS-ONLY", "W= 63:", "IC=-0.0015 (t=-0.4)")],
    ["lead-lag", "momentum", "f01", "alignment", "leakage"], ["file:" + REL + "recon2.txt"])

msg(8, "recon2",
    "Is there a regime variable on the dev split? Does the market-wide feature f09 (or the sub-period) change how the other features relate to the next-day return, and do feature levels drift?",
    "f09's daily cross-sectional mean is a slow series: std 0.83, range -2.7..+2.8, autocorrelation 0.93 at lag 1, 0.73 at lag 5, 0.29 at lag 21, 0.21 at lag 63; 158 sign changes in 1500 days (mean run 9.4 days). "
    "Its level drifts across the sample: pooled mean of f09 is -0.03, -0.20, +0.59 in the three 500-day thirds, and the share of days with a positive cross-sectional mean is 0.67 0.42 0.43 0.38 0.72 0.79 by 250-day block. "
    "Any standardisation of f09 with full-dev-sample moments therefore uses a level that the early days did not have. The other eleven features have third-by-third means within +/-0.14 and stds within 5%. "
    "f09 does not predict the market (corr of its cross-sectional mean with the next-day market return +0.006) nor the cross-section (label IC 0.0001); with |market return| the correlation is -0.073. "
    "Conditioning the label ICs on the sign of f09's cross-sectional mean (854 positive days, 646 non-positive): f01 0.066 vs 0.049 (difference t +2.07), f03 0.020 vs 0.030 (t -1.16), f06 0.006 vs 0.021 (t -1.80), "
    "f00 -0.006 vs +0.010 (t -1.95), f05 0.037 vs 0.037 (t +0.07). By tercile of f09's mean, f03 reads 0.029 / 0.036 / 0.009 and f06 0.020 / 0.018 / -0.002 (low / mid / high). "
    "With twelve features tested, the largest |t| of 2.07 is what chance alone would produce; the f03 weakness in the high tercile coincides in time with the last 250-day blocks, where f09 is mostly positive, so the two readings (regime or period) are confounded on dev. "
    "No start-up transient in the first 20 days except that f05 has no burst day there (std 1.01 vs 2.59 after)." + NOTE,
    "recon2.py sections D and H produced the quoted lines of recon2.txt.",
    [q("recon2", "D LABEL IC OF EACH FEATURE", "f09 cross-sectional mean series"), q("recon2", "D LABEL IC OF EACH FEATURE", "share of days with f09 xs-mean > 0 in six"),
     q("recon2", "D LABEL IC OF EACH FEATURE", "corr(f09 xs-mean[t], market fwd return[t])", "= +0.0056"),
     q("recon2", "feat   IC|f09mean>0", "f01"), q("recon2", "feat   IC|f09mean>0", "f03"), q("recon2", "same split for terciles", "f03"),
     q("recon2", "H FEATURE LEVEL", "f09"), q("recon2", "H FEATURE LEVEL", "f10")],
    ["regime", "f09", "drift", "conditional-ic", "normalisation"])

msg(9, "recon2",
    "Looked for and not found on the dev split: calendar periodicity, persistent per-asset mean returns, volatility or asset-specific effects in the features, and any relation of the remaining features to the label",
    "Negative findings, each with its measurement. (1) Periodicity: by t mod 5 the market mean is +4.6, +0.4, +4.3, -6.7, -6.1 bp with standard error about 5.5 bp each, and the cross-sectional dispersion is 0.0181-0.0187 in all five classes: no weekday-like pattern. "
    "(2) Asset fixed effects in returns: per-asset mean daily return ranges -12.8..+14.4 bp with t-statistics between -2.07 and +2.44 across 40 assets, and its rank correlation between the two halves is +0.13 (p 0.44): not distinguishable from noise. "
    "(3) No feature is a proxy for volatility: the IC of each feature against trailing 21-day asset volatility is at most 0.022 in absolute value (f07 -0.022, f10 +0.020, f11 -0.019), and |feature| against |next-day demeaned return| is at most 0.011. "
    "(4) Eight features (f00, f02, f04, f07, f08, f09, f10, f11) show no label relation at any offset from -5 to +10 days beyond isolated |t| values up to 2.3 among 72 cells. "
    "(5) f08's tail is cell-level (340 cells beyond 4 robust sd spread over 316 days, at most 2 per day, 45-63 per 250-day block) and carries no label relation: pooled Pearson -0.0009, Spearman +0.0024. "
    "(6) Return variance by half: Levene p 0.044 with pooled std 0.0209-0.0212 by block, a difference of about 2%." + NOTE,
    "recon2.py sections K, G, I, B and F produced the quoted lines of recon2.txt; the per-asset mean-return t range is in recon1.txt section 3 (file ref).",
    [q("recon2", "K PERIODICITY", "t mod 5 = 0"), q("recon2", "K PERIODICITY", "t mod 5 = 3"),
     q("recon2", "G REGIMES", "per-asset mean return, Spearman"), q("recon2", "I DO FEATURES ECHO", "f07"),
     q("recon2", "B LEAD/LAG", "f04"), q("recon2", "F OUTLIERS", "f08: share beyond 4 robust sd"),
     q("recon2", "F OUTLIERS", "f08: Pearson pooled corr"), q("recon2", "G REGIMES", "Levene test")],
    ["negative-result", "periodicity", "fixed-effects", "f08", "null-features"], ["file:" + REL + "recon1.txt"])

print("written", sorted(os.listdir(os.path.join(HERE, "msgs"))))
