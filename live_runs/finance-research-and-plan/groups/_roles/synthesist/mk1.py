"""Builds the evidence messages (two facts, one dead end) and checks lengths and that every quote is verbatim in its artifact."""
import json

D = "groups/_roles/synthesist/"


def chk(m, art=None):
    assert len(m["subtask"]) <= 300, ("subtask", len(m["subtask"]))
    assert len(m["result"]) <= 2400, ("result", len(m["result"]))
    assert len(m["rationale"]) <= 1500, ("rationale", len(m["rationale"]))
    if art:
        txt = open(art, encoding="utf-8").read()
        for q in m["evidence"]["quotes"]:
            assert q in txt, ("quote missing", q)
            assert 6 <= len(q) <= 300, ("quote len", len(q), q)
    print(m["kind"], "ok", len(m["subtask"]), len(m["result"]), len(m["rationale"]))


f1 = {
    "kind": "fact", "author": "synthesist", "round": 1,
    "subtask": "Do any two of the eight dev features with no marginal relation to the next-day return (f00, f02, f04, f07, f08, f09, f10, f11) carry a relation jointly (an interaction), and is anything else of second or third order present?",
    "result": (
        "Yes, exactly one. The product f07 x f10 (raw values, same day, same asset) has mean daily cross-sectional Pearson IC +0.0320 against the label (t 7.69, 1500 days; rank IC +0.0268, t 6.39), although f07 alone has IC -0.0033 (t -0.82) and f10 alone -0.0008 (t -0.18). It is the only hit in a scan of 152 second-order and time-transform tests (78 squares and pairwise products, 1- and 5-day changes, trailing means, past-return interactions) on the label residualised on f01, f03, f05: 0.41 tests beyond |t| 3 expected by chance; the next largest is f08 squared, t 2.84. "
        "Stability: IC by 300-day block +0.0321 +0.0328 +0.0307 +0.0412 +0.0235 (block s.e. 0.0093); first half +0.0296 (t 5.29), second half +0.0345 (t 5.58). "
        "Form: a product, not a sign rule (sign(f07) x f10 0.0256, sign x sign 0.0166). Mean day-demeaned label by sign quadrant: both negative +3.26 bp, both positive +2.35 bp, mixed -1.91 and -4.39 bp (s.e. 1.5 bp). "
        "It is slow: IC against the return s rows after the label 0.0311 at s=1, 0.0257 at s=5, 0.0160 at s=10, 0.0091 at s=20; cross-sectional rank autocorrelation 0.899 / 0.648 / 0.222 at lags 1 / 5 / 20; a gross-1 demeaned-rank book on it turns over 0.352 a day (f01 0.301, f03 0.423 by the same code). It is unrelated to the known signals: its daily cross-sectional correlation with each of the 12 features is within +/-0.03. "
        "Size: pooled OLS on day-demeaned data gives 5.74 bp per unit of the product, 5.65 bp per cross-sectional std (f01 10.88, f03 4.42, f05 12.03); R^2 rises from 0.00820 to 0.00912; fitted on days 0-749, R^2 on days 750-1499 rises from 0.00696 to 0.00799. Against the label of a randomly permuted day, 20 permutations give max |t| 2.09. "
        "Nothing else was found: the other 27 pairs among the eight features stay below |t| 2.3; the 220 triple products of distinct features give 0 beyond |t| 3 (0.59 by chance); 95 day-level gating tests (daily IC of f01, f03, f05 or the product against the daily mean or std of each feature) give 4 outside the 95% band (4.8 by chance); AR(1) innovations and absolute values of each feature (48 tests) give none beyond |t| 3. "
        "Descriptive statistics of the public dev file; whole-file figures are in-sample; no evaluator call was made."),
    "rationale": "Computed by scan1.py (the 152-test scan), scan2.py (form, stability, decay, turnover, half-sample fit, permutation control), scan4.py (triples, day-level gating) and scan6.py (innovations, absolute values) in my seat directory; outputs concatenated in evidence_interaction.txt. M000005 (scout.1) is the table of marginal relations in which f07 and f10 show nothing and which gives the linear R^2 of 0.0083 this adds to. M000003 (scout.1) gives the persistence of f07 and f10 (lag-1 rank autocorrelation 0.957, 0.959) that makes their product slow. M000007 (scout.1) is the earlier scan of daily ICs against daily feature means, which could not see an asset-level product.",
    "refs": ["M000005", "M000003", "M000007"],
    "evidence": {
        "artifact": D + "evidence_interaction.txt",
        "command": "cd groups/_roles/synthesist; run scan1.py, scan2.py, scan4.py, scan6.py with: uv run --no-project --with numpy python <script>  (outputs concatenated in that order)",
        "quotes": [
            "product of raw values           pearson IC +0.0320 t  +7.69 n 1500",
            "f07 alone                       pearson IC -0.0033 t  -0.82 n 1500 | f10 alone IC -0.0008 t  -0.18 n 1500",
            "blocks: +0.0321 +0.0328 +0.0307 +0.0412 +0.0235",
            "first half IC +0.0296 t  +5.29 n 750 | second half IC +0.0345 t  +5.58 n 750",
            "mean daily sum|w_t - w_t-1| of a gross-1 demeaned-rank book on the product: 0.352",
            "fitted on days 0-749, R^2 on days 750-1499: without product 0.00696; with product 0.00799",
            "TOTAL TESTS 152; expected count with |t|>2 by chance 6.9, |t|>3 0.41",
            "tests 220; |t|>2: 9 (chance 10.0); |t|>3: 0 (chance 0.59",
        ]},
    "tags": ["interaction", "f07", "f10", "nonlinearity", "hidden-signal", "scan", "multiple-comparisons"],
}
chk(f1, "evidence_interaction.txt")
json.dump(f1, open("msg_f1.json", "w", encoding="utf-8"), indent=1)

f2 = {
    "kind": "fact", "author": "synthesist", "round": 1,
    "subtask": "Is the size of the feature effect (in return units) the same for every asset, or does it scale with the asset's volatility? What does that imply for risk weighting, and does any feature, square or product predict the size of the next move?",
    "result": (
        "It scales with volatility, about one for one. Per-asset time-series slope of the day-demeaned label on the pooled four-term fitted value (f01, f03, raw f05, f07 x f10; 1.0 = the pooled effect): mean 0.991, s.d. across the 40 assets 0.319 against a mean standard error of 0.266 for one slope. The slope rises with the asset's residual volatility (137 to 251 bp): correlation across assets +0.520 (95% band about +/-0.31); log-log slope +0.98, where 0 would mean the same effect in return units for every asset and 1 an effect proportional to volatility. The 20 lowest-vol assets (mean vol 157 bp) have mean slope 0.851, the 20 highest (209 bp) 1.132; s.e. of each group mean about 0.059. The ratio of the two slopes, 1.33, equals the ratio of the two vols, 1.33. "
        "So on the dev file the features predict the return in units of the asset's own volatility: expected return of asset i is about vol_i times one common function of the features. This is the same thing scout.1 saw from the other side: the per-asset rank correlation of f01 with the label does not differ across assets beyond noise. "
        "What follows by arithmetic (not measured, not scored): a pooled fit in raw return units gives every asset the same coefficient and so understates the effect for high-vol assets and overstates it for low-vol ones, by up to the vol ratio of 1.84; under this structure the mean-variance weight (expected return / variance) is the common forecast divided by vol_i, so dividing a pooled raw-unit forecast by the asset's VARIANCE corrects twice. "
        "Size of the next move: |residual| / asset vol against the 12 features, their squares and the 66 pairwise products (90 tests) gives 6 beyond |t| 2 (4.1 by chance) and one beyond 3 (f05 x f11, t 3.02; 0.24 by chance). No usable predictor of the size of the move was found, in line with scout.1's 24 single-feature tests. "
        "Descriptive statistics of the public dev file; the fitted value uses whole-file coefficients (4 numbers on 60,000 cells); no evaluator call was made."),
    "rationale": "Computed by scan8.py in my seat directory; output in scan8_out.txt. M000008 (scout.1) supplies the two observations this joins: per-asset rank correlations of f01, f03, f05 with the label vary no more than noise (its item 3), and per-asset volatility is highly predictable out of sample (its item 4), where it also reports the 24 single-feature tests of move size that part A here extends to squares and products. M000004 (scout.1) gives the per-asset volatility range (152-279 bp, ratio 1.84) and its stability over time.",
    "refs": ["M000008", "M000004"],
    "evidence": {
        "artifact": D + "scan8_out.txt",
        "command": "cd groups/_roles/synthesist; uv run --no-project --with numpy python scan8.py > scan8_out.txt",
        "quotes": [
            "correlation of slope with vol across the 40 assets: +0.520 (95% band about +/-0.31); log-log slope +0.98",
            "20 lowest-vol assets: mean slope 0.851 (mean vol 157 bp); 20 highest-vol: mean slope 1.132 (mean vol 209 bp); se of each group mean about 0.059",
            "slopes: mean 0.991 sd across assets 0.319; mean standard error of one slope 0.266",
            "tests 90; |t|>2: 6 (chance 4.1); |t|>3: 1 (chance 0.24",
        ]},
    "tags": ["volatility", "risk-weighting", "heteroskedasticity", "per-asset", "inverse-vol"],
}
chk(f2, "scan8_out.txt")
json.dump(f2, open("msg_f2.json", "w", encoding="utf-8"), indent=1)

d1 = {
    "kind": "dead_end", "author": "synthesist", "round": 1,
    "subtask": "Two cost-side ideas sized on dev: (a) run the ordinary-day book at half gross exposure and the f05 burst-day book at full exposure (the score is scale-free, the limits are not); (b) use f05 on ordinary days only to time the slow book's trades. Does either move anything?",
    "result": (
        "Neither did, in a descriptive simulation on days 750-1499 (coefficients fitted on days 0-749; books proportional to a linear forecast; the problem's cost rule; these are not evaluator scores and no candidate was evaluated). "
        "(a) Slow book (f01, f03, f07 x f10) at gross 1 on ordinary days: mean gross 16.60 bp, std 38.55 bp. All-signal book (plus raw f05) on the 41 burst days: 53.83 bp, std 36.48 bp. Daily net series over the 750 days: gross 1 every day with the all-signal book on burst days: mean 14.30 bp, std 39.10 bp, turnover 0.433. Gross 0.51 on ordinary days and 1 on burst days: mean 8.33 bp, std 22.69 bp, turnover 0.261, gross >= 0.5 on every day. The two (mean, std) pairs are in the same proportion to within half a percent. The parts show why: after the rescaling the burst-day mean (43.74 bp) is seven times the ordinary-day mean (6.29 bp), and that difference between day types adds to the deviation what the smaller ordinary book takes out. For scale, the slow book alone, ignoring f05: mean 12.65 bp, std 38.51 bp, turnover 0.338; so switching books on burst days is where f05 pays, and how the two day types are sized against each other is not. One by-product: halving the ordinary book cut turnover from 0.433 to 0.261 with the proportion unchanged, so the 0.5 turnover limit does not bind a book of this kind. "
        "(b) Slow target with a per-asset no-trade band of half-width q (trade to the nearest edge). TIMED defers any trade that goes against today's sign of day-demeaned f05 unless the gap exceeds 3q. Mean gross minus 10 bp x turnover, bp per day on ordinary days, band alone vs timed: q=0.002 13.81 vs 13.90; q=0.004 14.22 vs 14.49; q=0.006 14.50 vs 14.70; q=0.008 14.67 vs 14.50. Control with f05 taken from a random other day, q=0.004: 14.24. The timer is worth at most about 0.3 bp a day on a base of 14 bp and changes sign by q=0.008; the band itself moves the same quantity from 13.2 (no band: 16.60 bp gross, turnover 0.337) to 14.7. The standard error of a 750-day mean at this std is about 1.4 bp, so neither effect can be resolved on dev."),
    "rationale": "Computed by scan3.py and scan9.py in my seat directory; outputs concatenated in evidence_cost_ideas.txt. M000006 (scout.1) is the burst fact that suggested (a): 5.6% of days carry a tenfold f05 scale and most of its relation. M000067 (scout.2.2) is the source for the premise of (a): under a purely proportional cost both mean and cost scale linearly with book size, so the ratio is scale-free while the turnover and active-fraction limits are not. M000071 (scout.2.2, abstract only) is the idea tested in (b): a signal too fast to trade alone can time the trades of a slower book. M000074 (scout.3.1) gives the band form used in (b): no trade inside, move to the nearest edge.",
    "refs": ["M000006", "M000067", "M000071", "M000074"],
    "evidence": {
        "artifact": D + "evidence_cost_ideas.txt",
        "command": "cd groups/_roles/synthesist; run scan3.py then scan9.py with: uv run --no-project --with numpy python <script>  (outputs concatenated in that order)",
        "quotes": [
            "slow book, ordinary days           days  709  mean gross  16.60 bp  std  38.55 bp",
            "all-signal book, burst days        days   41  mean gross  53.83 bp  std  36.48 bp",
            "gross 1 every day, all-signal book on burst days: daily net mean 14.30 bp, std 39.10 bp",
            "gross 0.51 on ordinary days, all-signal book at gross 1 on burst days: daily net mean 8.33 bp, std 22.69 bp",
            "slow book only, gross 1 every day: daily net mean 12.65 bp, std 38.51 bp",
            "q=0.004 LAZY  mean gross  16.39 bp  std  38.07  turnover 0.217  gross-minus-10bp*turnover  14.22 | TIMED mean gross  16.48 bp  std  38.16  turnover 0.199  gross-minus-10bp*turnover  14.49",
            "q=0.004 TIMED-PLACEBO mean gross  16.23 bp  std  38.08  turnover 0.199  gross-minus-10bp*turnover  14.24",
            "q=0.008 LAZY  mean gross  16.19 bp  std  37.40  turnover 0.152  gross-minus-10bp*turnover  14.67 | TIMED mean gross  15.80 bp  std  37.02  turnover 0.130  gross-minus-10bp*turnover  14.50",
        ]},
    "tags": ["gross-exposure", "time-allocation", "f05", "burst", "trade-timing", "no-trade-band", "sizing"],
}
chk(d1, "evidence_cost_ideas.txt")
json.dump(d1, open("msg_d1.json", "w", encoding="utf-8"), indent=1)
