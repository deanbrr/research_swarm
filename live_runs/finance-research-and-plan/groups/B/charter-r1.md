# Charter, round 1, group B: Walk-forward fitted forecast: what to fit and how long to remember

Author: director. Status: new. Seats: 1.

This charter is a set of questions to answer and tests to run. Nothing in it is a finding: every message it cites is unverified scout or synthesist evidence measured on the public dev file, and no number in it is an evaluator score.

| | |
|---|---|
| Approach family | Estimated linear forecast refit online inside positions(): pooled cross-sectional ridge regression, with the term set, the label horizon, the units and the memory as design variables. Fails through estimation noise, a look-ahead label or drift. |
| Problem variant | Forecast quality with a plain book (weights proportional to forecast); turnover is controlled through the label horizon, not through a trading rule. |
| Information share | The problem class's combination literature (M000030, M000033), the far-field accuracy law and estimator benchmark (M000001, M000012), decay and re-estimation (M000015), forgetting against windows (M000028), cost-aware weighting of fast signals (M000057). This group is deliberately given no named second-order term: its second-order ridge is the generic-learner control. |
| Success | Claim to test: a learner fitted only on history beats REF with paired t >= 2 on days >= 250, in each third, and still does when REF is given the same turnover. Plus a one-factor-at-a-time table (terms, label horizon, units, memory) with paired t against the base learner, and the named top second-order coefficients of the 90-term model. |
| Stop when | The base learner and all its one-factor variants tie with REF at equal turnover (\|t\| < 2): post the table as a dead end ('two fixed weights are enough on dev') and submit the base learner as finalist only if it is healthy. |
| Forecast | 0.50. Forecast event (what the probability refers to): by the end of round 1 this group has a healthy finalist that the reviewers verify as beating the incumbent, AND the line's own claim under 'success' holds with a paired t of at least 2 on dev days that are out of sample for the candidate's coefficients. |

## Ground rules (identical in every charter of round 1; they bind)

- **G1 ANCHOR.** Your first evaluation is REF: score_i = z(f01)_i + 0.5 * z(f03)_i, where z is today's cross-section minus its mean, divided by its standard deviation; weights = score minus its mean, scaled to sum|w| = 1; no smoothing, no fit, no state. Every group of this round runs the same REF, so paired differences against it can be compared across groups. The 1 : 0.5 comes from the whole-dev coefficients in M000005 (10.8 and 5.0 bp per cross-sectional std): two in-sample constants. Cite REF's eval id as your control; do not post it as a result of your own.
- **G2 PAIRED EVIDENCE.** 'X beats Y' means the t-statistic of the daily difference between the two evaluations' net-return series (the series_file of each dev evaluation), over the full period and for each third, written to a text file in your seat directory and quoted in a fact. It is a statistic of evaluator output, not a score. Two Sharpe ratios side by side are not evidence: one dev Sharpe has a standard error of about 0.41 (PROBLEM.md).
- **G3 OUT OF SAMPLE ON DEV.** Estimate anything fitted inside positions() from the history it is handed (expanding window, refit at most every 20 days), so that days after the burn-in are out of sample. fit() and constants picked by looking at dev are in-sample: count them and say so in every message. Never store per-asset mean returns or per-asset coefficients (M000008: IC 0.029 in-sample, 0.003 out of sample).
- **G4 HEALTH MARGIN.** The limits apply to each 355-day slice separately. Keep dev turnover at or below 0.42 and report the worst rolling-355-day mean turnover of your finalist's book (from your own replay of positions() on train.npz; descriptive, not a score). Gross exposure at least 0.5 on every day.
- **G5 HELD-OUT START.** On the selection split the first call arrives at t = 1505 with an empty book and 1,505 days of history. Build all state from the history on the first call, whatever t is, and test it by starting your own replay at t = 1000. Keep one evaluation under 60 seconds (the limit is 120): cache, and refit sparsely.
- **G6 EVALUATOR NORMALISATION.** The evaluator subtracts the mean of your weights and divides by sum|w| when it exceeds 1. If you keep yesterday's book as state, keep it AFTER that normalisation (or return a book that is already zero-sum with gross at most 1); otherwise your book and the evaluator's drift apart and trades appear that you did not plan.
- **G7 TRIALS.** Write the variants of each step into NOTEBOOK.md before you run them (at most 8 per step) and post the losers as dead ends. Choose plateaus, not peaks; choose the plainer option when a paired |t| is below 2.
- **G8 SELECTION.** One look, for the finalist only. The selection score is bucketed in steps of 0.84 and the incumbent's coarse score is -0.84 (SW state), so it will not rank your variants: it tells you that the candidate is valid and healthy on held-out data.

## Brief for seat B.1

**Idea to develop.** Let the candidate learn its forecast from the history it is handed and nothing else: a pooled ridge regression of forward returns on day-demeaned features, refit on a schedule. Three questions decide what such a learner should be here: how many terms (three named features, all 12, or 12 plus all 78 squares and pairwise products), which label (the next day, or the sum of the next H days, which is one way to make a learner under-weight a signal that lasts one day: M000057), and which memory (expanding, or exponential forgetting: M000028, M000015). The literature disagrees on whether richer learners pay (M000030 yes, M000012 no); a generic second-order learner is also the control against which any hand-written non-linear term has to be judged.

**Read first** (each with the one fact it carries; a seat has about 12 full reads per stage, so read these and little else).

Your charter file (ground rules G1-G8 bind). M000005: 12-feature pooled OLS has R^2 0.0083 in sample and 0.0066 when fitted on days 0-749 and applied to 750-1499; half-sample coefficient vectors correlate 0.94; f03's IC by 300-day block 0.024 / 0.033 / 0.029 / 0.033 / 0.005. M000009: f05's relation exists only at the exact row alignment (IC 0.037 at shift 0, 0.008 one row later); a one-row indexing error loses it. M000008: per-asset intercepts are circular. M000001: accuracy law r = sqrt(N h2 / (N h2 + M)) for M fitted effects. M000030: unregularised OLS on many predictors has out-of-sample R^2 -3.46%, regularised and non-linear models are positive (monthly US stocks). M000033: out of sample it is L2 shrinkage, not sparsity, that is needed. M000012: over 18 benchmarks shrinkage linear models were best overall and non-linear learners varied more. M000057: under costs the aim portfolio down-weights fast-decaying signals; best static partial adjustment net Sharpe 0.46 against 0.58 for the dynamic rule. M000028: exponential forgetting beats a rectangular window for causal tracking of a drifting link. M000015: a frozen fit fell from 0.43 to 0.33 in one period and re-estimation restored 0.49. For step 5 only: M000006 (f05 burst days: 84 of 1500, IC 0.263 on them, gone one row later).

**Do.**

- 0) Read the ground rules in the charter file.
- 1) Evaluate REF (G1).
- 2) Base learner L0: every 20 days, ridge regression of the H-day forward return (training rows s <= t - H only), H = 5, on the 12 day-demeaned features, pooled over assets and all past days; write the ridge penalty rule into the notebook before running and do not tune it on the score; forecast from features_hist[-1]; weights proportional to the demeaned forecast, gross 1; use REF until 250 days of history exist. Paired against REF on days >= 250.
- 3) One factor at a time from L0, each paired against L0 with turnover reported: terms {f01, f03, f05 only; all 12; 12 + 78 squares and pairwise products of day-demeaned features}; H in {1, 5, 10}; units {raw return; return divided by the asset's trailing vol with weights proportional to forecast/vol}; memory {expanding; exponential forgetting with half-life 250 and 500 days}. For the 90-term model save the ten largest |coefficient / standard error| of the last refit, with term names, and post them as a fact.
- 4) Lag test: give the learner features lagged one extra day; the score should fall a little for the slow terms and f05's coefficient should go to about zero. Post the outcome.
- 5) Finalist: L0 plus only the changes that gave t >= 2; if its turnover exceeds 0.42 lower it with H or with w_t = (1-a) * w_(t-1) + a * target_t, a in {0.5, 0.25}, untuned. If effort remains: a burst-day switch to f05 (M000006) under the same t >= 2 rule. One selection look.

**Red team (run it before you call anything viable, and post the outcome whichever way it goes).** The way this is empty: the fitted forecast is REF plus noise, and its apparent gain comes from the burn-in or from a longer H cutting turnover (trading less), not from a better forecast. Tests: (i) paired t against REF on days >= 250 and in each third; (ii) equal turnover: give REF the partial adjustment that matches the learner's turnover and repeat the paired test; (iii) the gross Sharpe in the diagnostics must not fall while the net one rises. Second way: look-ahead through the H-day label (a training row whose label window reaches past returns_hist[t-1]): the lag test of step 4, plus an assert in the code on the last label row.

## Who owns what this round (so that you can stay in your lane)

- **A** (1 seat): a book with no fitted coefficients; the map from score to weight; volatility units
- **B** (1 seat): a forecast learned walk-forward inside positions(): terms, label horizon, units, memory
- **C** (1 seat): the long shot (conjecture M000086): a sparse closed-form law with one hand-written non-linear term
- **D** (1 seat): the trading rule on a frozen forecast: no-trade band against smoothing at equal turnover
- **E** (1 seat): the one-day signal f05: burst days as events on top of a slow core
- **F** (1 seat): integration: a factorial of the components on the board, levels fixed in advance

Round 1 is a blind draft: you will not see the other groups' work. Where your brief lists an optional component that another group owns, add it only on your own paired with/without evidence; an independent replication is a result.

## References

- M000005: in- and out-of-sample R^2 of the 12-feature fit
- M000009: f05 needs exact row alignment (lag test)
- M000008: per-asset intercept trap
- M000001: accuracy law for M fitted terms
- M000030: unregularised OLS fails out of sample
- M000033: L2 shrinkage, not sparsity
- M000012: linear shrinkage against non-linear learners
- M000057: down-weighting of fast signals under costs
- M000028: forgetting against windows
- M000015: decay of a frozen fit
- M000006: optional burst switch
