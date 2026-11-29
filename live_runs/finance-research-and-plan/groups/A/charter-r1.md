# Charter, round 1, group A: Zero-fit composite and book shape

Author: director. Status: new. Seats: 1.

This charter is a set of questions to answer and tests to run. Nothing in it is a finding: every message it cites is unverified scout or synthesist evidence measured on the public dev file, and no number in it is an evaluator score.

| | |
|---|---|
| Approach family | Parameter-free combination: signed unit weights on within-day standardised features, and the map from score to weight (rank, linear, volatility units, tail concentration). Fails if fitted weights or a trading rule carry the gain. |
| Problem variant | No estimated coefficient anywhere; slow signals f01 and f03 first, the full problem for the finalist. |
| Information share | Judgement-research and small-sample combination sources (M000017, M000018, M000044), the capped-allocation source (M000014), the per-asset volatility-scaling fact (M000084) and the quintile shapes in M000007. |
| Success | A table of paired dev differences (t, full period and thirds) for: signs-only (1, 1) against REF's (1, 0.5); rank, linear, clipped and tail-only maps; weights proportional to score, score/vol and score/vol^2. Claim to test: at least one map or unit choice beats REF with paired t >= 2 in the full period and the same sign in each third. A healthy finalist with at most 3 dev-chosen constants. |
| Stop when | All comparisons of steps 2 to 4 are ties (\|t\| < 2): post that as one dead end with the table, and submit the plainest healthy book as finalist. |
| Forecast | 0.45. Forecast event (what the probability refers to): by the end of round 1 this group has a healthy finalist that the reviewers verify as beating the incumbent, AND the line's own claim under 'success' holds with a paired t of at least 2 on dev days that are out of sample for the candidate's coefficients. |

## Ground rules (identical in every charter of round 1; they bind)

- **G1 ANCHOR.** Your first evaluation is REF: score_i = z(f01)_i + 0.5 * z(f03)_i, where z is today's cross-section minus its mean, divided by its standard deviation; weights = score minus its mean, scaled to sum|w| = 1; no smoothing, no fit, no state. Every group of this round runs the same REF, so paired differences against it can be compared across groups. The 1 : 0.5 comes from the whole-dev coefficients in M000005 (10.8 and 5.0 bp per cross-sectional std): two in-sample constants. Cite REF's eval id as your control; do not post it as a result of your own.
- **G2 PAIRED EVIDENCE.** 'X beats Y' means the t-statistic of the daily difference between the two evaluations' net-return series (the series_file of each dev evaluation), over the full period and for each third, written to a text file in your seat directory and quoted in a fact. It is a statistic of evaluator output, not a score. Two Sharpe ratios side by side are not evidence: one dev Sharpe has a standard error of about 0.41 (PROBLEM.md).
- **G3 OUT OF SAMPLE ON DEV.** Estimate anything fitted inside positions() from the history it is handed (expanding window, refit at most every 20 days), so that days after the burn-in are out of sample. fit() and constants picked by looking at dev are in-sample: count them and say so in every message. Never store per-asset mean returns or per-asset coefficients (M000008: IC 0.029 in-sample, 0.003 out of sample).
- **G4 HEALTH MARGIN.** The limits apply to each 355-day slice separately. Keep dev turnover at or below 0.42 and report the worst rolling-355-day mean turnover of your finalist's book (from your own replay of positions() on train.npz; descriptive, not a score). Gross exposure at least 0.5 on every day.
- **G5 HELD-OUT START.** On the selection split the first call arrives at t = 1505 with an empty book and 1,505 days of history. Build all state from the history on the first call, whatever t is, and test it by starting your own replay at t = 1000. Keep one evaluation under 60 seconds (the limit is 120): cache, and refit sparsely.
- **G6 EVALUATOR NORMALISATION.** The evaluator subtracts the mean of your weights and divides by sum|w| when it exceeds 1. If you keep yesterday's book as state, keep it AFTER that normalisation (or return a book that is already zero-sum with gross at most 1); otherwise your book and the evaluator's drift apart and trades appear that you did not plan.
- **G7 TRIALS.** Write the variants of each step into NOTEBOOK.md before you run them (at most 8 per step) and post the losers as dead ends. Choose plateaus, not peaks; choose the plainer option when a paired |t| is below 2.
- **G8 SELECTION.** One look, for the finalist only. The selection score is bucketed in steps of 0.84 and the incumbent's coarse score is -0.84 (SW state), so it will not rank your variants: it tells you that the candidate is valid and healthy on held-out data.

## Brief for seat A.1

**Idea to develop.** Build the book without estimating anything: within-day standardised f01 and f03 combined with signed unit weights, and find out what the map from score to weight should be. Judgement research (M000017, M000018) says unit weights beat fitted ones when observations per predictor are few; here there are 60,000 rows for three predictors, so the transfer condition may fail: measure it, do not assume it. The second half of the idea is M000084: the feature effect is proportional to each asset's volatility, which by arithmetic makes score/vol the mean-variance weight, not score and not score/vol^2; nobody has scored that.

**Read first** (each with the one fact it carries; a seat has about 12 full reads per stage, so read these and little else).

Your charter file (ground rules G1-G8 bind). M000005: rank IC f01 0.058, f05 0.037, f03 0.025, the other eight inside +/-0.003; standardised coefficients 10.8 / 12.1 / 5.0 bp. M000003: one-feature rank-book turnover f01 0.30, f03 0.42, f05 1.33 against the limit 0.5; f03 and f06 correlate 0.70. M000007: next-day return by quintile is monotone for f01 but sits in the top quintile for f03; f06 adds nothing beyond f03. M000084: per-asset effect scales with vol, log-log slope 0.98. M000008: per-asset vol is predictable out of sample (rank IC 0.149), per-asset mean returns are not (0.029 in-sample, 0.003 out). M000017: least-squares weights need about 15-20 observations per predictor to beat unit weights. M000018: on 60 real data sets equal weights beat every other model only below training size 15; regularised regression wins on average at larger sizes. M000014: mean-against-quadratic-penalty allocation gave 21-60% more gain than rank truncation at equal dispersion (simulation, abstracts). The incumbent's code (rank map on f03 alone). For step 6 only: M000083 (the product f07 x f10: IC 0.032, t 7.69, turnover of its rank book 0.352) and M000006 (f05 burst days: 84 of 1500, IC 0.263 on them, gone one row later).

**Do.**

- 0) Read the ground rules in the charter file.
- 1) Evaluate REF (G1).
- 2) Weights, each paired against REF: signs only (1,
- 1) on z(f01), z(f03); f01 alone; (1, 1,
- 1) adding the within-day rank of f05 (expect a turnover breach: its size is the fact to post).
- 3) Map, on the better slow composite, each paired against linear: linear in score; rank minus mean rank (the incumbent's map); score clipped at +/-2; top and bottom quintile only.
- 4) Units: weight proportional to score / vol_i^p for p = 0, 1, 2, with vol_i the standard deviation of asset i's returns over all history available at t (p = 0 until 60 days exist); paired against p = 0. M000084's arithmetic predicts p = 1 above both others.
- 5) One smoothing knob so that the finalist is healthy: w_t = (1-a) * w_(t-1) + a * target_t with a in {1, 0.5, 0.25}; do not tune further (Group D owns the trading rule).
- 6) Finalist: the plainest book that keeps every gain with t >= 2. If effort remains, add as optional unit-weight components, each only if your own paired with/without run gives t >= 2: z of the product f07 x f10 (M000083: IC 0.032), a burst-day switch to f05 (M000006: IC 0.26 on the 5.6% of days when the f05 cross-section is ten times wider). One selection look. List every dev-chosen constant.

**Red team (run it before you call anything viable, and post the outcome whichever way it goes).** The way this is empty: every difference between weightings, maps and units is inside dev noise, and the 'best' cell is the best of a dozen equals. Test: for each choice in the finalist quote the paired t against the plainer alternative; any |t| < 2 is declared a tie and the plainer one goes in. Second way: the volatility-units gain comes from a vol estimate that saw the future; it must hold with vol from history only, and in each third. Third way: 'unit weights are as good as fitted ones' rests on REF, whose 1 : 0.5 is itself a whole-dev fit; the signs-only (1, 1) book is the honest zero-fit arm and must be reported as such.

## Who owns what this round (so that you can stay in your lane)

- **A** (1 seat): a book with no fitted coefficients; the map from score to weight; volatility units
- **B** (1 seat): a forecast learned walk-forward inside positions(): terms, label horizon, units, memory
- **C** (1 seat): the long shot (conjecture M000086): a sparse closed-form law with one hand-written non-linear term
- **D** (1 seat): the trading rule on a frozen forecast: no-trade band against smoothing at equal turnover
- **E** (1 seat): the one-day signal f05: burst days as events on top of a slow core
- **F** (1 seat): integration: a factorial of the components on the board, levels fixed in advance

Round 1 is a blind draft: you will not see the other groups' work. Where your brief lists an optional component that another group owns, add it only on your own paired with/without evidence; an independent replication is a result.

## References

- M000005: marginal IC table and coefficient sizes behind REF
- M000003: one-feature turnover and the f03-f06 redundancy
- M000007: quintile shapes for the map question
- M000084: effect proportional to vol, the units question
- M000008: vol is predictable, per-asset means are a trap
- M000017: the 15-20 observations per predictor rule
- M000018: 60-data-set check of unit weights
- M000014: capped allocation against rank truncation
- M000083: optional product term
- M000006: optional burst switch
