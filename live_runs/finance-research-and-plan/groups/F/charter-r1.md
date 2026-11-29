# Charter, round 1, group F: The thing itself: a factorial of the components on the board

Author: director. Status: new. Seats: 1.

This charter is a set of questions to answer and tests to run. Nothing in it is a finding: every message it cites is unverified scout or synthesist evidence measured on the public dev file, and no number in it is an evaluator score.

| | |
|---|---|
| Approach family | Integration by designed experiment: one walk-forward candidate with four switches, a full 2^4 factorial on dev, main effects and interactions read from paired daily series. Fails if the components' gains do not add, or if the all-in book is the best of 16 by luck. |
| Problem variant | The full problem: every component the scouts and the synthesist sized, together, with levels fixed in advance and no tuning. |
| Information share | All component facts at header depth (M000005, M000006, M000083, M000084, M000085), the band form (M000074) and the backtest-selection sources (M000049, M000036). No component is studied in depth here; the other groups do that. |
| Success | An effects table for the four components (bp per day, t, per third) with the six two-way interactions and each cell's turnover. Claim to test: the candidate produced by the inclusion rule written down in advance beats the all-off base with paired t >= 2 on days >= 250, in each third, and at 2x cost; it is healthy in every rolling 355-day window. |
| Stop when | No component passes the inclusion rule: post the table as a dead end and submit the base. If the 16 cells cannot be run inside the time budget, run the half fraction (8 cells) and say so. |
| Forecast | 0.60. Forecast event (what the probability refers to): by the end of round 1 this group has a healthy finalist that the reviewers verify as beating the incumbent, AND the line's own claim under 'success' holds with a paired t of at least 2 on dev days that are out of sample for the candidate's coefficients. |

## Ground rules (identical in every charter of round 1; they bind)

- **G1 ANCHOR.** Your first evaluation is REF: score_i = z(f01)_i + 0.5 * z(f03)_i, where z is today's cross-section minus its mean, divided by its standard deviation; weights = score minus its mean, scaled to sum|w| = 1; no smoothing, no fit, no state. Every group of this round runs the same REF, so paired differences against it can be compared across groups. The 1 : 0.5 comes from the whole-dev coefficients in M000005 (10.8 and 5.0 bp per cross-sectional std): two in-sample constants. Cite REF's eval id as your control; do not post it as a result of your own.
- **G2 PAIRED EVIDENCE.** 'X beats Y' means the t-statistic of the daily difference between the two evaluations' net-return series (the series_file of each dev evaluation), over the full period and for each third, written to a text file in your seat directory and quoted in a fact. It is a statistic of evaluator output, not a score. Two Sharpe ratios side by side are not evidence: one dev Sharpe has a standard error of about 0.41 (PROBLEM.md).
- **G3 OUT OF SAMPLE ON DEV.** Estimate anything fitted inside positions() from the history it is handed (expanding window, refit at most every 20 days), so that days after the burn-in are out of sample. fit() and constants picked by looking at dev are in-sample: count them and say so in every message. Never store per-asset mean returns or per-asset coefficients (M000008: IC 0.029 in-sample, 0.003 out of sample).
- **G4 HEALTH MARGIN.** The limits apply to each 355-day slice separately. Keep dev turnover at or below 0.42 and report the worst rolling-355-day mean turnover of your finalist's book (from your own replay of positions() on train.npz; descriptive, not a score). Gross exposure at least 0.5 on every day.
- **G5 HELD-OUT START.** On the selection split the first call arrives at t = 1505 with an empty book and 1,505 days of history. Build all state from the history on the first call, whatever t is, and test it by starting your own replay at t = 1000. Keep one evaluation under 60 seconds (the limit is 120): cache, and refit sparsely.
- **G6 EVALUATOR NORMALISATION.** The evaluator subtracts the mean of your weights and divides by sum|w| when it exceeds 1. If you keep yesterday's book as state, keep it AFTER that normalisation (or return a book that is already zero-sum with gross at most 1); otherwise your book and the evaluator's drift apart and trades appear that you did not plan.
- **G7 TRIALS.** Write the variants of each step into NOTEBOOK.md before you run them (at most 8 per step) and post the losers as dead ends. Choose plateaus, not peaks; choose the plainer option when a paired |t| is below 2.
- **G8 SELECTION.** One look, for the finalist only. The selection score is bucketed in steps of 0.84 and the incumbent's coarse score is -0.84 (SW state), so it will not rank your variants: it tells you that the candidate is valid and healthy on held-out data.

## Brief for seat F.1

**Idea to develop.** Five components are on the board, each sized alone, offline and never scored: the slow pair f01 + f03, the product f07 x f10, volatility units, the burst-day switch to f05, and a no-trade band. Nobody knows whether their gains add: a band may block the burst switch, the product may push turnover into the limit, volatility units may change which names trade. Run the designed experiment that answers it, the 2^4 cells of one candidate with four switches and coefficients learned walk-forward, and deliver the all-in candidate that the effects table supports, not the best cell.

**Read first** (each with the one fact it carries; a seat has about 12 full reads per stage, so read these and little else).

Your charter file (ground rules G1-G8 bind). M000005: rank IC f01 0.058, f05 0.037, f03 0.025; standardised coefficients 10.8 / 12.1 / 5.0 bp. M000083: the product of raw f07 and f10 has IC 0.032 (t 7.69), the only hit of 152 tests; rank-book turnover 0.352. M000084: the per-asset effect is proportional to vol (log-log slope 0.98). M000006: 84 burst days where the f05 cross-section is ten times wider and its IC is 0.263; the effect lasts one day. M000085: offline levels and sizes: slow book net 12.65 bp at turnover 0.338, with the burst switch 14.30 bp at 0.433; a band of half-width 0.004 to 0.008 cut the slow book's turnover from 0.337 to 0.217 and 0.152. M000074: the band is a clip to the nearest edge; a zero-sum renormalisation breaks per-unit bands. M000049: the best of 10 zero-skill trials on one year shows a Sharpe of 1.57. M000036: over 888 live strategies the backtest Sharpe explained 2% of the live one, and the shortfall grew with the number of backtests run.

**Do.**

- 0) Read the ground rules in the charter file.
- 1) Evaluate REF (G1). Write ONE candidate file with four switches, all levels fixed now. BASE (all off): expanding-window pooled regression, refit every 50 days, of the next return on day-demeaned f01 and f03; weights proportional to the forecast; REF until 250 days of history exist. P: add the day-demeaned product of raw f07 and f10 as a third regressor. V: regress return / trailing vol on the terms and set weights proportional to forecast / vol. S: on a flagged day (today's cross-sectional std of f05 above 3 times its median over earlier days) the target is the forecast of a regression that also holds raw day-demeaned f05, fitted on earlier flagged days only; back to the slow target the next day. T: per-asset band, held = clip(yesterday, target - 0.006, target + 0.006), lifted on flagged days and the day after.
- 2) Write the inclusion rule into the notebook BEFORE running: a component enters the finalist if its main effect has t >= 2 and the same sign in each third, and no interaction with an included component has t <= -2.
- 3) Evaluate the 16 cells on dev (one loop; this counts as one experiment) and keep every series file.
- 4) Effects table on days >= 250: for each switch the mean daily net difference between its on and off cells averaged over the other three (bp per day, t, per third); the six two-way interactions; turnover and gross exposure of each cell. Post it as a fact and each rejected component as a dead end.
- 5) Fragility of the finalist: band half-width halved and doubled, burst threshold 2 and 5, net Sharpe at 2x cost against BASE's; worst rolling-355-day turnover, with a governor added if it is above 0.45.
- 6) One selection look for the finalist.

**Red team (run it before you call anything viable, and post the outcome whichever way it goes).** The way this is empty: the finalist is the best of 16 cells on the very data the components were found on, so its dev score is biased upward twice (the scouts' choice of components, your choice of cell), and 'interactions' between four switches may be noise. Tests: (i) the inclusion rule is fixed before the cells are run and the finalist is the rule's output, not the top cell; report both and the gap between them; (ii) a component whose effect lives in one third is out; (iii) the levels (band width, threshold, refit period) came from offline dev work: the fragility runs of step 5 must not flip the sign of finalist minus BASE; (iv) state the expected shrinkage with its source (M000036) next to the dev score in every message about the finalist.

## Who owns what this round (so that you can stay in your lane)

- **A** (1 seat): a book with no fitted coefficients; the map from score to weight; volatility units
- **B** (1 seat): a forecast learned walk-forward inside positions(): terms, label horizon, units, memory
- **C** (1 seat): the long shot (conjecture M000086): a sparse closed-form law with one hand-written non-linear term
- **D** (1 seat): the trading rule on a frozen forecast: no-trade band against smoothing at equal turnover
- **E** (1 seat): the one-day signal f05: burst days as events on top of a slow core
- **F** (1 seat): integration: a factorial of the components on the board, levels fixed in advance

Round 1 is a blind draft: you will not see the other groups' work. Where your brief lists an optional component that another group owns, add it only on your own paired with/without evidence; an independent replication is a result.

## References

- M000005: the slow pair
- M000083: the product term
- M000084: vol units
- M000006: burst days
- M000085: offline levels and sizes
- M000074: band form and the renormalisation caveat
- M000049: best-of-N hurdle
- M000036: backtest against live Sharpe
