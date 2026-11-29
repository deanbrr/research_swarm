# Charter, round 1, group E: Two-speed book: f05 burst days as events

Author: director. Status: new. Seats: 1.

This charter is a set of questions to answer and tests to run. Nothing in it is a finding: every message it cites is unverified scout or synthesist evidence measured on the public dev file, and no number in it is an evaluator score.

| | |
|---|---|
| Approach family | Event-triggered overlay: a slow core book plus a switch on the days a one-day signal is strong, and netting of a fast signal's trades against a core that trades anyway. Fails through round-trip costs, the turnover limit, or too few events per slice. |
| Problem variant | Core frozen at REF with one fixed smoothing rate; only the use of f05 changes. |
| Information share | The f05 burst facts and artifact (M000006; groups/scout/seat-1/08_f05_bursts_f08_tail.txt), the synthesist's two cost-side dead ends (M000085), the fast-signal sources (M000069, M000057, M000067) and event-triggered control (M000078). |
| Success | Claim to test: a causal burst-day switch beats the same core without it with paired t >= 2, the gain vanishes when f05 is lagged one day, and the worst rolling-355-day turnover stays below 0.45. Plus the measured answer to whether a small ordinary-day f05 tilt is free under a smoothed core and costly under a banded one. |
| Stop when | The switch's paired gain is below t = 2, or it cannot be kept under the turnover margin in every rolling 355-day window: post the dead end with the per-burst round-trip cost and submit the core as finalist. |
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

## Brief for seat E.1

**Idea to develop.** f05 predicts the next day only, and most of it on 5.6% of days that are visible at the close: the whole cross-section of f05 is about ten times wider (daily std at least 7.2 against at most 1.36) and its rank IC is 0.26 against 0.024. A daily f05 book turns over 1.33 and cannot be held, so treat a burst as an event: hold a slow core, switch toward f05 on burst days, come back the next day, and pay one round trip per burst. Two things are open: how much to switch and how to come back under the turnover limit, and whether a small f05 tilt on ordinary days is nearly free because its trades net against a core that trades anyway (M000069), which would not hold under a banded core.

**Read first** (each with the one fact it carries; a seat has about 12 full reads per stage, so read these and little else).

Your charter file (ground rules G1-G8 bind). M000006: 84 burst days of 1500; f05 rank IC 0.263 on them and 0.024 elsewhere; a gross-1 f05 book earns 60.0 bp against 5.0 bp same-row gross; the effect is gone one row later (IC 0.016); bursts were not predictable from anything measured and none falls in days 0-33; a whole-file std shrinks ordinary days' f05 by 0.39; artifact groups/scout/seat-1/08_f05_bursts_f08_tail.txt. M000085: offline on days 750-1499 the slow book nets 12.65 bp at turnover 0.338 and the all-signal book on burst days 14.30 bp at 0.433; rescaling ordinary against burst days changes nothing; f05 as a trade timer is worth at most 0.3 bp (dead end). M000009: f05 depends entirely on the exact row alignment. M000003: f05 has no persistence (lag-1 rank autocorrelation 0.001). M000069: turnover of a combination of K signals scales as sqrt((1 + (K-1) rho) / K) with rho the correlation of the signals' TRADES; reversal is unprofitable alone and useful inside a combination. M000057: under costs fast signals are down-weighted, not dropped. M000067: with a proportional cost, mean and cost scale together with book size, so the ratio is scale-free while the limits are not. M000078: acting on an event against acting on a schedule at an equal rate of interventions. For step 6 only: M000083 (the product f07 x f10: IC 0.032, t 7.69), M000084 (per-asset effect proportional to vol).

**Do.**

- 0) Read the ground rules in the charter file.
- 1) Evaluate REF (G1); then CORE = REF with w_t = (1-a) * w_(t-1) + a * target_t, a = 0.3, fixed and not tuned (Group D owns that question).
- 2) Causal burst detector: today's cross-sectional std of f05 divided by the median of that std over all earlier days; flag when the ratio exceeds 3; no whole-file constant. Post the number of flags on dev and the agreement with the 84 days of M000006.
- 3) Switch arms: on a flagged day the book is normalise((1-m) * core + m * f05 book), the f05 book being demeaned f05 scaled to gross 1, m in {0.5, 0.8, 1.0}; the day after, either straight back to the core or back at the core's rate. Each paired against CORE; report the mean net difference separately on flagged days, on the days after, and elsewhere.
- 4) Ordinary-day tilt: CORE's target plus eps x within-day rank-z of f05, eps in {0.1, 0.2} of the core score's std; paired against CORE; then the same tilt on a banded core (per-asset clip to target +/-0.006) to test the netting argument.
- 5) Turnover budget. Director's arithmetic from M000085's figures, not a measurement: the switch added about 0.095 a day over 41 bursts in 750 days, about 1.7 per burst, so a 355-day slice with a core at 0.34 breaches 0.5 near 33 bursts where 20 are expected. Build a governor (track your own turnover since the first call; shrink m as the running mean nears 0.45) and show the worst rolling-355 window with and without it.
- 6) Finalist. If effort remains, optional components, each only if your own paired with/without run gives t >= 2: the product f07 x f10 as a third slow term (M000083), weights divided by trailing vol (M000084). One selection look.

**Red team (run it before you call anything viable, and post the outcome whichever way it goes).** The way this is empty: the gain rests on 84 days, so it can be regime luck by construction (M000006: 41.7% of the f05 book's return falls on 5.6% of days), and a 355-day slice holds about 20 bursts. Tests: (i) the paired gain per third with the number of flagged days in each, and the share of the finalist's net return earned on its best five days (diagnostics); (ii) alignment: rerun with the f05 column lagged one day; the switch's gain must vanish; if it does not, the candidate is mis-indexed or the detector looks ahead; (iii) detector placebo: flag the same number of random days with the same switch; the result must be about minus the round-trip cost; (iv) the worst rolling-355-day turnover must stay below 0.5 with a margin, or the candidate cannot be released whatever it scores.

## Who owns what this round (so that you can stay in your lane)

- **A** (1 seat): a book with no fitted coefficients; the map from score to weight; volatility units
- **B** (1 seat): a forecast learned walk-forward inside positions(): terms, label horizon, units, memory
- **C** (1 seat): the long shot (conjecture M000086): a sparse closed-form law with one hand-written non-linear term
- **D** (1 seat): the trading rule on a frozen forecast: no-trade band against smoothing at equal turnover
- **E** (1 seat): the one-day signal f05: burst days as events on top of a slow core
- **F** (1 seat): integration: a factorial of the components on the board, levels fixed in advance

Round 1 is a blind draft: you will not see the other groups' work. Where your brief lists an optional component that another group owns, add it only on your own paired with/without evidence; an independent replication is a result.

## References

- M000006: the burst facts
- M000085: offline size of the switch and two dead ends
- M000009: f05 alignment
- M000003: f05 has no persistence
- M000069: netting of trades in a combination
- M000057: fast signals down-weighted
- M000067: scale-free ratio, binding limits
- M000078: event against schedule
- M000083: optional product term
- M000084: optional vol units
