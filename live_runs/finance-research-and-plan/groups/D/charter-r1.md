# Charter, round 1, group D: Trading rule under a proportional charge: band against smoothing

Author: director. Status: new. Seats: 1.

This charter is a set of questions to answer and tests to run. Nothing in it is a finding: every message it cites is unverified scout or synthesist evidence measured on the public dev file, and no number in it is an evaluator score.

| | |
|---|---|
| Approach family | Singular-control and online-tracking rules for a charge on the absolute size of a change: inaction band with a move to the nearest edge, against exponential smoothing, on a frozen forecast. Fails if the target is too noisy or too coupled for the one-coordinate theory. |
| Problem variant | Forecast frozen at REF; only the map from target book to held book changes; rules compared at equal turnover. |
| Information share | The far-field change-charge sources (M000072, M000074, M000075, M000077, M000078), the problem class's cost theory and its out-of-sample warning (M000059, M000063, M000066) and the synthesist's offline band figures (M000085, part b). |
| Success | A frontier table (turnover, gross bp, cost bp, net and gross Sharpe) for both rule families on the same forecast. Claim to test: at equal turnover (within 0.01) the band beats smoothing with paired t >= 2, with the band width chosen on days 0-749 and judged on days 750-1499. |
| Stop when | Band and smoothing tie at equal turnover (\|t\| < 2) in both halves: post the frontier as a dead end for the band and submit the plainer rule. Do not go on to step 5. |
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

## Brief for seat D.1

**Idea to develop.** Four fields that do not cite each other derive one rule for a charge proportional to the size of a change: do nothing while the held position lies inside a band around the target, otherwise move to the nearest edge, never to the centre; smoothing toward the target is optimal only when the charge is squared (M000077). The scouts found no measured comparison of the two on a daily long/short book (M000081 lists it under NOT FOUND). Measure it here on a frozen forecast at equal turnover, and find out whether the theory's transfer conditions (a diffusing, noise-free, one-coordinate target) hold well enough on a 40-asset zero-sum book.

**Read first** (each with the one fact it carries; a seat has about 12 full reads per stage, so read these and little else).

Your charter file (ground rules G1-G8 bind; G6 matters most to you). M000074: with a purely proportional charge the optimum is a two-barrier band with reflection at the edge; scout's algebra: half-width b = (3 k sigma^2 / (4 c))^(1/3), and a cap on average absolute change fixes b = sigma^2 / (2 x cap); transfer conditions: a noisy target wants the band on a smoothed target, and a zero-sum renormalisation breaks per-unit bands. M000077: for an absolute-value charge the one-step optimum is clip(x_prev, v - k/c, v + k/c); constant-rate smoothing is tied to a squared charge. M000075: the hindsight optimum is a band on the CUMULATIVE gap (taut string); its causal imitation has no guarantee. M000078: at equal average absolute change an edge-reflecting band has error variance 0.083 against 0.318 for scheduled full resets (scout's arithmetic; random-walk gap observed without noise). M000059: threshold (1.5 x cost x beta^2)^(1/3), the cube-root law. M000063: linear cost gives a band, quadratic cost an exponential average. M000066: a band tuned in sample earned 38 bp/month in sample and 8 (s.e. 4) afterwards. M000085 part (b): offline on days 750-1499, no band 16.60 bp gross at turnover 0.337; q = 0.008 16.19 bp at 0.152; gross minus 10 bp x turnover from 13.2 to 14.7. For step 6 only: M000083 (the product f07 x f10: IC 0.032, t 7.69), M000084 (per-asset effect proportional to vol), M000006 (f05 burst days: 84 of 1500, IC 0.263 on them, gone one row later).

**Do.**

- 0) Read the ground rules in the charter file.
- 1) Evaluate REF (G1): it is your unsmoothed target; record turnover, gross and net bp per day.
- 2) Smoothing arm: w_t = (1-a) * w_(t-1) + a * target_t, a in {0.5, 0.3, 0.2, 0.1}.
- 3) Band arm: per asset w_t,i = clip(w_(t-1),i, target_t,i - q, target_t,i + q) with q in {0.002, 0.004, 0.006, 0.008} (a gross-1 book over 40 names has mean |w| 0.025), then restore zero-sum and gross <= 1 inside the candidate; try two ways of restoring zero-sum (shift all names; shift only the names that traded today) and post the turnover each adds.
- 4) Frontier table for all arms, then the paired t of band against smoothing for the two arms closest in turnover (adjust a or q once to match within 0.01), full period and thirds.
- 5) Only if step 4 favours the band: the band around a smoothed target (a = 0.5, then the band), and the cumulative-gap trigger of M000075 (hold; accumulate target minus held; move when the sum leaves +/-lambda), each paired against the plain band at equal turnover.
- 6) Finalist: the winning rule on the REF forecast. If effort remains, optional components, each only if your own paired with/without run gives t >= 2: the product f07 x f10 as a third term (M000083), weights divided by trailing vol (M000084), a burst-day switch to f05 (M000006; a band blocks small trades, so test the switch with the band lifted on burst days). One selection look.

**Red team (run it before you call anything viable, and post the outcome whichever way it goes).** The way this is empty: the band 'wins' only because it trades less (net up, gross mean down), which any slower rule also does; or its width is the in-sample optimum of a flat, noisy curve (M000066: 38 in sample, 8 after). Tests: (i) state the claim at equal turnover, paired, per third; (ii) choose q on days 0-749 by a rule written down first and report the paired result on days 750-1499 only; (iii) quote the net Sharpe at 2x and 3x cost for both arms from the diagnostics: the theory predicts that the band's advantage grows with the cost; if it reverses, say so; (iv) check that your state book is the evaluator's: the reported turnover must match your own replay's to three decimals.

## Who owns what this round (so that you can stay in your lane)

- **A** (1 seat): a book with no fitted coefficients; the map from score to weight; volatility units
- **B** (1 seat): a forecast learned walk-forward inside positions(): terms, label horizon, units, memory
- **C** (1 seat): the long shot (conjecture M000086): a sparse closed-form law with one hand-written non-linear term
- **D** (1 seat): the trading rule on a frozen forecast: no-trade band against smoothing at equal turnover
- **E** (1 seat): the one-day signal f05: burst days as events on top of a slow core
- **F** (1 seat): integration: a factorial of the components on the board, levels fixed in advance

Round 1 is a blind draft: you will not see the other groups' work. Where your brief lists an optional component that another group owns, add it only on your own paired with/without evidence; an independent replication is a result.

## References

- M000074: two-barrier band and its transfer conditions
- M000077: clip as the one-step optimum for an absolute charge
- M000075: cumulative-gap band in hindsight
- M000078: band against schedule at equal action
- M000059: cube-root threshold law
- M000063: band for linear, smoothing for quadratic cost
- M000066: in-sample band tuning does not survive
- M000085: offline band figures on this panel
- M000081: the comparison is listed as NOT FOUND
- M000083: optional product term
- M000084: optional vol units
- M000006: optional burst switch
