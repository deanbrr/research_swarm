# Charter, round 1, group C: LONG SHOT: the sparse four-term law and the hidden product f07 x f10

Author: director. Status: new. Seats: 1. **LONG SHOT**, from conjecture M000086.

This charter is a set of questions to answer and tests to run. Nothing in it is a finding: every message it cites is unverified scout or synthesist evidence measured on the public dev file, and no number in it is an evaluator score.

| | |
|---|---|
| Approach family | Closed-form sparse law found by an exhaustive low-order scan (the transplant of the genetics epistasis scan): write the single non-linear term down instead of learning it. Fails if the term is a scan artefact of the dev file. |
| Problem variant | The conjecture's first test, then (only if it survives) a releasable four-term book. |
| Information share | The synthesist's interaction scan with its artifacts (M000083; groups/_roles/synthesist/evidence_interaction.txt, scan1.py, scan2.py), the volatility-units fact (M000084), the conjecture M000086 itself and the genetics sources it transplants (M000010, M000012). |
| Success | The first test of M000086 run and posted whichever way it goes. If it survives: claim to test is that the with-term candidate beats the without-term candidate with paired t >= 2 on days 750-1499 and none of the placebo products does; plus a healthy finalist. |
| Stop when | The first test fails any of its three kill criteria: post a dead_end with the three numbers, do not rescue the idea with variants, and spend what is left on a healthy finalist without the term. |
| Forecast | 0.30. Forecast event (what the probability refers to): by the end of round 1 this group has a healthy finalist that the reviewers verify as beating the incumbent, AND the line's own claim under 'success' holds with a paired t of at least 2 on dev days that are out of sample for the candidate's coefficients. |

## Ground rules (identical in every charter of round 1; they bind)

- **G1 ANCHOR.** Your first evaluation is REF: score_i = z(f01)_i + 0.5 * z(f03)_i, where z is today's cross-section minus its mean, divided by its standard deviation; weights = score minus its mean, scaled to sum|w| = 1; no smoothing, no fit, no state. Every group of this round runs the same REF, so paired differences against it can be compared across groups. The 1 : 0.5 comes from the whole-dev coefficients in M000005 (10.8 and 5.0 bp per cross-sectional std): two in-sample constants. Cite REF's eval id as your control; do not post it as a result of your own.
- **G2 PAIRED EVIDENCE.** 'X beats Y' means the t-statistic of the daily difference between the two evaluations' net-return series (the series_file of each dev evaluation), over the full period and for each third, written to a text file in your seat directory and quoted in a fact. It is a statistic of evaluator output, not a score. Two Sharpe ratios side by side are not evidence: one dev Sharpe has a standard error of about 0.41 (PROBLEM.md).
- **G3 OUT OF SAMPLE ON DEV.** Estimate anything fitted inside positions() from the history it is handed (expanding window, refit at most every 20 days), so that days after the burn-in are out of sample. fit() and constants picked by looking at dev are in-sample: count them and say so in every message. Never store per-asset mean returns or per-asset coefficients (M000008: IC 0.029 in-sample, 0.003 out of sample).
- **G4 HEALTH MARGIN.** The limits apply to each 355-day slice separately. Keep dev turnover at or below 0.42 and report the worst rolling-355-day mean turnover of your finalist's book (from your own replay of positions() on train.npz; descriptive, not a score). Gross exposure at least 0.5 on every day.
- **G5 HELD-OUT START.** On the selection split the first call arrives at t = 1505 with an empty book and 1,505 days of history. Build all state from the history on the first call, whatever t is, and test it by starting your own replay at t = 1000. Keep one evaluation under 60 seconds (the limit is 120): cache, and refit sparsely.
- **G6 EVALUATOR NORMALISATION.** The evaluator subtracts the mean of your weights and divides by sum|w| when it exceeds 1. If you keep yesterday's book as state, keep it AFTER that normalisation (or return a book that is already zero-sum with gross at most 1); otherwise your book and the evaluator's drift apart and trades appear that you did not plan.
- **G7 TRIALS.** Write the variants of each step into NOTEBOOK.md before you run them (at most 8 per step) and post the losers as dead ends. Choose plateaus, not peaks; choose the plainer option when a paired |t| is below 2.
- **G8 SELECTION.** One look, for the finalist only. The selection score is bucketed in steps of 0.84 and the incumbent's coarse score is -0.84 (SW state), so it will not rank your variants: it tells you that the candidate is valid and healthy on held-out data.

## Brief for seat C.1

**Idea to develop.** Conjecture M000086 (synthesist, p 0.4; a hypothesis, not a finding): the learnable return on this panel is a sparse closed-form law, f01, f03, raw f05 and one product, f07 x f10, in units of each asset's volatility. Eight of the twelve features look dead because the only non-linearity is one large product that no linear model can see and a generic learner must dig out of 78 candidates. If that is so, writing the term down gives a fourth slow signal about half the size of f01 and uncorrelated with it. Your job is to find out fast whether it is false.

**Read first** (each with the one fact it carries; a seat has about 12 full reads per stage, so read these and little else).

Your charter file (ground rules G1-G8 bind). M000086: the conjecture, its four predictions, its first test and kill criteria. M000083: the product of raw f07 and f10 has Pearson IC 0.032 (t 7.69) and rank IC 0.027, is the only hit of 152 tests, holds in five blocks (0.032 / 0.033 / 0.031 / 0.041 / 0.024) and its rank book turns over 0.352; artifact groups/_roles/synthesist/evidence_interaction.txt, code scan1.py and scan2.py in the same directory. M000084: the per-asset effect is proportional to vol (log-log slope 0.98). M000005: f07 and f10 alone show nothing (|t| < 0.8). M000003: f07 and f10 have lag-1 rank autocorrelation 0.957 and 0.959. M000085: offline, the slow three-term book turned over 0.338 and the all-signal book on burst days 0.433. M000010: a sparse model beats ridge only when the true effects are few. M000012: the benchmark where non-linear learners did not reliably beat linear ones. For step 5 only: M000006 (f05 burst days: 84 of 1500, IC 0.263 on them, gone one row later).

**Do.**

- 1) FIRST TEST, before anything else (the ground rules in your charter file bind; REF of G1 is the burn-in book of both candidates and is evaluated alongside as the common anchor). Two candidates identical but for one term. Each estimates its coefficients inside positions() by pooled regression on an expanding window, refit every 50 days; forecast = coefficients x day-demeaned f01, f03 [and the day-demeaned product of raw f07 and f10]; weights = forecast / trailing vol; both hold the REF book until 250 days of history exist. The conjecture's literal spec also puts raw f05 in the forecast: run that pair as well, but M000085 suggests its turnover breaches 0.5; if it does, post the turnover as a fact and judge the test on the slow pair. KILLED if the with-term candidate's dev net Sharpe is not higher, OR the paired t of the daily difference on days >= 250 is below 1, OR its last-third Sharpe is lower. If killed: post a dead_end with the three numbers and go to step 5 without the term.
- 2) Form of the term: raw product; product clipped at +/-3 cross-sectional std; within-day rank of the product. Each paired against raw.
- 3) Prediction (2) of the conjecture: the same harness with all 12 linear features and no product, paired against the three-slow-terms-plus-product candidate.
- 4) Run the red-team controls.
- 5) Finalist: the surviving book made releasable: turnover at or below 0.42 through w_t = (1-a) * w_(t-1) + a * target_t, a in {0.5, 0.25}, untuned; a burst-day switch to f05 (M000006) only if your own paired run gives t >= 2. One selection look.

**Red team (run it before you call anything viable, and post the outcome whichever way it goes).** The way this is empty: the product is the best of 152 tests run on this same dev file, so a dev confirmation is circular in the CHOICE of the term even when the coefficients are walk-forward. Tests: (a) placebo products in the same harness: f07 x each of f00, f02, f04, f08, f11 and f10 x the same five (at least four of the ten); if any shows a paired t >= 2 the harness manufactures gains; (b) discovery on half: M000083 gives the first half alone IC t 5.29, so the term would have been chosen without the second half; judge the paired gain on days 750-1499 only; (c) concentration: the share of the paired gain that comes from its best five days; (d) the gain must survive at 2x cost (diagnostics). Report all four whichever way they go.

## Who owns what this round (so that you can stay in your lane)

- **A** (1 seat): a book with no fitted coefficients; the map from score to weight; volatility units
- **B** (1 seat): a forecast learned walk-forward inside positions(): terms, label horizon, units, memory
- **C** (1 seat): the long shot (conjecture M000086): a sparse closed-form law with one hand-written non-linear term
- **D** (1 seat): the trading rule on a frozen forecast: no-trade band against smoothing at equal turnover
- **E** (1 seat): the one-day signal f05: burst days as events on top of a slow core
- **F** (1 seat): integration: a factorial of the components on the board, levels fixed in advance

Round 1 is a blind draft: you will not see the other groups' work. Where your brief lists an optional component that another group owns, add it only on your own paired with/without evidence; an independent replication is a result.

## References

- M000086: the conjecture and its first test
- M000083: the scan that found the product
- M000084: vol units of the law
- M000005: f07 and f10 are dead alone
- M000003: persistence of f07 and f10
- M000085: turnover of the slow and all-signal books
- M000010: when sparse beats ridge
- M000012: non-linear against linear benchmark
- M000006: optional burst switch
