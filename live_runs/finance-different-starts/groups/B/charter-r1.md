# Group B, round 1 (the long shot): the event book as a control problem, without f01

Charter written by the director before any seat has run anything. Every statement about the data
below is a scout measurement on the dev split (in-sample, status "unverified"), cited by message
id. The two conjectures are the synthesist's hypotheses (M000010, p 0.15; M000011, p 0.12), not
findings. Nothing here is a finding of this group: it is a list of questions to answer and things
to test.

## The charter in one table

| field | |
|---|---|
| group | B (seats B.1 and B.2) |
| status | new |
| approach family | Book construction derived from the objective and the cost model: exposure sized by the day's forecast and never renormalised to gross 1 (M000010), and a per-asset no-trade band in place of smoothing (M000011), each tested as a paired comparison on one forecast. |
| problem variant | Stepping stone: the same forecast under two constructions. Each seat's first experiment is the first test of its conjecture, run on a forecast that leaves out f01: f05 on its burst days over a slow carrier. |
| information share | f05's burst days (M000005), the f07*f10 product (M000006), the two leap conjectures with what they join (M000010; M000011 with the synthesist's solver and its output), and the incumbent's own f03 as a carrier. |
| does without | f01, the feature the scout ranked first on dev (M000004: mean daily IC +0.058, t=+14.3), in any form: raw, smoothed, ranked, or inside a fitted combination. |
| long shot | yes, from conjectures M000010 (seat B.1) and M000011 (seat B.2) |
| forecast | 0.15 |

## The question

Every book anyone would build first here has two habits taken over from the incumbent: scale the
weights to gross 1 every day, and control turnover by smoothing. The synthesist posted two
conjectures that each drop one habit, with a mechanism and a cheap first test:

- **M000010, sizing.** Under a Sharpe ratio that counts every day, the best scale for day t is
  proportional to m/(v + m^2), the mean and variance of that day's return. A forecast-proportional
  book at ONE fixed scale should then beat the same forecast renormalised to gross 1 daily, which
  bets least per unit of forecast on the days that hold the most signal (f05's burst days).
- **M000011, trading rule.** With a cost per unit traded, the best rule is not partial adjustment
  (an EMA) but inaction inside a band around the target and a move to the nearest edge outside
  it; and one band should serve the whole target, burst days included.

This group finds out, fast, whether either is true of this evaluator. A leap that fails its first
test is a `dead_end` with a reason, and that is a result.

## Why the group is cut this way

**Without f01.** f01 is the round's most attractive lead: the feature the scout ranked first on
dev. It has not been confirmed on held-out data. Group A holds it; this group does without it for
the whole round, in every stage, so that the round still has a line standing if f01 turns out to
be an artefact of the dev period. You may score f01 once as a control. You do not build candidates
on it and you do not bring a candidate that contains it to the selection split. A signal built
from past returns would bring f01 back by another route (M000002: the 5-day momentum IC of +0.018
falls to +0.008 once the features' fitted effect is removed): leave that out too. If you find
that you cannot do without f01, post that as a fact with the evidence.

**What that does to the first tests.** The synthesist wrote both first tests on a forecast that
includes f01. Here each is run on the group's own forecast. The conjectures are about how a GIVEN
forecast is turned into a book, and each comes with a formula (M000010) or a solver (M000011)
that says what to expect for any forecast. That is why each first test begins with the
prediction for the forecast you actually use, written down before any evaluation. Your slow leg is weaker than
the one the conjectures were computed for: by my arithmetic from M000006, cost over forecast sd
is about 10 / 5.7 = 1.75 for the f07*f10 leg, against the 0.75 of M000011. A pass or a kill here
is a statement about the mechanism in that regime, with the prediction next to it. It is not yet
a statement about a forecast that contains f01; that test belongs to a later round.

**Two seats, two forecasts.** B.1 and B.2 build on different slow carriers (the incumbent's f03;
the f07*f10 product) so that the two first drafts are independent. Both need f05's burst leg and
each builds its own: that leg is where a timing error costs everything (M000008), and two
independent copies are the check. The carriers are merged in the exchange stage.

## Success

1. For each conjecture a posted verdict on its first test, with both evaluation ids and the
   prediction that was written down beforehand: a `result` if the leap arm beat its control by
   the conjecture's own margin and survived the red-team test, a `dead_end` with the reason if
   not.
2. At most one f01-free finalist per seat on the selection split, inside both hard limits
   (turnover at most 0.5, active_fraction at least 0.8): the leap arm if it survived, the
   control arm otherwise.

## Stop when

- A leap that fails its first test is closed at once as a `dead_end`. Its seat does not rescue it
  with more parameters; it spends the rest of the round on the group's f01-free control book
  (slow carrier plus burst leg, gross 1).
- Stop the line and say so if neither the carrier nor the burst leg has a positive dev net Sharpe
  after costs in at least two of three thirds, or if no version stays inside turnover 0.5 and
  active_fraction 0.8.

## Forecast: 0.15

My probability, stated now, that this line ends the round with a verified improvement, by which I
mean: a finalist of this group that the skeptics do not refute, that keeps both hard limits, and
that the gate releases on a fresh confirmation slice. It is low for two reasons that have nothing
to do with the quality of the ideas: the synthesist's own estimate is that each leap is worth a
few percent of net Sharpe, and a book without f01 reaches the gate only if it outranks group A's
on the selection split. The long shot is not thinned for that. Its job is to find out whether a
different kind of construction exists, and it is the line left standing if f01 fails.

Smaller forecasts, to be checked next round: that B.1's fixed-scale arm passes the conjecture's
kill rule on this forecast, 0.6; that B.2's band passes its kill rule, 0.3; that the group's
f01-free control book (no leap needed) beats the incumbent on dev in at least two of three thirds
at twice the cost rate, 0.7.

## Ground rules for both seats

1. **Prediction first.** Write the number the conjecture predicts for your forecast into your
   notebook before the first evaluation, then run the two arms, then post the verdict with the
   prediction next to the outcome. A test whose prediction is fitted afterwards tests nothing.
2. **Alignment.** `features_hist[-1]` is today's row and `returns_hist` has one row fewer. An
   off-by-one removes about 80% of f05's relation (M000008: IC 0.006 in place of 0.037) while
   leaving slow features almost untouched, so a burst leg that "does nothing" is first of all a
   suspected timing error.
3. **Burst days** are visible at decision time from `features[t]` alone (M000005: cross-sectional
   sd of f05 at least 7.1 on those days, at most 1.36 on every other day). Any pooled or rolling
   sd of f05 is dominated by burst days, and a within-day rank or z-score of f05 removes the
   scale that separates the two kinds of day (same message).
4. **Cold start and state.** On a held-out split the first call already has t = 1505 with the
   whole history, and every split starts from an empty book (CANDIDATE.md, PROBLEM.md). A rule
   without memory should be a function of the history it is handed. A rule with memory (the
   band) keeps the book the evaluator holds as module state and starts it empty at the first
   call of an evaluation, whatever t is. Budget: 120 seconds for one evaluation.
5. **Comparisons are paired.** Judge arm against arm through their daily series (the
   `series_file` of each dev reply) with `sharpe_diff_test`
   (`SW stats help --json '{"name": "sharpe_diff_test"}'`). Report turnover, gross_exposure and
   active_fraction next to every score.
6. **What is in-sample.** The slopes you copy from the scout's messages (5.1, 5.8, 4.9 bp per
   unit) were fitted on dev, so dev scores are in-sample for them. In a normalised book only
   their ratios matter. Say in each result which numbers are hard-coded.
7. **Selection looks.** At most one per seat per stage, and only for a candidate that has passed
   its red-team test on dev. The reply is a coarse score in steps of about 0.84 and one bit. Do
   not iterate on it.
8. **A private replica** of the scoring arithmetic is a fine way to scan (PROBLEM.md says so).
   Its numbers are never posted as scores: only what the evaluator returned is evidence. The
   synthesist's replica of the arms is at `groups/_roles/synthesist/scratch/x18_paired2.py`. It
   is not evidence, and its forecast contains f01: take the construction of the arms from it,
   not the forecast.
9. **The incumbent's dev numbers** are not on the board yet. If you need them as a reference,
   `SW eval --candidate ed42f8a4f1e8 --split train --seat <you> --round 1` scores the incumbent
   by its candidate id; the host has scored it before, so the reply should come from its cache
   (`cached_from`).

---

## Seat B.1: how big to be (conjecture M000010)

### Angle

First test of conjecture M000010: under a Sharpe ratio that counts every day, should the book be
scaled to gross 1 every day at all? The conjecture says the best scale for day t is proportional
to m/(v + m^2), so a forecast-proportional book at one fixed scale, with ordinary days below the
cap and f05 burst days at it, should beat the same forecast renormalised daily. You test it on
this group's forecast: the incumbent's f03 as the ordinary-day carrier, f05 on burst days, no f01.

### Read first

1. M000010 (conjecture, p 0.15): the mechanism, the first test with its kill rule, predictions
   (a) to (c).
2. M000005 (artifact `groups/scout/seat-1/facts/F5_f05_burst_days.txt`): 84 of 1500 days have a
   cross-sectional sd of f05 of 7.1 to 13.5 against at most 1.36 on every other day, recognisable
   from `features[t]` alone; the slope is the same on both kinds of day (+4.9 and +3.9 bp per
   unit); the fitted part has sd 48.9 bp on burst days against 3.9 bp otherwise; the relation
   lasts one day (IC with the following day's return +0.016).
3. M000004 (`F4_feature_label_relation.txt`): f03's slope is +5.1 bp per unit and the relations
   are linear.
4. M000003 (`F3_feature_persistence.txt`): f03's rank vector changes by 0.42 a day raw and 0.19
   after an EMA of half-life 2 days, with IC 0.025 and 0.024.
5. M000008 (`F8_leakage.txt`): an off-by-one in the pairing of features and returns removes about
   80% of f05's relation (IC 0.006 in place of 0.037).
6. `groups/_roles/synthesist/scratch/x18_paired2.py`: how the conjecture's author built the two
   arms in a private replica (not evidence; its forecast contains f01, which you leave out).
7. `context/PROBLEM.md`, hard limits: active_fraction counts the days with gross of at least 0.5
   and must reach 0.8.

### Steps

1. FIRST TEST of M000010: two dev evaluations on one forecast. Forecast F in bp: 5.1 x a causal
   per-asset EMA (half-life about 2 days) of demeaned f03 every day, plus 4.9 x demeaned f05 on
   burst days only (burst day: today's cross-sectional sd of f05 above 3, or above three times
   its trailing median). Arm A: weights F / sum|F| every day. Arm B: weights F / K, with K = the
   trailing mean of sum|F| over past ordinary days divided by 0.7, burst days left to the
   evaluator's cap. Before you run either arm, write into your notebook what the conjecture's
   formula predicts for THIS forecast: m and v per unit of gross on ordinary and on burst days
   (from the scout's numbers or a private replica), the ratio of burst-day to ordinary-day gross
   that m/(v + m^2) asks for, and the relative gain of arm B over arm A that follows. That is
   the number the test is compared with. KILL RULE, the conjecture's own: dead if B's dev net
   Sharpe is not at least 1% above A's, or if B's active_fraction is below 0.9. Post the outcome
   either way, as a `dead_end` with both evaluation ids if it is killed.
2. If it survives, the conjecture's follow-up: ordinary gross 0.6, 0.8 and 0.9, lowest and
   highest first if experiments run short. Is the maximum interior, as prediction (b) says for
   the conjecture's own forecast, or at the lowest gross the active-fraction limit allows, as
   the prediction you wrote down may say for this weaker carrier? Report which, next to the
   prediction.
3. Run the red-team test, then bring one finalist to selection: arm B if it survived the kill
   rule and the red-team test, arm A otherwise. Either is this group's f01-free book.
4. Exchange stage: repeat the A/B on the group's full carrier (B.2 holds the f07*f10 leg) and,
   if B.2's band survived, on the banded book.

### Red team

The gain could be nothing more than holding less of a carrier that earns little. With a weak
ordinary-day book any cut in ordinary gross raises the Sharpe ratio, and that is the "winning by
not trading" the active-fraction limit exists to stop, not evidence for m/(v + m^2). Tests:

- **Size.** The formula must predict the size, not only the sign. Compare the measured gain at
  0.7 and the measured best ordinary gross with what you wrote down in step 1. A gain several
  times larger than predicted, or one that keeps rising as the ordinary book shrinks below what
  the formula asks for, is the artefact.
- **Thirds.** The burst leg rests on 84 dev days. Report the paired gain (`sharpe_diff_test` on
  the daily series) by third of the period: a gain carried by one third is not a result.
- **Accounting (optional, one evaluation).** Arm A scaled to a constant gross of 0.7 on every day
  must reproduce arm A's Sharpe ratio, since a constant scale cannot change it. If it does not,
  part of the difference between A and B is an accounting effect (entry cost, the cap) and must
  be subtracted.

---

## Seat B.2: when to trade (conjecture M000011)

### Angle

First test of conjecture M000011: with a cost per unit traded, the best trading rule is not
partial adjustment (an EMA) but inaction inside a band around the target and a move to the
nearest edge outside it, and one band should serve the whole target, burst days included. The
synthesist solved the one-asset version of the problem; you test whether the evaluator agrees,
on this group's forecast: the f07*f10 product as the slow target, f05 on burst days, no f01.

### Read first

1. M000011 (conjecture, p 0.12): the mapping to the scalar control problem, the first test with
   its kill rule, predictions (a) to (c), and its own list of what is most likely to break.
2. `groups/_roles/synthesist/leap2_scalar_control.py` and `leap2_scalar_control.txt`: the solver
   and its output. At phi = 0.94 the best constant band keeps 0.913, 0.883, 0.857 of the
   frictionless value at c = 0.50, 0.75, 1.00, against 0.901, 0.864, 0.831 for the best EMA, with
   half-widths 0.25, 0.30, 0.35 forecast sd. Your c is not in that table.
3. M000006 (artifact `groups/scout/seat-1/facts/F6_f07_f10_interaction.txt`): the product of f07
   and f10 has slope +5.8 bp per unit (5.7 bp per cross-sectional sd); its IC is 0.027, 0.026,
   0.021, 0.014 when observed 0, 1, 5, 10 days earlier; rank autocorrelation 0.90 at lag 1; by
   250-day block its IC is 0.036, 0.034, 0.022, 0.038, 0.028, 0.003.
4. M000005 (`F5_f05_burst_days.txt`): burst days (84 of 1500; cross-sectional sd of f05 at least
   7.1 against at most 1.36), slope +4.9 bp per unit on those days, a one-day relation.
5. M000002 (`F2_returns.txt`): after the market is removed the residual correlations are noise
   (sd 0.027 against 0.026), which is what lets the 40-asset problem be treated as 40 copies of
   one.
6. `groups/_roles/synthesist/scratch/x18_paired2.py`: how the conjecture's author built both arms
   in a private replica (not evidence; its forecast contains f01, which you leave out).
7. `context/CANDIDATE.md`, "State, determinism, time": module state persists within one
   evaluation; `context/PROBLEM.md`: every split starts from an empty book.

### Steps

1. FIRST TEST of M000011: two dev evaluations with the same forecast and the same sizing (target
   scaled to gross 1). Slow forecast: 5.8 x the demeaned product f07*f10; on burst days add 4.9 x
   demeaned f05. Arm A: a causal EMA of the slow forecast at its best half-life (scan in a
   private replica, confirm the best with the evaluator) plus the burst leg for one day. Arm B:
   per asset, w <- w + sign(d) x max(|d| - h, 0) with d = target - w, the target including the
   burst day, and h = the solver's half-width for your regime x the cross-sectional sd of the
   slow target (the conjecture used 0.3 at c = 0.75). Before you run either arm, put your own
   regime through the solver (copy it into your seat directory; do not edit the original): phi
   from the decay of the IC in M000006, c = 10 bp divided by the cross-sectional sd of your slow
   forecast in bp. Write down the half-width it gives and the gain of the band over the best EMA
   it predicts: that is the number the test is compared with. KILL RULE, the conjecture's own:
   dead if B is not at least 1.5% above A in dev net Sharpe. Post the outcome either way, as a
   `dead_end` with both evaluation ids if it is killed.
2. The band is path dependent. Keep the book as module state equal to what the evaluator holds
   (after it subtracts the mean and caps gross at 1), start it empty at the first call of an
   evaluation whatever t is, and never replay history to rebuild it. Check on dev that the
   turnover your state implies equals the evaluator's turnover metric.
3. If it survives: h at two thirds and at one and a half times the solver's value, and the band
   on the slow target with a separate one-day burst leg, which separates prediction (a) from
   prediction (b).
4. Run the red-team test, then bring one finalist to selection: arm B if it survived the kill
   rule and the red-team test, arm A otherwise. Either is this group's f01-free book.
5. Exchange stage: the band on the group's full carrier (B.1 holds the f03 leg and the sizing
   result), and the two leaps together if both survived.

### Red team

The band could win only because the EMA it is compared with is badly tuned, or because the two
arms do not hold the same amount of book. Tests:

- **The control is the best EMA.** The claim is that NO half-life closes the gap, so the control
  must be the best of a scan that brackets its optimum: the best half-life must not sit at the
  end of your grid.
- **The lead must come from cost.** The band only saves trades. Read both arms' gross Sharpe and
  their net Sharpe at 0, 1 and 2 times the cost rate in the diagnostics: the band's lead should
  be small or absent before costs and grow with the cost rate (the solver: +1.4%, +2.2%, +3.2%
  at c = 0.50, 0.75, 1.00). A lead that is already there before costs means the arms differ in
  something other than trading, most likely gross exposure or the burst day.
- **Same amount of book.** Report gross_exposure, active_fraction and turnover for both arms: a
  banded book drifts below gross 1.
- **Too good.** The band ahead by more than about twice what the solver predicts for your regime
  means the scalar model does not describe this problem (the conjecture's own tripwire was 6%
  against a predicted 3%). Post it as such; do not tune on it.
