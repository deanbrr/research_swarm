# Group A, round 1: the slow signal f01, and what a conventional book on it is worth after costs

Charter written by the director before any seat has run anything. Every statement about the data
below is a scout measurement on the dev split (in-sample, status "unverified"), cited by message id.
No trading rule has been scored yet. Nothing here is a finding of this group: it is a list of
questions to answer and things to test.

## The charter in one table

| field | |
|---|---|
| group | A (seats A.1 and A.2) |
| status | new |
| approach family | Conventional cross-sectional book: one slow signal turned into dollar-neutral weights by rank or z-score, smoothed in time, gross exposure 1 every day. The incumbent's construction, changed one axis at a time. |
| problem variant | The full problem as stated, on one share of the features: f01 and the incumbent's own f03. No burst-day leg, no interaction term, gross 1 throughout. |
| information share | f01 as the scout measured it: strength, horizon and linearity (M000004), persistence and what an EMA does to its ordering and its IC (M000003), stability over dev (M000007); plus the incumbent's code and its feature f03. Outside this group's share this round, by design: f05's burst days (M000005) and the f07*f10 product (M000006). They are group B's; a seat here may score either once as a control and builds no candidate on them. |
| does without | Nothing (this group holds the round's most attractive lead, f01). |
| long shot | no |
| forecast | 0.50 |

## The question

The incumbent ranks the assets on f03 every day and rebuilds its book from scratch. The scout
measured a second feature, f01, whose relation to the next-day return on dev is more than twice as
strong (mean daily IC +0.058 against +0.025, M000004) and whose ordering changes more slowly (the
daily L1 change of its rank vector is 0.30 against 0.42 for f03, M000003). Nobody has scored a
book on it.

This group answers three things with the evaluator:

1. What does a conventional book on f01 earn after costs, next to the incumbent?
2. How much of that rests on choices fitted to dev: the smoothing half-life, the shape of the
   book, the weight given to f03?
3. Does it survive the tests that would expose it as a timing error, a cost artefact or the
   property of one stretch of the dev period?

## Why the group is cut this way

f01 is a lead: a relation fitted to open data that no gate has released. This group is the only
one that holds it this round. Group B works without f01 for the whole round, so that the round
still has a line standing if f01 turns out to be an artefact of the dev period.

For the same reason this group leaves group B's two leads alone: f05's burst days (M000005) and
the f07*f10 product (M000006). You can read those messages; you do not build on them. A seat here
may score either once as a control. No candidate of this group is built on them, and none that
contains them goes to the selection split. Putting the pieces together is a later round's work,
after a gate has confirmed one side on fresh data.

The incumbent is the one starting point both groups share. Its feature f03 is yours to keep, to
smooth or to drop, on the evidence.

## Success

1. At most one finalist per seat on the selection split, built on f01 (with or without f03),
   inside both hard limits (turnover at most 0.5, active_fraction at least 0.8), whose advantage
   over the incumbent on dev holds in each third and at twice the cost rate, and for which the
   selection reply reports `beats_incumbent_by_one_paired_se = true`.
2. Two posted answers with evaluation ids: over which range of smoothing half-lives the dev net
   Sharpe is flat (A.1), and what the shape of the book is worth at equal turnover (A.2).

## Stop when

- Stop refining when a change's paired gain on dev (`sharpe_diff_test` on the evaluator's daily
  series) is below one standard error: post the plateau and bring the simplest candidate on it.
- Stop the line and post a `dead_end` if the f01 book's advantage over the incumbent is gone at
  twice the cost rate, comes from one third of dev only, or does not survive one extra day of lag.

## Forecast: 0.50

My probability, stated now, that this line ends the round with a verified improvement, by which I
mean: a finalist of this group that the skeptics do not refute, that keeps both hard limits, and
that the gate releases on a fresh confirmation slice. Most of the other 0.50 is the chance that
f01's relation does not hold after day 1499. Dev cannot tell: every relation in the scout's
messages was found and measured on dev (M000008, point 4).

Two smaller forecasts, to be checked next round: that a book on f01 beats the incumbent on dev in
every third at twice the cost rate, 0.9; that the selection bit comes back true for the group's
finalist, 0.6.

## Ground rules for both seats

1. **Alignment.** `features_hist[-1]` is today's row and `returns_hist` has one row fewer. A
   timing error barely shows on f01 (M000008: IC 0.055 in place of 0.058), so the score will not
   warn you. Check the pairing in code, not by the result.
2. **Cold start.** On a held-out split the first call already has t = 1505 with the whole
   history (CANDIDATE.md). Write the candidate as a function of the history it is handed, so that
   a cold first call gives the same weights as a call made in sequence. Budget: 120 seconds for
   one evaluation.
3. **Comparisons are paired.** Two Sharpe ratios 0.2 apart on dev tell you nothing by themselves
   (the standard error of one is about 0.41). Compare two candidates through their daily series
   (the `series_file` of each dev reply) with `sharpe_diff_test`
   (`SW stats help --json '{"name": "sharpe_diff_test"}'`). Print turnover next to every score.
4. **What is in-sample.** Any number copied from the dev analysis into the candidate (a slope, a
   half-life) makes its dev score in-sample for that number. Say in each result which numbers
   are hard-coded and where they came from.
5. **Selection looks.** At most one per seat per stage, and only for a candidate that has passed
   its red-team test on dev. The reply is a coarse score in steps of about 0.84 and one bit. Do
   not iterate on it.
6. **The incumbent's dev numbers** are not on the board yet.
   `SW eval --candidate ed42f8a4f1e8 --split train --seat <you> --round 1` scores it by its
   candidate id; the host has scored it before, so the reply should come from its cache
   (`cached_from`). A.1 does this once and posts it as a result; its `series_file` is the paired
   reference for the whole group.
7. **A private replica** of the scoring arithmetic is a fine way to scan (PROBLEM.md says so).
   Its numbers are never posted as scores: only what the evaluator returned is evidence.

---

## Seat A.1: the time axis

### Angle

Keep the incumbent's construction (within-day rank, weights linear in rank, gross 1) and change
one thing at a time: first the feature (f01 for f03), then how fast the book follows it. f01's
ordering changes slowly, so the question is how much causal smoothing of the signal before ranking
pays for itself at 10 bp per unit of turnover, and over what range of half-lives the answer is
flat enough to be trusted on days nobody has seen.

### Read first

1. `candidates/ed42f8a4f1e8/strategy.py`: the incumbent in four lines (rank of today's f03,
   gross 1, rebuilt daily).
2. M000004 (artifact `groups/scout/seat-1/facts/F4_feature_label_relation.txt`): f01 mean daily
   IC +0.058 (t=+14.3), slope +10.8 bp per unit, 11.3 / 9.5 / 11.8 by third; observed L days
   earlier its IC is 0.058, 0.054, 0.046, 0.033, 0.021 at L = 0, 1, 5, 10, 21.
3. M000003 (`F3_feature_persistence.txt`): daily L1 change of the unit-gross rank vector, raw
   and after a per-asset EMA of half-life 2, 5, 10, 21 days: f01 0.301, 0.136, 0.090, 0.066,
   0.047 (f03, the incumbent, raw: 0.423); f01's IC after the same EMA: 0.058, 0.054, 0.052,
   0.046, 0.038.
4. M000008 (`F8_leakage.txt`): pairing features with the wrong return row changes f01's IC only
   from 0.058 to 0.055, so a timing error will not show in the score.
5. `context/CANDIDATE.md`, "State, determinism, time": on a held-out split the first call
   already has t = 1505 with the whole history.

### Steps

1. Score the unchanged incumbent once on dev by its candidate id (ground rule 6) and post it as a
   result: nobody has its dev diagnostics yet, and its series is the paired reference for
   everything this group does.
2. Control: the incumbent's file with f01 in place of f03 and nothing else. Record net and gross
   Sharpe, turnover, cost, the thirds and the net Sharpe at twice the cost rate.
3. Smoothing: a causal per-asset EMA of f01 before ranking, written as a function of
   `features_hist` so that a cold first call at t = 1505 gives the same weights as a call in
   sequence. Scan half-lives from 1 to 13 days in a private replica, then confirm two or three
   of them with the evaluator.
4. Describe the plateau, not the peak: compare neighbouring half-lives with `sharpe_diff_test`
   on the evaluator's daily series and state the range inside which no pair differs by more than
   one standard error.
5. Run the red-team test, then bring one finalist to selection: the simplest book in the middle
   of the plateau.
6. Exchange stage: put A.2's shape on your smoothing and test whether the two gains add.

Scope: f01 and the incumbent's f03 only. f05's burst days and the f07*f10 product are group B's
this round: one control evaluation at most, no candidate built on them.

### Red team

Three ways this could be empty, each with its test.

- **Timing.** A look-ahead or an off-by-one is invisible on f01 (M000008). Score the finalist
  with every feature row lagged one more day: M000004 says that should cost roughly 8% of the IC
  (0.054 against 0.058). A lagged version that scores the same or higher, or one that collapses,
  means the alignment is not what you think.
- **Half-life fitted to noise.** If the half-life you chose is best only at the stated cost and
  another wins at twice the cost (both are in the diagnostics), you have fitted the cost rate:
  report the plateau and move to its middle.
- **Period.** The advantage over the incumbent must be positive in each third and must not rest
  on the best five days (both are in the diagnostics). Say so if it does.

Keep turnover below 0.5 and active_fraction at 1.0 in every run you report.

---

## Seat A.2: the cross-section axis

### Angle

Build the day's book from a forecast in return units and not from ranks: expected return = slope
x feature, with the slopes estimated inside `positions()` from the history it is handed (no
`fit()`, no slope copied from the dev analysis), and weights proportional to forecast over
variance. Two questions, both without any smoothing in time so that they stay separate from
A.1's: what the shape of the book (rank, z-score, volatility scaling) is worth for f01, and
whether the incumbent's own signal f03 earns a place beside f01 when its weight is learned from
trailing data.

### Read first

1. `candidates/ed42f8a4f1e8/strategy.py`: the incumbent's shape, weights linear in rank.
2. M000004 (`groups/scout/seat-1/facts/F4_feature_label_relation.txt`): joint slopes f01 +10.8
   bp per unit (t=+13.9) and f03 +5.1 (t=+4.6); decile means of the label rise monotonically
   with f01 from -18.7 to +20.1 bp; the effect is proportional to the asset's own volatility
   (ratio 1.03, se 0.27; 0.63 and 1.48 by half).
3. M000002 (`F2_returns.txt`): per-asset daily volatility from 1.52% to 2.79%, a stable property
   of the asset (Spearman +0.956 between halves); one market factor, betas 0.65 to 1.28, no
   clusters in the residuals.
4. M000007 (`F7_stability_regimes.txt`): f03's slope is +5.1 bp (t=+6.1) in days 0-1249 and +1.5
   (t=+0.8) in days 1250-1499, a window chosen after looking; f01's IC is +0.059 and +0.056 over
   the same two windows.
5. M000008 (`F8_leakage.txt`): pooled slopes barely overfit (IC 0.080 in-sample, 0.077 out of
   sample for 12 slopes), per-asset slopes do (0.113 against 0.041). Keep every estimate pooled
   across assets.

### Steps

1. Control: the incumbent's file with f01 in place of f03 and nothing else. A.1 runs the same
   control blind; two independent copies that agree are worth having.
2. Shape, no smoothing: (i) weights proportional to the within-day z-score of f01; (ii) the same
   divided by the asset's trailing volatility (forecast proportional to z x volatility, variance
   to volatility squared), with volatility from `returns_hist` only. Scan in a private replica,
   confirm the two that matter with the evaluator, and judge each against the control by
   `sharpe_diff_test` on the daily series, with turnover printed next to every score.
3. Two signals: add z(f03) with weights from a pooled regression of past returns on
   [z(f01), z(f03)] computed inside `positions()` from history alone, once over all past days and
   once with a memory of about 250 days. Report the learned weight of f03 through time and
   whether the two-signal book beats f01 alone in each third. State what the rule does in its
   first days, when there is no history to learn from.
4. Run the red-team test, then bring one finalist to selection: the simplest book that holds in
   all three thirds.
5. Exchange stage: combine with A.1's smoothing, and check that the candidate still gives the
   same weights on a cold first call at t = 1505.

Scope: f01 and the incumbent's f03 only. f05's burst days and the f07*f10 product are group B's
this round: one control evaluation at most, no candidate built on them.

### Red team

- **Turnover in disguise.** z-scores and 1/volatility weights move more from day to day than
  ranks do, so a higher gross Sharpe can be paid back in cost, and turnover has a hard limit of
  0.5. Test: every comparison at the stated cost and at twice the cost, with turnover reported.
  A shape that wins only before costs is not a result.
- **A learned weight that chases noise.** If the learned-weight book does not beat f01 alone in
  at least two of three thirds, or the paired gain is under one standard error, drop f03 and
  post that as a dead end.
- **Leakage through the estimate.** An estimate made inside `positions()` leaks if it uses a
  return row it should not have. Assert in code that at decision day t the regression pairs
  `features_hist` rows 0..t-1 with `returns_hist` rows 0..t-1 and nothing later, and score one
  variant with the features lagged a further day: it should cost a little, not everything.
