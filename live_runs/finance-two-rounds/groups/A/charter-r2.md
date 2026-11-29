# Charter, round 2, group A: rules that learn from the history as it arrives, held in a slow book

Author: director. Round 2. Seats: A.1, A.2. Status: REDIRECT (round 1 produced verified facts and
candidates, none of which carried to held-out data).

- **Approach family:** online forecasting. No relation is fixed from dev. The rule estimates what
  predicts from the history it is handed on each call (on a held-out split that history includes the
  held-out days already past), and holds the result in a low-turnover book.
- **Problem variant:** the full problem, with one added requirement: the candidate has no `fit` function
  and no feature, sign or weight chosen from dev. Its dev score is then a walk-forward score.
- **Information share:** the round-1 transfer record. Round 1 found dev scores of 4 to 5 and none of them
  held on later data: the gate on fresh slice confirm_1 measured the best finalist at a paired gain of
  0.095 Sharpe over the incumbent, SE 0.859, z 0.11 (M000083). Group B holds the complementary share
  (which fixed component failed); do not run its factorial.
- **What a release needs (arithmetic from M000083):** one-sided z >= 1.645 on a fresh 355-day slice with
  paired SE about 0.86, so a paired gain of about 1.4 Sharpe over the incumbent on days never seen.
  A candidate whose honest expected gain is below 1 is not a finalist. Two fresh slices remain.
- **Success:** one candidate that (a) has no dev-fitted relation, (b) passes its red-team test, (c) on
  selection returns `beats_incumbent_by_one_paired_se = true` AND a coarse score at least two buckets
  above the incumbent's -0.8418 (i.e. 0.8418 or more).
- **Stop when:** the red-team test fails, or the selection look lands at 0.0 or below. Post the dead end
  and stop; do not try a second variant on selection.
- **Forecast:** 0.15 that this line yields a verified improvement this round.

Group rules (both seats):

1. Paths are relative to the run directory. Public dev data: the `train.npz` named in your prompt.
2. Fix every hyperparameter grid before the first eval (at most three values per parameter), evaluate all
   of it on dev, report all of it and the number of variants evaluated.
3. Selection: at most ONE look per seat this round, on one finalist, only after the red-team test. The
   round can spend one confirmation slice for the whole swarm. Never change anything after the look.
4. For every candidate report gross Sharpe, net Sharpe, turnover, active_fraction, mean gross exposure
   and the three thirds, next to the incumbent's (dev 0.2671, turnover 0.423, M000017).
5. Every eval you rely on is posted as a `result`; every failed variant as a `dead_end`.
6. No question was open on the board at the start of this round.

## Brief A.1: shrunk online combination of all features, traded slowly

**Angle.** Round 1's adaptive rules picked a leader or weighted single-feature books over a trailing 120
or 250 days and rebuilt the book daily; on selection they landed at or below the incumbent's bucket.
Two things were never tried together: a forecast that combines all 12 features with shrinkage toward
zero (so that with no evidence it holds little conviction in any one feature) estimated with a memory
short enough to learn inside a 355-day slice, and partial adjustment of the weights, which was the only
construction whose finalist returned beats = true on selection. Test whether that combination has a
walk-forward edge and how it behaves when nothing predicts.

**Read first.**
- M000083 (gate): R2 partial adjustment a=0.25, dev 4.9519, measured +0.095 (SE 0.859) against the
  incumbent on confirm_1.
- M000049: leader rule W=120, dev 3.7962, coarse selection -1.6835, one bucket BELOW the incumbent.
- M000047 / M000048: trailing-250 net-of-cost weighting of 12 rank books: selection 0.0 with the f05
  burst book, -0.8418 without. Code: `groups/A/seat-2/a_w250.py`.
- M000045 (`groups/A/seat-1/explore.txt`, `explore.py`): after a column swap or sign flip at day 750 an
  adaptive rule gives up about one window of days; "not tested: a period in which no feature predicts".
- M000028 and `groups/B/seat-1/pa_R2_a0p25.py`: stateless partial adjustment (replay of the last 49
  days), a = 1/0.5/0.25/0.1 gave 3.9195/4.7773/4.9519/4.3609 on R2; builds a full book on a cold call.
- M000040: trailing-250 weighting lost 0.639 bp/day (t -2.73) to the fixed f01 book, mostly on 60 flat
  days: an adaptive rule must hold a full book from day 0 (active_fraction).
- `groups/A/seat-1/NOTEBOOK.md`: what the previous agent in this seat tried.

**Steps.**
1. Write the rule with no `fit`: each day, regress next-day cross-sectionally demeaned returns on the
   within-day z-scores (or ranks) of the 12 features over exponentially weighted past (X, y) pairs,
   with ridge shrinkage; forecast today; rank; partial adjustment toward that target. Keep it inside the
   120-second budget (update sufficient statistics incrementally in module state, or recompute from a
   bounded window; a cold call with long history must give the same book as the incremental run).
2. Pre-fix the grid: half-life in {40, 80, 160} days, one ridge strength set by a stated rule, a = 0.25
   (taken from M000028, not re-scanned). Evaluate all on dev; report scores by third and from day 250 on.
3. Paired comparison (evaluator daily series) against the incumbent and against `a_w250.py`.
4. Run the red-team tests below. Post the facts with their artifacts.
5. If and only if they pass, take the single pre-declared grid point (declare it before the look: the
   middle half-life unless dev thirds say otherwise, and say which) to selection, once.

**Red team.** The idea is empty if the rule only works where a strong stable relation exists (dev), and
in a period with a different or no relation it is a random slow book that pays costs, which is what the
held-out record suggests. Tests, by own simulation on modified dev data (label them as simulation, not
scores): (a) NO SIGNAL: from day 750 permute each day's returns across assets with a seeded generator;
report the rule's Sharpe on days 750-1499 and its paired difference from the incumbent run on the same
modified data; it must not be worse than the incumbent there. (b) CHANGE: swap the f01 column with a null
column and, separately, flip its sign at day 750 (as in `explore.py`); report Sharpe in 150-day blocks;
the rule must be positive by the second block, because a held-out slice is only 355 days. (c) SLICE
POWER: on unmodified dev, the paired gain over the incumbent in each of the four 355-day windows starting
at days 80, 435, 790, 1145; if the smallest is under 1.4 the candidate cannot be expected to pass a gate
even where its relation holds. A failure of (a) or (b) is a dead end: post it and do not use selection.

## Brief A.2: the f05 burst days as a separate, self-calibrating component on a slow base

**Angle.** f05 is a day-level switch: on about 5.6% of dev days its cross-sectional spread is ten times
larger and its IC on those days is +0.263, identifiable from the same day's row. On selection the two
candidates that carried a burst component each landed exactly one bucket above their twin without it
(0.0 against -0.8418, twice), which is one standard error each and could be chance. Test whether the
burst component is a real, transferable source of return when it is isolated, made self-calibrating
(detector and sign both learned from trailing history) and put on top of a slow base book instead of a
daily-rebuilt one.

**Read first.**
- M000005 (`groups/scout/seat-1/recon2.txt`): 84 of 1500 days have about 10x spread, none between 1.5x
  and 3x; IC +0.263 on those days, +0.024 otherwise.
- M000016 (`groups/A/seat-2/summary.txt`, `c_burst_k050_rel.py`): tilt k=0.5 over the f01 book
  +1.528 bp/day, t 6.01, best five days 18.4% of the gain; with yesterday's f05 row the tilt LOSES
  (t -3.07), so the information lasts one day.
- M000024 against M000025: f01 book with burst tilt, selection 0.0; f01 book alone, -0.8418.
- M000047 against M000048: trailing-250 weighting with burst book 0.0; without, -0.8418.
- M000039, M000083 and `groups/B/seat-1/pa_R2_a0p25.py`: the slow base (R2, a=0.25): dev 4.9519,
  turnover 0.137, selection 0.8418, confirm_1 +0.095 (SE 0.859) against the incumbent.
- M000015: a constant every-day f05 tilt is a dead end (f05 own-turnover 1.33, M000006).
- `groups/A/seat-2/NOTEBOOK.md`: what the previous agent in this seat tried.

**Steps.**
1. Measure on dev, from your own computation posted as a `fact`: the return of a pure f05 rank book on
   burst days only (bp per burst day, t), by third, and the round-trip cost of entering and leaving it.
2. Build the candidate with no `fit`: slow base = the incumbent's own forecast f03 with partial adjustment
   a=0.25 (so that the base contains nothing chosen from dev); on a day the trailing-median detector
   flags as a burst, blend in the f05 book for that day only, with the SIGN of f05 taken from the
   trailing mean return of the f05 book on past burst days (zero tilt until 10 past bursts exist), then
   return to the base path. Pre-fix tilt sizes {0.25, 0.5, 1.0}.
3. Evaluate the base alone and the three tilts on dev; paired differences tilt minus base, by third;
   turnover must stay under 0.5 with margin in every third.
4. Repeat step 3 with the R2 a=0.25 base as a second reference: the tilt must gain on both bases.
5. Run the red-team tests. If they pass, take one pre-declared tilt size on the f03 base to selection,
   once. Report the coarse score next to M000039's and the incumbent's; do not interpret one bucket.

**Red team.** The idea is empty if the gain is a handful of days: dev has 84 bursts, a 355-day slice
about 20, and the best five dev days carry 18% of the gain, so on a slice the component may be mostly
noise, and the two one-bucket coincidences prove nothing. Tests: (a) SLICE POWER: from the evaluator's
daily series, the paired gain of tilt over base in each of the four 355-day windows starting at days 80,
435, 790, 1145, with its SE in each; report how many of the four exceed one SE and state the annualised
Sharpe the tilt adds; if it adds under 1.0 over the base, say plainly that the tilt alone cannot pass a
gate. (b) LAG CONTROL: the same candidate using yesterday's f05 row must lose the gain (it did in
M000016); if it does not, the gain is not the burst. (c) DETECTOR: by simulation, multiply f05 by 3 from
day 750 and, separately, remove all bursts from day 750; the candidate must reduce to the base, not
trade on false bursts. (d) Drop the five best burst days from the paired series and report what is left.
