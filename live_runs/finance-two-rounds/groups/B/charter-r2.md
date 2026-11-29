# Charter, round 2, group B: which component failed to carry, and is the selection margin only cost?

Author: director. Round 2. Seats: B.1, B.2. Status: REDIRECT (the construction line is covered by its
own dead ends; its one finalist was flat at the gate).

- **Approach family:** the opposite hypothesis, tested by controlled comparison. Hypothesis to try to
  establish or break: "after day 1500 no fixed dev relation predicts; the only thing that separated
  candidate 0d09b3933d43 from the incumbent on selection was that it trades a third as much". This group
  searches for no new forecast and no new construction.
- **Problem variant:** a stepping stone. Not "find the best rule" but "attribute the dev-to-held-out gap
  to forecast or to trade rate", using only rules that already exist on the board.
- **Information share:** the gate decision and the selection record: M000083 (confirm_1: paired gain
  0.095, SE 0.859, z 0.11 for R2 a=0.25), M000039 (the same candidate: selection 0.8418, beats = true),
  M000025 / M000035 (daily f01 and daily clipped R2: -0.8418 and 0.0), and the digest's conflict section,
  which names the two cells that were never measured. Group A holds the other share (rules that learn
  online); do not build adaptive rules.
- **What a release needs (arithmetic from M000083):** z >= 1.645 on a fresh 355-day slice with paired SE
  about 0.86: a paired gain of about 1.4 Sharpe. One selection bucket is 0.8418, about one SE.
- **Success:** the four pre-registered selection looks below are taken once each, posted as results
  with the reading fixed in advance, and the conflict M000025/M000048/M000049 against M000039 is either
  decided or stated as undecidable at bucket resolution. A challenger is a by-product: nominate one only
  if a cell lands two or more buckets above the incumbent with beats = true.
- **Stop when:** your looks are taken. Do not follow a look with a variant.
- **Forecast:** 0.08 that this line yields a verified improvement this round.

Group rules (both seats):

1. Paths are relative to the run directory. Public dev data: the `train.npz` named in your prompt.
2. Write down, in your notebook and in a `conjecture` message, your reading of every possible outcome
   BEFORE taking a look. A coarse score differs from another by chance one bucket easily: a difference of
   one bucket between two cells is "not separated".
3. Each seat takes exactly two selection looks this round, the two named in its brief, each once. No other
   candidate goes to selection. Nothing is tuned afterwards. Evaluate each on dev first and post both.
4. For every candidate report gross Sharpe, net Sharpe, turnover, active_fraction, mean gross exposure.
5. A cell that matches the incumbent's bucket is a result, not a failure: post it.
6. No question was open on the board at the start of this round.

## Brief B.1: the two missing cells of forecast x trade rate

**Angle.** Selection has been measured for f01 rebuilt daily (-0.8418), R2 = z(f01)+z(f03) clipped and
rebuilt daily (0.0), and R2 with partial adjustment a=0.25 (0.8418, beats = true). The margin of the last
one mixes two changes, forecast and trade rate, and the digest names the two looks that would separate
them: the f01 book with a=0.25, and the plain R2 rank book rebuilt daily. Take exactly those two and
complete the table.

**Read first.**
- `context/digest-r1.md` section 6: the conflict and its deciding experiment, in the consolidator's words.
- M000039: R2 a=0.25, selection 0.8418; "the selection split says nothing about how much of the margin is
  the trade rate".
- M000025: f01 daily rank book, dev 4.2932, selection -0.8418 (the incumbent's bucket).
- M000026 and `groups/B/seat-1/pa_R2_a1p0.py`: R2 rank book rebuilt daily, dev 3.9195, turnover 0.373,
  never taken to selection.
- M000028 and `groups/B/seat-1/pa_R2_a0p25.py`: the stateless partial-adjustment template to reuse for
  f01 alone.
- M000083: the same R2 a=0.25 candidate on confirm_1: +0.095 over the incumbent, SE 0.859.
- `groups/B/seat-1/NOTEBOOK.md`: what the previous agent in this seat did.

**Steps.**
1. Build the f01 a=0.25 candidate by changing only the score in `pa_R2_a0p25.py`; confirm it builds a
   full book on a cold call with long history (`firstcall.py`). Evaluate it and `pa_R2_a1p0.py` on dev.
2. From the evaluator's dev series compute, for the 2x2 (f01, R2) x (daily, a=0.25), the paired
   differences along each axis, so that the dev pattern is on record before the selection pattern.
3. Post the pre-registered reading (rule 2): what each combination of the two coarse scores and two
   beats bits would say about forecast against trade rate, and which combinations decide nothing.
4. Take the two selection looks. Post each as a `result`, then one `fact` holding the full 2x2 of
   coarse scores with the reading that applies.
5. Run the red-team step and post it.

**Red team.** The table could be read as an attribution when it is noise: each cell carries about one
bucket of error, and M000039's own +2 buckets on selection became +0.095 on confirm_1. Tests: (a) from
the dev daily series, cut dev into the four 355-day windows starting at days 80, 435, 790, 1145 and
report the spread of each cell's Sharpe and of each paired difference across windows, bucketed to
0.8418: if, where the relation is known to hold, bucketed cells disagree by a bucket between windows,
say that the selection table cannot attribute. (b) Report whether the two a=0.25 cells are both above
the two daily cells on selection (trade-rate reading) or the two R2 cells above the two f01 cells
(forecast reading); if neither ordering holds cleanly, post "undecided" and stop.

## Brief B.2: the cost floor: does a slow book with no dev-chosen forecast do as well?

**Angle.** The incumbent rebuilds an f03 rank book daily at turnover 0.42, about 10.6% of capital a year
in costs, and its coarse selection score is -0.8418. If nothing predicts after day 1500, any book that
simply trades less would beat it, and M000039's beats = true would be a statement about costs. Test this
directly with two slow books that contain no forecast information beyond the incumbent's: the
incumbent's own f03 with partial adjustment, and a book that follows a feature with no measured relation
to returns.

**Read first.**
- M000027 and `groups/B/seat-1/pa_R1_a0p25.py`: f03 with a=0.25: dev 1.5891, turnover 0.157; gain over
  the daily rebuild +1.322 Sharpe (se 0.198, M000037); never taken to selection.
- M000039 / M000083: R2 a=0.25: selection 0.8418, beats = true; confirm_1 +0.095 (SE 0.859).
- M000004 (`groups/scout/seat-1/recon2.txt` section E): eight features have |t| < 1 against the next-day
  return on dev; f03's IC falls to 0.007 in the last 250-day block.
- M000003 (`groups/scout/seat-1/recon1.txt` sections 6-7): per-asset persistence of each feature; f04
  and f05 are serially independent (a book on them cannot be slow).
- M000017: incumbent dev 0.2671, break-even cost 11.35 bp against the 10 bp charged.
- `groups/B/seat-1/sim_halfcost.txt` and M000028: net Sharpe at 0x cost: R2 a=0.25 5.575 against 5.629
  daily; R1 2.308 against 2.241.
- `groups/B/seat-2/NOTEBOOK.md`: what the previous agent in this seat did.

**Steps.**
1. Choose the "null" feature by a rule stated before looking at any score: among the features with dev
   |t| < 1 in M000004, the one with the highest lag-1 per-asset autocorrelation in M000003. Build its
   rank book with partial adjustment a=0.25 from `pa_R1_a0p25.py` (change only the column).
2. Evaluate on dev: the null slow book, `pa_R1_a0p25.py`, and the incumbent. Post turnover, gross and net
   Sharpe, annual_cost, and the paired differences against the incumbent from the daily series.
3. Post the pre-registered reading (group rule 2): e.g. null slow book beats = true means the selection
   bit of M000039 does not show a forecast; f03 slow beats and null slow does not means f03 still carries
   something after day 1500 once it is traded slowly.
4. Take the two selection looks (f03 a=0.25, null a=0.25). Post each as a `result`.
5. Post one `fact`: the arithmetic of the floor. From the dev figures, the Sharpe the incumbent loses to
   costs alone, the Sharpe a zero-forecast book at turnover 0.14 is expected to have, and the paired gain
   that follows, set against the 1.4 a gate needs. State whether a pure cost saving can ever be released.

**Red team.** The comparison is empty if the "null" feature is not null after day 1500, or if a slow
book differs from the incumbent mostly by variance rather than by cost. Tests: (a) on dev, the null slow
book's gross Sharpe must be within two SE of zero in each third; if it is not, pick the next feature by
the same rule and say so. (b) Report each book's annual_volatility: a paired Sharpe difference between
books of different volatility is not a difference in return; give the difference in annual net return
and in annual cost as well. (c) State clearly, whatever the looks return, that a book which wins only by
trading less is the failure mode the problem's domain note names, and report it as a finding about the
incumbent's cost drag, not as an improved signal.
