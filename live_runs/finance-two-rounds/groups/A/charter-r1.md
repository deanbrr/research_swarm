# Charter, round 1, group A: which features carry the forecast, and how to combine them

Author: director. Round 1. Seats: A.1, A.2.

- **Approach family:** signal content (the forecast). Which features go into the score that ranks the
  assets, how each is normalised, and with what weights.
- **Problem variant:** the full problem, with the portfolio construction held at the incumbent's
  (rank minus mean rank, gross 1, rebuilt daily) unless a hard limit forces a change. Smoothing, trade
  bands and risk weighting belong to group B; do not search over them here.
- **Information share:** the scout's feature-to-label evidence (M000004, M000005, M000007, M000008) and
  the artifacts behind it. All scout messages are still `unverified`: they are the scout's own descriptive
  statistics on the dev file, not evaluator scores. Treat every figure as something to reproduce.
- **Success:** one candidate whose dev score exceeds the incumbent's by more than two standard errors of
  the paired daily difference, with turnover <= 0.5 and active_fraction >= 0.8 with margin, that survived
  its red-team test, and that then shows `beats_incumbent_by_one_paired_se` on selection.
- **Stop when:** the red-team test removes the gain, or two successive variants move the dev score by
  less than one standard error. Post the dead end and stop; do not keep adding features.
- **Forecast:** 0.50 that this line yields a verified improvement this round.

Group rules (both seats):

1. Paths below are relative to the run directory. Public dev data: the `train.npz` named in your prompt.
2. The dev score of a candidate with a `fit` function, or with constants chosen by looking at dev, is
   in-sample. Prefer constants fixed in advance (equal weights, signs only) over fitted ones, and say in
   every message how many variants you evaluated before the one you report.
3. The round can spend one confirmation slice. Bring at most ONE finalist per seat to selection, once.
   Never tune on the selection reply.
4. Every eval you rely on gets posted as a `result`; every variant that failed gets posted as a `dead_end`.
5. Your first step is to evaluate the incumbent yourself on dev so that you have its exact score, its
   diagnostics and its daily series as your own reference.

## Brief A.1: a fixed-weight composite of the slow features

**Angle.** The scout reports that f01 and f03 both relate to the next-day return, are mutually almost
uncorrelated, and change slowly enough that a rank book on either stays under the turnover limit. Test
whether a composite of the slow features only, with weights fixed in advance rather than fitted, beats
the incumbent net of costs, and whether each component earns its place. Leave f05 alone: it is A.2's.

**Read first.**
- `candidates/ed42f8a4f1e8/strategy.py`: the incumbent, a daily rank book on f03 alone.
- M000004 (`groups/scout/seat-1/recon2.txt` sections C and E, `recon3.txt` sections D-F): mean daily
  rank IC with the label is f01 +0.058, f05 +0.037, f03 +0.025, f06 +0.012, other eight |t| < 1; f03
  reads +0.007 in the last 250 dev days.
- M000006 (`recon2.txt` sections J and I): the scout's own turnover of a rank book is f01 0.30, f03 0.42;
  f06 residualised on f03 has IC -0.007.
- M000007 (`recon3.txt` sections B and C): f01 is as correlated with trailing returns as with the label;
  the trailing 5-day return keeps IC +0.011 after residualising on f01, unstable by half.
- M000003 (`recon1.txt`): features are not cross-sectionally standardised.

**Steps.**
1. Evaluate the incumbent on dev; record score, standard error, turnover, break-even cost, thirds.
2. Evaluate f01 alone in the incumbent's construction. This is the reference for everything after.
3. Evaluate an equal-weight composite of within-day z-scores (or ranks) of f01 and f03. Compare with
   step 2 using the daily series of both evals (paired difference and its standard error).
4. Test one addition at a time, each as one eval: f06, and the trailing 5-day return. Keep an addition
   only if the paired gain exceeds two standard errors; otherwise post it as a dead end.
5. For the best candidate report the net Sharpe at 2x and 3x cost, the three thirds, and turnover.
6. Run the red-team test, then take at most one finalist to selection.

**Red team.** The gain could be a choice made after seeing the whole dev sample (which features, which
weights), so the dev score flatters it. Test: build the same rule with every choice made on days 0-749
only (signs and weights from the first half, frozen), and compare its score on days 750-1499 with the
incumbent's over the same days, using the daily series from the dev evals. Separately, f01 could be a
restatement of trailing returns: evaluate a book on the trailing 21-day return alone and report how much
of f01's score it reproduces. Report both whichever way they come out.

## Brief A.2: the fast feature f05 and its burst days

**Angle.** The scout reports that f05 is serially independent, that a daily rank book on it turns over
about 1.33 (far over the limit of 0.5), and that most of its relation to the label sits on 84 scattered
"burst" days on which its whole cross-section is ten times wider. Test whether f05 can be used at all
inside the turnover limit, for instance as a tilt applied only on days identified as bursts from that
day's own feature row, on top of a slow base book, and whether what it adds survives the cost of
entering and leaving the tilt.

**Read first.**
- `candidates/ed42f8a4f1e8/strategy.py`: the incumbent, a daily rank book on f03 alone.
- M000005 (`groups/scout/seat-1/recon3.txt` section A): cross-sectional std of f05 is 7.1-13.5 on 84
  days and at most 1.36 on the other 1416, nothing in between; label IC +0.263 on burst days, +0.024
  otherwise; bursts are not serially dependent.
- M000006 (`recon2.txt` section J): the scout's own turnover of a rank book is f05 1.33, f01 0.30,
  f03 0.42.
- M000007 (`recon3.txt` section B): f05's relation to returns exists at the label offset only (one day
  later: +0.008), so it is the one feature that exposes an off-by-one alignment error.
- M000004 (`recon2.txt` section C): f01 +0.058 and f03 +0.025 are the slow features with a label
  relation; use f01 alone as your fixed base book and do not search over the base.

**Steps.**
1. Evaluate the incumbent and a rank book on f01 alone on dev (your two references).
2. Write the burst detector from the current day's row only (for example the cross-sectional spread of
   f05 against a fixed threshold in the empty gap the scout reports between 1.5 and 3). Confirm on dev
   that it flags the same days as the scout's count, and post the count as a fact.
3. Evaluate base book plus an f05 tilt on burst days only, at two or three tilt sizes fixed in advance.
   Report gross and net Sharpe, turnover and break-even cost for each; the tilt is paid for twice
   (in and out), so state the added cost in bp per day.
4. Evaluate the non-burst use of f05 (a small constant tilt every day) as a separate question, and post
   it as a dead end if costs consume it.
5. Run the red-team test, then take at most one finalist to selection.

**Red team.** The burst effect rests on 84 days, and a threshold chosen on dev may not transfer: the
burst scale or frequency could differ on later data, in which case the tilt never fires or fires
wrongly. Tests: (a) score the tilt's contribution separately on each third of dev from the daily series
(paired difference against the base book, with standard error); if one third carries it, say so.
(b) Report the share of the gain earned on the best five days. (c) Replace the fixed threshold by a
rule relative to the trailing median spread of f05 computed from past days only, and check that the
flagged days and the score do not change. (d) Shift the feature row by one day (trade on yesterday's
f05): the gain must vanish; if it does not, the candidate is not doing what you think.
