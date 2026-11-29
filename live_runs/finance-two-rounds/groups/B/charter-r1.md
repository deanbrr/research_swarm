# Charter, round 1, group B: from a given forecast to a book (turnover, costs, risk)

Author: director. Round 1. Seats: B.1, B.2.

- **Approach family:** portfolio construction. The forecast is taken as given; the question is how the
  mapping from a score to weights (smoothing, trade bands, weight shape, risk weighting, common-factor
  exposure) changes the net Sharpe at 10 bp per unit of turnover.
- **Problem variant:** the full problem with the forecast FROZEN to two reference scores: (R1) the
  incumbent's f03, and (R2) the equal-weight sum of the within-day z-scores of f01 and f03. Do not search
  over features or feature weights: that is group A's line, and this group exists to fail for different
  reasons.
- **Information share:** the scout's evidence on persistence, turnover and return structure (M000002,
  M000006, M000003) and the evaluator's cost diagnostics. All scout messages are still `unverified`
  descriptive statistics on the dev file, not evaluator scores.
- **Success:** a construction rule that raises the dev net Sharpe of BOTH reference scores by more than
  two standard errors of the paired daily difference, keeps turnover <= 0.5 and active_fraction >= 0.8
  with margin, and does not do it merely by holding a smaller book; then
  `beats_incumbent_by_one_paired_se` on selection for the R2 version.
- **Stop when:** the rule helps one reference score and not the other, or its gain disappears at the
  red-team test. Post the dead end and stop.
- **Forecast:** 0.35 that this line yields a verified improvement this round.

Group rules (both seats):

1. Paths below are relative to the run directory. Public dev data: the `train.npz` named in your prompt.
2. A construction parameter chosen by scanning dev is in-sample. Evaluate a small grid fixed in advance
   (three or four values), report all of it, and say how many variants you evaluated.
3. "Improving" the Sharpe by trading less is the standard way this line fails. For every candidate report
   gross Sharpe, net Sharpe, mean gross exposure, active_fraction, turnover and break-even cost next to
   the reference's. A rule whose gross Sharpe falls while net rises must be shown to gain at 0.5x cost
   too, or be reported as a pure cost effect.
4. The round can spend one confirmation slice. Bring at most ONE finalist per seat to selection, once.
   Never tune on the selection reply.
5. Every eval you rely on gets posted as a `result`; every variant that failed as a `dead_end`.
6. Your first step is to evaluate both reference scores in the incumbent's construction on dev.

## Brief B.1: how much to trade each day

**Angle.** The incumbent rebuilds its book from scratch every day and, by the scout's count, turns over
about 0.42 of it, which at 10 bp is roughly 10% of capital a year in costs. Test whether trading only
part of the way toward the target each day (partial adjustment, an exponential average of the score or
of the weights, or a no-trade band around current holdings) raises net Sharpe, and where the trade-off
between forecast decay and cost saved sits for a slow score and for a faster one.

**Read first.**
- `candidates/ed42f8a4f1e8/strategy.py`: the incumbent: rank minus mean rank on f03, gross 1, no smoothing.
- M000006 (`groups/scout/seat-1/recon2.txt` section J): the scout's own turnover of a rank book is
  f01 0.30, f03 0.42 (95th percentile 0.56), f05 1.33.
- M000003 (`groups/scout/seat-1/recon1.txt` sections 6-7): per-asset autocorrelation at lag 1/5/21 is
  f03 0.90/0.57/0.10 and f01 0.95/0.77/0.32.
- M000007 (`groups/scout/seat-1/recon3.txt` section B): label IC by horizon; f03 falls from +0.025 at
  the label to +0.014 five days later, f01 from +0.058 to +0.046.
- `context/CANDIDATE.md`, sections "State" and "Metrics": module-level state persists between calls, and
  the evaluator demeans and caps gross AFTER you return, so a smoothed book must be re-normalised by you
  if you want gross 1.

**Steps.**
1. Evaluate R1 and R2 in the incumbent's construction on dev; record net, gross, turnover, break-even.
2. Evaluate partial adjustment `w = (1-a) * w_prev + a * target`, re-scaled to gross 1, for a fixed grid
   of `a` (for example 1, 0.5, 0.25, 0.1) on both references. Hold previous weights as a pure function
   of the history if you can (recompute from `features_hist`), otherwise in module state.
3. Evaluate one alternative mechanism with the same turnover as the best `a` (a no-trade band, or
   smoothing the score before ranking) and compare at equal turnover using the daily series.
4. Report the net Sharpe at 0x, 1x, 2x, 3x cost for the reference and the best rule.
5. Run the red-team test, then take at most one finalist (on R2) to selection.

**Red team.** The gain could be nothing more than the cost line shrinking while the forecast is diluted,
in which case it depends entirely on the cost rate and on how fast these particular features decay.
Tests: (a) the rule must also not lose at 0x cost by more than it gains at 1x; report both. (b) It must
help on each third of dev, from the daily series, not on the average only. (c) Check active_fraction and
mean gross exposure are the same as the reference's: if the smoothed book runs under gross 1, rescale
and re-evaluate before claiming anything. (d) The first scored day of a held-out split starts from an
empty book with full history available: confirm your rule builds a full book on its first call there
(simulate by calling it with long history and no state) so it does not lose active days.

## Brief B.2: the shape and the risk of the weights

**Angle.** The incumbent's weights are linear in rank and ignore that assets differ in volatility by a
factor of 1.8 and share one common factor. Test whether a different weight shape (z-score, clipped
z-score, top-and-bottom groups) or risk weighting (dividing by trailing volatility, removing the book's
exposure to the common factor) raises the Sharpe for the same forecast and about the same turnover.
Leave smoothing and trade bands alone: they are B.1's.

**Read first.**
- `candidates/ed42f8a4f1e8/strategy.py`: the incumbent: rank minus mean rank on f03, gross 1.
- M000002 (`groups/scout/seat-1/recon1.txt` sections 3-5, `recon2.txt` section G): per-asset daily vol
  1.52%-2.79%, rank-persistent between halves (Spearman 0.96); betas persistent (0.83); one common
  factor carries 22% of variance and the spectrum is flat after removing it; no volatility clustering.
- M000004 (`groups/scout/seat-1/recon2.txt` section E): quintile means of next-day return are monotone
  for f01, while for f03 the top quintile carries most of the effect.
- M000009 (`groups/scout/seat-1/recon2.txt` section I): no feature is a proxy for volatility (|IC|
  against trailing 21-day volatility at most 0.022).
- `context/CANDIDATE.md`, "Return": the evaluator subtracts the mean of the weights and caps gross at 1
  after you return them; any beta or volatility adjustment has to survive that step.

**Steps.**
1. Evaluate R1 and R2 in the incumbent's construction on dev; record net, gross, turnover, volatility.
2. Weight shape: evaluate rank-linear, within-day z-score clipped at 2 or 3, and top/bottom eight equal
   weighted, on both references. Report turnover with each: shape changes turnover.
3. Risk weighting: divide the score by trailing volatility estimated from `returns_hist` only (a long
   fixed window; the first days have no history, so define the fallback), on both references.
4. Common factor: estimate trailing betas to the equal-weight market from `returns_hist` only and
   remove the book's beta; report the correlation of the daily net returns with the market before and
   after, from the daily series and the dev returns.
5. Combine only the components that individually gained more than two paired standard errors.
6. Run the red-team test, then take at most one finalist (on R2) to selection.

**Red team.** With several shapes and two risk adjustments tried, the best one looks good by
construction, and risk estimates could leak. Tests: (a) the chosen construction must gain on BOTH
reference scores and on each third of dev; a gain on one score or one third is reported as a dead end.
(b) State the number of variants evaluated and compare the best gain with the spread among all of them.
(c) Recompute volatilities and betas with a window that ends one day earlier (drop the last row of
`returns_hist`): the score must not change materially; a large change means the estimate depends on
alignment. (d) Check that turnover stayed <= 0.5 with margin on every third: concentrated shapes trade
more.
