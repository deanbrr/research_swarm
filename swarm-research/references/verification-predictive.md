# Verifying forecasts and predictive models

A forecasting result is a claim that one way of predicting is more accurate than another on data
it has not seen. Almost every way that claim goes wrong is a way of having seen the data after
all. The statistics are in `scripts/swarmlab/stats_predictive.py`, callable from the command line
(`swarm stats list`).

## How these results go wrong

Leakage has a published taxonomy (Kapoor and Narayanan); each kind maps to a mechanical check.

| failure | what it looks like | what catches it |
|---|---|---|
| No real test set | The model was chosen using the data it is reported on. | Selection, confirmation and vault are different slices; the selection split gives coarse feedback only. |
| Preprocessing on all the data | Scalers, imputers, encoders or feature selection fitted before the split. Screening 5,000 noise features on all the data and then cross-validating gives about 99% accuracy on pure noise. | A candidate is a function of the data handed to it; `target_shuffle_test` (a pipeline that still predicts a shuffled target is leaking). |
| Duplicates | The same rows, or near copies, on both sides of the split. | `duplicate_rows`. |
| Illegitimate features | A proxy of the target, or something not known at prediction time (the units shipped, the closing value). | `feature_target_scan`; a candidate interface that hands over only what is known in advance. |
| Temporal leakage | Training on the future of the test period; random K-fold on a time series. | `temporal_order_check`; rolling-origin evaluation (`rolling_origin_splits`), gaps at least the horizon long. |
| Non-independence | Rows from the same entity on both sides; overlapping multi-step targets. | Group-wise splits (`group_kfold`); clustered or dependence-robust standard errors in the gate. |
| Winning by skipping | Better average accuracy because the hard series are not forecast. | A coverage health gate: every series, every horizon, finite and in range. |
| The wrong loss | Optimising percentage error rewards under-forecasting: for a lognormal target the forecast that minimises absolute percentage error is far below the median. | Proper scores matched to the target (squared error for means, pinball for quantiles, CRPS or log score for distributions); scaled errors for comparability. |
| Shift | Fine on the validation period, wrong after a regime change. | `population_stability_index`, `ks_shift`; sub-period stability in the certificate. |

## The statistics and how to read them

**Diebold-Mariano** (`dm_test`). Tests whether two forecast series have equal expected loss, from
the per-observation loss differences. For horizon h it uses h-1 lags, the Harvey-Leybourne-Newbold
small-sample factor and a t reference. Read it with three cautions:

- It compares two *forecast series*, not two models. It says which did better on this sample.
- For multi-step forecasts in small samples the variance estimate is fragile and can come out
  non-positive; the function reports that instead of returning a huge statistic. Below roughly 50
  observations treat any DM result as weak.
- It degrades when the loss differences are strongly autocorrelated, notably against naive
  benchmarks. Look at their autocorrelation before trusting it.

**Clark-West** (`clark_west`). For *nested* models (the larger model contains the smaller), plain
DM on squared errors is badly undersized; use this adjusted test, one-sided.

**Model confidence set** (`model_confidence_set`). When many models were compared, the set of
models that cannot be told apart from the best at a given level. The honest answer to "which is
best?" is often "these four".

**Scores** (`squared_error`, `absolute_error`, `pinball_loss`, `crps_gaussian`, `crps_sample`,
`log_score_gaussian`, `brier_score`, `interval_score`). Each returns per-observation losses, lower
is better, so they feed paired tests directly. Use `skill_score` against a naive forecast and
`mase` for scale-free errors. Avoid MAPE and sMAPE as objectives.

**Calibration** (`pit_values`, `expected_calibration_error`, `reliability_table`,
`interval_coverage`). A forecast distribution should be right about its own uncertainty.
`interval_coverage` tests the claimed coverage (Kupiec) and whether misses cluster in time
(Christoffersen).

**Conformal checks** (`split_conformal_radius`, `conformal_coverage_check`, `aci_step`). A
distribution-free way to check claimed intervals: under exchangeability the coverage of a split
conformal interval is guaranteed to lie in a narrow, known band. For streams, the adaptive
variant tracks the miscoverage rate under drift.

## The release gate for a forecasting problem

Units are forecast origins (or tasks), scores are negative losses, and the gate tests the paired
mean difference between challenger and incumbent on a fresh slice. Choose the standard error to
match the dependence: `ewc` (the default) for consecutive origins, `cluster` when units fall in
at least eight independent groups, `iid` only for genuinely independent tasks. The decision is
taken on the p-value from the statistic's own reference distribution; with few clusters or a
short slice, "1.645 standard errors" is not a 5% test. Each gate reports the smallest gain it
could have detected.

What was measured for `ewc` (the test alone, nominal one-sided 5%, AR(1)-shaped differences
with no true gain, 10,000 slices a cell): it released between 4.6% and 5.3% of the time on
slices worth at least 25 independent origins, where n origins with lag-1 autocorrelation rho
are worth about n(1-rho)/(1+rho). On the same null `iid` released 17% of the time at
autocorrelation 0.5 and 29% at 0.8. `contract.md`, "How often the gate releases by chance",
has the table. Two cases need your attention when you frame a forecasting problem:

- **Multi-step forecasts from adjacent origins overlap.** With horizon h and one origin per
  period, neighbouring units share h-1 of their h target periods: the lag-1 autocorrelation of
  the differences is near (h-1)/h, but nothing reaches beyond h-1 origins. `ewc` reads that as
  strong persistence and is too cautious. Measured for h = 7 on 71 origins: release rate under
  no gain 0.034 and power against a gain of 4 true standard errors 0.53, where the
  rule-of-thumb number of cosine terms gave 0.063 and 0.98. For such units fix `gate.ewc_dof`
  in the contract (the demand-forecast example sets `"ewc_dof": 6` for slices of about 70
  origins, and its level in that design is the 0.063), or space the origins a horizon apart.
- **A slowly drifting component under origin-level noise** (a level shift one model tracks and
  the other does not) is not detected from the lag-1 autocorrelation: in the case measured the
  5% test released 9.7% of the time on 250 units and 6.9% on 1000. Longer slices are the only
  remedy the kit offers.

The best of M candidates on the selection split is optimistic by about 1.5 standard errors for
M = 10 and 2.5 for M = 100. That is why the selection score is never the result.

## What the certificate reports for a predictive run

The vault comparison (paired mean gain with its standard error), a Diebold-Mariano test at the
horizon of `verification.options.horizon` (counted in scored units: 1 when no target belongs to two
units, whatever the calendar horizon of the forecasts), relative skill over the baseline, units won and lost, stability across the two
halves of the vault and across clusters where the evaluator supplies them, and a model confidence
set over the swarm's trials when there are enough of them.

## Designing a forecasting evaluator

- Rolling origins inside each split; the candidate gets history through the origin and only the
  covariates genuinely known in advance for the horizon.
- One unit per origin (average over series), or one per series-origin with `unit_clusters` set to
  the origin, so the gate's standard error reflects the dependence.
- Scale errors per series by an in-sample naive error, so no single large series dominates.
- Health gates: coverage of all series, share of non-finite or out-of-range forecasts.
- A placebo split with the target permuted in time within each series, over the period it mirrors
  and the data before it (never over the confirmation slices or the vault), and a reference that
  predicts the median of the history it has been shown. Check that a strong honest candidate
  does not beat it there, and that copies of the reference moved a little are flagged no more
  often than the threshold says (`contract.md`, "Designing the slices").

## Limits

Heuristic thresholds for drift and feature screening (stability index bands, correlation
cut-offs) have no rigorous basis; they flag things to look at, they do not decide anything. The
calibration of every test here was checked by simulation on a small number of designs.
