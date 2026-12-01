# scout.1 notebook (round 1, stage r1scout)

Share: the dev split's PUBLIC data only (`fin-problem/data/public/train.npz`). No web, no evaluator runs.
I ran no `eval` (dev or selection) and read nothing outside the public data directory, the run's `context/`
and the kit's `roles/` and `references/verification-finance.md`.

## How to regenerate everything

    uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/scout/seat-1/run_all.py

(from the run directory; about one minute). It runs `s01` ... `s16`, each of which reads only `train.npz`
and writes `out/<name>.txt`, then builds one evidence bundle per blackboard message in `facts/`
(verbatim concatenations of the outputs). Two consecutive runs gave byte-identical outputs.

## Scripts

| script | what it measures |
|---|---|
| s01_structure | shapes, missing values, duplicates, stale values, copies of the label |
| s02_distributions | pooled distributions, tails, quantisation, variance decomposition, returns by asset |
| s03_time_dependence | autocorrelation of features and returns, rank persistence, L1 change of rank vectors, past-return IC |
| s04_feature_return | daily cross-sectional IC of each feature with the label, by sub-period and horizon |
| s05_anomalies | anatomy of f05, f08, f09 |
| s06_f05_bursts | the burst days of f05 |
| s07_regimes | block moments, start of sample, IC stability tests, day-level conditioning scan, periodicity |
| s08_cross_section | asset correlation structure, betas, lead-lag, feature-feature correlation, joint regression |
| s09_leakage | alignment errors, in-sample fitting against out-of-sample and placebo, memorisation, selection |
| s10_shape | deciles, U-shapes, product scan, volatility scaling, smoothing and ageing, c-interaction robustness |
| s11_interaction | the f07*f10 interaction in detail, wider non-linear scans, all effects together |
| s12_late_and_residual | end-of-period weakening, residual momentum, joint volatility-scaling test |
| s13_misc | float16 storage, ties, label tails, feature means against the market, c against market volatility |
| s14_scans | shape-free scans on the residual label: deciles, 3x3 pairs, changes, past-return products, time and asset dispersion |
| s15_regime_c | f09's common component as a state, every smoothing and sub-period printed |
| s16_f02 | closer look at f02 |

## What the dev data show (details and numbers in the outputs)

* Clean panel: no missing, duplicate, stale or impossible values. Features are stored at float16 precision.
* Returns: one market factor, no clusters, no autocorrelation, no volatility clustering, fat tails (t about 6.5 df),
  per-asset volatility differs 1.84x and is stable.
* Linear relation to the label: f01 (IC 0.058, half-life 13 d), f03 (0.025, 6 d), f05 (0.037, one day only).
  f06 is a 0.70-correlated copy of f03 with nothing of its own.
* f05 has 84 "burst days" (5.6%, independent in time, visible at decision time) on which it is ten times larger;
  the slope in bp per unit is the same on all days, so those days carry most of its relation (IC 0.26 against 0.024).
* f07*f10: a bilinear interaction (IC 0.027, t 6.4); f07 and f10 alone show nothing.
* Effects are proportional to the asset's volatility (ratio 1.03, se 0.27).
* f03 and f07*f10 are near zero in days 1250-1499 (t -1.9 and -2.7); f01 and f05 are stable.
* f09 is 79% one common daily component c[t]; weak evidence (|t| 2.1-2.8) that it shifts the slopes of f01 (up) and f03 (down).
* Nothing found for f00, f04, f08 (borderline U-shape, not established), f09's asset-specific part, f11; f02 unstable.

## Things I deliberately did not do

* No evaluator runs: candidates deliberately built to leak would have entered the ledger and the swarm's trial statistics.
* I did not read the kit's example or generator code, the sealed data, or `.host`.
* I report dependence (IC, regression slopes in bp), never the return or Sharpe ratio of a trading rule.

## Posted messages (round 1, all kind `fact`, all quotes verified by the host)

| id | evidence bundle | what it covers |
|---|---|---|
| M000001 | facts/F1_structure_quality.txt | structure, coverage, precision (float16), ties, scales, no data errors |
| M000002 | facts/F2_returns.txt | returns: tails, one market factor, no clusters / autocorrelation / vol clustering, momentum explained by features |
| M000003 | facts/F3_feature_persistence.txt | persistence of each feature, L1 change of rank vectors raw and smoothed |
| M000004 | facts/F4_feature_label_relation.txt | linear relations (f01, f03, f05; f06 a copy of f03), horizon, shape, volatility scaling |
| M000005 | facts/F5_f05_burst_days.txt | the 84 burst days of f05 |
| M000006 | facts/F6_f07_f10_interaction.txt | the f07*f10 interaction and the pair scan |
| M000007 | facts/F7_stability_regimes.txt | stability: f03 and f07*f10 weak in days 1250-1499; f09 common component as a candidate state; f02 unstable |
| M000008 | facts/F8_leakage.txt | alignment errors, in-sample fitting, memorisation, selection among features |
| M000009 | facts/F9_negative_scans.txt | what was scanned and not found |

The host stored the sha256 of each bundle at posting time. After posting I re-ran `run_all.py` once more and the
bundles came out byte-identical, so the command in each message regenerates its artifact exactly.
Do not edit `s*.py` or `run_all.py` in a way that changes an output: add new scripts and new bundles instead.
`post/build.py` builds the message files (quotes are pulled from the bundles by line prefix); `post/ids.json` maps
my working labels F1..F9 to the message ids.

## Open questions left for whoever continues this seat

* Does the weakness of f03 and f07*f10 in days 1250-1499 continue in held-out data? Dev cannot tell (t -1.9 and -2.7, window chosen post hoc).
* Is f09's common component a state for the slopes of f01 / f03, or is that the same late-period effect? Not separable in dev.
* f08: borderline U-shape (t about 3 after scanning 12 features, absent in the first 500 days). Not established.
* f02: slope +3.0 bp (t 2.6) in the first half, none in the second; dispersion tests p 0.002-0.006 uncorrected. Not established.
