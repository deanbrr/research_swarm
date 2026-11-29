# Swarm research report: finance-signal

Generated 2026-11-29T07:31:20Z from the run directory `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-1`. Every number below is read from the ledger, the blackboard or the certificate.

## Verdict

**CERTIFIED.** Certified: the champion beats the baseline on untouched data, reproduces, and survived every check that was run.

|  | champion | baseline |
|---|---|---|
| score on the vault | 2.011 | 0.9367 |
| standard error | 0.8359 | 0.8402 |

Paired gain on the vault: **1.076** (standard error 0.4338, z = 2.48, 355 units, test: ledoit_wolf_ewc). To count, it needs 1.725: the contract's z of 1.645 is a one-sided 0.05 test, read here on Student-t with 20 degrees of freedom. Units won / lost: 201 / 154.

## What was checked

| check | result | what it covers | detail |
|---|---|---|---|
| evaluator unchanged | pass | the evaluator directory hashes to the value frozen when the run started |  |
| data unchanged | pass | public and held-out data directories match their fingerprints from the start of the run |  |
| held-out data access | pass | every request that went through the host (an evaluation on a held-out split, a host command, the issue of the host token), granted or denied, is in the audit log; this does not detect a process that read the files directly | 32 events; 0 denied; 0 held-out evaluations granted to a non-host seat; 0 evaluations on the vault outside certification; host token issued 0 time(s) |
| lineage follows from the host's records | pass | the champion is the one the host's own gate records release, and each release is recomputed from the stored per-unit series of the evaluations it rests on |  |
| champion snapshot intact | pass | the scored code is byte-identical to its snapshot |  |
| sandbox policy | pass | static check that the candidate touches no file, network or interpreter facility; not a security sandbox |  |
| reproducible | pass | re-running the frozen evaluator on the split 'selection' returns the recorded score |  |
| mechanical verification | pass | host re-execution during the round: snapshot, policy, identical score, placebo control where the contract defines one | 2 host verdict(s) |
| placebo control (placebo) | pass | on data built so that no real effect can exist, the champion shows no significant gain over the placebo reference | gain -1.475e-05, SE 0.0001664, z -0.09 |
| adversarial review | pass | reviewer agents, one lens each, posted verdicts on the champion; a refutation had to carry its demonstration, a 'verified' verdict is the reviewer's word that its attacks failed. All reviewers are instances of one model family, so their errors are correlated: treat this as weaker than it looks | 2 could not break it, 0 refuted it, 0 inconclusive; of these 1 were the final red team; 0 verdict(s) were withdrawn |
| clean-room replication | pass | the replicator's rebuilt candidate was scored by the evaluator, and the host compared its per-unit dev scores with the champion's (correlation, largest difference). The host cannot check that the rebuild was made without seeing the champion's code: that rests on the replicator's instructions | rebuilt candidate a7e797292bd4 (E000168): correlation with the champion's per-unit scores 1.0000, largest per-unit difference 0 |
| vault: champion vs baseline | pass | one paired test on data no decision of this run depended on; this is the only unbiased estimate in the run | paired gain 1.0761, SE 0.4338, z 2.48 (needs 1.725: the contract's z of 1.645 is a one-sided 0.05 test, read here on Student-t with 20 degrees of freedom); champion 2.0113, baseline 0.93671, 355 units |
| deflated Sharpe ratio | info | how distinguishable the champion's selection-period Sharpe is from the best of that many skill-less trials; describes the search, does not decide the tier | DSR 0.595 over 14 trials (0.95 is the conventional, conservative bar) |

## What was not checked

- whether the frozen evaluator measures what you actually care about (its cost model, its data, its metric)
- performance after the last date or instance in the data, and under conditions absent from it
- processes that read held-out files directly instead of going through the evaluator (the audit log cannot see them)
- errors shared by every agent: explorers, skeptics and the replicator are instances of one model family
- for real market data: whether the model that wrote the candidate remembers the vault period (use a vault that post-dates the model's training data, or anonymised data)

## Was the swarm worth it?

Not measured. Without an independent arm at the same budget, this run shows what the swarm found, not that a swarm was needed to find it. Run the equal-budget ladder to know.

## How the run went

| round | decision | fresh slice | challenger | paired gain | SE | z | detectable gain (80%) | champion after |
|---|---|---|---|---|---|---|---|---|
| 1 | flat | confirm_1 | 0d09b3933d43 | 0.09502 | 0.8589 | 0.111 | 2.204 | ed42f8a4f1e8 |
| 2 | released | confirm_2 | e52cd0ec8099 | 1.468 | 0.5006 | 2.93 | 1.285 | e52cd0ec8099 |

A *flat* round means the challenger did not beat the incumbent on fresh data by the required margin; *no_challenger* means no verified finalist that had not already been tested beat the incumbent on the selection split, so no slice was spent. A candidate gets one confirmation attempt.

- Evaluations: 175 in total; **14 distinct candidates** were scored on the selection split (this is the number of trials every selection score must be discounted for).
- Release gates: 2 attempted, 1 released; confirmation slices used 2 of 3.
- Audit log (host commands and requests to evaluate held-out data): 37 granted, 0 refused; vault opened 1 time(s).
- Blackboard: 160 messages; by kind {'fact': 36, 'charter': 4, 'result': 43, 'dead_end': 14, 'verdict': 56, 'digest': 2, 'gate': 2, 'conjecture': 3}; evidence by status {'unverified': 44, 'verified': 49, 'open': 3}.

Each gate is an honest test at its own level, but 2 gates were attempted: if every challenger had been worthless, the chance of at least one release would have been 0.0975. The vault test above is the single pre-registered comparison and does not carry that inflation.

## Where the champion came from

The champion is candidate `e52cd0ec8099` (code: `candidates/e52cd0ec8099/`), reported in M000108, M000113. Everything upstream of those messages on the blackboard:

| message | kind | round | group | by | status | what |
|---|---|---|---|---|---|---|
| M000003 | fact | 1 | scout | scout.1 | unverified | Dev split features: scaling, tails, common components, persistence over time and correlation between the 12 f… |
| M000005 | fact | 1 | scout | scout.1 | verified | What are the extreme values of f05 on the dev split: data errors, heavy tails or a regime, and how do they in… |
| M000006 | fact | 1 | scout | scout.1 | verified | How fast would a book built on each single feature change from day to day (feature persistence against the tu… |
| M000007 | fact | 1 | scout | scout.1 | verified | Lead/lag structure on the dev split: do features relate to past and future returns beyond the label, and do p… |
| M000013 | fact | 1 | A | A.2 | unverified | Can f05 burst days be identified from the current day's feature row alone, and how many are there on dev? |
| M000014 | result | 1 | A | A.2 | verified | Does an f05 tilt applied only on burst days, on top of an f01 rank book, add net Sharpe inside the turnover l… |
| M000016 | fact | 1 | A | A.2 | verified | Does the f05 burst-day tilt on the f01 book survive its red-team tests (thirds, best-five-days share, relativ… |
| M000017 | result | 1 | A | A.1 | verified | What does the incumbent (daily rank book on f03) score on the dev split, with turnover, break-even cost and s… |
| M000026 | result | 1 | B | B.1 | verified | What does reference score R2 (rank of z(f01)+z(f03), rebuilt daily, gross 1) earn on dev, and how does it com… |
| M000027 | result | 1 | B | B.1 | verified | Does trading only part of the way to the target each day (partial adjustment of weights, rescaled to gross 1)… |
| M000028 | result | 1 | B | B.1 | verified | Does partial adjustment of weights (trade a fraction a of the way to the target each day, gross 1) raise dev… |
| M000039 | result | 1 | B | B.1 | verified | Does partial adjustment of weights (a=0.25) on reference score R2 = z(f01)+z(f03) beat the incumbent f03 rank… |
| M000045 | fact | 1 | A | A.1 | verified | Red team for the adaptive leader rule: does it beat the incumbent on dev days 750-1499 with nothing chosen fr… |
| M000083 | gate | 1 | global | host | n/a | Round 1 release gate: did a challenger beat the incumbent on fresh slice confirm_1? |
| M000108 | result | 2 | A | A.2 | verified | Does a self-calibrating f05 burst-day tilt (detector and sign learned from past history, no fit) add net Shar… |
| M000110 | result | 2 | A | A.2 | verified | Lag control: does the burst tilt on the slow f03 base keep its gain when it uses yesterday's f05 row and flag? |
| M000111 | fact | 2 | A | A.2 | unverified | Slice power of the f05 burst tilt: how much Sharpe does it add over its base in 355-day dev windows, and what… |
| M000112 | fact | 2 | A | A.2 | verified | Does the trailing-median f05 burst detector trade on false bursts when f05 is rescaled, and does the tilt red… |
| M000113 | result | 2 | A | A.2 | verified | Does the slow f03 book (partial adjustment a=0.25) with a self-calibrating f05 burst-day tilt k=0.5, no fit,… |

How authors came to know what they cited: broadcast 2, digest 13, own 119, read 115, role 121, shown 16, unseen 9. (*read* and *shown* are logged contacts; *role* is a coordination role that reads the whole board.)

Citations by a seat or reviewer with no recorded contact (9): M000012 cites M000004, M000012 cites M000006, M000013 cites M000005, M000014 cites M000005, M000015 cites M000006, M000153 cites M000103, M000153 cites M000104, M000154 cites M000103, M000154 cites M000104. These are allowed but mean the lineage is not fully logged.

## Which lines of work paid off

| group | seats | messages | verified | refuted | credit |
|---|---|---|---|---|---|
| A | 2 | 47 | 26 | 0 | 31.24 |
| B | 2 | 40 | 19 | 0 | 21.36 |
| scout | 1 | 9 | 4 | 0 | 17.4 |

Credit charges refuted claims to their author, splits duplicated findings, and passes half of every positive share to the messages it built on. It ranks contribution; it is not a measure of truth.

Most valuable evidence:

- `M000006` (fact, group scout, verified): How fast would a book built on each single feature change from day to day (feature persistence against the turnover lim…
- `M000007` (fact, group scout, verified): Lead/lag structure on the dev split: do features relate to past and future returns beyond the label, and do past return…
- `M000108` (result, group A, verified): Does a self-calibrating f05 burst-day tilt (detector and sign learned from past history, no fit) add net Sharpe to the…
- `M000004` (fact, group scout, verified): Which of the 12 features are related to the next-day return on the dev split, how strongly, and is the relation stable…
- `M000113` (result, group A, verified): Does the slow f03 book (partial adjustment a=0.25) with a self-calibrating f05 burst-day tilt k=0.5, no fit, beat the f…
- `M000005` (fact, group scout, verified): What are the extreme values of f05 on the dev split: data errors, heavy tails or a regime, and how do they interact wit…
- `M000045` (fact, group A, verified): Red team for the adaptive leader rule: does it beat the incumbent on dev days 750-1499 with nothing chosen from those d…
- `M000003` (fact, group scout, unverified): Dev split features: scaling, tails, common components, persistence over time and correlation between the 12 features?

## What did not work

- `M000019` (group A): Does an equal-weight rank composite of f01 and f03 beat f01 alone net of costs (does f03 earn its place)? - No, at equal weight in the unsmoothed daily rank construction. Composite = rank of (rank f01 + rank f03): dev net Sharpe 3.696 (SE 0.416) against 4.293 for f01 alone; gross Sharpe 5.542 against 5.681…
- `M000020` (group A): Does adding f06 at equal weight to an f01+f03 rank composite help net of costs? - No. Equal-weight rank composite of f01, f03, f06: dev net Sharpe 2.080 (SE 0.409) against 3.696 without f06; gross 4.016 against 5.542; turnover 0.420; break-even cost 20.8 bp; thirds 1.946 / 2.901 /…
- `M000021` (group A): Does adding the trailing 5-day return at equal weight to an f01+f03 rank composite help net of costs? - No. Equal-weight rank composite of f01, f03 and trailing 5-day mean return: dev net Sharpe 3.192 (SE 0.415) against 3.696 without it; gross 5.256 against 5.542; turnover 0.455 (limit 0.5) against 0.3…
- `M000031` (group B): Does an equal-weighted top-8 / bottom-8 book beat rank-linear weights for the same forecast on dev? - No. On R1 (f03) the top/bottom-8 book has turnover 0.5265, above the 0.5 hard limit (E000022, health.ok false), with net 0.4275 vs 0.2671 and paired difference +0.1604, SE 0.2123 (t +0.76). On R2 (z(…
- `M000032` (group B): Does dividing the weights by trailing per-asset volatility (inverse-vol risk weighting) raise dev net Sharpe for a fixe… - No measurable gain. Rank-linear weights divided by the standard deviation of the last 500 rows of returns_hist (no adjustment before 60 rows), re-demeaned, gross 1. R1: net 0.2567 vs 0.2671 (E000028…
- `M000033` (group B): Does removing the book's beta to the equal-weight market (trailing betas from returns_hist) raise dev net Sharpe for a… - Fails the both-references test. Betas from the last 500 rows of returns_hist to the equal-weight market (none before 60 rows); rank-linear weights projected orthogonal to the demeaned beta vector, gr…
- `M000034` (group B): Is a looser clip (within-day z-score clipped at 3) better than a clip at 2 as a weight shape for a fixed forecast on de… - Not distinguishable from the clip at 2, and it fails the each-third test on R2. R2: net 4.1183 (E000025) vs 4.1149 for clip 2 and 3.9195 rank-linear; paired difference to rank-linear +0.1989, SE 0.10…
- `M000042` (group A): Is judging the books on labels one day staler a usable leakage control for a trailing-window weighting rule? - No, the control cannot fail and so shows nothing. The trailing-250-day rule of E000048 with its judging window shifted one further day into the past (EXTRA_LAG=1) scores 4.1097 on dev against 4.1016;…
- `M000048` (group A): Does replacing the fixed f01 sign by a trailing-250-day adaptive weighting of the 12 single-feature rank books rescue t… - No. One selection look on a_w250.py (candidate ae84f95d4166, dev 4.1016, E000048): coarse score -0.8417732501, the incumbent's own bucket, beats_incumbent_by_one_paired_se = false, valid, health ok.…
- `M000049` (group A): Does an adaptive rule that re-selects the feature and sign from trailing 120-day realised performance beat the f03 incu… - No. One selection look, candidate 18a2ed9eb9c6 (leader rule, W=120, all 12 features, both signs): coarse selection score -1.6835 (bucket step 0.8418; the incumbent's coarse score is -0.8418), beats_i…
- `M000052` (group B): Does the clip-2 z-score weight shape still gain more than two paired standard errors on both reference scores once the… - No, not on R2. Rule fixed before scoring: the shape counts only if the paired gain exceeds 2 SE on R1 and R2 and every third is positive. R2 = z(f01)+z(f03), clip-2 z target inside a=0.25: net Sharpe…
- `M000054` (group B): Does a no-trade band around current holdings beat partial adjustment (a=0.25) at the same turnover, for a fixed forecas… - No. Band rule: w = clip(w_prev, target-b, target+b), demeaned, gross 1, rank-linear target; half-width b chosen only by matching turnover locally to the a=0.25 book (b=0.019 on R2, 0.0227 on R1; 13 w…
- `M000106` (group B): Can one coarse selection look per cell of a forecast x trade-rate 2x2 decide whether a selection margin is forecast or… - No, not at this bucket size. Red-team outcome for the completed table: (a) on dev, in four 355-day windows where both the f01 relation and the cost saving are present, the bucketed trade-rate step is…
- `M000129` (group A): Does adding a prior toward the f03 forecast of the incumbent to the online EW-ridge coefficients (f03 coefficient raise… - No on the first count, partly on the second; declared before running as needing both. ewr_h080_p03.py = ewr_h080.py with the f03 coefficient increased by the L2 norm of the ridge coefficient vector e…

## Domain statistics

- Warning: The selection t-statistic is 1.50, below the hurdle of 3 that a newly mined strategy should clear.
- Warning: Deflated Sharpe ratio 0.595 is below 0.95: the selection Sharpe ratio is not distinguishable from the best of 5.5 effective trials with no skill (expected maximum 1.06 annual).
- Warning: Probability of backtest overfitting 0.27 is inconclusive: its standard deviation under pure noise is about 0.2, so only values at or below 0.1 are reassuring.
- Warning: Neither the Reality Check (p = 0.240) nor the SPA test (p = 0.352) rejects 'no trial beats zero' at 5%: the best trial's edge is within what the search alone produces.
- Warning: The vault has 355 rows; a Sharpe ratio of 1.26 annual with these tails needs 435 to be distinguished from zero at 95%. A vault this short cannot confirm the champion on its own Sharpe ratio.

| statistic | value |
|---|---|
| profile | finance |
| selection_sharpe | 0.07956 |
| selection_sharpe_annual | 1.263 |
| t_stat | 1.499 |
| passes_t3_hurdle | no |
| psr | 0.9312 |
| trials | 14 |
| effective_trials | 5.546 |
| avg_trial_correlation | 0.3905 |
| expected_max_sharpe | 0.06667 |
| expected_max_sharpe_annual | 1.058 |
| dsr | 0.5951 |
| pbo | 0.274 |
| reality_check_p | 0.2398 |
| spa_p | 0.3516 |
| bootstrap_null | no trial beats zero |
| min_track_record_length | 435.2 |
| vault_n | 355 |
| vault_long_enough | no |
| periods_per_year | 252 |

- **selection**: n 355; mean 0.0003215; sd 0.004041; sr 0.07956; sr_annual 1.263; skew -0.1502; kurt 3.482; degenerate no
- **effective_trials_detail**: n 14; n_eff 5.546; avg_corr 0.3905; method expected_max; n_varying 14; n_eff_expected_max 5.546; n_eff_avg_corr 8.923; n_eff_rank 5.03; expected_max_z 1.254; expected_max_z_se 0.01146; draws 4096
- **dsr_detail**: dsr 0.5951; sr0 0.06667; sr 0.07956; se 0.05357; n 355; skew -0.1502; kurt 3.482; n_trials 5.546; var_trials 0.002825; expected_max_z 1.254; psr_zero 0.9312; n_trials_raw 14; var_trials_sample 0.002585; var_trials_null 0.002825; avg_corr 0.3905; n_eff_method expected_max; effective_trials (n 14, n_eff 5.546, avg_corr 0.3905, method expected_max, n_varying 14, n_eff_expected_max 5.546, n_eff_avg_corr 8.923, n_eff_ran…
- **pbo_detail**: pbo 0.274; pbo_strict 0.274; n_combinations 12870; exhaustive yes; logit_median 1.872; logits_quantiles (q05 -1.386, q25 -0.1335, q50 1.872, q75 2.639, q95 2.639); degradation_slope -0.5552; degradation_intercept 0.08171; prob_oos_loss 0.3242; n_trials 14; n_blocks 16; rows_per_block 22; rows_used 352; metric sharpe; tie_convention pbo counts logit <= 0; IS ties take the first trial; OOS ties take the average rank
- **reality_check_detail**: p_value 0.2398; statistic 0.006058; best 13; best_mean 0.0003215; n 355; n_models 14; dropped_constant 0; block 8; B 1000; method white_reality_check_stationary_bootstrap
- **spa_detail**: p_value 0.3516; p_lower 0.2607; p_consistent 0.3516; p_upper 0.3866; statistic 1.466; best 13; best_t 1.466; n_recentred 13; n 355; n_models 14; dropped_constant 0; block 8; B 1000; studentize resample; method hansen_spa_stationary_bootstrap
- **vault**: n 355; mean 0.0004701; sd 0.00371; sr 0.1267; sr_annual 2.011; skew 0.228; kurt 3.584; degenerate no; psr 0.9919

The best of 14 selection scores is optimistic by about 1.703 standard errors even when nothing real was found, which is why this report quotes the vault, not the selection split.

## Files

- Champion code: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-1/candidates/e52cd0ec8099/`
- Certificate (machine-readable): `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-1/reports/certificate.json`
- Shared context of the last round: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-1/context/`
- Blackboard: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-1/blackboard/msgs/`, ledger: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-1/ledger/evals/`, gates: `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-1/ledger/gates/`
