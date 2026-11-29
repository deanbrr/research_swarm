# A.1 notebook, round 1 stage r1e1

Plan (all choices fixed BEFORE any eval; construction = incumbent's: rank minus mean rank, gross 1, daily):
- c0_incumbent.py : f03 rank book (copy of ed42f8a4f1e8) -> reference.
- c1_f01.py       : f01 rank book. Hypothesis: beats incumbent (scout IC 0.058 vs 0.025, turnover 0.30).
- c2_f01_f03.py   : rank of (rank f01 + rank f03), equal weight. Hypothesis: f03 adds over f01; changes my mind if paired gain vs c1 < 2 SE.
- c3_add_f06.py   : c2 + rank f06 (equal weight of three). Expect dead end (f06 ~ f03).
- c4_add_tr5.py   : c2 + rank of trailing 5-day mean return. Keep only if paired gain > 2 SE.
- c5_tr21.py      : trailing 21-day return alone (red-team: is f01 a restatement of momentum?).
Red team: signs from days 0-749 only (sign.py), then compare candidate vs incumbent on days 750-1499 from the daily series.

## Outcomes (stage r1e1, closed)
Dev evals (6, all pre-specified): net Sharpe / turnover
- E000004 incumbent f03      0.267 / 0.423   (M000017)
- E000005 f01 alone          4.293 / 0.302   (M000018)  best on dev
- E000008 f01+f03 equal      3.696 / 0.399   (M000019 dead end: paired vs f01 -1.30 bp/day, t -1.88)
- E000010 +f06               2.080 / 0.420   (M000020 dead end, t -7.86)
- E000013 +trailing 5d       3.192 / 0.455   (M000021 dead end, t -1.76)
- E000017 trailing 21d alone -0.329 / 0.275  (M000022: f01 is not a restatement of 21d momentum)
Red team (M000023, paired.py -> paired.txt): signs from days 0-749 pick the same rule; days 750-1499 f01 minus incumbent +8.78 bp/day, t +5.10. Passed on dev.
Selection (1 look, E000045, M000025): f01 alone coarse -0.8417732501, beats_incumbent_by_one_paired_se = FALSE.
=> The dev edge of f01 does not carry to days 1505-1859. Split-half inside dev did not detect this. Do NOT tune on this reply.

## Next (for whoever holds this seat)
- The question is now non-stationarity: does the f01 (and f03) relation to the label decay/flip after dev? A candidate can adapt since positions() gets the full history on held-out splits: e.g. choose feature/sign from a trailing window of realised IC (past days only). Test on dev that an adaptive rule recovers the static rule there, then spend one look.
- Not tested: unequal weights, smoothing (group B).
- Pitfall: bash heredocs break on apostrophes in this environment; write JSON with the Write tool. Evals take ~15-45 s each.

# Stage r1e2 (exchange and build)
Read: M000024 (A.2: f01 + f05 burst tilt, dev 4.89, selection coarse 0.0, not beating incumbent), M000016 (burst red-team passed on dev).
Combined evidence: two f01-based books with dev Sharpe > 4 both fail on selection (-0.84 and 0.0 buckets). f01 at dev strength would be a >5 SE miss, so the f01 relation changed after dev.
Plan (fixed before any eval this stage):
- explore.py (local, dev only, thinking not evidence): per-feature signed rank books, own net return series (gross minus 10bp x own turnover). Adaptive rule = weight signed single-feature books by trailing net performance over a past-only window W.
- Stress test on dev (local): move the predictive feature at day 750 (swap f01 column with a dead one) and measure how fast the rule recovers; choose W and the weighting from this + unmodified dev, NOT from selection.
- Eval 1: adaptive rule on dev. Hypothesis: reproduces most of static f01 (4.29), turnover < 0.5. Changes my mind: dev net < f01 minus 2 paired SE with no recovery benefit in the stress test.
- Eval 2 (optional): adaptive base + A.2 burst tilt.
- Then at most one selection look.

## r1e2 continued (second agent in this stage; explore.py/explore.txt were already done, no evals yet)
Also read header M000035 (B: clipped-z on z(f01)+z(f03), dev 4.11, selection coarse 0.0, not beating). Three f01-based books now fail selection.
Local stress test (explore.txt, own simulation, not evidence of score): leader rule W=120 gives dev 3.80 (static f01 4.29), recovers to 3.40 on days 750-1499 when the signal is moved to another column or sign-flipped; W=250 keeps 4.14 on dev but loses the first 150-day block after a change (-2.2); W=60 is noisy (2.44).
DECISION fixed before any eval: c6_adaptive.py = "leader" rule, W=120, minhist 40, fallback f03 book. Each day: for every feature, signed rank book; trailing-120-day mean gross return minus 10bp x own turnover, divided by its standard error; hold the signed single-feature book with the highest value. No dev-fitted constants besides W (chosen from the stress test).
- Eval 1: c6 on dev. Expect about 3.8, turnover about 0.32.
- Eval 2: sensitivity W=250 (c7) so the dev cost of adaptivity is on the ledger.
- One selection look on c6 only (W=120), whatever c7 says.

## r1e2 outcomes (closed)
- E000052 c6_adaptive.py (leader, W=120): dev 3.796, turnover 0.320, thirds 3.746/3.128/4.499; vs incumbent t +6.34, vs static f01 t -3.15. M000046.
- E000053 c7_adaptive250.py (W=250): dev 4.137, turnover 0.306; vs f01 t -1.68. M000044.
- Red team + stress test (paired2.txt, explore.txt): days 750-1499 vs incumbent t +4.61. M000045.
- Selection look E000056 on c6: coarse -1.6835, beats_incumbent FALSE (worse bucket than incumbent's -0.8418). Dead end posted (see msgs/m12.json). Second look of the stage NOT used.
- The reply said run_best_before = 0.8417732501: some other seat has reached the +0.84 bucket on selection. Find it on the blackboard before doing anything else in this seat.
## Next
- Do not try more windows/variants of the leader rule against selection: that would be tuning on the reply.
- Four f01-based or f01-following books fail on selection. Open question for the director: is there anything on days 1505+ that a dev-chosen feature rule can use? Look at what the seat with coarse +0.84 did (probably group B/C construction or a different signal) and build from that.
- Untested here: adaptive rule over composites; learning the IC with exponential decay; anything using fit().

# Round 2, stage r2e1 (blind draft): EW-ridge online combination + partial adjustment
Brief: charter-r2.md (group A), brief A.1. Read M000083, M000049, M000047, M000048, M000045, M000028, M000040.
PLAN, all fixed BEFORE any eval or simulation:
- Rule (ewr_hXXX.py, no fit, nothing chosen from dev): each completed day s gives (X_s, y_s): X = within-day
  rank of each of the 12 features scaled to mean 0 / sd 1; y = next-day return minus its cross-sectional mean.
  Sxx <- lam*Sxx + X'X, Sxy <- lam*Sxy + X'y, lam = 2^(-1/H). beta = (Sxx + ridge*I)^-1 Sxy.
  Forecast today = X_t beta; target = rank book of forecast (gross 1); w <- 0.75 w + 0.25 target, demean, gross 1.
  Day 0 (no pair yet): target = f03 rank book (the incumbent given by the problem, not a dev choice).
  State is rebuilt from day 0 by a catch-up loop, so a cold call equals the incremental run.
- Ridge rule (stated, one value per H): ridge = N*H = pseudo-observations of one half-life (steady-state
  diag(Sxx) = N*H/ln2, so an orthogonal coefficient is shrunk by 0.59). Note: with near-orthogonal features a
  uniform ridge only rescales beta and the rank book is scale-free, so it matters mainly early and for f03-f06.
- Grid: H in {40, 80, 160}; a = 0.25 (M000028). 3 dev evals + nothing else planned. Finalist pre-declared: H=80
  unless the red team fails for it.
- Red team (own simulation sim.py running the candidate file itself; labelled simulation):
  (a) NO SIGNAL: from day 750 permute each day's returns across assets (default_rng(0); also seeds 1-4).
      PASS iff mean daily net (rule - incumbent) on days 750-1499 >= 0 for seed 0 and on average over seeds.
  (b) CHANGE: swap f01<->f07 from day 750; separately flip sign of f01 from day 750. 150-day block Sharpes.
      PASS iff block 2 (days 900-1049) > 0 in both.
  (c) SLICE POWER: evaluator series, Sharpe(rule) - Sharpe(incumbent) in windows starting 80/435/790/1145 (355 d).
      Report min; under 1.4 = cannot be expected to pass a gate.
  (a) or (b) failing = dead end, no selection look.

## r2e1 outcomes so far
- sim.py -> sim.txt (own simulation, reproduces evaluator on unmodified dev); paired_r2.py -> paired_r2.txt.
- Dev evals (3, the whole grid): E000105 H=40 4.3251 / E000106 H=80 4.6270 / E000107 H=160 4.8293; turnover 0.170-0.178. M000094, M000093, M000095.
- Red team: (a) no signal: rule minus incumbent positive in all 5 seeds (mean about +2.3 bp/day = cost saving; rule itself net negative). PASS. M000096.
  (b) swap/flip: second 150-day block positive for all H (H=80: +2.66 / +2.37; first block +0.27 / -0.99). PASS. M000097.
  (c) slice power: smallest 355-day paired Sharpe gain H=80 +3.179 (>1.4). M000098.
- Finalist as pre-declared: ewr_h080.py (H=80). ONE selection look now; nothing changes after it.

## r2e1 closed
- Selection look E000121 on ewr_h080.py: coarse 0.8417732501 (two buckets above incumbent), beats_incumbent_by_one_paired_se = FALSE.
  run_best_before 0.8417732501 (ties R2 a=0.25, M000039, which then measured +0.095 SE 0.859 on confirm_1, M000083). Posted as the last message of the stage.
- Charter success needs BOTH the bucket and the bit: not met. Stop rule (0.0 or below) not triggered. Verdict: partial.
- Used: 3 dev evals, 1 selection look. Nothing changed after the look. Do NOT take H=40/H=160 or any variant to selection.
## Next (for whoever holds this seat)
- The look cannot separate forecast from trade rate: every a=0.25 book so far sits in the 0.84 bucket, every daily-rebuilt one at 0.0 or below.
  Deciding experiment (dev/simulation only, or one look by another seat): f03 a=0.25 (incumbent forecast, slow book) on selection.
- No-signal simulation says the rule's gain over the incumbent is then only the cost saving (~2.3 bp/day); a gate needs ~1.4 paired Sharpe.
- Untested: per-feature shrinkage/thresholding (11 noise coefficients dilute the forecast), conviction-scaled gross (limited by active_fraction 0.8).
- Files: ewr_h040/080/160.py, sim.py/sim.txt, paired_r2.py/paired_r2.txt, msgs/r2_m1..7.json.

# Round 2, stage r2e2 (exchange and build)
Read (5 of 12): M000113 (A.2: f03 a=0.25 + self-calibrating f05 burst tilt k=0.5, dev 2.1374, selection coarse 1.6835, beats = TRUE: run best),
M000108 (its dev grid; tilt adds 0.548 Sharpe on f03 base), M000109 (tilt on R2 base: +0.463), M000111 (tilt < 1.0 Sharpe in every 355-d window),
M000112 (detector scale-robust; sign rule = fixed positive sign in practice).
Combined evidence: on selection, f03-slow+tilt (dev 2.14) = 1.68 bucket, my EW-ridge slow (dev 4.63) = 0.84, R2 slow (dev 4.95) = 0.84.
Dev rank order is the reverse of selection order. No candidate isolates base from tilt on selection.
SELECTION: my one look of the round (charter group rule 3) was spent in r2e1 (E000121). NO selection look this stage, whatever dev says.
PLAN (fixed before any eval or simulation this stage):
- E1 ewr_h080_k050.py: my EW-ridge H=80 a=0.25 base + A.2's tilt (REL 4, WINDOW 250, MINBURST 10, K=0.5, all-history sign), one size only.
  Hypothesis: adds 0.4-0.6 Sharpe over E000106 (4.6270) as on the other two bases. Changes my mind: paired gain t < 2.
- E2 r1_k050_own.py: my own re-implementation of A.2's f03 a=0.25 + tilt (stateful catch-up instead of 49-day replay). Replication:
  should be about 2.1374 (replay vs full path differ by 0.75^49 only).
- S3 (simulation sim2_r2e2.py, labelled simulation): from day 750 permute f01 across assets within each day (f01 dead, others intact).
  Compare on days 750-1499 and 150-day blocks: ewr_h080, f03 a=0.25 base, R2 a=0.25. Question: if f01 dies after dev, how long does
  the ridge stay behind the plain f03 slow book, and does R2 stay behind for good?
- S4: red-team (a) no-signal seeds 0-4 and (b) swap/flip for the combined candidate, same criteria as r2e1; (c) slice power from evaluator series.

## r2e2 outcomes so far
- Also read M000099/100/103/104 (group B selection factorial): f03 slow 0.8418 beats TRUE; f00 slow -0.8418; f01 slow 0.0; R2 daily 0.0.
  So on selection f01 adds nothing visible; f03 traded slowly carries the 0.84 bucket; A.2's tilt on it is the only 1.68.
- E000129 ewr_h080_k050.py dev 5.0359 (turnover 0.230, thirds 5.187/4.598/5.311). Behaviour twin (corr 1.0) of A.2's E000127 (run in parallel, not posted yet): independent replication.
- E000130 r1_k050_own.py dev 2.1373488 = replication of A.2's E000110 (2.1373512), twin corr 1.0.
- sim_r2e2.py -> sim_r2e2.txt (simulation): F01 DEAD from day 750 (f01 permuted within day): ewr080 Sharpe +0.27 against f03 slow +1.53 on days 750-1499,
  -2.5 to -2.7 bp/day, t about -2.1 to -2.2 in 3 seeds, behind in the first FOUR 150-day blocks (not one half-life): 11 noise coefficients dilute the weak f03.
  R2 slow also behind f03 slow (-0.5 to -2.1 bp/day). No-signal: tilt costs about 0.6 bp/day (1.70 vs 2.28 over incumbent). Swap/flip block 2 positive for ewr080_k050 (+3.44/+3.11).
- NEW EXPERIMENT declared before running (E3, last one): ewr_h080_p03.py = same ridge, forecast coefficients beta + ||beta||_2 * e_f03
  (prior: the incumbent's feature counts as much as everything learned; no number from dev). No tilt. Hypothesis: dev >= 4.6 and the F01-DEAD gap to
  f03 slow at least halves. Changes my mind: F01-DEAD still t < -2 against f03 slow. No selection look either way (none left under the charter).

## r2e2 closed
- E000131 ewr_h080_p03.py: dev 3.8576 (bar was 4.6: FAILED), -0.769 Sharpe against E000106 (t -2.68). F01-DEAD simulation (sim_p03.txt):
  deficit to f03 slow cut from about -2.6 to about -0.7 bp/day (t -1.3 to -1.5), still behind in the first four blocks. Dead end M000129.
- paired_r2e2.txt: tilt on ridge base +0.409 Sharpe (t +5.03), windows +0.174/+0.594/+0.403/+0.556; combined minus incumbent min window +3.582.
- Posted: M000125 (E000129 combination, replicates E000127 of A.2), M000126 (E000130 replication of E000110), M000127 (F01-DEAD fact),
  M000128 (red team of tilted books), M000129 (prior dead end).
- Used: 3 dev evals, 0 selection looks (the one look of the round was spent in r2e1). Reads 9 of 12.
- Verdict: partial. The EW-ridge line has no finished candidate: its look gave 0.8418 with beats false, and the F01-DEAD simulation shows it
  earns about a fifth of the f03 slow book when only the weak relations remain. Group best line is A.2: f03 slow + tilt (selection 1.6835, beats true).
## Next (for whoever holds this seat)
- Do not take ewr_h080_k050.py to selection as a "better dev" version of the candidate of A.2: dev order of bases is the reverse of the selection order.
- Open: is the tilt worth a bucket on held-out data? f03 slow alone 0.8418 (M000099) against f03 slow + tilt 1.6835 (M000113): one bucket, not separated.
  Dev says the tilt adds under 1.0 Sharpe per 355-day window (M000111), so a gate pass needs the base to carry about 1.4 by cost saving alone (M000087).
- Untested: online rule that selects few features (threshold on coefficient t-value) so that it collapses to f03 slow when f01 is dead; test in the
  F01-DEAD world (sim_r2e2.py section 1) before any eval.
- Pitfall: unbalanced apostrophes in bash heredocs break the shell here; write message JSON with the Write tool.
