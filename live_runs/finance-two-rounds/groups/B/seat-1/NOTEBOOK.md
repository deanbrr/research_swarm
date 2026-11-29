# B.1 notebook

## Round 1, stage r1e1 (blind draft) - how much to trade each day

Read: constitution, tools, role card, PROBLEM, CANDIDATE, charter-r1, incumbent, M000003/6/7.

### Plan (fixed before any evaluation)
References: R1 = rank(f03); R2 = rank(z(f01)+z(f03)); both rank-minus-mean-rank, gross 1.
- X1 references on dev: ref_R1.py, ref_R2.py. Record net, gross, turnover, break-even.
- X2 partial adjustment w = norm1((1-a)*w_prev + a*target), grid a in {1, 0.5, 0.25, 0.1} FIXED in advance,
  both refs. Pure function of history: recursion replayed over the last K=150 days (start = target).
  Hypothesis: net Sharpe rises for a<1 on both; f03 (faster decay) has optimum at larger a than R2.
  Would change my mind: gross Sharpe falls faster than the cost saved (0x loss > 1x gain).
- X3 alternative at equal turnover: EMA of the within-day score before ranking, EMA constant chosen by
  LOCAL turnover matching only (not by Sharpe); compare daily series with best a.
- X4 red team: 0x vs 1x, thirds, gross exposure/active fraction, stateless first call with long history.
Selection: at most one finalist (R2 version), one look.

Local backtests (sim.py) are thinking aids only, never reported as scores.

### Status checkpoint (second agent in this seat, same stage r1e1)
The first agent was cut off after posting M000026 (references), M000027 (PA on R1), M000028 (PA on R2).
All evaluations were already done; numbers below are copied from summary_all.txt / paired.txt / evals/*.json.
- Dev evals used: 11 (E000021 and E000041 are the same R1 reference twice; E000027 R2 ref; PA grid
  E000029/33/36 on R1, E000031/35/37 on R2; EMA-of-score alternative E000043 R1, E000044 R2).
- Selection looks used: 1 (E000047, pa_R2_a0p25.py, cand 0d09b3933d43): coarse 0.8417732501,
  beats_incumbent_by_one_paired_se = true. NO further selection looks are to be taken this stage.
- X2 outcome: a=0.25 best of the pre-fixed grid on both refs. R1 0.2671 -> 1.5891 (paired diff 1.3220,
  block-bootstrap se 0.1982). R2 3.9195 -> 4.9519 (diff 1.0324, se 0.1660). Both > 2 paired se.
- X3 outcome: EMA of z-score before ranking, a=0.2 chosen by local turnover matching (ema_turnover.txt):
  R1 1.4883 at turnover 0.15680 (PA 0.15675); R2 4.8083 at 0.13739 (PA 0.13703). PA minus EMA:
  R1 +0.1009 (se 0.0602), R2 +0.1436 (se 0.0594). Mechanisms near-equivalent (corr 0.99); PA slightly ahead.
- X4 red team: (a) 0x: R1 PA 2.308 vs ref 2.241 (no loss); R2 PA 5.575 vs 5.629 (loss 0.054 vs gain 1.032
  at 1x) -> for R2 it is a pure cost effect. (b) gain on every third for both refs (paired.txt).
  (c) gross exposure 1.0, active 1.0 for all. (d) firstcall.txt: stateless call at t=1499 gives gross 1,
  differs from full recursion by 2e-07.
- Remaining to post: EMA alternative, paired/red-team fact, first-call fact, selection result.

### Stage r1e1 closed
Posted: M000026 (refs), M000027 (PA R1), M000028 (PA R2), M000036 (EMA alternative at equal turnover),
M000037 (paired test + thirds + cost-effect reading), M000038 (stateless first call), M000039 (selection look E000047).
Verdict: viable. Finalist pa_R2_a0p25.py (cand 0d09b3933d43). 11 dev evals, 1 selection look.
Not done: evaluator-side 0.5x cost check (evaluator reports 0/1/2/3x only; sim_halfcost.txt is a local aid, not a score);
no-trade band not tried (EMA of score was the one alternative); R2 daily rebuild not taken to selection, so selection
does not isolate the trade-rate effect from the forecast change.
Next: stage 2 - read B.2 shape/risk results, test whether PA a=0.25 composes with them; a no-trade band at turnover ~0.14;
check a between 0.25 and 0.5 only if justified ex ante (grid choice is in-sample).

## Round 1, stage r1e2 (exchange and build) - third agent in this seat

Read from group B (3 of 12 reads): M000030 (B.2: clip-2 z-score weights, no smoothing, gain +0.1955 se 0.0820 on R2,
+0.1864 se 0.0807 on R1, gross Sharpe rises too), M000034 (clip 3 not distinguishable, fails thirds on R2),
M000035 (B.2 selection look for daily-rebuild clip-2 R2: coarse 0.0, beats bit FALSE; my smoothed rank R2 E000047 was TRUE).
Headers only: top/bottom-8, inverse vol, beta removal are B.2 dead ends -> nothing to compose with there.

### Plan (fixed before any evaluation; about 4 dev evals)
- X5 (2 evals) composition: PA a=0.25 (unchanged, NOT re-tuned) on the clip-2 z target instead of rank target,
  R1 and R2. Files s2_pa_z2_R1.py / s2_pa_z2_R2.py. Hypothesis: shape gain (+0.19) survives smoothing, i.e.
  paired diff vs pa_R?_a0p25 (E000033 / E000035) > 2 se on both refs and positive in each third.
  Would change my mind: diff < 2 se on either ref or negative third -> dead end (smoothing already averages
  the target so the shape adds nothing / only concentration).
- X6 (2 evals) no-trade band as third mechanism at equal turnover: w = clip(w_prev, tgt-b, tgt+b), demean, gross 1;
  b chosen ONLY by local turnover matching to PA a=0.25 (0.15675 R1, 0.13703 R2), never by Sharpe. Module state
  with a replay of the last 250 days when state is missing (held-out first call). Compare paired with PA.
  Hypothesis: band is no better than PA at equal turnover (as EMA was not).
- Selection: charter rule 4 says one finalist per seat, once; that look was spent in r1e1 (E000047). A further look
  only if X5 clears 2 paired se on both refs and every third; otherwise none.

### Stage r1e2 outcomes (numbers from summary_s2.txt / paired2.txt / firstcall2.txt)
- 4 dev evals: E000061 (PA a=0.25 on clip-2 z, R1) 1.7319; E000062 (same, R2) 5.0642; E000063 (band b=0.0227, R1) 1.5896;
  E000064 (band b=0.019, R2) 4.8692. Band widths picked from bandscan.txt by turnover only (local replay, not scores).
- X5 composition vs smoothed rank book: R1 +0.1427 (se 0.0527), R2 +0.1124 (se 0.0589, t 1.9) -> fails the pre-written
  2-se-on-both criterion on R2; positive in every third. Less than additive with B.2's unsmoothed +0.19. Posted M000053.
- X6 band vs PA at equal turnover: R1 +0.0005 (se 0.1147), R2 -0.0827 (se 0.1065) -> no better. Posted M000054 (dead end).
- Cold first call (firstcall2.txt): all four give gross 1; band differs from daily-call book by < 1e-15.
- Selection looks this stage: 0. The seat's finalist remains pa_R2_a0p25.py (E000047, taken in r1e1).
- Next: the open question is selection-side attribution (B.2's unsmoothed clip-2 R2 was FALSE on the bit, M000035; smoothed
  rank R2 was TRUE). If a look is granted next round: smoothed clip-2 R2 (s2_pa_z2_R2.py) only if a fresh-data reason exists;
  otherwise test a at a different cost rate (0.5x) since the R2 gain is a pure cost effect.

## Round 2, stage r2e1 (blind draft) - fourth agent in this seat: the two missing cells of forecast x trade rate

Charter-r2 (group B): no new forecast, no new construction. Complete the selection 2x2 (f01, R2) x (daily, a=0.25).
Known cells: f01 daily -0.8418 beats=false (M000025, group A's E000045); R2 a=0.25 +0.8418 beats=true (M000039, E000047).
Incumbent bucket -0.8418. Confirm_1 for R2 a=0.25: paired gain 0.095, SE 0.859 (M000083).
Note: the 0.0 cell of M000035 is the CLIPPED R2 daily book, not the plain rank book; the 2x2 uses the plain rank book.

### Plan (fixed before any evaluation)
- D1 dev: pa_F01_a0p25.py (new; only the score differs from pa_R2_a0p25.py: REF="F01" -> f[:, :, 1]).
- D2 dev: pa_R2_a1p0.py (re-evaluation of E000027, as the brief asks: dev before selection).
- D3 dev: pa_F01_a1p0.py (own copy of the f01 daily rank book, to have the daily series in this seat; group A's
  candidate 1504cd413fee is the one that was on selection).
- R2 a=0.25 dev series: E000035 (already mine).
- firstcall.py on pa_F01_a0p25.py before any eval.
- paired differences along each axis from the evaluator series (paired_r2.py), full dev and the four 355-day windows
  starting 80, 435, 790, 1145, bucketed at 0.8417732501 (red-team a) - BEFORE the selection looks.
- conjecture message with the reading of every outcome BEFORE the looks; then exactly two looks:
  X = pa_F01_a0p25.py, Y = pa_R2_a1p0.py. No variant after either look.

### Dev done (numbers from summary_r2.txt / paired_r2.txt / firstcall_r2.txt), 3 dev evals
- E000102 pa_F01_a0p25 net 4.8804 gross 5.3928 turnover 0.11224; E000103 pa_R2_a1p0 3.9195 (same as E000027);
  E000104 pa_F01_a1p0 4.2932 (same figures as group A f01 book). Cold call gross 1, diff 5.99e-08.
- Dev paired: trade-rate f01 +0.5872 (se 0.1746), R2 +1.0324 (se 0.1660); forecast daily -0.3737 (se 0.3341),
  a=0.25 +0.0715 (se 0.3215).
- Red-team (a) BEFORE the looks: in 355-day dev windows the trade-rate step is 1 bucket (f01 1/1/1/0, R2 1/1/2/1),
  cells move up to 3 buckets between windows, forecast step shows -2 in window 1145. A dev-sized trade-rate effect is
  below the table's resolution.
- Posted: M000089 (f01 a=0.25 dev), M000090 (dev 2x2 paired), M000091 (window red-team), M000092 (pre-registered reading).
- Pre-registered readings (M000092): (1) trade rate: X>=+0.8418 and Y<=-0.8418; (2) forecast: Y>=+0.8418 and X<=-0.8418;
  (3) X=Y=0 undecided; (4) both >=+0.8418 undecided; (5) both <=-0.8418 undecided, margin carried by one cell;
  (6) anything else undecided. X = pa_F01_a0p25.py, Y = pa_R2_a1p0.py.
- NEXT: the two selection looks, once each, then result x2 + 2x2 fact. NO variant afterwards.

### Stage r2e1 closed (numbers from sel_table.txt)
- Selection looks (2 of 2, once each): E000119 pa_F01_a0p25 coarse 0.0, beats false; E000120 pa_R2_a1p0 coarse 0.0, beats false.
- Full 2x2 coarse: f01 daily -0.8418 (false, M000025) | f01 a=0.25 0.0 (false) | R2 daily 0.0 (false) | R2 a=0.25 +0.8418 (true).
  Every step is +1 bucket -> pre-registered outcome (3): UNDECIDED on both axes. Neither ordering clean (red-team b).
- Posted: M000103 (look X), M000104 (look Y), M000105 (2x2 fact), M000106 (dead end: method cannot attribute at bucket resolution).
- Verdict: empty as a candidate line (no challenger; no cell two buckets above incumbent with beats true besides the round-1 one).
- 3 dev evals (E000102, E000103, E000104), 2 selection looks. NO further looks, no variants (charter stop rule).
- Not done: nothing skipped. The f01 daily selection cell is group A's look, not re-taken.
- Next (stage 2): read B.2's cost-floor looks (f03 a=0.25, null a=0.25) and set them beside this table; attribution needs a
  finer instrument than one bucketed look per cell (e.g. a paired statistic between cells on the held-out slice, which
  only the host can supply).

## Round 2, stage r2e2 (exchange and build) - fifth agent in this seat

Read from group B (4 of 12 reads): M000099 (B.2: f03 a=0.25 selection 0.8418, beats true), M000100 (f00 a=0.25 selection
-0.8418, beats false), M000101 (cost floor arithmetic), M000087 (dev paired figures, 355-day paired se 0.43 / 1.21).
Selection looks this stage: NONE (charter stop rule: the seat's two looks were taken in r2e1; no look is followed by a variant).

### Plan (fixed before any computation)
- S1 (1 dev eval): pa_F00_a0p25.py = pa_R1_a0p25.py with only the column changed (f03 -> f00): replicate B.2's null slow book
  (M000086: net -0.1154, turnover 0.0741) and obtain its dev series in this seat.
- S2 (no eval): the pooled selection table of both seats, 7 cells: f03 daily (incumbent), f03 a=0.25, f00 a=0.25, f01 daily,
  f01 a=0.25, R2 daily, R2 a=0.25. Compare each pairwise bucket gap on selection with the same gap in the four 355-day
  dev windows (pooled_r2.py -> pooled_r2.txt). Reading rule fixed now: a selection gap is "outside the dev range" only if
  it differs by 2 or more buckets from EVERY dev-window bucket gap of the same pair; otherwise "not separated from dev".
  Hypothesis: the f01-containing cells sit >= 2 buckets lower relative to f03 a=0.25 than in any dev window (f01's dev edge
  did not carry), while the trade-rate gaps are inside the dev range.
  Would change my mind: f01 cells' gaps inside the dev range -> the table says nothing about the forecast either.
- S3 red team: same statistic for pairs with NO f01 (f03 slow vs incumbent, f00 slow vs incumbent/f03 slow) as control;
  and the incumbent's own bucket moves across dev windows (bucket_range 2), so gaps measured against one cell carry that error.

### Stage r2e2 closed (numbers from evals_r2e2/pa_F00_a0p25.json, pooled_r2.txt, tail_r2.txt)
- 1 dev eval: E000122 pa_F00_a0p25 net -0.1154, turnover 0.0741, behaviour twin of B.2 E000099 at correlation 1.0 (replicated). 0 selection looks.
- Pooled 7-cell table against dev windows: 12 of 12 pairs with f01 on exactly one side are OUTSIDE the dev range (2 to 4 buckets,
  f01 side lower); 0 of 9 control pairs. Trade-rate steps and f03-slow minus null-slow are inside the dev range.
  f03 a=0.25 and R2 a=0.25 share a bucket on selection (dev windows: -4/-4/-4/-3).
- Red team: no fade of f01 inside dev (last 250-day block 4.368; lowest sliding 355-day window 3.052); f03 books do weaken in
  the last dev block. The 12 pairs are one statement resting on 7 looks, not 12 tests. Cannot tell "stopped predicting" from
  "never available out of sample".
- Posted: M000114 (replication result), M000115 (pooled table fact), M000116 (red-team fact).
- Reads used: 4 of 12. No finalist, no challenger nominated by this seat (f03 a=0.25 is B.2's look, M000099, described there as cost drag).
- Next: the host-side paired statistic f03 a=0.25 minus R2 a=0.25 on a fresh slice would test the pooled reading directly;
  for a release the f03 a=0.25 book needs about 0.71 paired gain (M000087/M000101) against 1.4 for R2 a=0.25.
