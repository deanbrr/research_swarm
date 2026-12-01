# NOTEBOOK - seat A.2 (group A, cross-section axis)

## Round 1, stage r1e1 (blind draft) - started

Charter: groups/A/charter-r1.md. Brief: the shape of the book on f01 (rank / z-score / vol scaling)
and whether f03 earns a place next to f01 with a weight learned inside positions() from history.
No smoothing in time (that is A.1's axis). Scope: f01 and f03 only.

### Plan (written before any computation)

E1. Control: incumbent's file with f01 in place of f03, nothing else.
    Hypothesis: f01 rank book beats the incumbent net of cost (IC 0.058 vs 0.025, slower ordering).
    Would change my mind: net Sharpe not above the incumbent's, or gone at 2x cost.
E2. Shape, no smoothing: (i) weights ~ within-day z-score of f01; (ii) z / trailing vol
    (forecast ~ z*vol, variance ~ vol^2). Volatility from returns_hist only.
    Hypothesis: shape is worth little (decile means are monotone and near linear); 1/vol may add
    because the effect scales with volatility while risk scales with vol^2.
    Would change my mind: paired gain vs control > 1 se by sharpe_diff_test at 1x AND 2x cost,
    with turnover not higher.
E3. Two signals: z(f01) and z(f03), weights from pooled regression of past returns on
    [z(f01), z(f03)] computed inside positions(): expanding window, and ~250-day memory.
    Hypothesis: f03 adds a little gross but its ordering is faster (L1 0.42 vs 0.30), so turnover
    rises and the net gain is under one paired se.
    Would change my mind: beats f01 alone in >= 2 of 3 thirds and paired gain > 1 se.
E4. Red-team: (a) 1x and 2x cost with turnover; (b) learned weight chasing noise;
    (c) leakage: assert the pairing in code, and score one variant with features lagged one more day.

Budget: about 4 dev evaluations for confirmation; scan in a private replica (not evidence).
Selection: at most one look, only after red-team.

### Log
(entries appended below as work proceeds)

#### Log 1 - orientation done, private scans run (replica = a way to think, NOT evidence)

Files: replica.py (scoring arithmetic of PROBLEM.md + a day-by-day harness for candidate files),
scan_shape.py -> out/scan_shape.txt, scan_two_signal.py -> out/scan_two_signal.txt.
No earlier evaluations in this seat (ledger evals: 0). Read M000004, M000002, M000007, M000008 (4 of 12 reads).

Replica impressions (to be confirmed or contradicted by the evaluator; never to be posted as scores):
- f01 within-day cross-section is close to normal (kurtosis 2.85), corr(z, rank) 0.97. So rank vs z is a
  small change by construction.
- rank(f01) -> z(f01): small gain, growing with the cost rate; turnover per unit of gross slightly higher
  (0.316 vs 0.302) but the z book carries more risk per unit of gross, so cost per unit of risk is lower.
- z -> z/vol: smaller still, shrinking with the cost rate (1/vol moves gross to quiet names: less risk per
  unit of gross, so cost per unit of risk goes up). Theory: gross gain is second order in the dispersion
  of vol (cv^2 about 0.03 -> 1.5%), the cost penalty is first order.
- f03 beside f01, weight learned by pooled OLS: gain over z(f01) alone in the replica about 1.2-1.7 rough
  paired se, positive in third 1 (small), third 2 (large), NEGATIVE in third 3. Learned a(t)=b3/b1:
  expanding 0.31..0.56 (0.42 at t=1499); 250-day memory 0.02..0.93 (0.08 at t=1499).
- A fixed small weight a=0.25 looks better than the learned one in the replica, but 0.25 would be a number
  picked after looking at dev: not a candidate.

Decision rules fixed now, before any evaluator run:
- shape: adopt a change only if its paired gain (sharpe_diff_test on the evaluator's series) is >= 1 se at
  the stated cost and not negative at 2x (2x from the diagnostics).
- f03: keep it only if the learned-weight book beats f01 alone in >= 2 of 3 thirds AND paired gain >= 1 se
  (brief, red-team b). Finalist = simplest book that holds in all three thirds.
- warm-up of the learned rule: f01 alone until 250 days of history (one memory length); stated in results.

#### Log 2 - evaluator results on dev (these ARE evidence; replies saved in evals/*.json)

Candidate files in cands/. All linted clean. Private harness (check_candidates.py -> out/check_candidates.txt):
each file reproduces the vectorised scan to 1e-16, cold out-of-order calls give identical weights, slopes
inside the two-signal files equal an independent OLS on rows lo..t-1.

| eval | candidate | net | gross | turnover | 2x cost | 3x cost | thirds (net) |
|---|---|---|---|---|---|---|---|
| E000014 | incumbent ed42f8a4f1e8 rank(f03) (cached from E000001) | 0.2671 | 2.2414 | 0.4231 | -1.7076 | -3.6798 | 0.240 / 1.129 / -0.561 |
| E000015 | c1 control rank(f01) (twin of A.1's E000005, corr 1.0) | 4.2932 | 5.6809 | 0.3017 | 2.9030 | 1.5117 | 4.498 / 3.742 / 4.611 |
| E000016 | c2 z(f01) | 4.4386 | 5.7656 | 0.3157 | 3.1108 | 1.7831 | 4.562 / 3.932 / 4.807 |
| E000017 | c3 z(f01)/trailing vol | 4.5119 | 5.8859 | 0.3164 | 3.1366 | 1.7612 | 4.660 / 4.064 / 4.799 |
| E000019 | c4 z(f01)+z(f03), OLS weights, all past days, warm-up 250 | 4.7203 | 6.1434 | 0.3413 | 3.2969 | 1.8740 | 4.668 / 4.903 / 4.600 |
| E000020 | c5 same, 250-day memory | 4.6803 | 6.1153 | 0.3438 | 3.2452 | 1.8110 | 4.586 / 4.834 / 4.630 |
| E000021 | c6 = c2 with features lagged one more day (red team) | 4.1925 | 5.5287 | 0.3155 | 2.8552 | 1.5177 | 4.440 / 3.567 / 4.554 |
| E000022 | c7 = c4 with features lagged one more day (red team) | 4.5442 | 5.9938 | 0.3430 | 3.0946 | 1.6462 | 4.509 / 4.743 / 4.398 |

Paired tests (swarm stats sharpe_diff_test on the evaluator's daily series; all lines in out/paired_tests.txt):
- control vs incumbent: +4.027 (se 0.563, z +7.16); thirds +4.26 / +2.62 / +5.18
- z vs control: +0.1455 (se 0.1090, z +1.33); thirds +0.064 / +0.190 / +0.197
- z/vol vs control: +0.2188 (se 0.1267, z +1.73); thirds +0.162 / +0.322 / +0.188
- z/vol vs z: +0.0733 (se 0.0579, z +1.27); thirds +0.098 / +0.132 / -0.009
- two-signal expanding vs z: +0.2818 (se 0.1579, z +1.79); thirds +0.107 / +0.972 / -0.208;
  250-day blocks from day 250: +0.225 / +0.833 / +1.133 / -0.071 / -0.346
- two-signal 250d vs z: +0.2418 (se 0.1697, z +1.42); thirds +0.024 / +0.903 / -0.178;
  blocks +0.055 / +0.805 / +1.018 / -0.159 / -0.194
- expanding vs 250d: +0.040 (se 0.047, z +0.85)
- lag test: z vs lagged z +0.246 (se 0.131); two-signal vs its lagged +0.176 (se 0.122)

Reading:
- Shape. rank -> z is worth +0.15 at the stated cost and MORE at higher cost (0x +0.085, 1x +0.145, 2x +0.208,
  3x +0.271): cost per unit of risk is lower for z (3.157 bp cost on 5.99% vol vs 3.017 bp on 5.47%).
  Positive in each third, 1.33 paired se overall.
- Vol scaling. z -> z/vol: +0.12 before cost, +0.073 at 1x (1.27 se), +0.026 at 2x, -0.022 at 3x; flat in the last
  third. Turnover identical (0.3164 vs 0.3157) but risk per unit of gross is lower (5.80% vs 5.99%), so the same
  cost weighs more. A cost-sensitive gain.
- f03 with a learned weight. +0.28 at 1x (1.79 se), +0.186 at 2x; turnover +8% (0.341 vs 0.316). The gain sits
  in days 500-999; days 1000-1499 are negative (-0.21). Passes the brief's test (b) (2 of 3 thirds, > 1 se)
  but does not hold in the last third. Learned a(t): out/learned_weight_path.txt.
- Lag: one more day of lag costs 0.25 (z book) and 0.18 (two-signal): a little, not everything. Alignment OK.

Finalist decision (rule fixed in Log 1: simplest book whose increment holds in all three thirds):
c2 z(f01), E000016. z/vol and two-signal are posted as results; their increments over c2 do not hold in the
last third (-0.009 and -0.208).

#### Log 3 - posted so far (stage r1e1)

- M000027 result  E000015 control rank(f01) (twin of A.1's E000005)
- M000028 result  E000016 z(f01)
- M000029 result  E000017 z(f01)/vol
- M000031 fact    shape at nearly equal turnover, paired tests (artifact facts/A2_shape_tests.txt - FROZEN, do not regenerate)
- M000036 result  E000019 two-signal, weights learned on all past days
- M000037 dead_end E000020 250-day memory does not improve on all past days
- M000038 fact    learned weight of f03 through time (artifact facts/A2_learned_weight_path.txt - FROZEN)
- (next) result   E000022 / E000021 lag test (artifact facts/A2_lag_tests.txt)

Artifacts under facts/ are quoted by posted messages (the host stored their sha256): do not rewrite them.
mk_facts.py rewrites all three test files; rerun it only if out/paired_tests.txt has no new lines for the
prefixes it selects, or write new artifacts under new names.
- M000041 result  E000022 / E000021 lag test (posted)

#### Log 4 - SELECTION LOOK (one look, finalist c2 z(f01)): FAILED

E000046, split selection, candidate c9aced00f5d3 (cands/c2_z_f01.py), reply saved in evals/s1_selection_z.json:
  valid true, health ok, public_score -0.8417732501 (= minus one bucket step, step 0.8417732501),
  beats_incumbent_by_one_paired_se = FALSE, run_best_before = 1.6835465002 (some other candidate: +2 steps).
  Selection budget: per stage 2, used 1; per round 8, used 1. Charter rule: one look per seat per stage -> no more.

The incumbent's coarse selection score is the same bucket (-0.8417732501). So the unsmoothed f01 z book,
dev net 4.44 and +4.17 paired over the incumbent in every third, is no better than the incumbent on days
1505-1859. No dev check warned of it (thirds, 2x cost, lag, best-5-days share all clean).

My reading (interpretation, not evidence):
- A fall from 4.44 to a negative bucket is > 5 selection standard errors (0.84): not noise around the dev value.
- Arithmetic under two assumptions (bucket = nearest multiple of the step; turnover and volatility on selection
  as on dev: cost 3.16 bp/day, vol 6.0%): net Sharpe in [-1.26, -0.42] <=> gross 0.2 to 2.2 bp/day vs 13.7 on dev.
  So f01's edge on the selection days is at most about a quarter of dev's, whatever the shape of the book.
  An outlier-driven failure of the z shape cannot explain a drop of this size; a dead or much weaker f01 can.
- I did NOT spend a second look (the rank control would separate "f01 weak" from "z shape fragile"), because the
  charter allows one look per seat per stage. A.1's finalist (rank-based, smoothed) answers the same question:
  READ A.1's selection result first thing in stage 2.

What stage 2 (exchange) should do in this seat:
1. Read group A's posts (bb search --channel A --round 1 --not-mine). Key question: did A.1's smoothed f01
   book get beats_incumbent_by_one_paired_se = true on selection?
   - If yes: f01 survives with lower turnover; my z book failed on cost. Then test on dev z vs rank and
     z/vol vs z ON TOP OF A.1's smoothing (cost penalty of 1/vol shrinks when turnover falls), check cold-start
     equality at t = 1505, and bring the combined book.
   - If no: f01's relation did not carry past dev for any f01 book. Then nothing in {f01, f03} with fixed signs
     is a finalist. The brief's own idea (slopes estimated inside positions() from the history handed over)
     becomes the point: a rolling-window regression can learn that a slope is gone, but within {f01, f03} it has
     only f03 to fall back on, and f03's own book sits in the same selection bucket. Ask the director whether
     the adaptive regression may include other features (question posted).
2. Do not design against the selection bit. Any new candidate gets its dev red-team first.
3. Idea for an evaluator-backed test of adaptivity on dev (not run): a red-team wrapper that replaces f01 by a
   seeded within-day permutation after day D (a synthetic break) and scores fixed-sign z(f01), c4 (all past
   days) and c5 (250-day memory) under it: what a memory buys when the main signal stops, against what it
   costs when nothing breaks (c5 vs c4 on dev: -0.04, se 0.047).

#### Log 5 - posted after the selection look; one replication planned

- M000050 result     E000046 selection look on the finalist: coarse score in the incumbent's bucket, bit false
- M000055 conjecture f01's relation is much weaker on the selection days whatever the shape (confidence 0.8)
- M000056 question   to the director: may the learned-slope rule take other features as regressors in round 2?
- M000058 method     mk_lag.py (lag-variant generator) + paired-test helpers

Cost in Sharpe units on dev (gross minus net, evaluator): incumbent 1.97, control 1.39, z 1.33, z/vol 1.37,
two-signal 1.42. When the gross edge is small (as on the selection days), cost is the dominant term: the
time axis (A.1) matters more than anything on the cross-section axis. A slower book on the incumbent's own
f03 would beat the incumbent through cost alone, with or without f01 (untested here: smoothing is A.1's axis).

Experiment 5 (replication of the shape effect on a second feature; prediction written BEFORE running):
candidate c9 = c2 with FEATURE = 3, i.e. the incumbent with z-score weights instead of rank weights.
Mechanism claimed in M000028: z lowers cost per unit of risk by about 4.6% and raises gross Sharpe by
about 1.5-2.3%. For f03 (incumbent cost 1.97 Sharpe units, gross 2.24) that predicts z minus rank about
+0.09 from cost and +0.03 to +0.05 from gross: +0.12 to +0.14 at the stated cost, growing with the cost
rate (about +0.21 to +0.23 at 2x). If the evaluator shows a difference of the other sign or flat in cost,
the mechanism in M000028 is wrong or specific to f01.

#### Log 6 - experiment 5 done: the shape effect on the incumbent's own feature

E000051, c9_z_f03.py (incumbent with z-score weights, no f01): net 0.4769, gross 2.4301, turnover 0.4517,
2x -1.4759, 3x -3.4257, thirds 0.371 / 1.591 / -0.505. Incumbent: 0.2671, 2.2414, 0.4231, -1.7076, -3.6798.
Paired vs incumbent: +0.2098 (se 0.0888, z +2.36); thirds +0.131 / +0.463 / +0.056. Posted M000061.
Prediction (Log 5) was +0.12..+0.14 at 1x through cost per unit of risk: the sign and the growth with cost
held (0x +0.189, 1x +0.210, 2x +0.232, 3x +0.254) but the composition did not: cost/vol fell 1.1% only,
gross Sharpe rose 8.4%. So "z lowers cost per unit of risk" is not the general reason; "z is ahead of rank"
is the part that replicated. Turnover 0.4517 is close to the 0.5 hard limit.
Artifact: facts/A2_shape_on_f03.txt (mk_facts.py f03).

## CLOSE OF STAGE r1e1 (seat A.2)

Verdict: PARTIAL. Evidence worth building on; no finished candidate (the finalist failed the selection look).

What I tried (9 dev evaluations in 5 experiments, 1 selection look):
1. control rank(f01)                         E000015  M000027
2. shape: z(f01), z(f01)/vol                 E000016, E000017  M000028, M000029, fact M000031
3. f03 beside f01, learned weight            E000019 (all past days) M000036; E000020 (250 days) dead end M000037;
                                             weight through time: fact M000038
4. red team: lag variants                    E000021, E000022  M000041; method M000058 (mk_lag.py)
   selection look on the finalist c2 z(f01)  E000046  M000050  -> bucket of the incumbent, bit FALSE
5. shape replication on f03 (after the look) E000051  M000061
Also posted: conjecture M000055 (f01 much weaker on the selection days), question M000056 (scope of the
learned-slope rule in round 2).

What I learned:
- On dev the shape axis is small: rank -> z +0.1455 (se 0.109), z -> z/vol +0.0733 (se 0.058; gone at 2x cost,
  flat in the last third), rank -> z/vol +0.2188 (se 0.127). On f03 rank -> z is +0.2098 (se 0.089).
- f03 with a regression weight learned from past rows: +0.2818 (se 0.158) over z(f01) on dev, all of it in days
  500-999, negative in days 1000-1499 (-0.2075). A 250-day memory does not help on dev (-0.04, se 0.047).
- One more day of feature lag costs 0.18 to 0.25: alignment is as intended.
- The unsmoothed f01 z book, 4.44 on dev, lands in the incumbent's bucket on the selection split. None of the
  dev checks warned of it. Until A.1's result says otherwise, treat every dev number above that rests on f01
  as a description of dev, not as a forecast.

What I would do next (stage 2, see Log 4 for the decision tree):
- First read A.1's selection result for a smoothed/rank f01 book. That decides between "f01 too weak after dev"
  and "my unsmoothed book failed on cost".
- If f01 survives with smoothing: put z (and z/vol) on A.1's smoothing, paired on dev, cold-start check at 1505.
- Either way: an f01-free fallback on the incumbent's own signal. z(f03) is +0.21 over the incumbent on dev
  (2.4 paired se, each third positive) and the incumbent gives 1.97 Sharpe units to cost, so smoothing f03
  (A.1's axis) is where a robust gain over the incumbent could come from. Watch turnover (0.4517 unsmoothed).
- Do not spend a selection look on a two-signal book unless an f01 book has passed there.

Where things are: candidates cands/c1..c9; evaluator replies evals/*.json; paired tests out/paired_tests.txt
(lines from swarm stats sharpe_diff_test) via paired.sh; frozen artifacts facts/*.txt (quoted by posted
messages: do not rewrite A2_shape_tests.txt and A2_learned_weight_path.txt); private replica replica.py,
scans scan_*.py with outputs in out/ (replica numbers are not evidence); posted messages post/m*.json.

Could not check: see the structured return of this stage (repeated here for the next agent):
- whether the rank control or any smoothed f01 book also fails on selection (one look per seat per stage);
- why the f01 book fails there: weaker relation, more turnover, or out-of-range feature values (the selection
  reply has a coarse score and one bit, no diagnostics);
- the two-signal and z/vol books on selection (not scored there);
- a paired standard error at 2x cost (the evaluator's daily series exists at the stated cost only);
- shapes scanned in the replica only (rank/vol, clipped z, 1/variance, market-demeaned volatility, memories of
  125 and 500 days, warm-up of 60 days, fixed weights for f03);
- a lag variant of z/vol (c8 written, not scored) and of z(f03);
- cold-start equality on a real held-out history (checked on dev history at 8 days and on a tiled 3300-day panel
  for timing only).

## Round 1, stage r1e2 (EXCHANGE AND BUILD) - started

Checkpoint 0 (orientation, before any computation).
Read: CONSTITUTION, TOOLS, explorer role card, PROBLEM, CANDIDATE, charter, this notebook.
Group search (bb search --channel A --round 1 --not-mine): 13 headers by A.1. The ones that decide my tree:
- M000022 (E000018, selection): A.1's smoothed f01 rank book (EMA half-life 3) -> coarse score 0.0,
  beats_incumbent_by_one_paired_se = FALSE. So the "f01 survives with smoothing" branch of Log 4 is closed:
  neither the unsmoothed z book (mine, bucket -0.84) nor the smoothed rank book (A.1, bucket 0.0) passed.
- M000048 (E000049): A.1's adaptive two-book rule (smoothed f01 and f03 books weighted by trailing 125-day
  realised return), dev 4.8006. M000057 its lag variant 4.5216.
- M000032 / M000035: EMA(f03) rank book, dev 1.4456 at half-life 3 (incumbent 0.2671), turnover 0.159.
Budget this stage: about 4 dev experiments, 12 full reads, at most 2 selection looks (charter: one per seat per stage).
Next: read M000022, M000048, M000035, M000032, M000040 in full; look across groups (--status verified); then plan.

### Stage r1e2 - what the exchange showed (4 of 12 reads used: M000022, M000048, M000035, M000032)

- A.1's smoothed f01 rank book (EMA half-life 3) on selection: bucket 0.0, bit FALSE (M000022, E000018).
  Mine (unsmoothed z(f01)): bucket -0.84, bit FALSE (M000050). Two f01 books, two shapes, two smoothing
  levels, neither beats the incumbent on days 1505-1859. Branch "f01 survives with smoothing" is closed.
- Group B (headers only, not read in full): two f01-free books, both 1.68 on selection with bit TRUE
  (M000043: 2-day EMA of f03 + f05 burst days; M000060: f07*f10 + f05 bursts under a band).
- A.1 on f03 alone: rank of EMA(f03), half-life 3: dev 1.4456 vs incumbent 0.2671, paired +1.1789 (se 0.2175),
  turnover 0.159 (M000032/M000035). The gain is a cost saving.
- A.1's adaptive rule (M000048): rank books on EMA(f01) and EMA(f03), each weighted by its trailing 125-day
  realised gross return floored at zero: dev 4.8006, +0.0674 (se 0.1978) vs fixed EMA(f01) book. Not on selection.
  Files read (named by the messages): groups/A/seat-1/cand/ema_f03_h3.py, adaptive_f01_f03_m125.py.
  EMA definition to reuse: weights 0.5 ** (age / 3) over the trailing 121 rows, divided by their sum.
I do NOT read A.1's notebook or unposted outputs (the board and its reading budget are the channel).

### Stage r1e2 - PLAN (written before any computation of this stage)

Brief, step 5: combine my axis (shape; forecast in return units with slopes learned inside positions()) with
A.1's smoothing, and check the cold first call at t = 1505. Effort: about 4 dev experiments, one selection look
(charter ground rule 5: one per seat per stage; the host would allow 2).

E6. Shape on top of smoothing. z-score of EMA3(f03) and of EMA3(f01), each against A.1's rank book on the same
    smoothed feature (A.1's files re-scored by candidate id under my seat, to have series I may pair).
    Hypothesis: z over rank keeps a gain of the size seen unsmoothed (+0.21 se 0.089 on f03, +0.15 se 0.109
    on f01) because the gross gain (z is ahead of rank) does not depend on turnover.
    Would change my mind: paired gain under 1 se on both features -> the shape is not worth carrying on a
    smoothed book; the rank book (A.1's) stays the simplest.
    Also z(EMA3)/vol on one feature, once: in stage 1 the 1/vol gain was cost-sensitive (gone at 2x); at a
    turnover of 0.14-0.16 the cost penalty should be half as large. Would change my mind: still under 1 se.
E7. The brief's rule on smoothed signals, with a memory: forecast = b1 * z(EMA3 f01) + b3 * z(EMA3 f03), slopes
    by pooled OLS of past returns on the two z-scores over the last MEMORY days, inside positions(), no floor,
    no fit(). MEMORY = 125, the value A.1 took unfitted (dev cannot fit a memory: nothing breaks there, M000037,
    M000048); a-priori check of the noise: se of a pooled slope over 125 days x 40 assets is about 2.5-3 bp per
    unit z against f03's 5 bp, so a shorter memory cannot see f03 at all.
    Hypothesis: without a break it costs under one paired se against the fixed z(EMA3 f01) book and is
    not distinguishable from A.1's return-weighted rule (E000049).
    Would change my mind: a loss above 1 se against the fixed book (the learning is too noisy at 125 days).
E8. Synthetic break (the red-team test this stage needs; idea 3 of Log 4). A wrapper makes f01 uninformative
    from day D on by giving every asset another asset's f01 path (one fixed derangement of the asset labels:
    the cross-section of every day and the persistence of the feature are kept, the tie to the asset's own
    return is cut). D = 750. Score under the wrapper: fixed z(EMA3 f01), the E7 rule, and (as reference, it
    never looks at f01) z(EMA3 f03). Read from the evaluator's daily series: net Sharpe of days D..D+354 (a
    window of the selection split's length, starting at the break like the selection split may), of D..D+124,
    and of D+125..1499 (after one memory), each with a paired test against the incumbent and against z(EMA3 f03).
    Hypothesis: the fixed book falls to about zero gross after D; the E7 rule recovers to within one paired se
    of the f03 book after one memory and is positive against the incumbent over the 355-day window.
    Would change my mind: no recovery after one memory, or a loss against the incumbent over D..D+354.
    This is a stress on dev with an artificial break, NOT a forecast of the selection split.
E9. Red team on the finalist: features lagged one more day (mk_lag.py), thirds, 2x cost, turnover and
    active_fraction, cold first call on a long history (tiled panel, t = 1505 and later) equal to the call in
    sequence, time for 1800 calls.

Finalist rule, fixed now (before any score of this stage, and before A.1's stage-2 look is on the board):
- The look goes to the E7 rule (built on f01 and f03, slopes learned from trailing data: the charter's line
  and the brief's idea) if E7 and E8 hold as hypothesised and E9 is clean.
- If A.1 has by then posted a selection look on an adaptive f01+f03 rule (either outcome), a second adaptive
  look would be a near duplicate: then the look goes to the f01-free z(EMA3 f03) book, but only if E6 shows a
  shape gain of at least 1 paired se over A.1's rank book (otherwise A.1's rank book is the simplest and it is
  A.1's to bring; I bring nothing).
- No candidate is changed after its selection reply.

#### Log 7 (r1e2) - private scans, then E6/E7 on the evaluator

Private scans (replica, NOT evidence): scan_s2.py -> out/scan_s2.txt, scan_s2b.py -> out/scan_s2b.txt.
(First run of scan_s2.py had a bug: learned books left at gross 0.03 because slopes are in return units and
the evaluator keeps a book below gross 1. Fixed by scaling to gross 1; the candidate files always did.)
What the scans suggested, to be confirmed or contradicted by the evaluator:
- shape on smoothing: z over rank is larger on the smoothed books than on the raw ones; z/vol adds nothing on
  smoothed f03 and about +0.1 on smoothed f01 -> not worth an evaluation.
- learned slopes on [z(EMA3 f01), z(EMA3 f03)]: a gain over the fixed z(EMA3 f01) book at every memory, larger
  with more memory (no break in dev, so more memory can only look better: M000037, M000048).
- synthetic 'dead' break (20 derangements, D = 500 / 750 / 1000): after the break the fixed f01 book is about
  -0.5; learned rules stay positive, about 0.5-0.8 below the f03-only z book over the next 355 days; memory 250 is
  no worse than 125 in the first 355 days and better after 250 days (less slope noise); a floor at zero helps a
  little under a dead signal and costs everything under a sign flip; James-Stein shrinkage of the slopes adds
  nothing. -> keep plain OLS, no floor; evaluate memories 125 and 250.
- at t = 1499 the slopes in the file are (b1, b3) = (+13.8, -0.3) bp at memory 125 and (+12.1, +0.6) at 250
  (out/check_s2.txt): the rule ENTERS the selection split as an f01 book, f03 has almost no weight.

A.1 in this stage (board): M000066 dead end (both f01 books fail on selection), M000067 (replicates my M000061),
M000068 (E000054): z(EMA3 f03) dev 1.7619, shape on the smoothed f03 book +0.3164 (se 0.1118), +1.4953 over the
incumbent. So E6 on f03 is A.1's: cited, not repeated. (5 of 12 reads used.)

Candidates (cands/): c11_z_ema3_f01.py, c12_learned_ema3_m125.py, c13_learned_ema3_m250.py (c13 = c12 with
MEMORY 250). Tools: s2lib.py, check_s2.py -> out/check_s2.txt (files = vectorised scan to 1e-14; cold
out-of-order calls identical; slopes = independent OLS on rows lo..t-1, wrong pairing distinguishable; cold first
call at t=1505 on a tiled 3300-day panel = call in sequence; 1800 late calls about 6 s for c13).
mk_break.py makes the synthetic-break variant of any candidate (cands/stress/*_break750_s{1,2,3}.py).

Evaluator, dev (replies in evals/):
| eval | candidate | net | gross | turnover | 2x | 3x | thirds |
|---|---|---|---|---|---|---|---|
| E000060 | A.1's rank(EMA3 f01) 802ee7ef802b, by id (cached E000006) | 4.7332 | 5.2630 | 0.1145 | 4.2032 | 3.6733 | 4.953/4.180/5.031 |
| E000061 | A.1's z(EMA3 f03) 3643665e5ffa, by id (cached E000054) | 1.7619 | 2.4429 | 0.1569 | 1.0803 | 0.3983 | 1.751/2.316/1.216 |
| E000062 | A.1's adaptive m125 260a47844bd3, by id (cached E000049) | 4.8006 | 5.4616 | 0.1469 | 4.1398 | 3.4793 | 4.816/4.656/4.930 |
| E000064 | c11 z(EMA3 f01) (twin of A.1's E000056, corr 1.0) | 4.9609 | 5.4224 | 0.1094 | 4.4993 | 4.0377 | 5.254/4.290/5.302 |
| E000066 | c12 learned slopes, memory 125 | 5.1953 | 5.7346 | 0.1272 | 4.6561 | 4.1171 | 5.292/5.052/5.244 |
| E000068 | c13 learned slopes, memory 250 | 5.3088 | 5.8285 | 0.1233 | 4.7889 | 4.2691 | 5.477/5.238/5.218 |

Paired (swarm stats sharpe_diff_test, lines "s2_*" in out/paired_tests.txt):
- z(EMA3 f01) vs rank(EMA3 f01): +0.2277 (se 0.1216, z +1.87); thirds +0.30 / +0.11 / +0.27
- learned 125 vs fixed z(EMA3 f01): +0.2345 (se 0.1973, z +1.19); thirds +0.04 / +0.76 / -0.06
- learned 250 vs fixed z(EMA3 f01): +0.3480 (se 0.1880, z +1.85); thirds +0.22 / +0.95 / -0.08
- learned 250 vs learned 125: +0.1135 (se 0.0597, z +1.90); thirds +0.19 / +0.19 / -0.03
- learned 125 vs A.1's adaptive m125: +0.3948 (se 0.1063, z +3.71); thirds +0.48 / +0.40 / +0.31
- learned 250 vs A.1's adaptive m125: +0.5083 (se 0.1130, z +4.50); thirds +0.66 / +0.58 / +0.29
E7 hypothesis (costs under 1 se against the fixed book): held; the learned rule is ahead, not behind.
"Not distinguishable from A.1's rule": WRONG, it is 3.7-4.5 paired se ahead on dev (z shape + joint slopes).
Next: E8, the nine synthetic-break evaluations (D = 750, seeds 1-3), windows 750-1104 and 1000-1499.

#### Log 8 (r1e2) - E8 synthetic break, E9 lag; posts; board check

E8, nine break evaluations (break at day 750; every asset gets another asset's f01 path; seeds 1-3):
| rule | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| fixed z(EMA3 f01)   | E000069 | E000073 | E000076 |
| learned, memory 125 | E000070 | E000074 | E000077 |
| learned, memory 250 | E000072 | E000075 | E000078 |
Before day 750 each variant's series equals its base rule's exactly (out/prebreak_equality.txt).
Net Sharpe of windows (swarm stats on the evaluator's series; all lines in out/paired_tests_s2.txt, table in
facts/A2_s2_break_tests.txt):
- days 750-1104 (355 days from the break): incumbent +0.4524, A.1's z(EMA3 f03) +1.7519;
  fixed +0.0485 / -1.0372 / +0.6021; memory 125 +0.2272 / +0.8975 / +1.1917; memory 250 +1.3629 / +1.0851 / +1.7405
- days 1000-1499: incumbent -0.5612, z(EMA3 f03) +1.2171;
  fixed -0.9057 / -1.2087 / -1.2695; memory 125 +0.1062 / +0.5200 / +1.0473; memory 250 +0.8225 / +1.2031 / +1.2803
- memory 250 minus incumbent, days 750-1104: +0.9104 (se 0.5781) / +0.6327 (0.5447) / +1.2881 (0.5456)
- memory 250 minus z(EMA3 f03), days 750-1104: -0.3890 (0.3214) / -0.6668 (0.4116) / -0.0114 (0.5050);
  days 1000-1499: -0.3947 (0.1926) / -0.0140 (0.3128) / +0.0632 (0.3810)
- memory 250 minus memory 125: positive in all six cells (+0.19 .. +1.14)
E8 hypotheses: (i) fixed book about zero gross after the break: yes (net negative, it pays its cost);
(ii) learned rule within one paired se of the f03 book after one memory: memory 250 in 2 of 3 draws (third: -0.39,
2 se); memory 125: no; (iii) positive against the incumbent over the 355 days: memory 250 in 3 of 3 (1.2-2.4 se),
memory 125 in 2 of 3. -> the rule to carry is memory 250 (c13). The plan had fixed 125; 250 is chosen on dev
evidence (no-break +0.1135, se 0.0597; all six break cells) and is in-sample for that choice.

E9 red team of c13 (memory 250):
(a) turnover in disguise: turnover 0.12334 (limit 0.5), active 1.0; 2x cost 4.7889 vs 4.4993 fixed, 4.1398 A.1 adaptive.
(b) learned weight chasing noise: vs fixed z(EMA3 f01) +0.3480 (se 0.1880), thirds +0.22 / +0.95 / -0.08: 2 of 3 thirds
    and above 1 se -> passes the brief's test; the increment does NOT hold in the last third (f03 weak there).
(c) leakage: pairing asserted in the file; lag variant c14 (E000084) 5.0291: costs 0.2798 (se 0.0480).
(d) cold first call at t = 1505 on a tiled 3300-day panel = call in sequence, difference 0.0 (out/check_s2.txt).
(e) break stress: above.
Known weak point, stated in every post: at t = 1499 the slopes are (+12.10, +0.57) bp, f03's share 0.045: the rule
enters a held-out split as an f01 book.

Posted this stage so far:
- M000080 result   E000068 learned slopes, memory 250, on smoothed z-scores (dev 5.3088)
- M000082 fact     synthetic break, nine evaluations (artifact facts/A2_s2_break_tests.txt - FROZEN)
- M000085 dead_end E000066 memory 125 is not better than 250, with or without a break
- M000086 method   mk_break.py (FROZEN, sha stored) + paired2.sh / mk_pairs2.py
- M000087 result   E000084 lag test of the memory-250 rule
- M000088 fact     learned slopes through dev (artifact facts/A2_s2_slopes_path.txt - FROZEN)
Do not rerun mk_facts_s2.py after adding lines with prefix "s2_" or "brk_" to the paired files: it rewrites both
fact files. New paired lines get a new prefix.
Not posted: E000064 z(EMA3 f01) (4.9609): A.1 posted the same book first (M000070, E000056, twin corr 1.0).

Board, A.1 in stage 2: M000068 z(EMA3 f03) dev 1.7619; M000069 its lag test; M000070 z(EMA3 f01); M000071 half-life
plateau for the linear f03 book; M000072 SELECTION LOOK E000071 of z(EMA3 f03): bucket +0.8418, bit TRUE; M000076
concentration of the linear book. So the group has a finalist that passed: the f01-free z(EMA3 f03) book (A.1's
smoothing + this seat's shape). A.1's look is spent (one per seat per stage).

Finalist decision by the rule fixed in the plan: A.1 took the f01-free look, not an adaptive one -> my look goes
to the learned-slope rule, c13 (cand de7557e115ab). Forecast written before the look (posted as a conjecture):
bit true with probability about 0.55; bucket 0.0 or +0.84; not above A.1's +0.84.

#### Log 9 (r1e2) - SELECTION LOOK of the learned-slope rule: bit FALSE

E000094, split selection, candidate de7557e115ab (cands/c13_learned_ema3_m250.py, unchanged since E000068);
reply saved in evals/s2_selection_learned250.json: valid true, health ok, public_score 0.0 (bucket, step
0.8417732501), beats_incumbent_by_one_paired_se = FALSE, run_best_before 2.5253197503.
Selection budget: per stage 2, used 1; per round 8, used 2. No second look (charter: one per seat per stage).
Forecast posted before the look (M000090): P(bit true) 0.55, bucket 0.0 or +0.84. Outcome: bucket 0.0, bit false.
Posted: M000092 (result, E000094).
Group A's four looks now: z(f01) raw -0.84 false (M000050); rank EMA3 f01 0.0 false (M000022); learned slopes on
EMA3 f01+f03 0.0 false (M000092); z(EMA3 f03), no f01, +0.84 TRUE (M000072, A.1's file with this seat's shape).
Reading: a rule that learns from trailing returns starts a held-out split with what the last dev days say
(b1 +12.10, b3 +0.57), and a 250-day window does not turn over inside a 355-day split. The rule is not a
finalist. Nothing is changed after the look.

One more dev experiment on this seat's own axis, for the group's surviving finalist (which carries the z shape):
E10. Is the z shape's gain over rank on smoothed f03 a matter of the weight profile (more weight on extreme
     ranks) or of the feature's actual values?  Test: weights = normal scores of the ranks of EMA3 f03 (bounded,
     immune to out-of-range values: the open risk named in M000076).
     Hypothesis: normal scores keep most of the gain (f03's cross-section is close to normal on dev: max z 3.6).
     Would change my mind: z beats normal scores by more than 1 paired se -> the actual values carry it.

#### Log 10 (r1e2) - E10, shape controls on the smoothed f03 book (the group's finalist carries the z shape)

Read M000076 and M000072 in full (7 of 12 reads used). Private scan scan_s2c.py -> out/scan_s2c.txt; files
cands/c15_nscore_ema3_f03.py, c16_zpow15_ema3_f03.py; checks out/check_s2c.txt (files = vectorised, cold calls equal).
| eval | candidate | net | gross | turnover | 2x | thirds |
|---|---|---|---|---|---|---|
| E000095 | A.1's rank(EMA3 f03) 00be1caa8184, by id (cached E000032) | 1.4456 | 2.1884 | 0.15892 | 0.7023 | 1.264/1.968/1.088 |
| E000096 | c15 normal scores of ranks of EMA3 f03 | 1.6194 | 2.3853 | 0.17631 | 0.8529 | 1.526/2.172/1.149 |
| E000061 | A.1's z(EMA3 f03), by id | 1.7619 | 2.4429 | 0.15691 | 1.0803 | 1.751/2.316/1.216 |
| E000097 | c16 sign(z)|z|^1.5 on EMA3 f03 (exponent in-sample) | 1.9152 | 2.5876 | 0.17826 | 1.2423 | 2.002/2.537/1.222 |
Paired (lines "s2c_" in out/paired_tests.txt; table facts/A2_s2_shape_controls.txt - FROZEN, quoted by M000100):
- normal scores vs rank: +0.1738 (se 0.0757); thirds +0.26 / +0.20 / +0.06
- z vs normal scores: +0.1426 (se 0.0752); thirds +0.22 / +0.14 / +0.07   (sum = A.1's +0.3164 for z vs rank)
- convex vs z: +0.1533 (se 0.0950); thirds +0.25 / +0.22 / +0.01; blocks +0.17 / +0.19 / +0.26 / -0.13 / +0.13
Data observation (no score): slope of next-day return on z of EMA3 f03 is +0.87 bp (se 1.71) on cells with |z| < 1
and +5.42 bp (se 0.84) on |z| >= 1; for f01 +8.21 and +10.79. f03's relation sits in the extreme names.
E10 hypothesis (normal scores keep most of the gain): half right: they keep 55%; the values carry the other 45%.
Posted: M000099 (result E000096), M000100 (fact, f03 in the tails), M000102 (result E000097, a lead, not a candidate).
Do not rerun mk_facts_s2c.py after adding "s2c_" lines to out/paired_tests.txt.

## CLOSE OF STAGE r1e2 (seat A.2)

Verdict: PARTIAL. Evidence worth building on; no finished candidate from this seat (the learned-slope finalist
failed its selection look). The group does have a finalist that passed: A.1's z-score book on smoothed f03
(M000072, +0.84, bit true), which is A.1's smoothing with this seat's shape.

Used: 19 dev evaluations (15 new, 4 re-scores of A.1's files by id from the host cache) in 5 experiments; 1 selection
look (E000094); 7 of 12 full reads (M000022, M000048, M000035, M000032, M000068, M000076, M000072).

What I tried, and where it is:
E6  shape on smoothed f01: z vs rank +0.2277 (se 0.1216)            E000064 (not posted: A.1's M000070 is the same book)
E7  learned slopes on [z(EMA3 f01), z(EMA3 f03)], memory 250: 5.3088   E000068  M000080; slopes through time M000088
    memory 125: 5.1953, worse with and without a break               E000066  M000085 (dead end)
E8  synthetic break of f01 at day 750, 3 seeds x 3 rules              E000069..E000078  M000082; tool M000086
E9  lag variant: costs 0.2798 (se 0.0480)                             E000084  M000087
    forecast before the look M000090 (P 0.55) -> selection look E000094: bucket 0.0, bit FALSE   M000092
E10 shape controls on smoothed f03: normal scores, convex             E000096, E000097  M000099, M000100, M000102

What I learned:
- Regression slopes on z-scores beat A.1's trailing-return weights on rank books by +0.5083 (se 0.1130) on dev, and
  the fixed z(EMA3 f01) book by +0.3480 (se 0.1880): on dev the learning is free.
- A break made by hand lets dev say something about a memory: 250 days beats 125 in every cell; under a dead f01 the
  memory-250 rule stays above the incumbent (3 of 3 draws) and 0.0-0.7 below a book that never held f01.
- None of that carried the rule over the selection bit: it starts a held-out split with the last dev days' slopes
  (b1 +12.10, b3 +0.57 bp), i.e. as an f01 book, and lands in the fixed f01 book's bucket (0.0).
- The z shape's gain on smoothed f03 is 55% weight profile, 45% actual values; f03 says nothing measurable on dev
  for |z| < 1; a convex shape adds +0.15 (1.6 se) at the price of concentration, flat in the last third.

What I would do next (round 2):
1. If the director widens the scope (question M000056): the learned-slope rule over B's signals as well, memory 250,
   each signal stress-tested with mk_break.py; with more live signals one dead one costs less.
2. On the f03 carrier (shared with group B): convex or threshold shape with a cap on single weights, on a 2-day and
   a 3-day EMA; paired against the z-score book; normal scores as the bounded fallback.
3. Not worth repeating: fixed-sign f01 books (M000066), 125-day memory (M000085), 1/vol scaling (stage 1, M000029).

Could not check (also in the structured return):
- whether the learned rule's bit would be true on a slice whose 250-day window lies wholly after day 1504;
- how the 355 selection days divide between the part held mostly in f01 and the part held mostly in f03;
- a break at any date but 750, more than three permutations, or a signal that reverses or decays (replica only);
- a break that starts with f03's slope near zero, as the selection split does (dev has no such stretch to test on);
- the normal-score and convex shapes on held-out days (not taken to selection);
- the inner/outer slope difference of f03 with standard errors that allow for dependence across days;
- paired standard errors at twice the cost; f03's relation beyond |z| 3.6; the cold call on real held-out history.
Assumption the conclusion leans on most: that the rule failed the bit because it entered the split holding f01 and
f01 is dead after day 1499 - an inference from four coarse scores (-0.84, 0.0, 0.0 with f01; +0.84 without), since
the selection reply carries no diagnostics.
