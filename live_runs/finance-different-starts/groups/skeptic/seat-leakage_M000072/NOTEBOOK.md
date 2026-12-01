# Notebook: skeptic.leakage.M000072 (round 1, stage r1verify)

Target: M000072 (group A, seat A.1). Candidate snapshot 3643665e5ffa = zema_f03_h3.py.
Lens: leakage. Dev split only. No selection look is taken by this seat.

## What the artifact is (read from the snapshot, not from the message)

`positions(features_hist, returns_hist)`:
- reads `features_hist[:, :, 3]` only (f03); `returns_hist` is never touched;
- trailing block of at most ceil(40 * 3) + 1 = 121 rows ending at row `n_rows - 1 - LAG` with LAG = 0
  (the last row = the decision day);
- weights 0.5 ** (age / 3) with age 0 on the newest row, divided by the sum of the weights used;
- subtracts the cross-sectional mean of that day's smoothed vector, divides by its L1 norm;
- no `fit`, no module-level state, nothing estimated.
Hard-coded: FEATURE = 3, HALF_LIFE = 3.0, LAG = 0, WINDOW_HALF_LIVES = 40, linear shape.

Evaluator (evaluator/evaluate.py, worker.py, read only): the worker process is sent features[:t+1] and
fwd[:t] before day t is asked for; its buffers hold zeros beyond the current day.

## Plan, written before any experiment (2026-12-01)

Every input traced to its timestamp; attacks in the order of the role card.

1. Future-perturbation invariance of the snapshot (decisive test of the lens), locally on train.npz:
   kit `lookahead_check` with `truncation=True`, perturbing feature rows after t and every return not yet
   realised at t. Positive control: the same book reading one row ahead must FAIL the same harness.
2. Evaluator hand-off on dev, through the evaluator: a probe copy of the book that compares, on every call,
   what it is handed with the dev panel it got in fit() (row counts t+1 / t, last feature row = day t,
   last return row = label of day t-1, nothing non-zero beyond the handed view). It trades the claim's
   book when all checks pass and nothing otherwise, so an identical score = hand-off as documented on all
   1500 days. Positive control: the same probe expecting one row MORE must score differently.
3. Alignment / "features built from the target": lag variants LAG = 1, 2, 3, 5 through the evaluator
   (a book built on a contemporaneous leak collapses at LAG = 1; a book that scores the same or higher when
   lagged is misaligned). Data-level: lead/lag IC profile of f03 against the label, R2 of f03 on leads and
   lags of returns, innovation IC. These are diagnostics of the public panel, not scores.
4. Fitting on the full sample: the only fitted numbers are HALF_LIFE (and the shape). Walk-forward
   variants that choose the half-life (and shape) from history only, scored by the evaluator and compared
   with the fixed file by thirds. PRE-REGISTERED variants (fixed here, before running):
     WF-A: 16 configs = {linear, rank} x half-life {0, 1, 2, 3, 4, 6, 8, 12}; every day pick the config
           with the highest net Sharpe (10 bp costs) over ALL past days; before day 60 hold the incumbent's
           config (rank, raw).
     WF-B: same, trailing 250 days instead of all past days; before day 60 the incumbent's config.
   Reading fixed in advance: thirds 2 and 3 (days 500-1499) are the comparison (third 1 holds the burn-in).
   A walk-forward book that loses more than half of the fixed book's lead over the incumbent in thirds 2-3
   would mean the dev number rests on hindsight in the constants.
5. Selection-split leakage (information from the selection days in the design of the file): reconstructed
   from the blackboard and the ledger ids only; cannot be tested by an experiment of mine (no selection
   access, by rule).
6. Survivorship: constant universe, missing values, dead assets in the public panel.

Refutation needs a demonstration. If nothing breaks: verified, with the list of attacks.

## Log

### Test 1: future-perturbation invariance (out/t1_lookahead.txt, script t1_lookahead.py). HELD.
- snapshot sha256 = 3643665e5ffa1b9a...: the cand_id is the hash prefix, so the file scored on selection
  (E000071) is byte-identical to the one scored on dev before the look (E000054) and to the snapshot.
- kit lookahead_check, 63 cuts, perturbation + truncation, tol 0: ok, 0 violations (also at 25 sd noise).
- positive control (candidate handed one row too many): 126 violations -> the harness has power.
- worker-style buffers holding garbage beyond the view, all 1500 days: 0 days changed, max diff 0.0;
  garbage in TODAY's row changes the book on 1499 of 1499 days.
- random call order = sequence (max diff 0.0); returns_hist ignored (max diff 0.0).
- my replication of the evaluator's daily net series (E000138): max abs diff 0.0. Alignment identified.
- E000138 = my re-run of the snapshot on dev: 1.7619077771531435 (cached from E000054).

### Test 2: evaluator hand-off probe. HELD.
- local power check (out/t2_probe_local.txt): documented hand-off trades 1500/1500 days; one feature row too
  many 1/1500 (the last day only, where the panel ends); label of the decision day included 0/1500; both one
  row ahead 0; feature rows dated one day late 0; return rows one day late 1 (day 0 has no return row).
- E000140 (cand/probe_handoff.py, through the evaluator): 1.7619077771531435, active_fraction 1.0, twin of
  the snapshot at correlation 1.0 -> all checks passed on each of the 1500 dev days.

### Test 3: lag and data-level timing. HELD.
- evaluator, LAG = 0 / 1 / 2 / 3 / 5 / 10: net 1.7619 / 1.6261 / 1.4239 / 1.1777 / 0.7718 / -0.0295;
  mean daily gross 5.623 / 5.298 / 4.811 / 4.236 / 3.308 / 1.495 bp (E000138, E000141..E000145).
  Ratios to LAG 0: 0.942 0.855 0.753 0.588 0.266; f03's own autocorrelation 0.8958^L: 0.896 0.802 0.719
  0.577 0.333. No cliff at one bar, no rise. LAG = 1 reproduces seat A.1's E000055 (twin, corr 1.0).
- data (out/t3_f03_timing.txt): the book of day t depends on f03 rows t-120 .. t and on nothing else.
  Lead/lag IC of raw f03: k=-1 +0.0249, k=0 +0.0246, k=+1 +0.0219; same-day spike +0.0012 (t=+0.79);
  asymmetry IC(+1)-IC(-1) = -0.0032 (t=-1.16). R2 of f03 on returns: past side 0.0019, future side 0.0035
  (an exogenous AR(1) predictor gives 0.0022 / 0.0028). Innovation IC at k=0 +0.0076 (expected 0.0109),
  at k=+1 +0.0007 (t=+0.15). No sign that f03 holds its own label or absorbs realised returns.
- universe: 40 assets on all 1500 days, no missing cell, no dead asset.

### Test 4: walk-forward for the two fitted choices (half-life, shape). HELD by the pre-registered reading.
- both variants pass lookahead_check themselves (out/t4_wf_local.txt). WF-A holds linear h=3 or 4 on
  every day from day 60 to 999 and linear h=3 (423 days) or h=2 (77) after; 69 switches. WF-B: 187 switches.
- E000154 WF-A: net 1.6482, thirds 1.462 / 2.278 / 1.203. E000155 WF-B: 1.4181, thirds 1.427 / 2.174 / 0.645.
  Fixed: 1.7619, thirds 1.751 / 2.316 / 1.216. Incumbent: 0.2671, thirds 0.240 / 1.129 / -0.561.
- paired (out/t5_paired.txt), days 500-1499: WF-A minus fixed -0.0271 (se 0.0333, z -0.82); WF-B minus
  fixed -0.3537 (se 0.1464, z -2.42). Lead over the incumbent on days 500-1499: fixed +1.4866 (z +5.48),
  WF-A +1.4595 (z +5.36) = 98% of it, WF-B +1.1329 (z +4.09) = 76% of it. Neither loses half.
  WF-B does lose 0.57 in the last third (z -2.17): a 250-day memory is too short to choose among
  near-equal configurations; that is a fact about short windows, not hindsight in the constants (the
  all-history rule finds them by day 60 and keeps them).
  Whole period WF-A minus fixed -0.1138 (z -2.50), all in days 0-499 (-0.2886): the burn-in.

### Test 7 (added after tests 1-4, PRE-REGISTERED here before running): placebo feature on dev.
Purpose: what can the claim's one bit (beats the incumbent by one paired se) be earned with? Control with
NO information about returns but the identical trading pattern: f03 with the asset labels rotated by a
fixed shift (asset i trades on f03 of asset (i + s) mod 40), s = 13 and s = 27, fixed now. For each s two
files: the incumbent's construction (rank, raw) and the snapshot's (EMA 3, linear). Turnover is the same
as for the real pair by construction; gross return has no reason to differ from zero.
Reading fixed in advance: if "placebo snapshot minus placebo incumbent" is positive by more than one
paired se, the bit of M000072 can be earned by trading less often on a persistent ordering, without any
information about returns; it then shows that f03's ordering stayed persistent on the selection days and
bounds nothing about prediction. This is a control for what the bit means, not a refutation of the bit.

### Test 3b: same-day spike by third (out/t6_by_third.txt). HELD.
Reason: one day of lag costs the book only in the middle third (-0.784 bp a day, t=-3.19; first third
-0.234, last +0.044). A label leak confined to days 500-999 would look like that. It is not one: there
IC(-1) / IC(0) / IC(+1) = 0.0334 / 0.0322 / 0.0291, spike +0.0009 (t=+0.33). By third the spike t is
+1.66 / +0.33 / -0.67. The lagged EMA loses in the middle third because IC falls from k=-1 to k=-2 there
(0.0334 -> 0.0258), i.e. ordinary decay. In the last third older rows predict better than today's
(IC(-2) 0.0227, IC(0) 0.0135): the opposite of a leak; it is f03 weakening (M000007).

### Test 4b (out/t4b_wf_last.txt)
WF-A first holds (linear, h=3) on day 60, never leaves linear h=2..4 after day 110, and holds
(linear, h=3) on day 1499: a rule with no hindsight would enter the days after dev with the snapshot's
own configuration.

### Test 7: placebo pairs. Result as pre-registered: positive by far more than one paired se.
E000160 / E000161 (rotation 13): incumbent's construction -2.1106, snapshot's -1.1734; paired +0.9375
(se 0.1862, z +5.04). E000162 / E000163 (rotation 27): -1.7809 and -0.7228; paired +1.0585 (se 0.2109,
z +5.02). Gross Sharpe of the four placebo books: -0.15, -0.49, +0.14, -0.08 (se 0.41): no signal, as
intended. 355-day windows (0-354, 355-709, 710-1064, 1065-1419, 1145-1499): placebo z = +3.64 +1.24 +2.64
+2.09 +1.93 (rot 13), +1.37 +1.66 +4.57 +2.78 +3.11 (rot 27): above 1 in 10 of 10. Real pair: +3.77 +3.80
+2.03 +4.65 +3.45. Reading: the BIT of M000072 can be earned with no information about returns; it
certifies that f03's ordering stayed persistent on the selection days. My pre-registered sentence "bounds
nothing about prediction" holds for the bit only: the coarse score (+0.84 bucket, where the placebo books
sit near -0.7 to -1.2 on dev) is a separate, coarse piece of information that I did not and cannot test.
Placebo incumbent turnover is 0.42313 against 0.42311 for the real one: argsort breaks ties in f03 by
position, and the rotation changes positions.

### Test 5/8: dependence on the earlier selection replies (out/t8_dependence.txt)
Idea taken from the peer verdict M000130 (leakage skeptic on M000091), read after my tests 1-7.
Host-cached dev re-runs under my seat: E000165 (923eb638f682, M000043, bit true), E000166 (b81d6817f22a,
M000060, bit true), E000167 (802ee7ef802b, M000022, bit false), E000168 (c9aced00f5d3, M000050, bit false).
On dev the snapshot's daily series correlates +0.8405 with E000165 (the f03-carrier finalist of group B)
and about 0 with the others (+0.086, -0.009, -0.005). Daily advantage over the incumbent: +0.5610 with
E000165's advantage, R2 0.3147 on it alone, 0.3413 on all four. So E000071 is not an independent look:
a reply on a book sharing its carrier was public and true. Disclosed in M000072 itself.

### Not done, and why
- No selection look (rule). No run of evaluator/evaluate.py outside `swarm eval`.
- No deliberately leaking control through fit() in the evaluator (it would put a fake high dev score in the
  ledger); the off-by-one control was run in process instead (t1 b, t2).
- The pre-registration claim of M000072 (prediction written before the look) was not checked: a file's
  modification time cannot date one of its lines.

### Verdict: verified (leakage). Evidence file out/verdict_evidence.txt, message msg/verdict.json.

### Test 2b: the evaluator's own loop incl. the cold-start (held-out) path, on public data (out/t9_heldout_path.txt)
`swarm eval` on dev never sends a HISTORY message, so E000140 does not exercise the path a held-out split
takes. t9_heldout_path.py calls `run_candidate` of a byte-identical copy of evaluate.py / worker.py
(evalcopy/, sha256 e0449ad9ae557ff9 / d2f24535e0897df7, equal to the run's files) with the public panel and
first = 1145. It returns raw weights only: no score was computed or reported. Run with `python -I -B`.
- A. first=0: weights vs my in-process calls: max diff 0.0 (1500 days).
- B. first=1145: snapshot weights vs calls in sequence: max diff 0.0 (355 days); cold probe
  (cand/probe_handoff_cold.py) trades 355 of 355 days.
  First version of the probe was not sticky: under the wrong first day (1144, 1146) it went flat on the
  first call only (355 of 356, 353 of 354), which shows the first-day check fires but makes a weak control.
  Probe changed so that one failed check keeps it flat for the rest of the run, and t9 re-run: see the
  output file for the counts of the sticky version.
- C. everything after a cut replaced by garbage BEFORE the loop is run: weights up to the cut bit-identical
  on 4547 of 4547 days over 8 cuts; days after the cut changed 7453 of 7453.

### INCIDENT (mine), reported as it happened
My first local script (t1_lookahead.py, 11:18:20 local) imported the snapshot from
<run>/candidates/3643665e5ffa/ without -B, and Python wrote __pycache__/zema_f03_h3.cpython-312.pyc next to
the snapshot. That is a write under <run>/candidates, which the constitution forbids. Found at 11:39 when
listing the directory. The snapshot file itself never changed (sha256 3643665e5ffa1b9a... before and after,
equal to candidates/3643665e5ffa.meta.json). I removed the one .pyc and the then-empty __pycache__ directory
(11:40), restoring the directory to its original single file, because a valid .pyc beside a source file is
what an importing process reads in place of the source; mine was compiled from the identical source, but it
should not sit in the evaluator's import path. Later scripts import snapshots with `python -I -B`.
Not mine and not touched: candidates/ed42f8a4f1e8/__pycache__/strategy.cpython-312.pyc (09:55:45, before this
seat existed). For the operator: the host's integrity hash skips __pycache__ and *.pyc (util._SKIP_DIRS),
while worker.py only stops WRITING bytecode; a .pyc beside a snapshot is therefore outside the hash and
inside the import path.

### Test 2b, sticky probe (final counts, out/t9_heldout_path.txt as cited)
cold probe under first=1145: 355 of 355 days traded, weights equal to the snapshot's (max diff 0.0);
under first=1144: 0 of 356; under first=1146: 0 of 354.

### POSTED: M000131 (verdict "verified", lens leakage, target M000072), evidence E000140 + out/verdict_evidence.txt
out/verdict_evidence.txt is FROZEN (its sha256 05d7dcda... is recorded in M000131): do not regenerate or append.
Evaluations of this seat (all dev): E000138 snapshot (cached), E000159 incumbent (cached), E000140 probe,
E000141..E000145 LAG 1/2/3/5/10, E000154 WF-A, E000155 WF-B, E000160..E000163 placebo pairs,
E000165..E000168 the four earlier selection-look books (cached). No selection look, no host command.
Biggest assumption named in the return: f03's cross-sectional ordering stays as persistent after day 1499
as on dev; the bit is carried by the cost saving that persistence buys, not by prediction.
