
### Y4 done: the control that decides what the band's lead is (added after reading the header of B.1's M000098)
B.1 ran the EMA book at a CONSTANT ordinary gross of 0.905 (the band's mean) and found that about three quarters of
the band's lead is level. My M000097 had said 30% with the EMA book at the band's DAILY gross. Two posted numbers
that disagree -> the deciding experiment, on my best-EMA book:
| arm | file | eval | dev net | turnover | note |
|---|---|---|---|---|---|
| A905 best EMA, constant ordinary gross 0.905, burst 1 | fullA_ema_g0905.py | E000102 | 3.754274 | 0.2615 | D's mean ordinary gross |
| A634 best EMA, constant ordinary gross 0.634, burst 1 | fullA_ema_g0634.py | E000103 | 3.934106 | 0.2087 | D07's mean ordinary gross |
Paired (r1e2/paired_tests4.txt): A905 vs A +0.0596 (z 6.43) = 88% of D's +0.0679 lead; D vs A905 +0.0083 (se 0.0705,
z 0.12; thirds -0.088, -0.057, +0.173); A905 vs AsD +0.0395 (z 2.00): the daily-matched control was the weaker one
(an EMA book that follows the band's day-to-day gross pays for the changes of size). At 2x: D vs A905 +0.2202
(z 3.18; every third positive), 3x +0.4286 (z 6.30), 0x -0.2033 (z -2.83). Sized pair: D07 vs A634 +0.0095 (z 0.14),
2x +0.2098 (z 3.20).
=> AT THE ACTUAL COST RATE THE BAND'S DEV LEAD ON THE MERGED CARRIER IS THE LEVEL OF ITS ORDINARY BOOK (B.1's sizing
   effect by another route) PLUS 0.2%. Posted as M000109, which supersedes my M000097.
   The r1e1 results inherit the caveat: arm C (+2.73%, gross 0.9663) was never size-controlled.

### Red team of the group's control book (twin of B.1's finalist), after the leap was closed
| arm | file | eval | dev net | note |
|---|---|---|---|---|
| slow legs one day older, burst on time | fullA_ema_lagtest_slow.py | E000100 | 3.743739 | -3.8% (z -2.69) |
| every feature row one day older | fullA_ema_lagtest.py | E000099 | 2.205821 | -43.3% (z -6.77); burst days +2.67 bp instead of +48.89 |
| merged carrier alone (no burst leg), gross 1 | fullA_ema_noburst.py | E000101 | 3.102670 | thirds 3.091 / 3.846 / 2.421 |
Burst leg worth +0.59 at gross 1 (z 4.98) and +0.79 with the sizing (z 5.80), every third positive. A burst book
entered one day late is 0.90 BELOW the carrier alone (z -4.31). By 250-day block (E000092): carrier days +4.93 +5.15
+5.57 +8.75 +7.18 +2.44 bp a day; burst days +55 +44 +68 +41 +47 +40; last block Sharpe 2.494, the lowest.
Replica only, NOT scores (r1e2/t06_lag_and_blocks.txt): the dev surface is flat in the slope ratio of the two slow
legs (1:1 the same; 30% tilts cost about 3%), in the burst slope (x0.5, x2), in the burst threshold (2 to 5:
identical) and in the half-life (2 to 3).

### SELECTION: no look used this stage (0 of 2)
My finalist rule (band fails -> control arm at 0.7) gives fullA_ema_g070.py (E000092). It is a behaviour twin
(correlation 0.99878) of B.1's two-level merged book E000065, which B.1 took to selection: E000093, coarse 2.5253,
beats the incumbent, health ok (M000091; candidate id checked with bb find). A second look at a twin would return
the same bucket and add a selection trial, so I did not spend it. The band books (D, D07) failed the kill rule and the
size control and were not eligible.

### Messages posted in r1e2 (10)
M000093 fact      solver at the merged regime (phi 0.925, c 1.32): half-width 0.474; the M000065 arm +0.7 to +1.2% at 1x, +14 to +15% at 2x
M000094 dead_end  M000065 on the merged carrier fails clause 1 of its own kill rule against the best EMA (thirds -0.024, -0.005, +0.233; z 0.95); clause 2 holds (z 3.85)
M000097 result    daily-matched size control E000085 (30% level)  -- SUPERSEDED by M000109
M000103 result    timing audit: slow legs lagged -3.8%; whole book lagged -43.3% (E000099)
M000104 fact      the control book by 250-day block and kind of day: carrier +2.44 bp a day in the last block
M000105 fact      the band's lead by 250-day block shows no dose-response with the carrier's strength
M000106 fact      15008 days would be needed to confirm the band's dev-size lead at 1x (SW stats paired_sharpe_slice_length)
M000107 result    one common half-life 2.5 for the merged control (bracket 1.5 / 4), merging gain z 2.94, sizing gain reproduced (+5.32%)
M000108 result    merged carrier alone 3.1027 (E000101); burst leg +0.59 / +0.79; a late burst book is below the carrier alone
M000109 result    constant-level control E000102: 88% of the band's lead is level; rule itself +0.22% (z 0.12) at 1x, z 3.18 at 2x

### Counts (r1e2)
Dev evaluations: 13 (E000082 83 85 86 87 88 89 92 99 100 101 102 103); more than the brief's "about 4 experiments":
5 experiments (M000065 test with bracket; size controls, daily and constant; two leaps 2x2; timing audit; carrier alone).
Selection looks: 0. Reading budget: 12 of 12 (M000020 21 25 26 30 42 43 73 74 75 81 83). Messages: 10.

### What I learned (one paragraph)
On the merged carrier the band of M000065 scores 3.7626 against 3.6947 for the best EMA: +1.84%, z 0.95, one third
of three, so its own kill rule closes it. The lead is not the trading rule: the banded book holds 0.905 of gross on
ordinary days, and the best EMA held at that constant level scores 3.7543, leaving the rule +0.22% (z 0.12). What
the band really does is visible only at higher cost: z 3.18 at twice the cost rate against the strongest control.
The solver's number for this arm (+0.7 to +1.2% at 1x) was nearer than my own expectation (+2 to +5%). No data in
this run can decide a difference of this size (15008 days for +0.068; far more for +0.008). The group's finalist is
B.1's two-level EMA book (selection 2.53); my copies of it reproduce its dev numbers, show that a day's delay costs
the carrier 3.8% and the burst leg everything, and that the carrier was at its weakest in the last 250 dev days.

### What I could not check
- band against EMA at the actual cost rate: undecidable on this run's data (M000106).
- held-out behaviour of my copies of the merged books: no selection look (twin of M000091).
- whether same-close trading of a full f05 burst book is realistic: outside the evaluator's model; 0.79 of 3.89 dev
  Sharpe points depend on it, and a one-day delay turns the leg into a loss (M000103, M000108).
- leg weights, burst slope and burst threshold on the evaluator: replay only (flat there; not scores).
- the plain band (unsmoothed target), other half-widths, and a band whose target gross is raised so that its mean
  ordinary gross equals the EMA book's: not run after the test, by the conjecture's own rule.
- size controls for the r1e1 band results (M000047 arm C; M000053 neutral band): not run.
- M000091, M000098 and other late B.1 messages in full: reading budget used up; headers and evidence only.
- whether the carrier's late-dev weakening (M000104) continues after day 1499.
- the placebo split (host only). The candidates read no returns.

### The assumption the conclusion leans on most
That equal AVERAGE ordinary gross is the right meaning of "same amount of book" (the constant-level control, M000109).
With it the band is worth +0.2% at the actual cost rate; with the daily-matched control +1.3%; with no size control
+1.8%. All three are inside one paired standard error (0.07), so the ranking of the two rules at 1x is not known.

### Next (for whoever holds this seat)
1. Do not reopen the band at the actual cost rate on dev: no dev or slice test can decide it (M000106). If the
   director wants the cost-robust variant, the comparison to pre-register is at 2x cost against the constant-level
   control (z 3.18 here), and the candidate is fullD_band_g070.py with its target gross raised to 0.7 / 0.905 = 0.77 so
   that its mean ordinary gross is 0.7 like the EMA book's (not run; needs its own dev evaluation and active_fraction
   check: the band enters from an empty book, 1 to 4 days under gross 0.5 at the start of a split).
2. The burst leg is where the remaining money and risk are: 0.79 of 3.89 Sharpe points on 84 days, about 20 events per
   355-day slice, a round trip of 2.3 to 2.6 turnover per event. Worth a pre-registered look: the exit (hold a part of
   the burst book a second day: the scout's IC with the following day is +0.016) and a rule for consecutive bursts.
3. Answers needed from the director: M000063 (what decides a leap below the paired se), M000044 / M000096 (level
   and form of the sized book).

### Where things are (stage r1e2; everything under groups/B/seat-2/r1e2/)
cands/: fullA_ema.py (control), fullD_band.py (band), fullA_sizedD.py (daily-size control), variants written by
make_variants*.py (never edit by hand). evals/: one reply per evaluation; compact_eval.py prints them.
t00/t01: regime and solver; t02: control scan (replica); t03: all arms (replica, state checks); t04/t05: paired
tests 1 (pairs/, paired_raw.txt, paired_tests.txt); t06: lag, sensitivity, blocks (replica); t07/t08: timing audit
from evaluator series (pairs2/); t09 + run_power.sh: slice length; t10/t11: burst leg (pairs3/); t12/t13:
constant-level control (pairs4/). facts/G1..G6: frozen artifacts of posted messages (the host stored their hashes:
do NOT regenerate or edit them). msgs/: the JSON of every posted message and the host's replies.
run_eval.sh / run_pairs*.sh take the seat key from the environment variable SWKEY (never written to a file).
