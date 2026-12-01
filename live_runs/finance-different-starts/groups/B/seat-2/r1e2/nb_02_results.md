
### Y3 done: the test of M000065 on the full carrier, evaluator numbers (replies in r1e2/evals/, one line each via
### r1e2/compact_eval.py; paired tests in r1e2/paired_tests.txt, raw replies in r1e2/paired_raw.txt)
| arm | file (r1e2/cands/) | eval | dev net | gross Sharpe | turnover | gross | active | thirds |
|---|---|---|---|---|---|---|---|---|
| A  EMA 2.5 + burst leg, gross 1 (control) | fullA_ema.py | E000082 | 3.694711 | 4.7273 | 0.2810 | 1.0000 | 1.0 | 3.507 / 4.576 / 3.035 |
| A at half-life 1.5 | fullA_ema_hl150.py | E000086 | 3.642092 | 4.8241 | 0.3195 | 1.0000 | 1.0 | 3.366 / 4.699 / 2.917 |
| A at half-life 4 | fullA_ema_hl400.py | E000087 | 3.610693 | 4.5377 | 0.2530 | 1.0000 | 1.0 | 3.437 / 4.455 / 2.967 |
| D  band 0.50 on EMA(1), neutral, burst leg separate | fullD_band.py | E000083 | 3.762598 | 4.5877 | 0.2142 | 0.9103 | 1.0 | 3.484 / 4.572 / 3.268 |
| AsD  A at D's daily size (red-team c) | fullA_sizedD.py | E000085 | 3.714759 | 4.7523 | 0.2617 | 0.9103 | 1.0 | 3.503 / 4.597 / 3.078 |
| A07  A, ordinary gross 0.7 | fullA_ema_g070.py | E000092 | 3.891214 | 4.9354 | 0.2211 | 0.7168 | 1.0 | 3.719 / 4.735 / 3.243 |
| D07  D, ordinary target gross 0.7 | fullD_band_g070.py | E000088 | 3.943576 | 4.7911 | 0.1755 | 0.6543 | 0.9973 | 3.683 / 4.710 / 3.461 |
| AsD07  A at D07's daily size | fullA_sizedD_g070.py | E000089 | 3.896222 | 4.9417 | 0.2088 | 0.6543 | 0.9973 | 3.700 / 4.730 / 3.280 |
Cost multiples 0x/1x/2x/3x: A 4.7273 3.6947 2.6154 1.5148 | D 4.5877 3.7626 2.8831 1.9732 | AsD 4.7523 3.7148 2.6230 1.5045 |
A07 4.9354 3.8912 2.7660 1.5951 | D07 4.7911 3.9436 3.0056 2.0101 | AsD07 4.9417 3.8962 2.7575 1.5641.
State check: D's turnover implied by its returned weights 0.214155875371 = evaluator 0.214155875371; _slow_book equals
the evaluator's book on the 1416 non-burst days to 1.4e-17; replay == evaluator daily series, max abs diff 0.00e+00,
for A, D, AsD, A07, D07, AsD07 at every cost multiple (r1e2/t04_pairs_check.txt).

KILL RULE of M000065 (D against A, gross 1), paired sharpe_diff_test:
- clause 1, actual cost rate, by third: -0.0236 (z -0.16), -0.0049 (z -0.04), +0.2331 (z +1.67): ahead in ONE of
  three thirds -> FAILS (the rule asks for two). Whole period: +0.0679, se 0.0716, z +0.95. D / A - 1 = +1.84%.
- clause 2, twice the cost rate: +0.2678, se 0.0696, z +3.85 -> passes.
=> M000065 is KILLED on the full carrier by its own rule (clause 1). No rescue. Prediction check: the solver said
   +0.7% to +1.2% at 1x and +14% to +15% at 2x for this arm; measured +1.84% (+1.29% at equal size) and +10.2%.
   My own expectation (+2% to +5%, kill rule passes with p 0.6) was too high; the solver's number was closer.
RED TEAM: (a) control bracketed: 1.5 -> 3.6421, 2.5 -> 3.6947, 4 -> 3.6107 (A vs 1.5: +0.053, z 0.98; A vs 4: +0.084,
  z 1.53); per-leg grid in the replica has its optimum at (2.5, 2.5). (b) lead from cost: D vs A at 0x -0.140
  (z -1.90), 1x +0.068 (z 0.95), 2x +0.268 (z 3.85), 3x +0.459 (z 6.75). (c) same amount of book: AsD vs A +0.020
  (z 0.86): 30% of D's lead at 1x is its smaller ordinary book (0.905 on ordinary days); D vs AsD: 1x +0.048 (z 0.69;
  thirds -0.019, -0.025, +0.190), 2x +0.260 (z 3.81). D / AsD - 1 = +1.29%, under M000011's own 1.5% margin too.
  (d) not too good.
TWO LEAPS TOGETHER (pre-planned 2x2 on one forecast, my half-lives): sizing on the EMA book A07 vs A +0.197 (z 5.71;
  thirds z 3.70, 3.08, 3.19) = +5.32% (Q4 said +4.5% to +7%, formula +6.3%); sizing on the banded book D07 vs D +0.181
  (z 5.17) = +4.81%; band on the sized book D07 vs A07 +0.052 (z 0.77; thirds -0.036, -0.025, +0.218), at equal size
  D07 vs AsD07 +0.047 (z 0.73); at 2x +0.240 (z 3.61) and +0.248 (z 3.83).
MERGING: A (full carrier) vs P (product carrier alone, E000027): +0.710, se 0.242, z 2.94; thirds +0.61, +0.94, +0.56.

### What B.1 posted meanwhile (read in full: M000073 74 75 81 83; reading budget now 12 of 12 used)
- B.1 ran the SAME 2x2 on the merged forecast with its EMA control at half-lives 2 (f03) and 2.75 (product):
  EMA 3.681 (E000063), EMA two-level 3.877 (E000065), band 3.763 (E000090), band two-level 3.945 (E000091).
  E000090 is my arm D to the last digit (3.7625983349052863; B.1 used my band code M000054 and M000065's layout).
  B.1: band +0.082 (z 1.05; thirds +0.022, -0.038, +0.259) unsized, +0.068 (z 0.92) sized; sizing +0.196 / +0.183.
- So the sizing on the merged carrier and "the two leaps add" are B.1's results (M000074, M000083): I cite them and
  do not re-post them. What only my runs add: (1) the kill-rule verdict of M000065 against the BEST EMA (bracketed
  scan): against B.1's 2/2.75 control the band is ahead in two thirds (+0.022 in the first), against the best
  EMA in one (-0.024): the verdict of clause 1 flips with 0.014 Sharpe of control tuning; (2) the equal-size control;
  (3) paired tests at 0x to 3x; (4) the solver at the merged regime (B.1 noted 0.50 had not been re-solved: it is
  0.474 analytic, 0.45 to 0.50 on simulated paths).
- Neither seat has taken a merged book to selection yet (B.1: "not brought to selection" for both banded books).

### Finalist decision (before any selection look)
Pre-registered rule: band fails, sizing passes -> the control arm at 0.7 = r1e2/cands/fullA_ema_g070.py (E000092,
3.891214). It is a behaviour twin of B.1's two-level merged book (E000065, correlation 0.99878). I check the board for a
selection look of a twin by B.1 right before spending mine.
