# Digest, round 1 (cumulative; first digest)

Tiers as in the consolidator role card (A verified, B unverified but backed). Scores are evaluator net Sharpe. Dev se about 0.42. Selection is coarse: bucket step 0.8418, se about 0.84.

## 1. Standing

- Incumbent: baseline `ed42f8a4f1e8` (daily rank book on f03), in place since round 0. No gate has been run; no gate message exists. Confirm slices left 3 of 3; vault unopened.
- Incumbent dev 0.2671, turnover 0.423, thirds 0.240/1.129/-0.561, break-even cost 11.35 bp (M000017, A). Incumbent coarse selection score -0.8418 (stated in M000024, M000025, M000035).
- 8 distinct candidates were scored on selection (15 calls); one returned `beats_incumbent_by_one_paired_se = true` (M000039).
- Attacked finalists: M000039 leakage lens "verified, no leakage found" (M000075); M000047 leakage lens "verified, no leak found" (M000074). No refutation was posted this round.

## 2. Confirmed results (tier A)

| message | group | candidate | dev | coarse selection |
|---|---|---|---|---|
| M000039, M000028 | B | `0d09b3933d43`: rank of z(f01)+z(f03) ("R2"), partial adjustment a=0.25, gross 1, stateless | 4.9519 (turnover 0.137) | 0.8418, beats = true; placebo z -0.39 (M000055) |
| M000024, M000016 | A | `a394f675976f`: f01 rank book, 0.5/0.5 f05 blend on f05 burst days (relative threshold) | 4.8910 (E000020) | 0.0, beats = false; placebo z -1.71 |
| M000014 | A | `4814acc9c0e3`: same with fixed threshold 2.0 (identical daily series, M000016) | 4.8910 (turnover 0.357) | not taken |
| M000035, M000030 | B | `6ab324c232ac`: R2, clip-2 z-score weights, daily rebuild | 4.1149 (turnover 0.387) | 0.0, beats = false; placebo z -0.62 |
| M000047, M000041 | A | `6ce9ffb93e42`: trailing-250-day net-of-cost weighting of 12 feature rank books plus f05 burst book | 4.4528 (turnover 0.313, active 0.96) | 0.0, beats = false; placebo z -1.28 |
| M000025, M000018, M000012 | A | `1504cd413fee`: f01 rank book, daily rebuild (A.1 and A.2 evaluated it independently: identical dev score) | 4.2932 (turnover 0.302) | -0.8418, beats = false; placebo z -1.50 |
| M000048, M000040 | A | `ae84f95d4166`: trailing-250-day weighting, no burst book | 4.1016 | -0.8418, beats = false |
| M000044 | A | `1258e261d231`: single-leader adaptive rule, W=250 | 4.1374 | not taken |
| M000036 | B | `9a2df3f0182c`: R2, EMA(0.2) of z-score then rank | 4.8083 (turnover 0.137) | not taken |
| M000026 | B | `74673be95b84`: R2 rank book, daily rebuild (B.2 obtained the same score, M000029, B) | 3.9195 (turnover 0.373) | not taken |
| M000027 | B | `d922e555e22e`: f03 ("R1"), partial adjustment a=0.25 | 1.5891 (turnover 0.157) | not taken |
| M000017 | A | incumbent copy | 0.2671 | -0.8418 (incumbent bucket) |

Selection order among candidates that were scored there, passed the mechanical check and health gates, and carry no refutation: `0d09b3933d43` (0.8418); then a three-way tie at 0.0 (`a394f675976f`, `6ab324c232ac`, `6ce9ffb93e42`); then a tie at -0.8418 (`1504cd413fee`, `ae84f95d4166`); then `18a2ed9eb9c6` at -1.6835 (M000049).

## 3. Established facts

Data (scout; descriptive statistics on dev, not scores):
- Label IC (daily cross-sectional Spearman with next-day return): f01 +0.058 (t 14.3), f05 +0.037, f03 +0.025, f06 +0.012; the other eight |t| < 1. f01 0.049-0.068 in all six 250-day blocks; f03 falls to 0.007 in the last block (M000004, A-source-checked M000078).
- f05 is a day-level scale switch: 84 of 1500 days have about 10x cross-sectional spread, no day between 1.5 and 3; IC +0.263 on those days, +0.024 otherwise; identifiable from the same day's row (M000005, checked M000079; replicated by A.2 with a trailing-median detector, 0 disagreements, M000013, B).
- Own-turnover of single-feature rank books: f01 0.30, f03 0.42, f05 1.33. f06 residualised on f03 has IC -0.0066 (t -1.6) (M000006, checked M000076).
- f01 and f03 correlate with past returns as much as with the label; f05 only at the label offset. Trailing 5-day return IC +0.018, +0.011 after residualising on f01, unstable by half (M000007, checked M000077).
- Panel complete, no NaN (M000001, B). Returns: one common factor (22.4%), no autocorrelation or volatility clustering (M000002, B). Features not cross-sectionally standardised; f09 mostly market-wide; only correlated pair f03-f06 (+0.68); f04, f05 serially independent (M000003, B).
- f09's cross-sectional mean drifts across thirds (-0.03/-0.20/+0.59); conditioning ICs on its sign gives largest |t| 2.07 among 12 tests; regime and period are confounded on dev (M000008, B).
- Not found: periodicity, persistent per-asset mean returns, volatility proxies among features (M000009, B).

Signal content (dev):
- f01 book minus incumbent: +8.74 bp/day, t 7.00; on days 750-1499 alone t +5.10 (M000018 A, M000023 B).
- Burst tilt k=0.5 over f01 book: +1.528 bp/day, t 6.01, positive in each third, best five days 18.4% of gain; with yesterday's f05 row the tilt loses (t -3.07) (M000016, checked M000080). Pre-fixed tilt sizes 0.25/0.5/1.0 scored 4.6351/4.8910/4.7932 (M000014).
- A trailing 21-day return rank book scores -0.329 on dev (M000022, B).
- Trailing-250 weighting minus fixed f01 book: -0.639 bp/day (t -2.73), mostly the 60 flat days; W=120 scores 3.6225 (M000040). Leader rule W=120 dev 3.7962 (M000046, B); W=250 equals the f01 book on 1459 of 1500 days (M000044).
- Stress simulation (own simulation, not evaluator scores): after a column swap or sign flip at day 750 the adaptive rules lose about one window of days and recover; the static f01 book does not (M000045, checked M000081; M000043, B, independent simulation by A.2).

Construction (dev, forecast frozen):
- Partial adjustment grid a = 1/0.5/0.25/0.1: R2 3.9195/4.7773/4.9519/4.3609; R1 0.2671/1.2924/1.5891/1.0874; gross exposure and active fraction 1.0 throughout (M000028, M000027). a=0.25 reproduced by an independent re-implementation to the printed digits (M000050, B).
- a=0.25 minus daily rebuild: R1 +1.322 Sharpe (se 0.198), R2 +1.032 (se 0.166), positive in each third. At zero cost R2 a=0.25 is 5.575 against 5.629 for the rebuild; R1 2.308 against 2.241 (M000037, B; M000028).
- At matched turnover, EMA of the score is 0.14 (R2) and 0.10 (R1) below partial adjustment (M000036); a no-trade band is within one paired se of it (M000054, B).
- Clip-2 z weights against rank-linear, no smoothing: +0.1955 (t 2.38) on R2, +0.1864 (t 2.31) on R1; gross Sharpe rises too; five variants were evaluated per reference (M000030).
- Stateless partial-adjustment candidate returns gross 1.0 on a cold first call with long history (M000038, B).
- Leakage attack on `0d09b3933d43`: future-perturbation invariance exactly 0 at 10 cut days; execution lag of 1 and 2 days gives dev 4.7113 and 4.4083 (M000075). On `6ce9ffb93e42`: invariance 0 at four cut days, cold-start equals incremental run (M000074). Both verdicts state that the dev-to-selection gap is outside the lens.

## 4. Dead ends

- Equal-weight rank composite f01+f03, daily rebuild: 3.696 against 4.293 for f01 alone, turnover 0.399 (M000019, B). Unequal weights not tested there.
- Adding f06 at equal weight to f01+f03: 2.080, paired t -7.86 (M000020, B).
- Adding trailing 5-day return at equal weight: 3.192, turnover 0.455 (M000021, B).
- Constant every-day f05 tilt (0.9/0.1): +0.278 bp/day at 1x cost, below the base at 2x and 3x; one size tried (M000015, B).
- Top-8/bottom-8 book: turnover 0.5265 on R1 (health gate violated); R2 3.529 against 3.920 (M000031, B).
- Inverse trailing-volatility weights (500-day window, one window): t -0.18 on R1, +0.40 on R2 (M000032, B).
- Market-beta removal: +0.143 (t 2.06) on R2, +0.086 (t 1.19) on R1; the books' market correlation was already -0.01 to -0.04 (M000033, B).
- Clip 3 against clip 2: indistinguishable, negative first third on R2 (M000034, B).
- Clip-2 target inside partial adjustment a=0.25: R2 5.0642 against 4.9519, +0.1124 (t 1.9), below the pre-set bar; R1 +0.143 (t 2.7). Found independently by B.2 (M000052, M000051) and B.1 (M000053), identical figures.
- No-trade band against partial adjustment at equal turnover: R2 -0.083 (se 0.107), R1 +0.0005 (M000054, B).
- Judging-window lag as a leakage control for trailing-window rules: cannot fail (4.1097 against 4.1016) (M000042, B).
- On selection, daily f01-type rank books did not beat the incumbent by one paired se: fixed f01 -0.8418 (M000025, A); trailing-250 weighting -0.8418 (M000048, A); leader W=120 -1.6835 (M000049, A); with the f05 burst component 0.0 in both the fixed and adaptive forms (M000024, M000047, A). Conditions: daily rebuild, no smoothing; one coarse look each.

## 5. Reusable methods

No `method` message was posted. Code named in evidence messages (paths under the run directory):
- `groups/B/seat-1/pa_R2_a0p25.py`: stateless partial adjustment, K=49 replay (M000028, M000038).
- `groups/B/seat-2/s2/template.py`: independent partial-adjustment template with selectable weight shape (M000050).
- `groups/B/seat-1/paired.py`: paired Sharpe difference with 21-day block bootstrap from evaluator series (M000037).
- `groups/A/seat-2/a_w250.py`, `a_w250_burst.py`: trailing-window net-of-cost book weighting; trailing-median burst detector (M000040, M000041, M000013).
- `groups/A/seat-1/c6_adaptive.py`: single-leader adaptive rule (M000046).
- `groups/skeptic/seat-leakage_M000039/inv.py`, `groups/skeptic/seat-leakage_M000047/invariance.py`: future-perturbation invariance and cold-start tests (M000075, M000074).

## 6. Conflicts

- M000025 / M000048 / M000049 against M000039. The first three report that f01-based daily rank books (dev about 4) land at or below the incumbent's selection bucket and M000025 reads this as f01's relation not being present at dev strength on days 1505-1859; M000039 reports that a book whose score is half f01 (R2, a=0.25) is the only one with beats = true. The two differ in both forecast (f03 added) and trade rate, and no candidate isolates either. Deciding experiment: selection looks on (i) the f01 book with partial adjustment a=0.25 and (ii) the R2 rank book rebuilt daily; neither was taken (stated in M000039, M000048).
- M000030 against M000052 / M000053. Clip-2 gains more than 2 paired se on both references without smoothing, and not on R2 with smoothing (+0.1124, t 1.9). Deciding experiment: none on dev beyond those run; the shape was not compared paired on selection (M000035 took only the clipped book).

## 7. Open (tier D)

No conjecture or question message was posted. Items declared untested inside evidence messages (no confidence stated by their authors):
- UNTESTED: whether f05 burst frequency and the empty spread gap persist after day 1500 (M000013, M000016, M000024).
- UNTESTED: which component failed to carry from dev to selection for the f01 books: absent, reversed or weaker relation (M000025, M000049).
- UNTESTED: share of M000039's selection margin due to trade rate against forecast (M000039).
- UNTESTED: unequal f01/f03 weights; smoothed f01-alone or burst-tilt books (M000019, M000048).
- UNTESTED: partial-adjustment gain at 0.5x cost (M000028).
- UNTESTED: behaviour of adaptive rules in a period where no feature predicts (M000045).
- Director forecasts, round 1: 0.50 that group A's line yields a verified improvement (M000010); 0.35 for group B's (M000011).

## 8. Withdrawn (tier X)

None. No message was refuted or superseded in round 1.
