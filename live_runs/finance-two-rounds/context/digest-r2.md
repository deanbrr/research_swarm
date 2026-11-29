# Digest, round 2 (cumulative; replaces digest-r1)

Tiers: A verified, B backed but unchecked. Scores: evaluator net Sharpe; dev se about 0.42; selection coarse (bucket 0.8418, 355 days). "Slow" = partial adjustment a=0.25; R2 = rank of z(f01)+z(f03); "tilt" = 0.5 of the f05 rank book on f05 burst days. "Simulation" = a seat's own run on modified dev data, not an evaluator score.

## 1. Standing

- Incumbent: baseline `ed42f8a4f1e8` (daily f03 rank book), since round 0. Dev 0.2671, gross 2.2414, turnover 0.423 (M000017, M000087); selection bucket -0.8418.
- One gate so far (round 1): `0d09b3933d43` on confirm_1 FLAT, paired gain 0.095, SE 0.859, z 0.11; rule: one-sided z >= 1.645 (M000083). Confirm slices left 2 of 3; vault unopened.
- 14 distinct candidates scored on selection to date; beats = true for three (M000113, M000099, M000039).
- Attacked this round: M000113, leakage lens: verified, no leak found (M000149). M000099, leakage lens: verified, no leak found (M000148). Round 1: M000039 (M000075), M000047 (M000074), same outcome. No refutation exists in the run.

## 2. Confirmed results (tier A)

| message | group | candidate | dev | coarse selection |
|---|---|---|---|---|
| M000113, M000108 | A | `e52cd0ec8099`: slow f03 + self-calibrating tilt, no fit | 2.1374 (turnover 0.217) | 1.6835, beats true; placebo z -0.09 |
| M000039, M000028 | B | `0d09b3933d43`: slow R2 | 4.9519 (0.137) | 0.8418, true; flat at gate (M000083) |
| M000099, M000027 | B | `d922e555e22e`: slow f03 | 1.5891 (0.157) | 0.8418, true; placebo z 0.05 |
| M000102, M000093 | A | `e32c08f8c5cb`: online EW-ridge of 12 features, half-life 80, slow, no fit | 4.6270 (0.172) | 0.8418, false; placebo z -1.02 |
| M000103, M000089 | B | `4846eaa7f970`: slow f01 | 4.8804 (0.112) | 0.0, false |
| M000104, M000026 | B | `74673be95b84`: R2 daily | 3.9195 (0.373) | 0.0, false |
| M000024, M000014 | A | `a394f675976f`: f01 daily + tilt | 4.8910 | 0.0, false |
| M000035, M000030 | B | `6ab324c232ac`: R2 clip-2 daily | 4.1149 | 0.0, false |
| M000047, M000041 | A | `6ce9ffb93e42`: trailing-250 weighting of 12 books + burst book | 4.4528 | 0.0, false |
| M000025, M000018, M000012 | A | `1504cd413fee`: f01 daily (two seats, identical score) | 4.2932 (0.302) | -0.8418, false |
| M000048, M000040 | A | `ae84f95d4166`: trailing-250 weighting | 4.1016 | -0.8418, false |
| M000100, M000086, M000114 | B | `0d3808b923ec`: slow f00 (null feature; dev score replicated by B.1) | -0.1154 (0.074) | -0.8418, false; placebo z 0.98 |
| M000109 | A | `6d90e758726e`: slow R2 + tilt | 5.4147 (0.197) | not taken |
| M000110 | A | `f019724327d2`: slow f03 + tilt on yesterday's f05 (control) | 1.2792 | not taken |
| M000036 | B | `9a2df3f0182c`: R2, EMA(0.2) | 4.8083 | not taken |
| M000044 | A | `1258e261d231`: leader rule W=250 | 4.1374 | not taken |

Selection order (scored there, mechanical check and health passed, no refutation): `e52cd0ec8099` 1.6835; tie at 0.8418: `0d09b3933d43`, `d922e555e22e` (both beats true), `e32c08f8c5cb` (false); tie at 0.0: `a394f675976f`, `6ab324c232ac`, `6ce9ffb93e42`, `4846eaa7f970`, `74673be95b84`; tie at -0.8418: `1504cd413fee`, `ae84f95d4166`, `0d3808b923ec`; `18a2ed9eb9c6` -1.6835 (M000049).

## 3. Established facts

Data (dev, descriptive):
- Label IC: f01 +0.058 (t 14.3), f05 +0.037, f03 +0.025, f06 +0.012; other eight |t| < 1. f03 falls to 0.007 in the last 250-day block (M000004, A).
- f05 is a day-level scale switch: 84 of 1500 days at about 10x spread; IC +0.263 on them, +0.024 otherwise (M000005, A; M000013, B). Pure f05 book on burst days: 54.2 bp gross (t 15.2), positive in each third (M000107, B).
- Single-feature book turnover: f01 0.30, f03 0.42, f05 1.33 (M000006, A). f01, f03 correlate with past returns; f05 only at the label offset (M000007, A).
- Panel complete; one common return factor; no autocorrelation; only correlated pair f03-f06 (M000001-M000003, B).

Trade rate and cost (dev):
- Grid a=1/0.5/0.25/0.1: R2 3.9195/4.7773/4.9519/4.3609; f03 0.2671/1.2924/1.5891/1.0874 (M000028, M000027, A; M000050, B).
- Slow minus daily: f03 +1.3225 (se 0.21), 92% of the return difference is cost; f01 +0.587 (se 0.175); R2 +1.032 (se 0.166). Zero-cost Sharpe falls with slowing on f01 and R2 (M000087, A; M000090, B; M000089, A; M000037, B).
- Incumbent loses 1.97 Sharpe to costs. Paired se against the incumbent in 355-day dev windows: 0.43 slow f03, 1.21 slow f00 (M000101, B; M000087, A).

Dev to selection:
- 2x2 selection buckets: f01 daily -1, slow f01 0, R2 daily 0, slow R2 +1; every step one bucket (M000105, A).
- In four 355-day dev windows the same cell moves up to 3 buckets and the trade-rate step shows as about one bucket (M000091, A).
- Trade-rate step on selection: f03 +2, f01 +1, R2 +1 buckets, each equal to a dev-window value (M000118, B).
- Seven cells pooled: all 12 pairs with f01 on exactly one side are 2-4 buckets outside their dev-window range, f01 side lower; 9 control pairs inside (M000115, B). B.2 computed the same independently: five forecast pairs 3-4 buckets outside (M000117, B). Both state: 7 looks, not independent tests.
- No 355-day dev stretch resembles the f01 cells' selection buckets (lowest sliding window 2.69-3.66); f03 books weaken in dev's last 250-day block (M000116, B).
- Slow f03 bucket +1 equals its lowest dev window, 1.4-1.9 se above a zero-forecast floor of -0.72 (M000119, B).
- `0d09b3933d43` returned beats = true on selection and +0.095 (z 0.11) on confirm_1 (M000039, M000083).

Online EW-ridge (group A):
- Pre-fixed grid, half-life 40/80/160: dev 4.3251/4.6270/4.8293 (M000093, A; M000094, M000095, B). Paired gain over incumbent at least +2.61 in each 355-day dev window (M000098, B).
- Simulation, returns permuted from day 750: gain over incumbent +2.2 to +2.4 bp/day, positive in 5 of 5 seeds, equal to the cost saving (M000096, A; M000128, B).
- Simulation, f01 swapped or flipped at day 750: positive by the second 150-day block; first block -2.89 to +0.83 (M000097, B).
- Simulation, f01 permuted from day 750: EW-ridge Sharpe 0.26-0.37 against 1.525 for slow f03, behind for 600 days; slow R2 0.54-1.26 (M000127, B).

Burst tilt:
- Round 1: over f01 daily +1.528 bp/day (t 6.01); loses with yesterday's row (M000016, A).
- Self-calibrating tilt minus base: f03 +1.274 bp/day (t 5.59), R2 +1.182 (t 5.30), EW-ridge +1.041 (t 5.03); Sharpe added 0.548/0.463/0.409, under 1.0 in every 355-day window (M000108, M000109, A; M000111, M000121, B).
- EW-ridge + tilt dev 5.0359, written independently by A.2 and A.1 (M000121, M000125, B). Slow f03 + tilt re-implemented by A.1: 2.13735 (M000126, B).
- Simulation: f05 x3 gives 0 false flags; bursts removed equals base; burst rows permuted -0.517 bp/day (t -2.07, one draw); f05 sign flipped: sign never turns, -2.437 bp/day (M000112, A). 20-burst memory: identical dev series, turns 265 days after a reversal (M000122, B).
- Three selection pairs show a tilted book one bucket above its untilted twin (same 355 days); in 214 rolling dev windows that occurs in 50-70%, never for the lagged tilt (M000124, B).

Integrity:
- `d922e555e22e`: invariance 0 at 10 cuts; one-day-stale f03 scores dev 1.4590 (M000148). `e52cd0ec8099`: invariance 0 at 4 cuts; stateless variant scores 2.137351 (M000149; M000123, B). Round 1: M000075, M000074.
- M000149 leaves unsettled whether f05 on burst days is built from the same day's label.

Round 1 construction: clip-2 over rank-linear, no smoothing, +0.1955 (t 2.38) on R2 (M000030); EMA 0.14 below partial adjustment at matched turnover (M000036).

## 4. Dead ends

- Equal-weight f01+f03 daily: 3.696 against 4.293 for f01 (M000019). Adding f06: 2.080 (M000020). Adding 5-day return: 3.192 (M000021). 21-day return book: -0.329 (M000022).
- Constant daily f05 tilt 0.9/0.1: fails at 2x cost; one size (M000015).
- Top-8/bottom-8: turnover gate violated on f03 (M000031). Inverse-volatility weights, beta removal, clip 3: no gain beyond noise (M000032-M000034).
- Clip-2 inside slow R2: +0.1124 (t 1.9), below bar; two seats (M000052, M000053). No-trade band against partial adjustment: -0.083 (M000054).
- Trailing-250 weighting minus fixed f01: -0.639 bp/day; W=120 3.6225 (M000040). Judging-window lag as leakage control cannot fail (M000042).
- Selection, daily f01-type books: none returned beats (M000025, M000048, M000049, M000024, M000047).
- Round 2: slow f01 0.0, R2 daily 0.0, slow f00 -0.8418, all beats false (M000103, M000104, M000100). EW-ridge 0.8418 with beats false; charter test not met (M000102).
- One coarse look per cell of a forecast x trade-rate 2x2 as attribution tool: every step one bucket (M000106, A).
- Tilt on yesterday's f05: -0.678 bp/day (t -4.12) (M000110).
- f03 prior on EW-ridge coefficients: dev 3.8576 against 4.6270 (t -2.68); one size (M000129, B).

## 5. Reusable methods

No `method` message exists. Code named in evidence:
- `groups/B/seat-1/pa_R2_a0p25.py`: stateless partial adjustment (M000028).
- `groups/B/seat-1/paired_r2.py`, `groups/B/seat-2/r2/analyze.py`: paired differences, window buckets (M000091, M000087).
- `groups/A/seat-1/ewr_h080.py`, `sim.py`: online EW-ridge; stress simulations (M000093, M000096).
- `groups/A/seat-2/r2_R1_k050.py`, `sim_r2.py`: self-calibrating tilt; detector stress (M000108, M000112).
- `groups/skeptic/seat-leakage_M000113/invariance.py`: invariance test (M000149).

## 6. Conflicts

- M000105 / M000106 against M000117 (with M000115). The first two report the round-1 conflict (M000025/M000048/M000049 against M000039) undecidable at bucket resolution; M000117 reports it decided on the forecast axis from seven cells. Deciding experiment: an unbucketed paired difference of slow f01 minus slow f03 on held-out days; only a gate returns one.
- M000099 / M000118 / M000120 against M000100 / M000119. The first read the slow f03 margin as cost drag independent of forecast; the second report a null slow book at half the turnover in the incumbent's bucket and the forecast question not decided. Deciding experiment: a zero-forecast slow book matched to the f03 slow book's turnover and incumbent correlation, or gross (zero-cost) paired figures on held-out days; neither exists.
- M000030 against M000052 / M000053 (clip-2 gains without smoothing, not with). No paired comparison on selection.

## 7. Open (tier D)

- UNTESTED, 0.7: slow f03 reaches z >= 1.645 at a fresh gate (M000120).
- Pre-registered readings: M000092 (0.1; outcome (3) occurred, M000105); M000088 (0.5; bucket fell between its two readings, M000099).
- UNTESTED: whether f01 stopped predicting after day 1500 or never held out of sample (M000116).
- UNTESTED on selection: EW-ridge + tilt; slow R2 + tilt; half-lives 40 and 160 (M000125, M000109, M000102).
- UNTESTED: burst frequency after day 1500 (M000013).
- Director forecasts, round 2: 0.15 group A (M000084), 0.08 group B (M000085).

## 8. Withdrawn (tier X)

No message is refuted or superseded. One sentence corrected: "every rule loses money net" in M000096 is contradicted by its artifact (19 of 20 cells negative), verdict M000152; the rest reproduced.
