# Seat B.2 notebook

## Round 1, stage r1e1 (blind draft) - opened

Seat directory was empty when this agent started (no earlier notebook, nothing to resume from).

### Brief in one paragraph
First test of conjecture M000011 (no-trade band beats the best EMA on the same forecast), on the
group's f01-free forecast: slow = 5.8 x demeaned(f07*f10); on burst days (cross-sectional sd of f05
above 3) add 4.9 x demeaned f05. Both arms scale the target to gross 1.
Arm A = causal EMA of the slow forecast at its best half-life + one-day burst leg.
Arm B = per asset w <- w + sign(d) * max(|d| - h, 0), d = target - w, target includes the burst day,
h = (solver half-width for my regime) x cross-sectional sd of the slow target.
KILL RULE (the conjecture's own): dead if B is not at least 1.5% above A in dev net Sharpe.
No f01 in any form, no signal built from past returns.

### Read so far
- CONSTITUTION.md, TOOLS.md, explorer.md, charter-r1.md, PROBLEM.md, CANDIDATE.md
- M000011, M000006, M000005, M000002 (reading budget 4 of 12 used)
- synthesist leap2_scalar_control.py / .txt, scratch/x18_paired2.py / .out.txt
- incumbent candidates/ed42f8a4f1e8/strategy.py (rank of f03, gross 1, no smoothing)

### Plan (written before any computation)
0. Regime numbers from the public dev file (private, not scores): cross-sectional sd of the slow
   forecast in bp -> c = 10 / sd; phi from the IC decay in M000006 (0.027, 0.026, 0.021, 0.014 at
   lags 0, 1, 5, 10) and from the autocorrelation of the product itself.
1. Copy the solver into this directory (original untouched), run it at my (phi, c). WRITE DOWN the
   half-width and the predicted gain of band over best EMA BEFORE any evaluation.
2. Private replica of the evaluator arithmetic: scan EMA half-lives for arm A (must bracket the
   optimum), build arm B at the solver's h. Replica numbers are never posted as scores.
3. Dev eval of arm A (best half-life) and arm B (solver h). Paired test on the daily series
   (sharpe_diff_test). Verdict by the kill rule. Post result or dead_end with both eval ids.
4. Red-team: (a) EMA optimum bracketed, (b) lead grows with cost (0x, 1x, 2x), (c) same amount of
   book (gross, active_fraction, turnover), (d) too-good tripwire (more than about twice predicted).
5. One finalist to selection: B if it survived kill rule + red team, A otherwise.

What would change my mind: B below A + 1.5% -> dead_end, no rescue with more parameters.

### Step 0 done: regime of my forecast (s00_regime.py -> s00_regime.txt; forecast only, no returns)
- cross-sectional sd of F = 5.8 * demeaned(f07*f10): mean 5.541 bp (median 5.416, pooled 5.703)
  -> c = 10 / 5.541 = 1.805 (1.75 to 1.85 by the other two definitions). I use c = 1.80.
- persistence: pooled time-series acf of F is 0.9414 at lag 1 and 0.94 per lag at every lag up to
  10 (0.9393 at 21): a clean AR(1). IC decay (M000006) fitted through the origin: 0.9375 (lags
  1, 5, 10), 0.9406 (1, 2, 3, 5, 10), 0.9207 (with lag 21). I use phi = 0.94.
- shape: F is NOT Gaussian (product of two near-Gaussian AR(1)): excess kurtosis 8.3,
  E|F|/sd = 0.648 against 0.798. The solver assumes a Gaussian AR(1); I therefore also ran the
  rule comparison on a simulated product-of-two-AR(1) path with the same acf.
- gross-1 slow target F/sum|F|: cross-sectional sd per day mean 0.03734 (p05 0.0328, p95 0.0431);
  untreated slow book turns over 0.380 a day.
- burst days: 84; xs sd of 4.9*f05 is 48.5 bp = 9.3 x the slow forecast's; the slow leg is 9.5% of
  the gross-1 target's gross on a burst day; the burst target is 1.40 (L1) away from the slow one.

### Step 1 done: my regime through the solver (model computation, no data)
Copy of the solver: leap2_scalar_control.py (sha256 identical to the synthesist's, not edited).
Driver with wider grids: s01_solver_myregime.py -> s01_solver_phi<phi>_c<c>.txt.
Check: at (0.94, 0.75) the driver reproduces the synthesist's table (untreated 0.792, best EMA
0.864 at half-life 1.5, best band 0.883, optimal 0.883).
At (phi 0.94, c 1.80):
- optimal no-trade interval: a=0: [-0.45, +0.45]; a=1: [+0.42, +1.32] -> centre 0.87*a, half-width
  0.45; as a band centred on the target itself that is 0.45/0.87 = 0.517.
- simulated Gaussian path: untreated keeps 0.501, best EMA (half-life 3) 0.743, best constant band
  centred on the target (h = 0.50) 0.7875, optimal policy 0.7875.
- simulated product-shaped path: best EMA (half-life 3) 0.761, best band (h = 0.50) 0.803.
- neighbours: c 1.5: +5.0% / +4.4% ; c 2.1: +7.1% / +6.2% ; phi 0.92: +7.8% / +7.0% ;
  phi 0.96: +4.3% / +3.8% (Gaussian / product path).

### PREDICTION, written before any run of either arm (replica or evaluator)
Arm B is fixed by this, not tuned: h = 0.50 x the cross-sectional sd of the gross-1 slow target
(a causal expanding mean of that sd over the days seen so far; about 0.0187 per asset), band
centred on the target, target raw (no smoothing) and including the burst day, state = the
evaluator's book.
- (P1) the number the test is compared with: band over best EMA = +6.0% (Gaussian path), +5.5%
  (product-shaped path), for a slow leg alone at a fixed scale. For the whole test book I expect
  less, about +4% to +5%: my back-of-envelope for burst days at this half-width is that one band is
  about neutral there (it saves about 17 bp of the round trip's cost and gives up about 19 bp of
  the roughly 60 bp burst-day gross return), so the slow-leg gain is diluted by the slow leg's
  share of net P&L (about three quarters). KILL below +1.5%. TRIPWIRE "too good" above about +12%
  (twice the solver's number).
- (P2) best EMA half-life near 3 days (solver: 3, with 2 and 4 within 1%).
- (P3) the two rules re-priced at 0, 1, 2, 3 times the cost rate: band lead +2.0% / +2.6% at 0x,
  +6.0% / +5.5% at 1x, +12.4% / +9.8% at 2x, +24% / +17% at 3x (Gaussian / product path). So in
  this regime the solver expects a small lead already before costs (the best EMA, half-life 3,
  lags more than the band does) and a lead that grows with the cost rate.
- (P4) turnover per unit of gross on the slow leg: 0.12-0.13 a day for the EMA, 0.10-0.11 for the
  band.
- (P5) the banded book's gross is 0.92 (Gaussian) to 1.01 (product path) of the target's: about
  the same amount of book; active_fraction 1.0 for both.
- (P6) half-width at 2/3 and 1.5 x the solver's: +3.5% / +3.7% and +3.3% / +3.0% over the best
  EMA: both still ahead, both below the solver's own half-width.

### Step 2 done: candidates and private replica (NOT scores; files s02_scan_arms.txt, s03_decompose.txt)
Files: armA_ema.py (control), armB_band.py (leap, H_REL 0.50), armC_band_overlay.py (band on the
slow target + separate one-day burst leg), armA_sizedB.py (red-team c: arm A's weights at arm B's
daily gross), replica.py (drives a candidate FILE day by day and applies PROBLEM.md's arithmetic).
What the replica says, to be confirmed or contradicted by the evaluator:
- arm A: best half-life 2.75 on a grid 0..24 (2.5 and 3 within 0.001); interior.
- arm B at the pre-registered 0.50: about +1.5% over the best A: on the kill threshold, a quarter
  of the prediction; negative in the first third; behind A before costs, ahead at 1x, 2x, 3x.
- state check passes in the replica: |_book - evaluator-normalised weights| <= 4e-17 and the
  turnover implied by the state equals the arithmetic's to 12 digits.
- cold start (first call at day 1000, whole history, empty book): arm A's weights identical to a
  start at day 0; arm B's book converges to the day-0 book (L1 gap 0.49, 0.17, 0.07, 0.014,
  0.0002 after 0, 5, 10, 20, 40 days).
- why B falls short of the solver: (i) on a burst day the band holds a gross of 0.75 and gives up a
  third of the burst-day gross return; (ii) the evaluator's demeaning turns every net band move
  into a trade in all 40 assets (+11% turnover; +16% on the slow leg alone); (iii) the best EMA
  loses less gross alpha than an AR(1) target implies (the EMA keeps 0.81 of the untreated gross
  Sharpe of the slow leg, the solver said 0.74-0.76).
- slow leg alone (the solver's own setting): band 0.50 over best EMA about +2.7% (solver: +5.5 to
  +6.0%); arm C over A about +2.7%; arm B against arm C about -1.2% (prediction (b) has the wrong
  sign here); A at B's daily size about -5% against A, so B's smaller book is a handicap, not
  the source of its lead.
- each leg alone is positive in all three thirds (carrier and burst leg): the stop rule is not met.

### Evaluation plan (4 experiments)
X1 first test: armA_ema.py (half-life 2.75) and armB_band.py (0.50); paired sharpe_diff_test.
X2 red-team (a): arm A at half-lives 1.5 and 5 on the evaluator (bracket on both sides).
X3 red-team (c): armA_sizedB.py.
X4 only if B survives X1: arm C, and arm B at H_REL 1/3 and 0.75.

### X1 FIRST TEST - done (evaluator numbers; replies in evals/, daily series in series/)
- arm A armA_ema.py (half-life 2.75): E000027, dev net 2.98457657721256, gross Sharpe 3.9005,
  turnover 0.2749, gross 1.0, active 1.0, thirds 2.896 / 3.641 / 2.475.
- arm B armB_band.py (H_REL 0.50): E000029, dev net 3.0306858986300695, gross Sharpe 3.6870,
  turnover 0.18022265287660863 (= state-implied 0.180222652877 of the replica), gross 0.9386,
  active 1.0, thirds 2.759 / 3.843 / 2.577.
- B / A - 1 = +1.54%. Kill rule (dead below +1.5%): PASSED BY 0.04 percentage points.
  Prediction was +5.5 to +6.0% (slow leg) / +4 to +5% (whole book): observed is about a quarter.
- paired sharpe_diff_test (paired_E000029_vs_E000027.txt): delta +0.0461, se 0.1233, z 0.37,
  p 0.355; thirds -0.137 (z -0.57), +0.202 (z 0.92), +0.102 (z 0.54). Not distinguishable from 0.
- cost multiples 0x/1x/2x/3x: A 3.9005 / 2.9846 / 2.0334 / 1.0684; B 3.6870 / 3.0307 / 2.3642 /
  1.6909 -> B -5.5%, +1.5%, +16.3%, +58.3%.
- the replica reproduced both evaluator scores to the digits printed (2.9846, 3.0307).
- posted: M000023 (fact: the prediction, solver at my regime), M000024 (result: the first test).

### X2-X6 done (all dev; replies in evals/, one line each via compact_eval.py; paired tests in paired_all.txt)
| arm | file | eval | dev net | turnover | gross | note |
|---|---|---|---|---|---|---|
| A EMA 2.75 + burst leg | armA_ema.py | E000027 | 2.984577 | 0.2749 | 1.0000 | control |
| A EMA 1.5 | variants/armA_ema_hl150.py | E000036 | 2.936069 | 0.3161 | 1.0000 | bracket below |
| A EMA 5 | variants/armA_ema_hl500.py | E000037 | 2.917607 | 0.2438 | 1.0000 | bracket above |
| B one band 0.50 | armB_band.py | E000029 | 3.030686 | 0.1802 | 0.9386 | the leap, pre-registered |
| B one band 1/3 | variants/armB_band_h033.py | E000040 | 2.943574 | 0.2340 | 0.9528 | 2/3 of solver h |
| B one band 0.75 | variants/armB_band_h075.py | E000041 | 3.034577 | 0.1270 | 0.9164 | 1.5 x solver h; active 0.9987 |
| A at B's daily size | armA_sizedB.py | E000038 | 2.835367 | 0.2437 | 0.9386 | red-team (c) |
| C band on slow + burst leg | armC_band_overlay.py | E000039 | 3.066194 | 0.2616 | 0.9663 | prediction (a) |
| slow-only EMA 2.5 | variants/armA_ema_slowonly_hl250.py | E000042 | 2.493773 | 0.1429 | 1.0000 | solver's own setting |
| slow-only band 0.50 | variants/armB_band_slowonly_h050.py | E000043 | 2.561164 | 0.1259 | 0.9639 | solver's own setting |
| Bn dollar-neutral band 0.50 | armB_band_neutral.py | E000044 | 3.079264 | 0.1661 | 0.9318 | found after the test |
| incumbent (cached) | candidates/ed42f8a4f1e8 | E000047 | 0.267111 | 0.4231 | 1.0000 | thirds 0.240 / 1.129 / -0.561 |

Paired sharpe_diff_test (delta, se, z): B vs A +0.046, 0.123, 0.37 | C vs A +0.082, 0.097, 0.85 |
B vs C -0.036, 0.075, -0.48 | slow band vs slow EMA +0.067, 0.099, 0.68 | B vs A-at-B's-size +0.195,
0.128, 1.53 | A-at-B's-size vs A -0.149, 0.029, -5.2 | B 0.75 vs A +0.050, 0.153, 0.33 |
B 1/3 vs A -0.041, 0.116, -0.35 | Bn vs B +0.049, 0.025, 1.95 | Bn vs A +0.095, 0.120, 0.79.

Reading:
- kill rule passed by the letter only (+1.54% against +1.5%); no band-against-EMA difference
  reaches one and a half standard errors except B against the sizing control (1.53).
- prediction (a) (band on the slow leg): +2.7% both in the whole book (C vs A) and on the slow leg
  alone; the solver said +5.5 to +6.0%.
- prediction (b) (one band incl. burst days): -1.2% against C. Wrong sign. On burst days the
  unified band holds 0.754 gross and gives up about 1780 bp of gross return over the 164 burst and
  day-after days while saving about 1220 bp of cost.
- half-width: 1/3 -> -1.4%, 0.50 -> +1.5%, 0.75 -> +1.7% against A. No interior maximum at the
  solver's value; narrow band is behind the EMA.
- red-team: (a) EMA bracketed on the evaluator; (b) lead absent before costs (-5.5%), grows with
  cost; (c) B holds less book (0.9386), and that is a handicap: A at B's size is -5.0% (z -5.2);
  (d) not too good.
- dollar-neutral band (common shift delta so that the moves sum to zero; no parameter):
  +1.60% over B (z 1.95), +3.17% over A (z 0.79). The evaluator's demeaning was adding 11% to the
  band's turnover (16% on the slow leg alone).
- replica == evaluator: daily net series identical (max abs difference 0.00e+00) for A, B, C, Bn,
  A-at-B's-size (s05_daytype.txt).
- posted: M000046 (result: red-team), M000047 (result: prediction (a), arm C and slow leg alone).

### SELECTION - one look used
Finalist = arm B as pre-registered (armB_band.py, cand b81d6817f22a), because the brief names it
when the kill rule and the red-team are passed. E000048: coarse selection score 1.6835465002
(bucket step 0.8418), health ok, beats_incumbent_by_one_paired_se true. Second look NOT used.
Bn (the dollar-neutral band) was NOT brought: it was written after the first test.

### Paired tests at other cost rates (s06_cost_multiples.txt; replay re-priced, equal to the
### evaluator's own Sharpe at every multiple to six digits)
B vs A: 0x -0.214 (z -1.73) | 1x +0.046 (z 0.37) | 2x +0.331 (z 2.55) | 3x +0.623 (z 4.35).
Bn vs A: -0.216 (-1.79) | +0.095 (0.79) | +0.431 (3.40) | +0.775 (5.51).
C vs A: +0.062 (0.64) | +0.082 (0.85) | +0.098 (1.02) | +0.111 (1.16).
B vs C: -0.276 (-3.72) | -0.036 (-0.48) | +0.233 (2.73) | +0.512 (4.86).
The one band and the EMA cross near the actual cost rate. Caveat: the EMA was tuned at 1x.

### Messages posted this stage (14; the last two, M000064 and M000065, are described under X7 below)
M000023 fact      the prediction: solver at phi 0.94, c 1.80 (h 0.50; band over best EMA +5.5 to +6.0%)
M000024 result    FIRST TEST: B 3.0307 (E000029) vs A 2.9846 (E000027): +1.54%, z 0.37; kill rule passed by 0.04 pt
M000046 result    red-team (a)-(d); sizing control E000038 (A at B's daily gross): -5.0% vs A, B +6.9% over it
M000047 result    prediction (a): arm C +2.73% over A (z 0.85); slow leg alone band +2.70% over EMA (z 0.68)
M000051 dead_end  prediction (b): one band incl. burst days is 1.16% BELOW band + separate burst leg
M000052 result    half-width 1/3, 0.50, 0.75: -1.37%, +1.54%, +1.68% against A; no maximum at the solver's value
M000053 result    dollar-neutral band E000044: +1.60% over B (z 1.95), +3.17% over A (z 0.79)
M000054 method    armB_band_neutral.py: common-shift band step + evaluator-mirroring state, cold start
M000059 fact      net return and variance by type of day (burst / day after / other), all arms, by third
M000060 result    SELECTION look of arm B: E000048, coarse 1.6835, beats incumbent by one paired se
M000062 fact      paired tests at 0x, 1x, 2x, 3x cost
M000063 question  what decides a leap whose predicted gain is below the paired se of dev (assumption stated)

### X7 (added last): the untreated slow leg on the evaluator
variants/armA_ema_slowonly_hl000.py -> E000052: gross Sharpe 3.0855, net 1.7548, turnover 0.3800.
Share of the untreated gross Sharpe kept after costs: untreated 0.569, best EMA 0.808 (E000042),
band 0.830 (E000043); the solver said 0.501/0.558, 0.743/0.761, 0.7875/0.803. Before costs the EMA
keeps 0.972 and the band 0.980 (solver 0.914 and 0.93): lagging costs about a third of what the AR(1)
model charges. This replaces the "replica only" caveat further down for that number.
Posted: M000064 (result). Then M000065 (conjecture for the exchange stage, confidence 0.55).

### Private lead for the exchange stage (scratch/, replica only, NOT scores, nothing of it posted as a number)
scratch/armD_band_on_ema.py = arm C's layout (band on the slow book, separate burst leg) + dollar-neutral
band + the slow forecast smoothed with a half-life PRE_HL before the band. scratch/x01_lead_band_on_ema.txt
has the replay of PRE_HL 0, 1, 2 (and the plain band at 1). It points the same way as M000065. Because the
replay equals the evaluator exactly, running it on dev will only reproduce that file: the open question is
held-out behaviour, so fix PRE_HL = 1 and the kill rule of M000065 BEFORE evaluating, and do not scan.

### Counts
Dev evaluations: 13 in the ledger (12 of my own candidates + the incumbent, cached from E000001):
E000027 29 36 37 38 39 40 41 42 43 44 47 52. That is more than the brief's "about 4 experiments"
(7 experiments: first test, bracket, sizing control, step-3 variants, slow leg alone, dollar-neutral
band, untreated slow leg).
Selection looks: 1 (E000048) of the 2 the host allows per stage (the charter allows 1). Reading budget: 5 of 12.
Messages: 14 (M000023 24 46 47 51 52 53 54 59 60 62 63 64 65).

### What I learned (one paragraph)
On this forecast the band is not the +5.5 to +6.0% the scalar solver promises. It is about +2.7%
on the slow leg (half the prediction, within one paired se of both zero and the prediction) and
it LOSES about 1.2% when the burst day is put inside the same band, because a gross-1 target is
no larger on a burst day and the band then gives up a third of the burst-day return. The letter
of the kill rule was passed by 0.04 points; statistically the first test is undecided at the
actual cost rate and decided in the band's favour at twice the cost rate. Two things the scalar
model leaves out were measured: the evaluator's demeaning (adds 11 to 16% to the band's turnover;
fixed without a parameter by a common shift, +1.6%, z 1.95) and the gross cap (binds on 229 days
for the full book, 319 for the slow leg alone). Third (confirmed on the evaluator by X7,
E000052): lagging the forecast costs about a third of the gross Sharpe an AR(1) target implies,
so the best EMA keeps 0.808 of the untreated gross Sharpe where the solver said 0.74-0.76; that
halves the band's predicted edge.

### What I could not check
- band against EMA at the actual cost rate: paired se 0.123 against a difference of 0.046; no
  held-out paired comparison exists (arm A was not taken to selection; the look is a bucket).
- whether the f07*f10 carrier still works after day 1499 (IC 0.003 in the last 250 dev days,
  M000006): the selection bucket (1.68 against dev 3.03) cannot separate decay from noise.
- WHY lagging is cheaper than the AR(1) model says (a fast component of the forecast that does
  not pay? an expected return smoother than the forecast?): measured (M000064), not explained.
- the combined construction of M000065 on the evaluator (smoothed target + neutral band +
  separate burst leg): replica only.
- a band set in forecast units (narrower on burst days), the dollar-neutral band with a separate
  burst leg, and the band at a fixed scale below gross 1 (no cap): not run.
- the 2x and 3x paired gaps against an EMA re-tuned for that cost rate (only half-life 5 at 2x:
  2.0629 against B's 2.3642).
- stability of f05's scale after dev: the burst test is a fixed threshold (3) on today's row.
- sensitivity to the slope ratio 5.8 : 4.9 and to the burst threshold: hard-coded, not varied.
- the placebo split (host only). The candidate reads no returns.
- what other seats found this round (blind stage).

### The assumption the conclusion leans on most
That the letter of the conjecture's kill rule decides: arm B counts as having survived because
3.0307 >= 1.015 x 2.9846, although the paired difference is 0.37 standard errors. With a
statistical rule the first test at the actual cost rate is undecided (question M000063).

### Next (exchange stage r1e2, for whoever holds this seat)
1. Read group B's round-1 messages (B.1: f03 carrier, sizing result M000010) and the answer to
   M000063 if there is one.
2. Build the group book on the full carrier (f03 + f07*f10): dollar-neutral band
   (_band_step in armB_band_neutral.py) on the SLOW book, burst leg SEPARATE for one day (arm C's
   layout, since prediction (b) failed), sized as B.1's result says (ordinary gross below 1 would
   also stop the cap from binding). Control: the same forecast with its best EMA.
3. Pre-register the comparison at 1x AND at 2x cost, and run the paired tests from the start.
4. Do not tune the half-width on dev: 0.50 and 0.75 are level, 1/3 is worse (M000052).

### How to re-run
uv run --no-project --python 3.12 --with numpy --with scipy python -I <script>   (from this directory)
s00_regime.py -> regime; s01_solver_myregime.py <phi> <c> -> solver; s02_scan_arms.py, s03_decompose.py,
s04_neutral_check.py -> private replica (NOT scores); extract_series.py <E...> then SW stats
sharpe_diff_test with {"@file": series/<E>.json}; s05_daytype.py and s06_cost_multiples.py are the
artifacts of M000059 and M000062 (do not overwrite them: the host stored their hashes; the same holds
for facts/F1_prediction_solver_at_my_regime.txt and armB_band_neutral.py). compact_eval.py prints one
line per saved evaluator reply in evals/. make_variants.py regenerates variants/ from the arm files.

---

## Round 1, stage r1e2 (exchange and build) - opened

Resumed from the r1e1 notebook above. No r1e2 evaluation existed in the ledger when this agent
started (14 evaluations, all stage r1e1), so nothing of this stage was half done.

### Orientation done
- Re-read CONSTITUTION.md, TOOLS.md, explorer.md, charter-r1.md, PROBLEM.md, CANDIDATE.md, this notebook.
- `bb search --channel B --round 1 --not-mine`: 10 headers, all B.1 (M000020 21 25 26 30 33 34 42 43 45).
  Headline from the headers alone (to be read in full before relying on it):
  B.1 control (2-day EMA of f03 + f05 burst days, gross 1) dev 2.516 (E000010); fixed-scale arm 2.740
  (E000011); two-level control (ordinary gross 0.7, burst gross 1) 2.777 (E000025) reproduces the whole
  gain; the gain keeps rising as ordinary gross falls (0.6 -> 2.842); B.1 selection look 1.68.

### Plan for this stage (about 4 dev experiments), written before any computation
Brief, step 5: the band on the group's full carrier (f03 + f07*f10), and the two leaps together.
My own conjecture M000065 (posted at the end of r1e1, p 0.55) is the thing to test:
a dollar-neutral band of half-width 0.50 around the slow target smoothed with ONE pre-fixed half-life
of 1 day, burst leg separate and sized as B.1's result says, against the same forecast under its best
EMA.
Y0 read B.1's messages in full (carrier definition, sizing result, emulate.py).
Y1 regime of the full carrier through the solver copy -> prediction written BEFORE either arm runs.
Y2 control arm: full carrier, best EMA (replica scan must bracket the optimum; confirm on evaluator).
Y3 leap arm: PRE_HL = 1, neutral band 0.50, separate burst leg. Paired test at 1x and 2x cost.
Y4 the two leaps together only if B.1's sizing result survived its own red team (headers say the
   two-level control reproduces the gain: read M000025/26/30 before deciding what "sizing" means).
What would change my mind: leap arm not ahead of the control by the kill rule fixed in M000065 ->
dead_end, finalist = the control arm on the full carrier.

### Y0 done: what the exchange gave me (7 of 12 full reads used: M000020 21 25 26 30 42 43; own messages re-read free)
- B.1 (f03 carrier, 2-day EMA, + f05 burst days): gross-1 control 2.516 (E000010); fixed K at ordinary gross 0.7
  2.740 (E000011, +8.9%, z 4.45); TWO-LEVEL control (ordinary days at a constant gross 0.7, burst days at gross 1)
  2.777 (E000025, +10.4%, z 6.87, positive in every third). The fixed K adds nothing over the two-level book
  (M000026, dead end). The gain keeps rising as the ordinary gross falls (0.6: 2.842), the formula m/(v+m^2) asks for
  0.195: the hard limit decides, not the formula. B.1 fixed 0.7 beforehand and asked the director (M000044) which form
  to carry. => "sized as B.1's result says" = two-level: ordinary gross 0.7, burst days at gross 1. I do not go below 0.7.
- Group A (headers only, free): the f01 books did NOT carry to selection (M000022: coarse 0.0; M000050: -0.84, the
  incumbent's bucket). Both group B books scored 1.68 there. So the f01-free line is the one standing; nothing of
  group A's is used here (no f01 in any form).
- Scout files (artifacts, read directly): f03 and f07*f10 are cross-sectionally uncorrelated (+0.021), so the
  univariate slopes add; joint slopes 5.05 and 5.70. IC of f03 lagged 0/1/2/3/5/10 days: 0.0246 0.0249 0.0239 0.0213
  0.0135 0.0102; EMA(1) of f03 has IC 0.0259 against 0.0246 raw.
- B.1 is, this stage, repeating the SIZING test (A / fixed K / two-level) on the merged carrier. My part is the BAND
  on the merged carrier and the two leaps together. I check the board for B.1's r1e2 posts before each sizing run.

### Y1 done: regime of the FULL carrier and the solver (no returns used; files r1e2/t00_regime_full.txt,
### r1e2/t01_solver_full_phi0.925_c1.32.txt)
Slow forecast S = 5.1 * demeaned(f03) + 5.8 * demeaned(f07*f10).
- cross-sectional sd of S: mean 7.565 bp -> c = 10 / 7.565 = 1.32 (the product leg alone: 1.80; f03 leg alone: 2.01).
- persistence: lag-1 autocorrelation 0.9249 (f03 leg 0.899, product leg 0.941; the mixture: phi drifts 0.925 -> 0.929
  from lag 1 to lag 21). Excess kurtosis 3.1. Untreated gross-1 book turns over 0.407 a day.
- gross-1 slow target: cross-sectional sd per day 0.0327 -> h = 0.50 x 0.0327 = 0.0163 per asset.
- solver at (phi 0.925, c 1.32): optimal no-trade interval a=0: [-0.42, +0.42], a=1: [+0.46, +1.29]: centre 0.875 a,
  half-width 0.415; as a band centred on the target itself 0.474. Best constant band on the simulated paths: 0.45
  (Gaussian) / 0.50 (mixture path with the two legs' shapes). So 0.50, the value fixed in M000065, is also the
  solver's value for this regime (grid step 0.05).
- solver, plain band 0.50 around the RAW target against the best EMA (half-life 2): +5.0% / +5.1% at 1x cost
  (Gaussian / mixture path); -0.6% / -0.3% at 0x; +13.8% / +13.7% at 2x; +29.8% / +29.0% at 3x.
- solver, THE ARM OF M000065 (band 0.50 around the EMA(1)-smoothed target) against the best EMA:
  +0.7% / +1.2% at 1x; -7.9% / -7.6% at 0x; +14.4% / +14.9% at 2x; +39% / +40% at 3x.
  In the AR(1) model pre-smoothing costs 4% at 1x (the model charges 7.5% of the alpha per day of lag).

### PRE-REGISTRATION for the full carrier, written BEFORE any run of any arm on it (replica or evaluator)
At this point nothing that uses returns has been run on the full carrier, by me. (B.1 may be running its own.)
Files (r1e2/cands/): fullA_ema.py (control), fullD_band.py (leap), fullA_sizedD.py (red-team c).
- CONTROL arm A: slow = 5.1*EMA(dm f03, HL_F03) + 5.8*EMA(dm f07*f10, HL_PROD), + 4.9*dm f05 on a burst day
  (xs sd of f05 > 3) for one day; ordinary days at gross G_ORD, burst days at gross 1. The half-lives are the best of
  a replica scan (single half-life AND per-leg grid; the control gets the better of the two), confirmed on the
  evaluator with a bracket on both sides.
- LEAP arm D (M000065 as posted, nothing scanned): PRE_HL = 1 on the whole slow forecast, dollar-neutral band,
  H_REL = 0.50, burst leg separate for one day. Slow book = module state, empty at the first call.
- SIZING for "the two leaps together": G_ORD = 0.7 (B.1's pre-registered value), in both arms.
KILL RULE of the band (M000065's own sentence): D is ahead of A in the paired sharpe_diff_test at the actual cost
  rate in at least two of three thirds, AND by more than two standard errors at twice the cost rate. Judged at
  G_ORD = 1 (the conjecture's setting). Fails -> dead_end, no rescue; finalist = control arm.
RED TEAM, fixed now: (a) control bracketed on the evaluator; (b) D's lead absent or small at 0x and growing with
  the cost rate; (c) SAME AMOUNT OF BOOK: fullA_sizedD.py (A's direction at D's daily ordinary gross): D must be
  ahead of it at 1x (delta > 0) and by z > 2 at 2x, otherwise D's lead is sizing (B.1's effect), not trading;
  (d) too good: D more than +10% over A at 1x (twice the solver's plain-band number).
KILL RULE of the sizing on the full carrier (B.1's / M000010's own): G_ORD 0.7 at least +1% over G_ORD 1 with
  active_fraction >= 0.9, in the same arm.
FINALIST rule (one selection look, charter rule 7): band passes and sizing passes -> D at 0.7; band fails and
  sizing passes -> A at 0.7; sizing fails -> the gross-1 arm that the band rule picks.

PREDICTIONS (numbers the tests are compared with):
- (Q1, solver) D over A at gross 1: +0.7% to +1.2% at 1x, +14% to +15% at 2x.
- (Q1', my own expectation, because r1e1 measured that lagging costs a third of what the AR(1) model charges,
  M000064, and that the plain band showed half of the solver's edge, M000047): D over A +2% to +5% at 1x (centre
  +3.5%), +8% to +15% at 2x; paired z at 1x below 1.5 (se about 0.10 to 0.12); paired z at 2x above 2.
  I expect the kill rule to PASS (p about 0.6). Falsifiers: D behind A at 1x in two thirds; z at 2x below 2.
- (Q2) D against the equal-gross control: smaller lead than against A (my guess: 0.5 to 1 point of D's lead is
  sizing, since D's ordinary gross will be about 0.95).
- (Q3) best single EMA half-life for the full carrier near 2 to 2.5 days (solver: 2; f03 flat 2 to 4; product 2.75).
- (Q4, sizing) written below after the replica of the CONTROL arm (two-state formula needs its m and v by kind of day).

### Y2 done: replica scan of the CONTROL arm only (r1e2/t02_scan_control.txt; NOT scores; leap arm not run yet)
- best single half-life 2.5 (2.0 and 3.0 within 0.5%); interior of the grid 0..8. Per-leg grid (HL_F03 x HL_PROD):
  optimum at (2.5, 2.5) too: a per-leg control is no stronger. CONTROL = HL_F03 = HL_PROD = 2.5. (Q3 held.)
  Evaluator bracket: 1.5 and 4.0.
- (Q4, SIZING PREDICTION, written before any 0.7 arm or the leap arm has been run anywhere) two-state formula on the
  control at gross 1 (replica): ordinary days m +7.29 bp, v 1608 bp^2; burst days m +47.2 bp, v 1291 bp^2;
  m/(v+m^2) ratio 3.06 -> the formula asks for ordinary gross 0.327 (B.1's f03 carrier: 0.195). Predicted gain of
  ordinary gross 0.7 over gross 1: +6.3% (by third +7.1%, +4.4%, +7.8%). B.1's two-level book delivered 0.89 of its
  formula's number, so I commit to +4.5% to +7% for the control arm (centre +5.6%), about the same for the leap
  arm (its ordinary gross moves from about 0.95 to about 0.67). Kill below +1% or active_fraction below 0.9.
  Falsifier of the formula's SIZE: a gain above +10% or below +3%.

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

### Messages posted in r1e2 so far
M000093 fact      solver at the merged carrier's regime (phi 0.925, c 1.32): half-width 0.474; the M000065 arm +0.7 to +1.2% at 1x
M000094 dead_end  M000065 on the merged carrier: fails clause 1 of its own kill rule against the best EMA (thirds -0.024, -0.005, +0.233)
(next) result     equal-size control E000085: 30% of the band's 1x lead is size; rule itself +1.29% (z 0.69); z 3.81 at 2x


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
