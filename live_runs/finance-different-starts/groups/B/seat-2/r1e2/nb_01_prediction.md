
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
