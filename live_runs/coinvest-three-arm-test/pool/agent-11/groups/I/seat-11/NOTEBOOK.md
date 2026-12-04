# NOTEBOOK seat I.11 (independent arm, round 1, stage "ind")

Angle: published predictors versus the historical average.

## What I took from the reading (before any data)

Problem: P(loss) per deal, negative Brier, walk-forward by quarter. Incumbent = running loss rate
(dev -0.2133). Dev = years 5-14 (374 deals); selection = 12 later years, coarse bucket 0.00667, 2 looks.
`fit(train)` gets the whole public table (outcomes yrs 0-14): on dev that is in-sample, on selection
it is legitimate (scored deals after year 19, 570 outcomes at fit, 577 known at first selection quarter).
So the selection-time candidate is "fit on 570 outcomes + notes", and the honest dev test of any
estimation is walk-forward from `history` only.

Release bar: paired test clustered by decision year, about 1.8 SE, gain > 0.002.
Control: outcomes random at the incumbent rate -> any noise in my probabilities costs mean[(q-r)^2].

Field notes (three methods):
1. Haircut schedule: note's log-odds slope times a multiplier (large controlled samples 0.75-0.9;
   narrower/other population half that; small/uncontrolled/survey 0.25-0.5, zero when z<2; N06 zero).
2. Conservative constant slopes + sign clamps: fixed tilts added to logit of the running loss rate;
   gain proportional to d(2b-d); a learned slope clamped between 0 and the note's value.
3. Equal-weight combination of one-signal forecasts (multiplies each slope by 1/k).
Cautions: noise penalty ~0.21*k/n per free slope; N06 is look-ahead (add_ons unknown at decision);
few selection looks; base-rate timing has thin evidence (3 non-overlapping windows).

Research notes (odds ratios): N01 response_days 1.5/doubling (ref 6d); N02 syndicate 2.5/doubling
(n=64); N03 prior quartile 2.2 bottom vs top (3 steps); N04 first-time sponsor 0.7 (growth sample);
N05 leverage 1.5/turn (3 sectors); N06 add_ons (unusable); N07 entry premium 1.4 per 25% over sector
median; N08 rollover 0.8 per 10 pts (survey); N09 no request 0.65 vs 6-day answer; N10 decide window
1.4 per halving (uncontrolled); N11 deal/fund 1.6 per 5 pts between 10% and 20%; N12 GP commitment
0.45 per doubling (n=48).

## Plan (written before computing)

E0. Data audit offline (not an eval): one-signal logit fits on the 570 known outcomes, each note's
    slope vs fitted slope and sign on both halves; correlations between signals; missingness.
E1. Notes at face value as fixed tilts on the running base rate (control: expect over-extreme).
E2. Notes with the haircut schedule (field notes method 1+2).
E3. Equal-weight combination (method 3).
E4. Walk-forward learned slopes clamped between 0 and the note's value.
E5. Fit-on-train shrunk logistic with note priors (the selection-time form); dev in-sample so judge
    it by its walk-forward twin.
Change of mind: if face-value notes beat haircut notes, the notes are not inflated here; if the
clamped learned slopes do not beat fixed haircut slopes walk-forward, estimate nothing.

## Audit 1 (audit1.py -> audit1.txt): one-signal logit fits, 570 known outcomes

Loss rate known 0.3140. Yearly loss rate swings 0.16-0.48 (year effect is large: 0.167, 0.364, 0.429,
0.231, 0.450, 0.226, 0.476, 0.162, ...). About 38 deals a year.
Missing: response_days 32%, prior quartile 22%, customer_concentration 43%, ceo_tenure 12%, rollover 6.5%.

Note slope vs one-signal fit (note scale; fit (se)):
- N01 resp days/doubling: note +0.405, fit +0.185 (0.113)   right sign, about half
- N02 syndicate/doubling: note +0.916, fit +0.380 (0.100)   right sign, 0.41x, z 3.8
- N03 bottom vs top quartile: note +0.788, fit +0.659 (0.292) holds
- N04 first-time: note -0.357, fit +0.368 (0.202)  WRONG SIGN here (first-time 0.375 vs established 0.293)
- N05 leverage/turn: note +0.405, fit +0.246 (0.091); sectors 1,4,6: +0.497 (0.158); others +0.110 (0.114);
  halves +0.030 / +0.505 (unstable)
- N07 entry premium per 25%: note +0.336, fit +0.332 (0.094) holds at face value
- N08 rollover/10pt: note -0.223, fit +0.035 (0.051)  nothing here
- N09 no request: note -0.431, fit -0.632 (0.205) holds (joint with N01: -0.604)
- N10 per halving of window: note +0.336, fit +0.232 (0.120); halves +0.388 / +0.006 (unstable; uncontrolled note)
- N11 deal/fund 10-20%: note +0.470, fit -0.019 (0.247)  not visible, but only ~100 deals above 10%
- N12 gp commitment/doubling: note -0.799, fit -0.396 (0.107) right sign, half, z 3.7

Reading: the haircut schedule's ordering is roughly right (large controlled samples N07, N03, N09 hold;
small-sample N02, N12 about half; survey N08 nil; other-population N04 sign flips), except N11 (large
controlled sample, nothing visible) and N01 (large sample, half).
Next: multivariate fit (are one-signal slopes confounded?), non-note signals, sponsor effect, year effect.

## Audit 2 (audit2.py -> audit2.txt): joint fit of the 11 note signals, other fields, structure

Joint logit, 570 outcomes (LR 61.54 on 11 df). slope (se) | note:
N01 +0.118 (0.134) | +0.405 ; N02 +0.369 (0.113) | +0.916 ; N03 +0.558 (0.308) | +0.788 ;
N04 +0.532 (0.276) | -0.357 [first-time vs top quartile; wrong sign] ; N05 +0.180 (0.099) | +0.405 ;
N07 +0.290 (0.104) | +0.336 ; N08 +0.032 (0.055) | -0.223 ; N09 -0.556 (0.223) | -0.431 ;
N10 -0.006 (0.150) | +0.336 [vanishes under controls: corr with N01 +0.454, with N02 +0.344] ;
N11 -0.020 (0.260) | +0.470 ; N12 -0.423 (0.113) | -0.799.
Correlations: N05~N07 +0.280, N03~N04 -0.560 (by construction), N04~N09 -0.225.
Other fields added one at a time: none reaches z 2 except leverage x sectors{1,4,6} +0.433 (0.206),
LR 4.55 (N05's own sample sectors). Sector dummies LR 13.55 on 7 df (sector 3 -1.35 vs sector 0).
Year dummies LR 26.63 on 14 df; variance of yearly loss rates 0.01021 vs binomial 0.00576:
a common year shock exists; it is not forecastable at decision time (outcomes lag 5 years).
Sponsor: 96 sponsors, median 4 deals; within-sponsor residual cross-product 0.00785 (small).

Design consequence: a candidate that learns from `history` alone is walk-forward on dev AND already
holds 577 outcomes at the first selection quarter, so `fit` is not needed. Form: logit of loss =
intercept + sum b_j x_j with b_j = MAP under a prior centred on the haircut note slope. Prior centre
must come from notes + schedule only (I have now seen all 570 outcomes; a prior centre picked from
the audit would make the dev walk-forward score flattering).

## Audit 3 (audit3.py -> audit3.txt): the continuous outcome, sponsor record

log multiple (570): mean 0.305, sd 0.704, skew 0.183, excess kurtosis 1.337, unimodal, no break at 0.
OLS of log multiple on the 11 note signals: R2 0.1497; t-stats N03 -4.06, N12 +3.88, N07 -3.76,
N02 -3.45, N04 -2.85, N09 +2.65, N01 -1.83, N05 -1.60; N08 -0.92, N10 -0.57, N11 -0.38.
Same signs as the logit on loss, t-stats as large or larger (N03: 4.06 vs logit z 1.81).
Ratio logit slope / OLS slope ranges 1.6-4.0 (2.6 expected for one latent index with normal noise);
not distinguishable from one index given the logit standard errors.
Sponsor's own past loss rate (shrunk): slope negative, z -0.4 to -0.8: no usable sponsor record.
log1p(deals the sponsor has offered so far): +0.273 (0.116), LR 5.67 (not from any note; not used).
Year effects in log multiple: R2 0.1497 -> 0.1959 with year dummies.

Decision: start inside the angle (E1-E3 fixed tilts, a priori), then learned slopes under the
note prior (MAP), then test the clamp. The continuous outcome is a possible later extension for
the learning step only (it is outside the notes); try it once if budget allows.

## Candidate template (body.py + make.py)
Features on each note's own scale (N01 asked*log2(days/6), N09 no request, N02 log2(n/2),
N03 (q-2.5)/3 for established, N04 first-time, N05 leverage, N07 log(premium)/log(1.25),
N08 rollover/10, N10 -log2(days/15), N11 clip(ratio,.10,.20) in 5-pt steps, N12 log2(gp/2)).
Centred on all deals offered so far (history + current quarter). Guards: NaN -> centre,
standardised features clipped to +-4, output clipped to [0.01, 0.99].

## E1-E3 (a priori, fixed tilts; no slope estimated)

Incumbent on dev = -0.2170766 (mean of unit scores in the host's E000002; the -0.2133 in `SW state`
is the selection-split figure). Paired differences from the evaluator's per-deal files (cmp.py,
cmp_e1e3.txt), standard error from yearly sums:
- E1 face value   E000004  score -0.212729  vs incumbent +0.004347 (se 0.016146, t 0.27); cal slope 0.442
- E2 haircut      E000005  score -0.198789  vs incumbent +0.018288 (se 0.008816, t 2.07); cal slope 0.811
- E3 equal weight E000006  score -0.213268  vs incumbent +0.003808 (se 0.000795, t 4.79)
All three claims of the field notes hold on dev: face value earns almost nothing (twice too
extreme), the schedule's haircut earns the gain, the equal-weight average keeps 21% of it
(notes' arithmetic: about 17%). E2 by year: gain in 8 of 10 years; first half +0.0291, second +0.0064.

## E4-E5 (slopes learned from history under the note prior)

- E4 MAP, prior N(haircut slope, 0.15^2) per SD of signal, no clamp: E000007 score -0.199207;
  vs incumbent +0.017869 (se 0.009229); vs E2 -0.000419 (se 0.001629); halves -0.0018 / +0.0011.
- E5 same, slopes clamped to [0, note face value]: E000008 score -0.198793; vs incumbent +0.018284
  (se 0.008995); vs E2 -0.000004 (se 0.001028); halves -0.0009 / +0.0010.
Reading: on dev (17 to ~370 known outcomes) learning adds nothing to the fixed haircut slopes; the
clamp removes most of the early cost. Back-of-envelope from audit 2: joint-fit slopes differ from the
haircut slopes by RMS 0.12 per SD, of which 0.10 is the fit's own standard error -> the schedule is
close to what 570 outcomes can tell; expected gain from learning at 577+ outcomes is about 0.001.
(posted M000001 face value, M000002 haircut, M000003 equal-weight dead end)

Next: audit 4 - is there anything outside the notes (non-linear effects of other fields, sponsor
record on the continuous outcome)? Flag only what survives a Bonferroni threshold.

## Audit 4 (audit4.py -> audit4.txt): what is left outside the notes

Residual of log multiple after note signals + year dummies, quartile-bin F-tests, 25 fields:
nothing passes Bonferroni (p < 0.0017). Smallest: sector p 0.0084, ebitda_margin p 0.0314,
employees p 0.0778. Leverage x N05's sectors: p 0.3456 on log multiple (logit z was 2.1) -> not
supported by the stronger outcome; leave N05 unsplit. Sponsor record: p 0.94 / 0.66; log1p(count of
sponsor's offers) p 0.54 (the logit LR 5.67 in audit 3 was noise). Nothing outside the notes is used.
One latent index: logit of loss on the OLS index of log multiple (2 parameters) loglik -326.040 vs
all 11 signals free -323.936: LR 4.21 on 10 df; index coefficient -2.715 (1/logistic scale of the
OLS residual = 2.76). So loss = [log multiple < 0] with a logistic-like noise around ONE index: the
continuous outcome estimates the same slopes with smaller errors.
Latent-implied log-odds slopes (OLS x 2.715): N01 +0.195, N02 +0.296, N03 +0.956, N05 +0.122,
N07 +0.296, N08 +0.041, N09 -0.443, N10 +0.065, N11 +0.079, N12 -0.339 -> haircut slopes are within
about 1.5 se of these except N08 (prior -0.084 vs +0.041, se 0.043).

E6 plan: same prior and clamp as E5, slopes learned from log multiple with a logistic-noise
location-scale likelihood (concave), intercept still fitted to the known binary outcomes.
Adopt only if it shows a gain over E2/E5 on dev; otherwise the simplest candidate stands.

## E6 (continuous outcome)
E6 latent MAP + clamp: E000009 score -0.199010; vs E5 -0.000217 (se 0.000688); vs E2 -0.000221
(se 0.000884). No gain -> not adopted. Posted M000004 (E4 dead end), M000005 (E5), M000006 (E6 dead end).

Arithmetic from evaluator numbers only: with gain(k) = k*A - k^2*B for a global multiplier k on the
haircut slopes, E2 (k=1, +0.018288) and E3 (k=1/11, +0.003808) give A 0.04425, B 0.02596: best k
0.85, worth +0.0006 more than k=1. The schedule's overall scale is right on dev.

WORRY (red-team): E2's gain is +0.0291 in years 5-9 and +0.0064 in years 10-14. Early dev the
incumbent's base rate is badly off (17 outcomes). Is the early gain deal-level signal or a base-rate
side effect of my intercept? On selection the base rate is stable, so only deal-level signal counts.
Tests: (a) per-year mean probability, mine vs incumbent (no score); (b) eval with the tilts shuffled
among the deals of each quarter.

## Red-team look 1 (meanp.py, drift.py -> meanp_e2.txt, drift.txt): is the gain a base-rate effect?

E2's yearly mean probability differs from the incumbent's by -0.063 to +0.052 (year 12: 0.371 vs
0.319, realised 0.179 -> the worst year). Cause: the mix of deals differs by year (yearly mean of the
haircut tilt has sd 0.1514; 0.1269 expected from sampling 39 deals), not a trend (sum of tilt trends
about +0.002 a year). Yearly logit loss rate on yearly mean tilt: slope +0.561 (se 0.917), so the
level part is neither confirmed nor refuted (15 years). Signals with year-level shifts: N01
(between-year share 0.054, p 0.0018), N03 (trend +0.0086/yr, t 4.36), N04 (first-time share falls
from ~0.3 to 0.08 in years 17-19). Kept the global centring: it is what the fixed-slope model implies
and there is no trend that would bias the level on later years.
Still to run: tilts shuffled within the quarter (eval).

## Slopes the learned candidates would hold at the first selection quarter (slopes.py -> slopes.txt)

Note scale; order n01 n09 n02 n03 n04 n05 n07 n08 n10 n11 n12
haircut          +0.335 -0.355 +0.344 +0.650 -0.147 +0.167 +0.278 -0.084 +0.126 +0.388 -0.299
unpenalised fit  +0.118 -0.554 +0.369 +0.559 +0.253 +0.180 +0.290 +0.032 -0.006 -0.002 -0.423
E5 (sd .15,face) +0.182 -0.431 +0.343 +0.587 +0.000 +0.178 +0.280 -0.001 +0.019 +0.141 -0.393
The schedule matches the fit closely on N02, N05, N07 (and N03, N09, N12 within one se); the table
contradicts it on N08 (latent t 2.9 against the haircut value), N04 (sign), and is 1.5 se below on
N01, N11. Chi-square of (latent-implied - haircut) over 11 slopes: 17.7 (p about 0.09).
Rough risk arithmetic (per-slope: w^2*se^2 + (1-w)^2*err^2, Brier = 0.046 x sum): with true squared
schedule error about 0.04 (mostly N08), a normal prior of sd 0.15 gains nothing at 577 outcomes
(noise on the good slopes eats the N08 fix); sd 0.05-0.10 gains about 0.0005. So: learn only in
the conservative direction.

E7 plan: as E5 but the box is [0, haircut slope] instead of [0, face value]: a learned slope may
only shrink from the note's conservative constant toward zero, never exceed it. Good slopes sit at
the cap (no upward noise); slopes the table contradicts (N04, N08, N10, N11, N01) shrink.
Then E8: red-team shuffle of E7's probabilities within each quarter.

## E7-E9 (capped learning, red-team controls)

- E7 MAP sd 0.15, box [0, haircut]: E000010 score -0.198990; vs incumbent +0.018087 (se 0.008465,
  t 2.14); vs E2 -0.000201 (se 0.001150; years 5-9 -0.001916, years 10-14 +0.001687); vs E5 -0.000197.
- E8 shuffle control (E7's probabilities dealt at random within each quarter): E000011 score
  -0.217222; vs incumbent -0.000146 (se 0.006554). The gain is gone.
- E9 level control (every deal gets the quarter's mean of E7's probabilities): E000012 score
  -0.213263; vs incumbent +0.003814 (se 0.003667, t 1.04; years 5-9 +0.0079, years 10-14 -0.0007).
  E7 minus E9 (the deal-level part): +0.014273 (se 0.005638, t 2.53; halves +0.0193 / +0.0087).
Reading: of E7's +0.0181, +0.0143 is deal-level ranking by the notes and +0.0038 is the quarter's
level (mix of deals; not significant). On later years expect the deal-level part.

DECISION on the finalist: E7's behaviour. Dev cannot separate E2 / E5 / E7 (all within 0.0004,
paired se 0.001). Reason for E7 over E2: at 577+ known outcomes the table contradicts the schedule
on N08 (and the sign of N04); E7 lets the table shrink exactly those slopes and can never push a
slope beyond its conservative constant or across zero. Cost if the schedule is right everywhere:
about 0.001 (my arithmetic, not an evaluator number). This is a judgment call, flagged as such.
Final file: cand_final.py = E7 with dead code paths removed and a fallback to the fixed haircut
slopes if a fit fails; must reproduce E000010 deal for deal.

## Risk analysis for the two free choices (risk.py -> risk.txt); finalist changed accordingly

Not a score: expected squared probability error (x 1e4) at the state of the first selection quarter,
over the posterior of the logistic model given the 570 outcomes, for beliefs s0 about how far the
schedule may be off (per SD of signal). Regret against the best design per belief:
  belief s0               0.030  0.050  0.075  0.100  0.150  0.250
  fixed haircut (E2)       0.00   4.08  11.76  21.03  36.12  51.33
  sd 0.075 box [0,face]    5.08   1.61   0.06   1.81   7.65  14.82
  sd 0.100 box [0,face]   10.56   5.06   1.03   0.74   3.90   8.75
  sd 0.150 box [0,haircut] 17.68  11.16   5.75   4.14   5.55   8.67   (= E7)
  sd 0.150 box [0,face]   20.75  12.68   5.46   2.51   2.19   3.99   (= E5)
My belief: s0 about 0.06-0.10 (the fit's deviations from the schedule exceed their sampling error
only a little: latent chi-square 17.7 on 11 df, mostly N08). In that range sd 0.10 with the notes'
own box [0, face value] has the lowest worst-case regret (at most 0.0005 for s0 in 0.05-0.15);
E7 gives up 0.0004-0.0011 and the fixed slopes 0.0004-0.0036.
FINALIST = prior N(haircut slope, 0.10^2), box [0, note's face value], refit every quarter.
Dev cannot confirm this choice (E2/E5/E7 differ by 0.0002 with paired se 0.001); it rests on the
arithmetic above. Flag it as such in the result message.

## Finalist on dev
cand_final.py (prior sd 0.10, box [0, face]): E000014, cand b02330a90e7a, dev score -0.198023;
vs incumbent +0.019053 (se 0.008853, t 2.15; halves +0.028949 / +0.008157); vs E2 +0.000765
(se 0.000757, t 1.01; halves -0.000167 / +0.001791); vs the level-only control E9 +0.015239
(se 0.006089, t 2.50). Same file checked by same.py against the generated variant (max abs
difference 0) and by stress.py (48-quarter replay with 1028 known outcomes: 0.3 s, all usable).
(E000013 was the first cleaned copy = E7, sd 0.15 box [0, haircut]; superseded as finalist.)
Dev evaluations used: 11 (E000004-E000014). Next: one selection look with cand_final.py.

## Selection look and close (round 1, stage ind)

Selection: E000015, cand b02330a90e7a (cand_final.py), coarse score -0.1932977423 against the
incumbent's -0.2132940604 (bucket step 0.0067); beats_incumbent_by_one_paired_se true; 480 deals;
health ok. One look used of two; the second was not taken.
Finalist message: M000012. Other messages: M000001 face value, M000002 fixed haircut, M000003
equal-weight (dead end), M000004 learned no clamp (dead end), M000005 learned face box, M000006
continuous outcome (dead end), M000007 capped at haircut, M000008 shuffle control, M000009 level
control, M000010 audit of the notes (fact), M000011 risk calculation (fact).

What I tried: 11 dev evaluations (E000004-E000014), 1 selection look (E000015).
What I learned:
- The field notes' three claims hold on dev: face value earns almost nothing (+0.0043, t 0.27,
  twice too extreme); the haircut schedule earns +0.0183 (t 2.07) with no slope estimated; the
  equal-weight average keeps a fifth (+0.0038).
- Nothing learned from history is separable from the fixed haircut slopes on dev (all within
  0.0008, paired se about 0.001): not the logistic refit, not the clamp, not the continuous outcome.
- About four fifths of the dev gain is ranking within the quarter; a fifth is the quarter's level.
- Nothing outside the notes passed a Bonferroni test on the public table.
Where the code is: cand_final.py (finalist); body.py + make.py generate every other variant
(cand_e*.py); audit1-4.py, drift.py, slopes.py, risk.py are the offline analyses; cmp.py compares
two evaluations deal by deal from the ledger's per-deal files; smoke.py/same.py/stress.py are checks.

What I could not check:
- Whether refitting beats fixed haircut slopes once 577+ outcomes are known: dev stops at ~370.
- Whether the level part of the gain (mix of deals in a quarter) is real: slope +0.561 (se 0.917).
- Whether N11 and N01 are as large as their notes say: the table is 1.5 se below both.
- Whether the leverage effect lives only in N05's three sectors: logit z 2.1, log multiple p 0.35.
- The host's random-outcome control and re-execution: not mine to run.
- The single permutation control is one draw (a random permutation keeps about one deal per quarter).
The assumption the conclusion leans on most: that the slopes of the notes' signals are the same
after year 19 as in years 0-14.
What I would do next: nothing more on selection; if more rounds existed, a paired dev test of the
prior width on a longer history is impossible here, so the next step would be the confirmation slice.
