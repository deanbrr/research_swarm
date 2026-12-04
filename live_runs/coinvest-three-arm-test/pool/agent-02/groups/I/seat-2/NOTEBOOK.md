# Notebook, seat I.2 (independent arm), round 1, stage "ind"

Angle: deal terms and sponsor record in buyouts.

## Orientation (from PROBLEM.md, CANDIDATE.md, FIELD_NOTES.md, RESEARCH_NOTES.md)

- Target: P(loss) per deal, score = negative Brier, incumbent = running loss rate of known outcomes.
  Incumbent dev score (state): -0.2132940604. Selection feedback bucket step 0.00667, 2 looks per stage.
- Public table: 773 deals years 0-19, outcomes for 570 (years 0-14). Dev = years 5-14 (374 deals).
- A history-only learner is walk-forward on dev (honest). `fit` adds nothing on selection (history
  there already holds the whole public table), so: NO fit(); learn from history each quarter.
- Dev starts with 17 known outcomes, ends with about 380; selection starts with 577. So priors matter
  a lot on dev and less on selection. Priors go into the code as numbers (from the notes).
- Deals of one decision year share five years: expect a year (cohort) effect that arrives 5 years late.

## What the notes say (to check on years 0-14)

RESEARCH_NOTES (odds ratios for a loss), with the FIELD_NOTES verdict:
- N01 response_days: 1.5 per doubling vs 6 days (n=2300, multivariate).
- N02 syndicate_breadth: 2.5 per doubling vs 2 (n=64, one investor) -> weak source.
- N03 prior quartile: 2.2 bottom vs top, equal steps (n=3100). FIELD: supported but smaller, bottom-heavy step.
- N04 first-time sponsor (quartile missing): 0.7 (410 minority growth deals). FIELD: confined to its setting; centre on no effect.
- N05 leverage: 1.5 per turn (880 buyouts in sectors 1, 4, 6). FIELD: only inside cyclical sectors; pooled turns do not separate losses.
- N06 add_ons: post-decision, not usable for the current deal.
- N07 entry_multiple / sector_median: 1.4 per 25% premium (n=2700, multivariate). FIELD: contradicted in sign by nearest real evidence -> prior centred on zero.
- N08 management_rollover: 0.8 per 10 points (survey, n=520).
- N09 response_days missing: 0.65 vs a 6-day answer (same data as N01).
- N10 days_to_decide: 1.4 per halving (n=1150, univariate, nothing held fixed) -> confounding suspected.
- N11 deal_to_fund_ratio: flat to 10%, 1.6 per 5 points up to 20% (n=2900, multivariate). FIELD: supported in direction.
- N12 gp_commitment: 0.45 per doubling (n=48) -> weak source.
FIELD extras: sponsor share of deal-outcome variance about 4% -> shrink sponsor record with prior weight >= 24 deals;
year-level leverage / sector multiple as credit-cycle level (15 points only); debt-to-value = leverage / entry_multiple.

## Plan (experiments; dev evals are limited to about 12)

Offline (data facts only, no scores): loss by year; each note's odds ratio on years 0-14 with CI, alone and jointly;
quartile shape (linear vs Q4 step vs missing); leverage in sectors 1,4,6 vs rest; fund share hinge; sponsor variance;
year variance; un-noted fields as a group (noise check).
Then dev evals, one change at a time:
 E1 base rate only with a prior (control for what a prior on the rate buys on dev).
 E2 Bayesian logistic, notes' priors as stated (all 11 usable notes).
 E3 same with field-notes corrections (N03 bottom-heavy, N04 centred on zero, N05 cyclical only, N07 centred on zero).
 E4.. sponsor record shrunk; year-level shift; drop/keep decisions suggested by E2/E3 diagnostics.
What would change my mind: if E2 >= E3, the field corrections do not hold in this world.

## Data facts 1 (explore1.py -> explore1.txt), years 0-14, 570 known, loss rate 0.314

- Year loss rates: 0.167 0.364 0.429 0.231 0.450 0.226 0.476 0.162 0.366 0.289 0.314 0.350 0.179 0.308 0.333
  (n 28-45 a year). Spread is larger than binomial (sd about 0.10 against 0.075 expected): a year effect, no visible trend.
  Year 0 is low (0.167): the incumbent starts dev from 17 outcomes of year 0 Q1, so a prior on the rate will help early on dev only.
- Univariate, by level / quintile (loss rate):
  syndicate_breadth: 1-5 about 0.22-0.32, 6+ 0.44-0.62 (top quintile 0.469).   -> N02 direction present
  gp_commitment quintiles 0.404 0.333 0.333 0.310 0.191.                        -> N12 direction present
  response_days quintiles 0.299 0.316 0.331 0.420 0.397, missing 0.227.         -> N01, N09 direction present
  prior quartile 1..4: 0.194 0.294 0.365 0.317, missing 0.375.                  -> top quartile low; NOT a bottom step; missing is HIGH (against N04)
  leverage quintiles 0.255 0.259 0.316 0.358 0.372.                             -> N05 direction, small
  rel price (em/smm) quintiles 0.228 0.289 0.246 0.395 0.412.                   -> N07 direction present (against the field note's sign reversal)
  days_to_decide quintiles 0.339 0.337 0.323 0.327 0.250.                       -> N10 weak
  deal_to_fund_ratio quintiles 0.342 0.319 0.291 0.302 0.316.                   -> N11 not visible in quintiles (top quintile is 0.10-0.40)
  management_rollover: no trend (0.343 0.222 0.330 0.391 0.318, missing 0.200). -> N08 not visible
  sector: 0.433 (software) .. 0.176 (business services); auction_rounds 0.268 0.317 0.365; region flat; fee_terms flat.
  debt_to_value quintiles 0.386 0.333 0.281 0.281 0.289 (falls: it is mostly 1/price).
- add_ons (post-decision): 0.589 at 0 down to 0 at 6+: strong but unknown at decision time.
- 106 sponsors, median 5 deals, max 64; 74 of 106 change prior quartile over time.

## Data facts 2 (explore2.py -> explore2.txt): the notes as logistic terms, years 0-14 (n=570)

Joint fit of all usable notes (log-odds per unit, se; claim in brackets). LR vs null 62.99 on 12 df.
- N01 log2(resp/6)        +0.099 se 0.135  [+0.405]  weaker here (2.3 se below the claim); alone +0.185
- N09 resp missing        -0.560 se 0.223  [-0.431]  holds
- N02 log2(synd/2)        +0.370 se 0.114  [+0.916]  direction holds, size about 40% of the claim
- N03 quartile linear     +0.544 se 0.308  [+0.788]  holds; dummies vs q1: q2 +0.55, q3 +0.87, q4 +0.65 -> step is at the TOP quartile,
                                                     not at the bottom (q4-only term +0.146 se 0.247). Field-note shape NOT supported.
- N04 quartile missing    +0.514 se 0.277 vs top quartile = about +0.24 vs the average established sponsor [-0.357]: sign against N04,
                                                     as the field note said (first-timers are not safer).
- N05 leverage            +0.175 se 0.099 pooled [+0.405]; split: cyclical sectors (1,4,6) +0.437 se 0.167, rest +0.015 se 0.125.
                                                     Field-note reading SUPPORTED: leverage counts inside the cyclical sectors only.
- N07 rel. price /25%     +0.291 se 0.104  [+0.336]  holds. Field note's sign reversal NOT supported here.
- N08 rollover /10pts     +0.031 se 0.054  [-0.223]  contradicted (4.7 se from the claim).
- N10 halvings of window  +0.015 se 0.151  [+0.336]  vanishes jointly (alone +0.232): it is correlated with resp (0.44) and synd (0.37).
- N11 fund-share hinge    +0.005 se 0.261  [+0.470]  not visible; only 117 deals above 10%, 29 above 15% (loss 9 of 29).
- N12 log2(gp/2)          -0.420 se 0.114  [-0.799]  direction holds, size about half the claim.
Decision: build the candidate as a Bayesian logistic model whose prior means are the notes' sizes (shrunk for weak sources)
and whose prior widths let about 100+ outcomes overrule them. Leverage enters split by sector group.

## Data facts 3 (explore3.py -> explore3.txt)

Core model = const + resp log2 + resp missing + synd log2 + quartile linear (missing at the middle) + quartile missing
+ leverage in cyclical sectors + relative price + gp log2. loglik -321.82 (null -354.71).
- Un-noted fields added one at a time: nothing above |z| 2 except sector 3 (business services) z=-2.77 and sector 0 z=+2.01
  picked after the fact; all 7 sector dummies LR 13.63 on 7 df. fee_terms=1 z=+1.82, auction_rounds z=+1.43. Region, adviser,
  board seats, site visits, data room, deck, age, employees, growth, margin, concentration, CEO tenure, rollover: |z| < 1.5.
  Window halvings z=+0.20 and fund-share hinge z=-0.03 given the core. Leverage outside cyclical sectors z=+0.15.
- Stability by block (0-4, 5-9, 10-14): gp -0.41 -0.58 -0.50 (stable); synd +0.46 +0.35 +0.23; rel price +0.17 +0.49 +0.24;
  lev in cyclical -0.05 +0.75 +0.68; resp log2 -0.01 +0.58 -0.19 (unstable); resp missing -0.69 -0.73 -0.21.
- Year effect: standardised yearly residuals sum of squares 24.64 on 15 years; best year sd about 0.3 on the logit scale
  (loglik gain 1.1: weak). Lag-1 autocorrelation of yearly residuals -0.465. Yearly residual against year-mean leverage +0.23,
  against year-mean sector multiple -0.37 (15 points): the credit-cycle shift of the field notes is NOT supported (wrong sign for price).
- Sponsor record known at decision time (211 of 570 deals have one): shrunk sponsor loss rate z between -0.46 and 0 for prior
  weights 4..48; residual-based record z < 0.4; sponsor loss rate years 0-9 vs 10-14 correlation -0.024 (17 sponsors).
  Sponsor over-dispersion 81.2 against 68. => sponsor loss record carries nothing here (field note: sponsor share about 4%: consistent).
  Curiosity: log(1 + sponsor's earlier offers) z=+2.37 given the core (one of about 40 looks; to be checked).
- The multiple: OLS of log multiple on the core has larger t for quartile (-4.01), rel price (-4.07), resp (-2.17) than the logit;
  within non-losses quartile t=-3.84: features move the upside too, so the multiple is not a pure location model of the loss.

## Data facts 4 (explore4.py -> explore4.txt)

- Sponsor activity given the core: log1p(earlier offers) z=+2.37; log1p(offers in the last 8 quarters) b=+0.489 se 0.162 z=+3.02,
  by block +0.715 / +0.393 / +0.628; first offer of a sponsor b=-0.692 z=-2.48 (but 27 sponsors "start" in year 0, a low-loss year).
  Sponsor 13 alone has 41 known deals with loss 0.463 against 0.308 expected: must re-test without it and with year dummies.
- Sector 3 is low in both halves (0.200, 0.138; expected about 0.31), sector 0 high in both (0.419, 0.448; expected 0.325).
- Signals in years 15-19 look like years 0-14 (fitted p mean 0.314, sd 0.151); quartile missing share falls to 0.123.
- Logit of loss on the OLS index of log multiple alone: loglik -324.27 against -321.82 for the 8-coefficient logit: the multiple
  carries the same index (LR 4.9 on 7 df), with larger t values. OLS residual kurtosis 4.75 (not normal), so calibrate by a logit step.
  => experiment: two-stage estimate (ridge OLS of log multiple -> one-variable logit) against the direct Bayesian logit.

## Data facts 5 (explore5.py -> explore5.txt): sponsor pace

- log1p(sponsor's offers in the last 8 quarters) given the core: +0.489 (z +3.02); with year dummies +0.447 (+2.57);
  without sponsor 13: +0.411 (+2.19); both: +0.364 (+1.81). Loss rate by that count: 0 -> 0.247 (n=162), 1 -> 0.329, 2 -> 0.355,
  3-4 -> 0.301, 5+ -> 0.432 (0.300 without sponsor 13). So mostly "no recent offer = fewer losses". First offer: -0.692 (z -2.48),
  -0.540 (-1.69) with year dummies. Found after about 45 looks: treat as a conjecture, test once on dev with a zero-centred prior.

## Candidate design (decided before the first eval)

One template (cand_template.py + build.py), variants differ only in the CFG block:
- history-only learner, refit every quarter: MAP logistic with Gaussian priors, Newton with backtracking, Laplace predictive
  p = expit(eta / sqrt(1 + pi v / 8)); probabilities clipped to [0.02, 0.98]; inputs clipped to the public ranges.
- every term centred on a typical deal, so the constant is the typical log-odds: prior logit(0.30) (PROBLEM.md: constant scores -0.21), sd 0.4.
Experiments:
 E1 constant only (prior on the rate)            -> what the rate prior buys on dev (not transferable to selection: 577 outcomes there)
 E2 notes as stated, sd = half the claim         -> N01 N02 N03 N04 N05(pooled) N07 N08 N09 N10 N11 N12
 E3 notes weighted by source + field notes       -> small samples shrunk (N02, N12), N04/N07 centred on 0, N05 cyclical only,
                                                    q4 step added, N08/N10 nearly off
 E4 E3 terms with priors centred on zero         -> what the prior means buy
 E5 two-stage estimate through the multiple      -> is the continuous outcome worth using
 E6/E7 sector effects (shrunk), sponsor pace     -> un-noted structure

## Dev evals (split train, walk-forward; incumbent on dev = E000002, series mean -0.217077)

Note: `state` shows -0.2132940604 under selection_feedback; the incumbent's dev series (E000002) has mean -0.217077. Paired
differences below come from the evaluator's per-deal series (compare.py), se from yearly sums (10 clusters).
- E000004 e1_rate (constant only, prior rate 0.30 sd 0.4): -0.21514; vs incumbent +0.00193 (se 0.00222, t +0.87), all of it in year 6.
  => the prior on the rate buys nothing measurable; everything below is the signals.
- E000005 e2_stated (11 notes as stated, sd = half the claim): -0.19763 (se 0.00861); auc 0.6821; calibration slope 0.785.
  vs incumbent +0.01944 (se 0.01500, t +1.30); years 5-9 +0.03399, years 10-14 +0.00342.
- E000006 e3_weighted (source-weighted + field notes): -0.19692 (se 0.00872); auc 0.6751; calibration slope 0.923.
  vs incumbent +0.02016 (se 0.01189, t +1.70); years 5-9 +0.03107, years 10-14 +0.00814. vs e2: +0.00071 (se 0.00408).
  By year vs incumbent: 5:-0.0011 6:+0.0914 7:+0.0115 8:+0.0445 9:+0.0008 10:-0.0122 11:+0.0312 12:-0.0459 13:+0.0224 14:+0.0288
- Reading: as-stated and weighted priors are indistinguishable in score (0.0007 apart, se 0.004); the as-stated one is over-confident
  (slope 0.785: N02 and N12 are stated at twice their size here). The paired se against the incumbent is dominated by the year:
  in a low-loss year (12: loss rate 0.179) any spread loses to a constant. Differences below about 0.004 cannot be resolved on dev.

## Data facts 6 (explore6.py -> explore6.txt): the same terms through the log multiple (OLS, implied log-odds = -2.78 b)

- core: resp +0.220 (se 0.101) | resp missing -0.471 (0.170) | synd +0.321 (0.084) | quartile +0.960 (0.240) | q missing +0.156 (0.182)
  | lev in cyclical +0.254 (0.125) | rel price +0.315 (0.077) | gp -0.353 (0.089). Standard errors about 0.7 of the logit's.
- N11 hinge +0.101 (0.209), N10 halvings +0.092 (0.118), N08 rollover +0.040 (0.044), leverage elsewhere +0.040 (0.099): all nil again.
- q4 step -0.404 (0.320) given the linear term: no bottom-heavy step. Field-note shape for N03 fails twice (loss and multiple).
- Sector dummies F(7,554) = 3.01 (p about 0.004): sector effects are real in the multiple; sector 0 +0.527 (0.249), sector 3 -0.521 (0.227).
- Year dummies F(14,547) = 2.11. Sponsor pace log1p(offers last 8q) +0.252 (0.126).
Decisions: (a) test the two-stage estimate (E5); (b) add shrunk sector effects (E6); (c) N11, N10, N08 keep their weak priors in
the test models but are candidates to drop from the finalist.
- E000007 e4_zero (E3 terms and widths, all prior means 0): -0.20506 (se 0.01131), auc 0.6223, slope 0.933.
  vs E3: -0.00814 (se 0.00576, t -1.41); years 5-9 -0.01726, years 10-14 +0.00191. vs incumbent +0.01202 (se 0.00670, t +1.80).
  => the notes' sizes are worth about 0.017 while outcomes are few (years 5-9: 17 to about 200 known) and nothing once about 200+ are known.
     On selection (577+ known) the prior means will matter little; the list of terms matters.
- E000008 e5_twostage (E3 priors, ridge OLS of log multiple -> one-slope logit): -0.19639 (se 0.00850), auc 0.6833, slope 0.930.
  vs E3: +0.00053 (se 0.00194, t +0.27); years 5-9 +0.00331, years 10-14 -0.00254. => no gain from the multiple; dead end, keep the direct logit.
- From the per-deal scores (byyear.py): E3's yearly mean probability runs 0.243 .. 0.378 and does not follow the yearly loss rate
  (corr -0.057 over 10 years); the paired loss in year 12 comes from a mean probability of 0.378 in a year that lost 0.179.
  Within every year E3 gives losses a higher mean probability than non-losses (gaps 0.009 .. 0.164).
Next: E6 = E3 + shrunk sector effects; E7 = E6 + sponsor pace; E8 = pruned finalist spec.
- E000009 e6_sector (E3 + eight sector effects, prior 0 sd 0.30): -0.19546 (se 0.00908), auc 0.6831, slope 0.943.
  vs E3 +0.00146 (se 0.00105, t +1.38), positive in 8 of 10 years (year 12 -0.0084). vs incumbent +0.02161 (se 0.01259, t +1.72).
- E000010 e7_pace (E6 + log1p(sponsor's offers in the previous 8 quarters), prior 0 sd 0.25): -0.19420 (se 0.00933), auc 0.6889, slope 0.963.
  vs E6 +0.00126 (se 0.00060, t +2.11), positive in 8 of 10 years; vs E3 +0.00272 (se 0.00152, t +1.79);
  vs incumbent +0.02287 (se 0.01281, t +1.79); years 5-9 +0.03444, years 10-14 +0.01014.
- Observation on the paired test: the zero-mean model (E4) has t +1.80 against the incumbent with a gain of only 0.0120, because
  its probabilities are less spread (sd 0.098 against 0.143). For p' = r + w (p - r) (r = incumbent's rate) the paired mean scales
  like w (2 w* - w) and its sd like w: a weight a little below the calibration optimum w* costs little score and steadies the test.
Decision for the finalist spec (E8): prune what did not survive the public-table check (N08 rollover, N10 window, N11 fund share,
leverage outside cyclical sectors, quartile-4 step); N07 back to the note's size (the field note's reversal failed here);
quartile linear 0.6 sd 0.3; keep sector effects and pace. E9 = E8 blended with the incumbent's rate (weight 0.85 on the model).
- E000011 e8_survivors (8 surviving notes + sectors + pace; N07 at the note's size, quartile 0.6, weak notes pruned): -0.18838
  (se 0.00879), auc 0.7168, slope 1.075. vs E7 +0.00582 (se 0.00193, t +3.02): years 5-9 +0.00734, 10-14 +0.00414, and
  years 12-14 -0.0004 -0.0006 +0.0008. CAUTION: the pruning and the two prior means were chosen on the public table, which holds
  the dev outcomes: this gain is partly in-sample and vanishes once about 300 outcomes are known. vs incumbent +0.02869 (se 0.01411, t +2.03).
- E000012 e9_blend85 (E8, probability = rate + 0.85 (p - rate), rate = incumbent's answer): -0.18977 (se 0.00888), slope 1.237.
  vs E8 -0.00139 (se 0.00205, t -0.68): years 5-9 -0.00395, years 10-14 +0.00143. vs incumbent +0.02731 (se 0.01209, t +2.26).
  => as predicted: a little mean given up (5%), paired se down 14%.
Next: E10 = E8 with leverage pooled over all sectors as N05 states (red-team of the one field-note idea in the finalist).
- E000013 e10_levpooled (E8 with leverage pooled over sectors, prior 0.405 sd 0.20 as N05 states): -0.19136 (se 0.00867), auc 0.7030.
  vs E8 -0.00298 (se 0.00136, t -2.19); years 5-9 -0.00321, years 10-14 -0.00272; negative in 6 of 10 years.
  => the field-note reading of N05 (leverage counts inside sectors 1, 4, 6 only) survives its red-team test.
- Calibration by block from the per-deal scores (calib.py -> calib.txt): E8 slope 1.571 (se 0.288) in years 5-9, 0.874 (se 0.234)
  in years 10-14, 0.820 (se 0.291) in years 12-14; sd of p grows 0.134 -> 0.163 -> 0.177. With the 0.85 blend (E9): 1.050 in years
  10-14 and 0.989 in years 12-14. The late years (300+ outcomes known) are the regime of the selection split (577+), so the
  blend is the calibrated choice there; over all of dev it costs 0.00139 (se 0.00205).
Next: E11 = E8 + N11 fund-share hinge (prior 0.470 sd 0.235) as the red-team of the pruning; then the finalist goes to selection.
- E000014 e11_fundshare (E8 + N11 hinge, prior 0.470 sd 0.235): -0.18939 (se 0.00900). vs E8 -0.00100 (se 0.00067, t -1.51),
  negative in 6 of 10 years. => N11 does not hold here; the pruning survives its red-team test.

## Finalist decision

E9 (e9_blend85, dev E000012) in a cleaned file `finalist.py`: only the terms it uses, plus guards so that a non-finite input or
output can never cost coverage on hidden data. It must reproduce E000012 on dev exactly before it goes to selection.
Why the blend although E8 is 0.00139 higher on all of dev: E8's dev slope (1.075) is flattered by priors chosen on the public
table and by the early years; in the late years, the regime of selection, its slope is 0.874 / 0.820 and the blend's is 1.050 / 0.989.
- E000015 finalist.py on dev: -0.18977 (se 0.00888): per-deal scores identical to E000012. vs incumbent +0.02731 (se 0.01209, t +2.26).
- E000016 finalist.py on SELECTION (look 1 of 2): coarse score -0.1932977423 against the incumbent's -0.2132940604 (three bucket
  steps of 0.006665); beats_incumbent_by_one_paired_se = true; health ok; 480 deals. Second look NOT used (no tuning on selection).
- Posterior of the finalist at the first selection quarter (coefs.py -> coefs.txt, 570 known): resp +0.202, resp missing -0.499,
  synd +0.352, quartile +0.565, quartile missing +0.199, lev in cyclical +0.439, rel price +0.316, gp -0.398, sector 0 +0.308,
  sector 3 -0.399, pace +0.284; fitted p sd 0.161 before the blend.

## Close of stage "ind" (round 1)

Posted: M000001 (rate prior: nothing) M000002 (notes as stated) M000003 (weighted notes) M000004 (zero-mean priors) M000005 (two-stage
through the multiple: dead end) M000006 (sector effects) M000007 (sponsor deal flow) M000008 (notes on the public table)
M000009 (quartile shape) M000010 (sponsor record: dead end) M000011 (credit-cycle year shift: dead end) M000012 (pruned model)
M000013 (pooled leverage: dead end) M000014 (N11: dead end) M000015 (blend) M000016 (FINALIST, selection E000016) M000017 (conjecture: pace).
Evaluations: 12 on dev (E000004..E000015), 1 on selection (E000016). No background job was started.

What the angle gave (field notes heading by heading):
- "Previous-fund quartile as a bottom-heavy step": the quartile matters (kept, linear), the bottom-heavy shape does not hold (the break
  is at the top quartile); "first-timers are not safer" holds (N04 centred on zero; the table leans to more losses).
- "Leverage and price: year level against deal level": leverage only inside sectors 1, 4, 6 holds (E000013: pooled is 0.00298 worse);
  the sign reversal for price fails (N07 holds at its stated size); fund share (N11) fails; the year-level shift fails.
- "Variance components: year, sponsor, deal": sponsor loss record carries nothing (as a 4% share predicts); a year effect exists
  (sd about 0.3 on the log-odds) and cannot be predicted; it is what makes the paired test noisy.

What I could not check:
- Whether any effect persists after year 19: selection returns one coarse score and one bit.
- Whether the pace term is real: found and tested on the same public table (M000017).
- Whether 0.85 is the right blend with 577+ outcomes known: dev never has more than about 390 known.
- N11 above 15% of the fund: 29 deals on the public table are too few to rule out an effect there.
- The paired standard error on selection and the host's control run with random outcomes: not shown to a seat.
The assumption the finalist leans on most: the signals of decision years 0-14 act the same way in the years after 19.

Next, if there were another stage: finalist with and without pace and sectors on a later split; a year-clustered fit for the
coefficients' uncertainty; a slab-and-spike prior for notes that are either true as stated or absent (N11, N01).
Code: finalist.py (the entry), cand_template.py + build.py (all variants), explore1..6.py, compare.py, byyear.py, calib.py, coefs.py.
