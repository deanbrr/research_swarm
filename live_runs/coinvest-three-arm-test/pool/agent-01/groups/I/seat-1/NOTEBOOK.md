# NOTEBOOK seat I.1 (independent arm, round 1, stage "ind")

Field: clinical-trial biostatistics, borrowing historical evidence.

## What I took from the reading (before any computing)

Problem
- P(loss) per deal, walk-forward by decision quarter; score = -Brier; constant ~ -0.21.
- Dev = public years 5-14 (374 deals). At first dev quarter only 17 outcomes known (196 offered).
- Selection = 12 later years (20-31): at its first quarter 577 outcomes known. So on selection the local data are
  ~30x richer than at the start of dev. Dev walk-forward overstates how much the priors matter.
- fit(train) sees dev outcomes -> in-sample on dev. Anything learned in fit must be judged by walk-forward
  replay from history alone, or it is not a dev measurement at all.
- Year = cluster (shared shock). Release test is paired, year-clustered, needs gain > 0.002 and ~1.8 SE.
- Control data set: outcomes drawn from incumbent's rule; a gain there refutes -> do not win by base-rate tricks only.

Field notes (three methods)
1. Single-source prior: claim y=ln(OR), s^2 = 1/(n*i), prior var = s^2 + 2 tau^2, tau by provenance
   (0.25 small, 0.5 medium/large). Centre shrunk by z (van Zwet). Check: spread of (local - centre) beyond se^2+s^2
   estimates pooled 2 tau^2.
2. Commensurate prior: extra variance per coefficient = (local - outside)^2 - var(diff), clipped, floored at 2 tau^2.
   Check: replay walk-forward; permute loss within year -> weights should fall.
3. One penalised logistic fit per quarter: maximise loglik - sum (b - centre)^2 / (2 var), intercept unpenalised.
   Check: prior-only score against the 570 resolved outcomes.

Claims N01..N12: N06 unusable (add_ons known only at resolution).

## Plan (written before computing)

P0. Look at the table: loss rate by year, missingness, local univariable/multivariable log-odds per cue on the
    notes' scales, compared with claim centres. (offline, not an eval)
P1. Prior-only model (claims as fixed coefficients + running intercept): does it beat the incumbent walk-forward?
    If not, the claims as a set do not carry over. (eval)
P2. Penalised logistic refit each quarter from history with priors centred on claims (method 3 + 1).
    Compare against: same fit with zero-centred ridge (no borrowing). Would change my mind: if zero-centred ridge
    matches it on late dev years (where data are rich), the borrowing matters only when data are thin, which is not
    the selection regime.
P3. Commensurate (conflict-adaptive) variance. Test with permuted-loss replay offline.
P4. Extra cues not in the notes (sector, region, fee_terms, etc.) with zero-centred priors: do they add?
P5. Year shock / base rate: anything at decision time that predicts the year's loss rate?

Red-team test for myself: the gain could be an artefact of in-sample fitting or of a single year. Check per-year
paired differences vs incumbent (how many of the 10 dev years positive) and that nothing uses fit() outcomes.

## Log

### L1. explore1.txt / explore2.txt (offline, 570 resolved deals; not scores)
- Loss rate 0.314; by year 0.16..0.48 (n~40/yr; binomial sd ~0.07, observed sd ~0.10 -> modest year shock).
- Local MULTIVARIABLE ln OR (year-clustered se) vs claim centre:
  N01 resp +0.118 (.119) vs +0.405 | N09 noreq -0.556 (.210) vs -0.431 | N02 synd +0.369 (.175) vs +0.916
  N03 quart +0.186 (.089) vs +0.263 | N04 first +0.253 (.187) vs -0.357 (WRONG SIGN, 3.3 se)
  N05 lev +0.180 (.097) vs +0.405 | N07 price +0.290 (.086) vs +0.336 | N08 roll +0.032 (.038) vs -0.223 (zero locally)
  N10 days -0.006 (.096) vs +0.336 (zero once adjusted; univariable +0.232: confounded with resp r=.44, synd r=.37)
  N11 dfr -0.020 (.158) vs +0.470 (no local support) | N12 gp -0.423 (.120) vs -0.799 (right sign, overstated)
- Pooled check of method 1: mean excess (diff^2 - se^2 - s^2) over 11 claims = 0.0767 -> pooled tau = 0.196.
  So tau ~0.2-0.25 is the right order; "keep" group 0.18, large group 0.29.
- Consequence: at 570 outcomes local se ~0.1-0.2 is already tighter than prior sd sqrt(s^2+2tau^2) ~0.3-0.7,
  so on the selection split (577+ outcomes) the claims carry little weight; they matter in early dev years.
  The selection regime is decided mostly by the local model. Dev walk-forward mixes both regimes -> read by year.
- RULE: scores only from `SW eval`. Offline I compute estimates/se/tests only, never a Brier of a candidate.

### L2. explore3.txt (offline inference)
- Other cues added one at a time to the 11 claim cues: none reaches |z|>2 (largest: revenue_growth missing z=+1.8,
  auct +1.45, visits +1.47). Sector jointly LR=13.55 on 7 df (business services low, software high). Region, fee: nothing.
- LEVERAGE BY SECTOR GROUP: slope outside sectors 1,4,6 = +0.023 (se .101); extra slope inside = +0.428 (se .209).
  N05's sample was exactly sectors 1,4,6 and its claim is +0.405. -> split leverage into in-sample-sectors and outside.
- Sponsor heterogeneity after claims fit: Q=91.5 vs 82 expected, permutation p=0.19; split-half corr +0.145. Weak.
- Year shock: sum z^2 = 25.5 over 15 years (expect 15) -> year sd on logit scale ~0.29. Lag-1 autocorr -0.47, lag-5 +0.25
  (15 points; unusable, and outcomes arrive 5 years late anyway). Predict the marginal probability; no year effects.
- Shapes: deal_to_fund_ratio flat in every bin (N11 no local support; only 53 of 570 deals above 12.5%).
  leverage, price premium, syndicate breadth, gp_commitment monotone as the claim cue assumes. days_to_decide flat
  except 30+ days (0.15, n=54).
- IDEA to check next: `multiple` is a continuous version of the outcome (loss = multiple<1). Dichotomising loses
  information (if latent normal, binary keeps ~58% at p=.31). Check whether cue z-values are larger for log(multiple).

### L3. explore4.txt / explore5.txt (offline inference on `multiple`)
- log(multiple): mean .305 sd .704, excess kurtosis 1.3. Within NON-loss deals the cues still predict log multiple
  (F(11,379)=3.27; quart z=-3.9, price z=-2.3) -> the multiple carries cue information beyond the loss flag.
- Proportional-odds (cumulative logit, cuts .75/1/1.35/1.8) vs binary logit: same coefficients within noise for
  most cues, model variance 1.5-1.7x smaller (se ratio^2: 1.49..1.68). EXCEPT quart: +0.37 larger at cuts 1.35 and 1.8
  (bootstrap z 3.9, 3.3); PO gives quart .403 vs binary .186 (claim .263). So strict PO would bias quart for the loss.
- add_ons: N06 is true locally (coef -0.641 vs claim -0.598) but known only at resolution; partly predicted by the
  cues (R2 .08). Not used.

### DESIGN DECISIONS (made before any eval)
- Field method 3 (penalised logistic refit per quarter from resolved history) is the frame.
- Field method 1 gives the priors: centre = claim ln OR times van Zwet multiplier m(|z|), z=y/s, s^2=1/(n*0.21*resvar);
  variance = s^2 + 2 tau^2. tau by provenance, a priori from the notes: small .25 (N01,N03,N07,N11, N05 in its 3
  sectors), medium .35 (N09, N10, N05 outside), large .5 (N04, N08, N02, N12).
- N10 (unadjusted) enters as a prior on the linear combination b_days + sum_k gamma_k b_k (gamma = slope of cue k on
  the days cue, from features only) = what a univariable analysis estimates. Debray's adjustment in closed form.
- Field method 2 (commensurate): optional flag; variance = s^2 + max(2 tau^2, (local-centre)^2 - var_local - s^2).
- Beyond the notes: ordinal (cumulative-logit) likelihood on the multiple with cuts 1.0/1.35/1.8 and a shrunk
  deviation delta ~ N(0, omega^2) for the upper cuts ("borrow from the upside thresholds, discounted" = same
  commensurate idea across endpoints). Flag.
- Diagnostic for the data-rich regime of the selection split: LOYO mode = fit() table minus the scored year
  (about 530 outcomes, none from the scored year). Scored by `SW eval` on dev like any candidate, labelled LOYO,
  never brought to selection. Walk-forward (WF) mode is the real candidate.

### L4. First three dev evals (walk-forward, history only). Incumbent on dev = E000001: -0.21708
| eval | candidate | score | vs incumbent (paired, year-clustered) | auc | cal slope |
| E000005 | e1 prior-only (claims fixed, intercept fitted) | -0.19610 | +0.02098 se .01303 t 1.61, 7/10 yrs | .694 | .71 |
| E000004 | e3 claims-centred fit, tau .25/.35/.5 | -0.20365 | +0.01343 se .01170 t 1.15, 6/10 | .647 | .66 |
| E000006 | e2 zero-centred fit, same widths | -0.20857 | +0.00851 se .00939 t 0.91, 5/10 | .620 | .60 |
- fit vs prior-only: -0.00755 (t -1.89); first 5 dev years -0.0131, last 5 -0.0014.
- claims-centred vs zero-centred: +0.00492 (t 1.71), 8/10 years; first 5 years +0.0092, last 5 +0.0002.
- Reading: the claims as a set carry over (note-3 check passes). With the notes' tau the refit is too loose for
  17-200 outcomes; calibration slope < 1 everywhere = probabilities too extreme = need more shrinkage.
- Paired differences between similar models have year-clustered se ~0.003-0.004 on dev: nothing below ~0.005
  is resolvable. Year 12 (loss rate .18) and year 6 (.48) dominate the comparisons with the incumbent.
- Next: LOYO diagnostics (about 530 outcomes) for the same three, to see the data-rich regime of the selection split.

### L5. LOYO diagnostics (fit() table minus the scored year, ~530 outcomes; NOT walk-forward, never to selection)
| E000007 | e1 prior-only LOYO | -0.19372 | auc .700 cal slope .74 |
| E000008 | e3 claims-centred fit LOYO | -0.19603 | auc .681 cal slope .89 |
| E000009 | e2 zero-centred fit LOYO | -0.19639 | auc .679 cal slope .92 |
- fit vs prior-only at ~530 outcomes: -0.00230 (se .00291, t -0.79). Claims-centred vs zero-centred: +0.00037 (se .00056).
- So with the notes' tau (.25/.35/.5) the claims carry no weight once data are rich (as computed in L1), and the
  refit is no better than the claims taken at face value even with 530 outcomes. Prior-only is too extreme (slope .74).
- Reading: the prior widths from the notes are too wide for thin data and irrelevant for rich data. What should work
  in both: tight priors on claims the local data do not contradict, vague where they do (robust mixture, the notes'
  "robust-mixture alternative" under method 2), plus one common calibration slope for all claims (logistic
  recalibration of a published model: intercept + slope update before any coefficient is re-estimated).
- DECISION: build "robust MAP" (RM): per claim, tight N(centre, s^2+2*0.1^2) with prior weight .8/.6/.4 by provenance
  class, vague N(0, .5^2); posterior weight from the local-only estimate and its year-clustered variance;
  common slope sd .3. Test WF and LOYO against prior-only (WF -0.19610, LOYO -0.19372).

### L6. Robust mixture (RM) evals and why prior-only looks so good on dev (explore6.txt)
| E000010 | rm_wf  (WF)   | -0.20023 | vs incumbent +0.01685 se .00978 t 1.72, 7/10 yrs | auc .663 | cal slope .84 |
| E000011 | rm_loyo (LOYO)| -0.19473 | auc .687 cal slope .95 |
- RM vs prior-only: WF -0.00413 (se .00431; first 5 yrs -0.0095, last 5 +0.0018); LOYO -0.00101 (se .00302).
- RM vs wide-prior fit: WF +0.00342 (t 1.53, 8/10 yrs); LOYO +0.00129 (t 1.45, 7/10).
- explore6 (offline, 570 resolved): calibration slope of the prior-only linear predictor = 0.608 (se .097 model,
  .124 year-clustered). BY ERA: years 0-4 0.342 (se .151), years 5-9 1.016 (.198), years 10-14 0.591 (.177).
  By year it runs from -0.29 to +1.90 (chi2 ~39 on 14 df): the strength of the cues differs from year to year
  (largest in the high-loss years 6, 8; synd alone has Q=33 on 14 df).
- So prior-only wins the first five dev years because years 5-9 happen to follow the claims at full strength while
  the only resolved outcomes then (years 0-4) say the claims are weak. Era luck, not evidence that refitting is bad.
  Dev years 5-14 have mean yearly slope ~0.87; all 15 years ~0.61-0.67. On later years the expected slope is the
  long-run one, so a model that learns the slope (RM) should be better calibrated than prior-only there.
- Leave-one-claim-out against the common slope: consistent with slope ~0.6: resp, synd, quart, lev, price, days, dfr, gp.
  In conflict: roll (+0.039 vs centre -0.185), first (+0.321 vs -0.203). noreq stronger (-0.625 vs -0.342).
- Paired differences between these models are within ~1 se on dev. The dev split cannot rank them; choose on design.

### L7. Ordinal likelihood, leverage split, sector effects, weight replay (evals E000012-E000016)
| E000012 | rm_ord_wf (WF)      | -0.19899 | vs rm_wf +0.00124 se .00191 t 0.65, 6/10 |
| E000013 | rm_ord_loyo (LOYO)  | -0.19443 | vs rm_loyo +0.00030 se .00073 t 0.41, 7/10 |
| E000014 | rm_split_loyo (LOYO)| -0.19289 | vs rm_loyo +0.00184 se .00109 t 1.68, 7/10 ; vs prior-only LOYO +0.00083 se .00267 |
| E000015 | rm_split_wf (WF)    | -0.19733 | vs rm_wf +0.00290 se .00130 t 2.22, 7/10 ; vs incumbent +0.01975 se .01076 t 1.83, 7/10 ; vs prior-only -0.00123 se .00345 |
| E000016 | rm_split_sec_loyo   | -0.19117 | vs rm_split_loyo +0.00172 se .00180 t 0.96, 7/10 (first 5 yrs +.0040, last 5 -.0008) |
- Ordinal (cumulative logit on the multiple, cuts 1/1.35/1.8, upper-cut deviation sd .2): positive both ways, far inside
  noise, ~70 more lines. NOT adopted.
- Leverage split by N05's sectors: gain in both regimes (t 2.22 WF, 1.68 LOYO), offline interaction z 2.05, and the
  note itself restricts its sample to those sectors. ADOPTED.
- Sector effects (exchangeable, sd .3): in-sample LR 13.68 on 7 df (5% point 14.07); LOYO +0.0017 with t 0.96. NOT adopted
  (rule set beforehand: gain >= 0.001 and t >= 1.5).
- replay_weights.txt (the notes' check of method 2): at 570 resolved the tight-prior weight under real outcomes vs loss
  permuted within year: price .93 vs .62, lev_in .92 vs .71, noreq .79 vs .53, synd .45 vs .19, gp .53 vs .29,
  resp .83 vs .69, quart .92 vs .79; first .33 vs .45 (real data contradict it more than noise does). Weights respond
  in the right direction but slowly: no claim is ever dropped by its weight alone.
- explore7.txt: no year-level aggregate known at decision time is related to the year's loss rate (|r| <= .43, 15 years).

### FINALIST: cands/rm_split_wf.py (robust mixture + common slope + N05 sector split; history only, fit() unused)
Red-team on dev: 7/10 years positive vs incumbent; without year 6 (the largest, +0.0790) the unweighted mean of the
other nine yearly differences is +0.0099. Nothing is learned in fit(). Dry run over years 5-19: 0 fallbacks.

### L8. Selection look and close (stage "ind", round 1)
- E000017: cands/rm_split_wf.py on the selection split, look 1 of 2. Coarse score -0.1932977423 (bucket step 0.0067),
  feedback beats_incumbent_by_one_paired_se = true, health ok, 480 deals. Second look NOT used.
- Posted M000001..M000013 (M000013 = finalist result, evidence E000017).
- 13 dev evaluations (E000004..E000016): 6 walk-forward (E000004, 5, 6, 10, 12, 15) and 7 LOYO diagnostics
  (E000007, 8, 9, 11, 13, 14, 16). One over the "about 12" of the brief. No job left running.
- What I would do next: (1) compare RM against prior-only on a split with rich history (the one open question);
  (2) vary tau_tight / slope sd once on LOYO; (3) sector effects again when more years have resolved.
- Could not check: RM vs prior-only on later years (dev: within 1 se both ways); hyperparameters set once;
  no dev regime with 577+ outcomes. Leans most on: long-run claim strength ~0.6 (15-year slope), not ~1.0 (years 5-9).
- Code: model_template.py (+ build.py -> cands/), cmp.py, dryrun.py, replay_weights.py, explore1-8.py, mkmsg.py/mkmsg2.py.
