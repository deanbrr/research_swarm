# Notebook, seat I.4 (independent arm), round 1, stage "ind"

Field assigned: livestock breeding, genetic evaluation.

## Orientation (from PROBLEM.md, CANDIDATE.md, FIELD_NOTES.md, RESEARCH_NOTES.md)

- Target: P(loss) per deal, score = -(p - loss)^2 (negative Brier), higher is better. Constant ~ -0.21.
- Incumbent f4a76fe15768: running loss rate of known outcomes. Public (dev) score -0.2132940604.
- Dev split = public years 5-14 (374 deals), walk-forward only if I learn from `history` alone.
  Anything fitted in `fit` on outcomes is in-sample on dev. Selection = 12 later years, history there
  starts with 577 known outcomes (dev starts with 17).
- Selection: bucketed score (step 0.00667), 2 looks per stage. Gate: paired, clustered by year, gain > 0.002.
- Health: coverage 1, bad_probability_share 0 -> always clip to [0,1] and never return NaN.
- `multiple` (continuous) and `add_ons` are in history for resolved deals. `add_ons` is post-decision: cannot be a cue.

Field methods to test for carry-over:
1. Threshold/liability: liability = log(multiple), loss <=> liability < 0. P = Phi(-mu_i / s_i).
   Needs (a) near-normal log multiple at threshold, (b) cues move the level, not the spread.
2. Mixed model equations (BLUP): random sponsor (sire), random year cohort (contemporary group),
   cues as shrunk regressions with prior means from the 12 notes (liability coef = -ln(OR)/1.81 in s units),
   predictive variance keeps the cohort variance for a current deal.
   Needs: sponsors not associated with cohort effects; variance ratios fixed once.
3. LR forward validation (design-time): dispersion slope of outcome on forecast; b<0.7 is a clear signal.

Twelve notes (odds ratios for loss): N01 response_days 1.5/doubling (ref 6d); N02 syndicate_breadth 2.5/doubling (n=64, weak);
N03 prior quartile 2.2 bottom vs top (3 equal steps); N04 first-time sponsor 0.7 (other segment: growth);
N05 leverage 1.5/turn (3 sectors only); N06 add_ons (not usable); N07 entry premium 1.4 per +25% over sector median;
N08 rollover 0.8 per 10 pts (survey); N09 no request 0.65 vs 6-day answer; N10 days_to_decide 1.4/halving (unadjusted);
N11 deal_to_fund 1.6 per 5 pts between 10% and 20%; N12 gp_commitment 0.45/doubling (n=48, weak).

## Plan (written before computing)

E0. Explore the public table: loss rate by year, shape of log multiple, missingness, univariate check of each note.
E1. Check (a): does Phi(-mean/SD) of log multiple reproduce the loss rate? Spike at zero? Heavy tail?
E2. Check (b): squared residuals on cues.
E3. Check sponsor variance, cohort variance (REML-ish on 570 resolved), sponsor-cohort association.
Then candidates (dev evals, budget about 12):
 C1 prior-only: notes' coefficients, liability-probit, no learning except running base rate (control for "notes alone").
 C2 liability BLUP: cues shrunk to note priors + random sponsor + cohort variance in predictive spread, walk-forward.
 C3 same on the yes/no scale (linear probability / logistic with shrinkage) - tests whether the continuous record helps.
 C4.. ablations: no sponsor effect; no note priors (shrink to zero); no cohort variance.
What would change my mind: if C3 >= C2 the liability mapping does not carry over; if no-sponsor >= with-sponsor, the sire analogue is empty.

## E0 (explore0.txt): shape of the public table
- 570 resolved, loss rate 0.3140. log multiple: mean 0.3048, sd 0.7051, skew 0.183, excess kurtosis 1.337, no zeros (min multiple 0.12).
- Phi(-mean/sd) = 0.3328 vs loss rate 0.3140 (normal link slightly over-predicts at the pooled level; tails heavier than normal).
- Yearly loss rate 0.162 .. 0.476; yearly mean log multiple -0.007 .. +0.632 (n about 38 a year) -> cohort effects exist.
- 106 sponsors, 96 with resolved deals, median 4 resolved per sponsor, max 41. Prior quartile changes over time within sponsor (74 sponsors).

## E0b (explore1.txt): notes against the 570 resolved deals (IN-SAMPLE, exploratory)
One at a time, logit coefficient (z) vs note prior:
- N01 rd_log2 +0.222 (z 1.92) vs +0.405: right sign, about half.   N09 rd_miss -0.632 (z -3.08) vs -0.431: holds.
- N02 syn_log2 +0.380 (z 3.82) vs +0.916: right sign, under half.   N12 gp_log2 -0.396 (z -3.71) vs -0.799: right sign, half.
- N03 q_c +0.212 (z 2.23) vs +0.263: holds.   N04 q_miss +0.368 (z 1.82) vs -0.357: WRONG SIGN (other segment).
- N05 lev +0.246 (z 2.70) vs +0.405 (joint +0.150 z 1.42).   N07 prem +1.489 (z 3.54) vs +1.508: holds.
- N08 roll +0.036 (z 0.70) vs -0.223: absent.   N10 dtd_halv +0.232 (z 1.94) alone, +0.019 (z 0.12) jointly: confounded.
- N11 dfr_band -0.019 (z -0.08) vs +0.470: absent on loss.
- Un-noted: sec3 logit -0.859 (z -2.68), sec5 liab +0.273 (t 2.98); most other cues |z|<1.5.
- Joint OLS on log multiple, 46 features: R2 0.222 in-sample, resid sd 0.648, resid excess kurtosis 1.40 (heavy tail stays).
- Liability t-values are larger than loss z-values for the same cue (rd_log2 -3.07 vs 1.92; q_c -4.42 vs 2.23; dtd -3.02 vs 1.94):
  the continuous record carries more information, as the field says.

## E1-E3 (explore2.txt): do the field's conditions hold? (570 resolved, in-sample, structural)
Core liability model (18 features): resid sd 0.6490, R2 0.1796, resid skew 0.260, excess kurtosis 1.577.
(a) Normal shape at the threshold: PARTLY. Chi-square over 6 fitted classes: normal 3.64, t 3.12 (5% point 12.59): not rejected.
    But pooled level is off: mean P normal 0.3351 vs loss rate 0.3140; a t fit (df 4.81) gives 0.3139.
    Residuals are peaked in the middle: P(z<-0.5) empirical 0.2772, normal 0.3085, t5 0.2735, logistic 0.2876.
    In-sample calibration line: normal intercept -0.0232 slope 1.0065; t intercept +0.0283 slope 0.9103.
    -> the link needs a heavy-tail form (t / logistic / rank-normal scores / empirical residual CDF). To settle by dev evals.
(b) Cues move level, not spread: HOLDS. Only conc (t -2.02) and dfr_high (t +2.43) of 46 touch |z|; Levene sectors p 0.7333, years p 0.2108.
(c) Variance components (REML grid, ratios to residual variance): sponsor 0.02 (2dLL vs 0 = 0.11: nothing), year 0.03 (2dLL 5.30).
    The notes' sire ratio 1/9 = 0.11 sits at 2dLL -6.35 to -10.29 from the best: rejected here. Sector-year and quarter effects: nothing.
    Without the prior-quartile cues the sponsor ratio is still 0.02-0.04 (2dLL 1.87 vs 0).
(d) No sponsor-cohort association (-0.047). Split-half persistence of sponsor residuals: -0.015 (37 sponsors with >=6).
    Yearly mean residual sd 0.1512 vs 0.1053 expected from sampling; lag-1 autocorrelation -0.264, lag-5 +0.117; no trend (+0.181).
    -> cohort effect is real but small (rho about 0.03) and not forecastable five years ahead: it only widens the predictive spread by 1.5%.
(e) Leverage works only inside the N05 sectors: outside -0.0050 (se 0.0354), extra inside 1,4,6 -0.0983 (se 0.0565).
    Premium, not level: with lsecmed added, prem -0.4760 (se 0.1290), lsecmed -0.0378 (se 0.3465).
    days_to_decide is confounded: corr with rd_log2 +0.44, with syn_log2 +0.37.
    No visible nonlinearity in quintile bins of the main cues (|mean residual| < 0.11).

Decisions for the candidate:
- Record = log multiple, threshold 0 (field method 1). Link form to be chosen on dev (normal / logistic / t5 / rank-normal).
- Cue coefficients by mixed-model shrinkage toward note priors (field method 2); un-noted cues shrink to 0.
- Sponsor random effect: test once with the REML ratio 0.02-0.03 (lambda about 40) as a field check; expect nothing.
- Cohort variance enters the predictive spread only (rho 0.03).
- Leverage enters as leverage x (sector in 1,4,6) with the N05 prior, plus a plain leverage term with prior 0.
- Learn from `history` alone (no `fit`), so the dev score is walk-forward.

Posted so far: M000001 (threshold shape), M000002 (sponsor/year variance), M000003 (spread, leverage segment), M000004 (notes vs table).

## E4 (explore3.txt): variance ratios for shrinkage, by REML through the mixed model equations (in-sample)
- Un-noted cues (21, per sd): every positive ratio is worse than 0 (0.0005: -0.51, 0.004: -8.80) -> as a group they carry nothing; shrink hard or drop.
- Sector classes: ratio 0.02-0.04 gains 5.64-5.74 in 2logL -> sector as a random effect, lambda about 33. Region: nothing.
- Deviation of noted cues from the notes' values: credible notes (N01 N03 N07 N09 N11, N05 inside its sectors): deviation ratio 0 to 0.001
  (0.005 costs 2.16) -> these notes fit the table at face value; a prior worth several hundred deals is defensible.
  Weak notes (N02 N04 N08 N10 N12, N05 outside): deviation ratio 0.05 gains 106 -> not at face value.
  Around zero the weak group still has ratio 0.01 (gain 16.42): syn_log2 and gp_log2 are real, at about 0.4 of the stated size.
- Rank-based normal scores (the field notes' adaptation when (a) fails): residual skew +0.033, excess kurtosis +0.218,
  mean P 0.3163 vs loss rate 0.3140, calibration intercept -0.0019 slope 0.9987 (raw scale: mean P 0.3349, intercept -0.0264).
  R2 0.1992 vs 0.1841 raw; noted-cue t-values a little larger than raw, and larger than on the yes/no record
  (q_c -4.12 vs +1.56, prem -4.06 vs +2.95, rd_log2 -1.97 vs +0.95; exception lev_seg -2.39 vs +2.94).

## Candidate design v1 (liability BLUP on rank-normal scores)
- Record y* = normal score of log multiple within resolved history; threshold t* = Phi^-1((losses+0.5)/(n+1)).
- Mixed model equations: intercept (flat) + 12 noted cues with prior means -w*ln(OR)/1.7*s (s=0.9) and precision n0*var(x)
  + roll_miss (prior 0) + sector classes (ratio 0.03) [+ year classes ratio 0.03] [+ sponsor classes, option].
  credible notes: w=1, n0=300; weak notes: w=0.5, n0=50.
- P = Phi((t* - mu_i)/s_i), s_i^2 = sigma^2 * (1 + rho_c + x_i' C^-1 x_i).
- No `fit`: learns from `history` only, so dev is walk-forward.
Planned dev evals: (1) v1; (2) raw log multiple + normal link; (3) yes/no record; (4) no note priors; (5) + sponsor effect;
(6) + un-noted cues; then prior strength variations and a reserve.

## Dev evals
- E000004 v1 (rank record, notes priors, sector+year classes): -0.191710 (se 0.008727); AUC 0.7009; calibration intercept -0.0638 slope 0.8959.
- E000005 incumbent control (cached from E000001): -0.217077 (se 0.015963).
- paired (paired_v1.txt): v1 minus incumbent +0.025367, cluster se 0.013139, t +1.93; years 10-14 +0.011269; years 5-9 +0.038169.
  by year 5:-0.0064 6:+0.1006 7:+0.0168 8:+0.0542 9:+0.0134 10:-0.0107 11:+0.0374 12:-0.0513 13:+0.0305 14:+0.0314
- wf_v1.txt (LR check, no score): dispersion b 0.849 overall; years 5-7 b 0.745 bias -0.195; years 8-10 b 1.007; years 11-14 b 1.009.
  -> early forecasts (prior-driven) are over-dispersed; later ones are stable. Selection starts with 577 outcomes, so the late regime is what counts.
- E000006 raw log multiple + normal link: -0.190849 (se 0.006645); AUC 0.7089; calibration intercept -0.1900 slope 1.0327; mean P 0.3480 (loss rate 0.3075).
  paired vs v1: +0.000861 (cluster se 0.004457, t +0.19); years 10-14 -0.001846; all of the gain is year 6 (+0.0335), a 48%-loss year
  where the raw link's too-high level happens to pay. Not a real edge; rank record kept.
- E000007 yes/no record (linear probability, same priors): -0.194193; cal slope 0.7242. paired vs v1 -0.002483 (se 0.002596, t -0.96); years 10-14 -0.000886.
  The liability record is ahead, as the field says, but by less than one cluster se.
- E000008 no note priors (all prior means 0): -0.202663; paired vs v1 -0.010953 (se 0.006785, t -1.61); years 5-9 -0.020133, years 10-14 -0.000844.
  Notes matter while outcomes are few; with a few hundred outcomes the table has caught up.
- E000009 + sponsor classes (ratio 0.03): -0.191666; paired vs v1 +0.000044 (se 0.000672, t +0.07). Behaviour twin of v1 (0.99844). Sire analogue empty.
- E000010 + 22 un-noted cues (n0 300): -0.193118; paired vs v1 -0.001408 (se 0.001476, t -0.95); years 10-14 -0.002533. Dropped.
Dev experiments used: 6 (plus the cached incumbent control).

Posted: M000005 (v1 result), M000006 (sponsor dead end), M000007 (un-noted cues dead end), M000008 (yes/no vs liability),
M000009 (notes' share of the gain), M000010 (raw vs normal scores).

## E5 (explore4.txt): leftover signal scan after the v1 design (in-sample, rank scale)
- 26 raw fields in quintile bins: no F-test below p 0.10. 50 derived cues (sponsor deal counts, quartile changes, missing-field count,
  thresholds): none below p 0.05. 173 pairwise products and sector/region interactions: none below p 0.01 (1.7 expected by chance).
  -> nothing more to add to the cue set from the public table.

## E6 (explore5.txt, wf_v1.txt): level in the late dev years
- v1 walk-forward mean P in years 10-14 is 0.3517 against a loss rate of 0.3034 (calibration slope 0.844, se 0.244).
- Cause: the cue mix of years 10-14 is riskier than years 0-9 (mean index -0.0809, of which prior quartile -0.0580), while the realised years were average.
- Between-year slope of realised yearly mean score on yearly mean index: +1.629 (se 0.599); within-year slope 0.970 (se 0.085).
  -> no evidence that between-year cue differences should be discounted (contemporary-group centring not supported). Level gap = cohort noise.
- E000011 n_cred 1000: -0.190414; paired vs v1 +0.001296 (cluster se 0.000821, t +1.58); years 10-14 +0.000682.
- E000012 n_cred 100: -0.194704; paired vs v1 -0.002994 (se 0.001173, t -2.55); years 10-14 -0.002464.
- E000013 no sector classes: -0.194609; paired vs v1 -0.002899 (se 0.001110, t -2.61); years 10-14 -0.002095.
  -> the credible notes deserve more weight than 300 deals, and the sector classes earn their place. n_cred 1000 adopted
     (not pushed further: at 577+ outcomes the choice between 1000 and fixed coefficients is worth about 0.0005 either way).
Dev experiments used: 9.

## E7 (explore6.txt): a second recorded trait (add_ons), the multi-trait idea of the field
- Same-deal association is strong (liability +0.273 per add-on, t +12.51; loss rate 0.589 at 0 add-ons, 0.038 at 5) but it is recorded with the outcome.
- Sponsor repeatability of add_ons: intraclass correlation +0.0196 (F 1.117, p 0.2292). A sponsor's earlier resolved add-on mean does not
  predict the next deal's liability (t +0.34) or its add_ons (t -0.32). Liability residual: intraclass correlation +0.0009.
  -> dead end: nothing at decision time carries the add-on information.
- E000014 no cohort (year) classes, n_cred 1000: -0.191093; paired vs final -0.000679 (cluster se 0.000792, t -0.86); years 10-14 -0.000129. Twin of final (0.99921).
- E000015 FINAL (n_cred 1000 + safety guard; same probabilities as E000011, replay digest 7b21a20d09077cec, 0 fallbacks): -0.190414 (se 0.008525).
  paired vs incumbent E000005: +0.026662, cluster se 0.013626, t +1.96; years 10-14 +0.011952; years 5-9 +0.040022.
  by year 5:-0.0065 6:+0.1037 7:+0.0151 8:+0.0595 9:+0.0154 10:-0.0111 11:+0.0414 12:-0.0510 13:+0.0287 14:+0.0324
- E000016 notes only (coefficients fixed at the note priors, no sector/year classes): -0.195935; paired vs final -0.005521 (se 0.001800, t -3.07);
  years 10-14 -0.007192. Learning from the table adds to the notes, most where outcomes are many.
Dev experiments used: 12 (budget reached). Next: one selection look for cands/final/candidate.py.
Not adopted, and why: contemporary-group centring of the cues (between-year slope not identifiable with 15 cohorts; structural default kept);
a prior on the base rate (matters only before about 100 outcomes; selection starts with 577).

## Selection look (one of two used)
- E000017 finalist cands/final/candidate.py (cand 52fa0966fc80) on selection: coarse score -0.1932977423 on 480 deals,
  run_best_before -0.2132940604, beats_incumbent_by_one_paired_se true, health ok. No second look taken; nothing was tuned on it.
- Posted M000015 (finalist result, evidence E000017), M000016 (cohort classes), M000017 (notes-only control).

## Closing entry
What I tried (12 dev experiments + cached incumbent control, 1 selection look):
 v1 liability BLUP on normal scores (E000004); raw scale (E000006); yes/no record (E000007); no note priors (E000008);
 sponsor classes (E000009); un-noted cues (E000010); credible-note weight 1000 (E000011) and 100 (E000012); no sector classes (E000013);
 no cohort classes (E000014); final = weight 1000 + guard (E000015); notes only (E000016); selection (E000017).
What survived from the field:
 - threshold model on the recorded liability, as rank-based normal scores (small, consistent edge over the yes/no record; fixes the level of the normal link);
 - mixed model equations with prior means from the notes and precision by trust; sector as a random class;
 - cohort variance in the predictive spread (harmless, about 1.5% of spread);
 - LR partial-against-whole check as a design-time diagnostic (dispersion 0.76 in years 5-7, 1.0 afterwards).
What did not: sponsor (sire) effect, forecastable cohort effect, second trait (add_ons), genomic-style ridge over all un-noted cues.
What I could not check:
 - whether between-year shifts of the cue mix move the base rate one for one (15 cohorts cannot identify the between-year slope; v1's years 10-14 level was 0.05 above the loss rate);
 - calibration in the long-history regime (577+ outcomes): dev never has more than about 370 outcomes;
 - whether the credible notes hold exactly beyond year 14 (no drift test possible with five pending years);
 - the host's placebo control on the selection split (run by the host, not by me).
The assumption the conclusion leans on most: the cue-outcome relation of public years 0-14 (and the six large-sample notes) stays the same in later decision years.
What I would do next: a prior on the base rate for the first hundred outcomes (dev only), a three-class note prior (credible / tiny-sample / not evidence),
 and a walk-forward test of cue centring once more cohorts are resolved.
Code: base_candidate.py (configurable), make_cand.py (variants), cands/final/candidate.py (finalist), wf.py (replay + LR check, no score),
 paired.py (paired comparison from the host's series files), explore0-6.py with their .txt outputs, msgs/*.json (posted messages).
