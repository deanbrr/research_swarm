# NOTEBOOK seat I.8 (independent arm, round 1, stage "ind")

## Orientation (written after reading PROBLEM, CANDIDATE, FIELD_NOTES, RESEARCH_NOTES)
- Score = negative Brier per deal; incumbent = running loss rate of known outcomes; dev incumbent -0.2132940604.
- Dev = decision years 5-14 (374 deals). A history-only candidate is walk-forward on dev; a fit()-trained model is in-sample on dev.
- Selection = 12 later years; at its first quarter 773 offered, 577 outcomes known. Selection bucket step 0.00667, 2 looks.
- Outcome lag = 20 quarters exactly. `multiple` (continuous) and `add_ons` are post-decision: usable only as history targets, never as current features (N06 is a leak trap for current deals).
- Release test clusters by decision year: cohort effects matter. Gain must be > 0.002 and ~1.8 yearly-sum SE.
- Research notes N01..N12: odds ratios. Large multi-variable samples: N01/N09 (response_days), N03 (prior quartile), N07 (entry premium), N11 (deal_to_fund, hinge 10%-20%).
  Suspicious: N02 (64 deals, OR 2.5), N12 (48 deals, OR 0.45), N04 (other segment), N05 (three sectors only), N08 (survey), N10 (univariate, confounded?), N06 (post-decision).
- Angle (FIELD_NOTES): (1) transformed characteristics, few fitted weights (class log-odds, equal weights or notes' odds ratios; fit only multiplier + level);
  (2) long-run level = pooled matured loss rate, compare variants by yearly sums; (3) logistic core + plain average of simple members, incl. an index from capped log multiple.
  Cautions: cohort frailty moves the level not the ranking; leverage/entry_multiple as distance-to-default proxy.

## Plan (to be refined after the data look)
E0  data look offline: loss rate by tercile for years 0-7 vs 8-14 per field; check each note's direction/size; cohort spread vs binomial; lag-5 cohort correlation.
E1  notes-only prior score (odds ratios of the trusted notes), level = running loss rate, no fitting. Hypothesis: beats incumbent from the first dev year.
E2  prior score with fitted common multiplier + level (walk-forward).
E3  Bayesian logit with priors centred on notes (shrunk), walk-forward.
E4  index from capped log multiple regression -> loss frequency.
E5  plain average of members.
What would change my mind: if tercile tables show notes' directions do not hold in both halves, drop those notes.

## E0 data look (look1.txt, look2.txt)
- 570 matured, loss rate 0.314. Yearly loss rates sd 0.101 vs binomial 0.076 (chi2 25.4 on 14 df): some cohort effect; lag-5 cohort corr 0.22 on 10 pairs (not usable), lag-1 -0.66.
- Tercile tables, halves A (years 0-7) and B (8-14), same order in both halves:
  syndicate_breadth top tercile 0.488/0.443 vs 0.237/0.275 (N02 direction holds);
  response_days rises 0.310->0.456 (A), 0.299->0.362 (B); missing 0.191 (A) 0.280 (B) (N01, N09 hold);
  entry_premium top tercile 0.402/0.409 vs 0.280/0.222 (N07 holds); sector_median_multiple itself also rises 0.262/0.323/0.361 in both halves;
  gp_commitment top tercile lower 0.257/0.247 vs 0.351/0.398 (N12 direction holds);
  sponsor_prior_quartile 1: 0.194, 2: 0.294, 3: 0.365, 4: 0.317; MISSING 0.375 (N03 roughly; N04 fails: first-time sponsors are not safer here);
  leverage rises overall 0.255/0.324/0.368 but not monotone in A (N05 is a three-sector claim: check interaction);
  sector: software 0.419/0.448, business services 0.200/0.138 persistent;
  revenue_growth missing 0.400/0.444 (n=33); auction_rounds 0.268/0.317/0.365 weak.
- No stable pattern: management_rollover (N08), days_to_decide weak (N10), ebitda_margin, employees, company_age, ceo_tenure, customer_concentration, deck/data room, fee_terms, board, site visits, region.
- lev_over_entry (the notes' distance-to-default proxy) goes the WRONG way (0.374/0.295/0.274) because entry multiple is in the denominator.

## E0b notes vs data (look3.txt; multivariate logit on 570 matured, coef(se) vs note's claim in log-odds)
- synd_log2 0.372(0.114) vs 0.916 (N02 overstated ~2.5x); gp_log2 -0.417(0.114) vs -0.799 (N12 overstated ~2x); prem25 0.287(0.104) vs 0.336 (N07 ok);
  no_request -0.548(0.224) vs -0.431 (N09 ok); resp_log2 0.090(0.136) vs 0.405 (N01 weak here); quart_steps 0.177(0.103) vs 0.263 (N03 ok);
  first_time +0.245(0.221) vs -0.357 (N04 wrong sign); roll10 0.032(0.054) vs -0.223 (N08 absent); dtd_halvings 0.013(0.151) vs 0.336 (N10 vanishes multivariate);
  dtf_hinge 0.002(0.260) vs 0.470 (N11 absent in this table).
- N05 leverage: sectors 1,4,6 coef 0.442(0.176) vs 0.405 claim; other sectors 0.009(0.130): holds only in its three sectors.
- OLS of clipped log multiple on same features: R2 0.159, resid sd 0.628; t-stats bigger than logit z for quart_steps (-3.93), gp_log2 (3.83), prem25 (-3.75), synd (-3.62), no_request (2.67).
  => the continuous outcome carries more information than the flag (FIELD_NOTES third method's index member is worth building).

## E0c structure (look4.txt kitchen sink, look5.txt residual checks)
- Kitchen sink (48 features) on clipped log multiple with year FE: only prem25 (t -4.29), gp_log2 (3.77), synd_log2 (-3.72), quart_steps (-3.65), no_request (2.54), cc_log (-2.24) clear; lev in sectors 1,4,6 t -1.69 (logit z 2.23), lev elsewhere 0.01.
- Residual of core model: sd 0.60, skew 0.09, excess kurtosis 0.72 (near normal/logistic). Logit coef ~ -3 x OLS coef (logistic scale s ~ 0.335 = 0.551*sd): same model, smaller SEs from the continuous outcome.
- No heteroskedasticity by sector (Levene p 0.50) or by leverage tercile. Sector mean residuals: staples +0.216, business services +0.147, software -0.144, industrials -0.116 (F ~ 19.9 on 7 df): a shrunk sector effect is supported.
- Year effects on log multiple: sd 0.173 raw (~0.14 after noise); not related to the year's mean sector median multiple (corr 0.12): no market-heat signal for the cohort. Lag corr at 5+ years: noise.
- Sponsor identity: corr(resid, leave-one-out sponsor mean resid) 0.030; ANOVA p 0.36; past-only sponsor mean corr -0.04: DEAD END, no sponsor persistence beyond prior quartile.

## Decisions
- Level = running pooled matured loss rate (same as incumbent) so that dev differences come from ranking only (FIELD_NOTES "Long-run level").
- Feature set ("transformed characteristics", forms from RESEARCH_NOTES): prem25, gp_log2, synd_log2, quart_steps(+first_time), resp_log2(+no_request), lev in sectors 1/4/6 (+lev elsewhere), dtf_hinge, dtd_halvings, roll10; optional shrunk sector effect.
- Experiments (dev walk-forward, history only):
  X1 RiskCalc-style class scorecard (empirical tercile classes, equal weights, fitted multiplier + level).
  X2 notes at face value (11 usable notes, fixed weights, level matched).
  X3 vetted notes (fixed weights: N02,N12 halved; N04,N08,N10 dropped; N05 only sectors 1,4,6), level matched.
  X4 index member: Bayesian regression of clipped log multiple, prior = vetted notes, year random effect.
  X5 logit member: MAP logit with the same prior.
  X6 plain average of members.
  X7+ sector effect, prior strength, leave-one-year-out check of the data-rich regime.

## E0d confounding and shapes (look6.txt)
- resp_log2 ~ dtd_halvings r=0.568; synd_log2 ~ dtd_halvings 0.344; resp_log2 ~ synd_log2 0.312; lev ~ prem25 0.280. A common "hurried, widely shopped process" factor: N10 (univariate) is the confounded one.
- Dose-response in mean log multiple is monotone for response_days (0.353 -> 0.024, none: 0.444), syndicate_breadth (0.443 -> 0.025), gp_commitment (0.100 -> 0.518), entry premium (0.523 -> 0.151).
- deal_to_fund_ratio: loss 0.305 (0.10-0.15, n=82), 0.333 (0.15-0.20, n=21), 0.250 (>0.20, n=8): N11's size not visible (9 losses in 29 above 15%).
- Template design: mean-matched level (running rate), eta in log-odds units; index member = generalized ridge on clipped log multiple, penalties 3.29/sd_j^2 (deal-equivalents), year random effect penalty 18, sector penalty 36; logit member = MAP logit, same prior.

## Dev walk-forward results (incumbent -0.2132940604)
| exp | eval | what | score | AUC | cal slope |
|---|---|---|---|---|---|
| X2 | E000004 | 11 notes at face value, fixed weights, level matched | -0.213064 | 0.686 | 0.435 |
| X3 | E000005 | provenance-weighted notes, fixed weights | -0.195220 | 0.697 | 0.750 |
| X1 | E000006 | RiskCalc-style empirical tercile classes, 26 fields, equal weights, fitted multiplier | -0.215816 | 0.510 | -0.067 |
| X4 | E000007 | index member (log-multiple regression, prior = X3 weights) | -0.195419 | 0.688 | 0.783 |
| X5 | E000008 | logit member (MAP logit, same prior) | -0.195043 | 0.690 | 0.786 |
| X6 | E000009 | plain average X4+X5 | -0.195052 | 0.690 | 0.791 |
- Face-value notes rank (AUC 0.686) but are far too extreme (slope 0.435): no gain. Provenance weighting alone gives +0.0181 over incumbent.
- Empirical classes (the angle's first method without the notes' forms) fail walk-forward: too few outcomes per class.
- Walk-forward updating adds nothing over the fixed provenance-weighted weights on dev (members are twins, corr 0.998). Slope ~0.78: still too extreme.
- Next: leave-one-year-out diagnostic (fit() table minus scored year) to see the data-rich regime that selection is in (577+ outcomes).

## Correction: the incumbent's DEV score is -0.217077 (series E000001/E000002), not -0.213294 (that is its exact SELECTION score from `state`).
Paired vs incumbent on dev, year clusters (paired_wf.txt): X2 +0.004012 (t 0.25); X3 +0.021857 (t 1.66); X1 class +0.001261 (t 0.92, nearly identical to incumbent until year 11);
X4 +0.021657 (t 1.75); X5 +0.022033 (t 1.78); X6 +0.022025 (t 1.78). Year 12 is the bad year for every notes-based variant (-0.055): high entry premium cohort that did well.

## Leave-one-year-out diagnostic (fit() table minus the scored year; data-rich regime, NOT walk-forward)
| exp | eval | what | score | AUC | cal slope |
|---|---|---|---|---|---|
| L3 | E000010 | fixed provenance-weighted notes | -0.190283 | 0.7085 | 0.870 |
| L6 | E000011 | avg(index, logit), prior scale 1 | -0.191473 | 0.7014 | 0.946 |
| L6s | E000012 | avg(index, logit) + shrunk sector effect | -0.189712 | 0.7117 | 0.948 |
Paired (paired_loyo.txt): L6-L3 -0.001190 (se 0.002135); L6s-L3 +0.000571 (se 0.002057); L6s-L6 +0.001761 (se 0.001822, 6/10 years).
- With ~530 training outcomes, updating the weights is not better than leaving the provenance-weighted notes fixed (difference inside noise); updating calibrates the slope (0.87 -> 0.95).
- Sector effect: +0.0018, t ~1 by year clusters; supported by the F-test on log multiple. Keep, shrunk.
- look7.txt: posterior coefficients at n=570 stay near the prior for prem/no_request/gp; resp 0.24-0.25 (claim 0.405), dtf 0.30-0.32 (claim 0.47), first_time +0.13..0.17.
## Remaining plan
- eval 10: LOYO avg+sector with prior scale 0.6 (tighter trust in notes) vs L6s.
- eval 11: final config walk-forward (official dev record).
- eval 12 (red-team): same learner with prior means ZERO (no notes), walk-forward: does the gain survive without the in-sample-vetted prior?

## Evals 10-12
- E000013 LOYO avg+sector, prior scale 0.6: -0.188872; vs scale 1 (E000012) +0.000841 (se 0.000601, t 1.40, 6/10 years). Tighter trust in the notes is mildly better. Adopted, no further tuning of this knob.
- E000014 FINALIST final_v1 (avg(index, flag) + sector, prior scale 0.6, history only) dev walk-forward: -0.192320; vs incumbent +0.024756 (se 0.013325 by year clusters, t 1.86, 7/10 years); vs X6 +0.002731 (t 1.85, 8/10).
  cal slope 0.806 in walk-forward comes from the drifting running-rate level (0.18 -> 0.39 by year), LOYO slope is 0.94: no multiplier applied.
- E000015 RED-TEAM x7_zero: same learner, prior means ZERO (generic ridge, scale 2): -0.202374; vs incumbent +0.014703 (t 1.57, 6/10 years).
  => about 60% of the walk-forward gain survives without the notes' prior means; the notes add ~0.010 when outcomes are few.
- Finalist code: cands/final_v1/candidate.py (no fit(); identical output to template config t_final, max abs diff 2.2e-16).

## Close of round 1, stage "ind" (seat I.8)
- Selection look (1 of 2 used): E000016, finalist cands/final_v1/candidate.py (cand d59e1381f538): coarse score -0.1932977423 (bucket step 0.006665), incumbent -0.2132940604, beats_incumbent_by_one_paired_se = true, health ok, 480 deals.
- Messages posted: M000001 fact notes vs data; M000002 dead end sponsor identity; M000003 fact cohort effects; M000004 dead end RiskCalc shapes;
  M000005 dead end empirical class scorecard (E000006); M000006 dead end notes at face value (E000004); M000007 result provenance-weighted fixed scorecard (E000005);
  M000008 result red-team zero-prior learner (E000015); M000009 fact leave-one-year-out diagnostics (E000010-E000013); M000010 result finalist dev (E000014); M000011 result finalist selection = ENTRY (E000016).
- Dev evaluations used: 12 (E000004-E000015). No background jobs were started.
- What survived from the angle (FIELD_NOTES): "few fitted weights" (weights from outside the table, lightly updated), "long-run level" (pooled matured rate; cohort check passed), "plain average of simple models" with the index-from-log-multiple member.
  What did not: empirical classing of each field (no gain walk-forward), the carried-over shapes (growth U, margin, size, age, CEO tenure), leverage over entry multiple.
- What I could not check:
  * whether the gain holds on a confirmation slice and on the host's random-outcome control;
  * whether year-level composition effects (a cohort's mean predicted risk) are real: 15 matured cohorts, year 12 went against them;
  * whether weights drift after year 14 (halves differ for leverage in sectors 1,4,6 and the deal-to-fund hinge, inside noise);
  * prior scale below 0.6, a multiplier below 1, customer concentration (t -2.2 on log multiple) and missing-value flags: left untested to stay within 12 dev runs.
- The assumption the conclusion leans on most: that the notes from large multi-variable samples (N01, N03, N07, N09, N11, N05 in its sectors) describe the held-out years as they describe years 0-14.
- Next, if there were another stage: test a third fixed-weight member, a leave-one-year-out fitted multiplier inside the candidate, and year-demeaned features against the composition question.
- Code: template.py (all variants via mk.py), cands/<name>/candidate.py, harness.py (smoke test, prints no scores), paired.py (year-cluster paired differences from the evaluator's series files), look1-7.py with outputs look1-7.txt (do not regenerate the .txt files: messages quote them).
