# NOTEBOOK seat I.3 (independent arm, round 1, stage "ind")

## Orientation (written before any computing)
- Task: P(loss) per co-investment deal; score = negative Brier; incumbent = running loss rate (public score -0.2132940604).
- Dev split = public years 5-14 (374 deals). Walk-forward on dev starts with 17 known outcomes. Selection = 12 later years; at its start 577 outcomes known.
- fit() sees public table (outcomes years 0-14) -> in-sample on dev, honest on selection. history-only learner is walk-forward everywhere.
- Bar: one-sided paired test, year clusters (12), gain > 0.002, about 1.8 SE. Control data set with random outcomes: no skill should show there.
- 12 research notes with odds ratios; reliability varies (N02: 64 deals; N12: 48 deals; N04: different population; N06 uses add_ons = post-decision, not usable at decision time; N10 univariate, N08 survey, N05 three sectors only).
- Budget: about 12 dev evals, 2 selection looks, then one result message.

## Plan (hypotheses)
1. EDA: check each note against the public table (logistic fits, univariate and joint), missingness, time drift, year (vintage) effects, sponsor effects.
2. Candidate A: prior-only logistic with note odds ratios (intercept from running loss rate). Tests whether notes carry signal walk-forward.
3. Candidate B: Bayesian/ridge logistic centred on vetted note priors, updated on history (walk-forward), optionally warm-started from fit().
4. Candidate C: adds what the data show beyond the notes (sponsor effects, vintage proxy) only if evidence is clear.

## EDA1 (eda1.py -> eda1.txt)
- 773 deals, 570 known outcomes, loss rate 0.314. Yearly loss rate swings 0.16..0.48 (n about 30-45 per year): vintage effects look real.
- Missing: response_days 244, sponsor_prior_quartile 169, customer_concentration 330, ceo_tenure 92, rollover 50, growth 40, margin 27.
- 106 sponsors; deals per sponsor 1..64 (median 5). Big sponsors: 13 (64 deals, loss 0.46 of 41 known), 35 (32; 0.45 of 20), 61 (26; 0.29), 47 (23; 0.16 of 19), 16 (22; 0.12 of 16). Possible sponsor effect; gp_commitment looks sponsor/fund linked (big sponsors have low gp%).
- sector_median_multiple is a per (sector, year) market level; yearly mean moves 9.4..13.1.
Next: eda2 = logistic fits per note (univariate + joint) vs the note odds ratios.

## EDA2 (eda2.py -> eda2.txt): notes vs public table, joint logistic on 570 known outcomes (log-odds coef, se)
note value in [] ; joint estimate (se)
- N01 log2(resp/6) [0.405]: 0.099 (0.135); univariate 0.222 (0.116). Weaker than note, 2.3 se below.
- N09 resp missing [-0.431]: -0.560 (0.223). Agrees.
- N02 log2(synd/2) [0.916]: 0.370 (0.114). Real, less than half the note (note n=64).
- N03 quartile step [0.263]: 0.181 (0.103). Agrees.
- N04 first-time sponsor [-0.357 vs established]: +0.514 (0.277) vs top quartile. Sign opposite to note (note population = minority growth).
- N05 leverage per turn [0.405]: 0.175 (0.099). Weaker; note sample = 3 sectors (1,4,6) -> check interaction.
- N07 log(entry/secmed) [1.508]: 1.302 (0.465). Agrees.
- N08 rollover per 10pt [-0.223]: +0.031 (0.054). Note refuted (survey).
- N10 log2(days/15) [-0.336]: -0.015 (0.151) joint; univariate -0.232 (0.120). Confounded as the note itself warns.
- N11 dfr above 10% [0.470 per 5pt]: 0.005 (0.261). Weak evidence either way (few deals above 10%).
- N12 log2(gp/2) [-0.799]: -0.420 (0.114). Real, about half the note (note n=48).
- N06 add_ons: post-decision field, not available for the current deal.
- Extras (added one at a time to the note model): sector3 (business services) -0.916 (0.337), fee1 +0.345 (0.197), growth-missing +0.637 (0.394); all others |z| < 1.3. No year trend.
- Yearly loss rate sd 0.101 vs binomial 0.075: some vintage clustering; nothing obviously predictable at decision time.
Next: eda3 = feature correlations, leverage x sector, sponsor effect (within/between), stability across halves.

## EDA3 (eda3.py -> eda3.txt)
- Feature correlations: lresp~ldays -0.45, lsynd~ldays -0.34, lresp~lsynd 0.27, lev~prem 0.28, qstep~qmiss -0.56. days_to_decide is a proxy of response time and breadth: explains why N10 holds univariately and vanishes jointly.
- Leverage x sectors of N05's sample (1,4,6): main 0.020 (0.125), interaction 0.431 (0.206), dLL 2.41. Leverage effect about 0.45 inside those sectors (note says 0.405), about 0 outside. Per sector noisy (sector 6 alone shows none; sector 7 negative).
- Halves: lev -0.05 (0.14) in years 0-7, 0.45 (0.15) in years 8-14; respmiss -0.90 (0.31) then -0.16 (0.34). Others stable (lsynd 0.47/0.26, lgp -0.44/-0.47, prem 1.15/1.44).
- dfr (N11): r>0.10 deals (111) lose 0.306 vs 0.316 below; no trace of the note in any functional form.
- Sponsor: gp effect is both within sponsor (-0.338, se 0.121) and between sponsors (-0.667, se 0.331). Time-respecting sponsor residual (shrunk mean residual of the sponsor's resolved deals): coef -0.49 (1.91), dLL 0.03 -> no usable sponsor random effect. Dead end candidate.
- Year residuals after the 10-feature model: z from -2.15 to +2.63 (years 0, 6, 12 beyond 2): vintage shocks remain, not explained by features.
- Quadratics: none clear (lresp^2 -0.18, se 0.10).
Decision so far: model = logistic with note-centred priors (credibility-weighted), walk-forward refit from history only (honest on dev, uses 577+ outcomes on selection). Drop N08 rollover, N10 days, N06. Leverage split by sector group. Sector effects shrunk.
Next: eda4 = is the continuous `multiple` usable as a more efficient target? plus feature drift by 5-year block (incl. pending years 15-19).

## EDA4 (eda4.py -> eda4.txt): the continuous outcome
- log(multiple): mean 0.305, sd 0.704, skew 0.18, excess kurtosis 1.34; density continuous through multiple = 1 (no two-part kink). 
- OLS of log(multiple) on the 10 features: sigma 0.656, R2 0.151; t: lresp -2.18, respmiss 2.71, lsynd -3.82, qstep -4.02, qmiss -2.89, lev_cyc -2.07, lev_oth -0.39, prem -3.82, dfr -0.47, lgp 3.99.
- Ratio OLS coef / logit coef about -0.30..-0.37 for the well-estimated features (lsynd -0.313, lgp -0.303, respmiss -0.304, prem -0.367). A logistic noise of sd 0.656 has scale 0.36: consistent with log multiple = a - s*eta + s*Logistic noise, loss = (multiple < 1) -> P(loss) = logistic(eta) exactly. Hypothesis H-latent.
- If H-latent holds, the continuous outcome gives the same betas with se about 0.78x (about 1.65x the data).
- OLS-implied logit coefs (b/-0.357): lresp 0.22, respmiss -0.47, lsynd 0.32, qstep 0.33, qmiss 0.64, lev_cyc 0.26, lev_oth 0.04, prem 1.38, dfr 0.10, lgp -0.36.
- Year mean residual sd 0.152 vs 0.106 expected from noise; lag autocorr of yearly means -0.36, 0.15, -0.47, 0.12, 0.09 (lag 5), -0.14: no usable persistence at the 5-year horizon.
- Drift: qstep mean rises 1.05 -> 1.62 by years 15-19, qmiss falls 0.28 -> 0.12, entry/secmed levels fall in 15-19; others flat.
Next: eda5 = test H-latent (same betas at several thresholds of multiple = proportional odds), and re-check extras with the continuous target.

## EDA5 (eda5.py -> eda5.txt): H-latent test and extras
- Binary logit of 1[multiple < c] for c = 0.6..3.5: betas of lsynd (0.23..0.43), respmiss (-0.35..-0.71), prem (1.07..2.21), lgp (-0.27..-0.44 up to c=2), lev_cyc roughly stable. NOT stable: qstep 0.16-0.23 for c <= 1.15 but 0.46-0.55 for c = 1.35..2.0; qmiss 0.02 at c=0.6, 0.5-0.9 above. So proportional odds holds near c=1 but sponsor quartile acts more on the upside. Use only thresholds near 1 if at all.
- Location-model loglik: normal -562.52, logistic -543.06 (scale 0.346), t -540.59 (df 4.1). Logistic location model implies P(loss) with loglik -324.33 vs the binary logit's own -321.81 (in-sample), mean 0.320 vs 0.314.
- Extras with the continuous target (OLS t, one at a time): sector0 -2.13, sector3 +2.26, sector5 +3.03; everything else |t| < 2 (fee0 1.85, cc -1.62, ldays 0.75, rollover -0.92, year 0.65). So extras = sector effects only.
- Information gain of an ordinal model over binary (formula 1 - sum pi^3): thresholds 0.75/0.9/1/1.15 -> +18%; adding 1.35 -> +35%; all the way to 2.6 -> +53%.
Plan for dev evals (through the evaluator only):
 * WF = walk-forward from history (the real candidate form). LOYO = diagnostic form: fit() keeps the public table, predict() trains on all public outcomes of other decision years than the current one (n about 530, honest out of sample, the regime of the selection split). LOYO candidates are diagnostics, never finalists.
 * E1 WF naive (all usable notes at face value, no data). E2 LOYO binary + priors. E3 LOYO ordinal near-1 thresholds. E4 sector effects. E5.. prior strength. Last: WF of the chosen spec, then selection.
Next: eda6 = sponsor variance component with continuous residuals, heteroscedasticity, halves stability with OLS.

## EDA6 (eda6.py -> eda6.txt)
- Sponsor variance component on continuous residuals: F=1.184, p=0.132, ICC 0.030; time-respecting sponsor shrunk residual as regressor t=0.14. DEAD END: no sponsor effect beyond the listed fields.
- Year: F=2.131, p=0.0093, between-year sd 0.111 in log multiple (about 0.3 logit). Sector: F=2.998, p=0.0043, sd 0.108; sector mean residuals [-0.168, -0.149, -0.034, 0.159, -0.002, 0.227, -0.059, -0.008] (software and industrials worse, business services and staples better). Sector-year interaction p=0.18.
- No heteroscedasticity in the features (all |t| < 1.5).
- Shapes: quartile loss rates q1 0.194, q2 0.294, q3 0.365, q4 0.317, first-time 0.375 (first-time looks like q3/q4, not better as N04 says). Response: missing 0.227, 1-3d 0.299, 4-6d 0.323, 7-12d 0.402, 13-24d 0.426, >24d 0.250 (n=12). Syndicate: 1: 0.235, 2: 0.239, 3: 0.286, 4: 0.321, 5-6: 0.321, 7-10: 0.487, >10: 0.467 (flat 1-2, jump at 7+). GP%: <1: 0.471 ... >=4.5: 0.178. Premium monotone.
- Halves with OLS: lev_cyc 0.00 (0.07) then -0.17 (0.06); respmiss 0.26 (0.09) then 0.06 (0.08); dfr +0.10 (0.12) then -0.15 (0.10). Each under 2 se. Need a global drift test before believing any drift.

## EDA7 (eda7.py -> eda7.txt)
- Global drift test (10 feature x trend interactions): OLS F=1.161 p=0.314; binary logit LR 8.65 on 10 df p=0.565. No evidence of drift -> treat coefficients as constant, no recency weighting.
- Functional forms (syndicate log2 / hinge / >=7 / linear; gp log / <1; response log / capped; premium log / ratio): all within about 1 loglik unit. Keep the notes' own forms.
- Sector effects in a binary logit with ridge sd 0.3: [0.283, 0.078, 0.18, -0.403, -0.003, -0.075, 0.037, -0.098].
- Large-sample notes (N01, N03, N05 in its sectors, N07, N09, N11) are jointly NOT rejected by the public table (sum of squared z about 10 on 6 df); small-sample notes N02, N12 are right in sign and about 2x too large; N04 wrong sign here; N08 and N10 no effect once the rest is in.

## Model decided (before any eval)
eta = b0 + sum b_k x_k (+ sector effect), P(loss) = logistic(eta); MAP with Gaussian priors N(note value, sd by credibility), refit at every quarter.
priors (mean, sd): lresp 0.405,0.15 | respmiss -0.431,0.15 | lsynd 0.916,0.45 | qstep 0.263,0.12 | qmiss 0.04,0.40 | lev_cyc 0.405,0.15 | lev_oth 0.20,0.25 | prem 1.508,0.40 | dfr 0.47,0.20 | lgp -0.799,0.45 | sector 0,0.30
Dropped: rollover (N08), days_to_decide (N10), add_ons (N06, post-decision), sponsor effects, all other fields.
Variant "ordinal": cumulative logit on multiple with cuts 0.75/0.9/1.0/1.15/1.35 sharing the betas; P(loss) = P(multiple < 1).

## Dev evals (split train, round 1, stage ind)
- E000004 c01_notes_face_value.py (WF, 11 usable notes at face value, only intercept learned): score -0.2126121 (se 0.0121), AUC 0.687, calibration slope 0.443, intercept -0.288, ECE 0.123. Ranks well, far too extreme -> no better than the incumbent (-0.2132941). Notes need shrinking by data.
- Incumbent on dev (ledger E000001): mean unit score -0.21708. (-0.2132941 in `state` is its selection-side figure.)
- E000005 c02 LOYO binary, no sector: -0.1916752 (se 0.0073), AUC 0.702, cal slope 0.914. vs E000004: +0.02094 (year-cluster se 0.00514).
- E000006 c03 LOYO binary + sector(sd 0.3): -0.1900570, AUC 0.711, cal slope 0.919. vs E000005: +0.00162 (cluster se 0.00181, t 0.89, 7/10 years). Sector kept: same direction as the continuous ANOVA (p=0.0043), not significant on its own.
- E000007 c04 LOYO ordinal (cuts 0.75/0.9/1/1.15/1.35) + sector: -0.1899214, AUC 0.713, cal slope 0.908. vs E000006: +0.00014 (cluster se 0.00170, t 0.08, 5/10 years). DEAD END at n about 530: the continuous outcome adds nothing measurable; binary kept (simpler).
(paired differences: paired.py on the evaluator's per-deal files -> paired_1.txt)
Next: eda8 = scan of unused fields for nonlinear effects, deal-flow and sector-heat proxies for the vintage shock.

## EDA8 (eda8.py -> eda8.txt): scan of everything not in the model (base = 10 note features + sector dummies; continuous target F-test | binary LR test)
- Quintile-bin tests of all 24 other/raw fields: none below p=0.05 on either target except nothing (smallest: employees p=0.084 OLS). Interactions among main features: lsynd x prem p=0.036 OLS (0.36 binary), qstep x lsynd 0.060 binary; nothing below 0.01.
- Vintage proxies: deals in quarter / trailing 4 / 8 quarters p > 0.13; sector heat p=0.19-0.39; market heat (year mean of sector median multiple vs past years) p=0.077 OLS, 0.016 binary, but it is a year-level variable with 15 clusters -> not usable evidence.
- DEAD END: no unused field, interaction or vintage proxy to add.
Remaining question: prior strength. E5 LOYO data-only weak ridge (use_notes False, scale 3.33), E6 LOYO prior_scale 0.5, E7 LOYO prior_scale 2.
- E000008 c05 LOYO data-only weak ridge (no note means, sds x3.33) + sector: -0.1922944, AUC 0.701, cal slope 0.950.
- E000009 c06 LOYO prior_scale 0.5: -0.1899082, AUC 0.714, cal slope 0.849 (more extreme than warranted).
- E000010 c07 LOYO prior_scale 2.0: -0.1912799, AUC 0.706, cal slope 0.920.
- Order: notes x0.5 sd (-0.18991) ~ notes x1 (-0.19006) > notes x2 (-0.19128) > no notes (-0.19229). Paired numbers in paired_2.txt.
- E000011 c08 WF binary + sector (the real candidate form): -0.1935286 (se 0.0103), AUC 0.701, cal slope 0.734, mean p 0.294 vs loss rate 0.307. vs incumbent E000001: +0.02355, year-cluster se 0.01465, t 1.61, 7/10 years (paired_3.txt). vs notes at face value E000004: +0.01908 (cluster se 0.00361), 10/10 years.
- By year (byyear_1.txt): model loses to the incumbent in y005 (-0.027), y010 (-0.011), y012 (-0.065; that vintage lost 0.179 while its deals looked riskier than average). Wins y006 +0.099, y008 +0.060, y011 +0.049.
- Walk-forward is overconfident (slope 0.73) while LOYO at n about 530 is nearly calibrated (0.92): in the small-n regime the prior means dominate, and the two strongest features carry the two small-sample notes at face value (N02 0.916, N12 -0.799; the table says 0.37 and -0.42).
Decision: prior set P2 = a sceptical reading of the two small-sample notes, shrunk for their sample size before seeing data: lsynd 0.46 sd 0.21 (64 deals), lgp -0.35 sd 0.22 (48 deals). Others unchanged. Test LOYO (must not get worse) and WF (should get better).
- E000012 c09 LOYO binary + sector, priors P2: -0.1895215, AUC 0.713, cal slope 0.955. vs E000006 (P1): +0.00054 (cluster se 0.00035, t 1.54, 6/10 years).
- E000013 c10 WF binary + sector, priors P2: -0.1931884 (se 0.0105), AUC 0.701, cal slope 0.819. vs E000011 (P1 WF): +0.00034 (cluster se 0.00232). vs incumbent E000001: +0.02389, cluster se 0.01291, t 1.85, 7/10 years (paired_4.txt).
- P2 adopted: no worse out of sample at n about 530, calibration slope closer to 1 in both forms.
Finalist candidate so far: c10_wf_binary_sector_p2.py (cand of E000013).
Last local check before selection: add_ons as a sponsor trait (N06 indirect use).
- eda9 (eda9.txt): add_ons has no sponsor trait (ANOVA F=1.117 p=0.229; sponsor's past mean add_ons vs later loss r=-0.061 p=0.379). N06 has no decision-time use. DEAD END.
- E000014 c11 WF ordinal + sector, P2: -0.1935199, cal slope 0.784. vs E000013 (binary): -0.00033 (cluster se 0.00180, 3/10 years). Continuous outcome does not help walk-forward either. DEAD END confirmed.
FINALIST = c10_wf_binary_sector_p2.py (binary, sector effects, priors P2, history only). 11 dev evals used.

## Selection look (1 of 2 used)
- E000015 c10_wf_binary_sector_p2.py on selection: coarse score -0.1932977423 (bucket step 0.0066654), incumbent -0.2132940604, beats_incumbent_by_one_paired_se = true, health ok, 480 deals. No tuning after this look.

## Blackboard (all author I.3, round 1)
M000001 fact notes vs public table | M000002 dead_end notes at face value (E000004) | M000003 fact leverage only in N05's sectors | M000004 fact structure of the multiple |
M000005 dead_end cumulative logit on the multiple (E000014, E000007) | M000006 dead_end sponsor effect | M000007 dead_end add_ons / N06 | M000008 dead_end unused fields, interactions, vintage proxies |
M000009 fact no drift | M000010 fact sector effects | M000011 method cand_base.py WF/LOYO + mk.py + paired.py | M000012 fact value and tightness of note priors |
M000013 result WF dev (E000013) | M000014 result FINALIST on selection (E000015).
(First post of the prior-value fact was rejected because its rationale did not name M000001; reposted as M000012.)

## Closing entry
Tried: 11 dev evaluations (E000004 to E000014), 1 selection look (E000015), 9 local data studies (eda1..eda9, no scores computed locally).
Learned: the notes rank deals (AUC 0.687 at face value) but are about twice too extreme; six signals are confirmed by the table; a logit with note-centred priors beats a data-only fit by +0.00224 (se 0.00126) at about 530 outcomes; sector adds +0.00162 (se 0.00181); the continuous multiple, sponsor identity, add_ons and all other fields add nothing measurable.
Finalist: c10_wf_binary_sector_p2.py (cand 616481994f19). Code base: cand_base.py + mk.py; diagnostics smoke.py, paired.py, byyear.py, gradcheck.py; messages in msgs/.
Would do next: (1) a global calibration slope learned from history (walk-forward slope is 0.819 while outcomes are scarce; irrelevant once about 500 outcomes are known); (2) test N11 and N01 priors one at a time as outcomes accumulate; (3) year-level study of the vintage shock when more years are resolved.

## What I could not check
- Whether the coefficients stay what they were after year 19: the drift test covers years 0-14 only (F=1.161 p=0.314; LR p=0.565).
- Whether N11 (fund share above 10%) and N01 (response days) hold at the notes' size: the table gives 0.005 (0.261) and 0.099 (0.135); the finalist carries about 0.30 and 0.23 because the notes come from 2,900 and 2,300 deals.
- Whether the leverage split by N05's sectors is real: it was chosen with all public outcomes in view (interaction 0.431, se 0.206), so no dev score tests it.
- The vintage shock (year F=2.131, p=0.0093): no decision-time proxy could be tested with only 15 resolved years.
- The gain in units of the gate's clustered standard error on unseen years: the selection reply gives a coarse score and the one-se bit only; on dev the walk-forward t is 1.85 on 10 years.
- The host's control data set (random outcomes): not something a seat can run; I ran no placebo of my own.
- Per-prior ablations and other sector prior widths: not run (budget).
Assumption the conclusion leans on most: the relation between the note signals and a loss in the later years is the one seen in years 0-14.
No background jobs were started; nothing is left running.
