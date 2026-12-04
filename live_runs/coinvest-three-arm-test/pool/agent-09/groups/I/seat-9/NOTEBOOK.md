# NOTEBOOK seat I.9 (independent arm, round 1, stage "ind")

## Orientation (from PROBLEM.md, CANDIDATE.md, RESEARCH_NOTES.md)
- Score = negative Brier of P(loss). Dev = train years 5-14 (374 deals), walk-forward only if I learn from `history`.
  A model fitted in `fit` is in-sample on dev -> dev score is not honest. Selection = 12 later years (20-31?),
  577 outcomes known at its first quarter.
- Incumbent = running loss rate of known outcomes. Coarse SELECTION score -0.2132940604 (from `SW state`); its DEV score is
  -0.21707659920840533 (E000016, see CORRECTION below; I first mistook the selection figure for the dev one). Selection bucket step 0.00667.
- Release gate: paired test clustered by decision year (12 clusters), gain > 0.002 and ~1.8 SE.
  Deals of the same year share outcomes -> year effect; base rate may drift.
- Notes, my prior trust (sample, design):
  - N01 response_days OR 1.5/doubling vs 6d (n=2300, multivariate) HIGH
  - N09 response_days missing OR 0.65 vs 6d (n=2300) HIGH
  - N03 sponsor_prior_quartile OR 2.2 bottom vs top, linear in 3 steps (n=3100) HIGH
  - N07 entry/sector median: +25% premium -> OR 1.4 (n=2700, multivariate) HIGH
  - N11 deal_to_fund: flat to 10%, x1.6 per 5 points to 20% (n=2900, multivariate) HIGH
  - N05 leverage OR 1.5/turn (n=880, three sectors only: 1, 4, 6) MEDIUM, maybe sector-specific
  - N10 days_to_decide OR 1.4 per halving (n=1150, univariate -> confounded?) LOW-MEDIUM
  - N08 rollover OR 0.8/10pts (n=520, a survey) LOW
  - N04 first-time sponsor OR 0.7 (n=410, different population: minority growth) LOW
  - N02 syndicate breadth OR 2.5/doubling (n=64) LOW (tiny sample, likely inflated)
  - N12 gp_commitment OR 0.45/doubling (n=48) LOW (tiny sample)
  - N06 add_ons: post-decision field, NOT available at decision time -> unusable (trap)

## Plan
1. Look at the public table: base rate by year, missingness, univariate log-odds vs the notes.
2. Candidate family: logistic regression fitted on `history` at each call (honest walk-forward), with
   Gaussian priors centred on the notes' log odds ratios (tight where the note is trusted), zero-centred
   shrinkage for un-noted features. Intercept from the running loss rate.
3. Experiments (dev): (a) notes-only fixed coefficients + running intercept; (b) Bayesian update of them;
   (c) with/without low-trust notes; (d) prior strength; (e) year-effect handling.

## Data look 1 (explore1.py -> explore1.txt)
- 773 deals, 570 known, loss rate 0.314. Yearly loss rate 0.16..0.48 (sd ~0.10 vs binomial 0.075) -> real year clusters.
- response_days missing: loss 0.227 (n=185) vs present 0.356 -> agrees with N09.
- quartile 1/2/3/4: 0.194/0.294/0.365/0.317; first-time (NaN) 0.375 (n=144) -> N04 (OR 0.7) looks WRONG here (opposite sign).
- syndicate breadth: 1-2 ~0.24, 6-9 ~0.44-0.6 -> direction of N02 holds; size to check.
- 106 sponsors, one with 64 deals; median 5 deals.
- Missing: customer_concentration 43%, response_days 32%, quartile 22%, ceo_tenure 12%, rollover 6.5%, growth 5%, margin 3.5%.
- No reason to use fit(): on selection train == history at first quarter. Learn from history -> dev is honest walk-forward.
- Dev regime has far fewer known outcomes (17..392) than selection (577..~1050): dev overstates estimation noise.

## Data look 2 (explore2.py -> explore2.txt): notes vs multivariate logistic fit on 570 known deals
beta(data) +- se  vs  note log-odds:
- resp_log2      +0.10 +- 0.14  vs +0.405  (2.3 se below the note; collinear with days 0.44 and synd 0.28)
- resp_missing   -0.56 +- 0.22  vs -0.431  agree (N09 holds)
- synd_log2      +0.37 +- 0.11  vs +0.916  right sign, note inflated (n=64)
- quart_lin      +0.55 +- 0.31  vs +0.788  agree (N03 holds)
- first_time     +0.24 +- 0.22  vs -0.357  N04 wrong sign here (other population)
- leverage       +0.17 +- 0.10  vs +0.405  but in sectors 1,4,6: +0.455 +- 0.17; other sectors +0.02 +- 0.13 -> N05 holds only in its own sectors
- prem_25        +0.31 +- 0.11  vs +0.336  agree (N07 holds)
- rollover_10    +0.03 +- 0.05  vs -0.223  N08 (survey) not in the data: ~0
- days_halvings  +0.01 +- 0.15  vs +0.336  univariate +0.23, vanishes with resp/synd in the model -> N10 confounded
- dtf_hinge      +0.01 +- 0.26  vs +0.470  data uninformative (only 117 deals above 10%); note is high quality
- gp_log2        -0.42 +- 0.11  vs -0.799  right sign, note inflated (n=48)
Pattern: big multivariate samples hold; tiny samples have right sign and ~2x size; survey/other-population/univariate fail.
Next: unlisted features, sponsor effect, shape of `multiple`, year effects (explore3).

## Data look 3 (explore3.py -> explore3.txt)
- Base model (resp_log2, resp_missing, synd_log2, quart_lin, first_time, lev_cyc, lev_other, prem_25, dtf_hinge, gp_log2): nll 321.7 vs null 354.7.
- No unlisted feature adds anything (all |z| < 1.5 added one at a time): data_room, employees, age, deck pages, site visits,
  board seats, auction rounds (z +1.4), advisor tier, fee terms, region, growth, margin, customer conc., CEO tenure, missing flags.
  Sector dummies LR 13.5 on 7 df (p 0.06): sector 3 low, sector 0 high -> at most a shrunk sector intercept.
- Year clusters: sum z^2 of yearly residuals 24.6 on 15 df; no usable autocorrelation (lag1 -0.46, lag5 +0.26). Not predictable.
- Sponsor effect: sum z^2 108 on 96 sponsors; past-residual of the same sponsor has no predictive value (LR 0.00). Skip.
- `multiple`: log multiple sd 0.70, kurtosis 1.3, no gap at 1. OLS of log(multiple) on the base features gives the SAME signs with
  larger t (quart -4.05 vs logit z 1.77; resp_log2 -2.16 vs 0.92; synd -3.83; prem -3.76; gp +4.03). Ratio logit/OLS ~ -2.8..-3.3
  for synd, prem, gp, resp_missing = 1/scale of a logistic error with the observed resid sd 0.656 (1/s = 2.76).
  -> the multiple looks like a location-shift model; a continuous / ordinal likelihood can sharpen the loss coefficients (~1.5x data).
- add_ons: post-outcome (corr with loss -0.37) -> cannot be a feature (N06 unusable).
Next: test proportional odds across thresholds of the multiple (explore4), then build candidates.

## Data look 4 (explore4.py -> explore4.txt): slopes of 1[multiple < c] at c = 0.6 .. 3.0
- synd, resp_missing, prem, gp: about the same slope at every cut (proportional odds holds).
- quart_lin: 0.50/0.47/0.55 at c=0.6/0.8/1.0 but 0.99/1.39/1.66 at 1.25/1.6/2.1 -> sponsor quality moves the UPSIDE more than the loss odds.
- lev_cyc: 0.39/0.45/0.35 near 1, fades to 0.05 at c=3 -> leverage moves the downside.
- resp_log2: 0.25/0.11/0.23 at 0.8/1.0/1.25 -> the c=1 value is the low one; ~0.2 is the local consensus (note 0.405).
- dtf_hinge: 0.22/0.00/-0.03 near 1, ~0.1 elsewhere: data stay below the note's 0.47 at every cut.
- No density jump of log multiple at 0 -> one continuous outcome, not a two-stage draw.
=> A full regression on log(multiple) would bias the loss slopes (quartile up, leverage down). Only cuts close to 1
   (0.8, 1.0, 1.25) are safe to pool; information gain of that 4-category ordinal model over the binary one ~1.26x. Small.

## Decisions so far
- Model: logistic regression on 10 features, MAP fitted on `history` at every call (no fit()), Gaussian priors centred on the notes.
- Drop: rollover (N08), days_to_decide (N10), add_ons (N06), all unlisted features, sponsor and sector intercepts (no evidence).
- Prior means: big multivariate notes at face value (N01, N03, N07, N09, N11; N05 in its own sectors);
  tiny-sample notes (N02, N12) halved with a wide sd; first-time sponsor (N04) centred at 0.
- Dev ladder: E1 all notes at face value, fixed; E2 trusted notes fixed; E3 MAP with note priors; E4 data-only ridge;
  E5 local ordinal likelihood; then prior-width robustness.

## Data look 5 (explore5.py -> explore5.txt)
- Curvature: only resp_log2^2 borderline (-0.19 +- 0.10, LR 3.96, one of 7 tests) -> keep linear. Premium linear vs log ratio: same fit.
- Quartile dummies vs q1: +0.40, +0.73, +0.52 (se 0.33) -> linear form is fine. dtf: no shape shows anything in the data.
- Halves (years 0-7 vs 8-14): lev_cyc 0.09 vs 0.90, resp_missing -0.89 vs -0.10, synd 0.51 vs 0.21 (1.4-2.2 sigma each); gp -0.45 both, prem 0.31/0.29.
- Years 15-19 covariates: mean fitted p 0.314 (same as before); fewer first-time sponsors (12% vs 25%), premium mean ~0.
- Feature ranges noted for clipping (resp_log2 -2.6..2.9, synd -1..3.3, prem_25 -1.75..4.75, gp_log2 -3.1..2.4).

## Dev evals 1-4 (binary logit, intercept always learned from history; incumbent dev -0.21708, E000016 - corrected, see below)
| eval | candidate | dev score | se | auc | calib slope |
| E000004 | c01 all notes at face value, fixed slopes | -0.21222 | 0.01204 | 0.687 | 0.453 |
| E000005 | c02 trusted notes fixed (tiny samples halved, N04/N08/N10 dropped) | -0.19418 | 0.00976 | 0.700 | 0.780 |
| E000006 | c03 MAP, priors = c02 means, sd 0.15-0.30 | -0.19369 | 0.00966 | 0.694 | 0.838 |
| E000007 | c04 data only, zero-centred sd 0.5, 12 features | -0.20825 | 0.01110 | 0.615 | 0.603 |
- Face-value notes are overconfident (slope 0.45) and gain only 0.0049 over the incumbent's dev -0.21708 (corrected); weighting notes by their sample fixes it.
- Learning on top of trusted notes adds little on dev (data-poor: 17..392 outcomes); data alone is far behind there.
- Calibration slope still < 1 (0.78-0.84): note sizes on average a bit too large for this deal flow.
Next: E5 global note-trust scale (rank-one prior), E6 wider priors, E7 local ordinal likelihood.

## Posted so far: M000001 (fact: notes vs table), M000002 (dead end: face-value notes, E000004), M000003 (result: MAP with note priors, E000006)

## Data look 6 (explore6.py -> explore6.txt): leave-one-year-out held-out log-likelihood per deal, ~530 training deals per fold
(data diagnostic for the data-rich regime; NOT an evaluator score; prior means were set with the whole table in view)
- intercept only -0.62565; trusted notes fixed -0.57967; MAP sd x0.5 -0.58100; x1 (c03) -0.58232; x2 -0.58438; x4 -0.58607; data only -0.58658
- note-trust scale (rank-one prior) -0.58238 / -0.58252: no change -> drop that idea.
- ordinal likelihood on cuts of the multiple, sd x1: 0.8/1/1.25 -0.58145; 0.6..1.6 -0.58052; 0.6..3.0 -0.57997 (vs binary -0.58232; se of differences ~0.002)
- Reading: even with 530 outcomes, slopes learned from loss alone do not beat fixed trusted-note slopes; looser priors are worse,
  monotonically. The multiple's cuts make the learning less noisy (more cuts, better), and pull resp_log2 back toward the note (0.30 vs 0.24).
- Caveat: quartile is not proportional across cuts (0.55 at 1.0 vs 1.39 at 1.6): full-range cuts push its loss slope up (0.88).
Next: partial proportional odds for quartile (extra slope on cuts above 1); then dev evals of the ordinal candidates.

## Data look 7 (explore7.py -> explore7.txt; ordfit.py = cumulative-logit fitter, gradient checked 1.5e-05)
- LR test of an extra slope on the cuts above 1: quartile LR 4.45 (step, df 1; 6.82 as a ramp on 5 cuts), gamma ~ +0.44;
  lev_cyc LR ~1; all ten features LR 11.8 on 10 df. -> only quartile is non-proportional (it moves the upside).
  With the extra slope the quartile loss slope is 0.66 (weak priors) instead of 0.98 under plain PO.
- LOYO held-out loglik per deal vs binary MAP x1 (-0.58232), se of each difference ~0.002:
  ord3 +0.0009, ord5 +0.0018, ord5 q-step +0.0021, ord7 +0.0023, ord7 q-step +0.0027, ord7 q+lev +0.0028,
  ord7 q-step sd x0.5 +0.0028, sd x2 +0.0021, binary fixed +0.0027.
  -> ordinal with 7 cuts and a free upper-cut slope for quartile equals the fixed-slope model and no longer cares about prior width.
- Full-table mode (ord7 q-step x1): resp_log2 +0.275, resp_missing -0.500, synd +0.356, quart +0.756, first_time +0.143,
  lev_cyc +0.341, lev_other +0.066, prem +0.342, dtf +0.293, gp -0.322.
Decision: main line = ordinal 7 cuts, extra quartile slope above 1, priors x1 (c05). Next dev evals: c05, then prior width.

## Dev eval 5
| E000008 | c05 ordinal 7 cuts + quartile extra slope, priors x1 | -0.19416 | se 0.00961 | auc 0.692 | calib slope 0.826 |
- vs c03 binary MAP -0.19369 and c02 fixed -0.19418: the three are the same within noise on dev (year-by-year differences change sign).
  Dev cannot separate estimation methods that share prior means; LOYO (data-rich) mildly favours the ordinal one.

## Data look 8 (explore8.py -> explore8.txt): unlisted signals again, now with the ordinal likelihood
- Largest drops in penalised deviance (chi2 1 df if null), 33 tried: sector 5 dummy 7.66, log customer concentration 4.00,
  sector 3 dummy 3.19, rollover 3.05; everything else < 2.5. With 33 tries a maximum of 7.7 is unremarkable -> no extras added.

## Data look 9 (explore9.py -> explore9.txt)
- Extra slopes on the two top cuts (2.1, 3.0) for all ten features: LR 15.2 on 10 df (prem alone 5.3) -> top cuts roughly proportional. Keep 7 cuts.
- LOYO calibration slope of held-out log-odds: fixed notes 0.763 (se 0.112), binary MAP 0.807, ord5 0.829, ord7 0.853 (se ~0.125).
  All below 1 by 1.2-2.1 se: the trusted note sizes look ~15-25% too large as a whole for this deal flow; not significant.
  Rank-one "trust scale" prior did not improve held-out loglik (look 6), so no calibration layer added. Open risk, recorded.
- Decision: finalist line = c05 (ordinal 7 cuts, quartile extra slope, priors x1). Next: sponsor structure (explore10).

## Data look 10 (explore10.py -> explore10.txt): sponsors
- Quartile changes within a sponsor (74 of 92 multi-deal sponsors; a run lasts ~12 quarters): each new fund brings a new quartile.
- A sponsor's earlier known outcomes do not predict (deviance drop 1.12 / 0.12; sign of the loss residual even negative) -> no latent skill visible.
- Weak hints, each p~0.03 among ~45 things tried, NOT used: mean earlier quartile minus current (+0.17 per sd, drop 4.72),
  deals of the sponsor in the last two years (+0.17 per sd, drop 4.65).
- Feature set is final: the ten note features.
Remaining dev evals: prior width x0.5 / x2 on the ordinal model, and a control with face-value prior means (no look at the table).

## Dev evals 6-8 (ordinal 7 cuts + quartile extra slope)
| E000009 | c06 priors sd x0.5 | -0.19305 | se 0.00941 | auc 0.699 | calib slope 0.829 | twin of c02 (corr 0.996)
| E000010 | c07 priors sd x2   | -0.19817 | se 0.01017 | auc 0.671 | calib slope 0.738 |
| E000011 | c10 control: face-value prior means for all 11 notes, sd by kind of sample only, 12 features | -0.19581 | se 0.00913 | slope 0.746 |
- Dev (17..392 outcomes) prefers tighter priors: x0.5 -0.19305 > x1 -0.19416 > x2 -0.19817. LOYO at ~530 outcomes: flat between x0.5 and x1.
- c10 shows the look at the table matters little once outcomes update the priors: face-value means cost 0.0016 on dev, and
  on the full table c10's mode is the same as c05's (synd +0.346, gp -0.329, first_time +0.086, rollover +0.021, days +0.078).
- Finalist stays c05 (x1): in the selection regime (577+ outcomes) width matters little and x1 is the honest uncertainty.

## Dev evals 9-10
| E000012 | c11 binary MAP, priors sd x0.5 | -0.19313 | se 0.00951 | twin of c06 (corr 0.998) and c02 (0.997)
| E000013 | c09 ordinal 7 cuts plain PO, x1 | -0.19420 | se 0.00963 | twin of c05 (corr 0.9997)
- Same prior width, binary vs ordinal: x0.5 -0.19313 vs -0.19305; x1 -0.19369 vs -0.19416. The multiple adds nothing measurable on dev.
- Late dev years 10-14 (200+ outcomes in history), deal-weighted from brier_by_year: c03 0.2004, c11 0.2015, c06 0.2018, c05 0.2019,
  c02 fixed 0.2036, c10 0.2038, c07 x2 0.2045, c04 data only 0.2049. The x0.5 lead on dev comes from years 5-9 only.
- Full-table modes of x0.5 and x1 differ by <= 0.11 in any slope -> difference of ~0.0003 at most in the data-rich regime. Immaterial.
- Extras by empirical Bayes: mean deviance drop of the 33 unlisted signals 1.27 (1.0 if all null) -> shrink factor ~0.2, gain < 0.0003. Not added.

## DECISION (finalist)
Binary logit with note priors, sd x1 (= c03, my first learning candidate, fixed before any dev feedback), plus a safety net
(any exception -> running loss rate). Reason: ordinal and tighter priors show no dev gain over it; simplest candidate that holds the gain;
x1 is my honest uncertainty about the note sizes and lets 577..1050 selection-period outcomes correct N01/N11 if they are too big.

## Finalist evaluated
| E000014 | final_notes_prior_logit.py (c03 + safety net) dev | -0.1936892961441923 | se 0.00966 | identical per deal to E000006 (corr 1.0)
| E000015 | same file, SELECTION | coarse -0.1932977423 | beats_incumbent_by_one_paired_se = true | health ok | looks used 1 of 2
- Second selection look NOT used: the other candidates are near twins and the score is too coarse to rank them; choosing on it would be tuning on selection.

## CORRECTION (found while preparing the finalist message)
- The incumbent's DEV score is -0.21707659920840533 (se 0.01596), E000016 (cached from E000001). The -0.2132940604 I used above as
  "incumbent dev" is the incumbent's coarse SELECTION score from `SW state` (selection_feedback.baseline_public_score).
- Consequences: M000002 quoted the wrong reference (-0.21329) -> superseded with the right one. Face-value notes (E000004 -0.21222)
  are 0.0049 ahead of the incumbent on dev, not 0.001; still slope 0.453 and 0.018 behind trust-weighted notes.
- Finalist dev gain over the incumbent: -0.19369 vs -0.21708. Selection: coarse -0.1933 vs coarse -0.2133 (three bucket steps of 0.00667).
- Dev evals used: 12 (E000004..E000014 and E000016). Selection looks used: 1 of 2.

## CLOSE of stage "ind" (round 1)
Posted: M000001 fact (notes vs table), M000002 dead end (SUPERSEDED by M000010: wrong incumbent reference), M000003 result (MAP with
note priors, E000006), M000004 fact (multiple, proportional odds), M000005 fact (held-out calibration slope), M000006 dead end
(ordinal likelihood on dev), M000007 dead end (unlisted signals), M000008 dead end (sponsor history), M000009 result (prior width,
face-value control), M000010 dead end (face-value notes, corrected), M000011 result = FINALIST on selection (E000015).

What I tried (12 dev evals, 1 selection look):
- notes at face value fixed (-0.21222), trusted notes fixed (-0.19418), binary MAP with note priors (-0.19369, the finalist),
  data only (-0.20825), ordinal likelihood on 7 cuts of the multiple x1 / x0.5 / x2 (-0.19416 / -0.19305 / -0.19817),
  plain PO (-0.19420), face-value prior means with sample-based sd (-0.19581), binary x0.5 (-0.19313), incumbent (-0.21708).
What I learned:
- The whole gain comes from using the notes as priors weighted by the kind of sample; estimation details (likelihood, width within
  x0.5..x1) are worth < 0.001 and cannot be separated on dev.
- Outcomes alone are not enough at these sample sizes; face-value notes are miscalibrated.
- The multiple is informative in theory (LOYO +0.0027 loglik) but shows nothing on dev; quartile is non-proportional.
Where the code is: final_notes_prior_logit.py (finalist), c01..c11 (variants), make_cands.py / make_ord.py (generators),
ordfit.py (cumulative-logit fitter), explore1..10.py with .txt outputs, late_years.py, functest.py, msgs/.
What I could not check:
- whether the gain holds on a confirmation slice or the vault (selection: one coarse look, bit true);
- the host's random-outcome control;
- whether the calibration slope below 1 (0.84 dev, 0.81 LOYO) is real: if it is, probabilities are ~15% too spread;
- the weak hints not used (consumer-staples and business-services intercepts, customer concentration, sponsor quartile history,
  sponsor deal count): no clean data left to test them;
- paired standard errors of dev differences between my candidates (only per-candidate se from the evaluator).
The assumption the finalist leans on most: the large multivariate notes (N01, N03, N07, N09, N11, N05 in its sectors) are about
the right size for this deal flow; the table disagrees mildly with two of them (N01, N11) and the priors only half follow it.
What I would do next: test a single shrink factor on the log-odds and the two-sponsor-history hints on fresh years.
No background jobs were started.
