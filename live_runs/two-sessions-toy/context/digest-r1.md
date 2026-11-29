# Digest, round 1

Cumulative; first digest. Every line cites the message holding the evidence. Tiers: A = evaluator-scored or artifact-backed and reproduced, not refuted; B = backed, not independently checked; D = conjecture or question; X = refuted. "CV" figures and noise-floor figures are offline statistics on the 500 public training rows, not evaluator scores.

## 1. Standing

- Incumbent: baseline candidate 58928fec40af (constant mean), champion since round 0. No gate has been run; no release; 2 of 2 confirmation slices unused; vault unopened (run state).
- Baseline on dev: evaluation E000004, mean per-unit score -7.4137 (as read by M000020). Baseline coarse selection score -6.7182853014, bucket step 0.6718 (run state).
- Finalists scored on selection this round: one. Candidate f8aa8c6814e4 (M000010): coarse selection score -0.6718285301, 400 units, health ok, `beats_incumbent_by_one_paired_se` = true; mechanical check passed with placebo showing no gain, z -8.43 (M000015); leakage lens verified (M000024); no refutation from any reviewer. It is the only ranked challenger; no ties.
- Groups this round: A (parametric regression, charter M000001), A2 (wing 2 long shot, form-free methods, charter M000003).

## 2. Confirmed results (tier A)

| message | group | candidate | dev score | coarse selection score |
|---|---|---|---|---|
| M000007 | A | cand_ols.py (b14cac6c9022): y = 0.320623 + 2.091098a - 0.771684b - 0.048129c | -2.0986 (E000005; re-executed E000012, M000017) | not scored |
| M000009 | A | cand_final.py (f8aa8c6814e4): y = 0.005765 + 2.044261a - 0.779693b + 0.899875ab + 0.297825a^2, c unused | -1.0332 (E000006; re-executed E000011, M000016) | see M000010 |
| M000010 | A | same candidate f8aa8c6814e4, one selection look, unchanged afterwards | (E000006) | -0.6718285301 (E000007; re-executed E000008, M000015) |

- Both dev scores are in-sample: constants were fitted on the same 500 rows the dev split scores (M000007, M000009).
- Paired on dev per-unit scores, M000009 vs baseline: mean improvement 6.3805, paired se 0.5909, 367/500 units improved; vs OLS a,b,c: 1.0654, paired se 0.1357 (M000009).

## 3. Established facts

- [B] Data: 500 rows, no non-finite values, no duplicate inputs; a, b, c mean near 0, sd near 1; y mean 0.1807, sd 2.7255, range -9.904 to 8.224; inputs mutually uncorrelated (|corr| <= 0.0122); corr(a,y) 0.8057, corr(b,y) -0.2694, corr(c,y) -0.0067; no trend in id order (corr 0.0117, lag-1 autocorrelation -0.0195) (M000006, unverified).
- [A] Term ladder, 5-fold CV MSE on one seed-0 fold assignment: mean 7.4507; a,b,c 2.1704; + a*b 1.2519 (5/5 folds); + a^2 1.0619 (5/5 folds); a,b,a*b,a^2 without c 1.0603. Residuals of OLS a,b,c correlate 0.6395 with a*b and 0.2948 with a^2 (2 s.e. band 0.0894) (M000008; reproduced M000018, which notes the ladder rests on a single fold assignment).
- [A] Half-split refits, 20 seeds (fit 250, score other 250), formula a,b,a*b,a^2: held-out gain over mean 6.4861 (seed sd 0.6796, min 5.2544) vs 6.2734 on the fitting half; held-out MSE 1.0893 (sd 0.0600) vs 1.0000. Incremental held-out gain positive in 20/20 seeds for a (4.8654), b (0.5484), a*b (0.8771), a^2 (0.1952, min 0.1121); adding c -0.0034, positive 9/20 (M000011; reproduced M000019, which notes all halves come from the same 500 rows).
- [A] Concentration of dev gain for f8aa8c6814e4: the 25 rows with largest baseline error supply 0.4067 of total improvement and hold 0.3600 of baseline squared error; on the other 475 rows baseline MSE 4.9945, formula MSE 1.0097, improvement 3.9847 (paired se 0.3392), 342/475 improved (M000012; reproduced M000020).
- [A] Residuals of the four-term formula: in-sample MSE 1.0332 vs var(y) 7.4137 (share 0.1394); sd 1.0165, skew -0.108, excess kurtosis 0.198, max |residual| 3.152; correlations with 11 unused terms inside the 0.0894 band, a^3 at 0.1062 outside; squared residuals do not track fitted value (0.0423) or a^2, b^2, c^2 (max 0.0674); residual sd by quintile of a 0.956 to 1.098 (M000014; reproduced M000022).
- [A] Nearest-neighbour noise floor: in standardised (a,b,c) 1.1720 (se 0.0732), 1.1863, 1.5491 for neighbours 1-3; in (a,b) only 1.0285 (se 0.0696), 0.9997, 1.0054; dropping a or b raises it (ac 2.9067, bc 7.1660). 5-fold CV MSE, mean of 5 shuffles: mean 7.4724, linear OLS 2.1490, full quadratic OLS 1.0813 (sd 0.0112) (M000004; reproduced M000023, which notes the floor's upward bias with neighbour distance and that the se treats pair terms as independent).
- [A] Independent replication across groups: A2's full-quadratic fit gives a 2.04, b -0.773, ab 0.907, aa 0.297, with c, ac, bb, bc, cc coefficients at most 0.042 in absolute value (M000004); A's four-term fit gives 2.044261, -0.779693, 0.899875, 0.297825 (M000008). CV MSE of the two forms: 1.0813 (M000004) and 1.0603 (M000008), on different fold assignments.
- [A] Leakage attacks on f8aa8c6814e4: predict reads only a and b with five literal constants; independent OLS on public train reproduces the constants to 3.55e-07; outputs invariant (max abs difference 0.0) to batching, row order, perturbing other rows, repeated calls and injected y/id/c keys. Half-fits scored on dev: E000014 -1.0448 (rows 0-249), E000015 -1.0558 (rows 250-499); cross-fit held-out mean -1.0829 (se 0.0717); in-sample minus held-out 0.0498 (se 0.0160) (M000024).

## 4. Dead ends

- [A] Extra terms on top of 1,a,b,a*b,a^2 (parent CV MSE 1.0603), added one at a time, single seed-0 fold assignment: c, a*c, b*c, b^2, c^2, b^3, a^2*b, a*b^2, a*b*c, |a| all give CV gain between -0.0123 and +0.0005, none above its per-fold sd. a^3: gain 0.0383, sd 0.0466, 4/5 folds; below the keep rule, dropped, not refuted. c alone is worse than the mean (CV gain -0.0343, 0/5 folds) (M000013; reproduced M000021, which notes the a^3 judgement rests on one fold assignment).
- [B] Form-free structure beyond a quadratic: the charter's stop rule fired on the first test. Noise floor in (a,b,c) 1.1720 is above quadratic CV MSE 1.0813; in (a,b) the three floor estimates (1.0285, 0.9997, 1.0054; se about 0.06-0.07) are each within about 1.4 se of 1.0813. Scope: no kNN, kernel or tree predictor was built or evaluated; no dev evaluation and no selection look; the test cannot see structure worth less than roughly 0.1 MSE (M000005, unverified; same artifact as M000004).

## 5. Reusable methods

No `method` message was posted. Scripts cited as regeneration commands by reproduced facts:

- `groups/A/seat-1/terms.py`, `groups/A/seat-1/step3.py`: CV term ladder, one-at-a-time term tests, residual diagnostics (M000008, M000013, M000014).
- `groups/A/seat-1/redteam.py`: 20-seed half-split refit with per-term held-out gains (M000011).
- `groups/A/seat-1/redteam2.py`: concentration of gain from ledger per-unit score files (M000012).
- `groups/A2/seat-1/first_test.py`: nearest-neighbour noise floor and shuffled 5-fold CV of mean, linear and quadratic OLS (M000004).
- `groups/A/seat-1/describe.py`: data description (M000006).

## 6. Conflicts

No pair of messages disagrees this round. No verdict is `refuted` or contested.

## 7. Open (tier D)

- UNTESTED beyond its first test, stated confidence 0.2: y is driven by structure no low-order polynomial expresses (threshold, periodic, ratio), so a form-free predictor beats a small formula (M000002). Its first test is reported in M000004 and M000005; no form-free predictor has been scored.
- UNTESTED: whether a^3 adds held-out value. Seen once: CV gain 0.0383 vs per-fold sd 0.0466, residual correlation 0.1062 vs band 0.0894, single fold assignment (M000013, M000014, M000021). No multi-seed or half-split test of a^3 was run.
- UNEXPLAINED: coarse selection score -0.67 is better than the in-sample dev score -1.03 for the same candidate (M000024, M000010, M000009). The bucket step is 0.6718 (run state).
- UNTESTED, needs sealed data: whether public training rows recur in the selection split (M000024).
- UNTESTED: that the residual MSE near 1 is unit-variance noise in the generating process (M000014, M000022).
- UNTESTED: robustness of the term ladder to other fold assignments (M000018); robustness of the half-split result to rows drawn outside the 500 public rows (M000019).

## 8. Withdrawn (tier X)

None. No message was refuted or superseded in round 1.
