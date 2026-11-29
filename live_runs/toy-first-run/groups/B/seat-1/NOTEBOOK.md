# B.1 notebook

## Round 1, stage r1e1 (blind draft)
Brief: form-free smoother (kernel ridge), size by 5-fold CV, with/without c; 20% fixed holdout untouched until the end.

Plan (written before computing):
- Split: seed 20261128 permutation of 500 rows; last 100 = holdout (never used in tuning), first 400 = fit set.
- E1 tune.py: 5-fold CV on the 400 for RBF kernel ridge over (lengthscale, lambda), inputs (a,b) vs (a,b,c),
  each with/without an unpenalised-ish linear part (linear+RBF kernel). References in the same folds:
  mean, linear OLS(a,b), full quadratic OLS(a,b). Hypothesis: smoother CV MSE ~ 1.0-1.1 (scout residual sd 1.022);
  c adds nothing. Would change my mind: (a,b,c) beats (a,b) by more than 1 fold-SE; or smoother worse than linear -> dead_end.
- E2 build.py: refit chosen config on the 400, emit candidate with inline support points/weights, clip inputs to training box.
  Holdout MSE (fit diagnostic) vs dev eval.
- E3 red team: dev MSE / holdout MSE >= 0.8 required; shuffled-y rerun of the whole procedure -> holdout MSE ~ var(y).
- E4 one selection look for the survivor.
Files: tune.py, build.py, *.txt outputs, cand_*.py

### E1 done (tune.txt). NOTE: set OMP_NUM_THREADS=1 or numpy crawls on this busy machine (first run hung >8 min).
CV on 400: KRR(ab) best ls=4 lam=0.03 lin=1 cv 1.0071 (se .0752); KRR(abc) 1.0314; quadratic OLS 1.0384; linear 2.1551; mean 7.9675.
Paired abc-ab +0.0243 (se .0099): c hurts. Paired KRR(ab)-quadratic -0.0313 (se .0305): not distinguishable.
Chosen: KRR(ab) ls=4 lam=0.03 lin=1. build.py emits cand_krr_ab.py and opens the holdout (once).

### E2-E4 done (build.txt)
- cand_krr_ab.py (cand 86b78d962e04): KRR(ab) ls=4 lam=0.03 lin=1, fitted on the 400, clipped to box, eff dof 9.30.
- Holdout (100 rows, opened once) MSE 1.1199 se 0.1604; quadratic OLS 1.1406; linear 1.9471; mean 5.3504.
- Dev eval E000012: mse 0.98983 (se 0.0660). Ratio dev/holdout 0.884 >= 0.8 -> passes red team 1.
- Shuffled y x5: holdout MSE 4.91-5.51 vs 5.35 for the mean -> no leak, passes red team 2.
- Selection E000013 (1 of 2 looks): bucketed -0.6718, beats incumbent by one paired se.
- Posted: M000038 (dev result), M000039 (selection result), M000040 (fact: no structure beyond quadratic),
  M000041 (dead end: c), M000042 (fact: red team).
- Used 1 dev eval, 1 selection look. Holdout is now spent: do not tune against it.

### Next
- Refit the same config on all 500 rows (more data; no holdout left to check it, so rely on CV).
- Compare against group A's polynomial in stage 2 with paired per-row errors (ledger series file).
- The smoother is ~a quadratic (ls=4); a 6-term quadratic is simpler and within noise. Prefer it unless a paired test separates them.

## Round 1, stage r1e2 (exchange and build)
Read: B.2's M000026 (floor: local-linear 0.9589 [0.8311,1.0874]), M000027 (estimator bias), M000028 (optimism: p=5 oof 1.0597, p=20 oof 1.0818).
Headers from group A: five-term 1,a,b,a^2,a*b oof 1.0597; +tanh(a) six-term oof 1.0197 (M000011/M000031), dev E000006 -0.9927.
Surprise to replicate: A says an extra term in a (tanh/a^3) helps by ~0.04 oof; my isotropic KRR (ls=4) did NOT separate from the quadratic.
Plan (before computing), all offline comparisons on the same repeated 10-fold folds of all 500 rows, paired:
- X1 compare.py: five-term, six-term tanh, KRR(ab) ls=4 lam=.03 (my r1e1 config, no retuning), and a form-free check of
  A's term: b + a*b linear + smooth f(a) (cubic spline in a, knots by quantile, K chosen inside each training fold).
  Hypothesis: if the spline-in-a model matches the tanh model oof (within paired se) and beats five-term, A's extra a-structure
  is real and form-free-confirmed; if it does not beat five-term, A's term is suspect. KRR vs six-term paired decides which family to carry.
- X2: refit KRR on all 500 (same config) -> dev eval. X3: best semi-parametric form -> dev eval. Compare both with floor M000026.
- Red team: in-sample/oof ratio >= 0.8 for anything carried; shuffled-y oof ~ var(y).
- Finalists: at most 2, prefer the simpler form unless paired test separates.
### X1 done (compare.py -> compare.txt), posted M000043 (fact: spline replicates A's a-term), M000044 (fact: KRR vs five/tanh on 500), M000045 (dead end: b*g(a))
OOF (20x10-fold, 500 rows): five 1.0611; five+tanh 1.0209; KRR 1.0262; spline f(a)+b+ab 1.0278; f(a)+b*g(a) 1.0292.
Paired: tanh-five -0.0402 (se .0201); spline-five -0.0332 (.0221); spline-tanh +0.0070 (.0066); KRR-tanh +0.0053 (.0122). Shuffled y -> ~7.5 (var 7.41).
Nothing separates the three ~1.02-1.03 models. Next: build2.py emits KRR-500 and spline K=4 (most-picked K) fitted on all 500, clipped to box.
### X2/X3 done (build2.py -> build2.txt; candidates fitted on all 500, configs fixed beforehand)
- cand_spline4.py (cand a0d0323e6b45): 4-knot restricted cubic spline in a + b + a*b, 6 params, clipped to box.
  Dev E000014 mse 0.99593 (in-sample); oof 1.0201 (se .0679); ratio .976. Selection E000016: bucket -0.6718, beats incumbent by 1 paired se. FINALIST.
- cand_krr500.py (cand a52a0bd2fd60): KRR refit on 500, dof 9.50. Dev E000015 mse 0.98848 (in-sample); oof 1.0236; ratio .966.
  Behaviour twin of E000012 (corr .998). No selection look spent on it.
- Paired oof spline4 - krr500: -0.0034 (se .0118). Shuffled y: oof 7.54-7.71 vs var 7.41. Red team passes for both.
- Posted this stage: M000043, M000044, M000045, M000046 (spline dev), M000047 (spline selection), M000048 (red team), M000050 (floor synthesis), + krr500 dev result (see below).
- Used: 2 dev evals, 1 selection look (1 left this stage). Reading budget used 5 of 12.
- Gotcha: bash heredocs with long JSON bodies failed with "unexpected EOF"; write message files with the Write tool instead.
### Next
- Three families (tanh six-term, spline, KRR) are tied at oof 1.02-1.03, inside B.2's floor interval [0.83,1.09]. Selection buckets (step .67) cannot rank them.
- Only a fresh-data gate can separate them; prefer the 6-parameter forms. Do not spend more dev effort on form unless more rows arrive.
- Open: the a-curvature gain over five-term is ~1.6-2 row-level se and sits mostly in 28 rows with |a|>2.
