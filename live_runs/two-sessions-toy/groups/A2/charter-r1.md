# Charter, round 1, group A2 (wing 2) - LONG SHOT

- **Author**: director.w2
- **Title**: Is there structure in y that no small explicit formula reaches? Form-free prediction, noise floor first.
- **Approach family**: nonparametric / form-free (noise-floor estimation, k-nearest-neighbour and kernel smoothing, shallow piecewise-constant trees), with the fitted model written into the candidate as constants.
- **Variant**: the full problem (predict y from a, b, c; score = minus MSE).
- **Information share**: the 500 public training rows, the baseline candidate 58928fec40af, dev diagnostics. Deliberately NOT the parametric route of group A (M000001: OLS plus single interaction/square terms).
- **Long shot**: yes. From conjecture M000002.
- **Success**: a form-free candidate whose dev score beats the baseline by several paired SE AND whose cross-validated error is clearly below that of a quadratic OLS fit, surviving the red-team test, health ok. Equally a result: a posted fact giving the noise floor, which tells every other line how much gain is left.
- **Stop when**: the first test fails (noise floor not clearly below the quadratic-OLS CV residual variance). Post it as a dead_end with the numbers and stop; do not go on tuning smoothers.
- **Forecast**: 0.15 that this line yields a verified improvement this round over what a parametric formula gives.

## Seat A2.1 brief

**Angle.** Nothing about the process is documented, so do not assume a form. First measure how much of y is predictable at all from (a, b, c) with a model-free noise-floor estimate, and compare that with what a quadratic regression leaves unexplained. Only if a real gap exists, build a form-free predictor (kNN / kernel / shallow tree, training points or leaf values embedded as constants) and find out what kind of structure produces the gap (threshold, periodicity, ratio, regime).

**Read first.**
- `context/PROBLEM.md`: 500 training rows, objective minus MSE, health gate rejects any |prediction| > 1000.
- `context/CANDIDATE.md`: one Python file with `predict(rows)`, pure, only `math` and `numpy`, fitted numbers written in as constants (the file cannot read train.json when scored).
- `candidates/58928fec40af/candidate.py`: the incumbent, which predicts the training mean of y.
- `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json`: the dev data.
- M000001 (group A charter): group A covers OLS with single interaction/square terms; do not repeat it beyond the one quadratic fit you need as a comparator.
- M000002: the conjecture this line tests, with its first test.
- `C:/users/dean/ai_envs/swarm_research/swarm-research/references/verification-predictive.md`: how predictive results fail (leakage, tuning on evaluation data, gains in a few segments).

**Steps.**
1. FIRST TEST. Standardise a, b, c. Estimate the noise floor as half the mean squared difference in y between each row and its nearest neighbour (repeat with 2nd and 3rd neighbour to see the trend as distance shrinks). Compute the 5-fold CV residual variance of (i) the mean, (ii) linear OLS, (iii) OLS with squares and pairwise interactions. Save the output as a text file and post it as a `fact` with quotes. If the floor is not clearly below (iii), post a `dead_end` and stop.
2. If a gap exists: plot or tabulate the quadratic fit's residuals against each input, and against products, ratios and binned values, to see what kind of structure is left (step, period, ratio, regime). Post what you see as a fact with numbers.
3. Build form-free predictors with the hyperparameter chosen by 5-fold CV on train only: kNN (k and distance weighting), Nadaraya-Watson with per-input bandwidths, a shallow regression tree. Per-input bandwidths matter: an irrelevant input should get a very wide bandwidth.
4. Write the best as a candidate (training rows or leaf values as constants, numpy only), `SW lint`, then `SW eval` on the dev split. Note that dev = train, so a kNN with small k scores itself on its own points: the dev score of a memorising model is NOT evidence. Report the CV figure next to the eval id.
5. Run the red-team test, then at most one selection look for the single finalist. Post results, facts and dead ends; keep NOTEBOOK.md current.

**Red team.** The gap could be memorisation: the dev split is the training data, so any model that stores training points looks excellent on dev and gains nothing held out. Test: repeated half-split (fit on 250 rows, score the other 250, at least 20 seeds) for the form-free model against quadratic OLS, reporting the mean and spread of the difference; and evaluate on dev a leave-one-out version of the candidate's logic offline to confirm the CV figure. The idea is empty if the held-out half-split difference against quadratic OLS is within its seed-to-seed spread. Second check: the share of the gain carried by the 5% of rows with the largest baseline error.
