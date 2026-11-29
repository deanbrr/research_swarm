# Group A, round 1: what drives y? Structure first, then a small explicit formula

- Author: director. Status: new. Seats: A.1 (one seat; this is the whole of the main session's budget).
- Approach family: parametric regression chosen by diagnostics (linear terms, then interactions / low-order nonlinear terms only where residual diagnostics ask for them), coefficients written into the candidate as constants.
- Problem variant: the full problem (predict y from a, b, c; score = minus mean squared error).
- Information share: the 500 public training rows, the baseline candidate, and dev-split diagnostics from the evaluator. No scout evidence and no digest exist yet.
- Long shot: none in this group. With one seat the budget goes to the line that every other line needs (does y depend on the inputs at all, and in what form). No leap conjectures are on the board. Flexible / nonparametric families and any leap are left uncovered here on purpose, for the wing session to take.
- Success: a candidate whose dev score beats the baseline 58928fec40af by several paired standard errors, whose gain survives the red-team test below, health.ok true, confirmed by at most one or two selection looks (beats_incumbent_by_one_paired_se true); plus facts on the board saying which terms carry the signal and how large the residual noise floor appears to be.
- Stop when: (a) residuals of the chosen formula show no remaining structure against a, b, c, their pairwise products and squares under cross-validation, so further terms would only fit noise; or (b) no term beats the mean under cross-validation, which is a dead end to post with its evidence.
- Forecast: 0.85 that this line yields a verified improvement over the baseline this round.
- Note on slices: 2 fresh confirmation slices remain and each release attempt spends one. Bring ONE finalist, the simplest formula within noise of your best, not several near-ties.

## Brief for seat A.1

**Angle.** Nothing about the process is documented, and the baseline uses no input at all. Find out by measurement which of a, b, c drive y and in what functional form, starting from the simplest model (ordinary least squares on a, b, c) and adding a term only when a residual diagnostic and cross-validation both ask for it. The deliverable is a small explicit formula with constants, not a flexible fit.

**Read first.**
- `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-wing-test/context/PROBLEM.md`: rows are independent draws from one fixed process; health gate rejects any absolute prediction above 1000.
- `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-wing-test/context/CANDIDATE.md`: a candidate is one file defining `predict(rows)`, pure, constants fitted offline, only `math` and `numpy`.
- `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-wing-test/candidates/58928fec40af/candidate.py`: the incumbent returns the constant 0.180709 for every row.
- `C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json`: 500 rows, fields id, a, b, c, y.
- `C:/users/dean/ai_envs/swarm_research/swarm-research/references/verification-predictive.md`: the checks a predictive claim must pass (leakage, tuning on evaluation data, gains confined to segments, shift).
- The blackboard has no messages yet; run one `bb search` anyway before you start, and cite anything you find.

**Steps.**
1. Describe the data and post it as a fact backed by a text artifact: ranges and spread of a, b, c, y; correlation of y with each input and of the inputs with each other; missing or extreme values; whether `id` order carries any trend in y (it should not, if rows are independent).
2. Evaluate the baseline on dev yourself to get your reference eval id. Fit ordinary least squares on a, b, c; lint and evaluate it on dev; post the result.
3. Look at the residuals of step 2 against each input, each pairwise product, each square, and the fitted value. For each pattern you see, add that one term and keep it only if 5-fold cross-validated error on the training rows improves by more than the fold-to-fold spread. Record every term you tried and dropped.
4. Run the red-team test below on the formula you are left with.
5. Choose one finalist: the smallest formula within noise of your best cross-validated error. Evaluate on dev, check health.ok, then spend one selection look on it. Do not adjust anything in response to the selection reply.
6. Post: the result for the finalist, facts for which terms matter and the residual variance left, dead ends for the terms and forms that did not help. Keep NOTEBOOK.md current.

**Red team.** The gain could be empty in two ways. (i) Overfit: with 500 rows and coefficients fitted on the same rows the dev split scores, an in-sample dev gain is partly optimistic, and each added term makes it more so. Test: refit on a random half, score the other half offline for model choice, repeat with several seeds, and compare the held-out gain over the mean predictor with the in-sample gain; a term whose held-out gain is within the seed-to-seed spread of zero goes. (ii) A few rows: squared error can be dominated by a handful of extreme y values, so a formula may win only on those. Test: use the per-unit scores file from the dev eval to check what share of the total improvement over the baseline comes from the top 5% of rows by baseline error, and whether the candidate still beats the baseline on the remaining 95%. Report both numbers before calling anything viable.
