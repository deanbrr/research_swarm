# Charter B, round 1: form-free check and the error floor

- **Approach family**: nonparametric smoothing and problem-structure measurement. Nothing here assumes
  the polynomial of group A.
- **Variant**: B.1 the full problem by a different route; B.2 a stepping stone (how low can MSE go, and
  how far is an in-sample dev score from an out-of-sample one).
- **Information share**: the scout's distribution, residual and support facts M000001, M000002,
  M000003, M000006, M000008; deliberately not the fitted coefficients.
- **Question**: is there structure in y that a polynomial in a and b misses, and what is the smallest
  MSE the data supports?
- **Success**: a flexible candidate scored on dev together with its out-of-fold error, and a measured
  floor (model-free noise estimate) with an interval. A negative answer ("no structure beyond the
  smooth (a,b) surface, floor about X") is a full success.
- **Stop when**: both numbers are posted, or the flexible model's out-of-fold error is shown to be worse
  than a plain linear fit (post as dead_end).
- **Forecast**: 0.55 that this line yields a verified improvement over the baseline this round (a
  smoother should beat a constant; less sure it produces a releasable file), and 0.15 that it beats
  group A's best out-of-fold.
- **Shared cautions**: (1) the dev split IS train.json. A flexible model can memorise 500 rows and post
  a near-perfect dev score that means nothing. Every dev result you post must be accompanied by the
  out-of-fold error of the same procedure, labelled a fit diagnostic. (2) Selection is bucketed at about
  0.67 MSE, 2 looks per stage. (3) Candidates are one file, numpy and math only, constants inline.

## Seat B.1: a smoother with no assumed form

**Angle.** Fit y as a smooth function of the inputs without choosing terms by hand: for example a
kernel ridge or a small additive-plus-pairwise spline model, with its size chosen by cross-validation.
If it finds something a quadratic cannot express, that is new information; if it does not, that bounds
what group A can be missing.

**Read first.**
- M000002: inputs are near-independent, near standard normal; var(y) = 7.41; corr with y: a +0.81, b -0.27, c -0.01.
- M000006: leave-one-out 15-NN of the polynomial residual on (a,b) has R2 -0.023 against a permutation 95th percentile of -0.032: weak sign of leftover (a,b) structure.
- M000008: support is thin beyond |a| > 2 or |b| > 2; health gate at |prediction| > 1000.
- `context/CANDIDATE.md`: constants must be inline; numpy available.

**Steps.**
1. `SW seat --seat B.1`; hold out a fixed 20% of train.json yourself before any tuning and do not touch it until step 4.
2. On the other 80%, choose a smoother and its complexity by 5-fold CV. Try with and without c as an input.
3. Refit; write the fitted object (support points and weights, or knots and coefficients) as constants; make predictions fall back to the nearest in-range value outside the training box; lint.
4. Measure error on your 20% holdout (a fit diagnostic), then eval on dev and post both side by side.
5. Run the red-team test; post result, facts and dead ends. One selection look at most.

**Red team.** The dev score could be memorisation. Test: the gap between dev MSE and your holdout MSE.
If dev MSE is below 80% of holdout MSE, the model is overfitted; shrink it and repeat. Also shuffle y,
refit with the same procedure, and confirm the holdout error goes to about var(y); if it does not, the
pipeline leaks.

## Seat B.2: the floor, and the size of the in-sample bias

**Angle.** Measure two numbers nobody has yet: the irreducible noise variance of y given (a,b,c),
estimated without a model, and the optimism of a dev score (dev is the fitting data) as a function of
parameter count. These tell every other seat how much is left to gain and how much of a dev score to
believe.

**Read first.**
- M000006: polynomial residual sd 1.022, near normal, no heteroscedasticity by quintile of a, b or c.
- M000001: no duplicate input triples, so there are no exact replicates to estimate noise from.
- M000003: no order dependence, so random folds are valid.
- `groups/scout/seat-1/recon2.py`: nearest-neighbour code to reuse.

**Steps.**
1. `SW seat --seat B.2`; estimate noise variance model-free with a nearest-neighbour difference estimator (half the mean squared y-difference between nearest neighbours in (a,b), then in (a,b,c)), with a bootstrap interval. Save the output.
2. Compute the in-sample vs 10-fold out-of-fold MSE for OLS models of 2, 4, 5, 6, 10 and 20 parameters; tabulate the optimism.
3. Check the floor for dependence on region: repeat step 1 in the core (|a|,|b| <= 1) and the shell.
4. Submit one deliberately plain candidate (linear in a and b only) to dev so the ledger holds a reference point between the baseline and group A; post it as a result.
5. Post the floor and the optimism table as facts with quoted lines. Do not use a selection look unless step 4's candidate is your only output.

**Red team.** The nearest-neighbour floor is biased upward where the surface is steep (neighbours
differ in signal, not only noise). Test: apply the same estimator to synthetic data you generate with a
known noise variance and a surface of similar slope at n=500, and report the bias; correct or caveat
the real estimate accordingly.
