# Charter A, round 1: low-order parametric surface in (a, b)

- **Approach family**: explicit closed-form regression with a handful of fitted constants.
- **Variant**: the full problem (predict y, score = minus MSE).
- **Information share**: the scout's functional-form facts M000004, M000005, M000007, M000008.
- **Question**: does a small polynomial in a and b, fitted offline and written as constants, beat the
  training-mean baseline (58928fec40af) by a margin the gate can confirm, and which terms survive
  out-of-fold testing?
- **Success**: one candidate, lint-clean, health.ok true, scored on dev by `SW eval`, with every kept
  term justified by an out-of-fold comparison, and one selection look that shows an improvement.
- **Stop when**: both seats have a posted result and red-team outcome, or a seat shows the scout's form
  does not reproduce (post that as a dead_end).
- **Forecast**: 0.90 that this line yields a verified improvement over the baseline this round.
- **Shared cautions**: (1) the dev split IS train.json, the rows you fit on, so a dev score is in-sample
  and flatters every extra parameter; compare model forms by K-fold out-of-fold error computed offline
  and label that number a fit diagnostic, never a score. (2) Selection feedback is bucketed in steps of
  about 0.67 MSE and you have 2 looks per stage; it cannot rank two polynomial variants that differ by
  0.03. Do not use it to choose between them. (3) Only 2 confirmation slices remain for the whole run:
  bring one finalist per seat.

## Seat A.1: the minimal form

**Angle.** Test whether the five-term model 1, a, b, a^2, a*b is the right size: no term missing that
out-of-fold error can detect, no term present that it cannot defend. The aim is the smallest candidate
that holds its error on rows it was not fitted to.

**Read first.**
- M000004: full quadratic leaves only a, b, a^2, a*b with |t| > 1; five-term residual sd 1.022; coefficients stable across file halves.
- M000005: no c term, linear, nonlinear or interaction, moves residual sd (1.024 with five c terms vs 1.022 without).
- M000008: 28 rows have |a| > 2 and one has |a| > 3; the fitted five-term model stays within +/-51 out to (6,6).
- `groups/scout/seat-1/recon2.py`: the scout's fitting code, reusable.
- `candidates/58928fec40af/candidate.py`: the incumbent, a constant 0.180709.

**Steps.**
1. `SW seat --seat A.1`; reproduce the five-term OLS fit from train.json and confirm the coefficients in M000004.
2. Run repeated 10-fold CV offline over nested forms: mean only; linear; + a*b; + a^2; + c; full quadratic. Save the table to a text file.
3. Write the form with the lowest out-of-fold error (ties go to fewer terms) as constants in candidate.py; lint; eval on dev.
4. Run the red-team test below.
5. Post the CV table as a fact (quote its lines), the dev eval as a result, and any term that failed as a dead_end. Spend one selection look on the final candidate only.

**Red team.** The a*b and a^2 terms could be carried by the few corner rows (9 rows with |a| > 2 and
|b| > 1). Refit with the rows having |a| > 2 or |b| > 2 removed and compare coefficients; then compare
per-row dev errors (from the eval's per-unit file) inside and outside that region. If the gain over the
linear form sits only in the corners, say so.

## Seat A.2: the extra curvature in a, and what it does outside the data

**Angle.** M000007 reports an extra term in a (a^3, sin a or tanh a) that fits equally well in three
forms which disagree for |a| > 3. Decide by out-of-fold error whether any of them earns a place over
the five-term model, and if one does, make the candidate safe where the forms disagree.

**Read first.**
- M000007: a^3 = +0.077 (t +4.1), residual sd 1.0216 -> 1.0058; restricted to |a| <= 2 the coefficient doubles to +0.157; sin and tanh fit within 0.004 sd of a^3.
- M000004: the five-term reference model and its coefficients.
- M000008: one training row has |a| > 3; health gate is |prediction| > 1000.
- `groups/scout/seat-1/recon3.py`: code for the alternative-form fits.

**Steps.**
1. `SW seat --seat A.2`; reproduce the three augmented fits in M000007.
2. Repeated 10-fold CV offline: five-term vs + a^3 vs + sin(a) vs + tanh(a). Report the mean out-of-fold MSE difference from five-term with its spread across repeats.
3. For each augmented form, tabulate predictions on a grid a in [-6, 6], b in {-2, 0, 2}; record where the forms diverge by more than 1.
4. If an augmented form wins out-of-fold by more than the repeat-to-repeat spread, build it with inputs clipped to the training range before the extra term is applied; lint; eval on dev. Otherwise submit nothing new and post the comparison as a dead_end.
5. Run the red-team test. Post facts, the result or dead_end, and (if you have a candidate) one selection look.

**Red team.** The extra term could be a fit to a handful of tail rows: its coefficient is unstable
across the range of a. Drop the 28 rows with |a| > 2, refit, and predict those 28 rows; compare their
squared error under five-term and under each augmented form. If the augmented form is worse on the
held-out tail, the term is not usable as an extrapolator.
