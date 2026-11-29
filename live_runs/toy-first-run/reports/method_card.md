# Method card: champion candidate 0002b20e656a

Problem: predict `y` from three numeric inputs `a`, `b`, `c`; score is minus the mean squared error.
Reported by blackboard message M000018 (selection look E000007; dev evaluation E000006).
Card written from the candidate's code, read line by line. The candidate is a single file with one
function, `predict(rows)`, and one import (the standard library `math` module).

## (a) The idea in three sentences

The prediction is a fixed closed-form function of `a` and `b`: a linear regression surface with five
terms (intercept, `a`, `b`, `a` squared, and the product `a*b`) plus one extra term, a multiple of the
hyperbolic tangent of `a`. The argument of the tanh is `a` clipped to a fixed interval that the code's
author describes as the training range of `a`, while all other terms use the unclipped `a`. All six
coefficients and both clip bounds are constants written into the file; nothing is fitted or estimated
when the candidate runs.

## (b) Inputs and their alignment

- `a`: used. Read from each row under the key `a` and converted to a floating-point number.
- `b`: used. Read from each row under the key `b` and converted to a floating-point number.
- `c`: **not used.** The key is never read.
- `y`: not available to the candidate and not used at prediction time.
- Training data: not read at run time. Per the code's header comment, the constants were obtained
  offline from the public file `train.json` (500 rows).

Alignment in time: there is none to manage. Rows are independent; each prediction depends only on
that same row's `a` and `b`. No row uses any other row, there is no ordering, no lag, no window, no
batch statistic and no state carried between rows or between calls. The output list has one value per
input row, in the input order.

## (c) Transformations, in order

For each row, independently:

1. Read `a` and `b` and convert each to a float.
2. Compute the clipped value `ac = min(max(a, A_LO), A_HI)`, i.e. `a` bounded below by `A_LO` and
   above by `A_HI`.
3. Compute the prediction as the sum of six terms, added in this left-to-right order:

   `pred = k0 + k1*a + k2*b + k3*a*a + k4*a*b + k5*tanh(ac)`

   where `a*a` is computed as a product (not a power call), `k3*a*a` and `k4*a*b` are each evaluated
   left to right (`(k3*a)*a`, `(k4*a)*b`), and `k5` is negative, so the last term is in effect
   subtracted. `tanh` is the standard hyperbolic tangent from the `math` module.
4. Append `pred` to the output list.

Only the tanh argument uses the clipped `ac`. The linear, quadratic and interaction terms all use the
raw, unclipped `a`. There is no normalisation, standardisation, centring, aggregation or
post-processing of any kind.

## (d) Parameters

| symbol | role | value |
|---|---|---|
| `k0` | intercept | 0.000795 |
| `k1` | coefficient of `a` | 2.740128 |
| `k2` | coefficient of `b` | -0.777365 |
| `k3` | coefficient of `a*a` | 0.302787 |
| `k4` | coefficient of `a*b` | 0.904555 |
| `k5` | coefficient of `tanh(ac)` | -1.175607 |
| `A_LO` | lower clip bound for the tanh argument | -3.2591 |
| `A_HI` | upper clip bound for the tanh argument | 2.7343 |

These eight numbers are the only numeric literals in the candidate. They appear in the code exactly
as printed above (six decimals for coefficients, four for the bounds); a replication must use these
literal values, not a refit.

How they were chosen, as far as the code states it: the header comment says the model is a
"five-term OLS plus a tanh(a) term, fitted on train.json" and cites the author seat's analysis file
("A.2 analysis.txt, E1 [tanh]"), and says the clip bounds are the training range of `a`. The fitting
script is not part of the candidate, so this card cannot confirm from the code whether all six
coefficients were fitted jointly in one least-squares regression, nor that the bounds equal the
observed minimum and maximum of `a` in the training file. Treat the provenance as the author's
statement; the values themselves are exact.

## (e) Edge-case rules

- **Missing data**: no handling. A row without key `a` or `b` raises an error and the whole call
  fails. A value that cannot be converted to a float (for example a null) also raises. No imputation,
  no default.
- **Type conversion**: values are passed through float conversion, so integers and numeric strings
  are accepted as their float value.
- **Non-finite inputs**: no guard. A NaN in `a` or `b` yields a NaN prediction (the clip passes NaN
  through, since the lower bound is applied first with the input as the first argument of the max,
  then the upper bound with that result as the first argument of the min). Infinite inputs yield
  infinite or NaN predictions.
- **Bounds**: the only bound is the clip on the tanh argument. For `a` below `A_LO` the tanh term is
  the constant `k5*tanh(A_LO)`; for `a` above `A_HI` it is the constant `k5*tanh(A_HI)`. At exactly
  `a = A_LO` or `a = A_HI`, `ac = a`. The prediction itself is **not** clipped or bounded: outside the
  clip interval it continues along the quadratic surface in the unclipped `a` and `b` and can grow
  without limit. There is no check against the health gate's limit of 1000 in absolute value.
- **Ties**: not applicable; there is no ranking, sorting or selection.
- **Rounding**: none. Predictions are returned at full double precision.
- **Warm-up / insufficient history**: not applicable; rows are independent and no history is used.
- **Empty input**: an empty list of rows returns an empty list.
- **Output**: a plain list of floats, same length and order as the input.

## (f) Stated dev result

From the evaluator's reply E000058 (seat scribe, stage certify, split `train` = dev, served from the
cache of E000006), copied without rounding:

- public_score: **-0.9927113299048823**
- score_se: **0.0655234830320528**
- n_units: 500; valid: true; health ok: true
- public_metrics: mse 0.9927113299048823; max_abs_prediction 10.175933742010914
- diagnostics: rmse 0.9963490000521315; mean_prediction 0.18070833430537378

The same reply flags behaviour twins: candidate 9f88318e8af7 (E000029, correlation 1.0) and candidate
1de60990d14b (E000041, correlation 0.99603).

Context from M000018 (selection split, coarse): score -0.6718285301 on 400 units, health ok; the
message itself states that the score is bucketed in steps of 0.6718 and so cannot separate this
candidate from the plain five-term model, and that no five-term selection look was taken by that
seat.

Note: the dev split is the same `train.json` the constants are said to have been fitted on, so the
dev score is an in-sample figure.

## (g) What the candidate deliberately does NOT do

- It does not use `c` at all.
- It has no `b` squared term, no cubic or higher terms, and no interaction other than `a*b`.
- It does not apply tanh to `b`, and does not scale or shift the tanh argument (the argument is the
  clipped `a` itself, with unit slope and no offset).
- It does not clip `a` in the linear, quadratic or interaction terms; only the tanh argument is
  clipped.
- It does not clip, bound, round or otherwise post-process the prediction.
- It does not standardise or centre inputs.
- It does not fit, refit or adapt anything at prediction time, reads no files, uses no randomness,
  keeps no state, and does not use numpy (only `math.tanh`).
- It does not use batch-level information: predicting rows one at a time or all together gives the
  same values.
- It does not handle missing or non-finite inputs.

## Flags (behaviour described as it is; nothing corrected)

1. The header comment says that outside the data the model "reverts to the quadratic surface plus a
   constant". The code agrees with this: beyond the clip interval the tanh term is constant and the
   remaining five terms are unbounded in `a` and `b`. Because tanh is already nearly flat at both
   bounds, the clip changes predictions only very slightly; this is a property of the formula, not a
   measured score effect.
2. The provenance of the constants (joint OLS fit; bounds equal to the training range of `a`) is
   asserted in a comment and is not verifiable from the candidate file alone. See (d).
3. No input validation exists; see (e). A malformed row fails the entire call rather than one row.
