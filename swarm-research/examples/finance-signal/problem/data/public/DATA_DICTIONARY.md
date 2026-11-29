# Data dictionary: finance-signal

`train.npz` is the only data file you may read.  Load it with `numpy.load("train.npz")`.

| array | shape | dtype | meaning |
|---|---|---|---|
| `features` | [1500, 40, 12] | float32 | `features[t, i, k]`: feature `k` of asset `i`, known at the close of day `t` |
| `fwd_returns` | [1500, 40] | float32 | `fwd_returns[t, i]`: simple return of asset `i` from the close of day `t` to the close of day `t+1` |
| `day_index` | [1500] | int32 | the day number `t` of each row (0, 1, 2, ...) |
| `scored_from` | scalar | int32 | first day that is scored in this file (0 for the dev split) |
| `feature_names` | [12] | str | `f00` ... `f11` |
| `asset_ids` | [40] | str | `A00` ... `A39` |

Conventions

* Days are consecutive trading days.  There are no missing values and no calendar.
* The same 40 assets, in the same order, on every day.
* The 12 features are anonymised numeric characteristics.  They are not all scaled alike and
  nothing is promised about any of them.
* `fwd_returns[t]` is the label of `features[t]`: a position chosen at the close of day `t` earns it.
  Row `t` of the two arrays is therefore an (X, y) pair, and `fwd_returns[t]` is NOT known at the close
  of day `t`.
* Returns are simple (not log) daily returns, as fractions: 0.01 is one percent.
* Held-out data continue the same panel after day 1499; they are reached only through the evaluator.
