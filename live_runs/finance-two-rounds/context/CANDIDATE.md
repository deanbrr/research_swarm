# Candidate interface: finance-signal

A candidate is **one Python file**. It must define `positions`; it may define `fit`.

```python
import numpy as np

def fit(train_features, train_returns):          # optional
    """Called once, before the first positions() call, with the public dev data."""

def positions(features_hist, returns_hist):      # required
    """Return one weight per asset for the next day."""
    return np.zeros(features_hist.shape[1])
```

## `positions(features_hist, returns_hist) -> weights`

Called once per scored day, in time order. Let `t` be the day being decided (0-based, counted from the
first day of the whole panel) and `N = 40`, `F = 12`.

| argument | shape | content |
|---|---|---|
| `features_hist` | `[t + 1, N, F]` float64 | `features_hist[s]` = features known at the close of day `s`, for `s = 0 .. t`. The last row is today. |
| `returns_hist` | `[t, N]` float64 | `returns_hist[s]` = return of each asset from the close of day `s` to the close of day `s + 1`, for `s = 0 .. t - 1`. The last row is the return that was realised today. |

* `returns_hist` has **one row fewer** than `features_hist`. For `s < t`, `(features_hist[s], returns_hist[s])`
  is an (X, y) pair. The label of today's row, `features_hist[t]`, is what you are trading on; it does not
  exist yet.
* History always starts at day 0. On the dev split the first call has `t = 0` (one row of features, an
  empty `returns_hist` of shape `[0, N]`), so your function must work with short history. On a held-out
  split the first call already carries the whole dev period and everything since (for the selection split,
  `t = 1505`).
* Both arrays are read-only views. Copy before you modify.

**Return** a 1-d sequence of `N` finite numbers (a numpy array or a list), in the asset order of the data.
Any scale is accepted:

1. the evaluator subtracts the mean of your weights, so the book is dollar neutral whatever you return;
2. if the absolute weights then sum to more than 1 they are divided by that sum; if they sum to less, they
   are kept, so you may run a smaller book or return all zeros to hold nothing;
3. weights that are all equal (up to rounding) are "no position".

## `fit(train_features, train_returns)` (optional)

Called exactly once per evaluation, before any `positions` call, with the public dev data whatever split
is being scored: `train_features` is `[1500, N, F]`, `train_returns` is `[1500, N]`, row `s` of one is the
label of row `s` of the other. Its return value is ignored; keep what you learn in module-level variables.

Consequence: when the **dev** split is scored, `fit` has already seen every day that is about to be scored.
Dev scores of fitted candidates are in-sample.

## State, determinism, time

* Each evaluation runs your file in a fresh process. Within it, `fit` is called once and `positions` once
  per day in increasing order of `t`, so module-level state persists from one day to the next. A pure
  function of the history is easier to verify, but both are allowed.
* An evaluation must be reproducible: the host re-runs it and compares. The global generator behind
  `numpy.random.rand` and friends is seeded to 0 before your file is imported; if you create your own
  `numpy.random.default_rng(...)`, give it a seed.
* Budget: 120 seconds of wall clock for `fit` plus all `positions` calls of one evaluation. The examples in
  this problem take about one second. Do not refit a large model on every day.

## What is allowed

* Imports: `numpy`, `scipy` and `math`, nothing else.
* No file, network or interpreter access. `swarm lint --candidate <file>` tells you exactly what it objects
  to and where. Among other things it rejects: the names `open`, `eval`, `exec`, `compile`, `input`,
  `globals`, `locals`, `vars`, `getattr`, `setattr`, `delattr`, `dir`, `exit`, `quit`, `__file__`; attributes
  that reach files, the network or the interpreter (`load`, `save`, `dump`, `open`, `io`, `sys`, `os`,
  `testing`, anything starting with `read_`, `load_`, `save`, `dump`, `fetch_`, `download`, and `to_*`
  writers); private attributes of other objects (`something._name`; your own module-level names may start
  with an underscore, and `self._name` is fine); double-underscore attributes other than the common ones;
  string literals that look like paths into held-out data. So do not call your own attribute
  `saved_weights`.
* Nothing you print reaches anyone on a held-out split.

## When a candidate is rejected

The evaluation is recorded as invalid (and it still uses a selection look) if the file cannot be imported,
has no `positions`, if `fit` or `positions` raises or exits, if `positions` returns anything other than `N`
finite numbers, or if the time budget is exceeded. On the dev split the error names the day and shows the
last line of the traceback. On held-out splits it names only the kind of failure.

## Metrics returned with a score

| metric | definition |
|---|---|
| `turnover` | mean over days of `sum_i |w[t, i] - w[t-1, i]|`, with an empty book before the first day. Hard limit: at most 0.5. |
| `active_fraction` | share of days with gross exposure `sum_i |w[t, i]|` of at least 0.5. Hard limit: at least 0.8. |
| `gross_exposure` | mean over days of `sum_i |w[t, i]|` |
| `max_drawdown` | largest peak-to-trough fall of the summed daily net returns, as a fraction of capital |
| `hit_rate` | share of days with a positive net return, among days with a non-zero net return |
| `gross_sharpe` | the score recomputed before costs |
| `annual_return`, `annual_volatility`, `annual_cost` | mean net return x 252, standard deviation x sqrt(252), mean cost x 252 |

`w` here is the weight vector after the evaluator's normalisation.

## Checking a candidate

```
SW lint --candidate my_strategy.py
SW eval --candidate my_strategy.py --split train --seat <you> --round <r> --stage <stage>
```

The dev reply includes `diagnostics`: net and gross Sharpe, mean daily gross return, cost and net return in
basis points, the break-even cost per unit of turnover, the net Sharpe at 0, 1, 2 and 3 times the cost
rate, the net Sharpe of each third of the period, and the share of the total net return earned on the best
five days. The reply's `series_file` holds the daily net returns.
