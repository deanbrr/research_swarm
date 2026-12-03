# Candidate interface

A candidate is a single Python file. The evaluator imports it once per evaluation and calls two
functions:

```python
def fit(train: dict) -> None:
    """Optional. Called once, before any forecast, with the public history."""

def predict(history: dict):
    """Required. Called once per forecast origin, in time order.
    Returns the forecasts for the next 4 weeks: an array of shape [12, 4]."""
```

## `predict(history)`

`history` holds everything observed up to and including the forecast origin, and nothing else.
`L` is the number of weeks it covers. It is at least 312, and it grows by 4 from one call to the
next, because the origins of a split are four weeks apart.

| key | dtype, shape | content |
|---|---|---|
| `"week"` | int64 `[L]` | consecutive week indices starting at 0; `history["week"][-1]` is the forecast origin |
| `"series"` | float64 `[12, L]` | the twelve series (the targets) |
| `"drivers"` | float64 `[3, L]` | row 0 the stress index, row 1 the liquidity index, row 2 the policy index |

There is no second argument: nothing is known in advance about the weeks after the origin, for
the drivers no more than for the series.

**Return value.** Anything `numpy.asarray` turns into a real-valued array of shape `[12, 4]`.
Entry `[s, j]` is the forecast of series `s` for week `origin + 1 + j`. Row `s` is the same series
in every array of every call.

## `fit(train)`

`train` has the same keys as `history` and covers the whole public history, weeks 0 to 623 (it is
the content of `train.npz`). It is the same in every split. `fit` returns nothing; keep what you
learn in module-level variables.

## What the evaluator guarantees

* Point in time: the candidate runs in a process of its own. That process is sent `train` and the
  history up to each origin. The values it is scored on are never sent to it.
* Calls come in time order within one evaluation, and the module is imported fresh for each
  evaluation. State kept between calls is allowed.
* Every array is a private copy. Changing it changes nothing outside your function.
* On the `train` (dev) split the 78 origins are weeks 311, 315, ..., 619, which lie inside what
  `fit` received, so the dev score of a fitted model is an in-sample score. On every other split
  the origins come later than week 623, and `history` then holds the public weeks followed by
  every later week up to the origin.
* The global random generators (`random`, `numpy.random`) are seeded with 0 before the import.
  The hash seed of the candidate's process is fixed as well (`PYTHONHASHSEED` 0), so a set of
  strings is iterated in the same order in every evaluation.

## What the candidate must respect

* **Imports.** Only `numpy`, `scipy`, `math`, `statistics`, `itertools`, `functools`,
  `collections`, `bisect` and `heapq`.
* **No access to anything but the arguments.** No files, network, environment, interpreter
  internals, raw memory or other modules' globals. The policy lint (`swarm lint`) rejects such
  code before it runs; run it before you spend an evaluation.
* **Deterministic.** The same inputs must give the same forecasts. The host re-runs evaluations
  and compares. Seed any generator you create yourself.
* **Time.** One evaluation (import, `fit` and all `predict` calls together) has 240 seconds.
  Every split has 78 origins.
* **Usable forecasts.** A forecast is usable when it is finite and at most 1e6 in absolute value
  (negative values are fine: the series are rescaled). Anything else (including `NaN`) is left out
  of the score and counted in the health metrics: `coverage` must be 1 and `bad_forecast_share`
  must be 0, or the candidate cannot be released. If an origin has no usable forecast at all, the
  evaluation is invalid.
* **Shape.** A return value that is not a real-valued `[12, 4]` array makes the evaluation
  invalid, as does any exception, an exit, or a crash of the candidate's process.

On the dev split an invalid evaluation reports the exception and the origin where it happened,
and the candidate's prints and traceback appear in the evaluation's `stderr_tail`. On held-out
splits it reports only the stage that failed (import, fit or predict), that some origin had no
usable forecast, or that the time limit was exceeded, and anything the candidate prints is
discarded. Debug on the dev split.

## Minimal example

The last-value forecast: every series stays where it is.

```python
import numpy as np

def predict(history):
    return np.repeat(history["series"][:, -1:], 4, axis=1)
```

A candidate that uses `fit`: each series moves a tenth of the way back to its public mean every
week.

```python
import numpy as np

_LEVEL = {}

def fit(train):
    _LEVEL["mean"] = train["series"].mean(axis=1)

def predict(history):
    gap = history["series"][:, -1] - _LEVEL["mean"]
    return _LEVEL["mean"][:, None] + gap[:, None] * 0.9 ** np.arange(1, 5)[None, :]
```
