# Candidate interface

A candidate is a single Python file. The evaluator imports it once per evaluation and calls two
functions:

```python
def fit(train: dict) -> None:
    """Optional. Called once, before any forecast, with the public history."""

def predict(history: dict, future: dict):
    """Required. Called once per forecast origin, in time order.
    Returns the forecasts for the next 7 days: an array of shape [50, 7]."""
```

## `predict(history, future)`

`history` holds everything observed up to and including the forecast origin. `L` is the number
of days it covers; `L` is at least 364 and grows by one from one call to the next.

| key | dtype, shape | content |
|---|---|---|
| `"day"` | int64 `[L]` | consecutive day indices starting at 0; `history["day"][-1]` is the forecast origin |
| `"dow"` | int64 `[L]` | weekday of each day, 0 = Monday to 6 = Sunday |
| `"holiday"` | int64 `[L]` | 1 on a public holiday, else 0 |
| `"category"` | int64 `[50]` | product category of each series, 0 to 4 |
| `"demand"` | float64 `[50, L]` | units demanded (the target) |
| `"shipped"` | float64 `[50, L]` | units shipped that day, recorded at the end of the day |
| `"promo"` | float64 `[50, L]` | 1 when the series was on promotion that day, else 0 |
| `"price"` | float64 `[50, L]` | shelf price that day |

`future` holds what is known in advance about the 7 days after the origin, and nothing else:

| key | dtype, shape | content |
|---|---|---|
| `"day"` | int64 `[7]` | `origin + 1` to `origin + 7` |
| `"dow"` | int64 `[7]` | weekday of each of those days |
| `"holiday"` | int64 `[7]` | 1 on a public holiday, else 0 |
| `"promo"` | float64 `[50, 7]` | planned promotions |
| `"price"` | float64 `[50, 7]` | planned prices |

There is no `"demand"` and no `"shipped"` in `future`.

**Return value.** Anything `numpy.asarray` turns into a real-valued array of shape `[50, 7]`.
Entry `[s, j]` is the forecast of demand for series `s` on day `origin + 1 + j`. Row `s` is the
same series in every array of every call.

## `fit(train)`

`train` has the same keys as `history` and covers the whole public history, days 0 to 727 (it is
the content of `train.npz`). It is the same in every split. `fit` returns nothing; keep what you
learn in module-level variables.

## What the evaluator guarantees

* Point in time: the candidate runs in a process of its own. That process is sent `train`, the
  history up to each origin and the planned promotions, prices and holidays of the following
  week. The demand it is scored on is never sent to it.
* Calls come in time order within one evaluation, and the module is imported fresh for each
  evaluation. State kept between calls is allowed.
* Every array is a private copy. Changing it changes nothing outside your function.
* On the `train` (dev) split the origins are days 363 to 720, which lie inside what `fit`
  received, so the dev score of a fitted model is an in-sample score. On every other split the
  origins come later than day 727.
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
  The dev split has 358 origins; the others have fewer.
* **Usable forecasts.** A forecast is usable when it is finite, not negative and at most 1e9.
  Anything else (including `NaN`) is left out of the score and counted in the health metrics:
  `coverage` must be 1 and `bad_forecast_share` must be 0, or the candidate cannot be released.
  If an origin has no usable forecast at all, the evaluation is invalid.
* **Shape.** A return value that is not a real-valued `[50, 7]` array makes the evaluation
  invalid, as does any exception, an exit, or a crash of the candidate's process.

On the dev split an invalid evaluation reports the exception and the origin where it happened,
and the candidate's prints and traceback appear in the evaluation's `stderr_tail`. On held-out
splits it reports only the stage that failed (import, fit or predict), that some origin had no
usable forecast, or that the candidate exceeded the time budget of 240 s, and anything the
candidate prints is discarded. Debug on the dev split.

## Minimal example

The seasonal-naive incumbent: the forecast for a day is the demand of the same weekday one week
earlier.

```python
def predict(history, future):
    return history["demand"][:, -7:]
```

A candidate that uses `fit`:

```python
import numpy as np

_MEAN = {}

def fit(train):
    _MEAN["weekday"] = np.stack([train["demand"][:, train["dow"] == d].mean(axis=1) for d in range(7)], axis=1)

def predict(history, future):
    return _MEAN["weekday"][:, future["dow"]]
```
