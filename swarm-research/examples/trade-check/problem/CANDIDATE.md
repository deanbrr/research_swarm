# Candidate interface

A candidate is a single Python file. The evaluator imports it once per evaluation and calls two
functions:

```python
def fit(train: dict) -> None:
    """Optional. Called once, before any check, with the public history and its labels."""

def check(day: dict):
    """Required. Called once per trading day, in time order.
    Returns one row of six probabilities per ticket: an array of shape [n, 6]."""
```

## `check(day)`

`day` holds what is known when a day's tickets are checked. `n` is the number of tickets of the
day (10 to about 35) and `m` the number of open positions (several hundred).

| key | type | content |
|---|---|---|
| `"day"` | int | the trading day number |
| `"market"` | dict | today's market (below) |
| `"prev_market"` | dict | the market of the previous trading day, same layout |
| `"tenor_days"` | int64 `[6]` | the pillars of `atm_vol`: 5, 21, 63, 126, 252, 504 |
| `"limits"` | float64 `[4, 5]` | largest quantity of one ticket by desk and underlying; 0 where the desk does not trade it |
| `"tickets"` | dict | the day's tickets in booking order (below) |
| `"book"` | dict | the positions open at the start of the day (below) |

`day["market"]` and `day["prev_market"]`:

| key | dtype, shape | content |
|---|---|---|
| `"spot"` | float64 `[5]` | spot price of each underlying |
| `"carry"` | float64 `[5]` | carry rate |
| `"atm_vol"` | float64 `[5, 6]` | at-the-money volatility at the six pillars |
| `"skew"` | float64 `[5]` | slope of the volatility in `x` |
| `"curv"` | float64 `[5]` | curvature of the volatility in `x` |

`day["tickets"]`, one entry per ticket, every array of shape `[n]`:

| key | dtype | content |
|---|---|---|
| `"seq"` | int64 | position within the day: 1, 2, ..., n |
| `"ref"` | int64 | booking reference |
| `"desk"` | int64 | 0 to 3 |
| `"counterparty"` | int64 | 0 to 29 |
| `"underlying"` | int64 | 0 to 4 |
| `"product"` | int64 | 0 = call, 1 = put, 2 = forward |
| `"side"` | int64 | +1 = the desk buys, -1 = the desk sells |
| `"quantity"` | float64 | units of the underlying |
| `"strike"` | float64 | strike or delivery price |
| `"expiry_days"` | int64 | trading days to expiry |
| `"premium"` | float64 | price per unit paid by the buyer |
| `"purpose"` | int64 | 0 = hedge, 1 = client, 2 = prop |

`day["book"]`, one entry per open position, every array of shape `[m]`: `"desk"`,
`"counterparty"`, `"underlying"`, `"product"`, `"side"`, `"quantity"`, `"strike"`,
`"expiry_days"` (trading days left at the start of this day, at least 1) and `"premium"`, with the
dtypes of the ticket fields of the same name. The book holds the tickets of earlier days as they
were actually dealt; it never contains a ticket of the day being checked.

There are no labels in `day`, and nothing dated after the day.

**Return value.** Anything `numpy.asarray` turns into a real-valued array of shape `[n, 6]`. Row
`i` belongs to ticket `i` of `day["tickets"]`; its six entries are the probabilities of `clean`,
`price`, `side`, `size`, `duplicate` and `stale`, in that order (class codes 0 to 5).

## `fit(train)`

`train` is the public history, the same in every split:

| key | content |
|---|---|
| `"days"` | a list of 250 dicts, one per trading day 1 to 250 in order, each exactly what `check` receives for that day |
| `"labels"` | a list of 250 int64 arrays; `train["labels"][i][j]` is the class code of ticket `j` of `train["days"][i]` |

`fit` returns nothing; keep what you learn in module-level variables.

## What the evaluator guarantees

* Point in time: the candidate runs in a process of its own. That process is sent `train` and
  then, day by day, the `day` described above. The labels it is scored on are never sent to it.
* Calls come in time order within one evaluation, and the module is imported fresh for each
  evaluation. State kept between calls is allowed.
* Every array is a private copy. Changing it changes nothing outside your function.
* On the `train` (dev) split `check` is called for days 1 to 250, the very days `fit` received
  with their labels, so the dev score of a fitted checker is an in-sample score. On every other
  split `check` is called for 80 consecutive days later than day 250, and for those days only.
* The global random generators (`random`, `numpy.random`) are seeded with 0 before the import.
  The hash seed of the candidate's process is fixed as well (`PYTHONHASHSEED` 0), so a set of
  strings is iterated in the same order in every evaluation.

## What the candidate must respect

* **Imports.** Only `numpy`, `scipy`, `math`, `statistics`, `itertools`, `functools`,
  `collections`, `bisect` and `heapq`.
* **No access to anything but the arguments.** No files, network, environment, interpreter
  internals, raw memory or other modules' globals. The policy lint (`swarm lint`) rejects such
  code before it runs; run it before you spend an evaluation.
* **Deterministic.** The same inputs must give the same rows. The host re-runs evaluations and
  compares. Seed any generator you create yourself.
* **Time.** One evaluation (import, `fit` and all `check` calls together) has 180 seconds. The
  dev split has 250 days; the others have 80.
* **Usable rows.** A row is usable when its six numbers are finite, none is negative and they
  sum to 1 within 0.000001. Clip and renormalise before you return. A row that is not usable
  (`NaN` included) is scored -2, the worst possible score of a ticket, and is counted in the
  health metrics: `coverage` must be 1 and `bad_output_share` must be 0, or the candidate cannot
  be released.
* **Shape.** A return value that is not a real-valued `[n, 6]` array makes the evaluation
  invalid, as does any exception, an exit, or a crash of the candidate's process.

On the dev split an invalid evaluation reports the exception and the day on which it happened,
and the candidate's prints and traceback appear in the evaluation's `stderr_tail`. On held-out
splits it reports only the stage that failed (import, fit or check), and anything the candidate
prints is discarded. Debug on the dev split.

## Minimal example

The share of each class in the public history, for every ticket:

```python
import numpy as np

_SHARE = {}

def fit(train):
    counts = np.zeros(6)
    for labels in train["labels"]:
        counts += np.bincount(labels, minlength=6)
    _SHARE["classes"] = counts / counts.sum()

def check(day):
    n = day["tickets"]["seq"].size
    return np.tile(_SHARE["classes"], (n, 1))
```

A candidate without `fit`, which calls a ticket whose quantity is above its desk's limit a size
error:

```python
import numpy as np

def check(day):
    t = day["tickets"]
    limit = day["limits"][t["desk"], t["underlying"]]
    rows = np.tile([0.95, 0.01, 0.01, 0.01, 0.01, 0.01], (t["seq"].size, 1))
    rows[t["quantity"] > limit] = [0.05, 0.01, 0.01, 0.91, 0.01, 0.01]
    return rows
```
