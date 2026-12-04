# Candidate interface

A candidate is a single Python file. The evaluator imports it once per evaluation and calls two
functions:

```python
def fit(train: dict) -> None:
    """Optional. Called once, before any probability is asked for, with the public table."""

def predict(history: dict, current: dict):
    """Required. Called once per decision quarter, in time order.
    Returns one probability of a loss per current deal: an array of shape [n]."""
```

## `predict(history, current)`

`current` holds the deals offered in the decision quarter, `n` of them (at least 1), with what is
known when the decision is taken and nothing else. Every value is a one-dimensional array of
length `n`; entry `i` of every array is the same deal.

| key | dtype | content |
|---|---|---|
| `"deal_id"` | int64 | identifier of the deal, unique |
| `"year"` | int64 | decision year, an index starting at 0 |
| `"quarter"` | int64 | 1 to 4 |
| `"period"` | int64 | the decision quarter as one number, `4 * year + quarter - 1`; the same for all current deals |
| `"sponsor"` | int64 | identifier of the sponsor; a sponsor keeps its identifier for as long as it is active |
| `"sector"` | int64 | 0 to 7 (names in `PROBLEM.md`) |
| `"region"` | int64 | 0 to 2 |
| `"sponsor_prior_quartile"` | float64 | 1 (top) to 4 (bottom); `NaN` for a sponsor without a previous fund |
| `"gp_commitment"` | float64 | percent of the fund |
| `"fee_terms"` | int64 | 0 to 2 |
| `"response_days"` | float64 | business days to answer the first request for information; `NaN` when no request was made |
| `"days_to_decide"` | int64 | days allowed for the decision |
| `"syndicate_breadth"` | int64 | co-investors invited, at least 1 |
| `"auction_rounds"` | int64 | 1 to 3 |
| `"advisor_tier"` | int64 | 1 to 3 |
| `"data_room_size"` | int64 | documents |
| `"deck_pages"` | int64 | pages |
| `"site_visits"` | int64 | 0 or more |
| `"board_seats"` | int64 | 0 to 2 |
| `"deal_to_fund_ratio"` | float64 | a share, above 0 and at most 0.4 |
| `"leverage"` | float64 | turns of EBITDA |
| `"entry_multiple"` | float64 | above 0 |
| `"sector_median_multiple"` | float64 | above 0 |
| `"management_rollover"` | float64 | percent; `NaN` when not reported |
| `"revenue_growth"` | float64 | percent a year; `NaN` when not reported |
| `"ebitda_margin"` | float64 | percent; `NaN` when not reported |
| `"customer_concentration"` | float64 | percent; `NaN` when not reported |
| `"ceo_tenure"` | float64 | years; `NaN` when not reported |
| `"company_age"` | int64 | years |
| `"employees"` | int64 | head count |

`history` holds every deal offered before the decision quarter, `m` of them, in the order in
which they were offered (by `period`). It has the 30 keys of `current`, each an array of length
`m`, and four more that are recorded after the decision:

| key | dtype | content |
|---|---|---|
| `"loss"` | float64 | 1 when the deal was worth less than the capital put in after five years, 0 when not; `NaN` while that is not yet known |
| `"multiple"` | float64 | value after five years divided by the capital put in; `NaN` while not yet known |
| `"add_ons"` | float64 | add-on acquisitions made during the five years; `NaN` while not yet known |
| `"outcome_period"` | int64 | the quarter in which the outcome became known; -1 while it is not yet known |

In a call for quarter `t` the outcome of a deal is filled in exactly when its `outcome_period` is
`t` or earlier. For every deal that is 20 quarters after its own `period`. A deal that was in
`history` at one call is at the same position at every later call; later calls add rows at the
end and fill in outcomes.

There is no `"loss"`, `"multiple"`, `"add_ons"` or `"outcome_period"` in `current`.

**Return value.** Anything `numpy.asarray` turns into a real-valued array of shape `[n]`. Entry
`i` is the probability that current deal `i` is a loss.

## `fit(train)`

`train` has the 34 keys of `history` and holds the public table: the deals of decision years 0 to
19 (it is the content of `train.npz`). Outcomes are filled in for the deals of years 0 to 14 and
missing for the deals of years 15 to 19. It is the same in every split. `fit` returns nothing;
keep what you learn in module-level variables.

## What the evaluator guarantees

* Point in time: the candidate runs in a process of its own. That process is sent `train`, and
  then, quarter by quarter, the deals offered since the previous call and the outcomes that have
  become known since the previous call. The outcome of a deal is sent only after the probability
  for that deal has been received.
* Calls come in time order within one evaluation, one call per quarter that has deals, and the
  module is imported fresh for each evaluation. State kept between calls is allowed.
* Every array is a private copy. Changing it changes nothing outside your function.
* On the `train` (dev) split the scored deals are the deals of decision years 5 to 14, which are
  in `train` with their outcomes. A model fitted in `fit` has seen the outcomes it is scored on
  there, so its dev score is an in-sample score. On every other split the scored deals are
  decided after year 19. A candidate that learns from `history` alone is scored walk-forward on
  every split, the dev split included.
* The global random generators (`random`, `numpy.random`) are seeded with 0 before the import.
  The hash seed of the candidate's process is fixed as well (`PYTHONHASHSEED` 0), so a set of
  strings is iterated in the same order in every evaluation.

## What the candidate must respect

* **Imports.** Only `numpy`, `scipy`, `math`, `statistics`, `itertools`, `functools`,
  `collections`, `bisect` and `heapq`.
* **No access to anything but the arguments.** No files, network, environment, interpreter
  internals, raw memory or other modules' globals. The policy lint (`swarm lint`) rejects such
  code before it runs; run it before you spend an evaluation.
* **Deterministic.** The same inputs must give the same probabilities. The host re-runs
  evaluations and compares. Seed any generator you create yourself.
* **Time.** One evaluation (import, `fit` and all `predict` calls together) has 180 seconds. The
  dev split has 40 calls; the others have 48.
* **Usable probabilities.** A value is usable when it is finite and inside [0, 1]; clip your
  output if rounding could take it outside. A deal without a usable value gets no score of its
  own and is counted in the health metrics: `coverage` must be 1 and `bad_probability_share` must
  be 0, or the candidate cannot be released. `NaN` counts as no answer; an infinite value or one
  outside [0, 1] counts as a bad probability as well. If a decision year has no usable
  probability at all, the evaluation is invalid.
* **Shape.** A return value that is not a real-valued array of shape `[n]` makes the evaluation
  invalid, as does any exception, an exit, or a crash of the candidate's process.

On the dev split an invalid evaluation reports the exception and the quarter at which it
happened, and the candidate's prints and traceback appear in the evaluation's `stderr_tail`. On
held-out splits it reports one fixed sentence: the stage that failed (import, fit or predict),
that the time ran out, or that a decision year was left without a usable probability (not how
many years). Anything the candidate prints there is discarded. Debug on the dev split.

## Minimal example

The incumbent: the loss rate among the outcomes known so far, for every deal of the quarter.

```python
import numpy as np


def predict(history, current):
    loss = history["loss"]
    known = ~np.isnan(loss)
    rate = float(loss[known].mean()) if known.any() else 0.5
    return np.full(current["deal_id"].shape[0], rate)
```

A candidate that uses `fit`: the loss rate of each sector in the public table, pulled toward the
overall rate.

```python
import numpy as np

_RATE = {}


def fit(train):
    known = ~np.isnan(train["loss"])
    overall = train["loss"][known].mean()
    for sector in range(8):
        rows = known & (train["sector"] == sector)
        _RATE[sector] = (train["loss"][rows].sum() + 20 * overall) / (rows.sum() + 20)


def predict(history, current):
    return np.array([_RATE[int(sector)] for sector in current["sector"]])
```
