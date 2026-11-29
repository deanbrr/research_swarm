---
name: audit
description: Audit a quantitative result for overfitting, data snooping, leakage or an unproven optimum, using checked statistics - deflated Sharpe ratio, probability of backtest overfitting, reality check, Diebold-Mariano, model confidence set, conformal coverage, independent feasibility and bound checks. Use when asked whether a backtest, trading strategy, forecast improvement, model comparison or optimization result is real, significant, overfit, or too good to be true.
when_to_use: Someone presents a Sharpe ratio, a backtest, a model that "beats" another, a forecast accuracy gain, or an "optimal" solution and wants to know if it holds up; or asks for a deflated Sharpe ratio, PBO, DM test, or a feasibility or optimality check.
argument-hint: "<what to audit: a returns file, a comparison, a solution>"
---

# Swarm research: audit a result

An audit asks one question of a claimed result: **what would this look like if nothing real were
there, and can we tell the difference?** No swarm is launched. You use the kit's statistics as a
calculator and its checklists as a method, and you report what the numbers support.

The request: `$ARGUMENTS`

The calculator (KIT is `${CLAUDE_PLUGIN_ROOT}`; if that shows a placeholder, find the folder
containing `scripts/swarm.py`):

    uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" stats list
    uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" stats help --json '{"name": "<function>"}'
    uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" stats <function> --file <kwargs.json>

Write the arguments to a JSON file rather than quoting them on the command line. A value
`{"@csv": "returns.csv", "column": "ret"}` or `{"@file": "series.json"}` loads a series from disk.
Read a function's `help` before you use it: conventions matter (per-period versus annualised
Sharpe, raw versus excess kurtosis, which loss is "better").

## First, get the three things every audit needs

1. **The per-unit series**, not the summary: per-period returns, per-observation losses,
   per-instance objective values. A Sharpe ratio or an RMSE with nothing behind it cannot be
   audited; say so and ask for the series.
2. **How many things were tried.** Every strategy, feature set, hyper-parameter setting and model
   that was looked at before this one was chosen. This is the number people least want to give
   and the one that matters most. If it is unknown, show the conclusion for several plausible
   values (10, 100, 1000) so the reader sees how much rests on it.
3. **What the result was compared against**, on which data, and whether that data played any part
   in choosing the result.

## A trading strategy or backtest

Reference: `${CLAUDE_PLUGIN_ROOT}/references/verification-finance.md`.

- **Probabilistic and deflated Sharpe ratio**: the probability the true Sharpe is positive given
  track length and fat tails, then discounted for the number of strategies tried. A deflated
  Sharpe below 0.95 means the result is within what selection alone produces.
- **Minimum track record length**: is the history long enough for this Sharpe to mean anything?
- **Probability of backtest overfitting** (needs the returns of the *other* variants tried, as a
  matrix): how often the in-sample winner is below median out of sample.
- **Reality check / SPA** (same matrix): is the best of the set better than the benchmark once
  the search is accounted for?
- **Mechanical checks** you can run on the code and data: future-perturbation invariance (change
  data after time t; outputs up to t must not move), costs and turnover (double the costs; does it
  survive?), sub-periods, parameter neighbours (a real effect degrades smoothly), the share of
  profit from the best few days, and whether the "improvement" comes from trading less.
- **If a language model helped build it on real market data**: the model has read about that
  period. Only data after its training cut-off is a clean test.

## A forecast or predictive-model comparison

Reference: `${CLAUDE_PLUGIN_ROOT}/references/verification-predictive.md`.

- **Diebold-Mariano** on the per-observation loss differences, with the small-sample correction
  and the right horizon: is the accuracy gain distinguishable from noise? (For nested models use
  the Clark-West form.)
- **Model confidence set** when several models were compared: which ones cannot be told apart
  from the best?
- **Skill against a naive forecast** on scaled errors; avoid percentage errors on series that
  approach zero.
- **Calibration** for probabilistic or interval forecasts: coverage tests, PIT, and a
  distribution-free conformal check of the claimed intervals.
- **Leakage checks**: duplicates between train and test, time order, features that predict the
  target implausibly well, preprocessing fitted on all the data, and the shuffled-target test (a
  pipeline that still "predicts" a shuffled target is leaking).
- **Was the test set used to choose the model?** If yes, its number is a selection score, not a
  result, and needs fresh data.

## An optimization result

Reference: `${CLAUDE_PLUGIN_ROOT}/references/verification-optimization.md`.

- **Feasibility, independently.** Recheck every constraint family from the problem data after
  rounding integer variables. Do not accept a solver's "optimal" or "feasible" flag: solvers
  accept points within tolerances that can hide a real violation.
- **Recompute the objective** from the solution.
- **How far from optimal?** State the evidence level honestly: none (a good-looking solution),
  solver-attested bound, or an independently checkable bound (multipliers anyone can verify). A
  wrong multiplier vector can only weaken a bound, so it is safe to check an untrusted one.
- **For a model with estimated inputs** (portfolio weights, prices, demand): an optimum of the
  estimated model is not an optimum of reality. Ask for out-of-sample evaluation and compare
  with a naive rule such as equal weighting.
- **For a heuristic compared across instances**: paired tests on the same instances, with fresh
  instances it was not tuned on.

## Reporting

- State the verdict first: **holds up**, **not distinguishable from luck or search**, or **cannot
  be audited without X**.
- Give each statistic with the inputs that produced it, especially the number of trials assumed.
- Separate what you computed from what you were told.
- List what you could not check. An audit that found nothing wrong is not a certificate.
- Do not round a failing result into a passing one, and do not run more tests after a failure in
  search of one that passes.

For a result that deserves more than an audit, the swarm's own machinery (fresh confirmation
slices and a sealed vault) is the stronger test: `/swarm-research:frame`, then `/swarm-research:solve`.
