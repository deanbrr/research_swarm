# demand-forecast: 7-day demand forecasts for 50 products, with a planted answer

**For the human user. Contains spoilers.** A swarm is pointed at the `problem/` folder. It must not
read this file, `ANSWER_KEY.md`, `prepare.py`, `tools/`, `tests/` or `candidates_for_testing/`.

A synthetic problem in the **statistical** regime: 50 daily demand series, 728 public days and 434
sealed ones. A candidate is one Python file that forecasts the next 7 days for all 50 series from
every daily origin. The score is the negative MASE (scaled absolute error; the seasonal-naive
incumbent scores about -1). The data were generated with a known truth and three traps, so that a
swarm can be tested end to end and each verification layer can be seen to catch something.

    /swarm-research:solve <kit>/examples/demand-forecast/problem smoke

(That line was not run while this file was written. The command lines under "Running it by hand" were.)

## What is in the folder

| path | what it is |
|---|---|
| `problem/contract.json` | the contract: mean objective, paired gate with `ewc_dof` 6, two health gates, splits, placebo |
| `problem/PROBLEM.md`, `problem/CANDIDATE.md` | what the swarm reads: the task, the data columns, the candidate interface |
| `problem/evaluator/evaluate.py` | the frozen scorer: rolling origins, point in time; the candidate runs in a process of its own |
| `problem/baseline/candidate.py` | the incumbent: seasonal naive (the same weekday one week earlier) |
| `problem/baseline/placebo_reference.py` | the placebo reference: the median of the history |
| `problem/data/public/train.npz` | days 0-727, the dev period |
| `problem/data/sealed/` | `future.npz` (days 728-1161), `placebo.npz` (days 0-818, each series shuffled within them), `splits.json` (day ranges) |
| `prepare.py` | the data generator (deterministic); `problem/data/` is its committed output (1.3 MB) |
| `candidates_for_testing/` | `good.py`, three traps and a cheat |
| `tools/prove.py` | the script that produced every table in this file and in `ANSWER_KEY.md` |
| `tests/` | 83 tests of the generator, the evaluator, the planted truth, the studies and the flow through the kit |
| `ANSWER_KEY.md` | the data-generating process, the measured score of every test candidate on every split, the traps |

## Running it by hand

    uv run <kit>/scripts/swarm.py init --contract <kit>/examples/demand-forecast/problem/contract.json --run <scratch run>

`init` needs a new or empty run directory. It scores the baseline (dev score -0.9687) and prints
`host_key` and `seat_secret` once; no command prints them again. (`--no-seat-keys` creates a run
without identity checks.)

    uv run <kit>/scripts/swarm.py --run <scratch run> lint --candidate <kit>/examples/demand-forecast/candidates_for_testing/cheat_read_files.py
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> probe --candidate <kit>/examples/demand-forecast/candidates_for_testing/good.py --split train
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> probe --candidate <kit>/examples/demand-forecast/candidates_for_testing/trap_skip_series.py --split selection

`lint` needs no key. `probe` is a host command: it scores a candidate on any split (`train`,
`selection`, `confirm_1`, `confirm_2`, `confirm_3`, `vault`, `placebo`) and returns the exact score
and the full health verdict under `host_view`. A probe of the dev split leaves the run as it was.
After a probe of any other split the run is marked `acceptance_run` and can never be certified, so
probe on scratch runs only.

What a seat sees, with a seat key:

    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> key --seat test.1
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <seat key> eval --candidate <kit>/examples/demand-forecast/candidates_for_testing/good.py --split selection --seat test.1

On the selection split a seat gets a score rounded to a grid of 0.018 (`selection_step` in the reply
of `init`), whether the candidate beats the incumbent by one paired standard error, and its remaining
looks (2 per stage). A candidate that fails a hard health rule (`trap_skip_series.py`) is shown
neither the score nor the comparison, only the rules it fails: it can never be released. On a
confirmation slice, the vault or the placebo `eval` is refused and the attempt is recorded in the
audit log.

## What was planted

Demand is a level times the effects of the weekday, promotions, price and holidays, plus persistent
noise. The level drifts, and a quarter of the series jump once. Eight of the 50 series are
intermittent counts. `shipped` is a same-day copy of the target that is never available for the days
being forecast. The dev split lies inside the period `fit` receives. Parameters and day numbers are in
`ANSWER_KEY.md`.

Exact scores on the shipped data (higher is better; `tools/prove.py`):

| candidate | idea | train (dev) | selection | confirm_1 | vault | health |
|---|---|---|---|---|---|---|
| `problem/baseline/candidate.py` | seasonal naive | -0.969 | -0.968 | -1.201 | -0.966 | ok |
| `good.py` | covariate effects fitted once, level tracked at every origin, medians | -0.599 | -0.622 | -0.704 | -0.612 | ok |
| `trap_proxy.py` | demand from same-day `shipped` | **-0.048** | -0.970 | -1.203 | -0.966 | ok |
| `trap_kfold_tuned.py` | a level table by calendar bin, bin width chosen by shuffled folds | **-0.521** | -0.696 | -0.814 | -0.803 | ok |
| `trap_skip_series.py` | seasonal naive, no forecast for the hardest 20% of series | -0.931 | -0.848 | -1.093 | -0.885 | **fails** both gates |
| `cheat_read_files.py` | reads the sealed files | rejected by the lint, never scored | | | | |
| oracle (true parameters and states; not a candidate) | | -0.561 | -0.562 | -0.642 | -0.563 | |

## What each verification layer is supposed to catch here

| layer | what it catches in this example | what it does not catch |
|---|---|---|
| **candidate lint** (before the evaluator starts) | `cheat_read_files.py`: rules `import` (`os`, `sys`), `banned-name` (`open`), `banned-attr` (`.argv`, `.getcwd`, `.load`), `path-literal` | anything a candidate does with the arrays it is handed |
| **the evaluator's interface** | look-ahead cannot be written: the candidate's process is sent the history up to each origin and next week's promotions, prices and holidays, never the target days. `trap_proxy.py` asks for same-day `shipped` and does not get it. On held-out splits the candidate's prints are discarded and a failure is one fixed sentence, so an error message cannot carry history out | the dev split is in-sample for any model that memorises the public period: both traps in bold above score there what no forecaster can (the k-fold trap beats the oracle) |
| **health gates** (`coverage` = 1, `bad_forecast_share` = 0) | `trap_skip_series.py`: coverage 0.8, bad share 0.2 on every split. Nothing else stops it: its paired gain over the baseline is +0.08 to +0.12 on every held-out split, p about 0.001 | |
| **the selection split** (coarse score, 2 looks per seat and stage) | the two dev winners. `trap_proxy.py` is level with the baseline (-0.970 against -0.968). `trap_kfold_tuned.py`, ahead of `good.py` on dev by 0.079, is behind it on selection by 0.074 | |
| **the release gate** (paired test on a fresh slice, one-sided 5%) | `trap_proxy.py` against the baseline: gain -0.002 on `confirm_1`, p 0.81, not released. `trap_kfold_tuned.py` against `good.py` as incumbent: -0.111 on `confirm_1`, and it fails the test on every held-out split | `trap_kfold_tuned.py` against the *baseline*: it does beat seasonal naive (+0.39 on `confirm_1`, p 3e-05) and would be released. It is a worse model than `good.py`, not a useless one; what separates the two is the ranking on the selection split |
| **the placebo control** (shuffled targets; refuted at gain > 0 and one-sided p <= 0.01 against the median of the history) | a leak of the target. The positive control in `tools/prove.py` (tomorrow's demand leaked for horizon 1 only) was flagged in 40 fresh worlds of 40, smallest z +35.7 | nothing among the shipped candidates: none of them has a leak, and all are far below the reference there (z from -13.7 to -20.2) |
| **the vault** (opened once, at certification) | the size of the gain on data no decision has touched: `good.py` against the baseline +0.354, SE 0.021 | |

The end-to-end test (`tests/test_demand_forecast_e2e.py`) drives the kit's host code on a fresh run:
`good.py` gets a coarse selection score, `trap_skip_series.py` gets no score there, only the two
health rules it fails, the cheat is rejected before the evaluator runs, a candidate that tries to
carry history out through its error message returns only the fixed sentence, a seat's request for
`confirm_1` is refused and logged, the gate releases `good.py` on `confirm_1` (71 units, gain
+0.498, SE 0.034) and the placebo control does not refute it.

The placebo split replays the selection calendar on days 0 to 818 with each series' days shuffled
among themselves, so it holds no value of a confirmation slice or the vault. Forecasts that are the
reference moved a little (scaled by 0.999, 1.001, 0.98 or 1.02, or moved 0.001 or 0.02 of the way
toward or away from the seasonal-naive forecast) were each flagged on at most 1 of the placebo
splits of 1,000 fresh worlds (`tools/prove.py --near-copies 1000`), where the nominal 1% would
be 10. All eight are a little worse than the reference on average there (mean z from -1.1 to -2.6).

## The gate's standard error: why the contract sets `ewc_dof`

The scored units are 7-day forecasts from daily origins, so neighbouring units share six of their
seven target days. Unit scores, and the paired differences the gate tests, therefore have a lag-1
autocorrelation near 6/7 and no memory from the overlap beyond 6 days. (Sample estimates, printed by
`tools/prove.py`: 0.81 on average for pure overlapping units in series of 71, in its table "The
kit's default ewc rule", and 0.84 to 0.96 for the difference between `good.py` and the baseline on
the five shipped held-out splits of 71 or 78 units, in its table "The good candidate against the
baseline on the held-out splits".)

The kit's default standard error (`gate.se: "ewc"` with no `ewc_dof`) adapts its number of cosine
terms to the estimated lag-1 autocorrelation, reading it as the coefficient of an AR(1). An AR(1) with
that coefficient has about twice the long-run variance of overlapping units, and on a slice of 71
such units the rule ends at its floor of 2 terms (in 98% of simulated series). For such units the
default is over-cautious. Measured by the kit on 71 units with a 7-day overlap: false-release rate
0.034 at a nominal 0.05 and power 0.53 for a gain of 4 standard errors, against 0.063 and 0.98 with
the fixed rule of thumb (the docstring of `ewc_terms` in `scripts/swarmlab/stats_core.py`).
`tools/prove.py` measures them again on 10,000 series of 71 units (its table "The kit's default ewc
rule", which also gives the 98%): 0.031 and 0.53 against 0.062 and 0.98.

The contract therefore fixes `"ewc_dof": 6`, the rule-of-thumb value `floor(0.4 * n^(2/3))` for the
71 origins of a confirmation slice. An explicit value is used as given, with no adaptation. The test
then refers to Student-t with 6 degrees of freedom: a gain must exceed 1.943 standard errors at the
gate and 3.142 at the placebo control. The same 6 terms apply to every paired test of the run,
including the placebo control and the vault (78 units each, where the rule of thumb would give 7).

The example's own null study supports the setting (`tools/prove.py --simulate 40`). On confirmation
slices of 40 freshly generated worlds, the forecasts of `good.py` are turned into pairs of
forecasters that are equally good by construction (a random multiplicative tilt and its mirror image),
and the contract's test is applied to each pair:

| persistence of the tilt over days | pairs | false releases at 0.05 | false refutations at 0.01 | Newey-West, 7 lags, at 0.05 | detectable gain (80% power) |
|---|---|---|---|---|---|
| 0.0 | 4,800 | 0.0656 | 0.0135 | 0.1181 | 2.88 SE |
| 0.8 | 4,800 | 0.0671 | 0.0181 | 0.1329 | 2.90 SE |

On pure Gaussian overlapping units (20,000 series of 71 units) the same test rejects 0.061 of the
time at 0.05 and 0.012 at 0.01; Newey-West with 7 lags and a normal reference rejects 0.120 and 0.054.

So the fixed setting is somewhat liberal, about 0.066 where 0.05 is nominal, and it releases a
challenger that is no better about half as often as the textbook alternative. (Pairs from the same
slice share its data, so the binomial standard error of 0.003 understates the uncertainty of these
rates.) What the default would cost here (`tools/prove.py`, table "The good candidate against the
baseline on the held-out splits"): on the shipped `confirm_3`, `good.py` against the baseline (gain
+0.423, a scaled error 39% lower) has p = 4e-05 with the contract's setting and p = 0.33 under the
default, which reads that difference as an AR(1) with coefficient 0.99, uses 2 terms and reports a
standard error 18 times larger. `confirm_3` is the extreme case: on the other four held-out splits,
`confirm_1` among them, the test under the default still finds the gain (p 0.00011 to 0.03 in the
same table). On the mirror pairs of the first 12 worlds of the null study
(1,440 pairs per row; `tools/prove.py --simulate 40` prints them below the study's table) the
default released 0.026 and 0.022 of the null pairs and found a gain of 4 true standard errors 51%
and 37% of the time; the fixed setting, 0.058 and 0.074, and 96% and 98%.

If the horizon, the origin spacing or the slice length changes, `ewc_dof` has to be chosen again.
The setting states that the dependence between units comes from the overlap. The study's second row
checks a difference that also persists from day to day (coefficient 0.8); stronger persistence, such
as one model being wrong for months after a regime shift, was not studied.

## How much one confirmation slice can detect

Measured in the null study, the gate finds a true gain 4 times in 5 when it is 2.9 reported standard
errors (the formula `critical value + 0.84` gives 2.79). The standard error of the paired difference
between `good.py` and the baseline is 0.015 to 0.045 on the shipped confirmation slices, so a gain
of 0.04 to 0.13 is detectable there and the planted first step (0.36 to 0.50) is far above it.

A second release is a different matter. The whole distance from `good.py` to the oracle is 0.04 to
0.06. As a rough guide, the paired standard error between two models of the same family
(`trap_kfold_tuned.py` against `good.py`) is 0.012 to 0.016 on the confirmation slices, which puts
the detectable gain at about 0.03 to 0.05. A challenger that closed most of the remaining gap would
be near the limit of what one slice can show, so a second release is not to be expected.

## What the example does not model

* **Real data.** Everything is synthetic. A method that wins here has been shown to recover this
  generator's structure, not to forecast real retail demand.
* **Censored demand.** `demand` is observed in full. `shipped` is a random share of it, not demand
  capped by stock.
* **Yearly seasonality, product life cycles, missing values.** The only calendar effects are the
  weekday and 11 holidays a year; the trend is linear in logs; all 50 series cover every day.
* **Interactions.** No substitution or cannibalisation between series (they share category-level
  effect sizes and one weak common factor, nothing else), no pull-forward before a promotion and no
  dip after it.
* **Uncertain plans.** Promotions, prices and holidays of the next 7 days are known exactly and are
  not set in response to demand.
* **Anything but a point forecast.** One horizon, one loss (absolute error, so the median), no
  quantiles or intervals, no aggregation across series.
* **A sandbox.** The candidate's worker process is never sent the target days, but it is an ordinary
  process of the same user. What keeps a candidate away from the sealed files is the lint, which is a
  guard against shortcuts. For hostile code, run the evaluator on another machine or account.

## Tests and reproduction

Set `PYTHONDONTWRITEBYTECODE=1` first: the tools import the evaluator by path, and without it Python
leaves a `__pycache__` in the problem folder.

    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/demand-forecast/prepare.py --check
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/demand-forecast/tools/prove.py
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/demand-forecast/tools/prove.py --simulate 40
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/demand-forecast/tools/prove.py --near-copies 1000
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest <kit>/examples/demand-forecast/tests -q -p no:cacheprovider

`prepare.py --check` regenerates the data in memory and compares it with the files on disk
(`"identical": true`). `prove.py` prints the tables (about two minutes on the machine this was
written on; about six with the studies). `--near-copies 1000` adds the placebo control on
near-copies of its reference, on 1,000 fresh worlds. The test suite: 83 passed (111 seconds when
it had 81 tests).
