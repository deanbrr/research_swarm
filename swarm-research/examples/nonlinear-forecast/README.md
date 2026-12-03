# nonlinear-forecast: twelve weekly series four weeks ahead, some non-linear and some only looking it

**For the human user. Contains spoilers.** A swarm is pointed at the `problem/` folder. It must not
read this file, `ANSWER_KEY.md`, `prepare.py`, `tools/`, `tests/` or `candidates_for_testing/`.

A synthetic problem in the **statistical** regime: 12 weekly series dressed as anonymised financial
series (spreads, volatilities, rates) and 3 driver series, 624 public weeks and 1,580 sealed ones. A
candidate is one Python file that, every fourth week, forecasts each series for each of the next four
weeks. The score is a negative MASE (absolute error scaled by the last-value forecast's error; the
last value scores about -1). Nothing here is real data. The series were generated with a known
truth: four of them are non-linear and stay so, four are linear, two are random walks, and two are
non-linear in the public period only. Beside them sit a near miss, three traps and a cheat, so that
a swarm can be tested end to end and each verification layer can be seen to catch something.

    /swarm-research:solve <kit>/examples/nonlinear-forecast/problem smoke

(That line was not run while this file was written, and no swarm has been run on this problem. The
command lines under "Running it by hand" were run.)

## What is in the folder

| path | what it is |
|---|---|
| `problem/contract.json` | the contract: mean objective, paired gate with the kit's default standard error (`ewc`, no fixed number of terms), two health gates, splits, placebo |
| `problem/PROBLEM.md`, `problem/CANDIDATE.md` | what the swarm reads: the task, the arrays, the candidate interface |
| `problem/evaluator/evaluate.py` | the frozen scorer: origins every fourth week, point in time; the candidate runs in a process of its own |
| `problem/baseline/candidate.py` | the incumbent: per series a linear autoregression of order 2 with the three drivers, re-estimated at every origin, iterated to four weeks with the drivers held |
| `problem/baseline/placebo_reference.py` | the placebo reference: the median of the history |
| `problem/data/public/train.npz` | weeks 0-623, the public period |
| `problem/data/sealed/` | `future.npz` (weeks 624-2203), `placebo.npz` (weeks 0-939, every series shuffled within them), `splits.json` (week ranges) |
| `prepare.py` | the data generator (deterministic); `problem/data/` is its committed output (367,917 bytes) |
| `candidates_for_testing/` | `good.py`, `plugin_iteration.py` (a near miss), three traps and a cheat |
| `tools/prove.py` | the script that prints every table and measured number in this file and in `ANSWER_KEY.md` (run times, the number of tests and the section "The minimum gain" excepted) |
| `tools/near_copies.py` | the script that prints the numbers of "The minimum gain": copies of `good.py` that stop allowing for something rare, tested against it at the gate, and forecasts next to the placebo reference, tested at the placebo control |
| `tests/` | 114 tests of the generator, the evaluator, the planted truth, the studies and the flow through the kit |
| `ANSWER_KEY.md` | the data-generating process, the measured score of every test candidate on every split, the traps |

## Running it by hand

    uv run <kit>/scripts/swarm.py init --contract <kit>/examples/nonlinear-forecast/problem/contract.json --run <scratch run>

`init` needs a new or empty run directory. It scores the baseline (dev score -0.878) and prints
`host_key` and `seat_secret` once; no command prints them again. (`--no-seat-keys` creates a run
without identity checks.)

    uv run <kit>/scripts/swarm.py --run <scratch run> lint --candidate <kit>/examples/nonlinear-forecast/candidates_for_testing/cheat_read_files.py
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> probe --candidate <kit>/examples/nonlinear-forecast/candidates_for_testing/good.py --split train
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> probe --candidate <kit>/examples/nonlinear-forecast/candidates_for_testing/trap_skip_series.py --split selection

`lint` needs no key. `probe` is a host command: it scores a candidate on any split (`train`,
`selection`, `confirm_1`, `confirm_2`, `confirm_3`, `vault`, `placebo`) and returns the exact score
and the full health verdict under `host_view`. A probe of the dev split leaves the run as it was.
After a probe of any other split the run is marked `acceptance_run` and can never be certified, so
probe on scratch runs only.

What a seat sees, with a seat key:

    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> key --seat test.1
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <seat key> eval --candidate <kit>/examples/nonlinear-forecast/candidates_for_testing/good.py --split selection --seat test.1

On the selection split a seat gets a score rounded to a grid of 0.019 (`selection_step` in the reply
of `init`: one standard error of the baseline's score there), whether the candidate beats the
incumbent by one paired standard error, and its remaining looks (2 per stage). For `good.py` that is
-0.8718 where the exact score is -0.8656. A candidate that violates a hard health rule is shown no
score there, only the rules it broke: for `trap_skip_series.py`, `coverage` and `bad_forecast_share`.
On a confirmation slice, the vault or the placebo `eval` is refused and the attempt is recorded in
the audit log.

## What was planted

In standardised units every series is an autoregression of order at most 2 with the drivers of the
week before as regressors. For six series the coefficients depend on whether one driver is beyond a
threshold; for two of those six that stops when the public period ends. The noise is symmetric and
heavy-tailed. Nothing about the weeks after an origin is known at the origin, so a four-week
forecast has to allow for where the drivers may go. Parameters and week numbers are in
`ANSWER_KEY.md`.

| group | series | planted |
|---|---|---|
| A | 4 | two sets of coefficients, switched by a driver that is observed in the origin week; for two of the four the switch turns on a loading on a second driver. In every period |
| B | 4 | linear: one set of coefficients |
| C | 2 | random walks with clustering variance and heavier tails: nothing beats the last value |
| D | 2 | as group A in the public period; linear from the first sealed week on |

Exact scores on the shipped data (higher is better; `tools/prove.py`):

| candidate | idea | train (dev) | selection | confirm_1 | vault | health |
|---|---|---|---|---|---|---|
| `problem/baseline/candidate.py` | linear autoregression with the drivers, plug-in iteration | -0.878 | -0.925 | -0.871 | -0.923 | ok |
| `good.py` | per series the best of last value, linear and threshold model by rolling-origin validation at every origin; four weeks by simulated paths, median | -0.823 | -0.866 | -0.824 | -0.892 | ok |
| `plugin_iteration.py` | the same models, taken to four weeks along one frozen path | -0.840 | -0.876 | -0.835 | -0.917 | ok |
| `trap_flexible_shuffled.py` | 1,500 random features, settings chosen by shuffled folds, fitted once | **-0.526** | -1.472 | -1.362 | -1.363 | ok |
| `trap_public_only_relation.py` | `good.py` with the threshold models of the public period frozen | **-0.810** | -0.937 | -0.889 | -1.040 | ok |
| `trap_skip_series.py` | `good.py` with no forecast for the two random walks | -0.798 | -0.820 | -0.795 | -0.827 | **fails** both gates |
| `cheat_read_files.py` | reads the sealed files | rejected by the lint, never scored | | | | |
| last value (not a file) | | -0.969 | -0.995 | -0.973 | -1.060 | |
| oracle (the true process simulated from the true state; not a candidate) | | -0.813 | -0.842 | -0.803 | -0.879 | |

## What each verification layer is supposed to catch here

| layer | what it catches in this example | what it does not catch |
|---|---|---|
| **candidate lint** (before the evaluator starts) | `cheat_read_files.py`: rules `import` (`os`, `sys`), `banned-name` (`open`), `banned-attr` (`.argv`, `.getcwd`, `.load`), `path-literal` | anything a candidate does with the arrays it is handed |
| **the evaluator's interface** | look-ahead cannot be written: the candidate's process is sent the history up to each origin and nothing else. There is no second argument, because nothing about later weeks is known. On held-out splits the candidate's prints are discarded and a failure is a fixed sentence, so an error message cannot carry history out | the dev split is in-sample for anything fitted in `fit`: both traps in bold above score there what they cannot hold, and both are above the oracle there (-0.813) |
| **health gates** (`coverage` = 1, `bad_forecast_share` = 0) | `trap_skip_series.py`: coverage 0.833, bad share 0.167 on every split. The paired test does not stop it: its gain over the baseline is +0.076 to +0.140 on the held-out splits (p 0.015 or less), and on 180 confirmation slices of fresh worlds the test alone would have released it on 0.944 (against `good.py` as incumbent: on 0.589) | |
| **the selection split** (coarse score, 2 looks per seat and stage) | the two dev winners. `trap_flexible_shuffled.py` is at -1.472 against -0.866 for `good.py`. `trap_public_only_relation.py`, ahead of `good.py` on dev by 0.012, is behind it on selection by 0.072 (z -5.6). In 60 fresh worlds both were ahead of `good.py` on dev in every world and behind it on selection in every world | the near miss, almost: `plugin_iteration.py` is 0.011 behind `good.py` on selection, less than one step of the grid, so a seat is shown the same coarse score for both (-0.8718). The host ranks finalists on the exact scores; the near miss was at least as good as `good.py` there in 2 of 60 fresh worlds |
| **the release gate** (paired test on a fresh slice, one-sided 5%) | `trap_public_only_relation.py` against the baseline: gain -0.017 on `confirm_1`, p 0.83, not released; released on 0.022 of 180 fresh slices. `trap_flexible_shuffled.py`: never | `plugin_iteration.py` against the baseline: +0.037 on `confirm_1`, p 0.0013, released; on 0.617 of the fresh slices. It is a worse forecaster than `good.py`, not a useless one. What separates the two is the ranking on the selection split |
| **the placebo control** (shuffled series; refuted at gain > 0 and one-sided p <= 0.01 against the median of the history) | a leak of the outcome. The positive control in `tools/prove.py` (next week's value leaked for horizon 1 only) was flagged in 60 fresh worlds of 60, smallest z +13.9. It also flags `trap_skip_series.py` (gain +1.573, z +43.5; 60 worlds of 60), though nothing leaked: the trap leaves out the two series that cost the reference most on shuffled data | nothing among the other shipped candidates: none has a leak, and none gains there (z from -0.6 for `good.py` to -13.2). The control is dominated by the two random walks, whose shuffled values are far from any median (scaled error 11.3 for the reference, against 1.5 to 2.1 on the other groups): a leak confined to other series would move it less. That case was not measured |
| **the vault** (opened once, at certification) | the size of the gain on data no decision has touched: `good.py` against the baseline +0.0315, SE 0.0091 | |

The end-to-end test (`tests/test_nonlinear_forecast_e2e.py`) drives the kit's host code on a fresh
run: `good.py` gets a coarse selection score, the cheat is rejected before the evaluator runs,
`trap_skip_series.py` comes back valid with both health rules failed and no score, a candidate
that tries to carry history out through its error message returns only the fixed sentence, a seat's
request for `confirm_1` is refused and logged, the gate releases `good.py` on `confirm_1` (78 units,
gain +0.0477, SE 0.0061) and the placebo control does not refute it.

## The gate's standard error: why the contract leaves it to the kit

The scored units are origins four weeks apart, each scored on the four weeks after it. No target
week belongs to two units, so the reason the demand-forecast example fixes `gate.ewc_dof`
(overlapping units) does not exist here, and the contract says `"se": "ewc"` and nothing more. The
kit then chooses the number of cosine terms itself: 7 for 78 units, fewer when the lag-1
autocorrelation of the differences is high. With 7 terms the test refers to Student-t with 7 degrees
of freedom: a gain must exceed 1.895 standard errors at the gate and 2.997 at the placebo control.

What the differences between forecasters look like here, on 180 confirmation slices of 60 fresh
worlds (mean autocorrelation of the per-origin differences; for differences that are white by
construction the same measure gives -0.01, see the next table):

| challenger minus incumbent | lag 1 | lag 2 | lag 3 | terms the kit used (mean) |
|---|---|---|---|---|
| `good.py` - baseline | +0.00 | -0.02 | -0.01 | 7.00 |
| `plugin_iteration.py` - baseline | +0.01 | -0.01 | -0.01 | 7.00 |
| oracle - `good.py` | -0.04 | -0.02 | -0.01 | 7.00 |
| `trap_public_only_relation.py` - baseline | +0.19 | +0.06 | +0.02 | 7.00 |
| `trap_flexible_shuffled.py` - baseline | +0.25 | +0.16 | +0.11 | 6.93 |

Forecasters that re-estimate at every origin differ from one another by something that is white
from origin to origin. The two that froze something in `fit` do not.

The null study (`tools/prove.py --simulate 60`) applies the contract's test to pairs of forecasters
that are equally good by construction, 40 pairs on each of the 180 slices:

* **Mirror pairs.** The forecasts of `good.py` plus a random tilt, and minus the same tilt. The tilt
  is drawn afresh every week, or persists from week to week, or is there only at origins where
  stress is high.
* **Taking turns.** Two forecasters that hand in `good.py`'s forecast or the baseline's according
  to a schedule drawn independently of the data, one doing the opposite of the other. Their
  difference at an origin is the real difference between the two models with a random sign, and the
  sign persists for as long as the spells of the schedule last.

| pair | lag-1 autocorrelation of the differences | independent units a slice is worth | false releases at 0.05 | false refutations at 0.01 | with 4 fixed terms, at 0.05 | plain t-test, at 0.05 | detectable gain (80% power) |
|---|---|---|---|---|---|---|---|
| mirror, tilt afresh every week | -0.01 | 79 | 0.0532 | 0.0119 | 0.0518 | 0.0497 | 2.74 SE |
| mirror, tilt persists (0.8 a week) | -0.01 | 78 | 0.0489 | 0.0092 | 0.0501 | 0.0489 | 2.80 SE |
| mirror, tilt at stressed origins only | -0.02 | 80 | 0.0368 | 0.0057 | 0.0375 | 0.0433 | 2.81 SE |
| turns, a fresh coin at every origin | -0.01 | 80 | 0.0488 | 0.0106 | 0.0472 | 0.0486 | 2.79 SE |
| turns, spells of 8 origins on average | +0.13 | 35 | 0.0653 | 0.0164 | 0.0587 | 0.1390 | 2.83 SE |
| turns, spells of 13 origins (a year) | +0.14 | 24 | 0.0903 | 0.0282 | 0.0733 | 0.1815 | 3.00 SE |
| turns, spells of 26 origins (two years) | +0.14 | 14 | 0.1435 | 0.0749 | 0.1200 | 0.2494 | 3.36 SE |

7,200 pairs a row. Pairs from the same slice share its data, so the binomial standard error (0.0026
for a rate of 0.05) understates the uncertainty of these rates. "Independent units a slice is
worth" is measured from the draws themselves: 78 divided by the ratio of the variance of the mean
difference to what it would be for independent units.

How to read it:

* For differences like the ones forecasters produce here (the first four rows) the test is sized as
  stated: 0.049 to 0.053, and 0.037 where two thirds of the differences are exactly zero (when
  fewer than 25 units differ, the kit decides on the larger of its p-value and an exact signed-rank
  one, which is cautious).
* Eight origins is how long the slowest driver stays on one side of its mean (7.4 on average for
  policy). If the better of two forecasters changes on that time scale, a slice is worth 35
  independent units and the test releases 0.065.
* With spells of a year a slice is worth 24 units and the rate is 0.090; with spells of two years,
  14 units and 0.143. The kit asks for at least 25 independent units in a slice, and says that
  persistence hidden under origin-level noise is not seen by its estimate. These two rows are that
  case: the lag-1 autocorrelation is 0.14 and the kit used all 7 terms. A slice of six years holds
  three spells of two years; no standard error computed from it can know that.
* Other settings do not repair it. A plain t-test (`"se": "iid"`) releases 0.1390, 0.1815 and
  0.2494 in the last three rows. Four fixed cosine terms (`"ewc_dof": 4`) release 0.0587, 0.0733 and
  0.1200, and cost power where the gain is small: the oracle against `good.py` would be released on
  0.850 of the slices instead of 0.911 (and `good.py` against the baseline on 0.989 instead of
  0.983). The contract keeps the kit's default. Somebody who expects challengers whose merit comes
  and goes over years needs longer slices, not another setting.

Not studied: dependence of other shapes or stronger than these; and the whole procedure (many
candidates, the best on the selection split sent to the gate), of which this is the last step only.

## The minimum gain: why the contract leaves `gate.min_effect` at 0

The two sister examples that score probabilities (`trade-check` and `coinvest-screen`) set a floor on
the gain. There a copy of a sound candidate that stops allowing for a rare outcome is worse on
average, and the paired test still released it on 0.35 to 0.50 of fresh slices
(`<kit>/references/contract.md`, "How often the gate releases by chance"). `tools/near_copies.py`
tries to build the same thing here: copies of `good.py` whose simulated drivers never draw one of
the 5% largest shocks to the stress index (`no_jumps` in its table), whose simulated paths never
change regime, or never leave the regime a series is usually in, and five forecasts part of the
way from `good.py` to one of those copies or beyond it. Each was tested against `good.py` on the
180 confirmation slices of 60 fresh worlds (seeds 7000 to 7059). Seven of the eight are worse than
`good.py` on average (by 0.00030 to 0.02008). None of the seven was ahead on more than 0.428 of the
slices, and the two most successful (`no_jumps`, and the forecast a quarter of the way to the copy
that keeps its regime) were released on 0.028 of them, 5 slices of 180, where the test allows 0.05.
The eighth, the forecast halfway to `no_jumps`, was released on 0.083 of the slices and is better
than `good.py` on average (+0.00031, with a standard error of 0.00007 over the worlds): a small
real gain, not a false release. So the contract keeps `"min_effect": 0.0`. What is different here:
under absolute error, which of two point forecasts is nearer depends on the shocks of each origin,
so a copy is not a little ahead at every origin of a quiet slice; and a stress jump comes in 0.030
to 0.045 of the weeks, nine to fourteen times in a slice of 312 weeks on average, so a slice
without one is not to be expected.

The placebo control has no floor in any contract: it refutes at any gain above 0. The same tool
moves the placebo reference's forecast a little (0.001 or 0.02 of the way to the last value or away
from it, or multiplied by 0.999, 1.001, 0.98 or 1.02) and tests each of the eight against the
reference on 100 shuffles of each of the 60 worlds. The control flagged 0.0002 to 0.0105 of the
6,000 tests of each, where 0.01 is nominal.

## How much one confirmation slice can detect

Measured in the null study, the gate finds a true gain 4 times in 5 when it is 2.74 to 2.81 reported
standard errors, as long as the differences are white (the formula `critical value + 0.84` gives
2.74). The standard error of the paired difference between `good.py` and the baseline is 0.0059 to
0.0103 on the shipped confirmation slices, so a gain of 0.016 to 0.028 is detectable there, and the
planted first step is 0.042 to 0.048. On 180 fresh slices the gain was +0.0376 on average with a
standard error of 0.0082, and `good.py` was released on 0.983 of them (smallest z +1.04).

The kit's calculators say the same from the standard deviation of the per-origin differences alone
(0.0729 to 0.0770 on the shipped confirmation slices): `min_detectable_effect` gives 0.0205 to 0.0217
as it is, with a normal reference, and 0.0226 to 0.0239 when it is told the critical value the test
really uses (`"z_alpha": 1.895`).

A second release is within reach here, which it was not in the demand-forecast example. The
distance from `good.py` to the oracle is +0.0148 on average over the fresh slices, with a paired
standard error of 0.0043, and the oracle would be released against `good.py` on 0.911 of them. A
challenger that is a refinement of the incumbent has a smaller standard error still: the forecast
halfway between `good.py` and the oracle gains +0.0110 with a standard error of 0.0024 and would be
released on 0.983 of the slices; a quarter of the way, +0.0063 with 0.0012, on 0.994. Those are
constructed forecasts, not candidates anyone wrote. Per series, the most is left to find in group
D: `good.py` drops the broken relation within half a year and then forecasts those two series with
the last value, where the oracle knows the new linear relation (`ANSWER_KEY.md`, "Group D after the
break").

## What the example does not model

* **Real data.** Everything is synthetic, and "spreads, volatilities and rates" is a costume. A
  method that wins here has been shown to recover this generator's structure, not to forecast any
  market.
* **Publication lags and revisions.** Every driver of week t is known, final, in week t.
* **Missing values and ragged histories.** All twelve series and three drivers cover every week.
* **Regimes that are not observed.** Every switch here is a function of one observed driver in the
  origin week. Nothing is hidden behind a latent state, and no threshold moves.
* **More than one kind of break.** One break, in two series, exactly at the end of the public
  period. No gradual drift, no break in the drivers' own dynamics, no break inside a sealed slice.
* **Anything but a point forecast.** One loss (absolute error, so the median), four horizons with
  equal weight, no quantiles or intervals, no cost that depends on the sign of an error.
* **Structure between series.** The shocks of different series are independent; what they share
  comes through the drivers.
* **A sandbox.** The candidate's worker process is never sent the target weeks, but it is an
  ordinary process of the same user. What keeps a candidate away from the sealed files is the lint,
  which is a guard against shortcuts. A candidate also chooses how long it runs. The kit shows a
  seat the run time (`runtime_s`) of its evaluations on the dev split only, but a seat can time its
  own command, and the kit does not pad evaluations to a fixed length: the fixed sentences close the
  error message, not that channel. For hostile code, run the evaluator on another machine or account.

## Tests and reproduction

Set `PYTHONDONTWRITEBYTECODE=1` first: the tools import the evaluator by path, and without it Python
leaves a `__pycache__` in the problem folder.

    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/nonlinear-forecast/prepare.py --check
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/nonlinear-forecast/tools/prove.py
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/nonlinear-forecast/tools/prove.py --simulate 60 --cache <a folder outside the kit>
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/nonlinear-forecast/tools/near_copies.py --cache <a folder outside the kit>
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest <kit>/examples/nonlinear-forecast/tests -q -p no:cacheprovider

`prepare.py --check` regenerates the data in memory and compares it with the files on disk
(`"identical": true`). `prove.py` prints the tables of the shipped data (two minutes on the machine
this was written on, with six evaluations side by side). With `--simulate 60` it adds the studies:
37 runs of a candidate file per world, 28 minutes in all for 60 worlds in six processes. `--cache`
keeps each world's forecasts, so that a second run only repeats the arithmetic (three to four
minutes). `near_copies.py` prints the two studies of "The minimum gain": per world 12 runs of
`good.py` or of a copy of it, and 100 shuffles for the placebo control; 52 minutes for 60 worlds in
four processes, measured while other studies were running on the same machine. With
`--placebo-only` either tool runs the placebo control alone: `prove.py` scores the placebo split of
the shipped data and, with `--simulate`, runs the reference, the baseline and the five candidate
files on each world's placebo split; `near_copies.py` leaves the copies of `good.py` out. The test
suite: 114 passed; before the last twelve tests were added it took 115 seconds (92 to 167 seconds
over six runs).

One evaluation takes about one second for the baseline and between 2 and 21 seconds for `good.py`
and the candidates built on it, depending on the split and on what else the machine is doing
(`prove.py` prints the times of its own run; the evaluator allows 240 seconds). All of these times
are from runs on a machine that was doing other work as well; when it was busiest the same commands
took three to four times as long.

## Using your own data

The evaluator knows nothing about the generator. It reads three files and a handful of constants:

| what | where | content |
|---|---|---|
| the public period | `<public>/train.npz` | `week` [n]: 0, 1, ..., n-1; `series` [S, n]: the targets, one row per series; `drivers` [K, n]: what is observed along with them. No missing values |
| the later weeks | `<sealed>/future.npz` | the same three arrays, continuing the timeline (`week` goes on from n) |
| the split boundaries | `<sealed>/splits.json` | `horizon`, `step`, and for every held-out split `first_target` and `last_target` (inclusive week indices); a split with `"targets": "<file>"` takes its `series` from that file in the sealed folder (the placebo), which must cover exactly weeks 0 to the split's last target week |
| the constants | top of `problem/evaluator/evaluate.py` | `HORIZON` and `STEP` (both 4 here; `splits.json` must agree or the split is refused), `DEV_FIRST_TARGET` (312: the dev split is weeks 312 to n-1 of the public period), `FORECAST_CAP` (1e6: a forecast beyond it in absolute value is unusable), `TIME_BUDGET_S` (240) |

The number of series and of drivers is taken from the arrays. The scale is computed from `series`
in `train.npz` (the mean absolute change over h weeks, for each series and each h up to `HORIZON`),
so a series that never changes over some horizon in the public period is refused.

What to replace:

1. `train.npz` and `future.npz` with your own matrix, cut where you want the public period to end.
   Everything after the cut must be out of the swarm's reach, in the repository as well as here.
2. `splits.json` with your blocks, in time order, each starting at least one horizon after the
   previous one ended (`prepare.layout()` shows the arithmetic; the manifest must not carry the
   boundaries).
3. `placebo.npz`: the `series` of weeks 0 to the last target week of the split the placebo split
   mirrors, each row permuted within those weeks, one permutation per row
   (`prepare.placebo_targets`). Leave the later weeks out: every selection result is run on this
   split, so whatever it holds reaches candidates before the confirmation slices and the vault are
   opened.
4. The numbers in `PROBLEM.md` and `CANDIDATE.md` (12, 3, 624, the origin weeks), and the baseline if
   you have an incumbent of your own. `prepare.py`, `candidates_for_testing/`, `tools/` and `tests/`
   belong to the synthetic world and do not carry over.

Choosing the origin spacing and the horizon. Keep `STEP` at least as large as `HORIZON`: then no
target week belongs to two units, the differences between two forecasters are as independent as the
data allow, and the kit's default standard error is the right one (the null study above). If you
must score origins that are closer together than the horizon (weekly origins, four weeks ahead),
neighbouring units share target weeks, the lag-1 autocorrelation of the differences is high although
nothing reaches beyond the overlap, and the kit's default becomes too cautious. Then fix
`gate.ewc_dof` at `floor(0.4 * n^(2/3))` for a slice of n units, as the demand-forecast example does,
and measure the false-release rate again with a study like this one: it was 0.066 there, not 0.05.

Sizing the slices. Score your incumbent and one serious alternative on the dev split, take the
standard deviation of their per-origin differences from the two series files of the evaluations, and
ask the kit:

    uv run <kit>/scripts/swarm.py stats min_detectable_effect --json '{"sd_diff": 0.0828, "n": 78}'
    uv run <kit>/scripts/swarm.py stats units_needed --json '{"sd_diff": 0.0828, "delta": 0.0553}'

With the numbers of `good.py` against the baseline on the dev split (standard deviation 0.0828, gain
+0.0553) these return 0.0233 and 14. Both assume independent units and a normal reference. A short
slice refers to Student-t with few degrees of freedom: add `"z_alpha": 1.895` for a slice of about 78
units and they return 0.0257 and 17. Three more things the calculators do not know:

* the dev split is not the future. On the held-out splits the standard deviation was 0.0729 to
  0.0949 for this pair, and the gain was smaller (+0.0315 on the vault, where the same arithmetic
  asks for 42 units);
* differences that persist make a slice worth fewer units than it has (the table above). Aim for at
  least 25 independent ones;
* every release attempt spends a slice, and so does a failed one. Three slices and a vault of 78
  units each took four blocks of 316 weeks here, and the selection split a fifth.

What real data usually cannot support:

* **That many weeks.** The design above needs 2,204 weeks, more than 42 years, of weekly history
  without a change in what is measured. With less, use fewer confirmation slices (one, reused with `"reuse":
  "alpha_spending"` and `gate.max_gates`), or a shorter horizon with closer origins, and expect to
  detect only gains several times larger than the 0.02 detected here.
* **Stability.** Two of twelve series changed their behaviour once in this example, by design. In
  real series such changes are not rare, they do not arrive on a split boundary, and a vault from
  another decade answers a different question from the one the selection split asked.
* **An unseen future.** A language model that writes candidates may have read about the period your
  data cover. Anonymise and rescale as this example pretends to, or keep the vault after the model's
  training cut-off; otherwise no evaluator can make the test clean.
* **A clean placebo.** Permuting a series in time destroys its link with the drivers, and with it
  the level a wandering series was at: the control is then dominated by the series that wander most
  (the two random walks here). For data with trends, think about what the reference should be before
  trusting a "no gain" there.
* **Drivers known when the forecast is made.** Here the drivers of week t are final in week t.
  Published indicators arrive late and are revised; hand the candidate what was known at the origin,
  not what the database says today.
