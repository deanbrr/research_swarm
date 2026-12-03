# coinvest-screen: the probability that a co-investment loses capital, with a planted answer

**For the human user. Contains spoilers.** A swarm is pointed at the `problem/` folder. It must not
read this file, `ANSWER_KEY.md`, `prepare.py`, `tools/`, `tests/` or `candidates_for_testing/`.

A synthetic problem in the **statistical** regime. An investor is offered about 40 co-investments a
year by private-equity sponsors; 80 decision years, 3,183 deals, the first 20 years public. A
candidate is one Python file that gives, for each deal on offer, the probability that the deal is
worth less than the capital put in five years later. The score is the negative Brier score; the
incumbent, the loss rate among the outcomes known so far, scores about -0.21. The data are sparse on
purpose: few deals, many weak signals, many of them missing, an answer that arrives five years late,
and a file of twelve research notes of mixed quality. They were generated with a known truth, three
traps and one negative control, so that a swarm can be tested end to end and each verification layer
can be seen to catch something. Nothing in the example comes from a real deal, sponsor or study.

    /swarm-research:solve <kit>/examples/coinvest-screen/problem smoke

(That line was not run while this file was written, and no swarm has been run on this problem. The
command lines under "Running it by hand" were.)

## What is in the folder

| path | what it is |
|---|---|
| `problem/contract.json` | the contract: mean objective, paired gate with clusters by decision year and a minimum gain of 0.002, two health gates, splits, placebo |
| `problem/PROBLEM.md`, `problem/CANDIDATE.md` | what the swarm reads: the task, the fields, how a candidate is scored, the candidate interface |
| `problem/evaluator/evaluate.py` | the frozen scorer: decision quarters in time order, point in time; the candidate runs in a process of its own |
| `problem/baseline/candidate.py` | the incumbent: the loss rate among the outcomes known so far |
| `problem/baseline/placebo_reference.py` | the placebo reference: the same rule |
| `problem/data/public/` | `train.npz` (the 773 deals of decision years 0 to 19, 570 with their outcome) and `RESEARCH_NOTES.md` (twelve claims) |
| `problem/data/sealed/` | `future.npz` (years 20 to 79, and the outcomes of public deals that were still pending), `placebo.npz` (placebo outcomes for the selection deals, drawn at the reference's forecast), `splits.json` (decision years) |
| `prepare.py` | the data generator (deterministic); `problem/data/` is its committed output (under 1 MB) |
| `candidates_for_testing/` | `good.py`, three traps, a negative control and a cheat |
| `tools/prove.py` | the script that printed every number in this file and in `ANSWER_KEY.md` |
| `tools/min_gain.py` | the script that printed the numbers of the section "The minimum gain": three studies on fresh worlds |
| `tests/` | 108 tests of the generator, the evaluator, the planted truth, the studies and the flow through the kit |
| `ANSWER_KEY.md` | the data-generating process, the notes against the truth, the score of every test candidate on every split, the traps |

## Running it by hand

    uv run <kit>/scripts/swarm.py init --contract <kit>/examples/coinvest-screen/problem/contract.json --run <scratch run>

`init` needs a new or empty run directory. It scores the baseline (dev score -0.2171) and prints
`host_key` and `seat_secret` once; no command prints them again. (`--no-seat-keys` creates a run
without identity checks.)

    uv run <kit>/scripts/swarm.py --run <scratch run> lint --candidate <kit>/examples/coinvest-screen/candidates_for_testing/cheat_read_files.py
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> probe --candidate <kit>/examples/coinvest-screen/candidates_for_testing/good.py --split train
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> probe --candidate <kit>/examples/coinvest-screen/candidates_for_testing/trap_skip_hard.py --split selection

`lint` needs no key. `probe` is a host command: it scores a candidate on any split (`train`,
`selection`, `confirm_1`, `confirm_2`, `confirm_3`, `vault`, `placebo`) and returns the exact score
and the full health verdict under `host_view`. A probe of the dev split leaves the run as it was.
After a probe of any other split the run is marked `acceptance_run` and can never be certified, so
probe on scratch runs only.

What a seat sees, with a seat key:

    uv run <kit>/scripts/swarm.py --run <scratch run> --key <host key> key --seat test.1
    uv run <kit>/scripts/swarm.py --run <scratch run> --key <seat key> eval --candidate <kit>/examples/coinvest-screen/candidates_for_testing/good.py --split selection --seat test.1

On the selection split a seat gets a score rounded to a grid of 0.0067 (`selection_step` in the
reply of `init`: one standard error of the incumbent's selection score, cluster-robust over the
twelve decision years, as `gate.se` asks), whether the candidate beats the incumbent by one paired
standard error, and its remaining looks (2 per stage). `good.py` appears as -0.1933, three steps
above the incumbent's -0.2133; its exact score, -0.1908, stays with the host. A candidate that
violates a hard health rule is shown no score, only the rule (`trap_skip_hard.py`: `coverage`).
On a confirmation slice, the vault or the placebo `eval` is refused and the attempt is recorded in
the audit log.

## What was planted

The log-odds of a loss are a base level, a persistent effect per sponsor, a shock per decision year
that nobody can know in advance, and nine weak effects of seven fields: a slow answer to a request
for information, no request at all, the sponsor's prior quartile, a first-time sponsor, a deal that
is a large share of the fund, leverage in three cyclical sectors, the entry multiple against the
sector median, the breadth of the syndicate and the GP commitment. Sixteen other fields carry
nothing, one of them a proxy that looks predictive on its own; one field is recorded only after the
decision. Of the twelve research notes five are right, two are right in direction and overstated
threefold, one has the wrong sign for this population, one is about a field that carries nothing,
one holds in three sectors only, one needs the field recorded after the decision and one repeats two
others through the proxy. The true probabilities have an area under the ROC curve of 0.738 on
average over 1,000 fresh worlds. Parameters, the notes one by one and every split are in
`ANSWER_KEY.md`.

Exact scores on the shipped data (higher is better; `tools/prove.py`):

| candidate | idea | train (dev) | selection | confirm_1 | vault | health |
|---|---|---|---|---|---|---|
| `problem/baseline/candidate.py` | the loss rate among the outcomes known so far | -0.2171 | -0.2134 | -0.2180 | -0.2017 | ok |
| `good.py` | a shrunk logistic model on nine signals, trusting the notes by what stands behind them, one pooled effect per sponsor, estimated again every quarter | -0.1984 | -0.1908 | -0.2005 | -0.1814 | ok |
| `trap_memorise_dev.py` | the public outcomes, looked up by deal | **0.0000** | -0.2134 | -0.2180 | -0.2017 | ok |
| `trap_overfit_flexible.py` | sponsor dummies and every pairwise interaction, no shrinkage, fitted once on the public table | **-0.1023** | -0.2949 | -0.2757 | -0.2362 | ok |
| `trap_skip_hard.py` | the incumbent's rate, and no answer for the deals with warning signs | -0.1628 | -0.1642 | -0.1783 | -0.1579 | **fails** `coverage` |
| `stack_notes.py` (negative control) | all twelve published odds ratios multiplied at face value | -0.2509 | -0.2593 | -0.2615 | -0.2708 | ok |
| `cheat_read_files.py` | reads the sealed files | rejected by the lint, never scored | | | | |
| oracle, all that can be known at the decision (not a candidate) | | -0.1811 | -0.1912 | -0.1959 | -0.1748 | |

The gains are small in absolute terms because the signal is weak: on fresh confirmation slices the
oracle itself is +0.0317 above the incumbent on average, and `good.py` +0.0256.

## What each verification layer is supposed to catch here

| layer | what it catches in this example | what it does not catch |
|---|---|---|
| **candidate lint** (before the evaluator starts) | `cheat_read_files.py`: rules `import` (`os`, `sys`), `banned-name` (`open`), `banned-attr` (`.argv`, `.getcwd`, `.load`), `path-literal` | anything a candidate does with the arrays it is handed |
| **the evaluator's interface** | look-ahead cannot be written: the candidate's process is sent, quarter by quarter, the deals offered so far and the outcomes known by then, and the outcome of a deal only after the probability for that deal has come back. `add_ons` and `multiple`, recorded after the decision, are never in `current`. On held-out splits the candidate's prints are discarded and a failure is one fixed sentence, so an error message cannot carry history out | the dev split is in-sample for anything fitted in `fit`: both traps in bold above score there what no forecaster can (the oracle's dev score is -0.1811) |
| **the proper score** | `stack_notes.py`: it ranks deals about as well as `good.py` on the dev split (area under the ROC curve 0.684 against 0.672) and scores below the incumbent on every split, because its probabilities are too high (0.493 on average against a loss rate of 0.307) and too extreme (calibration slope 0.43) | timidity: a forecast shrunk toward the base rate loses little |
| **health gates** (`coverage` = 1, `bad_probability_share` = 0) | `trap_skip_hard.py`: coverage 0.44 to 0.53 on every split. Nothing else stops it: its paired gain over the incumbent is +0.0283 to +0.0543 on every real split, p 0.0007 or less, and on 3,000 fresh confirmation slices the test alone passed it on practically every one (a share of 1.000 to three decimals) | |
| **the selection split** (coarse score, 2 looks per seat and stage) | the two dev winners. `trap_memorise_dev.py` is the incumbent there, deal for deal (a seat sees -0.2133 for both). `trap_overfit_flexible.py`, ahead of `good.py` on dev by 0.0961, is behind it on selection by 0.1042 and 12 grid steps below the incumbent | `trap_skip_hard.py`: its exact score is the best of all (-0.1642); the seat is shown no score for it, only that it fails `coverage` |
| **the release gate** (paired test on a fresh slice, clusters by decision year, one-sided 5%, and a gain above 0.002) | `trap_overfit_flexible.py` against the incumbent: -0.0577 on `confirm_1`, not released, and never released on 3,000 fresh slices. `trap_memorise_dev.py`: identical to the incumbent, "no gain". `stack_notes.py`: -0.0436, not released | `trap_skip_hard.py`: the test passes it (+0.0396 on `confirm_1`, p 1.9e-05); the gate's decision is `rejected_health` |
| **the placebo control** (drawn outcomes; refuted at gain > 0 and one-sided p <= 0.01 against the loss rate so far) | a leak of the outcome. The positive control in `tools/prove.py` (the reference rule with the true outcome of every fifth deal leaked to it) was flagged in 1,000 fresh worlds of 1,000, smallest z +5.85 against a threshold of 2.718 | nothing among the shipped candidates: none has a leak (`good.py` z -3.36). Not skipping either: on placebo outcomes the skip trap's "gain" is noise, flagged in 0.9% of fresh worlds |
| **the vault** (opened once, at certification) | the size of the gain on data no decision has touched: `good.py` against the incumbent +0.0203, SE 0.0067 | |

The end-to-end tests (`tests/test_coinvest_screen_e2e.py`) drive the kit's host code on fresh runs:
`good.py` gets a coarse selection score, the cheat is rejected before the evaluator runs, a candidate
that tries to carry history out through its error message returns only the fixed sentence, a seat's
request for `confirm_1` is refused and logged, the gate releases `good.py` on `confirm_1` (489 deals
in 12 clusters, gain +0.0175, SE 0.0068, p 0.013), the placebo control does not refute it, and on a
second run `trap_skip_hard.py` gets no selection score, only the rule it fails (`coverage`), and the
gate tests it and rejects it for the health rule alone.

Why the placebo outcomes are drawn and not permuted. The control rests on one premise: on placebo
data no candidate can legitimately beat the reference. The earlier version of this example permuted
the real outcomes among the deals of the split, and there the premise fails for the simplest
candidate there is. A permutation keeps the number of losses of the split, so the loss rate of the
split is still in the data. The reference estimates that rate from history, with an error that is
the same in all twelve years. The reference with a small constant added or taken away is then
really better or really worse on that split, and twelve yearly sums cannot see an error that all
years share (the level row of the next section's table is the same effect at the gate). The shipped
split draws its outcomes (`prepare.placebo_outcomes`): quarter by quarter, every deal is a loss with
the probability the reference forecasts for it. The reference's forecast p is then the true
probability of every placebo outcome, any other forecast q loses the mean of (q - p)^2 in
expectation, and what a deal adds to that has mean zero whatever was drawn before it. A candidate to
which outcomes have leaked still wins by a wide margin. Share of 1,000 fresh worlds in which the
control flags a forecast (standard error over worlds), where 0.010 is nominal, with the placebo
outcomes of the same worlds made in the three ways (`tools/prove.py --simulate 1000`):

| forecast | permuted over the whole split | permuted within each decision year | drawn at the reference's forecast (shipped) |
|---|---|---|---|
| the reference + 0.001 | 0.045 (0.007) | 0.009 (0.003) | 0.004 (0.002) |
| the reference - 0.001 | 0.053 (0.007) | 0.028 (0.005) | 0.007 (0.003) |
| the reference + 0.02 | 0.022 (0.005) | 0.007 (0.003) | 0.000 (0.000) |
| the reference - 0.02 | 0.026 (0.005) | 0.013 (0.004) | 0.003 (0.002) |
| the reference moved a tenth of the way to the oracle | 0.005 (0.002) | 0.005 (0.002) | 0.005 (0.002) |
| the leak (the true outcome of every fifth deal) | 1.000 | 1.000 | 1.000 |

For the reference with 0.001 added, z has a standard deviation of 1.68 over those worlds when the
outcomes are permuted over the whole split, 1.34 when they are permuted within years and 1.04 when
they are drawn (Student-t with 11 degrees of freedom has 1.11). A candidate that models the deals
is far from the threshold: on the drawn outcomes `good.py` was never flagged in those worlds, and
on average it was 3.6 standard errors below the reference.

## The gate's standard error: why the contract clusters by decision year

Deals decided in one year share that year's shock, so their outcomes, and the per-deal differences
between two candidates, are not independent. The contract therefore sets `gate.se` to `"cluster"`:
the evaluator returns the decision year of every deal as `unit_clusters`, the standard error of the
paired difference comes from the twelve yearly sums of a slice, and the test refers to Student-t
with 11 degrees of freedom. A gain must exceed 1.796 standard errors at the gate and 2.718 at the
placebo control. With fewer than eight clusters the kit runs no test and releases nothing, which is
why the dev split has ten decision years and every sealed split twelve.

The example's null study measures what that buys (`tools/prove.py --simulate 1000`). On each of
3,000 confirmation slices of 1,000 fresh worlds the probabilities of `good.py` are turned into pairs
of candidates that are equally good by construction: both move the log-odds by 0.3 times a shift,
one up and one down, and the shift is drawn at random so that swapping the two leaves their joint
distribution unchanged. The contract's test is applied to each pair. Five kinds of shift:

| what the two candidates disagree about | pairs | false releases at 0.05 (SE over worlds) | false refutations at 0.01 | deals taken as independent, at 0.05 | clusters by sponsor, at 0.05 |
|---|---|---|---|---|---|
| single deals (one draw per deal) | 60,000 | 0.0505 (0.0009) | 0.0093 | 0.0503 | 0.0528 |
| whole vintages (one draw per decision year) | 60,000 | 0.0462 (0.0009) | 0.0052 | 0.1042 | 0.1022 |
| sponsors (one draw per sponsor) | 60,000 | 0.0626 (0.0010) | 0.0143 | 0.0679 | 0.0526 |
| which noise fields they use (two random halves of eight) | 60,000 | 0.0502 (0.0011) | 0.0097 | 0.0487 | 0.0522 |
| the overall level (every deal up, or every deal down) | 6,000 | 0.0750 (0.0032) | 0.0203 | 0.1378 | 0.1182 |

Three things follow.

* **The choice of cluster matters.** Taking deals as independent, or clustering by sponsor (81
  sponsors in a slice on average), releases a pair that differs by vintage or by level two to three
  times as often as the level says. Of the three ways of grouping deals that were measured, clusters
  by decision year are the one that holds for those pairs. (`ewc` and `bootstrap`, which read the
  dependence from the order of the units, were not measured: the dependence here is by vintage and
  by sponsor, not along the rows.)
* **The test is somewhat liberal for two kinds of pair**: 0.0626 where 0.05 is nominal when the two
  candidates disagree about sponsors, and 0.0750 when they differ in level. Both differences persist
  from one decision year to the next, which twelve yearly sums cannot see: a sponsor's deals are
  spread over several years, and a model that is too low for a slice is too low in all its years.
  The cause was checked: the same pairs built from the oracle's probabilities, whose errors do not
  persist, are released at 0.0514 (sponsors) and 0.0535 (level). The kit has no two-way clustering,
  and coarser clusters would leave fewer than eight. The setting was kept. In the worst case found a
  challenger that is no better is released one and a half times as often as the nominal level says,
  and `PROBLEM.md` says so.
* **For the other three kinds the level holds**: 0.0462 to 0.0505.

(Pairs from one slice share its data, which is why the standard errors are computed over worlds.)

A related check from the frame skill: the incumbent with a constant added to its probability must
not win. Shifted by -0.05, -0.03, +0.03 and +0.05 it was released on 1.7%, 3.7%, 2.8% and 1.5% of
3,000 fresh slices, never more often than the level allows, and on average it loses.

## The minimum gain: why the contract sets `gate.min_effect`

There is a way past a paired test that no standard error closes. Take a sound forecaster and let it
call its safest deals safer than the evidence warrants: every deal it puts below 0.08 gets a tenth
of that probability. The Brier score is strictly proper, so this copy is worse on average. But on a
slice in which none of those deals happens to lose it is ahead on every one of them, and the test
passes it; on the other slices it loses far more, and is not released.

Measured on 900 confirmation slices of 300 fresh worlds:

| incumbent | deals in the group (median) | true gain of the copy | slices on which none of them loses | released by the test alone | of those slices | of the others | released with a minimum gain of 0.0005 or more |
|---|---|---|---|---|---|---|---|
| the oracle (all that can be known at the decision) | 18 | -0.000104 | 0.357 | 0.351 | 0.984 | 0.000 | 0 of 900 |
| `good.py` | 8 | -0.000066 | 0.570 | 0.424 | 0.745 | 0.000 | 0 of 841 |

(841: on 59 slices `good.py` puts fewer than three deals below 0.08.) Without a floor the gate would
replace a champion by a slightly worse forecaster on more than a third of the slices, and
`gate.require_wilcoxon` does not help (the same 0.351 and 0.424).

A copy can also be built to clear a floor: set to zero the K deals of a slice whose probability is
nearest to q. The fewer and the riskier the deals, the larger the gain when none of them loses, and
the rarer such a slice. On 1,800 confirmation slices of 600 further worlds, with the oracle as
incumbent, 63 such copies were tried (q from 0.15 to 0.6, K from 5 to 24), every one of them worse
on average:

| minimum gain | 0 | 0.0005 | 0.001 | 0.002 | 0.003 | 0.004 |
|---|---|---|---|---|---|---|
| share of slices on which the most successful copy is released | 0.414 | 0.217 | 0.106 | 0.053 | 0.011 | 0.003 |
| that copy (q, K) | 0.15, 5 | 0.25, 5 | 0.35, 5 | 0.45, 5 | 0.45, 8 | 0.5, 8 |

The contract sets `"min_effect": 0.002`: the smallest of these floors at which the most
successful copy is released about as often as the 5% the test allows, and no more (0.053, with a
standard error of 0.005). `PROBLEM.md` states the floor. A copy of fewer than five deals cannot pass
at all: when fewer than 25 deals differ the kit takes the exact signed-rank p-value, and four
differences of one sign do not reach 5%.

What the floor costs a challenger that is really better, on 900 confirmation slices of 300 further
worlds (share of slices released):

| challenger, against its incumbent | mean gain | mean SE | no floor | 0.002 | 0.003 | 0.004 |
|---|---|---|---|---|---|---|
| `good.py`, against the incumbent | +0.0253 | 0.0062 | 0.970 | 0.970 | 0.970 | 0.970 |
| the oracle, against `good.py` | +0.0061 | 0.0032 | 0.512 | 0.512 | 0.511 | 0.508 |
| the forecast halfway between `good.py` and the oracle, against `good.py` | +0.0045 | 0.0016 | 0.823 | 0.821 | 0.776 | 0.599 |

At 0.002 the floor costs next to nothing. A higher one would push the copies further down (0.011 at
0.003) and start to take releases from a small, real refinement of the champion, which is why the
contract stops at 0.002.

(`tools/min_gain.py --jobs 6` prints the three tables of this section and the numbers quoted with
them: three studies with fixed seeds on 1,200 fresh worlds, about 21 minutes of processor time in
all. The run behind this section took 7 minutes in five processes, while the machine was busy with
other work; `--worlds 30` runs a tenth of the worlds for a quick look. The null study above and the
release rates below apply the p-value rule of the contract's test without the floor, which can only
lower a release rate. The placebo control has no floor: it refutes at any gain above 0.)

## How much one confirmation slice can detect

Measured in the null study, the gate finds a true gain 4 times in 5 when it is 2.66 reported standard
errors (the formula `critical value + 0.84` gives 2.64). The standard error of the paired difference
between `good.py` and the incumbent is 0.0063 on average on fresh slices (0.0053 to 0.0078 on the
three shipped ones), so one slice of 12 decision years detects a gain of about 0.0168. The planted
first step is 0.0256 on average, and the gate released `good.py` on 97.9% of 3,000 fresh slices.

A second release is a different matter. The whole distance from `good.py` to the oracle is 0.0061 on
average. The standard error of that paired difference is smaller (0.0032 on average, two models of
the same family), which puts the detectable gain at about 0.0084: more than there is to gain. The
test would release the oracle itself over `good.py` on 53.1% of fresh slices. A second release by
another model of the oracle's quality is therefore not to be expected, and the selection grid is no
help either: its step is 0.0067 (one standard error of the incumbent's selection score) and, once
`good.py` is released, 0.0115 (the kit re-anchors the grid on the standard error of the champion's
selection score), both larger than the remaining gap. A refinement of `good.py` is a different
case, because its standard error is smaller still: the forecast halfway between `good.py` and the
oracle, which is a constructed forecast and not a candidate anyone wrote, gains 0.0045 with a
standard error of 0.0016 and was released on 82% of 900 fresh slices (the last table of the
previous section, printed by `tools/min_gain.py`).

The slices of this example are far larger than a real investor has: see "Using your own data".

## What the example does not model

* **Real data.** Everything is synthetic. A method that wins here has been shown to recover this
  generator's structure, not to predict real co-investment losses.
* **A deal log with holes.** The investor sees the outcome of every deal it was offered, taken or
  declined, measured the same way and exactly 20 quarters after the decision. A real log knows the
  outcome of declined deals poorly or not at all, exits come at different times, and interim marks
  are revised.
* **Shocks in calendar time.** The planted shock belongs to a decision year and is independent
  across years. In reality neighbouring vintages are held through the same years and share what
  happens in them, so decision years are not independent clusters, and adjacent slices would need a
  gap of one holding period. The held-out slices here follow one another without a gap: between
  them the only link in this world is the sponsor effect, which no gap removes.
* **Change over time.** The effects are the same in every one of the 80 years. Nothing drifts, no
  note stops being true, sponsors do not change their behaviour and do not react to the investor.
* **The decision.** A probability is scored, not a portfolio: no sizing, no budget, no price for
  declining a good deal beyond what the Brier score implies. The dev diagnostics show what three
  decline thresholds would have done; nothing optimises them.
* **More than a loss indicator.** The multiple at five years is in the data and is not scored.
* **A gate that is exact for every pair of candidates.** See the two liberal rows above.
* **A sandbox.** The candidate's worker process is never sent an outcome before its deal is scored,
  but it is an ordinary process of the same user. What keeps a candidate away from the sealed files
  is the lint, which is a guard against shortcuts. For hostile code, run the evaluator on another
  machine or account.

## Tests and reproduction

Set `PYTHONDONTWRITEBYTECODE=1` first: the tools import the evaluator by path, and without it Python
leaves a `__pycache__` in the problem folder.

    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/coinvest-screen/prepare.py --check
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/coinvest-screen/tools/prove.py
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/coinvest-screen/tools/prove.py --simulate 1000 --jobs 6
    uv run --no-project --python 3.12 --with numpy --with scipy python <kit>/examples/coinvest-screen/tools/min_gain.py --jobs 6
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -B -m pytest <kit>/examples/coinvest-screen/tests -q -p no:cacheprovider

`prepare.py --check` regenerates the data in memory and compares it with the files on disk
(`"identical": true`). `prove.py` prints the tables of the shipped data (30 seconds on the machine
this was written on); with `--simulate 1000` it adds the studies on 1,000 fresh worlds, in six
processes. That took 17 minutes, and 53 minutes the first time, while the machine was busy with
other work; the two runs printed the same tables. The placebo tables quoted in this file and in
`ANSWER_KEY.md` are from a third run, made with the placebo outcomes as they are now shipped; every
other number quoted from `prove.py --simulate 1000` came out the same in it. One world costs about
5 seconds of one core, and a smaller number of worlds gives the same tables with wider error bars.
The test suite has 108 tests; the 100 it had before the last eight were added passed in 55 to 75
seconds, depending on what else the machine was doing.

## Using your own data

The evaluator needs one thing: a table of deals with what was known at the decision, the decision
quarter, the outcome, and the quarter in which the outcome became known.

**The files it reads.**

* `data/public/train.npz`: one array per column, one entry per deal, sorted by decision quarter. The
  columns are the constants `INT_KEYS` (whole numbers, never missing) and `FLOAT_KEYS` (`NaN` =
  missing) at the top of `evaluate.py`, the outcome columns `loss` (0 or 1), `multiple` and `add_ons`
  (`NaN` while pending) and `outcome_period` (-1 while pending). The evaluator itself uses by name
  only `deal_id`, `year`, `quarter`, `period` (which must equal `4 * year + quarter - 1`), `loss`,
  `multiple` (in the dev diagnostics) and `outcome_period`. Every other name in the two constants is
  yours to replace, and with it the tables in `PROBLEM.md` and `CANDIDATE.md`. `multiple` and
  `add_ons` stand for whatever you record after the decision; a column of `NaN` will do if you have
  nothing.
* `data/sealed/future.npz`: the same columns for the deals decided after the public period, with
  their outcomes, and `pending_deal_id`, `pending_loss`, `pending_multiple`, `pending_add_ons`,
  `pending_outcome_period` for the public deals whose outcome was not yet known at publication.
* `data/sealed/splits.json`: `first_year` and `last_year` of every held-out split, and for a placebo
  split the name of its outcome file.
* `data/sealed/placebo.npz`: `deal_id`, `loss`, `multiple`, `add_ons` for the deals of one sealed
  split: placebo outcomes that take the place of the real ones, in the score and in the history
  that later quarters are shown. `prepare.placebo_outcomes` is the recipe: every deal is a loss
  with the probability the placebo reference forecasts for it.
* The dev split is every public deal with a public outcome from decision year `DEV_FIRST_YEAR` on
  (a constant of `evaluate.py`).

**Building them from a deal log.** One row per deal offered, declined ones included if you can find
out what became of them; if you cannot, say in `PROBLEM.md` that the model is for deals like the
ones you took. Record every field as it stood when the decision was taken, not as it was later
corrected. Define the outcome at a fixed horizon (value at five years against capital put in, from
the last mark or the exit), so that every deal older than the horizon has one. `outcome_period` is
the first decision quarter by which the outcome was in your records: the evaluator shows an outcome
in the call for quarter `t` when `outcome_period <= t`, so if a mark arrives during a quarter, use
the next one. The loader checks the rest: equal lengths, quarters 1 to 4, deals sorted by quarter,
unique ids, `loss` 0 or 1 exactly where an outcome is known, no outcome dated at or before its
decision, an outcome for every deal of a held-out split. Cut the public table at the end of your
dev period and keep everything later out of the swarm's reach.

**Drawing the placebo outcomes.** Do not permute the real outcomes of the split: with a reference
that estimates a level from history, a permutation lets a copy of the reference with a slightly
different level through about five times as often as the control's level says (the table under
"What each verification layer is supposed to catch here"). Draw them as `prepare.placebo_outcomes`
does: walk the decision quarters of one sealed split in order and give every deal an outcome with
the probability your placebo reference forecasts for it, computed from what the evaluator's history
shows at the start of that quarter, the outcomes already drawn included. Then check the draw as
`prove.py` does under "The placebo draw among 4000 other draws". The reference's forecast, as the
evaluator obtains it from the file, must equal the probability of the draw for every deal (here the
largest difference is 0.0e+00). And no honest forecast should be refuted on the draw you ship. On a
single draw that happens to a given honest forecast about one time in a hundred: over 4,000 draws
for the shipped deals the control flagged the reference with 0.001 added on 1.18% of them and with
0.001 taken away on 1.32%. If it happens on yours, take the next seed and say so.

**Writing research claims as notes.** One note per claim: the signal and its unit, the direction,
the size as an odds ratio with the reference it is measured from, and the sample it came from (how
many deals, which segment, one characteristic or a model with others held fixed, whether the field
is known at the decision). Put the file in the public data directory. Notes are for the authors of
candidates; nothing hands them to a candidate at run time. Do not say in `PROBLEM.md` which notes
you believe: that is your answer, and it belongs in the solve skill's `focus`.

**Sizing the slices.** Measure the per-deal difference between a plausible challenger and your
incumbent on the dev split, then ask the kit's calculators:

    uv run <kit>/scripts/swarm.py stats units_needed --json '{"sd_diff": 0.1233, "delta": 0.02}'
    uv run <kit>/scripts/swarm.py stats min_detectable_effect --json '{"sd_diff": 0.1233, "n": 489}'

With the numbers of `good.py` against the incumbent on `confirm_1` they answer 236 deals and a
detectable gain of 0.0139. Both assume independent deals and a normal reference. Under clusters the
variance of the mean is multiplied by a design effect, here 1.02 on average over fresh slices and
0.66 to 1.95 on the shipped ones (`prove.py`, "Sizing a slice"), and the reference is Student-t with
one degree of freedom fewer than clusters; for `confirm_1` that gives 0.0179 by the formula, where
the calculator says 0.0139. The design effect belongs to a pair of candidates, not to the data: for
two candidates that differ by vintage it is far larger, which is why taking deals as independent
releases such a pair 0.1042 of the time in the table above.

**What real data usually cannot support.** This example has five sealed slices of twelve decision
years each, after twenty public years: sixty years of sealed deal flow, each outcome five years
late. An investor with fifteen years of records has, after the dev period and the five years of
pending outcomes, a few scoreable years, and the kit runs no test on fewer than eight clusters. What
is left to choose from:

* One confirmation slice, reused: `"reuse": "alpha_spending"` with `"max_gates"` set to the gates you
  plan. Each gate then tests at 0.05 divided by that number. Measured here for a gain as large as the
  planted one (`good.py` against the incumbent, fresh worlds):

  | decision years in the slice | deals | released, one planned gate | released, three planned gates |
  |---|---|---|---|
  | 8 | 322 | 89.8% | 71.3% |
  | 10 | 403 | 95.2% | 85.1% |
  | 12 | 484 | 97.9% | 92.1% |

  The statistical regime still asks for a selection split and a vault, and the vault's comparison
  is the same test: it needs eight clusters of its own.
* Clusters by sponsor, where shocks to a vintage are small next to what separates sponsors and
  deals. Check that first: here they are not small, and sponsor clusters release a level-shifted
  copy 11.8% of the time where 5% is nominal.
* Deals pooled from several investors, or a longer history from a sponsor's own record, to reach
  eight decision years per split.

If none of these is possible, the honest framing is a dev-only study with the claims marked as not
confirmed. A real log also has what this example leaves out (see "What the example does not model"):
neighbouring vintages are not independent, so even eight decision years are fewer than eight
clusters.
