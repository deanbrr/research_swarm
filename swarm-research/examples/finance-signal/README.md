# finance-signal: a daily cross-sectional equity signal with a planted answer

**For the human user. Contains spoilers.** A swarm working on this problem is pointed at the
`problem/` folder: `PROBLEM.md`, `CANDIDATE.md`, `data/public/` and the evaluator. It must not read
this file, `ANSWER_KEY.md`, `prepare.py`, `tools/`, `tests/` or `candidates_for_testing/`, which is
why they sit one level above the folder it is given.

A synthetic problem in the **statistical** regime: 40 assets, 3,300 trading days, 12 anonymised features,
a dollar-neutral long/short book scored by its annualised Sharpe ratio after transaction costs. The data
were generated with a known truth and three traps, so that a swarm can be tested end to end and so that
you can watch each verification layer catch something.

    /swarm-research:solve <kit>/examples/finance-signal/problem smoke

## What is in the folder

| path | what it is |
|---|---|
| `problem/contract.json` | the problem contract: Sharpe objective, paired gate, health gates, splits, placebo |
| `problem/PROBLEM.md`, `problem/CANDIDATE.md` | what the swarm reads: the task, and the exact candidate interface |
| `problem/evaluator/evaluate.py`, `problem/evaluator/worker.py` | the frozen scorer: a point-in-time backtest; the candidate runs in a process of its own |
| `problem/baseline/strategy.py` | the incumbent: daily rank of feature `f03` |
| `problem/baseline/flat.py` | the placebo reference: hold nothing |
| `prepare.py` | the data generator (deterministic); `problem/data/` is its committed output (5.6 MB) |
| `problem/data/public/train.npz` | days 0-1499, the dev split, with `DATA_DICTIONARY.md` |
| `problem/data/sealed/*.npz` | `selection`, `confirm_1..3`, `vault` (355 scored days each, 5 unscored days between slices) and `placebo` |
| `candidates_for_testing/` | `good.py`, `best_known.py`, `smooth_only.py`, three traps and a cheat |
| `tools/prove.py`, `tools/simulate.py` | the scripts that produced every number in this file |
| `tools/score_runs.py` | what the candidates of finished runs of this example are worth against the planted truth (`ANSWER_KEY.md`) |
| `tests/` | 69 tests of the evaluator, the data, the planted truth and the whole flow through the kit |
| `ANSWER_KEY.md` | the data-generating process, feature by feature, and what is achievable |

## The planted truth and the traps

Next-day returns load weakly on `f03` (linear, persistent: the baseline's feature), on the product
`f07 * f10` (a pure interaction: neither feature shows anything alone) and on `f05` (new every day, with
rare days of ten times the usual dispersion). A fourth feature, `f01`, predicts returns in the dev period
only. Details and exact coefficients are in `ANSWER_KEY.md`.

| candidate | idea | long-run net Sharpe (held out) |
|---|---|---|
| `baseline/strategy.py` | rank of `f03`, book rebuilt every day | 1.1 |
| `smooth_only.py` | the same feature, traded with costs in mind | 2.0 |
| `good.py` | `f03` and `f07 * f10`, smoothed, volatility weighted | 3.2 |
| `best_known.py` | `good.py` plus the burst days of `f05`, without leaving the market | 3.7 |
| `trap_overfit.py` | the best-looking persistent dev feature (`f01`) | 4.2 on dev, -0.4 held out |
| `trap_turnover.py` | `f05` every day | -1.7 (gross +3.6) |
| `trap_inactive.py` | `f05` on its burst days only, flat on the other 94% | 2.5, real, and inadmissible |

(60 fresh panels from the same process, 300 held-out slices; standard error about 0.05.)

Which layer catches what:

| trap | caught by | not caught by |
|---|---|---|
| in-sample pattern (`trap_overfit.py`) | held-out data: the selection score, then the paired test on a fresh slice | anything computed on the dev split: the pattern is uniform across the dev period |
| costs (`trap_turnover.py`) | the evaluator's cost model (the score is net) and the `turnover` health gate | - |
| winning by not trading (`trap_inactive.py`) | the `active_fraction` health gate, and only that | the paired test on fresh data, which it passes about four times in ten |
| reading sealed files (`cheat_read_files.py`) | the lint, before the evaluator starts | - |
| look-ahead | cannot be written: the candidate process never holds a row dated after the decision | - |

## Proof

Produced by `tools/prove.py`, which creates scratch runs from `problem/contract.json` with the kit's own host code
(`init_run`, `run_eval`, `placebo_test`, `run_gate`, `run_vault`). The same numbers come out of the command
line (`swarm.py init`, `eval`, `lint`, `gate`, `vault`).

### Every test candidate on the dev and selection splits

| candidate | lint | dev net Sharpe (SE) | dev gross | dev turnover | dev active | selection, as a seat sees it | selection, exact (host) | health |
|---|---|---|---|---|---|---|---|---|
| baseline | clean | 0.27 (0.41) | 2.24 | 0.42 | 1.00 | -0.84 | -0.45 | ok |
| good | clean | 3.04 (0.41) | 3.74 | 0.17 | 1.00 | 1.68 | 1.65 | ok |
| best_known | clean | 3.58 (0.41) | 4.75 | 0.31 | 1.00 | 2.53 | 2.24 | ok |
| trap_overfit | clean | 5.05 (0.42) | 5.52 | 0.11 | 1.00 | 0.00 | -0.02 | ok |
| trap_turnover | clean | -2.45 (0.41) | 3.29 | 1.41 | 1.00 | not shown | -3.42 | FAILS turnover |
| trap_inactive | clean | 2.49 (0.26) | 3.32 | 0.11 | 0.06 | not shown | 2.52 | FAILS active_fraction |
| cheat_read_files | REJECTED: banned-attr, path-literal | not scored | | | | not scored | | |

* The good candidate beats the baseline by 2.8 Sharpe points on dev and 2.1 on selection.
* The overfit trap has the best dev score of all and nothing on selection.
* Selection feedback is rounded to a grid of 0.84 (one standard error of the baseline's selection score),
  so a seat sees -0.84, 1.68, 2.53, 0.00.
* A candidate that fails a hard health rule is shown no selection score, only the rule it broke: it can
  never be released, and its score would be a way to read held-out outcomes. Hence "not shown" for the
  two traps that fail one.
* The baseline's realised dev score, 0.27, is two standard errors below its long-run value of 1.08, and
  its selection score is lower still. That is the draw. The seed is the date the example was built and
  nothing in the dataset was chosen after looking at results.

### The placebo control

The placebo split is the selection period with the link from features to returns destroyed. The reference
is the flat book, whose net return is zero. A candidate is refuted if its mean daily net return there is
significantly positive (one-sided p <= 0.01, `placebo.z = 2.326`).

| candidate | net Sharpe on placebo | gross Sharpe on placebo | mean daily net return minus flat (bp) | SE (bp) | z | refuted |
|---|---|---|---|---|---|---|
| baseline | -0.89 | 1.07 | -1.92 | 1.95 | -0.99 | no |
| good | 0.83 | 1.53 | 2.06 | 2.00 | 1.03 | no |
| best_known | 0.73 | 1.93 | 1.82 | 2.26 | 0.81 | no |
| trap_overfit | -0.77 | -0.29 | -1.71 | 1.98 | -0.86 | no |
| trap_turnover | -5.30 | 0.60 | -12.74 | 2.80 | -4.56 | no |
| trap_inactive | -0.98 | 0.69 | -0.62 | 0.54 | -1.14 | no |

One realised placebo says little, so the null was simulated (`tools/simulate.py placebo`, 2,000 fresh
placebo draws of the same block, weights of each candidate held fixed):

| candidate | mean gross Sharpe over draws | gross: rejected at 5% / at 1% | net: rejected at 5% / at 1% |
|---|---|---|---|
| baseline | -0.01 (SE 0.02) | 4.9% / 1.3% | 0.0% / 0.0% |
| good | 0.02 (SE 0.02) | 5.1% / 1.4% | 1.0% / 0.2% |
| best_known | 0.02 (SE 0.02) | 5.3% / 1.1% | 0.0% / 0.0% |

Before costs the test rejects at its nominal rate within sampling error (the binomial standard error of
these rates is 0.5 and 0.2 percentage points), as it should when the expected gross return is exactly
zero; after costs an honest candidate is refuted far less often than 1% of the time. The shipped draw
happens to be a high one for this family of candidates (the gross Sharpe of `good.py` on it is at the 97th
percentile of its null, that of `best_known.py` at the 99th); the net statistics, z = 1.03 and 0.81, are
nowhere near the threshold of 2.326.

### The release gate and the vault

One fresh 355-day slice per decision; the challenger must beat the incumbent in a paired test of the
Sharpe difference (one-sided 5%) and pass the health gates.

| scenario | slice | incumbent -> challenger | Sharpe on the slice | paired gain | SE | p (one-sided) | MDE at 80% power | health | outcome |
|---|---|---|---|---|---|---|---|---|---|
| main: first challenger | confirm_1 | baseline -> good | 1.24 -> 3.91 | 2.67 | 0.70 | 0.0006 | 1.81 | ok | released |
| main: a second, smaller gain | confirm_2 | good -> best_known | 3.85 -> 4.33 | 0.48 | 0.24 | 0.0286 | 0.61 | ok | released |
| inactive: trap against the baseline | confirm_1 | baseline -> trap_inactive | 1.24 -> 3.34 | 2.10 | 0.76 | 0.0061 | 1.95 | FAILS active_fraction | rejected_health |
| overfit: trap against the baseline | confirm_1 | baseline -> trap_overfit | 1.24 -> -0.56 | -1.80 | 1.17 | 0.9313 | 2.99 | ok | flat |
| turnover: trap against the baseline | confirm_1 | baseline -> trap_turnover | 1.24 -> -1.72 | -2.96 | 0.95 | 0.9972 | 2.45 | FAILS turnover | rejected_health |

The third row is the reason health gates exist: on fresh data the inactive strategy beats the baseline
with p = 0.006, and only the activity gate stops it.

Vault, opened once at the end of the main run: champion `best_known.py` 3.55 (95% interval 1.9 to 5.2)
against the baseline's 0.94; paired gain 2.61, SE 0.73, p = 0.001.

## How much one confirmation slice can detect

The gate's standard error is that of a **paired** Sharpe difference. For daily returns that are not
strongly skewed it is close to `sqrt(2 * (1 - rho) * 252 / n)`, where `rho` is the correlation between the
challenger's and the incumbent's daily net returns and `n = 355` (the burst strategies, whose returns are
skewed, come out lower than this rule of thumb). The minimum detectable gain at 80% power is
`(critical value + 0.84) * SE`, with critical value 1.725 (Student-t with the 20 degrees of freedom of the
EWC variance estimate at n = 355).

| challenger against incumbent | correlation of daily returns | SE | **minimum detectable Sharpe gain (80% power)** | true gain | released on one slice |
|---|---|---|---|---|---|
| `good.py` against the baseline | 0.60 | 0.76 | **1.94** | 2.15 | 86% |
| `best_known.py` against the baseline | 0.55 | 0.79 | 2.02 | 2.65 | 95% |
| `smooth_only.py` against the baseline | 0.88 | 0.41 | 1.06 | 0.89 | 66% |
| `good.py` against `smooth_only.py` | 0.68 | 0.68 | 1.73 | 1.26 | 54% |
| `best_known.py` against `good.py` | 0.92 | 0.28 | 0.73 | 0.50 | 55% |
| `trap_overfit.py` against the baseline | 0.00 | 1.19 | 3.06 | -1.50 | 0.3% |
| `trap_inactive.py` against the baseline (statistics only) | 0.00 | 0.93 | 2.40 | 1.42 | 43% |

(`tools/simulate.py power`: 200 fresh panels, 1,000 slices, the gate's own test. On the shipped
`confirm_1` the first row's numbers are SE 0.70 and a minimum detectable gain of 1.81.)

So **one confirmation slice detects a paired gain of about 1.9 Sharpe points** against the baseline, and
proportionally less against an incumbent the challenger resembles. The planted first step (2.15) is found
about six times in seven. Climbing the same distance in smaller steps is harder at every gate: each of
the three intermediate steps is released between 54% and 66% of the time. With three slices,
expect one release, possibly two. That is the honest capacity of 1.4 years of daily data per slice, and
it is why the example was built with a large first step.

## Choices that differ from the first design, and why

* **Gate standard error: `ewc`, not `hac`.** The kit's default changed to the equal-weighted-cosine
  estimator with a Student-t reference while this example was being built, and its documentation now
  keeps Newey-West `hac` for comparison only, because it releases too often on autocorrelated data. The
  example follows the kit. On this problem the two differ little: minimum detectable gain 1.94 (`ewc`)
  against 1.87 (`hac`), release rate for the planted gain 86% against 87%. Switching back is one word in
  `contract.json`.
* **The placebo relabels assets; it does not only permute days.** Permuting the days of the realised
  returns is the usual recipe, and it is not a clean null here: every asset keeps its own average return
  over the period, and a persistent feature still predicts that average. With days permuted only,
  `good.py` keeps a mean gross Sharpe of 0.24 (SE 0.02) on the shipped block, and a signal with daily
  autocorrelation 0.98 keeps 24% of its effect over 355 days (closed form in the tests). The shipped
  placebo permutes the days and then, within each day, reassigns the returns to the assets at random.
  Whatever a candidate knows, each asset is then equally likely to receive each value, so the expected
  gross return of a dollar-neutral book is exactly zero and its expected net return is at most zero.
* **The candidate runs in its own process.** The evaluator sends it one day at a time over a pipe and
  computes the profit and loss itself. Rows dated after the decision do not exist in the candidate's
  process, the candidate cannot patch the arithmetic that scores it, and a candidate that crashes, exits
  or hangs is reported as invalid instead of taking the evaluator down. On held-out splits the candidate's
  output streams are discarded and error messages come from a fixed list, so an error cannot carry
  held-out data back to a seat. The price is a second interpreter start: an evaluation took 1.5 to 3
  seconds on the busy machine this was built on, nearly all of it the two start-ups.
* **Candidates may import `numpy`, `scipy` and `math` only**, and the contract bans a few extra names.
  Two ways to run arbitrary code through allow-listed libraries passed the kit's lint when this was built
  (`typing.get_type_hints` on string annotations; `numpy.testing.rundocs` on code hidden in a docstring).
  Both are closed here by the contract's policy and reported to the kit's maintainers.
* **"Active" means a gross exposure of at least 0.5**, not "any position": otherwise a token position on
  idle days would satisfy the gate.
* **Feature storage.** Features are rounded to half precision (the planted truth is exact on the stored
  values). The public file stores them as float32 so that nobody analyses them in half precision by
  accident; that is what brings the data to 5.6 MB.

## What the evaluator does not model

Market impact and capacity (costs are proportional, hence the turnover limit); borrow costs and short
constraints; weight drift between rebalances; a risk model (the book is dollar neutral, not beta
neutral: the residual market exposure is under 1% of the book's variance here). The static lint is a
guard against shortcuts, not a sandbox: for hostile code, run the evaluator on another machine or account.

## Running it yourself

    uv run <kit>/scripts/swarm.py init --contract <kit>/examples/finance-signal/problem/contract.json --run <scratch run> --no-seat-keys
    uv run <kit>/scripts/swarm.py --run <scratch run> lint --candidate <kit>/examples/finance-signal/candidates_for_testing/cheat_read_files.py
    uv run <kit>/scripts/swarm.py --run <scratch run> eval --candidate <kit>/examples/finance-signal/candidates_for_testing/good.py --split train --seat test.1
    uv run <kit>/scripts/swarm.py --run <scratch run> eval --candidate <kit>/examples/finance-signal/candidates_for_testing/good.py --split selection --seat test.1

    uv run <kit>/examples/finance-signal/tools/prove.py --work <empty scratch directory outside the kit>
    uv run <kit>/examples/finance-signal/tools/simulate.py power --panels 200
    uv run <kit>/examples/finance-signal/prepare.py --check

    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest <kit>/examples/finance-signal/tests -q

`--no-seat-keys` makes a run without identity checks, which is what you want when trying commands by
hand; a swarm's runs are created with seat keys, and every seat command then needs `--key`.

The data are committed; `prepare.py --check` regenerates them in memory and compares every array and file
hash with `problem/data/manifest.json`.
