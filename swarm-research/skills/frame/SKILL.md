---
name: frame
description: Turn a quantitative problem into a contract a research swarm can run on - a frozen evaluator, a baseline, health gates, and data partitioned into dev, selection, fresh confirmation slices and a sealed vault. Use before the first swarm run on any new problem, or when asked to set up, define or frame a problem for the swarm (financial modelling, optimization, forecasting, predictive analytics).
when_to_use: The user wants to prepare a new problem for swarm research, has data and a goal but no contract.json, or asks how to make a backtest, forecast or optimization task verifiable.
argument-hint: "<problem description or folder with data>"
---

# Swarm research: frame a problem

A swarm is only as trustworthy as the thing that scores it. In the agent-swarm mathematics
results the noisy search ended in a proof checker. Your job here is to build the equivalent for
this problem **before** any search happens, and to make it hard to fool, because a swarm
rewarded for a score will find every way to raise the score that is easier than solving the
problem.

The request: `$ARGUMENTS`

KIT is `${CLAUDE_PLUGIN_ROOT}` (if that shows a placeholder, find the folder containing
`scripts/swarm.py`). The contract reference is `${CLAUDE_PLUGIN_ROOT}/references/contract.md`.
The fastest way to build a problem is to copy the nearest example's `problem` folder and change
it (`${CLAUDE_PLUGIN_ROOT}/examples/README.md` is the index):

| example problem | regime | what it shows |
|---|---|---|
| `${CLAUDE_PLUGIN_ROOT}/examples/finance-signal/problem` | statistical | point-in-time walk-forward backtest, costs, health gates, placebo split |
| `${CLAUDE_PLUGIN_ROOT}/examples/demand-forecast/problem` | statistical | rolling-origin forecast evaluation, scaled errors, placebo split, a fixed `gate.ewc_dof` for overlapping units |
| `${CLAUDE_PLUGIN_ROOT}/examples/facility-location/problem` | exact | solution-file candidates, independent feasibility check, exact bound certificates |
| `${CLAUDE_PLUGIN_ROOT}/examples/coinvest-screen/problem` | statistical | probabilities from sparse data, Brier score, outcomes known years after the decision, a gate clustered by decision year (`gate.se: "cluster"`), research notes in the open data |
| `${CLAUDE_PLUGIN_ROOT}/examples/nonlinear-forecast/problem` | statistical | four-week forecasts of twelve series with drivers, origins one horizon apart (units that do not overlap), errors scaled per series and horizon |
| `${CLAUDE_PLUGIN_ROOT}/examples/trade-check/problem` | statistical | six class probabilities per trade ticket, one unit per trading day, a state handed over with each unit (two markets, the book, limits) |

`examples/<name>/problem/` holds what a swarm is pointed at (`contract.json`, `PROBLEM.md`,
`CANDIDATE.md`, `baseline/`, `evaluator/`, `data/`). The folder above it holds the maintainer's
material: `README.md` and `ANSWER_KEY.md` (what was planted), `prepare.py` (builds the data),
`candidates_for_testing/`, `tools/` and `tests/`. Lay your own problem out the same way if you
keep an answer key or acceptance candidates, so that they never sit inside the problem folder.

Work through the steps with the user. Ask when a choice is theirs to make (what counts as
success, what data may be used, what is realistic). Decide yourself when it is a matter of
sound method.

## Starting from an existing codebase

If the problem already lives in code (a model in a repository, a strategy with its backtest, an
optimiser inside a larger system), frame it around what exists, not from a blank page. Read the
code first, then work through the numbered sections with these rules:

1. **Find the scored component.** Which part produces the thing that can be measured (the
   forecast, the positions, the schedule), and where is it evaluated today? That boundary is the
   candidate interface (section 3): the smallest file or directory that holds the decision logic,
   with one entry function. Data loading, plumbing and reporting stay outside it.
2. **The baseline is the current implementation.** Copy it into the problem folder as the
   baseline candidate, behind that interface. A swarm that cannot beat what is already there has
   told you something.
3. **The evaluator is the repository's own evaluation, frozen.** Copy the evaluation code into
   the problem's `evaluator/`; do not import it from the live repository, because a frozen
   evaluator must not move when the repository does. Make it score a candidate unit by unit and
   read data only through the splits of section 4.
4. **Move held-out data out of reach.** Whatever the agents may read, the repository included,
   must not contain the selection, confirmation, vault or placebo rows. If the repository holds
   the full history, cut the public copy at the end of the dev period and keep the rest in the
   problem's sealed directory only. If that cannot be done, do not give the swarm the repository.
5. **Say what the system is** in `PROBLEM.md`: what the component is for, what consumes its
   output, which constraints come from the rest of the system (latency, interfaces, costs), and
   what has been tried.
6. **Let the swarm read the code.** Tell the user to launch with `codebase: "<absolute path>"`
   (an argument of the solve skill's workflow). A scout then maps the codebase before any charter
   is written (the architecture, what the current method does, the assumptions baked in, what
   was tried and abandoned, what is unfinished), and every agent is told where the code is and
   that it is read-only.

The swarm never writes to the repository. What comes back is a candidate behind the interface,
with a certificate; putting it into the codebase is an ordinary change, reviewed like any other.
The kit improves something that can be scored. Building features, refactoring and fixing bugs
are not what it does: say so if that is what the user is after.

## Keep the asker's answer out of the problem statement

`PROBLEM.md` is read by every agent. It carries the question, the facts and data that may be
used, and the constraints. It does not carry what the user expects the answer to be, an existing
draft answer, or a favourite approach. Those go to the solve skill as `focus`, which hands them
to one group as an assigned direction. Constraints (period, scope, what is out of bounds) belong
in the problem statement or in `scope`.

## 1. What is being decided, and what would count as better?

Write `PROBLEM.md`: the goal, the data, the constraints, and the single number that measures
success, in words a new team member would understand. One objective. If several things matter,
one is the objective and the rest are **health gates** (hard limits), never a blend.

## 2. Which regime? ("What is your proof checker?")

- **exact**: a program can check a candidate completely (a schedule is feasible and costs X; a
  solution satisfies every constraint). Better-and-valid is simply better. No statistics needed.
- **statistical**: quality is estimated on finite data (a backtest, forecast accuracy, a
  heuristic's quality across instances). Then the best of many tries looks good by luck, and the
  whole apparatus of fresh slices and a vault is needed. Most finance and prediction problems.
- **judgment**: nothing executable can check it. The swarm can organise evidence and attack
  claims, but nothing it produces can be certified. Say so, and prefer to find a checkable
  sub-question.

## 3. The candidate interface

Decide what a "solution" is and write `CANDIDATE.md` with exact signatures.

- For statistical problems a candidate is one Python file of **pure functions of the data the
  evaluator hands it**. It never opens files and never sees held-out data.
- For time series the interface must be **point-in-time**: at each decision time the candidate is
  called with arrays truncated at that time. Leakage should be impossible by construction, not
  merely forbidden.
- For exact problems prefer a **data-only solution file** (JSON): the evaluator then never runs
  the swarm's code at all.

## 4. Partition the data (statistical regime)

| slice | who sees it | purpose |
|---|---|---|
| dev (train) | everyone, raw | iterate freely, full diagnostics |
| selection | nobody; scores only, coarse, few looks | rank finalists |
| confirm_1..K | nobody; one slice per release decision, then spent | the release gate |
| vault | nobody; opened once at the very end | the only unbiased estimate |
| placebo (recommended) | nobody | data on which no real effect can exist |

Rules:

- **Time-ordered data is split in time order** with a gap between adjacent slices at least as
  long as the label horizon. Never shuffle a time series into slices.
- **K is the number of release attempts** you can afford: a failed attempt burns its slice too.
  Three to five is typical.
- **Check the power before you commit.** A slice that cannot detect the gain you hope for
  guarantees flat rounds. Use the calculators:

      uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" stats units_needed --json '{"sd_diff": <sd of the paired per-unit difference>, "delta": <gain worth detecting>}'
      uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" stats list

  For Sharpe ratios the numbers are sobering: confirming an annual Sharpe of 1.0 from nothing
  takes about six years of daily data in one slice. Paired comparison against a correlated
  incumbent needs far less. If the data cannot support K slices, say so; fewer rounds with real
  power beat many rounds with none.
- **Real market data and language models.** The model writing candidates has read about markets
  up to its training cut-off. Put the vault after that date, or anonymise and rescale the data
  so that remembered history cannot be matched to it. Otherwise no evaluator can make the
  backtest clean.
- **The dev score is in-sample if candidates are fitted on the dev data.** That is usually the
  case, and it is fine as long as everyone knows it: say so in `PROBLEM.md`, so that seats compare
  model forms by out-of-fold error on the dev data and treat the dev score as a fit diagnostic. If
  you want an honest dev number, have the evaluator score the dev split on a later portion that
  the candidate's `fit` step is never shown.
- **A placebo split** is the control case where the claim must fail: the same period with the
  link between inputs and outcomes destroyed (outcomes permuted in time). Any candidate that
  shows a significant gain there is exploiting the evaluation, not the data. Name a placebo
  reference that is the best possible predictor when there is no signal (a flat position, the
  running median). Build it from the period it mirrors and earlier data only, never from a
  confirmation slice or the vault. If the reference estimates a level from history (a loss rate,
  a class share), draw the placebo outcomes at the reference's own forecast instead of permuting
  them: a permutation keeps the period's level, and copies of the reference moved by a hair are
  then flagged far more often than the threshold says (`references/contract.md`, "Designing
  the slices").

## 5. Write the evaluator

One program, invoked as an argv template from the contract, that writes one JSON object. The
contract is in `${CLAUDE_PLUGIN_ROOT}/references/contract.md`. Requirements:

- **Deterministic.** Same candidate, same split, same number.
- **Returns per-unit scores**, not just a total (per period, per forecast origin, per instance).
  The paired gate is computed from them, and the host recomputes the headline score itself.
- **Higher is better.** Negate losses.
- **Realistic.** Costs, delays, capacity, rounding: whatever the real world charges. A swarm will
  find any free lunch the evaluator serves.
- **Reports health metrics** for the ways of winning by doing less: turnover, share of periods
  with a position, share of series forecast, constraint slack. Put limits on them in the contract.
- **Robust to hostile candidates**: catch every exception, check shapes and finiteness, never use
  a candidate's output as a path or as code, enforce a time limit.
- **Never trust a solver's own verdict.** For optimization, recheck feasibility constraint by
  constraint from the problem data after rounding integer variables, and recompute the objective.

## 6. The baseline

A serious naive alternative that a practitioner would actually use (buy and hold, last value,
seasonal naive, a greedy heuristic, the current production rule). It becomes the first incumbent
and the reference for the final verdict. It must have non-degenerate scores (not a constant).

## 7. Write `contract.json`

Start from the nearest example's contract. Set `regime`, `objective.aggregate`, the `evaluator`
command, `splits`, the `gate`, `health`, `baseline`, and `placebo` if you built one. In the
gate, `z` 1.645 is a one-sided 5% test, and `se` says how units depend on one another:

- `ewc` (the default) for time-ordered units. The host estimates the lag-1 autocorrelation of
  the per-unit differences and allows for it. Measured with no true gain and AR(1)-shaped
  differences, it released 4.6% to 5.3% of the time on slices worth at least 25 independent
  units, and at most 7.4% in any cell tried (a Sharpe aggregate on a slice worth about 3).
- `cluster` when units come in at least eight independent groups (the evaluator returns
  `unit_clusters`); with fewer groups no test is run. Not available with a `sharpe` aggregate.
- `iid` only for genuinely independent units (instances, independent tasks). On the same
  autocorrelated null it released 17% of the time at lag-1 autocorrelation 0.5 and 29% at 0.8.
- `bootstrap`: a paired block bootstrap. It sizes its blocks from the same autocorrelation
  estimate and runs no test on a slice too short for its persistence (largest measured rate
  6.2%). For the `median` and `neg_rmse` aggregates the gate uses it whatever `se` says.
- Not `hac`: it is kept for comparison and released 8% and 16% in those two cases.

A single confirmation slice that is reused (`"reuse": "alpha_spending"`) needs `gate.max_gates`,
the number of gates you plan on it; the contract is rejected without it.

Four things about slices that the gate cannot fix for you
(`${CLAUDE_PLUGIN_ROOT}/references/contract.md`, "How often the gate releases by chance", has
the measurements):

- **Persistence shortens a slice.** With lag-1 autocorrelation rho in the per-unit differences, a
  slice of n units carries about n(1-rho)/(1+rho) independent ones: 250 daily units at rho 0.8 are
  worth 28. Size every confirmation slice and the vault for at least 25 effective units. Below
  that the measured release rate under no gain stayed between 4% and 7.4%, but only because the
  standard error is widened, with as few as two degrees of freedom, so little can pass; make
  the slice longer or the unit coarser (weekly instead of daily).
- **Overlapping units need to be declared.** If each unit is a sum or an average over h periods
  and units start every period (7-day forecasts from daily origins), neighbouring units share
  most of their content: the lag-1 autocorrelation is near (h-1)/h, but nothing reaches beyond
  h-1 units. The host cannot tell that from strong persistence and becomes too cautious
  (measured for h = 7 on 71 units: power 0.53 where 0.98 was available). Fix the number of
  cosine terms in the contract, `"ewc_dof": <floor(0.4 n^(2/3)) for a slice of n units>`, as
  the demand-forecast example does (`"ewc_dof": 6` for about 70 origins). The measured level is
  then 0.063, not 0.05; say so in `PROBLEM.md`. Better still, make units that do not overlap.
- **Hidden persistence is not detected.** A slowly moving component under unit-level noise
  (a regime, a drifting bias) has a small lag-1 autocorrelation and a long memory. Measured for
  one such case, the 5% test released 9.7% of the time on 250 units and 6.9% on 1000. If your
  differences can look like that, use longer slices or coarser units; no setting repairs it.
- **Every unit must be scored.** By default the gate compares challenger and incumbent on exactly
  the same units (`gate.min_shared_units` is 1.0), and a candidate that is scored on other units
  than the baseline gets the hard health violation `units_scored`, so it is never a finalist.
  Do not rely on that alone: an evaluator that silently skips units a candidate fails on should
  score the failure as the worst outcome.

## 8. Prove the evaluator before the swarm touches it

Create a **scratch run** and test it with candidates whose right answer you know. `init` prints a
`host_key`; you are the host of this scratch run, so put the key in your prefix:

    uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" init --contract <problem>/contract.json --run <scratch run>
    SWH = uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" --run "<scratch run>" --key <host_key>
    SWH probe --candidate <file> --split <any split>      (exact score in "host_view"; add --force to re-run)
    SWH lint  --candidate <file>

`probe` scores a candidate on any split, held-out ones included, with no look budget. It exists
for this step only: once a probe has scored a held-out split (selection, confirm, vault or
placebo) the run has seen that data outside the gate and can never be certified, which is why
this is a scratch run. (A probe of the dev split leaves a run as it was.) `init` itself already checks two things:
the baseline is valid, and the evaluator is deterministic (it scores the baseline twice and refuses
a run if the two numbers differ).

1. The **baseline** scores what you expect, on the dev split and on a held-out split.
2. A **known-good** candidate (the textbook method) beats it on dev and on selection.
3. A **do-nothing** candidate is rejected by a health gate, not rewarded.
4. A candidate that **opens a file or imports `os`** is rejected by `lint`.
5. A **look-ahead** candidate cannot be written: confirm the candidate is never handed anything
   dated after the decision time.
6. On the **placebo** split the known-good candidate does not beat the placebo reference:
   probe both there and compare.
7. A candidate that is **the incumbent with more leverage** (the baseline's positions times two,
   or its predictions shifted by a constant) must not win. With a `sharpe` objective it cannot:
   the gate treats a difference that is rounding noise as zero. With a `mean` or `sum` objective
   on returns it WILL win, because doubling a profitable position doubles the mean. That is the
   objective's doing, not the gate's: cap exposure with a health rule, or use a risk-adjusted
   objective.
8. If the evaluator can return fewer units for one candidate than for another, a candidate
   that **skips its hard units** must come back invalid, or with the health violation
   `units_scored` (`"health": {"ok": false, ...}` in the probe's reply). Probe it on the dev or
   the selection split: the host compares a candidate's units with the baseline's, and `init`
   scored the baseline on those two splits only.

Then have its *specification* attacked. Dispatch two or three `swarm-research:skeptic` subagents
(Agent tool), lens `evaluator-exploit`, each told to describe and build candidates that would score
well **without solving the problem, while staying inside the candidate interface**: doing less
(not trading, forecasting only the easy series), keying on artefacts of the evaluation (split
boundaries, instance names), exploiting a blind spot of the metric or of the cost model. Score
what they build with `probe`, fix what gets through, and repeat until they come back empty. Every
published account of automated discovery that skipped this step found its search exploiting the
checker.

Do not ask agents to break out of the candidate interface (read files, reach the network or the
interpreter). The lint is a guard against accidents, not a sandbox, and no amount of prompting
turns it into one; if candidates may be hostile, run the evaluator in an isolated process or
container. Briefs that ask for sandbox-evasion code are also likely to be stopped by the model's
safeguards.

## 9. Hand over

Tell the user what was built, the power of one confirmation slice (smallest detectable gain),
how many release attempts the data supports, and anything the evaluator does not model. Delete
the scratch run (it was probed, so it must not be reused for the search). The problem is ready for `/swarm-research:solve <problem folder> smoke`.
