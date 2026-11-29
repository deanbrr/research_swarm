# Examples

`examples/<name>/problem/` holds what a swarm is pointed at: `contract.json`, `PROBLEM.md`,
`CANDIDATE.md`, `baseline/`, `evaluator/` and `data/`. Everything one level above it (`README.md`,
`ANSWER_KEY.md`, `prepare.py`, `candidates_for_testing/`, `tools/`, `tests/`) is maintainer material
that states or reveals the planted answer, and a swarm must not read it.

Each example is run with

    /swarm-research:solve <kit>/examples/<name>/problem smoke

where `<kit>` is the absolute path of this plugin. `smoke` is the smallest preset, about twenty agent
sessions. To look at a problem without starting a swarm, create a scratch run in a new or empty
folder (never the problem folder); this was checked for the three problems and the sibling instance:

    uv run <kit>/scripts/swarm.py init --contract <kit>/examples/<name>/problem/contract.json --run <scratch run>

In every example `ANSWER_KEY.md` is for the person running the kit, not for the swarm. The same goes
for the example's `README.md`, which says what each verification layer is supposed to catch.

## finance-signal

**Problem.** A dollar-neutral long/short book over 40 assets, rebalanced daily from 12 anonymised
features; 3,300 trading days, the first 1,500 public. The score is the annualised Sharpe ratio of
daily returns after transaction costs.

**Regime.** Statistical: a selection split, three fresh confirmation slices, a vault and a placebo
split.

**Planted.** A small number of real relations between features and next-day returns among features
that are noise, and three traps: a relation that exists only in the public period, a signal that
costs more to trade than it earns, and a rule that scores well by rarely holding a position.

    /swarm-research:solve <kit>/examples/finance-signal/problem smoke

## demand-forecast

**Problem.** Daily demand of 50 products, forecast 7 days ahead from every daily origin; 728 public
days and 434 sealed ones. The score is the negative MASE: absolute error scaled by each series'
seasonal-naive error, so the seasonal-naive incumbent scores about -1.

**Regime.** Statistical: a selection split, three fresh confirmation slices, a vault and a placebo
split. The scored units overlap (neighbouring origins share six target days), and the contract sets
the gate's standard error for that; the example's `README.md` explains the setting.

**Planted.** Calendar and covariate effects, levels that move, and two kinds of series; and three
traps: a column that is not available when it is needed, a validation procedure that leaks across
time, and a way to raise the score by forecasting less.

    /swarm-research:solve <kit>/examples/demand-forecast/problem smoke

## facility-location

**Problem.** Capacitated facility location with single sourcing: 30 candidate facilities, 150
customers, integer data. A swarm hands back certificates that a checker re-derives from the instance:
a feasible solution, whose cost is an upper bound on the optimum, and a multiplier vector, from which
the checker computes a Lagrangian lower bound. The distance between the two is the certified gap.

**Regime.** Exact: no sampling noise, so no confirmation slices, no vault and no placebo. The gate
compares exact costs.

**Planted.** Nothing is hidden in the data. The maintainer material holds the best known solution and
bound, certificates that are wrong by a small margin and must be rejected, and a sibling instance
(6 facilities, 15 customers, same statement and checker) whose optimum that example's `ANSWER_KEY.md`
states.

    /swarm-research:solve <kit>/examples/facility-location/problem smoke
    /swarm-research:solve <kit>/examples/facility-location/sibling/problem smoke
