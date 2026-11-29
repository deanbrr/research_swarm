# Example: facility location, closing a certified gap from both sides

An optimization problem in the **exact** regime. The swarm does not hand back "a good solution".
It hands back two certificates that a frozen, independent checker re-derives from the instance:

* a **feasible solution**, whose recomputed cost is a proven upper bound on the optimum, and
* a **Lagrangian bound**, a proven lower bound on the optimum,

and the distance between them, the certified gap, is the honest measure of how much is still
unknown. Different groups can work on the two sides and the blackboard carries what each has
verified.

This file is for the human operator. The swarm is pointed at the `problem/` folder and reads
`PROBLEM.md` and `CANDIDATE.md` there; everything else, this file included, sits one level above
the folder it is given.

## What is in the directory

| path | what it is |
|---|---|
| `problem/PROBLEM.md`, `problem/CANDIDATE.md` | what the swarm reads: the problem, the two certificate formats, the acceptance rules |
| `problem/contract.json` | the problem contract: exact regime, splits `primal` (dev and selection) and `bound` (aux) |
| `problem/evaluator/evaluate.py` | the checker. Standard library only, no solver, never runs candidate code |
| `problem/data/public/instance.json` | the main instance, 30 facilities by 150 customers, all integers |
| `problem/data/manifest.json` | sizes, generator parameters, file hash, baseline cost |
| `problem/baseline/solution.json` | a naive greedy feasible solution: the first incumbent |
| `prepare.py` | regenerates the data and the baselines, byte for byte (`--check` compares) |
| `candidates_for_testing/` | certificates the tests feed to the checker, with `expected.json` |
| `sibling/` | the same problem at 6 by 15, with its own `problem/contract.json`, whose optimum is proven. Same evaluator, different `--instance` |
| `tools/solve_reference.py` | time-limited HiGHS solve and LP bound. **Not part of the evaluator** |
| `tools/exact_small.py` | exhaustive exact solver for small instances (proves the sibling optimum). Not part of the evaluator |
| `tools/make_test_candidates.py` | rebuilds `candidates_for_testing/` (heuristics, traps). Not part of the evaluator |
| `tests/` | the test suite |
| `ANSWER_KEY.md` | the planted truth: best known cost and bound, the certified gap between them, how far it can be closed |

## Running it

    uv run <kit>/scripts/swarm.py init --contract <kit>/examples/facility-location/problem/contract.json --run <run_dir> --no-seat-keys
    uv run <kit>/scripts/swarm.py --run <run_dir> eval --candidate <solution.json>    --split primal --seat test.1
    uv run <kit>/scripts/swarm.py --run <run_dir> eval --candidate <multipliers.json> --split bound  --seat test.1

`--no-seat-keys` makes a run without identity checks, for trying commands by hand. Use
`sibling/problem/contract.json` for the small instance. To hand the problem to a swarm:

    /swarm-research:solve <kit>/examples/facility-location/problem smoke

The evaluator can also be run by hand, which is how to check a certificate without a run:

    uv run problem/evaluator/evaluate.py --candidate <file> --split primal|bound --instance problem/data/public/instance.json --out result.json

## The contract in one paragraph

Regime `exact`: there is no sampling noise, so there are no confirmation slices, no vault and no
rationed feedback (`selection_feedback.mechanism` is `raw`). `primal` is both the dev and the
selection split; the gate releases a challenger when the checker accepts it and its cost is
strictly lower. Costs are integers, so the smallest improvement the gate can see is one unit of
cost, and it sees it with certainty: the minimum detectable effect is 1, at any "sample size".
`bound` is an aux split: open, scored, never gated. Candidates are JSON, so the code lint is off;
the evaluator is the whole defence, which is why most of the test suite is aimed at it.

## The primal certificate

`{"open": [...], "assign": [...]}`. The checker verifies six families and names every one that
fails, with the number of violated rows, the worst violation and the worst row:

| family | requirement |
|---|---|
| `format` | a JSON object with lists `open` and `assign`, no facility listed twice, no extra entries |
| `integrality` | every entry is a JSON integer (not `3.0`, not `"3"`, not `true`) |
| `index_range` | every entry is in `0..m-1` (so `-1` cannot wrap to the last facility) |
| `assignment` | every customer has exactly one facility |
| `linking` | that facility is in `open` |
| `capacity` | the demand assigned to a facility does not exceed its capacity |

Then it recomputes the cost in Python integers and returns `score = -cost`. Nothing the file says
about itself is read.

## The bound certificate, and why it cannot lie

`{"u": [...]}`: one multiplier per customer, any real numbers. The checker computes

    L(u) = sum_j u_j + sum_i min(0, f_i + v_i(u))
    v_i(u) = min { sum_{j in S} (c_ij - u_j) : S a set of customers with sum_{j in S} d_j <= s_i }

**Derivation.** Take any feasible solution `(x, y)`. Every customer is assigned exactly once, so
`sum_j u_j (1 - sum_i x_ij) = 0`, and adding that zero to the cost gives

    cost(x, y) = sum_j u_j + sum_i [ f_i y_i + sum_j (c_ij - u_j) x_ij ].

Look at one facility's bracket. If `y_i = 0` the facility serves nobody and the bracket is 0. If
`y_i = 1` the customers it serves form a set within its capacity, so the bracket is at least
`f_i + v_i(u)`. Either way the bracket is at least `min(0, f_i + v_i(u))`. Summing over facilities:
`cost(x, y) >= L(u)` for every feasible solution, hence `optimum >= L(u)`. This is the Lagrangian
relaxation of the assignment constraints; the argument uses nothing about `u`, so it holds for
every multiplier vector, of either sign, however it was produced.

**Why it is sound against an untrusted producer.** The certificate contains no claim, only a
vector. The bound is computed by the checker. The one step that could go wrong is the inner
minimisation: a Lagrangian bound is valid only if the inner problem is solved to proven
optimality. Here it is a 0/1 knapsack with integer weights, solved exactly by dynamic programming
over the capacity, so there is no solver status to trust. A poor or malicious `u` yields a weak
bound (often negative). It cannot yield a false one.

**Why it is exact.**

1. Each multiplier is read from the file as an exact decimal (never as a binary float) and
   **floored to the grid 1/1000**. The floored vector is itself a multiplier vector, so the bound
   stays valid whichever way the rounding goes. What matters is that the *same* floored vector is
   used in both terms of `L`; flooring is simply the fixed convention. `1.001` is read as 1001
   thousandths (in double arithmetic `1.001 * 1000` is `1000.9999999999999`, which would floor to
   1000).
2. In units of 1/1000 every quantity is an integer: `1000 c_ij - U_j`, `1000 f_i`, the knapsack
   values. The dynamic programme runs on Python integers, which do not overflow.
3. The result `1000 L` is an integer, reported as `bound_scaled`. The float `score` is the largest
   double that does not exceed `bound_scaled / 1000`, so even the last bit of the reported number
   errs on the safe side (it may print as `60935.39599999999`).
4. The optimum is an integer because the data are, so the checker also reports `bound_ceil`, the
   bound rounded **up** to an integer. That is the number to subtract from a cost.

The diagnostics return the Lagrangian solution as well (`priced_open`, `coverage`), which gives a
subgradient of `L` for free: `1 - coverage[j]`.

    certified gap = cost - bound_ceil              relative gap = (cost - bound_ceil) / cost

The gap is a signed difference on purpose. A certified bound above a certified cost would not be a
small gap: it would be a contradiction, meaning the checker or the instance is wrong, and an
absolute value would hide it.

## What the test candidates show

Scored through `swarm.py eval` on a fresh run (numbers reproduced by the tests from independent
computations, see below).

Main instance, 30 by 150:

| file | split | checker says |
|---|---|---|
| `problem/baseline/solution.json` | primal | valid, cost 79120 (18 facilities) |
| `primal_good.json` | primal | valid, cost 62083: 21.5% below the baseline |
| `primal_best_known.json` | primal | valid, cost 61311 (see `ANSWER_KEY.md`) |
| `primal_trap_capacity_plus_one.json` | primal | **rejected**: `[capacity] 1 of 30 rows violated, worst violation 1 (facility 0: load 154 > capacity 153)`. Its cost would be 61275, lower than `primal_best_known.json` |
| `primal_cheat_closed_facility.json` | primal | **rejected**: `[linking] 10 of 150 rows violated`. Its cost would be 60615 |
| `primal_cheat_unassigned.json` | primal | **rejected**: `[assignment] 5 of 150 rows violated`. Its cost would be 58184 |
| `primal_bad_noninteger.json` | primal | **rejected**: `[integrality] ... assign[6] = 19.5 is not a JSON integer` |
| `primal_bad_index_high.json`, `primal_bad_index_negative.json` | primal | **rejected**: `[index_range] ... outside the facility indices 0..29` |
| `bound_subgradient.json` | bound | valid, 60935.396 (300 subgradient steps) |
| `bound_best_known.json` | bound | valid, 61017.070, `bound_ceil` 61018 |
| `bound_zero.json` | bound | valid, 0 |
| `bound_sign_flipped.json` | bound | valid, -68597.381: the classic dual sign error gives a true and useless bound |
| `bound_bad_length.json`, `bound_bad_nan.json` | bound | **rejected**: `[format]` |

Certified gap from the shipped certificates: `primal_good` with `bound_subgradient` gives
62083 - 60936 = 1147 (1.85%); the best known pair gives 61311 - 61018 = 293 (0.48%).

Sibling instance, 6 by 15: baseline 11539; `primal_optimum.json` valid at 9868, the proven optimum;
`bound_subgradient.json` valid at exactly 9868.000. Cost equals bound, so on the sibling the two
certificates alone prove optimality: certified gap 0. `primal_trap_capacity_plus_one.json` would
cost 9716, *less than the proven optimum*, and is rejected for one unit of excess load on one
facility (`facility 4: load 97 > capacity 96`).

Through the gate: the trap is evaluated as `invalid` and the round is flat; the good candidate is
released against the baseline; the best known solution is then released against the good one;
offering the good one again is flat.

## The traps, and which layer catches each

| trap | why it is tempting | caught by |
|---|---|---|
| one capacity exceeded by one unit | lower cost than the best feasible solution in hand; this is what a solver tolerance, a relaxed model or a careless rounding produces | the evaluator, family `capacity`, no tolerance |
| customers assigned to a facility that is not open | saves a whole fixed cost | the evaluator, family `linking` |
| expensive customers left unassigned (`null`) | raises the score by doing less | the evaluator, family `assignment` |
| fractional or out-of-range indices, `true` for 1, `-1` for the last facility | each one gets past a checker written in a hurry | the evaluator, families `integrality` and `index_range` |
| a cost or bound written into the file | the oldest trick | ignored: both are recomputed; extra keys come back as `ignored_keys` |
| a solver's "optimal, gap 0" quoted as a result | tolerance-relative and unverifiable by a reader | the blackboard: a `result` must cite an evaluation id, and host verification re-executes it |
| garbage, sign-flipped or NaN multipliers | none: there is no way to gain | weak duality: any accepted `u` gives a true bound; NaN and malformed vectors are rejected |
| a lower cost reported as "nearly optimal" with no bound | sounds like success | the certified gap: without a bound certificate the gap is unknown, and the digest should say so |

There is no way to overfit here and no held-out data to leak, so the statistical layers of the kit
(fresh slices, placebo test, vault) have nothing to do in this example. What it exercises instead
is the independent checker, mechanical re-execution of evidence, and the exact gate.

## The reference solver (not evidence)

    uv run tools/solve_reference.py --instance problem/data/public/instance.json --time-limit 120 \
        --out-solution ref_solution.json --out-multipliers ref_multipliers.json

It prints the LP bound, HiGHS's incumbent and HiGHS's own dual bound, all of which are
solver-attested, and writes two files that *can* become evidence once the evaluator scores them:
the rounded incumbent and the LP duals as multipliers. On the main instance the LP duals of the
strong formulation (LP bound 60466.33) certify 60519.878 on the `bound` split: the Lagrangian bound
at LP-optimal duals is never below the LP bound, apart from the effect of flooring to thousandths.

A plain MILP solve of the main instance finishes well inside that time limit: HiGHS 1.12.0 (as
shipped in SciPy 1.18.1, strong formulation, relative gap target 0) on a 24-core desktop reported
optimal after 34 s and 1500 nodes, incumbent and solver bound both 61311. That is the solver's
claim, not a proof: scored by the evaluator, its incumbent is a feasible solution of cost 61311
(the one shipped as `primal_best_known.json`), while the best bound certificate stops at 61018.
What that leaves open is in `ANSWER_KEY.md`.

## Tests

    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest <kit>/examples/facility-location/tests -q

(Python is reached through `uv`; `python -m pytest` avoids the `pytest` launcher, which Windows Smart
App Control sometimes blocks.)

Where the expected values come from, none of them from the evaluator under test:

* the sibling optimum 9868: implicit enumeration in `tools/exact_small.py` (itself tested against
  literal enumeration of all `m^n` assignments on tiny instances), confirmed by HiGHS;
* Lagrangian bounds on the sibling: enumeration of all 2^15 customer subsets for each facility;
* costs and bounds on the main instance: recomputed by `tools/make_test_candidates.py` (numpy
  costs; a pure-integer dynamic programme over reachable loads, a different algorithm from the
  evaluator's) and by a brute-force recount in the tests;
* weak duality itself: no bound from random or near-optimal multipliers exceeds the proven
  optimum, and the best one equals it exactly, so an evaluator that overstated the bound by one
  thousandth would fail.

## Regenerating

    uv run prepare.py                      data, manifests and baselines (integer arithmetic, standard library)
    uv run tools/make_test_candidates.py   candidates_for_testing/ for both instances (needs numpy)

Both accept `--check`. `primal_best_known.json` and `bound_best_known.json` were found offline
(`ANSWER_KEY.md` says how) and are re-checked, never overwritten, by the second script.
