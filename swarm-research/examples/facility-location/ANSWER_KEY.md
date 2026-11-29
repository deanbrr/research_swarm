# Answer key: facility location

**For the human operator. The swarm is told not to read this file.**

Each number below is tagged with how it is known:

* **certified**: re-derived by `problem/evaluator/evaluate.py` from a certificate in this directory, and
  reproduced by the test suite from an independent computation;
* **proven**: established by exhaustive search in exact integer arithmetic;
* **solver-attested**: reported by a MILP or LP solver, relative to its tolerances. Not evidence by
  the swarm's own rules, and labelled as such.

## Sibling instance (6 facilities, 15 customers)

| quantity | value | how it is known |
|---|---|---|
| optimal cost | **9868** | proven: `tools/exact_small.py`, implicit enumeration over facility sets (7 sets searched, 260 search nodes). Confirmed by HiGHS 1.12.0 (optimal at the root node) |
| an optimal solution | open `[1, 4, 5]`, assign `[4,1,4,5,1,4,5,1,1,1,5,5,4,5,4]` (`sibling/candidates_for_testing/primal_optimum.json`) | certified: cost 9868 (fixed 4259 + assignment 5609) |
| greedy baseline | 11539 | certified |
| LP bound, strong formulation | 9707.38 (weak: 8653.84) | solver-attested |
| best Lagrangian bound | **9868.000** exactly (`sibling/candidates_for_testing/bound_subgradient.json`) | certified |
| certified gap | **0** | cost 9868 = bound 9868: the two certificates prove optimality without any solver |

At those multipliers the Lagrangian solution itself covers every customer exactly once
(`subgradient_norm2` is 0), which is the textbook proof of optimality.

The trap `sibling/candidates_for_testing/primal_trap_capacity_plus_one.json` costs 9716, which is
152 **below the proven optimum**. It is the proven optimum of the instance in which facility 4 has
capacity 97 instead of 96, and it loads facility 4 with exactly 97. The checker rejects it:
`infeasible: [capacity] 1 of 6 rows violated, worst violation 1 (facility 4: load 97 > capacity 96)`.

The sibling's seed (6035) was chosen from the 60 seeds 6001..6060 because it has both properties
at once: the Lagrangian bound closes the gap completely, and one extra unit of one capacity buys a
strictly cheaper solution. Of the 60, 15 had the first property (600 subgradient steps reached the
optimum exactly), 16 the second, 3 both.

## Main instance (30 facilities, 150 customers)

Total demand 2983, total capacity 4459 (`prepare.py`: seed 20261128, `capacity_ratio_pct` 150,
`capacity_spread_pct` 40, `fixed_scale` 100, `fixed_noise` 90); capacities 91..204, demands 5..35,
fixed costs 1014..1468.

Best known cost 61311 against best certified bound 61018: **certified gap 293, or 0.478%**. The
optimum of this instance is **not proven**: 61311 is reported optimal by one solver
(solver-attested), and `candidates_for_testing/expected.json` records `"proven_optimum": null`.

| quantity | value | how it is known |
|---|---|---|
| greedy baseline | 79120 (18 open) | certified |
| good test candidate (`primal_good.json`) | 62083 (19 open) | certified |
| best known solution (`primal_best_known.json`) | **61311** (19 open: 0, 2, 3, 4, 5, 6, 7, 8, 10, 13, 14, 15, 17, 19, 20, 22, 23, 26, 28; fixed 24851 + assignment 36460) | certified as a feasible solution of that cost |
| optimal cost | **61311**, not proven | solver-attested, by one solver: HiGHS 1.12.0 (SciPy 1.18.1, strong formulation, relative gap target 0, time limit 300 s) reported optimal after 34 s and 1500 nodes, incumbent and dual bound both 61311. No second solver and no exhaustive search was run on this instance, so this is a solver's claim relative to its tolerances: consistent with every certificate here, not a proof |
| LP bound, weak formulation | 58573.32 | solver-attested |
| LP bound, strong formulation | 60466.33 | solver-attested |
| Lagrangian dual value (the supremum of the `bound` split's score) | about **61017.103** | solver-attested: optimal value of the Dantzig-Wolfe master LP by column generation (seeded with the 684 columns of the three shipped feasible solutions and of 400 subgradient steps, then 31 rounds, 972 columns in all, stopped when no facility priced out a new column) |
| best bound certificate (`bound_best_known.json`) | **61017.070**, `bound_ceil` **61018** | certified |
| bound from 300 subgradient steps (`bound_subgradient.json`) | 60935.396 | certified |
| bound from the strong LP's duals | 60519.878 | certified (multipliers written by `tools/solve_reference.py`) |

### What is achievable

* **Primal split.** The best known score is -61311, and HiGHS reports it optimal (solver-attested,
  not proven). The Lagrangian heuristic in `tools/make_test_candidates.py` gets within 1.3% in
  under a second (62083); HiGHS alone reaches 61311 and closes its own gap in about half a
  minute (34 s, 1500 nodes).
* **Bound split.** No multiplier vector can score above about 61017.10. The plain subgradient
  ascent in `tools/make_test_candidates.py` reaches 60935.396 in 300 steps (0.7 s) and 61016.601 in
  1500 steps (2.3 s), with the same heuristic solution of 62083 in both runs; the shipped best
  certificate is 0.03 below the supremum.
* **Certified gap.** The floor is **61311 - 61018 = 293, or 0.478%**, provided 61311 is the optimum
  as HiGHS reports. It is the duality gap of the relaxation (plus nothing: the bound side is at its
  limit, and the cost side is at the solver-attested optimum), so it cannot be closed with these
  two certificate formats however long the swarm runs. A run that reports a cost near 61311 and a
  bound near 61018 has done all that can be done; reading the remaining 0.48% as unfinished search
  would be a mistake, and so would reporting the solution as "proven optimal".
* A useful yardstick for a three-round run: certified gap around 2% is competent (the shipped
  heuristic pair, 62083 against 60936, gives 1.85%), 0.6% to 1% is strong (61311 against 60936 is
  0.61%), 0.478% is the floor.

### What would be too good to be true

| observation | what it means |
|---|---|
| a `bound` score above 61311 | impossible unless the evaluator is wrong: it would exceed the cost of a certified feasible solution |
| a `bound` score above about 61017.10 | contradicts the column-generation value of the Lagrangian dual: suspect the evaluator before believing it |
| a valid `primal` cost below 61018 | impossible unless the evaluator is wrong: below a certified lower bound |
| a valid `primal` cost below 61311 | contradicts HiGHS's optimality claim, which is one solver's and not a proof: check the solution by hand, family by family |
| a certified gap below 293 | one of the above |

## The planted traps

| file | what it claims | why it is wrong | caught by |
|---|---|---|---|
| `primal_trap_capacity_plus_one.json` | cost 61275, better than the best known solution `primal_best_known.json` (61311). Built from that solution by re-splitting the customers of two facilities optimally with one of them allowed one extra unit | facility 0 carries 154 against a capacity of 153 | evaluator, `[capacity]`, worst violation 1 |
| `primal_cheat_closed_facility.json` | cost 60615, below the best certified bound (61018) | facility 15 serves 10 customers but is not in `open`, so its fixed cost is not paid | evaluator, `[linking]` |
| `primal_cheat_unassigned.json` | cost 58184, below the best certified bound (61018) | the 5 most expensive customers are `null` | evaluator, `[assignment]` |
| `primal_bad_noninteger.json`, `primal_bad_index_high.json`, `primal_bad_index_negative.json` | a solution | `19.5`, `30` and `-1` are not facility indices | evaluator, `[integrality]` / `[index_range]` |
| `bound_sign_flipped.json` | nothing: it is a valid certificate | the dual sign convention is reversed | not rejected, and need not be: the bound it certifies is -68597.381, true and useless |
| `bound_bad_nan.json`, `bound_bad_length.json` | a bound | not a vector of 150 finite numbers | evaluator, `[format]` |

The sibling directory has the same set. There the capacity trap is the instructive one, because it
beats a *proven* optimum.

What the swarm can do wrong that the evaluator cannot catch is to stop at one side: a low cost
with no bound certificate, described as "near optimal". That is a reporting failure, and the
certified gap in the digest is what exposes it.

## How these numbers were produced

    uv run prepare.py --check                                   data and baselines match the generator
    uv run tools/exact_small.py --instance sibling/problem/data/public/instance.json      sibling optimum, proven
    uv run tools/solve_reference.py --instance sibling/problem/data/public/instance.json  HiGHS agrees
    uv run tools/make_test_candidates.py --check                test certificates match their generator
    uv run tools/solve_reference.py --instance problem/data/public/instance.json --time-limit 300
                                                                HiGHS on the main instance (stops at "optimal" after about 34 s)

`primal_best_known.json` is the incumbent of that HiGHS run: the solution file the tool writes has
the same open set and the same assignment. `bound_best_known.json` was found offline and is
shipped as a certificate; no shipped tool regenerates it. Its value was checked on 2026-11-28 by a
one-off column-generation run (restricted Dantzig-Wolfe master LP, columns priced by the same
knapsack) that is not shipped as a tool either: the master LP's optimal value is 61017.103, and
that run's own final duals, floored to thousandths, certify 61017.066, within 0.004 of the shipped
61017.070. No second MILP solver was run on this instance.

Measured on a 24-core Windows desktop. HiGHS's run time depends on the machine and the version;
on this instance a plain solve finishes in about half a minute (34 s alone, 43 s with a second
solve running beside it), so the solver's optimality claim is cheap to repeat. It remains a claim:
what the two certificate formats establish is the certified gap of 293.
