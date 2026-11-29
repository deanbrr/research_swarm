# Verifying optimization results

An optimization claim has two halves, and they are not equally easy to check.

- "This solution is feasible and costs X" can be checked completely and cheaply: substitute it
  into the constraints and the objective.
- "Nothing better exists" needs a proof: a bound.

The functions are in `scripts/swarmlab/opt_verify.py`, callable from the command line
(`swarm stats list`). The principle throughout: **every claim is re-derived by code that shares
nothing with whatever produced it**, and a certificate from an untrusted source may be weak but
can never be made to prove something false.

## The evidence ladder

| level | evidence | what it establishes | how it fails |
|---|---|---|---|
| L0 | "the solver said optimal" | nothing | - |
| L1 | a solution file, with feasibility rechecked per constraint family after rounding integer variables, and the objective recomputed (`round_then_check`, `recompute_objective`) | a valid solution and its true cost: an upper bound for a minimisation | the checker itself misreads the problem |
| L2 | a solver's bound or status, ideally reproduced by a second solver | a bound up to solver tolerances | both solvers were given the same wrong model |
| L3 | a certificate anyone can check: dual multipliers (`dual_bound_lp`), a Farkas ray (`farkas_infeasibility_check`), a dual function value (`qp_dual_bound`), an exact Lagrangian bound | a bound that holds for any multipliers; wrong ones only weaken it | none, if the checker is right and exact arithmetic is used where it matters |
| L4 | a machine-checked proof log | optimality with no numerical tolerance | not available from ordinary solver installs |

A swarm's blackboard should carry L1 and L3 evidence: the solution, the recomputed objective, the
residual table, the bound and its multipliers. Never "the optimum is about X".

## How these results go wrong

| failure | what it looks like | what catches it |
|---|---|---|
| Infeasible within tolerance | A solver accepts a point inside its feasibility and integrality tolerances. With a large big-M, a binary at 1e-7 can "open" a facility for free: a reported optimum of 0.0045 where the true optimum is 1000. | Round integer variables first, then recheck every row; never accept a status flag. |
| A different problem | A modelling shortcut that drops or weakens a constraint. Two solvers agreeing on the wrong model prove nothing. | A checker written from the problem statement, not from the model; a skeptic with the `feasibility` lens rechecking families by hand. |
| Inconsistent gaps | Solvers define the relative gap differently, and "optimal" means within a default tolerance. | One fixed formula, computed by the host from the checked objective and the checked bound (`gap`). |
| Checker exploitation | Search finds what the scorer cannot see: floating-point slack, a degenerate point, an unpenalised timeout. | Exact arithmetic for integer data; every failure state maps to "invalid", never to a default score; a solution-file contract, so candidate code is never run inside the evaluator. |
| Tuned to the instances | A heuristic that excels on the instances it was developed on and nowhere else. | Fresh instances for confirmation; paired comparison on the same instances (`paired_instance_test`). |
| Optimising noise | With estimated inputs, the optimiser picks the solution whose estimate is most over-optimistic. The best of 10 equally good alternatives disappoints by about 1.5 standard deviations (`selection_inflation`). | Out-of-sample evaluation on independent scenarios; a comparison with a naive rule (equal weights often survive where "optimal" weights do not). |
| A sample-average optimum | The in-sample value of a stochastic program is optimistically biased. | An independent-sample estimate and a gap interval from batch replications (`mak_morton_wood_interval`). |

## Exact regime: one instance, closing the gap from both sides

When a candidate is a solution to one instance, the kit's exact regime applies: a challenger is
released when the independent checker accepts it and its recomputed objective is strictly better.
There is no sampling noise, so there is no multiple-testing problem and no vault.

The facility-location example shows the pattern worth copying. It has two scored splits:

- `primal`: the candidate is a solution; the score is minus its cost.
- `bound`: the candidate is a vector of Lagrange multipliers; the evaluator solves the inner
  problems exactly in integer arithmetic and the score is the resulting lower bound. Any vector
  gives a valid bound.

Groups can then work both sides: construction and local search for solutions, relaxation and
subgradient methods for bounds. Each side informs the other (multipliers suggest which facilities
to open; an incumbent sets the step size), which is the kind of exchange that moves information
no single line of work had. The certificate reports the gap between the best checked solution
and the best checked bound, and the evidence level it rests on.

## Statistical regime: a heuristic across instances

When the candidate is a solver or heuristic judged over many instances, units are instances and
the statistical regime applies: a dev set, a selection set, fresh confirmation instances
(generated with unused seeds; they are effectively unlimited) and a vault. Use `gate.se: "iid"`
if instances are independent draws and set `gate.require_wilcoxon: true` so a few instances
cannot carry the mean. Add health gates that feasibility is 100% and timeouts are zero: a
heuristic that is fast because it returns nothing on hard instances has not improved.

On the choice of `gate.se`: independently drawn instances have no order and no persistence, and
on independent units the `iid` test at a nominal 5% released 4.9% of the time with no true gain
(250 units, 4,000 simulated slices). `ewc`, the contract's default, is built for time-ordered
units; its allowance for persistence reads the order of the units, which means nothing here.
If instances come in families (one base instance perturbed, one generator setting), they are
not independent: have the evaluator return the family as `unit_clusters` and use `cluster`,
which needs at least eight families and runs no test with fewer. An instance on which a
candidate returns no score cannot be dropped from the comparison: a candidate scored on other
instances than the baseline fails the health rule `units_scored`.

Useful summaries: performance profiles (`performance_profile`), the shifted geometric mean of
runtimes (`shifted_geometric_mean`), and the primal integral (`primal_integral`) for how quickly
good solutions are found.

## Designing an optimization evaluator

- Candidates are data: a JSON solution file with indices and integers. Validate the schema,
  ranges and types before anything else.
- Recheck every constraint family from the instance data and report the worst violation per
  family; recompute the objective from the solution. Use integers or fractions when the data
  allow it.
- If candidates are programs, run each in its own process with a time limit, kill the whole
  process tree on timeout, record the wall time outside the candidate, and parse only its output
  file.
- Pin threads and seeds for anything that must replay; parallel solvers return different optimal
  solutions on different runs.
- Report in `PROBLEM.md` what the evaluator does not model.

## Limits

Interval and sum-of-squares certificates for global optimization are not implemented. Process
isolation here is a time limit and a process-tree kill, not a sandbox. For black-box or nonconvex
problems with no bound available the certificate says "no certified bound": the evidence is a
checked solution plus equal-budget baselines, and that is all it is.
