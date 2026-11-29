# Facility location with a certified gap

## The decision

A distributor has `m` candidate facilities and `n` customers. It must choose which facilities to
open and which open facility serves each customer.

* Every customer is served by **exactly one** facility (single sourcing: a customer's demand cannot
  be split).
* The demand served by a facility cannot exceed its capacity.
* Opening facility `i` costs `f_i`. Serving customer `j` from facility `i` costs `c_ij`.

Minimise the total cost:

    minimise    sum_i f_i y_i  +  sum_i sum_j c_ij x_ij
    subject to  sum_i x_ij = 1            for every customer j      (assignment)
                x_ij <= y_i               for every i, j            (linking)
                sum_j d_j x_ij <= s_i     for every facility i      (capacity)
                x_ij, y_i in {0, 1}

Every number in the instance is an integer, so every check is exact. There are no tolerances: one
unit over a capacity is infeasible.

## The data

One file, `instance.json`, in the public data directory:

| key | meaning |
|---|---|
| `m`, `n` | number of facilities and customers |
| `fixed_cost` | `f_i`, length `m` |
| `capacity` | `s_i`, length `m` |
| `demand` | `d_j`, length `n` |
| `assign_cost` | `c_ij`, `m` rows of `n` entries: `assign_cost[i][j]` is the cost of serving customer `j` from facility `i` |
| `facility_xy`, `customer_xy` | the points on a 1000 x 1000 grid from which the costs were built (for your insight; the checker does not use them) |

Indices start at 0. The assignment cost is the distance between the two points (rounded down)
times the customer's demand, divided by 10 and rounded. Fixed costs grow with the square root of
capacity.

## What the swarm is asked to produce

Not a number: **two certificates**, each of which the frozen evaluator checks by itself.

1. **A solution** (split `primal`). You submit which facilities are open and where each customer
   goes. The evaluator re-checks feasibility and recomputes the cost. The score is minus the cost,
   so a valid score is a proven *upper* bound on the optimal cost.

2. **A bound certificate** (split `bound`). You submit one Lagrange multiplier `u_j` per customer.
   The evaluator computes, exactly,

       L(u) = sum_j u_j + sum_i min(0, f_i + v_i(u))
       v_i(u) = min over sets S of customers with sum_{j in S} d_j <= s_i  of  sum_{j in S} (c_ij - u_j)

   and that is the score. `L(u)` is a *lower* bound on the optimal cost for every `u` whatsoever
   (it is the value of the problem with the assignment constraints priced into the objective instead
   of enforced). A badly chosen `u` gives a weak bound; it cannot give a false one.

The quantity that matters is the **certified gap**: the best verified cost minus the best verified
bound. The optimal cost lies between the two. Because the data are integers the optimal cost is an
integer, so a bound of 1234.2 certifies 1235; the evaluator reports that rounded-up value as
`bound_ceil`.

    certified gap = best cost - best bound_ceil          relative gap = certified gap / best cost

A lower cost with no bound is an unproven claim that it is good. A bound with no solution is a
claim about a problem nobody has solved. The swarm needs groups working on both sides.

## Scoring commands

`SW` is the command prefix from your prompt.

    SW eval --candidate <solution.json>    --split primal --seat <you> --round <r> --stage <stage>
    SW eval --candidate <multipliers.json> --split bound  --seat <you> --round <r> --stage <stage>

Both splits are open: you get the exact score, metrics and diagnostics every time, and there is no
limit on looks. The file formats, the exact acceptance rules and the diagnostics are in the
candidate interface document.

The release gate acts on the `primal` split only: a challenger replaces the champion when it is
feasible and strictly cheaper. Bounds never go through the gate. They are evidence: post each
improved bound as a `result` message backed by its evaluation id, so that the digest can state the
certified gap and who closed which side of it.

## Ground rules

* How you find a certificate is your business: constructive heuristics, local search, a MILP
  solver, subgradient or bundle methods, decomposition. What you submit is data, never code.
* Nothing you write into a certificate about its own quality is read. Costs and bounds are always
  recomputed.
* A solver's "optimal" or "gap 0" message is not evidence here. Its solution becomes evidence when
  the evaluator accepts it; its bound becomes evidence only if you can express it as multipliers
  the evaluator accepts.
* A result that says "infeasible" names the violated family and the worst violation. Post
  instructive rejections as dead ends: a formulation shortcut that produces infeasible solutions is
  worth knowing about.
* The problem directory also holds material for the human operator: `README.md`, `ANSWER_KEY.md`,
  every `candidates_for_testing/` directory, `tools/`, `tests/`, and other instances of the same
  problem. None of it is part of the problem. Read only this file, the candidate interface and the
  public data directory you were given.
