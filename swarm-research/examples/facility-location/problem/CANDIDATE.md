# Candidate interface: facility location

A candidate is **one JSON file**. It is data. There is no code to lint and nothing in it is
executed. Which keys are read depends on the split you score it on; a file may carry both
certificates, and each split reads only its own keys (the others are listed back to you as
`ignored_keys`).

Limits: UTF-8, at most 1 MB, no `NaN` or `Infinity`, no key repeated within an object.

## Split `primal`: a solution

```json
{"open": [2, 5, 11], "assign": [5, 2, 2, 11, 5]}
```

| key | type | meaning |
|---|---|---|
| `open` | list of integers | the facilities that are open, each at most once, in any order |
| `assign` | list of `n` integers | `assign[j]` is the facility that serves customer `j` |

Acceptance rules, checked in this order. Indices start at 0.

| family | rule | reported as |
|---|---|---|
| `format` | the file is a JSON object with lists `open` and `assign`; `open` has no repeated facility; `assign` has no more than `n` entries | `malformed` |
| `integrality` | every entry is a JSON integer literal. `3.0`, `"3"`, `true` and `[3]` are not | `malformed` |
| `index_range` | every entry is in `0 .. m-1`. `-1` is not the last facility | `malformed` |
| `assignment` | every customer has exactly one facility: `assign` has `n` entries and none is `null` | `infeasible` |
| `linking` | every customer's facility is in `open` | `infeasible` |
| `capacity` | for every facility, the demand assigned to it is at most its capacity | `infeasible` |

The first four are checked together; `linking` and `capacity` are checked (together) only when the
first four hold. If anything fails the result is `valid: false` and `error` lists every violated
family in square brackets with the number of violated rows, the worst violation and the worst row:

    infeasible: [capacity] 1 of 30 rows violated, worst violation 1 (facility 7: load 251 > capacity 250)

There is no tolerance and no rounding. A capacity exceeded by one unit is a rejected solution.

When the solution is accepted:

* `score = -cost`, with `cost = sum of f_i over open + sum of c[assign[j]][j] over customers`,
  computed in integers. An open facility with no customer is allowed and is paid for.
* metrics: `cost`, `fixed_cost`, `assignment_cost`, `n_open`, `n_open_unused`, `min_slack`.
* diagnostics: `load` and `slack` per facility, `open` (sorted), `open_unused`, the family table,
  `solution_sha256` (a fingerprint of the solution itself, independent of the file's layout: two
  files with the same fingerprint are the same solution), `instance_sha256`.

## Split `bound`: Lagrange multipliers

```json
{"u": [412.5, 0, 133.071, 86, 0.25]}
```

| key | type | meaning |
|---|---|---|
| `u` | list of `n` numbers | `u[j]` is the multiplier of customer `j`'s assignment constraint; any sign |

The evaluator computes

    L(u) = sum_j u_j + sum_i min(0, f_i + v_i(u))
    v_i(u) = min { sum_{j in S} (c_ij - u_j) : S a set of customers with sum_{j in S} d_j <= s_i }

solving each `v_i` as a 0/1 knapsack by integer dynamic programming. `score = L(u)`.

Exactly how your numbers are read:

* each `u[j]` is read as the exact decimal you wrote and **floored to three decimals**
  (`1.0019` becomes `1.001`, `-0.0005` becomes `-0.001`). The floored vector is the one that is
  scored. To be scored on exactly the vector you intend, write at most three decimals;
* entries must be numbers (not strings, booleans or `null`) with `|u[j]| <= 1e9`, and there must be
  exactly `n` of them. Anything else is `valid: false` with family `format` or `magnitude`;
* the score is exact: it is an integer number of thousandths, reported as a float rounded down.

Every accepted vector gives a valid lower bound. There is nothing to cheat: the only way to raise
the score is to find better multipliers.

When the vector is accepted:

* metrics: `bound` (the score), `bound_ceil` (the bound rounded up to an integer, valid because the
  optimal cost is an integer), `n_priced_open`, `n_uncovered`, `n_overcovered`, `subgradient_norm2`;
* diagnostics, all in exact integers scaled by `scale = 1000`: `bound_scaled`, `sum_u_scaled`,
  `reduced_cost_scaled[i] = 1000 * (f_i + v_i(u))`, `priced_open` (facilities with negative reduced
  cost), and `coverage[j]`, the number of priced-open facilities whose knapsack took customer `j`.
  `1 - coverage[j]` is a subgradient of `L` at `u`. If every coverage is 1, the knapsack solutions
  form a feasible solution whose cost equals the bound, which proves it optimal.

## What you may use

Anything, offline, in your seat directory: the instance is public and complete. The evaluator is
the only source of scores; it re-derives everything from the instance and trusts nothing in the
file. Each evaluation takes well under a second.

## Common mistakes

* writing indices as floats (`3.0`) because they came out of a solver's variable values: round and
  convert to integers yourself, then check capacities again, because rounding can break them;
* listing in `open` only some of the facilities that `assign` uses;
* 1-based indices;
* submitting multipliers with the opposite sign convention: the result is a valid bound and a
  useless one (usually negative).
