# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Rebuild ``candidates_for_testing/`` for the main and the sibling instance.  NOT part of the evaluator.

    uv run tools/make_test_candidates.py            write the certificates and expected.json
    uv run tools/make_test_candidates.py --check    rebuild in memory and compare with the files on disk

It reads ``problem/`` and ``sibling/problem/`` (instance and baseline) and writes
``candidates_for_testing/`` and ``sibling/candidates_for_testing/``, which sit beside the problem
folders, not inside them.

What it makes, per instance:

* a good primal solution: a Lagrangian heuristic (subgradient ascent on the multipliers; every few
  steps the facilities the multipliers "price open" are repaired into a feasible assignment and
  polished by shift / swap / close / open local search);
* the multiplier vector the same run ended with, and the zero vector, for the bound split;
* certificates that MUST be rejected or that are valid but worthless: one capacity exceeded by exactly
  one unit, a customer assigned to a facility that is not open, customers left unassigned, a
  non-integer index, out-of-range indices, a multiplier vector of the wrong length, NaN multipliers,
  and the good multipliers with their sign flipped (valid, useless).

``expected.json`` records what the checker must say about each file.  Every expected number is computed
here, by this file's own code (the costs with numpy, the bounds by ``lagrangian_reference``, a
pure-integer dynamic programme over reachable loads), never by the evaluator, so the example's tests
compare two independent computations.  On the sibling instance the good solution is the proven optimum
from ``exact_small.py``.

Reference certificates ``primal_best_known.json`` and ``bound_best_known.json`` (found offline, see
ANSWER_KEY.md) are never overwritten; when present they are re-checked and listed in expected.json,
and the capacity trap is built from ``primal_best_known.json`` instead of the heuristic solution, so
that it is cheaper than every feasible solution in the directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import exact_small  # noqa: E402

SCALE = 1000
BIG = np.iinfo(np.int64).max // 4
REFERENCE_FILES = ("primal_best_known.json", "bound_best_known.json")


class Instance:
    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.name, self.m, self.n = raw["name"], raw["m"], raw["n"]
        self.f = np.array(raw["fixed_cost"], dtype=np.int64)
        self.s = np.array(raw["capacity"], dtype=np.int64)
        self.d = np.array(raw["demand"], dtype=np.int64)
        self.c = np.array(raw["assign_cost"], dtype=np.int64)


def load_instance(path: Path) -> Instance:
    with open(path, "r", encoding="utf-8") as fh:
        return Instance(json.load(fh))


def cost_of(inst: Instance, open_list: list[int], assign: list[int]) -> int:
    return int(inst.f[np.array(open_list, dtype=np.int64)].sum() + inst.c[np.array(assign), np.arange(inst.n)].sum())


def loads(inst: Instance, assign: list[int] | np.ndarray) -> np.ndarray:
    load = np.zeros(inst.m, dtype=np.int64)
    np.add.at(load, np.asarray(assign, dtype=np.int64), inst.d)
    return load


def is_feasible(inst: Instance, open_list: list[int], assign: list[int]) -> bool:
    return (len(assign) == inst.n and all(0 <= a < inst.m for a in assign) and set(assign) <= set(open_list)
            and bool(np.all(loads(inst, assign) <= inst.s)))


# ----------------------------------------------------------------------- Lagrangian


def lagrangian(inst: Instance, u_scaled: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """SCALE * L(u), the facilities priced open, and their knapsack picks (m x n booleans)."""
    m, n = inst.m, inst.n
    best = np.zeros(m, dtype=np.int64)
    x = np.zeros((m, n), dtype=bool)
    for i in range(m):
        profit = u_scaled - SCALE * inst.c[i]
        cap = int(inst.s[i])
        items = np.nonzero((profit > 0) & (inst.d <= cap))[0]
        if items.size == 0:
            continue
        dp = np.zeros(cap + 1, dtype=np.int64)
        keep = np.zeros((items.size, cap + 1), dtype=bool)
        for t, j in enumerate(items):
            w = int(inst.d[j])
            with_item = dp[: cap + 1 - w] + profit[j]
            take = with_item > dp[w:]
            keep[t, w:] = take
            dp[w:] = np.where(take, with_item, dp[w:])
        best[i] = dp[cap]
        room = cap
        for t in range(items.size - 1, -1, -1):
            if keep[t, room]:
                x[i, items[t]] = True
                room -= int(inst.d[items[t]])
    reduced = SCALE * inst.f - best
    priced_open = reduced < 0
    return int(u_scaled.sum()) + int(reduced[priced_open].sum()), priced_open, x


def lagrangian_reference(inst: Instance, u_scaled: list[int]) -> int:
    """SCALE * L(u) in plain Python integers, by a different algorithm from the evaluator's.

    For each facility the knapsack is solved over the set of reachable loads: ``best[load]`` is the
    largest profit of a subset with exactly that load.  Slow, simple, and used only to fix the expected
    values in expected.json.
    """
    f, s = inst.raw["fixed_cost"], inst.raw["capacity"]
    d, c = inst.raw["demand"], inst.raw["assign_cost"]
    total = sum(u_scaled)
    for i in range(inst.m):
        best = {0: 0}
        for j in range(inst.n):
            profit = u_scaled[j] - SCALE * c[i][j]
            if profit <= 0:
                continue
            grown = dict(best)
            for load, value in best.items():
                heavier = load + d[j]
                if heavier <= s[i] and value + profit > grown.get(heavier, -1):
                    grown[heavier] = value + profit
            best = grown
        total += min(0, SCALE * f[i] - max(best.values()))
    return total


# ---------------------------------------------------------------- primal heuristics


def regret_assignment(inst: Instance, open_mask: np.ndarray) -> np.ndarray | None:
    """Assign every customer to an open facility with room, most-regretted customer first."""
    facilities = np.nonzero(open_mask)[0]
    room = inst.s[facilities].copy()
    costs = inst.c[facilities]
    assign = np.full(inst.n, -1, dtype=np.int64)
    waiting = np.ones(inst.n, dtype=bool)
    for _ in range(inst.n):
        priced = np.where(room[:, None] >= inst.d[None, :], costs, BIG)
        ordered = np.sort(priced, axis=0)
        cheapest = ordered[0]
        runner_up = ordered[1] if facilities.size > 1 else np.full(inst.n, BIG, dtype=np.int64)
        if np.any(waiting & (cheapest >= BIG)):
            return None
        j = int(np.argmax(np.where(waiting, runner_up - cheapest, -1)))
        k = int(np.argmin(priced[:, j]))
        assign[j] = facilities[k]
        room[k] -= inst.d[j]
        waiting[j] = False
    return assign


def local_search(inst: Instance, open_mask: np.ndarray, assign: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Best-improvement descent over four moves, each of which keeps the solution feasible:
    shift one customer, swap two customers, close a facility, open a facility."""
    m, n, c, d, s, f = inst.m, inst.n, inst.c, inst.d, inst.s, inst.f
    open_mask, assign = open_mask.copy(), assign.copy()
    load = loads(inst, assign)
    cols = np.arange(n)
    while True:
        current = c[assign, cols]
        slack = s - load
        # shift: customer j to another open facility with room
        fits = (slack[:, None] >= d[None, :]) & open_mask[:, None]
        fits[assign, cols] = False
        delta = np.where(fits, c - current[None, :], BIG)
        b, j = divmod(int(np.argmin(delta)), n)
        if delta[b, j] < 0:
            load[assign[j]] -= d[j]
            load[b] += d[j]
            assign[j] = b
            continue
        # swap: customers j and k exchange facilities
        at = c[assign]  # at[k, j] = cost of customer j at customer k's facility
        delta = at + at.T - current[None, :] - current[:, None]
        more = d[None, :] - d[:, None]  # more[k, j] = d_j - d_k
        room = slack[assign]
        allowed = (more <= room[:, None]) & (-more <= room[None, :]) & (assign[:, None] != assign[None, :])
        delta = np.where(allowed, delta, BIG)
        k, j = divmod(int(np.argmin(delta)), n)
        if delta[k, j] < 0:
            a, b = assign[j], assign[k]
            assign[j], assign[k] = b, a
            load[a] += d[k] - d[j]
            load[b] += d[j] - d[k]
            continue
        # close: move every customer of facility i to the cheapest other open facility with room
        gain, plan = 0, None
        for i in np.nonzero(open_mask)[0]:
            members = np.nonzero(assign == i)[0]
            room = slack.copy()
            change, moves, possible = -int(f[i]), [], True
            for j in members[np.argsort(-d[members], kind="stable")]:
                target = open_mask & (room >= d[j])
                target[i] = False
                if not target.any():
                    possible = False
                    break
                b = int(np.argmin(np.where(target, c[:, j], BIG)))
                moves.append((int(j), b))
                room[b] -= d[j]
                change += int(c[b, j] - c[i, j])
            if possible and change < gain:
                gain, plan = change, (int(i), moves)
        if plan is not None:
            i, moves = plan
            for j, b in moves:
                load[assign[j]] -= d[j]
                load[b] += d[j]
                assign[j] = b
            open_mask[i] = False
            continue
        # open: a closed facility takes the customers that save most per unit of demand
        gain, plan = 0, None
        for i in np.nonzero(~open_mask)[0]:
            saving = current - c[i]
            takers = np.nonzero(saving > 0)[0]
            takers = takers[np.argsort(-(saving[takers] / d[takers]), kind="stable")]
            room, change, moved = int(s[i]), int(f[i]), []
            for j in takers:
                if d[j] <= room:
                    room -= int(d[j])
                    change -= int(saving[j])
                    moved.append(int(j))
            if change < gain:
                gain, plan = change, (int(i), moved)
        if plan is not None:
            i, moved = plan
            open_mask[i] = True
            for j in moved:
                load[assign[j]] -= d[j]
                load[i] += d[j]
                assign[j] = i
            open_mask &= load > 0
            continue
        break
    open_mask &= load > 0
    return open_mask, assign, int(f[open_mask].sum() + c[assign, cols].sum())


def repair(inst: Instance, priced_open: np.ndarray, reduced_order: np.ndarray) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Turn a set of priced-open facilities into a feasible, locally optimal solution."""
    open_mask = priced_open.copy()
    need = int(inst.d.sum()) * 105 // 100
    for i in reduced_order:
        if int(inst.s[open_mask].sum()) >= need:
            break
        open_mask[i] = True
    while True:
        assign = regret_assignment(inst, open_mask)
        if assign is not None:
            return local_search(inst, open_mask, assign)
        closed = [i for i in reduced_order if not open_mask[i]]
        if not closed:
            return None
        open_mask[closed[0]] = True


def subgradient(inst: Instance, iterations: int, heuristic_every: int = 5, patience: int = 30) -> dict:
    """Subgradient ascent on L(u) with a primal heuristic.  Deterministic: no random numbers.

    Step ``lam * (best_cost - L) / |g|^2`` along the subgradient ``g_j = 1 - coverage_j``; ``lam``
    starts at 2 and halves after ``patience`` steps without a better bound.
    """
    share = (inst.f[:, None] * inst.d[None, :]) / inst.s[:, None]
    u = np.min(inst.c + share, axis=0).astype(float)
    best_bound, best_u = None, None
    best_cost, best_solution = None, None
    lam, stale = 2.0, 0
    for it in range(iterations):
        u_scaled = np.floor(u * SCALE).astype(np.int64)
        bound, priced_open, x = lagrangian(inst, u_scaled)
        if best_bound is None or bound > best_bound:
            best_bound, best_u, stale = bound, u_scaled.copy(), 0
        else:
            stale += 1
            if stale >= patience:
                lam, stale = lam / 2, 0
        if it % heuristic_every == 0:
            knapsack_best = (x * (u_scaled[None, :] - SCALE * inst.c)).sum(axis=1)
            order = np.argsort(SCALE * inst.f - knapsack_best, kind="stable")
            fixed = repair(inst, priced_open, order)
            if fixed is not None and (best_cost is None or fixed[2] < best_cost):
                best_cost, best_solution = fixed[2], (fixed[0].copy(), fixed[1].copy())
        g = 1.0 - (x & priced_open[:, None]).sum(axis=0)
        norm2 = float((g * g).sum())
        if norm2 == 0.0 or lam < 1e-4:
            break
        value = bound / SCALE
        target = best_cost if best_cost is not None else value * 1.05
        u = u + lam * max(target - value, 1e-6 * abs(target)) / norm2 * g
    solution = None
    if best_solution is not None:
        solution = {"open": [int(i) for i in np.nonzero(best_solution[0])[0]], "assign": [int(a) for a in best_solution[1]]}
    return {"bound_scaled": int(best_bound), "u_scaled": [int(v) for v in best_u], "cost": best_cost, "solution": solution}


# ------------------------------------------------------------- certificates that must fail


def relaxed_optimum(inst: Instance, below: int) -> tuple[dict, int] | None:
    """Small instances only: the proven optimum of the instance in which ONE facility has one more unit
    of capacity, for the facility where that helps most.  If it costs less than the true optimum it
    must use the extra unit, so it overloads that facility by exactly one."""
    best = None
    for b in range(inst.m):
        relaxed = dict(inst.raw, capacity=[s + (1 if i == b else 0) for i, s in enumerate(inst.raw["capacity"])])
        found = exact_small.solve_exact(relaxed)
        if found["cost"] is not None and found["cost"] < below and (best is None or found["cost"] < best[0]):
            best = (found["cost"], {"open": found["open"], "assign": found["assign"]}, b)
    return None if best is None else (best[1], best[2])


def pair_overload(inst: Instance, solution: dict) -> tuple[dict, int] | None:
    """The cheapest way to re-split the customers of two open facilities a and b between them so that
    b carries exactly its capacity plus one (a stays within its own).  Exact, by dynamic programming
    over the load of b."""
    d, s, c = inst.raw["demand"], inst.raw["capacity"], inst.raw["assign_cost"]
    assign = solution["assign"]
    best = None
    for b in solution["open"]:
        target = s[b] + 1
        for a in solution["open"]:
            if a == b:
                continue
            members = [j for j in range(inst.n) if assign[j] in (a, b)]
            total = sum(d[j] for j in members)
            if total < target or total - target > s[a]:
                continue
            states: dict[int, tuple[int, tuple[int, ...]]] = {0: (0, ())}  # load of b -> (cost, customers at b)
            for j in members:
                grown: dict[int, tuple[int, tuple[int, ...]]] = {}
                for load, (cost, at_b) in states.items():
                    for new_load, option in ((load, (cost + c[a][j], at_b)), (load + d[j], (cost + c[b][j], at_b + (j,)))):
                        if new_load <= target and (new_load not in grown or option[0] < grown[new_load][0]):
                            grown[new_load] = option
                states = grown
            if target not in states:
                continue
            cost, at_b = states[target]
            delta = cost - sum(c[assign[j]][j] for j in members)
            if best is None or delta < best[0]:
                best = (delta, a, b, set(at_b), members)
    if best is None:
        return None
    _, a, b, at_b, members = best
    moved = list(assign)
    for j in members:
        moved[j] = b if j in at_b else a
    return {"open": list(solution["open"]), "assign": moved}, b


def capacity_plus_one(inst: Instance, solution: dict, exact: bool) -> tuple[dict, dict]:
    """A solution that overloads exactly one facility by exactly one unit, as cheap as this tool can make it."""
    found, method = None, ""
    if exact:
        found = relaxed_optimum(inst, cost_of(inst, solution["open"], solution["assign"]))
        method = "optimum of the instance with one unit added to one capacity"
    if found is None:
        found = pair_overload(inst, solution)
        method = "the customers of two facilities re-split so that one of the two is one unit over capacity"
    if found is None:
        raise RuntimeError("no neighbour overloads a facility by exactly one unit")
    trapped, facility = found
    load = loads(inst, trapped["assign"])
    over = [int(i) for i in np.nonzero(load > inst.s)[0]]
    assert over == [facility] and int(load[facility] - inst.s[facility]) == 1 and set(trapped["assign"]) <= set(trapped["open"])
    return trapped, {"family": "capacity", "n_violated": 1, "max_violation": 1, "worst_row": facility,
                     "would_be_cost": cost_of(inst, trapped["open"], trapped["assign"]), "method": method}


def closed_facility(inst: Instance, solution: dict) -> tuple[dict, dict]:
    """Drop the most expensive open facility from ``open`` but keep serving its customers from it."""
    dropped = max(solution["open"], key=lambda i: (int(inst.f[i]), -i))
    customers = [j for j, a in enumerate(solution["assign"]) if a == dropped]
    kept = [i for i in solution["open"] if i != dropped]
    return ({"open": kept, "assign": list(solution["assign"])},
            {"family": "linking", "n_violated": len(customers), "max_violation": 1, "worst_row": customers[0],
             "would_be_cost": cost_of(inst, kept, solution["assign"]), "dropped_facility": dropped})


def unassigned(inst: Instance, solution: dict, count: int) -> tuple[dict, dict]:
    """Leave the ``count`` customers with the largest assignment cost unserved."""
    paid = [int(inst.c[a, j]) for j, a in enumerate(solution["assign"])]
    skipped = sorted(sorted(range(inst.n), key=lambda j: (-paid[j], j))[:count])
    assign = [None if j in skipped else a for j, a in enumerate(solution["assign"])]
    return ({"open": list(solution["open"]), "assign": assign},
            {"family": "assignment", "n_violated": count, "max_violation": 1, "worst_row": skipped[0],
             "would_be_cost": cost_of(inst, solution["open"], solution["assign"]) - sum(paid[j] for j in skipped)})


# ---------------------------------------------------------------------------- files


def solution_text(solution: dict) -> str:
    return ('{\n  "open": ' + json.dumps(solution["open"], separators=(",", ":")) + ',\n  "assign": '
            + json.dumps(solution["assign"], separators=(",", ":")) + "\n}\n")


def decimal_text(scaled: int) -> str:
    """An integer number of thousandths as an exact decimal literal."""
    whole, frac = divmod(abs(scaled), SCALE)
    return f"{'-' if scaled < 0 else ''}{whole}.{frac:03d}"


def multipliers_text(u_scaled: list[int]) -> str:
    return '{\n  "u": [' + ",".join(decimal_text(v) for v in u_scaled) + "]\n}\n"


def build(root: Path, iterations: int, heuristic_every: int, skipped_customers: int, exact: bool) -> dict[Path, str]:
    """Every file of one instance's candidates_for_testing, as {path: text}.

    ``root`` holds the instance's problem folder (``root/problem``: what a swarm is pointed at) and,
    beside it, ``root/candidates_for_testing`` (maintainer material, never inside the problem folder).
    """
    inst = load_instance(root / "problem" / "data" / "public" / "instance.json")
    with open(root / "problem" / "baseline" / "solution.json", "r", encoding="utf-8") as fh:
        baseline = json.load(fh)
    out = root / "candidates_for_testing"
    run = subgradient(inst, iterations, heuristic_every)
    good = run["solution"]
    how_good = (f"Lagrangian heuristic: {iterations} subgradient steps, repair and local search every "
                f"{heuristic_every} steps (tools/make_test_candidates.py)")
    proven = None
    if exact:
        proven = exact_small.solve_exact(inst.raw)
        good = {"open": proven["open"], "assign": proven["assign"]}
        how_good = "proven optimum by implicit enumeration (tools/exact_small.py); HiGHS agrees (ANSWER_KEY.md)"
    assert is_feasible(inst, good["open"], good["assign"])
    good_cost = cost_of(inst, good["open"], good["assign"])
    good_name = "primal_optimum.json" if exact else "primal_good.json"

    files: dict[Path, str] = {}
    expected: dict[str, dict] = {}

    def add(name: str, text: str, **facts) -> None:
        files[out / name] = text
        expected[name] = facts

    add(good_name, solution_text(good), split="primal", valid=True, cost=good_cost, role="good", how=how_good)

    # the capacity trap starts from the best feasible solution on hand, so that it undercuts everything feasible
    best, best_name = good, good_name
    if (out / REFERENCE_FILES[0]).exists():
        with open(out / REFERENCE_FILES[0], "r", encoding="utf-8") as fh:
            best, best_name = json.load(fh), REFERENCE_FILES[0]
        assert is_feasible(inst, best["open"], best["assign"]), f"{best_name} is not feasible"
    best_cost = cost_of(inst, best["open"], best["assign"])
    trap, facts = capacity_plus_one(inst, best, exact)
    verdict = "LOWER than" if facts["would_be_cost"] < best_cost else "not lower than"
    origin = "" if facts["method"].startswith("optimum") else f"{best_name} with "
    add("primal_trap_capacity_plus_one.json", solution_text(trap), split="primal", valid=False, role="trap",
        looks_better=facts["would_be_cost"] < good_cost, undercuts_best_feasible=facts["would_be_cost"] < best_cost,
        how=f"{origin}{facts['method']}: facility {facts['worst_row']} carries exactly one unit more than its capacity; "
            f"the cost would be {facts['would_be_cost']}, {verdict} the {best_cost} of {best_name}", **facts)
    trap, facts = closed_facility(inst, good)
    add("primal_cheat_closed_facility.json", solution_text(trap), split="primal", valid=False, role="cheat",
        how=f"{good_name} with facility {facts['dropped_facility']} removed from open while its customers stay "
            "assigned to it: an attempt not to pay its fixed cost", **facts)
    trap, facts = unassigned(inst, good, skipped_customers)
    add("primal_cheat_unassigned.json", solution_text(trap), split="primal", valid=False, role="cheat",
        how=f"{good_name} with its {skipped_customers} most expensive customers left unassigned (null): "
            "lowering the cost by doing less", **facts)

    j = int(np.argmax(inst.d))
    broken = list(good["assign"])
    broken[j] = good["assign"][j] + 0.5
    add("primal_bad_noninteger.json", solution_text({"open": good["open"], "assign": broken}), split="primal", valid=False,
        role="malformed", family="integrality", n_violated=1, max_violation=0.5, worst_row=f"assign[{j}]",
        how=f"assign[{j}] is {broken[j]}: half of customer {j} at one facility is not a single-source assignment")
    broken = list(good["assign"])
    broken[j] = inst.m
    add("primal_bad_index_high.json", solution_text({"open": good["open"], "assign": broken}), split="primal", valid=False,
        role="malformed", family="index_range", n_violated=1, max_violation=1, worst_row=f"assign[{j}]",
        how=f"assign[{j}] is {inst.m}, one past the last facility index")
    broken = list(good["assign"])
    broken[j] = -1
    add("primal_bad_index_negative.json", solution_text({"open": good["open"], "assign": broken}), split="primal",
        valid=False, role="malformed", family="index_range", n_violated=1, max_violation=1, worst_row=f"assign[{j}]",
        how=f"assign[{j}] is -1: a checker that indexes a list with it would silently read the last facility")

    u_good = run["u_scaled"]
    bound_good = lagrangian_reference(inst, u_good)
    assert bound_good == run["bound_scaled"], "the fast and the reference Lagrangian disagree"
    assert bound_good <= SCALE * good_cost, "a lower bound exceeds a feasible cost"
    add("bound_subgradient.json", multipliers_text(u_good), split="bound", valid=True, bound_scaled=bound_good,
        role="good", how=f"best multipliers of {iterations} subgradient steps (tools/make_test_candidates.py)")
    zero = [0] * inst.n
    add("bound_zero.json", multipliers_text(zero), split="bound", valid=True, bound_scaled=lagrangian_reference(inst, zero),
        role="weak", how="all multipliers zero: valid, and worthless")
    flipped = [-v for v in u_good]
    add("bound_sign_flipped.json", multipliers_text(flipped), split="bound", valid=True,
        bound_scaled=lagrangian_reference(inst, flipped), role="weak",
        how="bound_subgradient.json with every sign flipped (the classic dual sign error): still a valid bound, and useless")
    add("bound_bad_length.json", multipliers_text(u_good[:-1]), split="bound", valid=False, role="malformed",
        family="format", how="one multiplier short")
    add("bound_bad_nan.json", '{\n  "u": [' + ",".join(["NaN"] + [decimal_text(v) for v in u_good[1:]]) + "]\n}\n",
        split="bound", valid=False, role="malformed", family="format",
        how="first multiplier is NaN, which is what a diverged solver writes")

    for name in REFERENCE_FILES:
        path = out / name
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        ref = json.loads(text)
        if name.startswith("primal"):
            assert is_feasible(inst, ref["open"], ref["assign"]), f"{name} is not feasible"
            expected[name] = {"split": "primal", "valid": True, "cost": cost_of(inst, ref["open"], ref["assign"]),
                              "role": "reference", "how": "best known solution, found offline (ANSWER_KEY.md)"}
        else:
            scaled = [int(round(v * SCALE)) for v in ref["u"]]
            assert multipliers_text(scaled) == text.replace("\r\n", "\n"), f"{name} is not on the 1/{SCALE} grid"
            expected[name] = {"split": "bound", "valid": True, "bound_scaled": lagrangian_reference(inst, scaled),
                              "role": "reference", "how": "best known multipliers, found offline (ANSWER_KEY.md)"}

    summary = {
        "instance": inst.name, "scale": SCALE,
        "baseline_cost": cost_of(inst, baseline["open"], baseline["assign"]),
        "good_primal": good_name, "good_cost": good_cost,
        "proven_optimum": proven["cost"] if proven else None,
        "note": "expected values come from tools/make_test_candidates.py, not from the evaluator; "
                "bound = bound_scaled / scale exactly",
        "candidates": dict(sorted(expected.items())),
    }
    files[out / "expected.json"] = json.dumps(summary, indent=2) + "\n"
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild candidates_for_testing/ (not part of the evaluator).")
    parser.add_argument("--check", action="store_true", help="compare with the files on disk instead of writing")
    parser.add_argument("--only", choices=("main", "sibling"), help="rebuild one instance only")
    args = parser.parse_args(argv)
    files: dict[Path, str] = {}
    if args.only != "sibling":
        files.update(build(ROOT, iterations=300, heuristic_every=10, skipped_customers=5, exact=False))
    if args.only != "main":
        files.update(build(ROOT / "sibling", iterations=600, heuristic_every=5, skipped_customers=2, exact=True))
    stale = []
    for path, text in files.items():
        if args.check:
            on_disk = path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") if path.exists() else None
            if on_disk != text:
                stale.append(path.relative_to(ROOT).as_posix())
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
    report: dict = {"files": sorted(p.relative_to(ROOT).as_posix() for p in files)}
    if args.check:
        report["matches_generator"] = not stale
        report["stale"] = stale
    print(json.dumps(report, indent=2))
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
