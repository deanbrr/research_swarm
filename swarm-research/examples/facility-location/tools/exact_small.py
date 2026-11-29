# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Exact solver for SMALL facility-location instances.  NOT part of the evaluator.

It exists to prove the optimum of the sibling instance without trusting a MILP solver's tolerances:
plain integer arithmetic, standard library only, no floating point anywhere.

    uv run tools/exact_small.py --instance sibling/problem/data/public/instance.json [--out optimum.json]

Method (implicit enumeration, every step exact):

* enumerate every non-empty set S of facilities; S pays all of its fixed costs;
* within S, assign customers one at a time (largest demand first) by depth-first search, trying the
  facilities of S that still have room;
* cut a branch only when ``cost so far + sum over unassigned customers of their cheapest facility in S``
  is already no better than the best solution found.  That quantity is a true lower bound on every
  completion of the branch, so no solution better than the incumbent is ever discarded.

A solution that uses only part of S is found again, at its true cost, when S is exactly the set it
uses, so the minimum over all S is the optimum.  The search visits at most m^n leaves and is meant
for instances of roughly 8 facilities by 20 customers or smaller.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path


def load(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def cost_of(inst: dict, open_list: list[int], assign: list[int]) -> int:
    return sum(inst["fixed_cost"][i] for i in open_list) + sum(inst["assign_cost"][i][j] for j, i in enumerate(assign))


def solve_exact(inst: dict) -> dict:
    """The proven optimum: ``{"cost", "open", "assign", "nodes", "subsets_searched"}`` (cost None if infeasible)."""
    m, n = inst["m"], inst["n"]
    f, s, d, c = inst["fixed_cost"], inst["capacity"], inst["demand"], inst["assign_cost"]
    customers = sorted(range(n), key=lambda j: (-d[j], j))
    total_demand = sum(d)
    best: dict = {"cost": None, "assign": None}
    stats = {"nodes": 0, "subsets_searched": 0}

    for mask in range(1, 1 << m):
        members = [i for i in range(m) if mask >> i & 1]
        if sum(s[i] for i in members) < total_demand:
            continue
        fixed = sum(f[i] for i in members)
        cheapest = [min(c[i][j] for i in members) for j in customers]
        tail = [0] * (n + 1)  # tail[k] = cheapest possible cost of customers[k:], capacities ignored
        for k in range(n - 1, -1, -1):
            tail[k] = tail[k + 1] + cheapest[k]
        if best["cost"] is not None and fixed + tail[0] >= best["cost"]:
            continue
        stats["subsets_searched"] += 1
        by_cost = [sorted(members, key=lambda i, j=j: (c[i][j], i)) for j in customers]
        room = {i: s[i] for i in members}
        chosen = [0] * n

        def search(k: int, cost: int) -> None:
            stats["nodes"] += 1
            if best["cost"] is not None and cost + tail[k] >= best["cost"]:
                return
            if k == n:
                best["cost"], best["assign"] = cost, list(chosen)
                return
            j = customers[k]
            for i in by_cost[k]:
                if room[i] >= d[j]:
                    room[i] -= d[j]
                    chosen[j] = i
                    search(k + 1, cost + c[i][j])
                    room[i] += d[j]

        search(0, fixed)

    if best["cost"] is None:
        return {"cost": None, "open": None, "assign": None, **stats}
    open_list = sorted(set(best["assign"]))
    assert cost_of(inst, open_list, best["assign"]) == best["cost"], "the optimum must use every facility it pays for"
    return {"cost": best["cost"], "open": open_list, "assign": best["assign"], **stats}


def enumerate_all(inst: dict) -> int | None:
    """The optimum by literally trying all m^n assignments (tiny instances only): the reference
    against which ``solve_exact`` itself is tested."""
    m, n = inst["m"], inst["n"]
    f, s, d, c = inst["fixed_cost"], inst["capacity"], inst["demand"], inst["assign_cost"]
    if m ** n > 5_000_000:
        raise ValueError("enumerate_all is for tiny instances (m^n <= 5,000,000)")
    best = None
    for assign in itertools.product(range(m), repeat=n):
        load = [0] * m
        for j, i in enumerate(assign):
            load[i] += d[j]
        if any(load[i] > s[i] for i in range(m)):
            continue
        cost = sum(f[i] for i in set(assign)) + sum(c[i][j] for j, i in enumerate(assign))
        if best is None or cost < best:
            best = cost
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prove the optimum of a small facility-location instance.")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--out", help="write the optimal solution here as a primal certificate")
    args = parser.parse_args(argv)
    inst = load(args.instance)
    if inst["m"] > 12 or inst["n"] > 40:
        print(json.dumps({"error": "this exhaustive solver is for small instances (m <= 12, n <= 40)"}))
        return 2
    result = solve_exact(inst)
    if args.out and result["cost"] is not None:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"open": result["open"], "assign": result["assign"]}) + "\n")
    print(json.dumps({"instance": inst.get("name"), "method": "implicit enumeration over facility sets, integer arithmetic",
                      "optimal_cost": result["cost"], "open": result["open"], "assign": result["assign"],
                      "search_nodes": result["nodes"], "facility_sets_searched": result["subsets_searched"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
