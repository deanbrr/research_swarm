# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Reference solve with an off-the-shelf MILP solver.  NOT part of the evaluator.

    uv run tools/solve_reference.py --instance problem/data/public/instance.json --time-limit 120 \
        --out-solution reference_solution.json --out-multipliers reference_multipliers.json

It runs HiGHS (through SciPy) twice on the standard formulation

    min  sum_i f_i y_i + sum_ij c_ij x_ij
    s.t. sum_i x_ij = 1  (j),   sum_j d_j x_ij <= s_i y_i  (i),   x_ij <= y_i  (i, j; "strong" only),
         x, y binary

1. the LP relaxation, which gives the LP bound and the dual values of the assignment rows;
2. the integer programme with a time limit, which gives an incumbent and the solver's own dual bound.

Nothing printed here is evidence.  A solver's "optimal" is relative to its tolerances, and its dual
bound is its own claim (solver-attested).  To turn the output into evidence, score the two files this
script writes with the evaluator:

* ``--out-solution``     a primal certificate ``{"open", "assign"}`` built by rounding the incumbent;
                         the script re-checks it and recomputes its cost in integers, and reports the
                         largest distance of any variable from an integer before rounding;
* ``--out-multipliers``  a bound certificate ``{"u"}``: the LP duals of the assignment rows, floored to
                         thousandths.  The evaluator's bound for them is at least the LP bound, up to
                         the effect of that flooring, because the Lagrangian minimises over integer
                         points only (a subset of the LP polytope).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack

SCALE = 1000
STATUS = {0: "optimal", 1: "limit_reached", 2: "infeasible", 3: "unbounded", 4: "other"}


def load(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_model(inst: dict, strong: bool = True) -> dict:
    """Objective and sparse constraint matrices.  Variables: y_0..y_{m-1}, then x_ij at m + i*n + j."""
    m, n = inst["m"], inst["n"]
    d, s = inst["demand"], inst["capacity"]
    size = m + m * n
    objective = np.array(inst["fixed_cost"] + [v for row in inst["assign_cost"] for v in row], dtype=float)
    x = m + np.arange(m * n).reshape(m, n)
    assign = coo_matrix((np.ones(m * n), (np.tile(np.arange(n), m), x.ravel())), shape=(n, size)).tocsr()
    rows = np.concatenate([np.arange(m), np.repeat(np.arange(m), n)])
    cols = np.concatenate([np.arange(m), x.ravel()])
    vals = np.concatenate([-np.array(s, dtype=float), np.tile(np.array(d, dtype=float), m)])
    upper = coo_matrix((vals, (rows, cols)), shape=(m, size)).tocsr()
    if strong:
        k = np.arange(m * n)
        link = coo_matrix((np.concatenate([np.ones(m * n), -np.ones(m * n)]),
                           (np.concatenate([k, k]), np.concatenate([x.ravel(), np.repeat(np.arange(m), n)]))),
                          shape=(m * n, size)).tocsr()
        upper = vstack([upper, link]).tocsr()
    return {"objective": objective, "assign": assign, "upper": upper, "size": size}


def solve_lp(model: dict) -> dict:
    """LP relaxation: its optimal value and the dual values of the assignment rows.

    ``eqlin.marginals`` is d(objective)/d(right-hand side), which for this minimisation is exactly the
    multiplier u_j of ``sum_i x_ij = 1`` in L(u) = min cost + sum_j u_j (1 - sum_i x_ij).
    """
    start = time.time()
    res = linprog(model["objective"], A_ub=model["upper"], b_ub=np.zeros(model["upper"].shape[0]),
                  A_eq=model["assign"], b_eq=np.ones(model["assign"].shape[0]), bounds=(0, 1), method="highs")
    out = {"status": STATUS.get(int(res.status), "other"), "seconds": round(time.time() - start, 2), "bound": None, "u": None}
    if res.status == 0:
        out["bound"] = float(res.fun)
        out["u"] = [float(v) for v in res.eqlin.marginals]
    return out


def solve_milp(model: dict, time_limit: float, rel_gap: float = 0.0) -> dict:
    start = time.time()
    res = milp(model["objective"], integrality=np.ones(model["size"]), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(model["assign"], 1.0, 1.0), LinearConstraint(model["upper"], -np.inf, 0.0)],
               options={"time_limit": float(time_limit), "mip_rel_gap": float(rel_gap), "disp": False})
    dual = getattr(res, "mip_dual_bound", None)
    return {"status": STATUS.get(int(res.status), "other"), "message": str(res.message), "seconds": round(time.time() - start, 2),
            "objective_reported": None if res.fun is None else float(res.fun),
            "dual_bound_reported": None if dual is None else float(dual),
            "nodes": getattr(res, "mip_node_count", None), "x": res.x}


def round_solution(inst: dict, x: np.ndarray) -> dict:
    """Round the solver's point to a primal certificate and re-check it without the solver's tolerances."""
    m, n = inst["m"], inst["n"]
    rounded = np.rint(x).astype(int)
    y, xs = rounded[:m], rounded[m:].reshape(m, n)
    open_list = [int(i) for i in np.nonzero(y)[0]]
    assign = [int(a) for a in np.argmax(xs, axis=0)]
    problems = check_solution(inst, open_list, assign)
    if not np.all(xs.sum(axis=0) == 1):
        problems.append("after rounding, some customer is not assigned exactly once")
    return {"open": open_list, "assign": assign, "problems": problems,
            "max_integrality_deviation": float(np.max(np.abs(x - np.rint(x)))),
            "cost_recomputed": cost_of(inst, open_list, assign)}


def check_solution(inst: dict, open_list: list[int], assign: list[int]) -> list[str]:
    """This script's own feasibility check (the evaluator's is the one that counts)."""
    problems = []
    load = [0] * inst["m"]
    for j, i in enumerate(assign):
        load[i] += inst["demand"][j]
        if i not in open_list:
            problems.append(f"customer {j} is assigned to closed facility {i}")
    for i in range(inst["m"]):
        if load[i] > inst["capacity"][i]:
            problems.append(f"facility {i}: load {load[i]} > capacity {inst['capacity'][i]}")
    return problems


def cost_of(inst: dict, open_list: list[int], assign: list[int]) -> int:
    return sum(inst["fixed_cost"][i] for i in open_list) + sum(inst["assign_cost"][i][j] for j, i in enumerate(assign))


def gap(cost: float, bound: float) -> dict:
    """One fixed gap formula, so numbers from different solvers are comparable:
    ``abs = |cost - bound|``, ``rel = abs / max(|cost|, 1e-10)``, with the recomputed cost in the
    denominator.  A lower bound above the cost is a contradiction, not a gap, and the absolute value
    would hide it, so it is flagged (1e-6 allows for the solver's own absolute gap tolerance)."""
    absolute = abs(cost - bound)
    return {"abs": absolute, "rel": absolute / max(abs(cost), 1e-10), "bound_consistent": bool(bound <= cost + 1e-6)}


def multipliers_text(u: list[float]) -> str:
    def literal(value: float) -> str:
        scaled = math.floor(value * SCALE)
        whole, frac = divmod(abs(scaled), SCALE)
        return f"{'-' if scaled < 0 else ''}{whole}.{frac:03d}"

    return '{\n  "u": [' + ",".join(literal(v) for v in u) + "]\n}\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time-limited reference MILP solve (not part of the evaluator).")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--time-limit", type=float, default=120.0, help="seconds for the integer programme")
    parser.add_argument("--formulation", choices=("strong", "weak"), default="strong")
    parser.add_argument("--mip-rel-gap", type=float, default=0.0, help="HiGHS stops at this relative gap (its default is 1e-4)")
    parser.add_argument("--lp-only", action="store_true", help="skip the integer programme")
    parser.add_argument("--out-solution", help="write the rounded incumbent as a primal certificate")
    parser.add_argument("--out-multipliers", help="write the LP duals as a bound certificate")
    args = parser.parse_args(argv)

    inst = load(args.instance)
    model = build_model(inst, strong=args.formulation == "strong")
    report: dict = {"instance": inst.get("name"), "formulation": args.formulation,
                    "evidence": "solver-attested only: score the written files with the evaluator to get certificates"}
    lp = solve_lp(model)
    report["lp"] = {k: lp[k] for k in ("status", "seconds", "bound")}
    if lp["u"] is not None and args.out_multipliers:
        with open(args.out_multipliers, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(multipliers_text(lp["u"]))
        report["lp"]["multipliers_file"] = args.out_multipliers
    if not args.lp_only:
        run = solve_milp(model, args.time_limit, args.mip_rel_gap)
        x = run.pop("x")
        report["milp"] = run
        if x is not None:
            sol = round_solution(inst, x)
            report["solution"] = {"cost_recomputed": sol["cost_recomputed"], "n_open": len(sol["open"]),
                                  "feasible_by_this_script": not sol["problems"], "problems": sol["problems"][:5],
                                  "max_integrality_deviation": sol["max_integrality_deviation"]}
            if run["dual_bound_reported"] is not None:
                report["gap_vs_solver_bound"] = gap(sol["cost_recomputed"], run["dual_bound_reported"])
            if args.out_solution and not sol["problems"]:
                with open(args.out_solution, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps({"open": sol["open"], "assign": sol["assign"]}) + "\n")
                report["solution"]["file"] = args.out_solution
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
