# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Generate the facility-location example: the main instance, the small sibling instance, and a
greedy feasible baseline for each.

    uv run prepare.py            write the files
    uv run prepare.py --check    regenerate in memory and compare with the committed files

It writes into the two problem folders beside this file, ``problem/`` (main instance) and
``sibling/problem/`` (small instance): ``data/public/instance.json``, ``data/manifest.json`` and
``baseline/solution.json`` in each.  This script is maintainer material and is not part of either
problem folder.

Everything is deterministic and uses integer arithmetic only (``random.Random.random`` is the one
generator method Python guarantees to be stable across versions; ``math.isqrt`` is exact), so the
files are byte-identical on every platform and Python version.  Standard library only.

How an instance is built (all results integers)::

    facilities and customers   uniform points on the grid 0..999 x 0..999
    demand d_j                 uniform in demand_min..demand_max
    capacity s_i               proportional to a uniform weight, scaled so that
                               sum(s) is about capacity_ratio_pct % of sum(d)
    fixed cost f_i             fixed_scale * sqrt(s_i) + uniform noise     (economies of scale)
    assignment cost c_ij       round(distance(i, j) * d_j / 10), distance = floor(sqrt(dx^2 + dy^2))

The baseline is deliberately naive: open facilities by fixed cost per unit of capacity until the open
capacity covers total demand, then give each customer (largest demand first) to the cheapest open
facility that still has room, opening one more facility whenever a customer does not fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent

MAIN = {
    "name": "sscflp-30x150", "seed": 20261128, "m": 30, "n": 150, "demand_min": 5, "demand_max": 35,
    "capacity_ratio_pct": 150, "capacity_spread_pct": 40, "fixed_scale": 100, "fixed_noise": 90,
}
SIBLING = {
    "name": "sscflp-6x15", "seed": 6035, "m": 6, "n": 15, "demand_min": 5, "demand_max": 35,
    "capacity_ratio_pct": 200, "capacity_spread_pct": 40, "fixed_scale": 150, "fixed_noise": 90,
}
GRID = 1000
TARIFF_DIVISOR = 10


def _uniform_int(rng: random.Random, low: int, high: int) -> int:
    """Uniform integer in low..high built from ``random()`` only (the version-stable method)."""
    span = high - low + 1
    return low + min(span - 1, int(rng.random() * span))


def generate(params: dict) -> dict:
    """One instance as a JSON-ready dict.  Every number is a Python int."""
    rng = random.Random(params["seed"])
    m, n = params["m"], params["n"]
    facility_xy = [[_uniform_int(rng, 0, GRID - 1), _uniform_int(rng, 0, GRID - 1)] for _ in range(m)]
    customer_xy = [[_uniform_int(rng, 0, GRID - 1), _uniform_int(rng, 0, GRID - 1)] for _ in range(n)]
    demand = [_uniform_int(rng, params["demand_min"], params["demand_max"]) for _ in range(n)]
    spread = params["capacity_spread_pct"]
    weight = [_uniform_int(rng, 100 - spread, 100 + spread) for _ in range(m)]
    total_demand, total_weight = sum(demand), sum(weight)
    capacity = [(params["capacity_ratio_pct"] * total_demand * w) // (100 * total_weight) for w in weight]
    fixed_cost = [(params["fixed_scale"] * math.isqrt(10000 * s)) // 100 + _uniform_int(rng, 0, params["fixed_noise"])
                  for s in capacity]
    assign_cost = [[(math.isqrt((fx - cx) ** 2 + (fy - cy) ** 2) * demand[j] + TARIFF_DIVISOR // 2) // TARIFF_DIVISOR
                    for j, (cx, cy) in enumerate(customer_xy)] for fx, fy in facility_xy]
    return {
        "name": params["name"], "m": m, "n": n,
        "fixed_cost": fixed_cost, "capacity": capacity, "demand": demand, "assign_cost": assign_cost,
        "facility_xy": facility_xy, "customer_xy": customer_xy,
    }


def solution_cost(inst: dict, open_list: list[int], assign: list[int]) -> int:
    return sum(inst["fixed_cost"][i] for i in open_list) + sum(inst["assign_cost"][i][j] for j, i in enumerate(assign))


def is_feasible(inst: dict, open_list: list[int], assign: list[int]) -> bool:
    load = [0] * inst["m"]
    for j, i in enumerate(assign):
        load[i] += inst["demand"][j]
    return (len(assign) == inst["n"] and set(assign) <= set(open_list)
            and all(load[i] <= inst["capacity"][i] for i in range(inst["m"])))


def greedy_baseline(inst: dict) -> dict:
    """The naive incumbent every challenger has to beat (see the module docstring)."""
    m, n = inst["m"], inst["n"]
    f, s, d, c = inst["fixed_cost"], inst["capacity"], inst["demand"], inst["assign_cost"]
    order = sorted(range(m), key=lambda i: (Fraction(f[i], s[i]), i))
    customers = sorted(range(n), key=lambda j: (-d[j], j))
    k, covered = 0, 0
    while covered < sum(d):
        covered += s[order[k]]
        k += 1
    while True:
        open_list = order[:k]
        room = {i: s[i] for i in open_list}
        assign = [-1] * n
        for j in customers:
            fits = [i for i in open_list if room[i] >= d[j]]
            if not fits:
                break
            best = min(fits, key=lambda i: (c[i][j], i))
            assign[j] = best
            room[best] -= d[j]
        else:
            solution = {"open": sorted(open_list), "assign": assign}
            assert is_feasible(inst, solution["open"], assign)
            return solution
        if k == m:
            raise RuntimeError("the greedy baseline found no feasible assignment even with every facility open")
        k += 1


# --------------------------------------------------------------------------- output


def instance_text(inst: dict) -> str:
    """Stable, diff-friendly JSON: one facility's cost row per line."""
    lines = ["{"]
    lines.append(f'  "name": {json.dumps(inst["name"])},')
    lines.append(f'  "m": {inst["m"]},')
    lines.append(f'  "n": {inst["n"]},')
    for key in ("fixed_cost", "capacity", "demand"):
        lines.append(f'  "{key}": {json.dumps(inst[key], separators=(",", ":"))},')
    lines.append('  "assign_cost": [')
    rows = [f'    {json.dumps(row, separators=(",", ":"))}' for row in inst["assign_cost"]]
    lines.append(",\n".join(rows))
    lines.append("  ],")
    lines.append(f'  "facility_xy": {json.dumps(inst["facility_xy"], separators=(",", ":"))},')
    lines.append(f'  "customer_xy": {json.dumps(inst["customer_xy"], separators=(",", ":"))}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def solution_text(solution: dict) -> str:
    return ('{\n  "open": ' + json.dumps(solution["open"], separators=(",", ":")) + ',\n  "assign": '
            + json.dumps(solution["assign"], separators=(",", ":")) + "\n}\n")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build(params: dict, root: Path) -> dict[Path, str]:
    """Every file of one instance, as {path: text}."""
    inst = generate(params)
    baseline = greedy_baseline(inst)
    files = {
        root / "data" / "public" / "instance.json": instance_text(inst),
        root / "baseline" / "solution.json": solution_text(baseline),
    }
    manifest = {
        "problem": "single-source capacitated facility location",
        "instance": params["name"], "generator": "prepare.py", "parameters": params,
        "sizes": {"facilities": inst["m"], "customers": inst["n"]},
        "totals": {"demand": sum(inst["demand"]), "capacity": sum(inst["capacity"])},
        "splits": {
            "primal": {"role": "dev and selection", "data": "public/instance.json",
                       "candidate": '{"open": [...], "assign": [...]}', "score": "-cost"},
            "bound": {"role": "aux", "data": "public/instance.json",
                      "candidate": '{"u": [...]}', "score": "Lagrangian lower bound L(u)"},
        },
        "sealed": "none: both splits are open and exact, so there is no held-out data",
        "files": {"public/instance.json": {"sha256": _sha256(files[root / "data" / "public" / "instance.json"])}},
        "baseline": {"file": "baseline/solution.json", "cost": solution_cost(inst, baseline["open"], baseline["assign"]),
                     "n_open": len(baseline["open"]), "sha256": _sha256(files[root / "baseline" / "solution.json"])},
    }
    files[root / "data" / "manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the facility-location example data.")
    parser.add_argument("--check", action="store_true", help="compare with the files on disk instead of writing")
    args = parser.parse_args(argv)
    files = {**build(MAIN, HERE / "problem"), **build(SIBLING, HERE / "sibling" / "problem")}
    stale = []
    for path, text in files.items():
        if args.check:
            on_disk = path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") if path.exists() else None
            if on_disk != text:
                stale.append(path.relative_to(HERE).as_posix())
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
    report = {"files": sorted(p.relative_to(HERE).as_posix() for p in files)}
    if args.check:
        report["matches_generator"] = not stale
        report["stale"] = stale
    print(json.dumps(report, indent=2))
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
