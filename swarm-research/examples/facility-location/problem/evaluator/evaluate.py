# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Independent checker for single-source capacitated facility location (SSCFLP).

The problem, with every datum an integer::

    minimise    sum_i f_i y_i  +  sum_i sum_j c_ij x_ij
    subject to  sum_i x_ij = 1            for every customer j      (assignment)
                x_ij <= y_i               for every i, j            (linking)
                sum_j d_j x_ij <= s_i     for every facility i      (capacity)
                x_ij, y_i in {0, 1}

This program never solves the problem and never runs candidate code.  It reads a data-only JSON
certificate and re-derives its claim from the instance, in exact integer arithmetic (Python integers,
which cannot overflow; standard library only, so there is nothing else to trust).  Two kinds of
certificate are scored, one per split:

``primal``  ``{"open": [...], "assign": [...]}``.  Feasibility is checked family by family and the
            cost is recomputed.  ``score = -cost``, so the cost is a proven UPPER bound on the optimum.

``bound``   ``{"u": [...]}``, one Lagrange multiplier per customer.  The checker evaluates the
            Lagrangian dual function itself::

                L(u) = sum_j u_j + sum_i min(0, f_i + v_i(u))
                v_i(u) = min { sum_{j in S} (c_ij - u_j) : S a set of customers, sum_{j in S} d_j <= s_i }

            ``score = L(u)``, a proven LOWER bound on the optimum for EVERY u (weak duality: for a
            feasible (x, y), cost = sum_j u_j + sum_i [f_i y_i + sum_j (c_ij - u_j) x_ij] because every
            customer is assigned exactly once, and each bracket is at least min(0, f_i + v_i(u))).
            The inner minimum is a 0/1 knapsack solved by integer dynamic programming, so nothing is
            taken on trust: a poor multiplier vector gives a weak bound, never a false one.

Exactness of the bound.  Each multiplier is read as an exact decimal and floored to the grid 1/1000.
The floored vector is itself a multiplier vector, so the bound stays valid whatever the rounding; the
point of the grid is that every quantity becomes an integer (in units of 1/1000) and the dynamic
programme is exact.  The reported float is rounded DOWN, so it never exceeds the exact value.

Output (one JSON object written to ``--out``): ``{"valid", "error", "score", "n_units", "metrics",
"diagnostics"}``.  A rejected certificate gives ``{"valid": false, "error": "..."}``; the error names
every violated family in square brackets, with the number of violated rows and the worst violation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from decimal import ROUND_FLOOR, Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

GRID_DIGITS = 3                   # multipliers are floored to this many decimals
SCALE = 10 ** GRID_DIGITS         # so every quantity is an integer in units of 1/SCALE
GRID = Decimal(1).scaleb(-GRID_DIGITS)
MAX_ABS_MULTIPLIER = 10 ** 9      # far beyond any useful multiplier; keeps malformed input out
MAX_FILE_BYTES = 5_000_000
MAX_INSTANCE_VALUE = 10 ** 12
SPLITS = ("primal", "bound")
STRUCTURAL = ("format", "integrality", "index_range")


class Reject(Exception):
    """The certificate (or the instance) cannot be scored.  ``str(exc)`` is the evaluator's error."""

    def __init__(self, message: str, families: list[dict] | None = None) -> None:
        super().__init__(message)
        self.families = families or []


# ------------------------------------------------------------------------- reading


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise Reject(f"malformed: [format] the key {key!r} appears twice in one JSON object")
        out[key] = value
    return out


def _no_constants(name: str) -> None:
    raise Reject(f"malformed: [format] {name} is not a finite number")


def read_json_strict(path: Path, what: str) -> tuple[Any, str]:
    """Parse a JSON file without losing information: non-integers become exact ``Decimal`` values,
    NaN / Infinity and duplicate keys are refused.  Also returns the SHA-256 of the file's bytes
    (line endings normalised), so every verdict can name exactly what it was computed from."""
    if not path.is_file():
        raise Reject(f"malformed: [format] {what} must be a single JSON file")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise Reject(f"malformed: [format] {what} is larger than {MAX_FILE_BYTES} bytes")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise Reject(f"malformed: [format] {what} is not UTF-8 text") from None
    digest = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    try:
        return json.loads(text, parse_float=Decimal, parse_constant=_no_constants,
                          object_pairs_hook=_no_duplicate_keys), digest
    except Reject:
        raise
    except Exception as exc:  # JSONDecodeError, RecursionError, decimal.InvalidOperation, int digit limit
        raise Reject(f"malformed: [format] {what} is not valid JSON ({type(exc).__name__}: {_clip(exc, 120)})") from None


def _clip(value: Any, limit: int) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _show(value: Any) -> str:
    """A short rendering of an arbitrary JSON value for an error message."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, Decimal)):
        return _clip(value, 40)
    if isinstance(value, str):
        return _clip(json.dumps(value), 40)
    return "a list" if isinstance(value, list) else "an object"


def _is_int(value: Any) -> bool:
    return type(value) is int  # bool is a subclass of int; true/false are not indices


# ------------------------------------------------------------------------ instance


def load_instance(path: Path) -> dict:
    """Read and validate an instance.  Everything must be an integer: the checker is exact or nothing."""
    raw, digest = read_json_strict(path, "the instance")
    if not isinstance(raw, dict):
        raise Reject("the instance must be a JSON object")
    for key in ("m", "n", "fixed_cost", "capacity", "demand", "assign_cost"):
        if key not in raw:
            raise Reject(f"the instance has no {key!r}")
    m, n = raw["m"], raw["n"]
    if not (_is_int(m) and _is_int(n) and 1 <= m <= 10_000 and 1 <= n <= 100_000):
        raise Reject("the instance needs integer sizes m >= 1 and n >= 1")

    def vector(key: str, length: int, lowest: int) -> list[int]:
        vec = raw[key]
        if not (isinstance(vec, list) and len(vec) == length):
            raise Reject(f"instance {key} must be a list of {length} integers")
        for value in vec:
            if not (_is_int(value) and lowest <= value <= MAX_INSTANCE_VALUE):
                raise Reject(f"instance {key} holds {_show(value)}; integers in {lowest}..{MAX_INSTANCE_VALUE} are required")
        return vec

    fixed, capacity, demand = vector("fixed_cost", m, 0), vector("capacity", m, 0), vector("demand", n, 1)
    rows = raw["assign_cost"]
    if not (isinstance(rows, list) and len(rows) == m):
        raise Reject(f"instance assign_cost must have {m} rows, one per facility")
    cost: list[list[int]] = []
    for i, row in enumerate(rows):
        if not (isinstance(row, list) and len(row) == n):
            raise Reject(f"instance assign_cost[{i}] must hold {n} integers, one per customer")
        for value in row:
            if not (_is_int(value) and 0 <= value <= MAX_INSTANCE_VALUE):
                raise Reject(f"instance assign_cost[{i}] holds {_show(value)}; integers in 0..{MAX_INSTANCE_VALUE} are required")
        cost.append(row)
    return {"name": str(raw.get("name", path.stem)), "m": m, "n": n, "f": fixed, "s": capacity, "d": demand, "c": cost,
            "sha256": digest}


# --------------------------------------------------------------- constraint families


class Family:
    """Residuals of one family of requirements: how many rows are violated and which is worst.

    ``n_rows`` is None for the ``format`` family, whose requirements are not countable rows.
    """

    def __init__(self, name: str, n_rows: int | None, noun: str = "rows") -> None:
        self.name, self.n_rows, self.noun = name, n_rows, noun
        self.n_violated = 0
        self.max_violation: int | float | None = None
        self.worst_row: Any = None
        self.worst_detail = ""
        self.violated_rows: list[Any] = []

    def add(self, row: Any, violation: int | float | None, detail: str) -> None:
        self.n_violated += 1
        if len(self.violated_rows) < 12:
            self.violated_rows.append(row)
        first = self.n_violated == 1
        larger = violation is not None and (self.max_violation is None or violation > self.max_violation)
        if first or larger:  # ties keep the first row, so the report is deterministic
            self.worst_row, self.worst_detail = row, detail
            if violation is not None:
                self.max_violation = violation

    def describe(self) -> str:
        if self.n_rows is None:
            more = f" (and {self.n_violated - 1} more)" if self.n_violated > 1 else ""
            return f"[{self.name}] {self.worst_detail}{more}"
        text = f"[{self.name}] {self.n_violated} of {self.n_rows} {self.noun} violated"
        if self.max_violation is not None:
            text += f", worst violation {self.max_violation}"
        return f"{text} ({self.worst_detail})"

    def as_dict(self) -> dict:
        return {"name": self.name, "n_rows": self.n_rows, "n_violated": self.n_violated,
                "max_violation": self.max_violation, "worst_row": self.worst_row,
                "violated_rows": self.violated_rows}


def _reject(families: list[Family]) -> Reject:
    bad = [fam for fam in families if fam.n_violated]
    kind = "malformed" if any(fam.name in STRUCTURAL for fam in bad) else "infeasible"
    return Reject(f"{kind}: " + "; ".join(fam.describe() for fam in bad), [fam.as_dict() for fam in bad])


def _fraction_off(value: Decimal) -> float | None:
    """Distance of a number from the nearest integer (None when it cannot be computed)."""
    try:
        return float(abs(value - value.to_integral_value()))
    except Exception:  # NaN, or a number too long for the decimal context
        return None


# -------------------------------------------------------------------------- primal


def check_primal(inst: dict, cand: Any) -> dict:
    """Feasibility by family, then the cost, all in Python integers."""
    m, n = inst["m"], inst["n"]
    if not isinstance(cand, dict):
        raise Reject('malformed: [format] a primal certificate is a JSON object {"open": [...], "assign": [...]}')
    missing = [key for key in ("open", "assign") if key not in cand]
    if missing:
        hint = ' (this file has "u": it is a bound certificate, score it on the bound split)' if "u" in cand else ""
        raise Reject(f"malformed: [format] the primal certificate has no {' and no '.join(repr(k) for k in missing)}{hint}")
    open_list, assign = cand["open"], cand["assign"]
    for key, value in (("open", open_list), ("assign", assign)):
        if not isinstance(value, list):
            raise Reject(f"malformed: [format] {key!r} must be a list, got {_show(value)}")

    given = len(open_list) + min(len(assign), n)
    fmt = Family("format", None)
    integral = Family("integrality", given, "entries")
    in_range = Family("index_range", given, "entries")
    assigned = Family("assignment", n)

    def index_ok(value: Any, where: str) -> bool:
        if not _is_int(value):
            off = _fraction_off(value) if isinstance(value, Decimal) else None
            integral.add(where, off, f"{where} = {_show(value)} is not a JSON integer")
            return False
        if not 0 <= value < m:
            outside = -value if value < 0 else value - (m - 1)
            in_range.add(where, min(outside, MAX_INSTANCE_VALUE),
                         f"{where} = {_show(value)} is outside the facility indices 0..{m - 1}")
            return False
        return True

    open_set: set[int] = set()
    for pos, value in enumerate(open_list):
        if index_ok(value, f"open[{pos}]"):
            if value in open_set:
                fmt.add(f"open[{pos}]", None, f"open lists facility {value} more than once")
            open_set.add(value)

    if len(assign) > n:
        fmt.add("assign", None, f"assign has {len(assign)} entries but the instance has only {n} customers")
    for j in range(n):
        value = assign[j] if j < len(assign) else None
        if value is None:
            why = "" if j < len(assign) else f" (assign has only {len(assign)} entries)"
            assigned.add(j, 1, f"customer {j} is assigned to no facility{why}")
        else:
            index_ok(value, f"assign[{j}]")

    stage_a = [fmt, integral, in_range, assigned]
    if any(fam.n_violated for fam in stage_a):
        raise _reject(stage_a)

    d, s, f, c = inst["d"], inst["s"], inst["f"], inst["c"]
    linking, capacity = Family("linking", n), Family("capacity", m)
    load = [0] * m
    for j, i in enumerate(assign):
        load[i] += d[j]
        if i not in open_set:
            linking.add(j, 1, f"customer {j} is assigned to facility {i}, which is not in open")
    for i in range(m):
        if load[i] > s[i]:
            capacity.add(i, load[i] - s[i], f"facility {i}: load {load[i]} > capacity {s[i]}")
    if linking.n_violated or capacity.n_violated:
        raise _reject([linking, capacity])

    fixed_cost = sum(f[i] for i in open_set)
    assignment_cost = sum(c[i][j] for j, i in enumerate(assign))
    cost = fixed_cost + assignment_cost
    unused = sorted(i for i in open_set if load[i] == 0)
    canonical = json.dumps({"open": sorted(open_set), "assign": assign}, separators=(",", ":"))
    return {
        "valid": True, "error": None, "score": -cost, "n_units": 1,
        "metrics": {"cost": cost, "fixed_cost": fixed_cost, "assignment_cost": assignment_cost,
                    "n_open": len(open_set), "n_open_unused": len(unused),
                    # open_set is not empty here: n >= 1 and every customer's facility is in it
                    "min_slack": min(s[i] - load[i] for i in open_set)},
        "diagnostics": {
            "split": "primal", "instance": inst["name"], "instance_sha256": inst["sha256"],
            "certificate": "primal solution: feasibility re-checked family by family, cost recomputed in integers",
            "families": [fam.as_dict() for fam in (*stage_a, linking, capacity)],
            "open": sorted(open_set), "load": load, "slack": [s[i] - load[i] for i in range(m)],
            "open_unused": unused, "solution_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "ignored_keys": sorted(k for k in cand if k not in ("open", "assign")),
        },
    }


# --------------------------------------------------------------------------- bound


def read_multipliers(cand: Any, n: int) -> list[int]:
    """The multiplier vector in units of 1/SCALE, each entry floored to the grid exactly."""
    if not isinstance(cand, dict):
        raise Reject('malformed: [format] a bound certificate is a JSON object {"u": [...]}')
    if "u" not in cand:
        hint = ' (this file has "open"/"assign": it is a primal certificate, score it on the primal split)' \
            if ("open" in cand or "assign" in cand) else ""
        raise Reject(f"malformed: [format] the bound certificate has no 'u'{hint}")
    u = cand["u"]
    if not isinstance(u, list):
        raise Reject(f"malformed: [format] 'u' must be a list of numbers, got {_show(u)}")
    if len(u) != n:
        raise Reject(f"malformed: [format] u has {len(u)} entries but the instance has {n} customers; "
                     "one multiplier per customer is required")
    scaled: list[int] = []
    for j, value in enumerate(u):
        if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
            raise Reject(f"malformed: [format] u[{j}] = {_show(value)} is not a number")
        if isinstance(value, Decimal) and not value.is_finite():
            raise Reject(f"malformed: [format] u[{j}] is not a finite number")
        if abs(value) > MAX_ABS_MULTIPLIER:
            raise Reject(f"malformed: [magnitude] |u[{j}]| exceeds {MAX_ABS_MULTIPLIER}; no multiplier that large is useful")
        if isinstance(value, Decimal):
            # quantize rounds the exact decimal once, toward minus infinity; shifting the point is exact
            scaled.append(int(value.quantize(GRID, rounding=ROUND_FLOOR).scaleb(GRID_DIGITS)))
        else:
            scaled.append(value * SCALE)
    return scaled


def knapsack_max(values: list[int], weights: list[int], capacity: int) -> tuple[int, list[int]]:
    """Exact 0/1 knapsack by dynamic programming over the integer capacity.

    Returns ``(best, chosen)``: the maximum of ``sum(values[t] for t in T)`` over subsets ``T`` with
    ``sum(weights[t] for t in T) <= capacity``, and the positions of one optimal subset.  Values must
    be positive and weights non-negative.  ``dp[w]`` is the best value within weight ``w`` over the
    items seen so far; an item is processed from the heaviest ``w`` down, so ``dp[w - weight]`` is still
    the value WITHOUT that item and no item is used twice.  ``took[t][w]`` records that item ``t``
    improved ``dp[w]``, which is what the walk back from ``dp[capacity]`` follows.
    """
    cap = min(capacity, sum(weights))  # a larger capacity cannot be used
    dp = [0] * (cap + 1)
    took: list[bytearray] = []
    for value, weight in zip(values, weights):
        mark = bytearray(cap + 1)
        for w in range(cap, weight - 1, -1):
            with_item = dp[w - weight] + value
            if with_item > dp[w]:
                dp[w] = with_item
                mark[w] = 1
        took.append(mark)
    chosen: list[int] = []
    room = cap
    for t in range(len(values) - 1, -1, -1):
        if took[t][room]:
            chosen.append(t)
            room -= weights[t]
    chosen.reverse()
    return dp[cap], chosen


def lagrangian(inst: dict, u_scaled: list[int]) -> dict:
    """SCALE * L(u) as an exact integer, with the Lagrangian solution that attains it.

    ``reduced[i] = SCALE * (f_i + v_i(u))``; facility i is "priced open" when that is negative, and
    ``coverage[j]`` counts the priced-open facilities whose knapsack took customer j.  ``1 - coverage``
    is a subgradient of L at u; if every coverage is 1 the Lagrangian solution is feasible and optimal.
    """
    m, n, f, s, d, c = inst["m"], inst["n"], inst["f"], inst["s"], inst["d"], inst["c"]
    sum_u = sum(u_scaled)
    reduced: list[int] = []
    picked: list[list[int]] = []
    for i in range(m):
        items = [j for j in range(n) if u_scaled[j] - SCALE * c[i][j] > 0 and d[j] <= s[i]]
        values = [u_scaled[j] - SCALE * c[i][j] for j in items]
        weights = [d[j] for j in items]
        best, chosen = knapsack_max(values, weights, s[i])
        if sum(weights[t] for t in chosen) > s[i] or sum(values[t] for t in chosen) != best:
            raise RuntimeError(f"knapsack self-check failed for facility {i}")
        reduced.append(SCALE * f[i] - best)
        picked.append([items[t] for t in chosen])
    priced_open = [i for i in range(m) if reduced[i] < 0]
    coverage = [0] * n
    for i in priced_open:
        for j in picked[i]:
            coverage[j] += 1
    return {"bound_scaled": sum_u + sum(reduced[i] for i in priced_open), "sum_u_scaled": sum_u,
            "reduced_scaled": reduced, "priced_open": priced_open, "coverage": coverage}


def floor_float(numerator: int, denominator: int) -> float:
    """The largest float that does not exceed numerator / denominator (denominator > 0)."""
    value = numerator / denominator  # correctly rounded, so at most half an ulp too high
    if Fraction(value) > Fraction(numerator, denominator):
        value = math.nextafter(value, -math.inf)
    return value


def check_bound(inst: dict, cand: Any) -> dict:
    u_scaled = read_multipliers(cand, inst["n"])
    lag = lagrangian(inst, u_scaled)
    bound_scaled = lag["bound_scaled"]
    score = floor_float(bound_scaled, SCALE)
    coverage = lag["coverage"]
    canonical = json.dumps(u_scaled, separators=(",", ":"))
    return {
        "valid": True, "error": None, "score": score, "n_units": 1,
        "metrics": {
            "bound": score,
            # the optimum is an integer (integer data), so the bound may be rounded UP to an integer
            "bound_ceil": -((-bound_scaled) // SCALE),
            "n_priced_open": len(lag["priced_open"]),
            "n_uncovered": sum(1 for k in coverage if k == 0),
            "n_overcovered": sum(1 for k in coverage if k > 1),
            "subgradient_norm2": sum((1 - k) ** 2 for k in coverage),
        },
        "diagnostics": {
            "split": "bound", "instance": inst["name"], "instance_sha256": inst["sha256"],
            "certificate": "Lagrangian bound: dual function evaluated by exact integer knapsack DP; valid for any u",
            "scale": SCALE, "bound_scaled": bound_scaled, "sum_u_scaled": lag["sum_u_scaled"],
            "reduced_cost_scaled": lag["reduced_scaled"], "priced_open": lag["priced_open"], "coverage": coverage,
            "multipliers_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "ignored_keys": sorted(k for k in cand if k != "u"),
        },
    }


# ---------------------------------------------------------------------------- main


def evaluate(candidate: str | Path, split: str, instance: str | Path) -> dict:
    """Score one certificate.  Always returns a result object; never raises for a bad certificate."""
    try:
        try:
            inst = load_instance(Path(instance))
        except Reject as exc:
            return {"valid": False, "error": f"instance unusable: {exc}"}
        if split not in SPLITS:
            return {"valid": False, "error": f"unknown split {split!r}: this evaluator scores {' and '.join(SPLITS)}"}
        try:
            cand, _ = read_json_strict(Path(candidate), "the candidate")
            return check_primal(inst, cand) if split == "primal" else check_bound(inst, cand)
        except Reject as exc:
            return {"valid": False, "error": str(exc), "diagnostics": {"split": split, "families": exc.families}}
    except Exception as exc:  # a bug here must still produce a result file
        return {"valid": False, "error": f"evaluator failure: {type(exc).__name__}: {_clip(exc, 200)}"}


def summary_line(result: dict, split: str) -> str:
    """One short line for the process output; the host shows its tail next to a rejection."""
    if result["valid"]:
        return f"valid: split {split}, score {result['score']}"
    fams = (result.get("diagnostics") or {}).get("families", [])
    line = json.dumps({"valid": False, "families": fams})
    if len(line) > 560:  # keep it whole: drop the row lists rather than cut the JSON
        line = json.dumps({"valid": False, "families": [{k: v for k, v in fam.items() if k != "violated_rows"} for fam in fams]})
    return line


def _argument(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Check a facility-location certificate (primal solution or bound).")
    parser.add_argument("--candidate", required=True, help="JSON certificate")
    parser.add_argument("--split", required=True, help="primal | bound")
    parser.add_argument("--instance", required=True, help="instance JSON")
    parser.add_argument("--out", required=True, help="where the result JSON is written")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        out = _argument(argv, "--out")
        if out:
            Path(out).write_text(json.dumps({"valid": False, "error": "evaluator called with bad arguments"}), encoding="utf-8")
        return 2
    result = evaluate(args.candidate, args.split, args.instance)
    Path(args.out).write_text(json.dumps(result), encoding="utf-8")
    print(summary_line(result, args.split))
    return 0


if __name__ == "__main__":
    sys.exit(main())
