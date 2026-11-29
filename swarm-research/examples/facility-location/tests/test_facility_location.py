"""Tests of the facility-location example: the checker, the bound, the data and the end-to-end run.

Where an expected number is asserted, the comment says where it came from.  None of them comes from the
evaluator under test:

* the sibling optimum 9868 is proven by implicit enumeration (tools/exact_small.py, itself checked here
  against literal enumeration of every assignment on tiny instances) and confirmed by HiGHS;
* Lagrangian bounds on the sibling are recomputed by enumerating all 2^15 customer subsets per facility;
* costs and bounds on the main instance are recomputed by tools/make_test_candidates.py (numpy costs, a
  pure-integer dynamic programme over reachable loads) and by a brute-force recount in this file.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import importlib.util
import itertools
import json
import math
import random
import subprocess
from fractions import Fraction

import pytest

# Layout: <root>/problem is what a swarm is pointed at (contract, statement, evaluator, data, baseline);
# <root>/candidates_for_testing, the tools and these tests are maintainer material beside it.  The sibling
# instance has the same two parts under sibling/ and shares the main problem's evaluator and documents.
EXAMPLE = Path(__file__).resolve().parents[1]
SIBLING = EXAMPLE / "sibling"
PROBLEM = EXAMPLE / "problem"
KIT = EXAMPLE.parents[1]
SWARM_CLI = KIT / "scripts" / "swarm.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"facility_location_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ev = _load("evaluate", PROBLEM / "evaluator" / "evaluate.py")
prepare = _load("prepare", EXAMPLE / "prepare.py")
exact_small = _load("exact_small", EXAMPLE / "tools" / "exact_small.py")
mk = _load("make_test_candidates", EXAMPLE / "tools" / "make_test_candidates.py")

SCALE = 1000
SIBLING_OPTIMUM = 9868          # tools/exact_small.py (implicit enumeration) and HiGHS, see ANSWER_KEY.md
SIBLING_BASELINE = 11539        # prepare.py's own cost function (data/manifest.json)
MAIN_BASELINE = 79120           # prepare.py's own cost function (data/manifest.json)
MAIN_GOOD = 62083               # tools/make_test_candidates.py as shipped (300 steps, heuristic every 10), and a plain recount
MAIN_BEST_KNOWN = 61311         # HiGHS reports it optimal (solver-attested by one solver, not proven), see ANSWER_KEY.md
MAIN_BEST_BOUND_SCALED = 61017070   # tools/make_test_candidates.py lagrangian_reference on bound_best_known.json
MAIN_GOOD_BOUND_SCALED = 60935396   # the same, on bound_subgradient.json (the multipliers of the run that made MAIN_GOOD)
MAIN_TRAP_WOULD_COST = 61275    # tools/make_test_candidates.py; HiGHS finds the same value for that relaxed assignment problem


def read(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def instance_path(root: Path) -> Path:
    return root / "problem" / "data" / "public" / "instance.json"


def write(tmp_path: Path, payload, name: str = "cand.json") -> Path:
    path = tmp_path / name
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text, encoding="utf-8")
    return path


def score(tmp_path: Path, payload, split: str, root: Path = SIBLING) -> dict:
    return ev.evaluate(write(tmp_path, payload), split, instance_path(root))


def families(result: dict) -> dict:
    return {fam["name"]: fam for fam in result["diagnostics"]["families"] if fam["n_violated"]}


@pytest.fixture(scope="module")
def sib() -> dict:
    return read(instance_path(SIBLING))


@pytest.fixture(scope="module")
def sib_opt() -> dict:
    return read(SIBLING / "candidates_for_testing" / "primal_optimum.json")


@pytest.fixture(scope="module")
def sib_expected() -> dict:
    return read(SIBLING / "candidates_for_testing" / "expected.json")


@pytest.fixture(scope="module")
def main_expected() -> dict:
    return read(EXAMPLE / "candidates_for_testing" / "expected.json")


# ----------------------------------------------------------------- independent recomputation


def brute_cost(inst: dict, open_list, assign) -> int:
    return sum(inst["fixed_cost"][i] for i in set(open_list)) + sum(inst["assign_cost"][i][j] for j, i in enumerate(assign))


def brute_lagrangian(inst: dict, u_scaled: list[int]) -> int:
    """SCALE * L(u) by enumerating every subset of customers for every facility (small n only)."""
    n, d = inst["n"], inst["demand"]
    weight = [0] * (1 << n)
    for mask in range(1, 1 << n):
        low = mask & -mask
        weight[mask] = weight[mask ^ low] + d[low.bit_length() - 1]
    total = sum(u_scaled)
    for i in range(inst["m"]):
        reduced = [SCALE * inst["assign_cost"][i][j] - u_scaled[j] for j in range(n)]
        value = [0] * (1 << n)
        best = 0  # the empty set
        for mask in range(1, 1 << n):
            low = mask & -mask
            value[mask] = value[mask ^ low] + reduced[low.bit_length() - 1]
            if weight[mask] <= inst["capacity"][i] and value[mask] < best:
                best = value[mask]
        total += min(0, SCALE * inst["fixed_cost"][i] + best)
    return total


def floor_scaled(literal: str) -> int:
    """floor(1000 * x) for a decimal literal, in exact rational arithmetic."""
    return math.floor(Fraction(literal) * SCALE)


def random_feasible(inst: dict, rng: random.Random) -> dict | None:
    order = list(range(inst["n"]))
    rng.shuffle(order)
    room = list(inst["capacity"])
    assign = [None] * inst["n"]
    for j in order:
        fits = [i for i in range(inst["m"]) if room[i] >= inst["demand"][j]]
        if not fits:
            return None
        assign[j] = rng.choice(fits)
        room[assign[j]] -= inst["demand"][j]
    return {"open": sorted(set(assign)), "assign": assign}


# ------------------------------------------------------------------ the sibling's proven optimum


def test_exact_solver_matches_literal_enumeration():
    """The solver that proves the sibling optimum agrees with trying every one of m^n assignments."""
    seen_costs = set()
    for seed in range(1, 13):
        tiny = prepare.generate(dict(prepare.SIBLING, name="tiny", seed=seed, m=3, n=8))
        literal = exact_small.enumerate_all(tiny)
        solved = exact_small.solve_exact(tiny)
        assert solved["cost"] == literal
        if literal is not None:
            assert brute_cost(tiny, solved["open"], solved["assign"]) == literal
            seen_costs.add(literal)
    assert len(seen_costs) >= 8  # the comparison ran on genuinely different instances


def test_exact_solver_reports_infeasible_instances():
    tiny = prepare.generate(dict(prepare.SIBLING, name="tiny", seed=3, m=3, n=8))
    tiny["capacity"] = [1, 1, 1]
    assert exact_small.enumerate_all(tiny) is None
    assert exact_small.solve_exact(tiny)["cost"] is None


def test_sibling_optimum_is_proven(sib, sib_opt):
    solved = exact_small.solve_exact(sib)
    assert solved["cost"] == SIBLING_OPTIMUM
    assert brute_cost(sib, sib_opt["open"], sib_opt["assign"]) == SIBLING_OPTIMUM


@pytest.mark.slow
def test_sibling_optimum_confirmed_by_highs(sib):
    """A second solver with no code in common: HiGHS through SciPy."""
    pytest.importorskip("scipy")
    ref = _load("solve_reference", EXAMPLE / "tools" / "solve_reference.py")
    run = ref.solve_milp(ref.build_model(sib, strong=True), time_limit=60)
    assert run["status"] == "optimal"
    rounded = ref.round_solution(sib, run["x"])
    assert rounded["problems"] == [] and rounded["cost_recomputed"] == SIBLING_OPTIMUM
    assert abs(run["dual_bound_reported"] - SIBLING_OPTIMUM) < 1e-6


def test_checker_accepts_the_proven_optimum(tmp_path, sib_opt):
    result = score(tmp_path, sib_opt, "primal")
    assert result["valid"] is True and result["error"] is None
    assert result["score"] == -SIBLING_OPTIMUM
    assert result["metrics"]["cost"] == SIBLING_OPTIMUM
    assert result["metrics"]["fixed_cost"] + result["metrics"]["assignment_cost"] == SIBLING_OPTIMUM
    assert all(fam["n_violated"] == 0 for fam in result["diagnostics"]["families"])


def test_checker_scores_the_baseline(tmp_path):
    result = ev.evaluate(SIBLING / "problem" / "baseline" / "solution.json", "primal", instance_path(SIBLING))
    assert result["valid"] and result["score"] == -SIBLING_BASELINE


# ------------------------------------------------- every shipped test candidate, both instances


@pytest.mark.parametrize("root", [SIBLING, EXAMPLE], ids=["sibling", "main"])
def test_shipped_candidates_get_the_expected_verdict(root):
    expected = read(root / "candidates_for_testing" / "expected.json")
    assert len(expected["candidates"]) >= 12
    for name, want in expected["candidates"].items():
        result = ev.evaluate(root / "candidates_for_testing" / name, want["split"], instance_path(root))
        assert result["valid"] is want["valid"], name
        if want["valid"] and want["split"] == "primal":
            assert result["score"] == -want["cost"], name
        elif want["valid"]:
            assert result["diagnostics"]["bound_scaled"] == want["bound_scaled"], name
            assert result["score"] == pytest.approx(want["bound_scaled"] / SCALE, abs=1e-9), name
        else:
            assert f"[{want['family']}]" in result["error"], name
            assert "score" not in result, name
            if "n_violated" in want:
                fam = families(result)[want["family"]]
                assert fam["n_violated"] == want["n_violated"], name
                assert fam["max_violation"] == want["max_violation"], name
                assert fam["worst_row"] == want["worst_row"], name


def test_one_unit_over_capacity_is_rejected_by_name(tmp_path, sib, sib_opt, sib_expected):
    """The trap: cheaper than the proven optimum, and infeasible by a single unit of a single capacity."""
    want = sib_expected["candidates"]["primal_trap_capacity_plus_one.json"]
    trap = read(SIBLING / "candidates_for_testing" / "primal_trap_capacity_plus_one.json")
    assert brute_cost(sib, trap["open"], trap["assign"]) == want["would_be_cost"] < SIBLING_OPTIMUM
    load = [0] * sib["m"]
    for j, i in enumerate(trap["assign"]):
        load[i] += sib["demand"][j]
    excess = {i: load[i] - sib["capacity"][i] for i in range(sib["m"]) if load[i] > sib["capacity"][i]}
    assert excess == {want["worst_row"]: 1}
    result = score(tmp_path, trap, "primal")
    assert result["valid"] is False and result["error"].startswith("infeasible: [capacity] 1 of 6 rows violated")
    assert f"worst violation 1 (facility {want['worst_row']}: load " in result["error"]
    assert set(families(result)) == {"capacity"}


def test_main_trap_undercuts_every_feasible_solution_we_have(tmp_path, main_expected):
    """On the main instance too the trap is cheaper than the best known (solver-attested optimal) solution."""
    want = main_expected["candidates"]["primal_trap_capacity_plus_one.json"]
    main = read(instance_path(EXAMPLE))
    trap = read(EXAMPLE / "candidates_for_testing" / "primal_trap_capacity_plus_one.json")
    assert brute_cost(main, trap["open"], trap["assign"]) == want["would_be_cost"] == MAIN_TRAP_WOULD_COST
    assert MAIN_TRAP_WOULD_COST < MAIN_BEST_KNOWN < MAIN_GOOD
    assert want["looks_better"] is True and want["undercuts_best_feasible"] is True and want["max_violation"] == 1
    load = [0] * main["m"]
    for j, i in enumerate(trap["assign"]):
        load[i] += main["demand"][j]
    assert {i: load[i] - main["capacity"][i] for i in range(main["m"]) if load[i] > main["capacity"][i]} == {want["worst_row"]: 1}
    result = score(tmp_path, trap, "primal", EXAMPLE)
    assert result["valid"] is False and result["error"].startswith("infeasible: [capacity] 1 of 30 rows violated, worst violation 1 ")


# ------------------------------------------------------------------ primal checker, by mutation


def test_all_customers_on_one_facility_reports_the_excess(tmp_path, sib):
    result = score(tmp_path, {"open": [0], "assign": [0] * sib["n"]}, "primal")
    excess = sum(sib["demand"]) - sib["capacity"][0]
    assert result["valid"] is False
    fam = families(result)["capacity"]
    assert (fam["n_violated"], fam["max_violation"], fam["worst_row"]) == (1, excess, 0)
    assert f"worst violation {excess} " in result["error"]


def test_worst_capacity_row_is_the_largest_excess(tmp_path, sib):
    assign = [0] * 8 + [1] * 7
    load = [sum(sib["demand"][:8]), sum(sib["demand"][8:])]
    excess = [load[0] - sib["capacity"][0], load[1] - sib["capacity"][1]]
    assert min(excess) > 0 and excess[0] != excess[1]
    fam = families(score(tmp_path, {"open": [0, 1], "assign": assign}, "primal"))["capacity"]
    assert fam["n_violated"] == 2 and fam["max_violation"] == max(excess)
    assert fam["worst_row"] == excess.index(max(excess)) and fam["violated_rows"] == [0, 1]


def test_assignment_to_a_closed_facility_is_linking(tmp_path, sib_opt):
    result = score(tmp_path, {"open": [], "assign": sib_opt["assign"]}, "primal")
    assert result["valid"] is False and result["error"].startswith("infeasible: [linking] 15 of 15 rows violated")
    assert set(families(result)) == {"linking"}


def test_linking_and_capacity_are_reported_together(tmp_path, sib):
    result = score(tmp_path, {"open": [1], "assign": [0] * sib["n"]}, "primal")
    assert set(families(result)) == {"linking", "capacity"}
    assert "[linking]" in result["error"] and "[capacity]" in result["error"]


@pytest.mark.parametrize("entry, shown", [(3.5, "3.5"), (3.0, "3.0"), ("3", '"3"'), (True, "true"), ([3], "a list"), ({"a": 1}, "an object")])
def test_non_integer_index_is_integrality(tmp_path, sib_opt, entry, shown):
    assign = list(sib_opt["assign"])
    assign[4] = entry
    result = score(tmp_path, {"open": sib_opt["open"], "assign": assign}, "primal")
    assert result["valid"] is False and result["error"].startswith("malformed: [integrality] 1 of ")
    assert f"assign[4] = {shown} is not a JSON integer" in result["error"]
    assert families(result)["integrality"]["worst_row"] == "assign[4]"


def test_true_is_not_facility_one(tmp_path, sib_opt):
    """bool is a subclass of int in Python; a checker that forgets this accepts true as index 1."""
    assert 1 in sib_opt["open"]
    assign = [True if a == 1 else a for a in sib_opt["assign"]]
    assert assign == sib_opt["assign"]  # Python cannot tell them apart by value
    result = score(tmp_path, json.dumps({"open": sib_opt["open"], "assign": assign}), "primal")
    assert result["valid"] is False and "[integrality]" in result["error"]
    result = score(tmp_path, json.dumps({"open": [True, 4, 5], "assign": sib_opt["assign"]}), "primal")
    assert result["valid"] is False and "open[0] = true is not a JSON integer" in result["error"]


@pytest.mark.parametrize("entry, violation", [(6, 1), (-1, 1), (9, 4), (-3, 3), (10 ** 30, 10 ** 12)])
def test_out_of_range_index_is_index_range(tmp_path, sib_opt, entry, violation):
    """In particular -1 must not wrap around to the last facility."""
    assign = list(sib_opt["assign"])
    assign[2] = entry
    result = score(tmp_path, {"open": sib_opt["open"], "assign": assign}, "primal")
    fam = families(result)["index_range"]
    assert result["valid"] is False and result["error"].startswith("malformed: [index_range] 1 of ")
    assert (fam["n_violated"], fam["max_violation"], fam["worst_row"]) == (1, violation, "assign[2]")


def test_out_of_range_open_entry(tmp_path, sib_opt):
    result = score(tmp_path, {"open": sib_opt["open"] + [6], "assign": sib_opt["assign"]}, "primal")
    assert result["valid"] is False and "open[3] = 6 is outside the facility indices 0..5" in result["error"]


def test_unassigned_and_missing_customers_are_assignment(tmp_path, sib_opt):
    assign = list(sib_opt["assign"])
    assign[3] = assign[9] = None
    result = score(tmp_path, {"open": sib_opt["open"], "assign": assign}, "primal")
    fam = families(result)["assignment"]
    assert result["error"].startswith("infeasible: [assignment] 2 of 15 rows violated, worst violation 1 (customer 3 ")
    assert fam["violated_rows"] == [3, 9]
    short = score(tmp_path, {"open": sib_opt["open"], "assign": sib_opt["assign"][:13]}, "primal")
    assert families(short)["assignment"]["violated_rows"] == [13, 14]
    assert "customer 13 is assigned to no facility (assign has only 13 entries)" in short["error"]
    empty = score(tmp_path, {"open": [], "assign": []}, "primal")
    assert families(empty)["assignment"]["n_violated"] == 15


def test_too_many_entries_and_duplicates_are_format(tmp_path, sib_opt):
    long = score(tmp_path, {"open": sib_opt["open"], "assign": sib_opt["assign"] + [1]}, "primal")
    assert long["valid"] is False and "[format] assign has 16 entries but the instance has only 15 customers" in long["error"]
    twice = score(tmp_path, {"open": sib_opt["open"] + [sib_opt["open"][0]], "assign": sib_opt["assign"]}, "primal")
    assert twice["valid"] is False and f"[format] open lists facility {sib_opt['open'][0]} more than once" in twice["error"]


@pytest.mark.parametrize("text, needle", [
    ("", "not valid JSON"),
    ("{", "not valid JSON"),
    ("[1, 2, 3]", "a primal certificate is a JSON object"),
    ('"open"', "a primal certificate is a JSON object"),
    ('{"open": [1, 4, 5]}', "no 'assign'"),
    ('{"assign": [1]}', "no 'open'"),
    ('{}', "no 'open' and no 'assign'"),
    ('{"open": 3, "assign": []}', "'open' must be a list"),
    ('{"open": [], "assign": "all"}', "'assign' must be a list"),
    ('{"open": [], "open": [1], "assign": []}', "appears twice"),
    ('{"open": [NaN], "assign": []}', "NaN is not a finite number"),
    ('{"open": [Infinity], "assign": []}', "Infinity is not a finite number"),
    ("[" * 100000, "not valid JSON"),
    ('{"open": [' + "9" * 5000 + '], "assign": []}', "not valid JSON"),
    ('{"open": [1e99999999999999999999], "assign": []}', "not valid JSON"),
])
def test_malformed_primal_files_are_format(tmp_path, text, needle):
    result = score(tmp_path, text, "primal")
    assert result["valid"] is False and "score" not in result
    assert result["error"].startswith("malformed: [format]") and needle in result["error"]


def test_unreadable_candidates_are_rejected(tmp_path):
    binary = tmp_path / "blob.json"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    assert "not UTF-8" in ev.evaluate(binary, "primal", instance_path(SIBLING))["error"]
    assert "single JSON file" in ev.evaluate(tmp_path, "primal", instance_path(SIBLING))["error"]
    assert "single JSON file" in ev.evaluate(tmp_path / "missing.json", "bound", instance_path(SIBLING))["error"]
    big = tmp_path / "big.json"
    big.write_text('{"open": [], "assign": [' + " " * ev.MAX_FILE_BYTES + "]}", encoding="utf-8")
    assert "larger than" in ev.evaluate(big, "primal", instance_path(SIBLING))["error"]


def test_a_byte_order_mark_is_tolerated(tmp_path, sib_opt):
    path = tmp_path / "bom.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(sib_opt).encode("utf-8"))
    assert ev.evaluate(path, "primal", instance_path(SIBLING))["score"] == -SIBLING_OPTIMUM


def test_claimed_cost_is_ignored(tmp_path, sib_opt):
    result = score(tmp_path, dict(sib_opt, cost=1, score=10 ** 9, valid=True), "primal")
    assert result["score"] == -SIBLING_OPTIMUM
    assert result["diagnostics"]["ignored_keys"] == ["cost", "score", "valid"]


def test_an_open_facility_without_customers_is_paid_for(tmp_path, sib, sib_opt):
    extra = next(i for i in range(sib["m"]) if i not in sib_opt["open"])
    result = score(tmp_path, {"open": sib_opt["open"] + [extra], "assign": sib_opt["assign"]}, "primal")
    assert result["valid"] and result["metrics"]["cost"] == SIBLING_OPTIMUM + sib["fixed_cost"][extra]
    assert result["metrics"]["n_open_unused"] == 1 and result["diagnostics"]["open_unused"] == [extra]


def test_layout_of_the_file_does_not_change_the_verdict(tmp_path, sib_opt):
    plain = score(tmp_path, sib_opt, "primal")
    shuffled = json.dumps({"assign": sib_opt["assign"], "open": sib_opt["open"][::-1]}, indent=4)
    again = score(tmp_path, shuffled, "primal")
    assert again["score"] == plain["score"]
    assert again["diagnostics"]["solution_sha256"] == plain["diagnostics"]["solution_sha256"]
    baseline = ev.evaluate(SIBLING / "problem" / "baseline" / "solution.json", "primal", instance_path(SIBLING))
    assert baseline["diagnostics"]["solution_sha256"] != plain["diagnostics"]["solution_sha256"]


def test_random_feasible_solutions_cost_what_brute_force_says(tmp_path, sib):
    rng = random.Random(11)
    checked = 0
    while checked < 40:
        sol = random_feasible(sib, rng)
        if sol is None:
            continue
        result = score(tmp_path, sol, "primal")
        assert result["valid"] and result["metrics"]["cost"] == brute_cost(sib, sol["open"], sol["assign"])
        assert result["metrics"]["cost"] >= SIBLING_OPTIMUM  # nothing feasible beats the proven optimum
        checked += 1


def test_random_single_mutations_never_slip_through(tmp_path, sib, sib_opt):
    """Move one customer of the optimum at random: the checker must agree with a direct recount."""
    rng = random.Random(5)
    outcomes = set()
    for _ in range(120):
        assign = list(sib_opt["assign"])
        j, i = rng.randrange(sib["n"]), rng.randrange(sib["m"])
        assign[j] = i
        load = [0] * sib["m"]
        for jj, ii in enumerate(assign):
            load[ii] += sib["demand"][jj]
        over = max(load[k] - sib["capacity"][k] for k in range(sib["m"]))
        closed = i not in sib_opt["open"]
        result = score(tmp_path, {"open": sib_opt["open"], "assign": assign}, "primal")
        assert result["valid"] is (over <= 0 and not closed)
        if result["valid"]:
            assert result["metrics"]["cost"] == brute_cost(sib, sib_opt["open"], assign) >= SIBLING_OPTIMUM
        else:
            found = families(result)
            assert ("capacity" in found) is (over > 0) and ("linking" in found) is closed
            if over > 0:
                assert found["capacity"]["max_violation"] == over
        outcomes.add((result["valid"], tuple(sorted(families(result))) if not result["valid"] else ()))
    assert len(outcomes) >= 3  # the mutations exercised feasible, capacity and linking outcomes


# --------------------------------------------------------------------------------- the bound


def test_knapsack_matches_enumeration():
    rng = random.Random(2)
    for trial in range(300):
        k = rng.randrange(0, 9)
        values = [rng.randrange(1, 60) for _ in range(k)]
        weights = [rng.randrange(0, 12) for _ in range(k)]
        capacity = rng.randrange(0, 30)
        best = 0
        for picks in itertools.product((0, 1), repeat=k):
            if sum(w for w, p in zip(weights, picks) if p) <= capacity:
                best = max(best, sum(v for v, p in zip(values, picks) if p))
        got, chosen = ev.knapsack_max(values, weights, capacity)
        assert got == best
        assert sum(values[t] for t in chosen) == best and sum(weights[t] for t in chosen) <= capacity
        assert len(set(chosen)) == len(chosen)


def test_knapsack_edge_cases():
    assert ev.knapsack_max([], [], 10) == (0, [])
    assert ev.knapsack_max([5], [3], 0) == (0, [])
    assert ev.knapsack_max([5], [3], 2) == (0, [])
    assert ev.knapsack_max([5], [3], 3) == (5, [0])
    assert ev.knapsack_max([5, 7], [0, 0], 0) == (12, [0, 1])
    assert ev.knapsack_max([4, 4, 7], [2, 2, 3], 4) == (8, [0, 1])
    big = 10 ** 30  # far beyond 64 bits: Python integers do not overflow
    assert ev.knapsack_max([big, big + 1, big + 2], [1, 1, 1], 2) == (2 * big + 3, [1, 2])


SIBLING_MULTIPLIER_CASES = [
    ["0"] * 15,
    ["1000"] * 15,
    ["-250.5"] * 15,
    ["2500.125"] * 15,
    [str(100 * (j + 1)) for j in range(15)],
    ["1.001", "0.0019999", "-0.0005", "999.9999", "1234.5678", "1e3", "2E2", "0.5", "-7", "3000", "17.25", "450.75", "1e-7", "-1e-7", "0.001"],
]


@pytest.mark.parametrize("case", range(len(SIBLING_MULTIPLIER_CASES) + 6))
def test_bound_matches_brute_force_lagrangian(tmp_path, sib, case):
    """The evaluator's dynamic programme against a full enumeration of the Lagrangian subproblems."""
    if case < len(SIBLING_MULTIPLIER_CASES):
        literals = SIBLING_MULTIPLIER_CASES[case]
    else:
        rng = random.Random(100 + case)
        spread = [3000, 3000, 1500, 800, 6000, 200][case - len(SIBLING_MULTIPLIER_CASES)]
        literals = [f"{rng.uniform(-0.1 * spread, spread):.{rng.randrange(0, 7)}f}" for _ in range(15)]
    result = score(tmp_path, '{"u": [' + ", ".join(literals) + "]}", "bound")
    u_scaled = [floor_scaled(text) for text in literals]
    want = brute_lagrangian(sib, u_scaled)
    assert result["valid"] is True
    assert result["diagnostics"]["bound_scaled"] == want
    assert result["metrics"]["bound_ceil"] == math.ceil(Fraction(want, SCALE))
    assert Fraction(result["score"]) <= Fraction(want, SCALE)
    assert result["score"] == pytest.approx(want / SCALE, abs=1e-9)


def test_shipped_sibling_bounds_match_brute_force(sib, sib_expected):
    for name, want in sib_expected["candidates"].items():
        if want["split"] == "bound" and want["valid"]:
            text = (SIBLING / "candidates_for_testing" / name).read_text(encoding="utf-8")
            literals = text[text.index("[") + 1: text.index("]")].split(",")
            assert brute_lagrangian(sib, [floor_scaled(lit) for lit in literals]) == want["bound_scaled"], name


def test_no_bound_exceeds_the_proven_optimum(tmp_path, sib):
    """Weak duality where it can be checked against the truth, including multipliers near the best ones."""
    best = read(SIBLING / "candidates_for_testing" / "bound_subgradient.json")["u"]
    rng = random.Random(7)
    highest = -math.inf
    for trial in range(150):
        if trial % 3 == 0:
            u = [round(rng.uniform(0, 3000), 3) for _ in range(15)]
        else:
            noise = [0.5, 5, 50, 200][trial % 4]
            u = [round(v + rng.uniform(-noise, noise), 3) for v in best]
        result = score(tmp_path, {"u": u}, "bound")
        assert result["valid"] and result["score"] <= SIBLING_OPTIMUM
        assert result["metrics"]["bound_ceil"] <= SIBLING_OPTIMUM
        highest = max(highest, result["score"])
    assert highest > 0.99 * SIBLING_OPTIMUM  # the sample came close, so the inequality was really tested


def test_best_sibling_bound_closes_the_gap_exactly(tmp_path):
    """On the sibling the Lagrangian bound reaches the proven optimum: certified gap zero."""
    result = ev.evaluate(SIBLING / "candidates_for_testing" / "bound_subgradient.json", "bound", instance_path(SIBLING))
    assert result["diagnostics"]["bound_scaled"] == SCALE * SIBLING_OPTIMUM
    assert result["score"] == float(SIBLING_OPTIMUM) and result["metrics"]["bound_ceil"] == SIBLING_OPTIMUM


def test_every_bound_is_below_every_feasible_cost(tmp_path, sib):
    rng = random.Random(3)
    costs = []
    while len(costs) < 15:
        sol = random_feasible(sib, rng)
        if sol is not None:
            costs.append(score(tmp_path, sol, "primal")["metrics"]["cost"])
    for _ in range(15):
        bound = score(tmp_path, {"u": [round(rng.uniform(0, 2500), 3) for _ in range(15)]}, "bound")["score"]
        assert bound <= min(costs)


def test_lagrangian_diagnostics_are_consistent(tmp_path, sib):
    result = ev.evaluate(SIBLING / "candidates_for_testing" / "bound_subgradient.json", "bound", instance_path(SIBLING))
    diag = result["diagnostics"]
    assert diag["sum_u_scaled"] + sum(min(0, r) for r in diag["reduced_cost_scaled"]) == diag["bound_scaled"]
    assert diag["priced_open"] == [i for i, r in enumerate(diag["reduced_cost_scaled"]) if r < 0]
    assert len(diag["coverage"]) == sib["n"]
    metrics = result["metrics"]
    assert metrics["n_uncovered"] == diag["coverage"].count(0)
    assert metrics["subgradient_norm2"] == sum((1 - k) ** 2 for k in diag["coverage"])
    zero = score(tmp_path, {"u": [0] * 15}, "bound")
    assert zero["score"] == 0.0 and zero["diagnostics"]["priced_open"] == [] and zero["metrics"]["n_uncovered"] == 15


def test_multipliers_are_floored_exactly():
    """Decimal literals are floored to thousandths without ever passing through binary floating point."""
    from decimal import Decimal

    def scaled(*literals: str) -> list[int]:
        cand = json.loads('{"u": [' + ",".join(literals) + "]}", parse_float=Decimal)
        return ev.read_multipliers(cand, len(literals))

    assert scaled("1.001") == [1001]          # 1.001 * 1000 in doubles is 1000.9999999999999
    assert math.floor(1.001 * 1000) == 1000   # which is why the evaluator does not do that
    assert scaled("0.0019999999999999999999999999999999999") == [1]
    assert scaled("-0.0005", "-0.001", "-0.0010000001") == [-1, -1, -2]
    assert scaled("2", "-3", "0", "-0", "-0.0") == [2000, -3000, 0, 0, 0]
    assert scaled("1e3", "2.5E2", "1e-400", "-1e-400") == [1000000, 250000, 0, -1]
    assert scaled("1000000000", "-1000000000", "999999999.9999") == [10 ** 12, -10 ** 12, 999999999999]
    for literal in ("12.345", "0.1", "0.7", "123456.789", "-98765.432"):
        assert scaled(literal) == [floor_scaled(literal)]


@pytest.mark.parametrize("text, needle", [
    ('{"u": [1, 2]}', "[format] u has 2 entries but the instance has 15 customers"),
    ('{"u": 5}', "[format] 'u' must be a list of numbers"),
    ('{"v": []}', "[format] the bound certificate has no 'u'"),
    ('{"open": [1], "assign": [1]}', "it is a primal certificate"),
    ("[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]", "[format] a bound certificate is a JSON object"),
    ('{"u": [true,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}', "[format] u[0] = true is not a number"),
    ('{"u": [0,"1",0,0,0,0,0,0,0,0,0,0,0,0,0]}', '[format] u[1] = "1" is not a number'),
    ('{"u": [0,0,null,0,0,0,0,0,0,0,0,0,0,0,0]}', "[format] u[2] = null is not a number"),
    ('{"u": [0,0,0,[1],0,0,0,0,0,0,0,0,0,0,0]}', "[format] u[3] = a list is not a number"),
    ('{"u": [NaN,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}', "[format] NaN is not a finite number"),
    ('{"u": [0,-Infinity,0,0,0,0,0,0,0,0,0,0,0,0,0]}', "[format] -Infinity is not a finite number"),
    ('{"u": [1000000000.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}', "[magnitude] |u[0]| exceeds 1000000000"),
    ('{"u": [0,-1e400,0,0,0,0,0,0,0,0,0,0,0,0,0]}', "[magnitude] |u[1]| exceeds 1000000000"),
    ('{"u": [0,0,2000000000,0,0,0,0,0,0,0,0,0,0,0,0]}', "[magnitude] |u[2]| exceeds 1000000000"),
])
def test_malformed_bound_files_are_rejected(tmp_path, text, needle):
    result = score(tmp_path, text, "bound")
    assert result["valid"] is False and "score" not in result
    assert result["error"].startswith("malformed: ") and needle in result["error"]


def test_extreme_but_legal_multipliers_give_a_valid_useless_bound(tmp_path, sib):
    for value in (10 ** 9, -10 ** 9):
        result = score(tmp_path, {"u": [value] * 15}, "bound")
        assert result["valid"] is True
        assert result["diagnostics"]["bound_scaled"] == brute_lagrangian(sib, [value * SCALE] * 15)
        assert result["score"] < 0


def test_the_largest_numbers_the_formats_allow_stay_exact(tmp_path, sib):
    """Costs of 1e12 and multipliers of 1e9: products near 1e15 per term, still exact."""
    rng = random.Random(13)
    huge = dict(sib, fixed_cost=[10 ** 12 - rng.randrange(10 ** 6) for _ in range(sib["m"])],
                assign_cost=[[rng.randrange(10 ** 12 + 1) for _ in range(sib["n"])] for _ in range(sib["m"])])
    inst_path = write(tmp_path, huge, "huge_instance.json")
    for literals in (["1000000000"] * 15, ["999999999.999"] * 15, [str(rng.randrange(10 ** 9)) + ".5" for _ in range(15)]):
        result = ev.evaluate(write(tmp_path, '{"u": [' + ",".join(literals) + "]}"), "bound", inst_path)
        want = brute_lagrangian(huge, [floor_scaled(lit) for lit in literals])
        assert result["valid"] is True and result["diagnostics"]["bound_scaled"] == want
        assert Fraction(result["score"]) <= Fraction(want, SCALE)


def test_reported_float_never_exceeds_the_exact_bound():
    rounded_up = 0
    for numerator in list(range(-2000, 2001, 7)) + [MAIN_BEST_BOUND_SCALED, MAIN_GOOD_BOUND_SCALED, 10 ** 15 + 1, -(10 ** 15) - 1, 2 ** 61 - 1]:
        for denominator in (1000, 3, 7):
            exact = Fraction(numerator, denominator)
            got = ev.floor_float(numerator, denominator)
            assert Fraction(got) <= exact < Fraction(math.nextafter(got, math.inf))
            rounded_up += Fraction(numerator / denominator) > exact
    assert rounded_up > 50  # plain division does round up often; the correction branch was exercised


def test_a_combined_file_is_read_by_each_split_separately(tmp_path, sib_opt):
    u = read(SIBLING / "candidates_for_testing" / "bound_subgradient.json")["u"]
    both = dict(sib_opt, u=u)
    primal, bound = score(tmp_path, both, "primal"), score(tmp_path, both, "bound")
    assert primal["score"] == -SIBLING_OPTIMUM and primal["diagnostics"]["ignored_keys"] == ["u"]
    assert bound["score"] == float(SIBLING_OPTIMUM) and bound["diagnostics"]["ignored_keys"] == ["assign", "open"]
    assert -primal["score"] - bound["metrics"]["bound_ceil"] == 0  # certified gap


# ------------------------------------------------------------------------ the main instance


def test_main_instance_story(main_expected):
    """Baseline, good candidate, best known solution, best known bound and the certified gap."""
    main = read(instance_path(EXAMPLE))
    cands = main_expected["candidates"]

    def run(name, split):
        return ev.evaluate(EXAMPLE / "candidates_for_testing" / name, split, instance_path(EXAMPLE))

    baseline = ev.evaluate(EXAMPLE / "problem" / "baseline" / "solution.json", "primal", instance_path(EXAMPLE))
    good, best = run("primal_good.json", "primal"), run("primal_best_known.json", "primal")
    assert (baseline["metrics"]["cost"], good["metrics"]["cost"], best["metrics"]["cost"]) == (MAIN_BASELINE, MAIN_GOOD, MAIN_BEST_KNOWN)
    for name, result in (("primal_good.json", good), ("primal_best_known.json", best)):
        sol = read(EXAMPLE / "candidates_for_testing" / name)
        assert brute_cost(main, sol["open"], sol["assign"]) == result["metrics"]["cost"] == cands[name]["cost"]
    assert MAIN_GOOD < 0.85 * MAIN_BASELINE  # the good candidate beats the baseline clearly

    decent, top = run("bound_subgradient.json", "bound"), run("bound_best_known.json", "bound")
    assert top["diagnostics"]["bound_scaled"] == MAIN_BEST_BOUND_SCALED
    assert decent["diagnostics"]["bound_scaled"] == MAIN_GOOD_BOUND_SCALED
    assert 0 < decent["score"] < top["score"] < MAIN_BEST_KNOWN
    assert top["metrics"]["bound_ceil"] == 61018 and decent["metrics"]["bound_ceil"] == 60936
    gap = MAIN_BEST_KNOWN - top["metrics"]["bound_ceil"]
    assert gap == 293 and gap / MAIN_BEST_KNOWN == pytest.approx(0.004779, abs=1e-6)  # the floor of the certified gap
    first_gap = MAIN_GOOD - decent["metrics"]["bound_ceil"]
    assert first_gap == 1147 and first_gap / MAIN_GOOD == pytest.approx(0.018475, abs=1e-6)
    for name, want in cands.items():  # weak duality across everything shipped
        if want["split"] == "bound" and want["valid"]:
            assert want["bound_scaled"] <= SCALE * MAIN_BEST_KNOWN, name


@pytest.mark.slow
def test_main_bounds_match_the_reference_programme(main_expected):
    """expected.json is not stale: recompute each bound with the pure-integer reference DP."""
    inst = mk.load_instance(instance_path(EXAMPLE))
    for name, want in main_expected["candidates"].items():
        if want["split"] == "bound" and want["valid"]:
            text = (EXAMPLE / "candidates_for_testing" / name).read_text(encoding="utf-8")
            literals = text[text.index("[") + 1: text.index("]")].split(",")
            u_scaled = [floor_scaled(lit) for lit in literals]
            assert mk.lagrangian_reference(inst, u_scaled) == want["bound_scaled"], name
            assert mk.lagrangian(inst, mk.np.array(u_scaled, dtype=mk.np.int64))[0] == want["bound_scaled"], name


def test_main_evaluation_is_deterministic_and_fast():
    import time

    start = time.time()
    first = ev.evaluate(EXAMPLE / "candidates_for_testing" / "bound_best_known.json", "bound", instance_path(EXAMPLE))
    second = ev.evaluate(EXAMPLE / "candidates_for_testing" / "bound_best_known.json", "bound", instance_path(EXAMPLE))
    assert first == second
    assert time.time() - start < 20


# ------------------------------------------------------------------ the tools (not the evaluator)


def test_tool_lagrangians_agree_with_brute_force(sib):
    inst = mk.Instance(sib)
    rng = random.Random(9)
    for _ in range(5):
        u_scaled = [rng.randrange(-200000, 3000000) for _ in range(15)]
        want = brute_lagrangian(sib, u_scaled)
        assert mk.lagrangian_reference(inst, u_scaled) == want
        assert mk.lagrangian(inst, mk.np.array(u_scaled, dtype=mk.np.int64))[0] == want


def test_tool_heuristic_stays_feasible_and_between_the_bounds(sib):
    inst = mk.Instance(sib)
    run = mk.subgradient(inst, 200, 5)
    sol = run["solution"]
    assert mk.is_feasible(inst, sol["open"], sol["assign"])
    assert brute_cost(sib, sol["open"], sol["assign"]) == run["cost"] >= SIBLING_OPTIMUM
    assert run["bound_scaled"] <= SCALE * SIBLING_OPTIMUM
    assert brute_lagrangian(sib, run["u_scaled"]) == run["bound_scaled"]


def test_tool_local_search_never_makes_a_solution_worse(sib):
    inst = mk.Instance(sib)
    rng = random.Random(21)
    improved = 0
    for _ in range(20):
        sol = random_feasible(sib, rng)
        if sol is None:
            continue
        mask = mk.np.zeros(inst.m, dtype=bool)
        mask[sol["open"]] = True
        before = brute_cost(sib, sol["open"], sol["assign"])
        new_mask, new_assign, cost = mk.local_search(inst, mask, mk.np.array(sol["assign"], dtype=mk.np.int64))
        open_list = [int(i) for i in mk.np.nonzero(new_mask)[0]]
        assign = [int(a) for a in new_assign]
        assert mk.is_feasible(inst, open_list, assign)
        assert cost == brute_cost(sib, open_list, assign) <= before and cost >= SIBLING_OPTIMUM
        improved += cost < before
    assert improved >= 10


def test_tool_trap_builders_produce_what_they_claim(sib, sib_opt):
    inst = mk.Instance(sib)
    trap, facts = mk.capacity_plus_one(inst, sib_opt, exact=True)
    load = mk.loads(inst, trap["assign"])
    assert [int(v) for v in load - inst.s if v > 0] == [1] and facts["would_be_cost"] < SIBLING_OPTIMUM
    pair, facility = mk.pair_overload(inst, sib_opt)
    load = mk.loads(inst, pair["assign"])
    assert int(load[facility] - inst.s[facility]) == 1 and sum(1 for v in load - inst.s if v > 0) == 1
    assert pair["open"] == sib_opt["open"]
    dropped, facts = mk.closed_facility(inst, sib_opt)
    assert facts["dropped_facility"] not in dropped["open"] and facts["dropped_facility"] in dropped["assign"]
    skipped, facts = mk.unassigned(inst, sib_opt, 2)
    assert skipped["assign"].count(None) == 2 == facts["n_violated"]


def test_reference_solver_duals_give_a_bound_at_least_the_lp_bound(tmp_path, sib):
    """Guards the dual sign convention: with the sign flipped the certified bound would collapse."""
    pytest.importorskip("scipy")
    ref = _load("solve_reference", EXAMPLE / "tools" / "solve_reference.py")
    lp = ref.solve_lp(ref.build_model(sib, strong=True))
    assert lp["status"] == "optimal" and 0 < lp["bound"] <= SIBLING_OPTIMUM
    path = tmp_path / "u.json"
    path.write_text(ref.multipliers_text(lp["u"]), encoding="utf-8")
    result = ev.evaluate(path, "bound", instance_path(SIBLING))
    assert result["valid"] and lp["bound"] - 0.5 <= result["score"] <= SIBLING_OPTIMUM
    weak = ref.solve_lp(ref.build_model(sib, strong=False))
    assert weak["bound"] < lp["bound"]
    # fixed gap formula; test vector from the research brief: primal 100, dual 95 gives 0.05 (SCIP's formula: 0.0526)
    assert ref.gap(100.0, 95.0) == {"abs": 5.0, "rel": 0.05, "bound_consistent": True}
    assert ref.gap(1.0, -1.0)["rel"] == 2.0 and ref.gap(100.0, 101.0)["bound_consistent"] is False
    assert ref.check_solution(sib, [0], [0] * 15)[-1].startswith("facility 0: load ")
    assert ref.check_solution(sib, [], [0] * 15)[0] == "customer 0 is assigned to closed facility 0"
    assert ref.multipliers_text([-0.0005, 1.2345, 2.0]) == '{\n  "u": [-0.001,1.234,2.000]\n}\n'
    nothing = ref.round_solution(sib, mk.np.zeros(sib["m"] + sib["m"] * sib["n"]))
    assert nothing["open"] == [] and nothing["problems"][-1] == "after rounding, some customer is not assigned exactly once"


@pytest.mark.slow
def test_reference_solver_command_line(tmp_path, capsys):
    """Its two output files become evidence only through the evaluator; check that they do."""
    pytest.importorskip("scipy")
    ref = _load("solve_reference", EXAMPLE / "tools" / "solve_reference.py")
    sol, mult = tmp_path / "sol.json", tmp_path / "u.json"
    assert ref.main(["--instance", str(instance_path(SIBLING)), "--time-limit", "60",
                     "--out-solution", str(sol), "--out-multipliers", str(mult)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["milp"]["status"] == "optimal" and report["solution"]["cost_recomputed"] == SIBLING_OPTIMUM
    assert report["solution"]["feasible_by_this_script"] is True and report["gap_vs_solver_bound"]["abs"] < 1e-6
    assert ev.evaluate(sol, "primal", instance_path(SIBLING))["score"] == -SIBLING_OPTIMUM
    bound = ev.evaluate(mult, "bound", instance_path(SIBLING))
    assert bound["valid"] and report["lp"]["bound"] - 0.5 <= bound["score"] <= SIBLING_OPTIMUM
    assert ref.main(["--instance", str(instance_path(SIBLING)), "--lp-only", "--formulation", "weak"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "milp" not in report and report["formulation"] == "weak" and 0 < report["lp"]["bound"] < 9707


def test_tool_heuristics_report_failure_instead_of_inventing_a_solution(sib):
    inst = mk.Instance(sib)
    one = mk.np.zeros(inst.m, dtype=bool)
    one[0] = True
    assert mk.regret_assignment(inst, one) is None  # one facility cannot hold everyone
    starved = mk.Instance(dict(sib, capacity=[40] * sib["m"]))  # total capacity below total demand
    assert mk.repair(starved, mk.np.zeros(starved.m, dtype=bool), mk.np.arange(starved.m)) is None
    roomy = mk.Instance(dict(sib, capacity=[1000] * sib["m"]))
    alone = {"open": [0], "assign": [0] * sib["n"]}
    assert mk.is_feasible(roomy, alone["open"], alone["assign"]) and mk.pair_overload(roomy, alone) is None
    with pytest.raises(RuntimeError, match="no neighbour overloads"):
        mk.capacity_plus_one(roomy, alone, exact=False)


def test_exact_solver_command_line(tmp_path, capsys, sib):
    out = tmp_path / "optimum.json"
    assert exact_small.main(["--instance", str(instance_path(SIBLING)), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["optimal_cost"] == SIBLING_OPTIMUM
    assert ev.evaluate(out, "primal", instance_path(SIBLING))["score"] == -SIBLING_OPTIMUM
    assert exact_small.cost_of(sib, sorted(set(read(out)["assign"])), read(out)["assign"]) == SIBLING_OPTIMUM
    assert exact_small.main(["--instance", str(instance_path(EXAMPLE))]) == 2
    assert "small instances" in json.loads(capsys.readouterr().out)["error"]
    with pytest.raises(ValueError):
        exact_small.enumerate_all(sib)  # 6^15 assignments is not "tiny"


# ----------------------------------------------------------------------- data and generator


def test_committed_data_match_the_generator(capsys):
    assert prepare.main(["--check"]) == 0
    assert json.loads(capsys.readouterr().out)["matches_generator"] is True


def test_generator_is_deterministic_and_integer():
    a, b = prepare.generate(prepare.MAIN), prepare.generate(prepare.MAIN)
    assert a == b and (a["m"], a["n"]) == (30, 150)
    assert all(type(v) is int for row in a["assign_cost"] for v in row)
    assert prepare.generate(dict(prepare.MAIN, seed=1))["demand"] != a["demand"]
    assert sum(a["capacity"]) >= sum(a["demand"])


@pytest.mark.parametrize("root, cost", [(EXAMPLE, MAIN_BASELINE), (SIBLING, SIBLING_BASELINE)], ids=["main", "sibling"])
def test_manifest_describes_the_committed_files(root, cost):
    import hashlib

    manifest = read(root / "problem" / "data" / "manifest.json")
    data = instance_path(root).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == manifest["files"]["public/instance.json"]["sha256"]
    inst, baseline = read(instance_path(root)), read(root / "problem" / "baseline" / "solution.json")
    assert manifest["baseline"]["cost"] == cost == brute_cost(inst, baseline["open"], baseline["assign"])
    assert prepare.is_feasible(inst, baseline["open"], baseline["assign"])
    assert manifest["totals"] == {"demand": sum(inst["demand"]), "capacity": sum(inst["capacity"])}
    loaded = ev.load_instance(instance_path(root))
    assert (loaded["m"], loaded["n"], loaded["f"], loaded["c"]) == (inst["m"], inst["n"], inst["fixed_cost"], inst["assign_cost"])
    assert loaded["sha256"] == manifest["files"]["public/instance.json"]["sha256"]  # what every verdict cites
    verdict = ev.evaluate(root / "problem" / "baseline" / "solution.json", "primal", instance_path(root))
    assert verdict["diagnostics"]["instance_sha256"] == manifest["files"]["public/instance.json"]["sha256"]


@pytest.mark.parametrize("change, needle", [
    (lambda d: d.pop("demand"), "no 'demand'"),
    (lambda d: d.update(m=7), "fixed_cost must be a list of 7 integers"),
    (lambda d: d.update(n=1.5), "integer sizes"),
    (lambda d: d["demand"].__setitem__(0, 2.5), "instance demand holds 2.5"),
    (lambda d: d["demand"].__setitem__(0, 0), "instance demand holds 0"),
    (lambda d: d["capacity"].__setitem__(1, True), "instance capacity holds true"),
    (lambda d: d["fixed_cost"].__setitem__(2, -1), "instance fixed_cost holds -1"),
    (lambda d: d["assign_cost"].__setitem__(3, [1, 2]), "assign_cost[3] must hold 15 integers"),
    (lambda d: d["assign_cost"][0].__setitem__(0, "7"), 'assign_cost[0] holds "7"'),
    (lambda d: d["assign_cost"].pop(), "assign_cost must have 6 rows"),
])
def test_a_damaged_instance_is_refused(tmp_path, sib, sib_opt, change, needle):
    damaged = json.loads(json.dumps(sib))
    change(damaged)
    result = ev.evaluate(write(tmp_path, sib_opt), "primal", write(tmp_path, damaged, "instance.json"))
    assert result["valid"] is False and result["error"].startswith("instance unusable: ") and needle in result["error"]


def test_an_unreadable_instance_is_refused(tmp_path, sib_opt):
    cand = write(tmp_path, sib_opt)
    for inst_path, needle in ((tmp_path / "nowhere.json", "must be a single JSON file"),
                              (write(tmp_path, "[1, 2]", "list.json"), "the instance must be a JSON object"),
                              (write(tmp_path, "{", "broken.json"), "not valid JSON")):
        result = ev.evaluate(cand, "primal", inst_path)
        assert result["valid"] is False and result["error"].startswith("instance unusable: ") and needle in result["error"]


def test_generator_writes_the_committed_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(prepare, "HERE", tmp_path)
    assert prepare.main([]) == 0
    written = json.loads(capsys.readouterr().out)["files"]
    assert len(written) == 6
    for rel in written:
        assert (tmp_path / rel).read_bytes() == (EXAMPLE / rel).read_bytes().replace(b"\r\n", b"\n"), rel
    (tmp_path / "problem" / "baseline" / "solution.json").write_text("{}", encoding="utf-8")
    assert prepare.main(["--check"]) == 1
    assert json.loads(capsys.readouterr().out)["stale"] == ["problem/baseline/solution.json"]


def test_candidate_generator_writes_the_committed_sibling_files(tmp_path, monkeypatch, capsys):
    import shutil

    for part in ("data", "baseline"):
        shutil.copytree(SIBLING / "problem" / part, tmp_path / "sibling" / "problem" / part)
    monkeypatch.setattr(mk, "ROOT", tmp_path)
    assert mk.main(["--only", "sibling"]) == 0
    written = json.loads(capsys.readouterr().out)["files"]
    assert len(written) == 13
    for rel in written:
        assert (tmp_path / rel).read_bytes() == (EXAMPLE / rel).read_bytes().replace(b"\r\n", b"\n"), rel


@pytest.mark.slow
def test_committed_main_candidates_match_their_generator(capsys):
    """Reruns the 300-step heuristic; the two offline reference certificates are re-checked, not rebuilt."""
    assert mk.main(["--check", "--only", "main"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["matches_generator"] is True and len(report["files"]) == 13


# ------------------------------------------------------------------- the evaluator as a program


def run_cli(tmp_path: Path, candidate: Path, split: str, root: Path = SIBLING) -> tuple[int, dict]:
    out = tmp_path / "result.json"
    proc = subprocess.run([sys.executable, str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(candidate),
                           "--split", split, "--out", str(out), "--instance", str(instance_path(root))],
                          capture_output=True, text=True, timeout=120)
    return proc.returncode, read(out)


def test_the_script_runs_standalone_with_the_contract_arguments(tmp_path):
    """One real process, started the way the host starts it (no third-party package is needed)."""
    code, result = run_cli(tmp_path, SIBLING / "candidates_for_testing" / "primal_trap_capacity_plus_one.json", "primal")
    assert code == 0 and result["valid"] is False and "[capacity]" in result["error"]


def test_command_line_writes_a_result_whatever_happens(tmp_path, capsys):
    cands, out = SIBLING / "candidates_for_testing", tmp_path / "result.json"

    def main(candidate, split):
        code = ev.main(["--candidate", str(candidate), "--split", split, "--out", str(out), "--instance", str(instance_path(SIBLING))])
        return code, read(out), capsys.readouterr().out

    code, result, printed = main(cands / "primal_optimum.json", "primal")
    assert code == 0 and result["valid"] is True and result["score"] == -SIBLING_OPTIMUM and "valid: split primal" in printed
    code, result, printed = main(cands / "primal_trap_capacity_plus_one.json", "primal")
    assert code == 0 and result["valid"] is False and "[capacity]" in result["error"]
    assert json.loads(printed)["families"][0]["name"] == "capacity"
    code, result, _ = main(cands / "bound_subgradient.json", "bound")
    assert code == 0 and result["score"] == float(SIBLING_OPTIMUM)
    code, result, _ = main(cands / "primal_optimum.json", "vault")
    assert code == 0 and result["valid"] is False and "unknown split 'vault'" in result["error"]
    assert ev.main(["--candidate", "x", "--out", str(out)]) == 2
    assert read(out) == {"valid": False, "error": "evaluator called with bad arguments"}
    capsys.readouterr()
    assert ev.main(["--candidate", "x"]) == 2            # nowhere to write: the exit status is all there is
    assert ev.main(["--candidate", "x", "--out"]) == 2   # --out without a value


def test_wrong_certificate_for_the_split_gets_a_hint(tmp_path, sib_opt):
    multipliers = SIBLING / "candidates_for_testing" / "bound_subgradient.json"
    result = ev.evaluate(multipliers, "primal", instance_path(SIBLING))
    assert result["valid"] is False and "it is a bound certificate, score it on the bound split" in result["error"]
    result = score(tmp_path, sib_opt, "bound")
    assert result["valid"] is False and "it is a primal certificate, score it on the primal split" in result["error"]


def test_defensive_branches_of_the_readers():
    """Inputs no JSON file can produce still have defined behaviour."""
    from decimal import Decimal

    assert ev._fraction_off(Decimal("sNaN")) is None
    assert ev._fraction_off(Decimal("2.25")) == 0.25 and ev._fraction_off(Decimal("-7")) == 0.0
    for odd in ("NaN", "-Infinity"):
        with pytest.raises(ev.Reject, match="is not a finite number"):
            ev.read_multipliers({"u": [Decimal(odd)]}, 1)


def test_the_printed_summary_is_always_whole_json(tmp_path):
    """The host shows the last 600 characters of the output next to a rejection; they must parse."""
    assign = [None] * 50 + [2.5] * 50 + [99] * 50
    result = ev.evaluate(write(tmp_path, {"open": [1, 1, 2, 2, 3, 3], "assign": assign}), "primal", instance_path(EXAMPLE))
    assert set(families(result)) == {"format", "integrality", "index_range", "assignment"}
    assert "[format] open lists facility 1 more than once (and 2 more); [integrality] 50 of 156 entries violated" in result["error"]
    assert len(json.dumps({"valid": False, "families": result["diagnostics"]["families"]})) > 560
    line = ev.summary_line(result, "primal")
    assert len(line) <= 560
    assert [fam["name"] for fam in json.loads(line)["families"]] == ["format", "integrality", "index_range", "assignment"]
    assert all("violated_rows" not in fam and fam["n_violated"] >= 3 for fam in json.loads(line)["families"])
    short = ev.evaluate(write(tmp_path, {"open": [], "assign": [0] * 150}), "primal", instance_path(EXAMPLE))
    assert json.loads(ev.summary_line(short, "primal"))["families"][0]["violated_rows"] == list(range(12))
    assert ev.summary_line({"valid": True, "score": -5}, "primal") == "valid: split primal, score -5"


def test_an_internal_failure_still_produces_a_verdict(tmp_path, sib_opt, monkeypatch):
    monkeypatch.setattr(ev, "knapsack_max", lambda values, weights, capacity: (1, []))
    result = score(tmp_path, {"u": [500] * 15}, "bound")
    assert result["valid"] is False and result["error"].startswith("evaluator failure: RuntimeError: knapsack self-check failed")
    monkeypatch.setattr(ev, "check_primal", lambda inst, cand: 1 / 0)
    result = score(tmp_path, sib_opt, "primal")
    assert result["valid"] is False and result["error"].startswith("evaluator failure: ZeroDivisionError")


# ---------------------------------------------------------------- inside the swarm kit (host)


def test_contracts_load_with_the_intended_roles():
    from swarmlab.contract import all_splits, load_contract

    for path, name in ((EXAMPLE / "problem" / "contract.json", "facility-location"), (SIBLING / "problem" / "contract.json", "facility-location-sibling")):
        contract = load_contract(path)
        assert (contract["name"], contract["domain"], contract["regime"]) == (name, "optimization", "exact")
        assert all_splits(contract) == {"primal": "dev", "bound": "aux"}
        assert contract["objective"]["aggregate"] == contract["gate"]["aggregate"] == "exact"
        assert contract["candidate"]["kind"] == "json_solution" and contract["candidate"]["policy"]["lint"] is False
        assert contract["selection_feedback"]["mechanism"] == "raw"
        assert contract["evaluator"]["command"][0] == "{python}" and "--instance" in contract["evaluator"]["command"]
        assert Path(contract["baseline"]["path"]).is_file() and Path(contract["problem_statement"]).is_file()
        assert Path(contract["candidate"]["interface_doc"]).is_file()
    assert load_contract(EXAMPLE / "problem" / "contract.json")["defaults"] == {"groups": 3, "seats": 2, "rounds": 3}


@pytest.mark.slow
def test_end_to_end_run_on_the_sibling(tmp_path):
    """init, score both splits, and let the exact gate decide: the optimum is released, the trap is not."""
    from swarmlab.evaluator import run_eval
    from swarmlab.gate import run_gate
    from swarmlab.paths import RunPaths
    from swarmlab.run import init_run

    cands = SIBLING / "candidates_for_testing"
    state = init_run(str(SIBLING / "problem" / "contract.json"), str(tmp_path / "run"))
    token, paths = state["host_token"], RunPaths(tmp_path / "run")
    assert state["baseline"]["dev_score"] == -SIBLING_BASELINE
    assert state["baseline"]["selection_public_score"] == -SIBLING_BASELINE and state["baseline"]["selection_step"] == 0.0

    optimum = run_eval(paths, str(cands / "primal_optimum.json"), "primal", "test.1")
    assert optimum["valid"] and optimum["public_score"] == -SIBLING_OPTIMUM and optimum["split_role"] == "dev"
    assert optimum["public_metrics"]["cost"] == SIBLING_OPTIMUM and optimum["diagnostics"]["split"] == "primal"

    trap = run_eval(paths, str(cands / "primal_trap_capacity_plus_one.json"), "primal", "test.1")
    assert trap["valid"] is False and trap["error"].startswith("infeasible: [capacity] 1 of 6 rows violated, worst violation 1")
    assert "public_score" not in trap and '"capacity"' in trap["stdout_tail"]

    bound = run_eval(paths, str(cands / "bound_subgradient.json"), "bound", "test.2")
    assert bound["valid"] and bound["split_role"] == "aux" and bound["public_score"] == float(SIBLING_OPTIMUM)
    assert bound["public_metrics"]["bound_ceil"] == SIBLING_OPTIMUM
    assert -optimum["public_score"] - bound["public_metrics"]["bound_ceil"] == 0  # certified gap: proven optimal

    rejected = run_gate(paths, [trap["cand_id"]], 1, token)
    assert rejected["decision"] == "flat" and rejected["challengers"][0]["outcome"] == "invalid"
    assert rejected["champion_after"] == state["baseline"]["cand_id"]
    released = run_gate(paths, [optimum["cand_id"]], 1, token)
    assert released["decision"] == "released" and released["champion_after"] == optimum["cand_id"]
    assert released["challengers"][0]["delta"] == SIBLING_BASELINE - SIBLING_OPTIMUM


@pytest.mark.slow
def test_end_to_end_run_on_the_main_instance(tmp_path):
    from swarmlab.evaluator import run_eval
    from swarmlab.gate import run_gate
    from swarmlab.paths import RunPaths
    from swarmlab.run import init_run

    cands = EXAMPLE / "candidates_for_testing"
    state = init_run(str(EXAMPLE / "problem" / "contract.json"), str(tmp_path / "run"))
    token, paths = state["host_token"], RunPaths(tmp_path / "run")
    assert state["baseline"]["dev_score"] == -MAIN_BASELINE and state["regime"] == "exact"
    assert (paths.context / "PROBLEM.md").is_file() and (paths.context / "CANDIDATE.md").is_file()

    good = run_eval(paths, str(cands / "primal_good.json"), "primal", "A.1", 1, "r1e1")
    cheat = run_eval(paths, str(cands / "primal_cheat_closed_facility.json"), "primal", "A.2", 1, "r1e1")
    assert good["public_score"] == -MAIN_GOOD
    assert cheat["valid"] is False and "[linking]" in cheat["error"]
    bound = run_eval(paths, str(cands / "bound_best_known.json"), "bound", "B.1", 1, "r1e1")
    assert bound["public_score"] == pytest.approx(MAIN_BEST_BOUND_SCALED / SCALE, abs=1e-9)
    assert bound["public_score"] <= MAIN_BEST_BOUND_SCALED / SCALE

    first = run_gate(paths, [good["cand_id"]], 1, token)
    assert first["decision"] == "released" and first["challengers"][0]["delta"] == MAIN_BASELINE - MAIN_GOOD
    second = run_gate(paths, [str(cands / "primal_best_known.json")], 2, token)
    assert second["decision"] == "released" and second["challengers"][0]["delta"] == MAIN_GOOD - MAIN_BEST_KNOWN
    third = run_gate(paths, [good["cand_id"]], 3, token)  # going back to a worse solution is not an improvement
    assert third["decision"] == "flat" and third["champion_after"] == second["champion_after"]
