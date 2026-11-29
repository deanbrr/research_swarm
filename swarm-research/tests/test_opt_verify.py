import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# Known-answer, brute-force and calibration tests for swarmlab.opt_verify.
#
# No known answer below comes from the module under test.  The expected values are the research
# brief's test vectors (research__optimization-verification.json, its fact-check, and the scripts
# behind them), closed forms, published table values, or an independent second computation written
# in this file: exhaustive enumeration, exact rational arithmetic, scipy's LP solver and statistics,
# or Monte Carlo.  A few tests additionally hold two code paths of the module against each other
# (dense against sparse input, floating point against exact arithmetic); each of those paths also
# has an independent check of its own.

import itertools
import json
import math
from fractions import Fraction as F

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.optimize import linprog
from scipy.special import log_ndtr

from swarmlab import opt_verify as ov

# ------------------------------------------------------------------ research data
#
# Fixed-charge facility location of the research brief (numpy default_rng(0): demands U(0.2, 1), then
# shipping costs U(0.001, 0.002); fixed cost 1000; big-M 1e7).  The numbers are written out so the
# tests do not depend on a random stream.  SHIP[i * 6 + j] is the unit cost from facility i to customer j.
DEMAND = [0.7095693498571636, 0.4158293710110963, 0.23277881914895576, 0.2132221084228233, 0.8506161913602179,
          0.9302044618221774]
SHIP = [0.00160663577576718, 0.0017294965609839985, 0.001543624991465423, 0.0019350724237877683, 0.0018158535541215322,
        0.0010027385001701481, 0.0018574042765875693, 0.0010335855753054644, 0.001729655446429944, 0.001175655620602559,
        0.0018631789223498866, 0.0015414612202490918, 0.0012997118905373848, 0.0014226872211976585, 0.001028319671145463,
        0.001124283276499564, 0.0016706244146936305, 0.0016471895115742503]
BIG_M = 1e7
# what HiGHS 1.16.0 returned with status "Optimal", gap 0, objective 0.004520158084153773
HIGHS_Y = [9.302044618221774e-08, 4.158293710110963e-08, 2.0061864687891605e-07]

# Mean-variance portfolio of the research brief (default_rng(7)): Sigma = 0.01 B B' + diag, P = 5 Sigma, q = -mu.
QP_B = [[0.0012301533574825742, 0.2987455375084699, -0.2741378553622176],
        [-0.8905918387572742, -0.45467078517172255, -0.9916465549964624],
        [0.060143602597438485, 1.3402152455545335, -0.49220651855132963],
        [-0.6204748998199404, 0.4898420501851982, 0.35688700816006075],
        [0.10541424899789856, -0.9304680447082047, -0.02925182246327349],
        [0.6953031944582878, -1.344214547285082, -0.45761576104021817],
        [-1.901222739800844, -1.289537739784976, -1.8417350377917323],
        [-0.23509113107468127, -1.2674464814437032, 0.2712643588217015]]
QP_DIAG = [0.011427211150943846, 0.030595552810854812, 0.028648241013011562, 0.04668671092771409, 0.03516905017964042,
           0.03056470586398056, 0.02987493741574017, 0.019900596881093233]
QP_MU = [0.021179402554250586, 0.039240214398531065, 0.08920321208818392, 0.04006067239869952, 0.056953631060220666,
         0.020373424205207595, 0.10300477298017456, 0.035446108106143986]


def _facility():
    """(families, cost, upper, integer_idx) with variables x[i * 6 + j] (18 shipments) followed by y[i] (3 facilities)."""
    nx = 18
    demand_rows = [[1.0 if (v < nx and v % 6 == j) else 0.0 for v in range(nx + 3)] for j in range(6)]
    linking_rows = [[(1.0 if v // 6 == i else 0.0) if v < nx else (-BIG_M if v - nx == i else 0.0) for v in range(nx + 3)]
                    for i in range(3)]
    families = [{"name": "demand", "A": demand_rows, "sense": ">=", "b": DEMAND},
                {"name": "linking", "A": linking_rows, "sense": "<=", "b": 0.0}]
    return families, SHIP + [1000.0] * 3, [BIG_M] * nx + [1.0] * 3, [nx, nx + 1, nx + 2]


def _facility_point(open_set, y):
    """Every customer served from its cheapest open facility; y as given."""
    x = [0.0] * 21
    for j in range(6):
        i = min((i for i in range(3) if open_set[i]), key=lambda i: SHIP[i * 6 + j])
        x[i * 6 + j] = DEMAND[j]
    x[18:] = list(y)
    return x


def _family(rec, name):
    return next(f for f in rec["families"] if f["name"] == name)


def _portfolio():
    B = np.array(QP_B)
    sigma = B @ B.T * 0.01 + np.diag(QP_DIAG)
    return (5.0 * sigma).tolist(), [-m for m in QP_MU]


# ------------------------------------------------------------ round_then_check


def test_round_then_check_catches_the_bigm_trickle_flow():
    """Research vector: HiGHS says optimal 0.0045; after exact rounding the linking rows fail by 2.006."""
    families, cost, upper, int_idx = _facility()
    point = _facility_point((1, 1, 1), HIGHS_Y)
    for i in range(3):  # the reconstruction is the vector HiGHS returned: y_i = shipped_i / M
        assert sum(point[i * 6:(i + 1) * 6]) / BIG_M == pytest.approx(HIGHS_Y[i], rel=1e-14)

    # the solver's own view: at solver tolerances and without rounding, the vector passes and costs 0.0045
    raw = ov.round_then_check(point, families, lower=0.0, upper=upper, tol_abs=1e-6)
    assert raw["feasible"] is True
    assert ov.recompute_objective(cost, point) == pytest.approx(0.004520158084153773, abs=1e-15)

    rec = ov.round_then_check(point, families, integer_idx=int_idx, lower=0.0, upper=upper)
    assert rec["feasible"] is False and rec["error"] is None and rec["n"] == 21
    assert rec["integrality"]["rounded"] is True and rec["integrality"]["n_integer"] == 3
    assert rec["integrality"]["max_dev"] == pytest.approx(2.0061864687891605e-07, rel=1e-12)
    assert rec["integrality"]["n_nonintegral"] == 3
    link = _family(rec, "linking")
    assert link["n_rows"] == 3 and link["n_violated"] == 3 and link["worst_row"] == 2
    assert link["max_abs"] == pytest.approx(2.0061864687891604, abs=1e-12)
    assert link["max_rel"] == pytest.approx(2.0061864687891604, abs=1e-12)  # b = 0, so 1 + |b| = 1
    assert link["sum_abs"] == pytest.approx(sum(DEMAND), abs=1e-12)
    assert _family(rec, "demand")["n_violated"] == 0
    assert _family(rec, "lower_bounds")["n_violated"] == 0 and _family(rec, "upper_bounds")["n_violated"] == 0
    assert rec["x_rounded"][18:] == [0.0, 0.0, 0.0] and rec["x_rounded"][:18] == point[:18]
    # the objective of the point that was actually checked (research: obj_recomputed_rounded)
    assert ov.recompute_objective(cost, rec["x_rounded"]) == pytest.approx(0.00418493605399153, abs=1e-15)


def test_round_then_check_accepts_the_enumerated_optimum():
    families, cost, upper, int_idx = _facility()
    best = None
    for open_set in itertools.product([0, 1], repeat=3):
        if any(open_set):
            x = _facility_point(open_set, [float(v) for v in open_set])
            value = sum(c * v for c, v in zip(cost, x))
            if best is None or value < best[0]:
                best = (value, x)
    assert best[0] == pytest.approx(1000.0049462071529, abs=1e-9)  # research: SCIP, and HiGHS with a 1e-9 tolerance
    rec = ov.round_then_check(best[1], families, integer_idx=int_idx, lower=0.0, upper=upper)
    assert rec["feasible"] is True and all(f["n_violated"] == 0 for f in rec["families"])
    assert rec["integrality"]["max_dev"] == 0.0 and rec["integrality"]["n_nonintegral"] == 0
    assert ov.recompute_objective(cost, rec["x_rounded"]) == pytest.approx(best[0], abs=1e-12)


def test_round_then_check_rejects_mutated_solutions():
    """Mutation cases: each deliberate defect must be reported in the family it belongs to."""
    families, cost, upper, int_idx = _facility()
    good = _facility_point((0, 0, 1), [0.0, 0.0, 1.0])

    def check(x):
        return ov.round_then_check(x, families, integer_idx=int_idx, lower=0.0, upper=upper)

    short = list(good)
    short[2 * 6 + 4] -= 1e-3  # customer 4 gets too little
    rec = check(short)
    dem = _family(rec, "demand")
    assert rec["feasible"] is False and dem["n_violated"] == 1 and dem["worst_row"] == 4
    assert dem["max_abs"] == pytest.approx(1e-3, abs=1e-12)
    assert dem["max_rel"] == pytest.approx(1e-3 / (1.0 + DEMAND[4]), abs=1e-12)
    assert _family(rec, "linking")["n_violated"] == 0

    closed = list(good)
    closed[20] = 0.4  # rounds to 0: the facility that ships everything is closed
    rec = check(closed)
    assert rec["feasible"] is False and _family(rec, "linking")["n_violated"] == 1
    assert _family(rec, "linking")["max_abs"] == pytest.approx(sum(DEMAND), abs=1e-12)
    assert rec["integrality"]["max_dev"] == pytest.approx(0.4) and rec["integrality"]["n_nonintegral"] == 1

    half_open = list(good)
    half_open[20] = 0.6  # rounds to 1: feasible, and the objective must be charged the full fixed cost
    rec = check(half_open)
    assert rec["feasible"] is True and rec["x_rounded"][20] == 1.0
    assert ov.recompute_objective(cost, rec["x_rounded"]) == pytest.approx(1000.0049462071529, abs=1e-9)
    assert ov.recompute_objective(cost, half_open) == pytest.approx(600.0049462071529, abs=1e-9)  # the claim to distrust

    negative = list(good)
    negative[3] = -1e-3
    rec = check(negative)
    low = _family(rec, "lower_bounds")
    assert rec["feasible"] is False and low["n_violated"] == 1 and low["worst_row"] == 3
    assert low["max_abs"] == pytest.approx(1e-3) and low["n_rows"] == 21

    twice = list(good)
    twice[20] = 2.0
    rec = check(twice)
    up = _family(rec, "upper_bounds")
    assert rec["feasible"] is False and up["n_violated"] == 1 and up["worst_row"] == 20 and up["max_abs"] == 1.0


def test_round_then_check_residual_by_sense():
    for sense, b, expected in [("<=", 2.5, 0.5), ("<=", 3.5, 0.0), (">=", 3.5, 0.5), (">=", 2.5, 0.0),
                               ("==", 2.5, 0.5), ("==", 3.5, 0.5), ("==", 3.0, 0.0)]:
        rec = ov.round_then_check([2.0, 1.0], [{"name": "r", "A": [[1.0, 1.0]], "sense": sense, "b": [b]}])
        fam = rec["families"][0]
        assert fam["max_abs"] == expected and fam["sum_abs"] == expected
        assert fam["max_rel"] == expected / (1.0 + abs(b))
        assert rec["feasible"] is (expected == 0.0)
        assert fam["worst_row"] == (0 if expected else None)


def test_round_then_check_tolerance_formula():
    """A row is violated iff residual > tol_abs + tol_rel * (1 + |b|); all numbers here are dyadic, so exact."""
    fam = [{"name": "r", "A": [[1.0]], "sense": "<=", "b": [3.0]}]  # residual 0.5, 1 + |b| = 4
    assert ov.round_then_check([3.5], fam, tol_abs=0.5)["feasible"] is True  # equal to the tolerance: not a violation
    assert ov.round_then_check([3.5], fam, tol_abs=0.4375)["feasible"] is False
    assert ov.round_then_check([3.5], fam, tol_abs=0.0, tol_rel=0.125)["feasible"] is True
    assert ov.round_then_check([3.5], fam, tol_abs=0.0, tol_rel=0.0625)["feasible"] is False
    assert ov.round_then_check([3.5], fam, tol_abs=0.25, tol_rel=0.0625)["feasible"] is True
    rec = ov.round_then_check([3.5], fam, tol_abs=0.25, tol_rel=0.03125)
    assert rec["feasible"] is False and rec["tol_abs"] == 0.25 and rec["tol_rel"] == 0.03125


def test_round_then_check_rounds_half_to_even_and_reports_deviation():
    rec = ov.round_then_check([0.5, 1.5, 2.5, -0.5, 7.25, 0.3], [], integer_idx=[0, 1, 2, 3, 4])
    assert rec["x_rounded"] == [0.0, 2.0, 2.0, 0.0, 7.0, 0.3]
    assert all(math.copysign(1.0, v) == 1.0 for v in rec["x_rounded"][:4])  # no negative zero
    assert rec["integrality"] == {"rounded": True, "n_integer": 5, "max_dev": 0.5, "n_nonintegral": 5}
    assert rec["feasible"] is True and rec["families"] == []
    # n_nonintegral counts integer variables moved by more than tol_abs
    rec = ov.round_then_check([1.0 + 2**-40, 3.0, 4.4], [], integer_idx=[0, 1, 2], tol_abs=1e-9)
    assert rec["integrality"]["n_nonintegral"] == 1 and rec["integrality"]["max_dev"] == pytest.approx(0.4)


def test_round_then_check_decides_cancelling_rows_exactly():
    """Floating point gets this row wrong by a whole unit; the verdict must not."""
    assert (1e16 + 1.0) - 1e16 == 0.0  # the trap: the true activity is 1
    fam = [{"name": "cancel", "A": [[1e16, 1.0, -1e16]], "sense": "<=", "b": [0.5]}]
    rec = ov.round_then_check([1.0, 1.0, 1.0], fam)
    assert rec["feasible"] is False and rec["families"][0]["n_violated"] == 1
    assert rec["families"][0]["max_abs"] == 0.5
    # same row, satisfied: activity 1 <= 1.5 although a naive sum could report anything in [0, 2]
    fam[0]["b"] = [1.5]
    assert ov.round_then_check([1.0, 1.0, 1.0], fam)["feasible"] is True
    # with zero tolerance the verdict follows the exact activity, one unit in the last place either way
    exact_activity = F(0.1) * 3 + F(0.2) * 5 + F(0.3) * 7
    nearest = float(exact_activity)
    for b, expected in ((nearest, exact_activity <= F(nearest)), (math.nextafter(nearest, math.inf), True),
                        (math.nextafter(nearest, -math.inf), False)):
        tight = [{"name": "t", "A": [[0.1, 0.2, 0.3]], "sense": "<=", "b": [b]}]
        assert ov.round_then_check([3.0, 5.0, 7.0], tight, tol_abs=0.0)["feasible"] is expected
        mirrored = [{"name": "t", "A": [[0.1, 0.2, 0.3]], "sense": ">=", "b": [b]}]
        assert ov.round_then_check([3.0, 5.0, 7.0], mirrored, tol_abs=0.0)["feasible"] is (exact_activity >= F(b))


def _reference_violations(x, families, integer_idx, lower, upper, tol_abs, tol_rel):
    """The specification of round_then_check in exact rationals: no numpy and no float arithmetic on the data."""
    xr = [F(v) for v in x]
    for j in integer_idx:
        xr[j] = F(round(x[j]))  # Python rounds half to even

    def violated(residual, b):
        return residual > F(tol_abs + tol_rel * (1.0 + abs(b)))

    counts = {"lower_bounds": sum(1 for j, l in enumerate(lower) if l is not None and violated(max(F(l) - xr[j], 0), l)),
              "upper_bounds": sum(1 for j, u in enumerate(upper) if u is not None and violated(max(xr[j] - F(u), 0), u))}
    for fam in families:
        bad = 0
        for row, b in zip(fam["A"], fam["b"]):
            d = sum(F(a) * v for a, v in zip(row, xr)) - F(b)
            residual = max(d, 0) if fam["sense"] == "<=" else (max(-d, 0) if fam["sense"] == ">=" else abs(d))
            bad += violated(residual, b)
        counts[fam["name"]] = bad
    return counts


def _triplets(family):
    trip = [[i, j, v] for i, row in enumerate(family["A"]) for j, v in enumerate(row) if v != 0.0]
    return {"name": family["name"], "A": trip, "n_rows": len(family["A"]), "sense": family["sense"], "b": family["b"]}


def test_round_then_check_matches_exact_reference_on_adversarial_instances():
    """Rows are placed at, just inside and just outside their threshold, with magnitudes from 1e-3 to 1e8."""
    rng = np.random.default_rng(20261128)
    n_boundary = 0
    for _ in range(160):
        n = int(rng.integers(2, 6))
        x = (rng.normal(size=n) * 10.0 ** rng.integers(-3, 9, size=n)).tolist()
        int_idx = sorted(rng.choice(n, size=int(rng.integers(0, n)), replace=False).tolist())
        tol_abs, tol_rel = float(rng.choice([0.0, 1e-9, 1e-6])), float(rng.choice([0.0, 1e-9]))
        xr = [F(round(v)) if j in int_idx else F(v) for j, v in enumerate(x)]
        families = []
        for name, sense in (("le", "<="), ("ge", ">="), ("eq", "==")):
            rows, rhs = [], []
            for _ in range(int(rng.integers(1, 5))):
                row = (rng.normal(size=n) * 10.0 ** rng.integers(-3, 9, size=n)).tolist()
                act = float(sum(F(a) * v for a, v in zip(row, xr)))
                thr = tol_abs + tol_rel * (1.0 + abs(act))
                shift = float(rng.choice([0.0, thr, -thr, 2.0 * thr, -2.0 * thr, 1.0, -1.0, 4e-16 * abs(act), -4e-16 * abs(act)]))
                rows.append(row)
                rhs.append(act + shift)
            families.append({"name": name, "A": rows, "sense": sense, "b": rhs})
        lower = [None if rng.random() < 0.3 else float(v) - float(rng.choice([0.0, tol_abs, 1.0, -1e-12 * abs(v) - tol_abs]))
                 for v in map(float, xr)]
        upper = [None if rng.random() < 0.3 else float(v) + float(rng.choice([0.0, tol_abs, 1.0, -1e-12 * abs(v) - tol_abs]))
                 for v in map(float, xr)]
        lower = [l if (l is None or u is None or l <= u) else u for l, u in zip(lower, upper)]
        expected = _reference_violations(x, families, int_idx, lower, upper, tol_abs, tol_rel)
        for form in (families, [_triplets(f) for f in families]):
            rec = ov.round_then_check(x, form, integer_idx=int_idx, lower=lower, upper=upper, tol_abs=tol_abs, tol_rel=tol_rel)
            got = {f["name"]: f["n_violated"] for f in rec["families"]}
            for name, count in expected.items():
                assert got.get(name, 0) == count
            assert rec["feasible"] is (sum(expected.values()) == 0)
        n_boundary += sum(expected.values()) > 0
    assert 30 < n_boundary < 160  # both verdicts occur


def test_round_then_check_sparse_and_dense_forms_agree():
    families, _, upper, int_idx = _facility()
    point = _facility_point((1, 1, 1), HIGHS_Y)
    dense = ov.round_then_check(point, families, integer_idx=int_idx, lower=0.0, upper=upper)
    sparse = ov.round_then_check(point, [_triplets(f) for f in families], integer_idx=int_idx, lower=0.0, upper=upper)
    assert sparse["feasible"] == dense["feasible"] and sparse["x_rounded"] == dense["x_rounded"]
    for a, b in zip(dense["families"], sparse["families"]):
        assert (a["name"], a["n_rows"], a["n_violated"], a["worst_row"]) == (b["name"], b["n_rows"], b["n_violated"], b["worst_row"])
        assert a["max_abs"] == pytest.approx(b["max_abs"], abs=1e-12) and a["sum_abs"] == pytest.approx(b["sum_abs"], abs=1e-12)
    # duplicate triplets add up, and a family may have rows without entries
    fam = [{"name": "dup", "A": [[0, 0, 1.0], [0, 0, 1.0], [2, 1, 1.0]], "n_rows": 3, "sense": "<=", "b": [1.5, -1.0, 5.0]}]
    rec = ov.round_then_check([1.0, 2.0], fam)
    assert rec["families"][0]["n_violated"] == 2 and rec["families"][0]["max_abs"] == 1.0  # rows 0 (2 > 1.5) and 1 (0 > -1)
    assert rec["families"][0]["sum_abs"] == 1.5


def test_round_then_check_never_raises_on_a_bad_solution():
    fam = [{"name": "r", "A": [[1.0, 1.0]], "sense": "<=", "b": [1.0]}]
    for bad in ([0.5], [0.1, 0.2, 0.3], [0.1, float("nan")], [float("inf"), 0.0], ["a", "b"], None, 3.0, "xy",
                {"x": 1}, [[0.1, 0.2]], [10**400, 0], [None, 0.0]):
        rec = ov.round_then_check(bad, fam, integer_idx=[0])
        assert rec["feasible"] is False and isinstance(rec["error"], str) and rec["x_rounded"] is None
        json.dumps(rec)
    # without anything that fixes the number of variables, an index beyond x is the claim's problem
    sparse = [{"name": "s", "A": [[0, 4, 1.0]], "n_rows": 1, "sense": "<=", "b": [1.0]}]
    assert ov.round_then_check([0.0, 0.0], sparse)["error"] is not None
    assert ov.round_then_check([0.0] * 5, sparse)["feasible"] is True
    assert ov.round_then_check([0.0, 0.0], [], integer_idx=[3])["error"] is not None


def test_round_then_check_rejects_malformed_problem_data():
    ok = [{"name": "r", "A": [[1.0, 1.0]], "sense": "<=", "b": [1.0]}]
    bad_inputs = [
        dict(families=[{"name": "r", "A": [[1.0, 1.0]], "sense": "<", "b": [1.0]}]),
        dict(families=[{"name": "r", "A": [[1.0, 1.0]], "sense": "<=", "b": [1.0, 2.0]}]),
        dict(families=[{"name": "r", "A": [[1.0, 1.0]], "b": [1.0]}]),
        dict(families=[{"name": "r", "A": [[1.0, float("nan")]], "sense": "<=", "b": [1.0]}]),
        dict(families=[{"name": "r", "A": [[1.0, 1.0]], "sense": "<=", "b": [float("inf")]}]),
        dict(families=[{"name": "r", "A": [[1.0, 1.0], [1.0]], "sense": "<=", "b": [1.0, 1.0]}]),
        dict(families=ok + [{"name": "q", "A": [[1.0, 1.0, 1.0]], "sense": "<=", "b": [1.0]}]),
        dict(families=[{"name": "s", "A": [[2, 0, 1.0]], "n_rows": 2, "sense": "<=", "b": [1.0, 1.0]}]),
        dict(families=[{"name": "s", "A": [[0, 0.5, 1.0]], "n_rows": 1, "sense": "<=", "b": [1.0]}]),
        dict(families=ok + [{"name": "s", "A": [[0, 2, 1.0]], "n_rows": 1, "sense": "<=", "b": [1.0]}]),
        dict(families={"r": ok[0]}),
        dict(families=ok, integer_idx=[0, 0]),
        dict(families=ok, integer_idx=[True, False]),
        dict(families=ok, integer_idx=[2]),
        dict(families=ok, integer_idx=[0.5]),
        dict(families=ok, lower=[0.0, 0.0, 0.0]),
        dict(families=ok, lower=[1.0, 1.0], upper=[0.0, 2.0]),
        dict(families=ok, lower=[float("inf"), 0.0]),
        dict(families=ok, tol_abs=-1.0),
        dict(families=ok, tol_rel=float("nan")),
    ]
    for kwargs in bad_inputs:
        with pytest.raises(ValueError):
            ov.round_then_check([0.2, 0.3], **kwargs)


def test_round_then_check_bound_forms():
    fam = [{"name": "r", "A": [[1.0, 1.0, 1.0]], "sense": "<=", "b": 10.0}]
    rec = ov.round_then_check([0.5, -2.0, 4.0], fam, lower=[0.0, None, float("-inf")], upper=[None, "1/2", 3.5])
    assert _family(rec, "lower_bounds")["n_rows"] == 1 and _family(rec, "upper_bounds")["n_rows"] == 2
    assert _family(rec, "upper_bounds")["n_violated"] == 1 and _family(rec, "upper_bounds")["worst_row"] == 2
    assert _family(rec, "upper_bounds")["max_abs"] == 0.5 and _family(rec, "upper_bounds")["max_rel"] == 0.5 / 4.5
    rec = ov.round_then_check([0.5, -2.0, 4.0], fam)  # no bounds: no bound families
    assert [f["name"] for f in rec["families"]] == ["r"] and rec["feasible"] is True


def test_round_then_check_family_forms_and_the_dense_triplet_ambiguity():
    # a family without rows is legal and counts nothing
    rec = ov.round_then_check([1.0, 2.0], [{"name": "none", "A": [], "sense": "<=", "b": []},
                                           {"name": "empty", "A": [], "n_rows": 2, "sense": ">=", "b": [0.0, 1.0]}])
    assert rec["families"][0] == {"name": "none", "sense": "<=", "n_rows": 0, "n_violated": 0, "max_abs": 0.0, "max_rel": 0.0,
                                  "sum_abs": 0.0, "worst_row": None}
    assert rec["families"][1]["n_violated"] == 1 and rec["families"][1]["worst_row"] == 1  # 0 >= 1 fails
    # two rows of three numbers: a dense 2 x 3 matrix and two triplets are different constraints
    dense = [[1, 0, 1], [0, 1, 1]]
    x = [0.25, 0.5, 2.0]
    as_dense = ov.round_then_check(x, [{"name": "f", "A": dense, "sense": "<=", "b": [2.0, 2.0]}])
    assert as_dense["families"][0]["n_violated"] == 2  # 2.25 and 2.5 exceed 2
    explicit = ov.round_then_check(x, [{"name": "f", "A": dense, "n_rows": 2, "format": "dense", "sense": "<=", "b": [2.0, 2.0]}])
    assert explicit["families"] == as_dense["families"]
    as_triplets = ov.round_then_check(x, [{"name": "f", "A": dense, "n_rows": 2, "format": "triplets", "sense": "<=", "b": [2.0, 2.0]}])
    assert as_triplets["families"][0]["n_violated"] == 0  # rows: 1 * x1 = 0.5 and 1 * x0 = 0.25
    # with n_rows but no format the reading is not decidable on three variables: it must not be guessed
    unclear = [{"name": "f", "A": dense, "n_rows": 2, "sense": "<=", "b": [2.0, 2.0]}]
    rec = ov.round_then_check(x, unclear)
    assert rec["feasible"] is False and "format" in rec["error"]
    with pytest.raises(ValueError, match="format"):
        ov.round_then_check(x, unclear, lower=[0.0, 0.0, 0.0])  # the bounds fix three variables: a data error
    # on any other number of variables the same record can only be triplets
    assert ov.round_then_check(x + [9.0], unclear)["families"][0]["n_violated"] == 0
    for fam in ({"name": "f", "A": dense, "n_rows": 3, "format": "dense", "sense": "<=", "b": [2.0, 2.0]},
                {"name": "f", "A": dense, "format": "triplets", "sense": "<=", "b": [2.0, 2.0]},
                {"name": "f", "A": dense, "format": "csr", "sense": "<=", "b": [2.0, 2.0]},
                {"name": "f", "A": [0, 1, 2.0], "n_rows": 1, "sense": "<=", "b": [2.0]},
                {"name": "f", "A": [[0, 1, 2.0]], "n_rows": -1, "sense": "<=", "b": []},
                {"name": "f", "A": [[0, 1, 2.0, 4.0]], "n_rows": 1, "sense": "<=", "b": [2.0]}):
        with pytest.raises(ValueError):
            ov.round_then_check(x, [fam])
    for families in (None, 5, "families", [["A", "sense", "b"]]):
        with pytest.raises(ValueError):
            ov.round_then_check(x, families)
    with pytest.raises(ValueError):
        ov.round_then_check(x, [], integer_idx=3)


def test_round_then_check_survives_activities_beyond_double_range():
    fam = [{"name": "huge", "A": [[1e308, 1e308]], "sense": "<=", "b": [0.0]},
           {"name": "cancel", "A": [[1e308, -1e308]], "sense": "==", "b": [0.0]}]
    rec = ov.round_then_check([10.0, 10.0], fam, integer_idx=None)
    assert rec["feasible"] is False
    assert _family(rec, "huge")["n_violated"] == 1 and _family(rec, "huge")["max_abs"] == math.inf
    assert _family(rec, "cancel")["n_violated"] == 0 and _family(rec, "cancel")["max_abs"] == 0.0  # inf - inf in floats
    json.dumps(rec)
    # a tolerance that overflows to infinity accepts everything, including a row the floats cannot evaluate
    loose = [{"name": "cancel", "A": [[1e308, -1e308]], "sense": "==", "b": [1e300]}]
    assert ov.round_then_check([10.0, 10.0], loose, tol_rel=1e300)["feasible"] is True
    assert ov.round_then_check([10.0, 10.0], loose, tol_rel=1e-9)["feasible"] is False  # residual 1e300 against 1e291


# ---------------------------------------------------------- recompute_objective


def test_recompute_objective_convention_and_forms():
    # constant + c'x + 0.5 x'Qx:  1 + (1*1 + 2*2) + 0.5 * (2*1 + 2*4) = 11
    assert ov.recompute_objective([1, 2], [1, 2], Q=[[2, 0], [0, 2]], constant=1.0) == 11.0
    assert ov.recompute_objective([1, 2], [1, 2]) == 5.0
    # only the symmetric part of Q matters: [[0, 4], [0, 0]] and [[0, 2], [2, 0]] give 0.5 * 4 * x0 * x1
    assert ov.recompute_objective([0, 0], [3, 5], Q=[[0, 4], [0, 0]]) == 30.0
    assert ov.recompute_objective([0, 0], [3, 5], Q=[[0, 2], [2, 0]]) == 30.0
    assert ov.recompute_objective([0, 0], [3, 5], Q={"n_rows": 2, "triplets": [[0, 1, 4.0]]}) == 30.0
    # the linear part is summed without cancellation error
    assert ov.recompute_objective([1e16, 1.0, -1e16], [1.0, 1.0, 1.0]) == 1.0
    assert ov.recompute_objective(["1/2", 2], np.array([2.0, 1.0]), constant="1/4") == 3.25  # rationals as text
    for bad in (dict(c=3, x=[1]), dict(c="12", x=[1, 2]), dict(c=[1, 2], x={"a": 1, "b": 2}), dict(c=[[1, 2]], x=[1, 2])):
        with pytest.raises(ValueError):
            ov.recompute_objective(**bad)
    for bad in (dict(c=[1, 2], x=[1]), dict(c=[1, 2], x=[1, float("nan")]), dict(c=[1, float("inf")], x=[1, 1]),
                dict(c=[1, 2], x=[1, 2], Q=[[1, 0]]), dict(c=[1, 2], x=[1, 2], Q=[[1, 0, 0], [0, 1, 0]]),
                dict(c=[1, 2], x=[1, 2], constant=float("nan")), dict(c=[1e200, 1.0], x=[1e200, 1.0])):
        with pytest.raises(ValueError):
            ov.recompute_objective(**bad)


def test_recompute_objective_against_exact_rationals():
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = int(rng.integers(1, 7))
        c, x = rng.normal(size=n).tolist(), rng.normal(size=n).tolist()
        Q = rng.normal(size=(n, n)).tolist()
        const = float(rng.normal())
        exact = F(const) + sum(F(a) * F(b) for a, b in zip(c, x)) + sum(F(x[i]) * F(Q[i][j]) * F(x[j]) for i in range(n) for j in range(n)) / 2
        assert ov.recompute_objective(c, x, Q=Q, constant=const) == pytest.approx(float(exact), rel=1e-12, abs=1e-12)


# ------------------------------------------------------------------ dual_bound_lp

LP_C, LP_A, LP_B = [-1, -2], [[1, 1], [1, 3]], [4, 6]  # research vector: box [0, 3]^2, optimum -5


@pytest.mark.parametrize("lam, expected, clipped", [
    ([0, F(2, 3)], "-5", 0),  # the optimal duals reach the optimum
    ([F(1, 10), F(3, 5)], "-26/5", 0),  # perturbed duals: weaker, still valid
    ([7, -2], "-28", 1),  # garbage: the negative entry is clipped
    ([0, 0], "-9", 0),  # no multipliers: the box bound
    (["0", "2/3"], "-5", 0),  # rationals as strings, as they arrive from JSON
])
def test_dual_bound_research_vectors(lam, expected, clipped):
    rec = ov.dual_bound_lp(LP_C, LP_A, LP_B, lam, [0, 0], [3, 3])
    assert rec["exact"] == expected and rec["bound"] == float(F(expected))
    assert rec["arithmetic"] == "rational" and rec["rigorous"] is True and rec["finite"] is True
    assert rec["n_clipped"] == clipped and rec["error"] is None and rec["unbounded_var"] is None
    assert F(rec["exact"]) <= -5


def test_dual_bound_vector_optimum_is_minus_five():
    res = linprog(LP_C, A_ub=LP_A, b_ub=LP_B, bounds=[(0, 3), (0, 3)], method="highs")
    assert res.fun == pytest.approx(-5.0, abs=1e-9)
    lam = (-res.ineqlin.marginals).tolist()  # the convention stated in the research brief
    assert lam == pytest.approx([0.0, 2.0 / 3.0], abs=1e-9)
    assert ov.dual_bound_lp(LP_C, LP_A, LP_B, lam, [0, 0], [3, 3])["bound"] == pytest.approx(-5.0, abs=1e-9)
    assert ov.dual_bound_lp(LP_C, LP_A, LP_B, lam, [0, 0], [3, 3], exact=False)["bound"] == pytest.approx(-5.0, abs=1e-9)


def _random_ip(rng, senses_pool=("<=", ">=", "==")):
    """A small integer program that is feasible by construction (a hidden point x0 satisfies every row)."""
    n, m = int(rng.integers(2, 4)), int(rng.integers(1, 4))
    lo = [int(v) for v in rng.integers(-2, 1, size=n)]
    hi = [l + int(w) for l, w in zip(lo, rng.integers(1, 4, size=n))]
    x0 = [int(rng.integers(l, h + 1)) for l, h in zip(lo, hi)]
    A = [[int(v) for v in row] for row in rng.integers(-3, 4, size=(m, n))]
    senses = [str(rng.choice(senses_pool)) for _ in range(m)]
    b = []
    for row, s in zip(A, senses):
        act = sum(a * v for a, v in zip(row, x0))
        b.append(act + int(rng.integers(0, 4)) if s == "<=" else (act - int(rng.integers(0, 4)) if s == ">=" else act))
    return [int(v) for v in rng.integers(-5, 6, size=n)], A, b, senses, lo, hi


def _holds(act, sense, b):
    return act <= b if sense == "<=" else (act >= b if sense == ">=" else act == b)


def _ip_optimum(c, A, b, senses, lo, hi):
    values = [sum(ci * xi for ci, xi in zip(c, p)) for p in itertools.product(*[range(l, h + 1) for l, h in zip(lo, hi)])
              if all(_holds(sum(a * v for a, v in zip(row, p)), s, bi) for row, s, bi in zip(A, senses, b))]
    return min(values)


def _random_multipliers(rng, m):
    kind = int(rng.integers(0, 4))
    if kind == 0:
        return [F(int(rng.integers(-8, 9)), int(rng.integers(1, 8))) for _ in range(m)]
    if kind == 1:
        return rng.normal(size=m).tolist()
    if kind == 2:
        return (rng.normal(size=m) * 100.0).tolist()
    return [0] * m


def test_dual_bound_never_exceeds_the_enumerated_optimum():
    """Brute force: for random integer programs and arbitrary multipliers the bound is below the true optimum."""
    rng = np.random.default_rng(11)
    n_tight = 0
    for trial in range(180):
        pool = ("<=",) if trial % 4 == 0 else ("<=", ">=", "==")
        c, A, b, senses, lo, hi = _random_ip(rng, pool)
        opt = _ip_optimum(c, A, b, senses, lo, hi)
        for _ in range(5):
            lam = _random_multipliers(rng, len(b))
            rec = ov.dual_bound_lp(c, A, b, lam, lo, hi, senses=None if pool == ("<=",) else senses)
            assert rec["finite"] and rec["error"] is None
            exact = F(rec["exact"])
            assert exact <= opt  # weak duality, in exact arithmetic
            assert F(rec["bound"]) <= exact < F(math.nextafter(rec["bound"], math.inf))  # the float is rounded down
            fl = ov.dual_bound_lp(c, A, b, lam, lo, hi, exact=False, senses=None if pool == ("<=",) else senses)
            assert fl["bound"] == pytest.approx(float(exact), rel=1e-9, abs=1e-9) and fl["rigorous"] is False
            assert fl["n_clipped"] == rec["n_clipped"]
            sparse = {"n_rows": len(b), "triplets": [[i, j, v] for i, row in enumerate(A) for j, v in enumerate(row) if v]}
            assert ov.dual_bound_lp(c, sparse, b, lam, lo, hi, senses=None if pool == ("<=",) else senses)["exact"] == rec["exact"]
            n_tight += exact == opt
    assert n_tight > 0  # the bound is not vacuous: it is attained for some multipliers


def _lp_with_duals(c, A, b, senses, lo, hi):
    """LP optimum and multipliers in the convention L = c'x + mu'(Ax - b), from scipy's HiGHS."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    ub = [i for i, s in enumerate(senses) if s != "=="]
    eq = [i for i, s in enumerate(senses) if s == "=="]
    sign = np.array([1.0 if senses[i] == "<=" else -1.0 for i in ub])
    res = linprog(c, A_ub=sign[:, None] * A[ub] if ub else None, b_ub=sign * b[ub] if ub else None,
                  A_eq=A[eq] if eq else None, b_eq=b[eq] if eq else None, bounds=list(zip(lo, hi)), method="highs")
    assert res.status == 0
    mu = np.zeros(len(b))
    if ub:
        mu[ub] = -sign * res.ineqlin.marginals
    if eq:
        mu[eq] = -res.eqlin.marginals
    return float(res.fun), mu.tolist()


def test_dual_bound_equals_lp_optimum_at_solver_duals_and_is_below_it_otherwise():
    """Strong duality with scipy's marginals (mu = -marginals for every row type); weak duality for anything else."""
    rng = np.random.default_rng(12)
    for _ in range(120):
        c, A, b, senses, lo, hi = _random_ip(rng)
        lp_opt, mu = _lp_with_duals(c, A, b, senses, lo, hi)
        rec = ov.dual_bound_lp(c, A, b, mu, lo, hi, senses=senses)
        assert lp_opt - 1e-6 <= rec["bound"] <= lp_opt + 1e-7
        garbage = ov.dual_bound_lp(c, A, b, _random_multipliers(rng, len(b)), lo, hi, senses=senses)
        assert garbage["bound"] <= lp_opt + 1e-7
        # the opposite sign convention is never better, and its wrong-signed entries are clipped
        flipped = ov.dual_bound_lp(c, A, b, [-v for v in mu], lo, hi, senses=senses)
        assert flipped["bound"] <= lp_opt + 1e-7
        expected_clips = sum(1 for v, s in zip(mu, senses) if (s == "<=" and v > 0) or (s == ">=" and v < 0))
        assert flipped["n_clipped"] == expected_clips


def test_dual_bound_sign_rule_per_row_sense():
    # min x  s.t.  x >= 2,  0 <= x <= 10:  optimum 2.  L = x + mu (x - 2); a '>=' row needs mu <= 0.
    assert ov.dual_bound_lp([1], [[1]], [2], [-1], [0], [10], senses=[">="])["exact"] == "2"
    assert ov.dual_bound_lp([1], [[1]], [2], [F(-1, 2)], [0], [10], senses=[">="])["exact"] == "1"
    wrong = ov.dual_bound_lp([1], [[1]], [2], [1], [0], [10], senses=[">="])  # clipped to 0: the box bound
    assert wrong["exact"] == "0" and wrong["n_clipped"] == 1
    # the same row written as -x <= -2 takes the multiplier with the opposite sign
    assert ov.dual_bound_lp([1], [[-1]], [-2], [1], [0], [10])["exact"] == "2"
    # an equality row takes either sign:  min x s.t. x == 3
    assert ov.dual_bound_lp([1], [[1]], [3], [-1], [0], [10], senses="==")["exact"] == "3"
    assert ov.dual_bound_lp([1], [[1]], [3], [5], [0], [10], senses=["=="])["exact"] == "-15"  # valid, weak
    with pytest.raises(ValueError):
        ov.dual_bound_lp([1], [[1]], [3], [0], [0], [10], senses=["<"])
    with pytest.raises(ValueError):
        ov.dual_bound_lp([1], [[1]], [3], [0], [0], [10], senses=["<=", "<="])


def test_dual_bound_is_minus_infinity_when_a_needed_bound_is_missing():
    # reduced costs with lam = 0 are c = (-1, -2): both need an upper bound
    rec = ov.dual_bound_lp(LP_C, LP_A, LP_B, [0, 0], [0, 0], [3, None])
    assert rec["bound"] == -math.inf and rec["finite"] is False and rec["unbounded_var"] == 1 and rec["exact"] is None
    assert ov.dual_bound_lp(LP_C, LP_A, LP_B, [0, 0], [0, 0], [float("inf"), 3], exact=False)["unbounded_var"] == 0
    assert ov.dual_bound_lp(LP_C, LP_A, LP_B, [0, 0], 0, None)["bound"] == -math.inf
    # lam = (0, 2/3) makes r = (-1/3, 0): only x0 needs an upper bound, x1 may be free
    rec = ov.dual_bound_lp(LP_C, LP_A, LP_B, [0, F(2, 3)], [None, None], [3, None])
    assert rec["exact"] == "-5"
    # with a positive reduced cost the missing LOWER bound matters
    assert ov.dual_bound_lp([1], [], [], [], [None], [5])["bound"] == -math.inf
    assert ov.dual_bound_lp([1], [], [], [], [-2], [None])["exact"] == "-2"
    # floats close to the exact duals leave a tiny reduced cost on x1, so the free variable now costs the bound
    rec = ov.dual_bound_lp(LP_C, LP_A, LP_B, [0.0, 0.6666666666666666], [0, 0], [3, None])
    assert rec["bound"] == -math.inf and rec["unbounded_var"] == 1


def test_dual_bound_unusable_multipliers_weaken_never_raise():
    for exact in (True, False):
        for bad in ([0], [0, 0, 0], [0, float("nan")], [float("inf"), 0], ["a", 0], None, 3.0, [[0, 0]], [None, 0]):
            rec = ov.dual_bound_lp(LP_C, LP_A, LP_B, bad, [0, 0], [3, 3], exact=exact)
            assert rec["bound"] == -math.inf and isinstance(rec["error"], str) and rec["finite"] is False
            json.dumps(rec)


def test_dual_bound_rejects_malformed_problem_data():
    for exact in (True, False):
        for kwargs in (dict(c=[-1, -2, 0]), dict(b=[4]), dict(A=[[1, 1]]), dict(A=[[1, 1], [1]]), dict(lower=[0]),
                       dict(lower=[4, 0]), dict(c=[-1, float("nan")]), dict(upper=[float("-inf"), 3]),
                       dict(A={"n_rows": 2, "triplets": [[0, 5, 1.0]]}), dict(A={"triplets": []})):
            args = dict(c=LP_C, A=LP_A, b=LP_B, lam=[0, 0], lower=[0, 0], upper=[3, 3])
            args.update(kwargs)
            with pytest.raises(ValueError):
                ov.dual_bound_lp(exact=exact, **args)


def test_dual_bound_float_is_the_largest_double_not_above_the_exact_value():
    # bound = 1/3 and -1/3: float(-1/3) rounds UP to -0.33333333333333331, which would overstate the bound
    up = ov.dual_bound_lp([1], [], [], [], ["1/3"], [1])
    assert up["exact"] == "1/3" and F(up["bound"]) <= F(1, 3) < F(math.nextafter(up["bound"], math.inf))
    down = ov.dual_bound_lp([-1], [], [], [], [0], ["1/3"])
    assert down["exact"] == "-1/3" and F(down["bound"]) <= F(-1, 3) < F(math.nextafter(down["bound"], math.inf))
    assert down["bound"] == math.nextafter(-1.0 / 3.0, -math.inf)
    # decimal strings are exact where the float literal is not
    assert ov.dual_bound_lp([1], [], [], [], ["0.1"], [1])["exact"] == "1/10"
    assert ov.dual_bound_lp([1], [], [], [], [0.1], [1])["exact"] == str(F(0.1))
    # beyond the range of a double the float is still a valid lower bound
    huge = ov.dual_bound_lp([1], [], [], [], [10**400], [10**401])
    assert huge["exact"] == str(10**400) and huge["bound"] == sys.float_info.max
    assert ov.dual_bound_lp([1], [], [], [], [-(10**400)], [0])["bound"] == -math.inf


def test_dual_bound_accepts_every_exact_number_type():
    from decimal import Decimal

    # min -x0 - 2 x1 with the research rows, data spelled as Decimal, numpy scalars, Fractions and strings
    rec = ov.dual_bound_lp([Decimal("-1"), np.int64(-2)], [[np.float64(1.0), F(1)], ["1", 3]], np.array([4, 6]),
                           [Decimal("0"), F(2, 3)], [0, np.float32(0.0)], [Decimal("3"), "3"])
    assert rec["exact"] == "-5"
    assert ov.dual_bound_lp([1], [], [], [], [Decimal("0.1")], [1])["exact"] == "1/10"
    assert ov.dual_bound_lp([1], [], [], [], np.array([0.5]), np.array([1.0]))["exact"] == "1/2"
    assert ov.dual_bound_lp([1], [], [], [], 0.25, 1)["exact"] == "1/4"  # one bound for every variable
    assert ov.dual_bound_lp(["1/3"], [], [], [], [3], [9], exact=False)["bound"] == pytest.approx(1.0)
    # booleans count as 0 and 1 on both paths
    assert ov.dual_bound_lp([True, False], [], [], [], [2, 2], [5, 5])["exact"] == "2"
    assert ov.dual_bound_lp([True, False], [], [], [], [2, 2], [5, 5], exact=False)["bound"] == 2.0
    # an infinity may be spelled as text; the sparse form works on the floating-point path too
    assert ov.dual_bound_lp([-1], [], [], [], [0], ["inf"])["bound"] == -math.inf
    assert ov.dual_bound_lp([1], [], [], [], ["-Infinity"], [4], exact=False)["unbounded_var"] == 0
    sparse = {"n_rows": 2, "triplets": [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 3]]}
    assert ov.dual_bound_lp(LP_C, sparse, LP_B, [0.1, 0.6], [0, 0], [3, 3], exact=False)["bound"] == pytest.approx(-5.2)
    assert ov.dual_bound_lp(LP_C, sparse, LP_B, ["1/10", "3/5"], [0, 0], [3, 3])["exact"] == "-26/5"
    for exact in (True, False):
        for bad_A in ({"n_rows": 3, "triplets": []}, {"n_rows": 2, "triplets": [[0, 1]]}, {"n_rows": 2, "triplets": [[0, 0.5, 1]]},
                      {"n_rows": 2, "triplets": 7}):
            with pytest.raises(ValueError):
                ov.dual_bound_lp(LP_C, bad_A, LP_B, [0, 0], [0, 0], [3, 3], exact=exact)
        with pytest.raises(ValueError):
            ov.dual_bound_lp(LP_C, LP_A, LP_B, [0, 0], [0, 0], [3, 3], exact=exact, senses=5)
    # floating-point overflow is reported as "no bound", never as a number
    over = ov.dual_bound_lp([1e308], [[1e308]], [1], [10.0], [0], [1], exact=False)
    assert over["bound"] == -math.inf and "overflow" in over["error"]
    over = ov.dual_bound_lp([1e200], [], [], [], [1e200], [1e201], exact=False)
    assert over["bound"] == -math.inf and "overflow" in over["error"]
    exact = ov.dual_bound_lp([10**200], [], [], [], [10**200], [10**201])  # the exact path has no such limit
    assert exact["exact"] == str(10**400) and exact["bound"] == sys.float_info.max
    for exact in (True, False):
        for bad in (dict(c=5), dict(c="12"), dict(b=None), dict(A=7), dict(A=[1, 1]), dict(lower={"a": 0}), dict(c=[None, 1]),
                    dict(c=[Decimal("NaN"), 1]), dict(upper=[[3], [3]])):
            args = dict(c=LP_C, A=LP_A, b=LP_B, lam=[0, 0], lower=[0, 0], upper=[3, 3])
            args.update(bad)
            with pytest.raises(ValueError):
                ov.dual_bound_lp(exact=exact, **args)
        # a multiplier vector that is text or a mapping is unusable, not an error
        for lam in ("12", {0: 1.0, 1: 2.0}, b"12"):
            assert ov.dual_bound_lp(LP_C, LP_A, LP_B, lam, [0, 0], [3, 3], exact=exact)["error"] is not None


# ---------------------------------------------------------------------- Farkas

FARKAS_ROWS = [([1, 1], "<=", 1), ([1, 1], ">=", 3)]  # research vector, box [0, 10]^2


def test_farkas_research_vectors():
    good = ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, 1], [0, 0], [10, 10])  # the ray HiGHS returned
    assert good["certified"] is True and good["exact"] == {"max_lhs": "0", "rhs": "2", "margin": "2"}
    assert (good["max_lhs"], good["rhs"], good["margin"]) == (0.0, 2.0, 2.0) and good["n_clipped"] == 0
    bad = ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, F(1, 4)], [0, 0], [10, 10])
    assert bad["certified"] is False and bad["exact"] == {"max_lhs": "0", "rhs": "-1/4", "margin": "-1/4"}
    assert bad["margin"] == -0.25 and bad["error"] is None
    # JSON-style input: lists, a sparse row, a rational as a string
    rows = [[{"0": 1, "1": 1}, "<=", 1], [[1, 1], ">=", 3]]
    assert ov.farkas_infeasibility_check(rows, ["-1", "1"], 0, 10)["exact"]["margin"] == "2"


def test_farkas_sign_rule_and_clipping():
    # the negated ray has the wrong sign on both rows: as given, everything is clipped and nothing is certified
    rec = ov.farkas_infeasibility_check(FARKAS_ROWS, [1, -1], [0, 0], [10, 10], try_negation=False)
    assert rec["certified"] is False and rec["n_clipped"] == 2 and rec["exact"]["margin"] == "0" and rec["negated"] is False
    # ... and by default the other orientation is tried, since solvers disagree about the sign of a ray
    rec = ov.farkas_infeasibility_check(FARKAS_ROWS, [1, -1], [0, 0], [10, 10])
    assert rec["certified"] is True and rec["negated"] is True and rec["n_clipped"] == 0 and rec["exact"]["margin"] == "2"
    assert ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, 1], [0, 0], [10, 10])["negated"] is False
    # neither orientation of a non-certificate certifies, and the record then describes the vector as given
    rec = ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, F(1, 4)], [0, 0], [10, 10])
    assert rec["certified"] is False and rec["negated"] is False and rec["exact"]["margin"] == "-1/4"
    # x <= 1, x >= 3, x <= 9 on [0, 10]: the first two rows already prove infeasibility; a wrong-signed third entry is dropped
    rows = [([1], "<=", 1), ([1], ">=", 3), ([1], "<=", 9)]
    rec = ov.farkas_infeasibility_check(rows, [-1, 1, 4], [0], [10])
    assert rec["certified"] is True and rec["n_clipped"] == 1 and rec["exact"]["margin"] == "2"
    # an equality row takes either sign:  x == 5 and x <= 1
    rows = [([1], "==", 5), ([1], "<=", 1)]
    assert ov.farkas_infeasibility_check(rows, [1, -1], [0], [10])["exact"]["margin"] == "4"
    assert ov.farkas_infeasibility_check(rows, [-1, -1], [0], [10])["certified"] is False
    # the box itself can carry the proof: x >= 11 on [0, 10]
    rec = ov.farkas_infeasibility_check([([1], ">=", 11)], [1], [0], [10])
    assert rec["certified"] is True and rec["exact"] == {"max_lhs": "10", "rhs": "11", "margin": "1"}
    # a strict inequality is required: x >= 10 on [0, 10] is feasible
    assert ov.farkas_infeasibility_check([([1], ">=", 10)], [1], [0], [10])["certified"] is False
    # zero multipliers prove nothing
    assert ov.farkas_infeasibility_check(FARKAS_ROWS, [0, 0], [0, 0], [10, 10])["certified"] is False


def test_farkas_needs_the_box_where_the_aggregate_is_nonzero():
    rec = ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, 2], [0, 0], [10, None])  # alpha = (1, 1), x1 unbounded above
    assert rec["certified"] is False and rec["unbounded_var"] == 1 and rec["max_lhs"] == math.inf
    assert rec["margin"] == -math.inf and rec["rhs"] == 5.0 and rec["exact"] is None
    # the exact ray has alpha = 0, so no bound is needed at all
    assert ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, 1], None, None)["certified"] is True
    # y = (-2, 1): alpha = (-1, -1), beta = 1, i.e. x0 + x1 <= -1.  Only the LOWER bounds are needed to refute it
    rec = ov.farkas_infeasibility_check(FARKAS_ROWS, [-2, 1], [0, 0], None)
    assert rec["certified"] is True and rec["exact"] == {"max_lhs": "0", "rhs": "1", "margin": "1"}
    rec = ov.farkas_infeasibility_check(FARKAS_ROWS, [-2, 1], [None, 0], [10, 10])  # x0 may be arbitrarily negative
    assert rec["certified"] is False and rec["unbounded_var"] == 0
    assert ov.farkas_infeasibility_check(FARKAS_ROWS, [-2, 1], [-1, 0], None)["certified"] is False  # max = 1 is not < 1
    assert ov.farkas_infeasibility_check(FARKAS_ROWS, [-2, 1], ["-999/1000", 0], None)["exact"]["margin"] == "1/1000"


def test_farkas_unusable_ray_and_malformed_data():
    for bad in ([-1], [-1, 1, 0], [float("nan"), 1], ["x", 1], None, 2.0, [None, 1]):
        rec = ov.farkas_infeasibility_check(FARKAS_ROWS, bad, [0, 0], [10, 10])
        assert rec["certified"] is False and isinstance(rec["error"], str)
        json.dumps(rec)
    for rows, lower, upper in (([([1, 1], "<", 1)], [0, 0], [1, 1]), ([([1, 1], "<=")], [0, 0], [1, 1]),
                               ([([1, 1], "<=", 1), ([1], ">=", 3)], [0, 0], [1, 1]), ([([1, 1], "<=", 1)], [0], [1]),
                               ([([1, 1], "<=", float("nan"))], [0, 0], [1, 1]), ([({5: 1}, "<=", 1)], [0, 0], [1, 1]),
                               ([([1, 1], "<=", 1)], [2, 0], [1, 1])):
        with pytest.raises(ValueError):
            ov.farkas_infeasibility_check(rows, [0] * len(rows), lower, upper)


def _elastic_lp(rows, lo, hi):
    """Minimal total row violation inside the box (phase 1), and a Farkas vector read off its duals."""
    n, m = len(lo), len(rows)
    A_ub, b_ub, owner = [], [], []
    for i, (a, s, b) in enumerate(rows):
        slack = [0.0] * m
        slack[i] = -1.0
        if s in ("<=", "=="):
            A_ub.append(list(a) + slack)
            b_ub.append(b)
            owner.append((i, 1.0))
        if s in (">=", "=="):
            A_ub.append([-v for v in a] + slack)
            b_ub.append(-b)
            owner.append((i, -1.0))
    res = linprog([0.0] * n + [1.0] * m, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lo, hi)) + [(0, None)] * m, method="highs")
    assert res.status == 0
    y = [0.0] * m
    for (i, sign), marginal in zip(owner, res.ineqlin.marginals):
        y[i] += sign * marginal
    return float(res.fun), y


def test_farkas_agrees_with_an_lp_solver():
    """Soundness: a certified system is infeasible.  Completeness: the phase-1 duals certify, with margin = violation."""
    rng = np.random.default_rng(13)
    n_infeasible = n_feasible = 0
    for _ in range(120):
        n, m = int(rng.integers(1, 4)), int(rng.integers(1, 5))
        lo = [float(v) for v in rng.integers(-2, 1, size=n)]
        hi = [l + float(w) for l, w in zip(lo, rng.integers(1, 4, size=n))]
        rows = [([float(v) for v in rng.integers(-3, 4, size=n)], str(rng.choice(["<=", ">=", "=="], p=[0.4, 0.4, 0.2])),
                 float(rng.integers(-6, 7))) for _ in range(m)]
        violation, y = _elastic_lp(rows, lo, hi)
        if violation > 1e-6:
            n_infeasible += 1
            rec = ov.farkas_infeasibility_check(rows, y, lo, hi)
            assert rec["certified"] is True and rec["negated"] is False
            assert rec["margin"] == pytest.approx(violation, abs=1e-6)  # LP duality: the margin is the phase-1 optimum
            flipped = ov.farkas_infeasibility_check(rows, [-v for v in y], lo, hi)  # the other sign convention
            assert flipped["certified"] is True and flipped["negated"] is True and flipped["exact"] == rec["exact"]
        elif violation < 1e-9:
            n_feasible += 1
            for _ in range(10):  # no multiplier vector, in either orientation, may certify a feasible system
                trial = [abs(v) if s == ">=" else (-abs(v) if s == "<=" else v) for v, (_, s, _) in zip(rng.normal(size=len(rows)).tolist(), rows)]
                assert ov.farkas_infeasibility_check(rows, trial, lo, hi)["certified"] is False
            assert ov.farkas_infeasibility_check(rows, y, lo, hi)["certified"] is False
    assert n_infeasible > 20 and n_feasible > 20


# ------------------------------------------------------- QP dual bound and KKT


def _simplex_qp_optimum(P, q):
    """KKT point of min 0.5 x'Px + q'x on the simplex by enumerating supports (P positive definite: it is the optimum)."""
    P, q = np.asarray(P, float), np.asarray(q, float)
    n = len(q)
    for k in range(1, n + 1):
        for support in itertools.combinations(range(n), k):
            idx = list(support)
            K = np.zeros((k + 1, k + 1))
            K[:k, :k] = P[np.ix_(idx, idx)]
            K[:k, k] = K[k, :k] = 1.0
            sol = np.linalg.solve(K, np.concatenate([-q[idx], [1.0]]))
            x = np.zeros(n)
            x[idx] = sol[:k]
            nu = float(sol[k])
            lam = P @ x + q + nu
            lam[idx] = 0.0
            if x.min() >= -1e-10 and lam.min() >= -1e-10:
                return float(0.5 * x @ P @ x + q @ x), x.tolist(), lam.tolist(), nu
    raise AssertionError("no KKT point found")


def test_qp_research_vector():
    """8-asset mean-variance problem of the research brief; Clarabel's numbers bracket the enumerated optimum."""
    P, q = _portfolio()
    f, x, lam, nu = _simplex_qp_optimum(P, q)
    clarabel_primal, clarabel_bound = -0.04622895690237854, -0.04622895714039739
    assert clarabel_bound <= f <= clarabel_primal and clarabel_primal - f < 1e-9

    tight = ov.qp_dual_bound(P, q, lam, nu)
    assert tight["bound"] <= f and f - tight["bound"] < 1e-12  # exact multipliers close the gap
    assert tight["arithmetic"] == "float" and tight["rigorous"] is False and tight["n_clipped"] == 0
    assert 0.0 <= tight["allowance"] < 1e-12

    res = ov.kkt_residuals(P, q, x, lam, nu)
    assert res["max_residual"] < 1e-12 and res["objective"] == pytest.approx(f, abs=1e-15) and res["error"] is None

    # the sign convention: nu with the opposite sign is still a bound, but a useless one, and stationarity shows 2|nu|
    flipped = ov.qp_dual_bound(P, q, lam, -nu)
    assert flipped["bound"] == pytest.approx(-0.08937421667757617, abs=1e-6)  # research, from Clarabel's multipliers
    res = ov.kkt_residuals(P, q, x, lam, -nu)
    assert res["stationarity"] == pytest.approx(0.04213549647174644, abs=1e-7)  # research
    assert res["stationarity"] == pytest.approx(2.0 * abs(nu), rel=1e-9) and res["complementarity"] < 1e-12

    garbage = ov.qp_dual_bound(P, q, [0.01] * 8, 0.123)  # research: arbitrary multipliers
    assert garbage["bound"] == pytest.approx(-0.27394263301675303, abs=1e-12)
    assert garbage["bound"] <= -0.27394263301675303 + 1e-15 and garbage["bound"] <= f

    exact = ov.qp_dual_bound(P, q, [0.01] * 8, 0.123, exact=True)
    assert exact["rigorous"] is True and float(F(exact["exact"])) == pytest.approx(-0.27394263301675303, abs=1e-12)
    assert F(garbage["bound"]) <= F(exact["exact"])


def test_qp_exact_bound_closed_form_and_sign_convention():
    """P = [[2,1],[1,2]], q = (-1,-1): optimum -1/4 at x = (1/2, 1/2) with nu = -1/2 (hand computation)."""
    P, q = [[2, 1], [1, 2]], [-1, -1]
    f, x, lam, nu = _simplex_qp_optimum(P, q)
    assert f == pytest.approx(-0.25) and x == pytest.approx([0.5, 0.5]) and nu == pytest.approx(-0.5)
    tight = ov.qp_dual_bound(P, q, [0, 0], F(-1, 2), exact=True)
    assert tight["exact"] == "-1/4" and tight["bound"] == -0.25 and tight["arithmetic"] == "rational"
    # r = q + nu = (-1/2, -1/2):  r'P^-1 r = 1/6,  g = -1/12 - 1/2 = -7/12
    assert ov.qp_dual_bound(P, q, [0, 0], F(1, 2), exact=True)["exact"] == "-7/12"
    # a negative lam is clipped, so it gives the same bound as lam = 0
    clipped = ov.qp_dual_bound(P, q, [-3, 0], "-1/2", exact=True)
    assert clipped["exact"] == "-1/4" and clipped["n_clipped"] == 1
    # lam = (1, 0), nu = 0:  r = (-2, -1),  r'P^-1 r = (2*4 - 2*1*2 + 2*1) / 3 = 2,  g = -1
    assert ov.qp_dual_bound(P, q, [1, 0], 0, exact=True)["exact"] == "-1"
    assert ov.qp_dual_bound(P, q, [1, 0], 0)["bound"] == pytest.approx(-1.0, abs=1e-12)
    # only the symmetric part of P enters: [[2, 2], [0, 2]] is the same quadratic form
    assert ov.qp_dual_bound([[2, 2], [0, 2]], q, [0, 0], F(-1, 2), exact=True)["exact"] == "-1/4"
    assert ov.qp_dual_bound([[2, 2], [0, 2]], q, [0, 0], -0.5)["bound"] == pytest.approx(-0.25, abs=1e-12)


def _inverse_form_by_cramer(P, r):
    """r' P^-1 r for a 3 x 3 rational matrix through the adjugate (independent of the module's LDL' elimination)."""
    det = (P[0][0] * (P[1][1] * P[2][2] - P[1][2] * P[2][1]) - P[0][1] * (P[1][0] * P[2][2] - P[1][2] * P[2][0])
           + P[0][2] * (P[1][0] * P[2][1] - P[1][1] * P[2][0]))

    def cof(i, j):
        rows, cols = [k for k in range(3) if k != i], [k for k in range(3) if k != j]
        minor = P[rows[0]][cols[0]] * P[rows[1]][cols[1]] - P[rows[0]][cols[1]] * P[rows[1]][cols[0]]
        return minor if (i + j) % 2 == 0 else -minor

    return sum(r[i] * cof(j, i) * r[j] for i in range(3) for j in range(3)) / det


def test_qp_exact_bound_against_cramers_rule():
    rng = np.random.default_rng(17)
    for _ in range(60):
        G = [[F(int(v), 4) for v in row] for row in rng.integers(-6, 7, size=(3, 3))]
        P = [[sum(G[i][k] * G[j][k] for k in range(3)) + (F(1, 2) if i == j else 0) for j in range(3)] for i in range(3)]
        q = [F(int(v), 3) for v in rng.integers(-5, 6, size=3)]
        lam = [F(int(v), 5) for v in rng.integers(-3, 6, size=3)]
        nu = F(int(rng.integers(-7, 8)), 6)
        r = [q[i] - max(lam[i], 0) + nu for i in range(3)]
        expected = -_inverse_form_by_cramer(P, r) / 2 - nu
        rec = ov.qp_dual_bound(P, q, lam, nu, exact=True)
        assert F(rec["exact"]) == expected and rec["n_clipped"] == sum(1 for v in lam if v < 0)
        assert F(rec["bound"]) <= expected < F(math.nextafter(rec["bound"], math.inf))


def test_qp_bounds_never_exceed_the_enumerated_optimum():
    """Random convex QPs: any multipliers give a bound below the optimum, and the float bound is below the exact one."""
    rng = np.random.default_rng(7)
    for _ in range(90):
        n = int(rng.integers(2, 6))
        G = rng.normal(size=(n, n))
        P, q = (G @ G.T + 0.05 * np.eye(n)).tolist(), rng.normal(size=n).tolist()
        f, x, lam, nu = _simplex_qp_optimum(P, q)
        tight = ov.qp_dual_bound(P, q, lam, nu)
        assert tight["bound"] <= f + 1e-10 and f - tight["bound"] < 1e-8 * (1.0 + abs(f))
        assert ov.kkt_residuals(P, q, x, lam, nu)["max_residual"] < 1e-8
        for _ in range(4):
            lam_r = (rng.normal(size=n) * float(rng.choice([0.01, 1.0]))).tolist()
            nu_r = float(rng.normal()) * float(rng.choice([0.1, 3.0]))
            fl = ov.qp_dual_bound(P, q, lam_r, nu_r)
            ex = ov.qp_dual_bound(P, q, lam_r, nu_r, exact=True)
            value = F(ex["exact"])
            assert float(value) <= f + 1e-10  # weak duality against the enumerated optimum
            assert F(fl["bound"]) <= value  # the float bound never exceeds the exact dual value
            assert float(value - F(fl["bound"])) < 1e-9 * (1.0 + abs(float(value)))  # and gives almost nothing away
            assert fl["n_clipped"] == ex["n_clipped"] == sum(1 for v in lam_r if v < 0)


def test_qp_float_bound_stays_below_exact_value_when_ill_conditioned():
    """Hilbert matrices, condition number 5e2 to 5e14: an inaccurate solve may weaken the bound, never raise it."""
    rng = np.random.default_rng(19)
    seen = {"finite": 0, "refused": 0}
    for n in (3, 5, 7, 8, 9, 10, 11):
        H = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
        for _ in range(6):
            q, lam = rng.normal(size=n).tolist(), np.abs(rng.normal(size=n)).tolist()
            nu = float(rng.normal())
            ex = ov.qp_dual_bound(H, q, lam, nu, exact=True)
            fl = ov.qp_dual_bound(H, q, lam, nu)
            assert ex["finite"]  # the rounded Hilbert matrix is still positive definite for n <= 11
            if fl["finite"]:
                seen["finite"] += 1
                assert F(fl["bound"]) <= F(ex["exact"])
            else:
                seen["refused"] += 1
                assert fl["bound"] == -math.inf and "positive definite" in fl["reason"]
    assert seen["finite"] > 10 and seen["refused"] > 0


def test_qp_bound_refuses_matrices_that_are_not_positive_definite():
    for P in ([[1, 2], [2, 1]], [[1, 1], [1, 1]], [[0, 0], [0, 0]], [[-1, 0], [0, 1]]):
        for exact in (True, False):
            rec = ov.qp_dual_bound(P, [-1, -1], [0, 0], 0.5, exact=exact)
            assert rec["bound"] == -math.inf and rec["finite"] is False and "positive definite" in rec["reason"]
            assert rec["error"] is None
    # a dual value beyond the range of a double is "no bound" in floats and an ordinary number in rationals
    tiny = [[1e-200, 0.0], [0.0, 1e-200]]
    fl = ov.qp_dual_bound(tiny, [1e200, 1e200], [0, 0], 0.0)
    assert fl["bound"] == -math.inf and "overflow" in fl["reason"]
    ex = ov.qp_dual_bound(tiny, [1e200, 1e200], [0, 0], 0.0, exact=True)
    assert ex["bound"] == -math.inf and F(ex["exact"]) == -F(1e200) ** 2 / F(1e-200) and ex["rigorous"] is True


def test_qp_unusable_multipliers_and_malformed_data():
    P, q = [[2, 1], [1, 2]], [-1, -1]
    for exact in (True, False):
        for lam, nu in (([0], 0.0), ([0, 0, 0], 0.0), ([0, float("nan")], 0.0), ([0, 0], float("inf")), ([0, 0], None),
                        (["a", 0], 0.0), (None, 0.0), ([0, 0], "abc")):
            rec = ov.qp_dual_bound(P, q, lam, nu, exact=exact)
            assert rec["bound"] == -math.inf and isinstance(rec["error"], str)
            json.dumps(rec)
        for bad_P, bad_q in (([[2, 1]], q), ([[2, 1], [1]], q), (P, [-1]), (P, [-1, float("nan")]), ([], []),
                             ([[2, float("inf")], [1, 2]], q)):
            with pytest.raises(ValueError):
                ov.qp_dual_bound(bad_P, bad_q, [0] * len(bad_q), 0.0, exact=exact)
    for x, lam, nu in (([0.5], [0, 0], 0.0), ([0.5, 0.5], [0], 0.0), ([0.5, float("nan")], [0, 0], 0.0), ([0.5, 0.5], [0, 0], None)):
        rec = ov.kkt_residuals(P, q, x, lam, nu)
        assert rec["max_residual"] == math.inf and rec["stationarity"] == math.inf and isinstance(rec["error"], str)
        json.dumps(rec)
    with pytest.raises(ValueError):
        ov.kkt_residuals([[2, 1]], q, [0.5, 0.5], [0, 0], 0.0)


def test_kkt_residuals_isolate_each_condition():
    """Hand-built vectors for P = I, q = 0 (optimum x = (1/2, 1/2), nu = -1/2): one condition broken at a time."""
    P, q = [[1, 0], [0, 1]], [0, 0]
    base = ov.kkt_residuals(P, q, [0.5, 0.5], [0, 0], -0.5)
    assert base["max_residual"] == 0.0 and base["objective"] == 0.25
    res = ov.kkt_residuals(P, q, [0.5, 0.5], [0, 0], -0.25)  # stationarity: x + nu = 0.25
    assert (res["stationarity"], res["primal_equality"], res["primal_nonneg"], res["dual_nonneg"], res["complementarity"]) == (0.25, 0.0, 0.0, 0.0, 0.0)
    res = ov.kkt_residuals(P, q, [0.75, 0.5], [0.25, 0], -0.5)  # sum x = 1.25, lam_0 x_0 = 0.1875
    assert (res["stationarity"], res["primal_equality"], res["complementarity"]) == (0.0, 0.25, 0.1875)
    res = ov.kkt_residuals(P, q, [1.25, -0.25], [0.75, -0.75], -0.5)  # x_1 < 0 and lam_1 < 0
    assert (res["primal_nonneg"], res["dual_nonneg"], res["primal_equality"], res["stationarity"]) == (0.25, 0.75, 0.0, 0.0)
    assert res["max_residual"] == 0.9375 and res["complementarity"] == 0.9375


# --------------------------------------------------------------------- the gap


def test_gap_research_vectors():
    # SCIP's formula would say 0.0526 for the first pair and infinity for the second
    assert ov.gap(100, 95) == {"abs": 5.0, "rel": 0.05, "signed": 5.0, "bound_consistent": True, "sense": "min"}
    assert ov.gap(1, -1) == {"abs": 2.0, "rel": 2.0, "signed": 2.0, "bound_consistent": True, "sense": "min"}
    assert ov.gap(0.001, 0)["rel"] == 1.0
    # the checked primal objective is the denominator, whatever the sense
    g = ov.gap(95, 100, sense="max")
    assert g["abs"] == 5.0 and g["rel"] == pytest.approx(5.0 / 95.0) and g["signed"] == 5.0 and g["sense"] == "max"
    assert ov.gap(-100, -105)["rel"] == 0.05


def test_gap_edge_cases():
    # the 1e-10 floor: an objective of 0 gives a huge relative gap on purpose (fact-check note)
    assert ov.gap(0.0, -1.0) == {"abs": 1.0, "rel": 1e10, "signed": 1.0, "bound_consistent": True, "sense": "min"}
    assert ov.gap(0.0, 0.0)["rel"] == 0.0 and ov.gap(7.5, 7.5)["abs"] == 0.0 and ov.gap(7.5, 7.5)["bound_consistent"] is True
    # a bound on the wrong side is a contradiction, not a gap: abs alone would hide it
    crossed = ov.gap(100, 105)
    assert crossed["signed"] == -5.0 and crossed["abs"] == 5.0 and crossed["bound_consistent"] is False
    assert ov.gap(100, 95, "maximise")["signed"] == -5.0 and ov.gap(100, 95, "max")["bound_consistent"] is False
    assert ov.gap(100, 105, "max")["bound_consistent"] is True
    assert ov.gap(100, -math.inf) == {"abs": math.inf, "rel": math.inf, "signed": math.inf, "bound_consistent": True,
                                      "sense": "min"}
    assert ov.gap(math.inf, 5.0)["rel"] == math.inf and ov.gap(math.inf, math.inf)["abs"] == math.inf
    assert ov.gap("100", "95", "MIN")["rel"] == 0.05
    for args in ((float("nan"), 1.0), (1.0, float("nan")), (1.0, 2.0, "smallest"), ("x", 1.0), (None, 1.0)):
        with pytest.raises(ValueError):
            ov.gap(*args)


# ---------------------------------------------- primal integral, profiles, SGM


def test_primal_gap_and_integral_research_vectors():
    assert ov.primal_gap(12, 10) == pytest.approx(1.0 / 6.0, rel=1e-15)
    assert ov.primal_gap(-3, 5) == 1.0 and ov.primal_gap(0, 0) == 0.0
    rec = ov.primal_integral([(2, 12), (5, 10)], best=10, horizon=10)  # 1*2 + (1/6)*3 + 0*5
    assert rec["primal_integral"] == pytest.approx(2.5, rel=1e-15) and rec["mean_gap"] == pytest.approx(0.25, rel=1e-15)
    assert rec["final_gap"] == 0.0 and rec["n_incumbents"] == 2 and rec["time_to_first"] == 2.0
    none = ov.primal_integral([], best=10, horizon=10)
    assert none["primal_integral"] == 10.0 and none["final_gap"] == 1.0 and none["time_to_first"] is None


def test_primal_gap_definition_cases():
    assert ov.primal_gap(10, 12) == ov.primal_gap(12, 10)  # symmetric in its arguments
    assert ov.primal_gap(-12, -10) == pytest.approx(1.0 / 6.0)
    assert ov.primal_gap(5, 0) == 1.0 and ov.primal_gap(0, 5) == 1.0  # one value zero: |b - a| / max = 1
    assert ov.primal_gap(1e-200, -1e-200) == 1.0  # opposite signs even when the product underflows
    assert ov.primal_gap(7, 7) == 0.0
    for bad in ((float("nan"), 1), (1, float("inf")), ("x", 1)):
        with pytest.raises(ValueError):
            ov.primal_gap(*bad)


def test_primal_integral_conventions():
    base = ov.primal_integral([(2, 12), (5, 10)], 10, 10)["primal_integral"]
    assert ov.primal_integral([(5, 10), (2, 12)], 10, 10)["primal_integral"] == base  # order does not matter
    assert ov.primal_integral([(2, 12), (5, 10), (11, 9.5)], 10, 10)["primal_integral"] == base  # after the horizon
    # a later, worse solution is not an incumbent
    worse = ov.primal_integral([(2, 12), (3, 15), (5, 10)], 10, 10)
    assert worse["primal_integral"] == base and worse["n_incumbents"] == 2
    # maximisation works unchanged: best 10, incumbents 8 then 10
    rec = ov.primal_integral([(1, 8), (4, 10)], 10, 8, sense="max")  # 1*1 + 0.2*3 + 0*4
    assert rec["primal_integral"] == pytest.approx(1.6) and rec["mean_gap"] == pytest.approx(0.2)
    # a solution found at time 0 and one found exactly at the horizon
    assert ov.primal_integral([(0, 10)], 10, 4)["primal_integral"] == 0.0
    assert ov.primal_integral([(4, 10)], 10, 4) == {"primal_integral": 4.0, "mean_gap": 1.0, "final_gap": 0.0, "horizon": 4.0,
                                                    "n_incumbents": 1, "time_to_first": 4.0}
    # the early bird wins although both end at the optimum
    early = ov.primal_integral([(1, 10)], 10, 10)["primal_integral"]
    late = ov.primal_integral([(9, 10)], 10, 10)["primal_integral"]
    assert (early, late) == (1.0, 9.0)
    for kwargs in (dict(trace=[(2, 12)], best=10, horizon=0), dict(trace=[(-1, 12)], best=10, horizon=5),
                   dict(trace=[(1, float("nan"))], best=10, horizon=5), dict(trace=[(1, 12, 3)], best=10, horizon=5),
                   dict(trace=[(1, 9)], best=10, horizon=5, sense="min"), dict(trace=[(1, 11)], best=10, horizon=5, sense="max"),
                   dict(trace=[(1, 12)], best=10, horizon=5, sense="up"), dict(trace=[(1, 12)], best=float("inf"), horizon=5)):
        with pytest.raises(ValueError):
            ov.primal_integral(**kwargs)


def test_performance_profile_research_vector():
    rec = ov.performance_profile({"A": [1, 2, 4, 10], "B": [2, 2, 1, None]}, taus=[1, 2, 4])
    assert rec["profiles"] == {"A": [0.75, 0.75, 1.0], "B": [0.5, 0.75, 0.75]}
    assert rec["ratios"] == {"A": [1.0, 1.0, 4.0, 1.0], "B": [2.0, 1.0, 1.0, math.inf]}
    assert rec["n_problems"] == 4 and rec["n_solved"] == {"A": 4, "B": 3} and rec["pairwise_advised"] is False
    assert rec["taus"] == [1.0, 2.0, 4.0]


def test_performance_profile_conventions():
    # NaN and infinity are failures too; a problem nobody solves counts for nobody
    rec = ov.performance_profile({"A": [1.0, float("nan"), None], "B": [3.0, float("inf"), None], "C": [1.0, 5.0, None]}, [1, 3, 1e6])
    assert rec["profiles"] == {"A": [1 / 3, 1 / 3, 1 / 3], "B": [0.0, 1 / 3, 1 / 3], "C": [2 / 3, 2 / 3, 2 / 3]}
    assert rec["pairwise_advised"] is True and rec["n_solved"] == {"A": 1, "B": 1, "C": 2}
    # a zero best cost: ties at zero share the win, everything else is infinitely slower
    rec = ov.performance_profile({"A": [0.0, 0.0], "B": [0.0, 2.0]}, [1, 100])
    assert rec["ratios"] == {"A": [1.0, 1.0], "B": [1.0, math.inf]} and rec["profiles"]["B"] == [0.5, 0.5]
    # ratios do not depend on the unit
    a = ov.performance_profile({"A": [1, 2, 4], "B": [2, 1, 4]}, [1, 2])["profiles"]
    b = ov.performance_profile({"A": [1000, 2000, 4000], "B": [2000, 1000, 4000]}, [1, 2])["profiles"]
    assert a == b == {"A": [2 / 3, 1.0], "B": [2 / 3, 1.0]}
    assert ov.performance_profile({"A": [np.float32("nan"), 2.0], "B": [np.float64("inf"), "4"]}, [1, 2])["profiles"] == {
        "A": [0.5, 0.5], "B": [0.0, 0.5]}
    for times, taus in (({}, [1]), ({"A": []}, [1]), ({"A": [1, 2], "B": [1]}, [1]), ({"A": [-1.0]}, [1]),
                        ({"A": [1.0]}, [float("inf")]), ({"A": [1.0]}, [float("nan")]), ([[1.0]], [1]), ({"A": ["x"]}, [1]),
                        ({"A": [-math.inf]}, [1]), ({"A": 3.0}, [1]), ({"A": [1.0]}, 2.0), ({"A": [[1.0]]}, [1]),
                        ({1: [1.0], "1": [2.0]}, [1])):
        with pytest.raises(ValueError):
            ov.performance_profile(times, taus)


def test_shifted_geometric_mean():
    assert ov.shifted_geometric_mean([1, 10, 100], 10) == pytest.approx(18.924895, abs=5e-7)  # research vector
    assert ov.shifted_geometric_mean([1, 10, 100], 10) == pytest.approx((11 * 20 * 110) ** (1 / 3) - 10, rel=1e-13)
    assert ov.shifted_geometric_mean([1, 10, 100], 0) == pytest.approx(10.0, rel=1e-13)  # the plain geometric mean
    assert ov.shifted_geometric_mean([4.0], 3.0) == pytest.approx(4.0, rel=1e-13)
    assert ov.shifted_geometric_mean([0.0, 0.0], 1.0) == pytest.approx(0.0, abs=1e-15)
    # between the geometric and the arithmetic mean, approaching the latter as the shift grows
    assert 10.0 < ov.shifted_geometric_mean([1, 10, 100], 10) < ov.shifted_geometric_mean([1, 10, 100], 1e6) < 37.0
    assert ov.shifted_geometric_mean([1, 10, 100], 1e6) == pytest.approx(37.0, abs=1e-2)
    for values, shift in (([], 1.0), ([0.0, 1.0], 0.0), ([-2.0], 1.0), ([1.0, float("nan")], 1.0), ([1.0], float("inf"))):
        with pytest.raises(ValueError):
            ov.shifted_geometric_mean(values, shift)


# --------------------------------------------------------------- paired tests

PAIRED_D = [1.2, -0.4, 0.9, 1.5, 0.3, -0.2, 0.8, 1.1, 0.6, 0.7]  # research vector: candidate - parent


def test_paired_instance_test_research_vector():
    parent = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0]
    rec = ov.paired_instance_test([p + d for p, d in zip(parent, PAIRED_D)], parent)
    assert rec["n"] == 10 and (rec["wins"], rec["losses"], rec["ties"]) == (8, 2, 0)
    # closed forms: sum d = 6.5, sum d^2 = 7.49, so var = (7.49 - 4.225) / 9
    sd = math.sqrt(3.265 / 9.0)
    assert rec["mean_diff"] == pytest.approx(0.65, abs=1e-12) and rec["sd"] == pytest.approx(sd, rel=1e-12)
    assert rec["se"] == pytest.approx(sd / math.sqrt(10.0), rel=1e-12) and rec["z"] == pytest.approx(0.65 * math.sqrt(10.0) / sd, rel=1e-12)
    # the brief's rounded values (scipy.stats)
    assert rec["sd"] == pytest.approx(0.6023, abs=5e-5) and rec["se"] == pytest.approx(0.1905, abs=5e-5)
    assert rec["z"] == pytest.approx(3.4127, abs=5e-5) and rec["t_p"] == pytest.approx(0.003859, abs=5e-7)
    # W+ = 55 - (1 + 3) = 51; exactly 7 of the 1024 sign patterns have W+ >= 51, and 7 have a mean >= 0.65
    assert rec["wilcoxon_w_plus"] == 51.0 and rec["wilcoxon_p"] == 7 / 1024 and rec["wilcoxon_method"] == "exact"
    assert rec["sign_flip_p"] == 7 / 1024 and rec["sign_flip_method"] == "exact"
    assert rec["wilcoxon_p"] == pytest.approx(0.006836, abs=5e-7)
    assert rec["candidate_mean"] - rec["parent_mean"] == pytest.approx(rec["mean_diff"], abs=1e-12)
    # independent implementations
    w = stats.wilcoxon(PAIRED_D, alternative="greater", method="exact")
    t = stats.ttest_1samp(PAIRED_D, 0.0, alternative="greater")
    assert rec["wilcoxon_p"] == pytest.approx(float(w.pvalue), rel=1e-12) and rec["t_p"] == pytest.approx(float(t.pvalue), rel=1e-9)


def _conditional_signed_rank_p(d):
    """P(W+ >= observed) over every sign assignment of the non-zero |d| with mid-ranks: the exact conditional test."""
    nz = [v for v in d if v != 0]
    if not nz:
        return 1.0
    ordered = sorted(abs(v) for v in nz)
    rank = {v: sum(i + 1 for i, u in enumerate(ordered) if u == v) / ordered.count(v) for v in set(ordered)}
    ranks = [rank[abs(v)] for v in nz]
    observed = sum(r for r, v in zip(ranks, nz) if v > 0)
    hits = sum(1 for signs in itertools.product([0, 1], repeat=len(nz)) if sum(r for r, s in zip(ranks, signs) if s) >= observed - 1e-9)
    return hits / 2 ** len(nz)


def test_paired_instance_test_with_ties_and_zeros():
    """Fact-check correction: the no-ties 'exact' table is wrong under ties (0.1875); the conditional p is 0.25."""
    d = [1.0, 1.0, 2.0, -1.0, 0.0]
    rec = ov.paired_instance_test(d, [0.0] * 5)
    # mid-ranks of |d| = 1, 1, 1, 2 are 2, 2, 2, 4; W+ = 8; sums >= 8 arise from 4 of the 16 sign patterns
    assert rec["wilcoxon_p"] == 0.25 and rec["wilcoxon_w_plus"] == 8.0 and rec["wilcoxon_n"] == 4
    assert rec["sign_flip_p"] == 0.25 and (rec["wins"], rec["losses"], rec["ties"]) == (3, 1, 1)
    assert rec["wilcoxon_min_p"] == 1 / 16  # four non-zero pairs can never reach 0.05
    assert float(stats.wilcoxon(d, alternative="greater", method="exact").pvalue) == pytest.approx(0.1875)  # the trap
    assert ov.paired_instance_test([1.0] * 5, [0.0] * 5)["wilcoxon_p"] == 1 / 32  # five wins: the first size below 0.05
    assert ov.paired_instance_test([1.0] * 7, [0.0] * 7)["wilcoxon_min_p"] == 1 / 128  # seven for 0.01
    rng = np.random.default_rng(59)
    for _ in range(400):  # integer-valued differences: ties and zeros everywhere
        n = int(rng.integers(1, 10))
        d = [float(v) for v in rng.integers(-3, 4, size=n)]
        rec = ov.paired_instance_test(d, [0.0] * n)
        assert rec["wilcoxon_p"] == pytest.approx(_conditional_signed_rank_p(d), abs=1e-12)
        assert rec["wilcoxon_p"] >= rec["wilcoxon_min_p"] and rec["ties"] == d.count(0.0)


def _sign_flip_reference(d):
    """Exact sign-flip p-value: an assignment has mean >= the observed one iff the d_i it flips sum to <= 0.

    Floats are taken at their binary value and the subset sums are formed in integers, so nothing is rounded.
    """
    q = [F(v) for v in d]
    den = max(v.denominator for v in q)  # every denominator is a power of two
    sums = [0]
    for v in q:
        sums += [s + int(v * den) for s in sums]
    return sum(1 for s in sums if s <= 0) / len(sums)


def test_paired_instance_test_sign_flip_does_not_depend_on_scale():
    """The sign-flip p-value is scale-free; the core routine's absolute tie tolerance is not (reported as a defect)."""
    for scale in (1e-9, 1e-3, 1.0, 3.0, 123456.789, 1e9, 1e15):
        rec = ov.paired_instance_test([v * scale for v in PAIRED_D], [0.0] * 10)
        assert rec["sign_flip_p"] == 7 / 1024 and rec["wilcoxon_p"] == 7 / 1024
        assert rec["z"] == pytest.approx(3.4127, abs=5e-5) and rec["t_p"] == pytest.approx(0.003859, abs=5e-7)
    # four wins and no loss: only the observed assignment reaches the observed mean, so p = 1/16, never 0
    rec = ov.paired_instance_test([8705.4, 2727.1, 2562.7, 2381.9], [0.0] * 4)
    assert rec["sign_flip_p"] == 1 / 16 and rec["wilcoxon_p"] == 1 / 16
    rng = np.random.default_rng(61)
    for trial in range(200):
        n = int(rng.integers(1, 11))
        if trial % 2:  # integers times a power of two: every tie is exact at any scale
            scale = 2.0 ** int(rng.integers(-30, 40))
            d = [float(v) * scale for v in rng.integers(-4, 5, size=n)]
        else:  # continuous data at an arbitrary scale: no ties
            d = (rng.normal(size=n) * 10.0 ** int(rng.integers(-9, 10))).tolist()
        rec = ov.paired_instance_test(d, [0.0] * n)
        assert rec["sign_flip_p"] == pytest.approx(_sign_flip_reference(d), abs=1e-12)
        assert rec["sign_flip_p"] >= 0.5**n  # the observed assignment always counts


def test_paired_instance_test_edge_cases():
    rec = ov.paired_instance_test([1.0, 2.0, 3.0, 5.0], [1.0, 2.0, 2.0, 6.0])  # d = 0, 0, 1, -1
    assert (rec["wins"], rec["losses"], rec["ties"]) == (1, 1, 2) and rec["mean_diff"] == 0.0 and rec["z"] == 0.0
    assert rec["wilcoxon_n"] == 2  # zero differences are dropped by the signed-rank test
    one = ov.paired_instance_test([2.0], [1.0])
    assert one["n"] == 1 and one["sd"] is None and one["se"] == math.inf and one["z"] == 0.0 and one["t_p"] == 1.0
    same = ov.paired_instance_test([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])  # identical gains: se = 0
    assert same["se"] == 0.0 and same["z"] == math.inf and same["t_p"] == 0.0 and same["wilcoxon_p"] == 1 / 8
    worse = ov.paired_instance_test([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert worse["z"] == -math.inf and worse["t_p"] == 1.0 and worse["wilcoxon_p"] == 1.0 and worse["sign_flip_p"] == 1.0
    tie = ov.paired_instance_test([1.0, 2.0], [1.0, 2.0])
    assert tie["z"] == 0.0 and tie["ties"] == 2 and tie["wilcoxon_p"] == 1.0
    for cand, par in (([], []), ([1.0, 2.0], [1.0]), ([1.0, float("nan")], [1.0, 2.0]), ([1.0, 2.0], [1.0, float("inf")]),
                      (3.0, [1.0]), ("12", [1.0, 2.0])):
        with pytest.raises(ValueError):
            ov.paired_instance_test(cand, par)
    for kwargs in (dict(B=0), dict(B=2.5), dict(seed=None)):
        with pytest.raises(ValueError):
            ov.paired_instance_test([1.0, 2.0], [0.0, 0.0], **kwargs)
    assert ov.paired_instance_test(np.array([1.0, 2.0]), (0.0, 0.0))["wins"] == 2  # arrays and tuples are fine
    json.dumps(one), json.dumps(same)


def test_paired_instance_test_large_sample_forms():
    rng = np.random.default_rng(23)
    d = rng.normal(0.3, 1.0, size=40)
    a = ov.paired_instance_test(d.tolist(), [0.0] * 40, seed=1)
    assert a["wilcoxon_method"] == "normal approximation" and a["sign_flip_method"] == "monte carlo"
    w = stats.wilcoxon(d, alternative="greater", method="approx", correction=True)
    assert a["wilcoxon_p"] == pytest.approx(float(w.pvalue), rel=1e-9)
    assert a["sign_flip_p"] == pytest.approx(a["t_p"], abs=0.01)  # 20000 flips: Monte Carlo error about 0.001
    assert ov.paired_instance_test(d.tolist(), [0.0] * 40, seed=1) == a  # the seed fixes every draw
    b = ov.paired_instance_test(d.tolist(), [0.0] * 40, seed=2, B=5000)
    assert b["sign_flip_p"] != a["sign_flip_p"] and b["wilcoxon_p"] == a["wilcoxon_p"]


def _wilcoxon_attainable_size(n, alpha):
    """Largest P(W+ >= w) that does not exceed alpha for n untied pairs, by enumerating all 2^n sign patterns."""
    counts = [0] * (n * (n + 1) // 2 + 1)
    for signs in itertools.product([0, 1], repeat=n):
        counts[sum(rank for rank, s in zip(range(1, n + 1), signs) if s)] += 1
    tail, size = 0, 0.0
    for w in range(len(counts) - 1, -1, -1):
        tail += counts[w]
        if tail / 2**n > alpha:
            break
        size = tail / 2**n
    return size


def test_paired_instance_test_calibration_under_the_null():
    """1000 null comparisons on 10 instances: each one-sided test must reject at about its nominal 5%.

    The standard error of a rejection rate near 0.05 over 1000 trials is sqrt(0.05 * 0.95 / 1000) = 0.0069;
    the tolerance is 3.5 of those.  The t-test is exact for normal data (size 0.05).  The exact Wilcoxon and
    sign-flip tests are discrete, so their true size is the largest attainable level below 0.05:
    43/1024 = 0.0420 and 51/1024 = 0.0498 for n = 10.
    """
    assert _wilcoxon_attainable_size(10, 0.05) == 43 / 1024
    rng = np.random.default_rng(29)
    trials = 1000
    tol = 3.5 * math.sqrt(0.05 * 0.95 / trials)
    reject = {"t_p": 0, "wilcoxon_p": 0, "sign_flip_p": 0}
    for _ in range(trials):
        rec = ov.paired_instance_test(rng.normal(size=10).tolist(), rng.normal(size=10).tolist())
        for key in reject:
            reject[key] += rec[key] <= 0.05
    assert abs(reject["t_p"] / trials - 0.05) < tol
    assert abs(reject["wilcoxon_p"] / trials - 43 / 1024) < tol
    assert abs(reject["sign_flip_p"] / trials - 51 / 1024) < tol


# ------------------------------------------------------ Mak-Morton-Wood interval


def test_mak_morton_wood_interval_hand_computation():
    # gaps 1..5: mean 3, sd sqrt(2.5), se sqrt(0.5); t(0.95, 4 df) = 2.131847 (t table)
    rec = ov.mak_morton_wood_interval([1, 2, 3, 4, 5])
    assert rec["k"] == 5 and rec["point"] == 3.0 and rec["sd"] == pytest.approx(math.sqrt(2.5), rel=1e-14)
    assert rec["se"] == pytest.approx(math.sqrt(0.5), rel=1e-14) and rec["t_quantile"] == pytest.approx(2.131847, abs=5e-7)
    assert rec["upper"] == pytest.approx(3.0 + 2.131847 * math.sqrt(0.5), abs=1e-6)
    assert rec["interval"] == [0.0, rec["upper"]] and rec["valid"] is True and rec["n_negative"] == 0
    assert rec["alpha"] == 0.05 and rec["confidence"] == 0.95 and rec["min_gap"] == 1.0
    # other tabulated quantiles: t(0.975, 9) = 2.262157, t(0.95, 29) = 1.699127, t(0.99, 1) = 31.82052
    assert ov.mak_morton_wood_interval(range(10), alpha=0.025)["t_quantile"] == pytest.approx(2.262157, abs=5e-7)
    assert ov.mak_morton_wood_interval(range(30))["t_quantile"] == pytest.approx(1.699127, abs=5e-7)
    assert ov.mak_morton_wood_interval([0.0, 1.0], alpha=0.01)["t_quantile"] == pytest.approx(31.82052, abs=5e-6)
    assert ov.mak_morton_wood_interval([2.0, 2.0, 2.0])["upper"] == 2.0  # no spread: the bound is the point


def test_mak_morton_wood_interval_flags_broken_premises_and_bad_input():
    rec = ov.mak_morton_wood_interval([0.5, -0.2, 0.1, 0.3])  # a negative batch gap: that batch was not solved
    assert rec["valid"] is False and rec["n_negative"] == 1 and rec["min_gap"] == -0.2
    assert ov.mak_morton_wood_interval([0.5, -0.2, 0.1, 0.3], neg_tol=0.25)["valid"] is True
    rec = ov.mak_morton_wood_interval([-3.0, -2.5, -3.5])
    assert rec["upper"] < 0.0 and rec["interval"] == [0.0, 0.0] and rec["valid"] is False
    for gaps, alpha in (([1.0], 0.05), ([], 0.05), ([1.0, float("nan")], 0.05), ([1.0, 2.0], 0.0), ([1.0, 2.0], 1.0),
                        ([1.0, 2.0], float("nan")), (4.0, 0.05), ("12", 0.05)):
        with pytest.raises(ValueError):
            ov.mak_morton_wood_interval(gaps, alpha)
    with pytest.raises(ValueError):
        ov.mak_morton_wood_interval([1.0, 2.0], neg_tol=-1.0)


def test_mak_morton_wood_interval_calibration_on_normal_batches():
    """For normal batch gaps the bound is an exact t interval: it must cover the true mean 95% (and 80%) of the time.

    4000 repetitions: the standard error of a coverage of 0.95 is 0.0034 and of 0.80 is 0.0063; tolerance 3.5 SE.
    """
    rng = np.random.default_rng(31)
    reps, cover95, cover80 = 4000, 0, 0
    for _ in range(reps):
        g = rng.normal(2.0, 1.0, size=10).tolist()
        cover95 += ov.mak_morton_wood_interval(g)["upper"] >= 2.0
        cover80 += ov.mak_morton_wood_interval(g, alpha=0.2)["upper"] >= 2.0
    assert abs(cover95 / reps - 0.95) < 3.5 * math.sqrt(0.95 * 0.05 / reps)
    assert abs(cover80 / reps - 0.80) < 3.5 * math.sqrt(0.80 * 0.20 / reps)


def _newsvendor_batch_gaps(x_hat, xi):
    """G = mean f(x_hat, xi) - min_x mean f(x, xi) per batch, f = x - 4 min(x, xi); xi has shape (..., m).

    The batch objective is convex piecewise linear with kinks at the sampled demands, so its minimum
    over [0, 100] is attained at a sample point or at 0: the batch problems are solved exactly.
    """
    m = xi.shape[-1]
    srt = np.sort(xi, axis=-1)
    below = np.cumsum(srt, axis=-1)
    j = np.arange(1, m + 1)
    at_samples = srt - 4.0 * (below + (m - j) * srt) / m
    batch_min = np.minimum(at_samples.min(axis=-1), 0.0)
    return x_hat - 4.0 * np.minimum(x_hat, xi).mean(axis=-1) - batch_min


def test_mak_morton_wood_interval_on_the_newsvendor():
    """Research vector: demand U(0, 100), x* = 75, z* = -112.5; x_hat = 60 has true gap 4.5 (closed form).

    For k = 30 batches of m = 50 the brief reports coverage 0.996 of the nominal 95% bound, mean point estimate
    5.275, and 0.763 at x_hat = 75 (pure bias); its fact-check, with another seed, 0.993, 5.271 and 0.765.
    The references below are the midpoints.  Everything is Monte Carlo, so the tolerances are several standard
    errors of the difference: coverage SE is 0.0018 here (1500 repetitions) and about 0.001 for the reference;
    the mean point estimates have SE near 0.02.
    """
    true_gap = (-3.0 * 60 + 60.0**2 / 50.0) - (-3.0 * 75 + 75.0**2 / 50.0)  # E f(x) = -3x + x^2/50
    assert true_gap == pytest.approx(4.5)
    rng = np.random.default_rng(37)
    reps = 1500
    xi = rng.uniform(0.0, 100.0, size=(reps, 30, 50))
    gaps60, gaps75 = _newsvendor_batch_gaps(60.0, xi), _newsvendor_batch_gaps(75.0, xi)
    assert gaps60.min() >= -1e-9 and gaps75.min() >= -1e-9  # exact batch optima: no negative gap beyond rounding
    recs = [ov.mak_morton_wood_interval(g.tolist(), neg_tol=1e-9) for g in gaps60]
    coverage = np.mean([r["upper"] >= true_gap for r in recs])
    assert coverage >= 0.95  # conservative, as the bias argument says
    assert coverage == pytest.approx(0.9945, abs=0.008)
    assert all(r["valid"] for r in recs)
    assert np.mean([r["point"] for r in recs]) == pytest.approx(5.273, abs=0.1)
    assert np.mean([ov.mak_morton_wood_interval(g.tolist())["point"] for g in gaps75]) == pytest.approx(0.764, abs=0.1)


# ---------------------------------------------------------- selection inflation


def test_selection_inflation_closed_forms_and_table():
    rp = math.sqrt(math.pi)
    asin3 = math.asin(1.0 / 3.0)
    got = {k: ov.selection_inflation(k) for k in (1, 2, 3, 4, 5, 10, 20, 50, 100, 1000, 12, 12.5, 13)}
    closed = {1: 0.0, 2: 1.0 / rp, 3: 1.5 / rp, 4: 1.5 / rp * (1.0 + 2.0 / math.pi * asin3), 5: 1.25 / rp * (1.0 + 6.0 / math.pi * asin3)}
    for k, value in closed.items():  # order-statistic closed forms for the normal maximum
        assert got[k] == pytest.approx(value, abs=1e-9)
    # research vector, reproduced by the fact-check with 30-digit quadrature; Smith & Winkler 2006 (Figure 2)
    # print 0.56, 0.85, 1.03 and 1.54 for 2, 3, 4 and 10 alternatives
    table = {2: 0.5642, 3: 0.8463, 4: 1.0294, 5: 1.1630, 10: 1.5388, 20: 1.8675, 50: 2.2491, 100: 2.5076, 1000: 3.2414}
    for k, value in table.items():
        assert got[k] == pytest.approx(value, abs=5e-5)
    for k, printed in {2: 0.56, 3: 0.85, 4: 1.03, 10: 1.54}.items():
        assert round(got[k], 2) == printed
    assert ov.selection_inflation(3.0) == got[3] and type(got[3]) is float
    assert got[12] < got[12.5] < got[13]  # effective (non-integer) counts are allowed


def _expected_max_by_tail_formula(k):
    """E[max] = int_0^inf (1 - Phi^k) dx - int_-inf^0 Phi^k dx: a different integral from the one in stats_core."""
    pos = integrate.quad(lambda x: -math.expm1(k * log_ndtr(x)), 0.0, 40.0, limit=400, epsabs=1e-13, epsrel=1e-13)[0]
    neg = integrate.quad(lambda x: math.exp(k * log_ndtr(x)), -40.0, 0.0, limit=400, epsabs=1e-13, epsrel=1e-13)[0]
    return pos - neg


def test_selection_inflation_against_independent_quadrature_and_simulation():
    for k in (7, 12.5, 250, 10**4, 10**6, 10**9):
        assert ov.selection_inflation(k) == pytest.approx(_expected_max_by_tail_formula(k), abs=1e-8)
    # simulation: 200000 maxima of 20 standard normals; sd of the maximum is about 0.525, so SE = 0.0012
    rng = np.random.default_rng(41)
    sim = rng.standard_normal((200_000, 20)).max(axis=1)
    assert ov.selection_inflation(20) == pytest.approx(float(sim.mean()), abs=5 * float(sim.std()) / math.sqrt(sim.size))
    for bad in (0, 0.5, -3, float("nan"), float("inf"), 2e9, 10**20, None, "many"):
        with pytest.raises(ValueError):
            ov.selection_inflation(bad)


# --------------------------------------------------------------------- knapsack


def _knapsack_by_enumeration(costs, weights, capacity):
    best = None
    for x in itertools.product([0, 1], repeat=len(costs)):
        if sum(w * v for w, v in zip(weights, x)) <= capacity:
            value = sum(c * v for c, v in zip(costs, x))
            if best is None or value < best:
                best = value
    return best


def _check_knapsack(costs, weights, capacity):
    rec = ov.knapsack_min_cost(costs, weights, capacity)
    expected = _knapsack_by_enumeration(costs, weights, capacity)
    assert rec["feasible"] is (expected is not None) and rec["cost"] == expected
    if expected is not None:
        assert set(rec["x"]) <= {0, 1} and len(rec["x"]) == len(costs)
        assert sum(w * v for w, v in zip(weights, rec["x"])) == rec["weight"] <= capacity
        assert sum(c * v for c, v in zip(costs, rec["x"])) == expected
        assert type(rec["cost"]) is int and type(rec["weight"]) is int
    else:
        assert rec["x"] is None and rec["weight"] is None
    return rec


def test_knapsack_hand_example():
    # {1, 2} weighs 7 and costs -11; item 0 alone costs -10; item 3 has a positive cost and is never taken
    rec = ov.knapsack_min_cost([-10, -7, -4, 3], [5, 4, 3, 1], 7)
    assert rec == {"feasible": True, "cost": -11, "x": [0, 1, 1, 0], "weight": 7, "capacity": 7, "n_items": 4}
    assert ov.knapsack_min_cost([-10, -7, -4, 3], [5, 4, 3, 1], 100)["cost"] == -21  # capacity not binding
    assert ov.knapsack_min_cost([-10, -7, -4, 3], [5, 4, 3, 1], 0)["cost"] == 0
    assert ov.knapsack_min_cost([], [], 5) == {"feasible": True, "cost": 0, "x": [], "weight": 0, "capacity": 5, "n_items": 0}
    assert ov.knapsack_min_cost([-1], [1], -1)["feasible"] is False  # nothing fits a negative capacity
    # a negative weight frees capacity: taking item 0 (cost +2) makes room for item 1 (cost -5)
    assert ov.knapsack_min_cost([2, -5], [-3, 4], 1) == {"feasible": True, "cost": -3, "x": [1, 1], "weight": 1, "capacity": 1,
                                                         "n_items": 2}
    assert ov.knapsack_min_cost([2.0, -5.0], [-3.0, 4.0], 1.0)["cost"] == -3  # integral floats are accepted


def test_knapsack_matches_enumeration():
    rng = np.random.default_rng(43)
    n_infeasible = 0
    for trial in range(700):
        n = int(rng.integers(0, 11))
        costs = [int(v) for v in rng.integers(-20, 21, size=n)]
        if trial % 3 == 0:  # non-negative weights, the textbook case
            weights = [int(v) for v in rng.integers(0, 13, size=n)]
            capacity = int(rng.integers(0, 40))
        elif trial % 3 == 1:  # negative weights and capacities
            weights = [int(v) for v in rng.integers(-6, 13, size=n)]
            capacity = int(rng.integers(-12, 40))
        else:  # weights with a common factor, so the table is rescaled by the gcd
            factor = int(rng.integers(2, 8))
            weights = [factor * int(v) for v in rng.integers(-2, 9, size=n)]
            capacity = int(rng.integers(-5, 12 * factor))
        rec = _check_knapsack(costs, weights, capacity)
        n_infeasible += not rec["feasible"]
    assert 0 < n_infeasible < 300


def test_knapsack_is_exact_beyond_64_bits():
    rng = np.random.default_rng(47)
    for _ in range(100):
        n = int(rng.integers(1, 9))
        costs = [int(v) * 10**24 + int(u) for v, u in zip(rng.integers(-9, 10, size=n), rng.integers(-9, 10, size=n))]
        weights = [int(v) for v in rng.integers(1, 9, size=n)]
        _check_knapsack(costs, weights, int(rng.integers(0, 25)))
    # one unit in the last place decides: 2**70 + 1 beats 2**70
    rec = ov.knapsack_min_cost([-(2**70), -(2**70 + 1), -1], [3, 3, 1], 3)
    assert rec["x"] == [0, 1, 0] and rec["cost"] == -(2**70 + 1)
    _check_knapsack([-(10**30)] * 6, [10**20, 2 * 10**20, 3 * 10**20, 10**20, 10**20, 4 * 10**20], 6 * 10**20)  # huge weights, gcd 1e20


def test_knapsack_rejects_non_integer_data_and_oversized_tables():
    for costs, weights, cap in (([-1.5, 2], [1, 1], 3), ([-1, 2], [1.5, 1], 3), ([-1, 2], [1, 1], 2.5), ([-1], [1, 1], 3),
                                ([True, -1], [1, 1], 3), ([-1, float("nan")], [1, 1], 3), (["-1", 2], [1, 1], 3),
                                ([F(-1, 2), 2], [1, 1], 3), ([-1, 2], [1, 1], F(10**400, 3)), ([-1, 2], [1, float("inf")], 3)):
        with pytest.raises(ValueError):
            ov.knapsack_min_cost(costs, weights, cap)
    with pytest.raises(ValueError):  # the table is max(items, 16) x (capacity + 1) = 16 x 13 cells
        ov.knapsack_min_cost([-1, -1, -1], [5, 7, 11], 12, max_cells=207)
    assert ov.knapsack_min_cost([-1, -1, -1], [5, 7, 11], 12, max_cells=208)["cost"] == -2
    with pytest.raises(ValueError):  # a capacity far beyond the default table is refused, not attempted
        ov.knapsack_min_cost([-1, -1, -1], [5 * 10**9 + 1, 7 * 10**9, 11 * 10**9], 12 * 10**9)
    # ... unless the weights share a factor that brings it back in range, or the capacity does not bind
    assert ov.knapsack_min_cost([-1, -1, -1], [5 * 10**9, 7 * 10**9, 11 * 10**9], 12 * 10**9)["cost"] == -2
    assert ov.knapsack_min_cost([-1, -1, -1], [5 * 10**9 + 1, 7 * 10**9, 11 * 10**9], 10**12)["cost"] == -3
    # integers may arrive as numpy integers or integral rationals
    assert ov.knapsack_min_cost(np.array([-10, -7, -4, 3]), [F(5), F(4), 3, np.int64(1)], np.int64(7))["cost"] == -11
    for bad in (5, "12", None):
        with pytest.raises(ValueError):
            ov.knapsack_min_cost(bad, [1], 1)


def test_knapsack_gives_exact_lagrangian_bounds_for_generalised_assignment():
    """min sum c_ij x_ij, every job on one machine, machine capacities.  Dualising the assignment rows with ANY
    integer u gives  L(u) = sum_j u_j + sum_i knapsack_i(c_i - u)  <= optimum (found here by enumeration)."""
    rng = np.random.default_rng(53)
    n_checked = n_positive = 0
    for _ in range(60):
        n_m, n_j = int(rng.integers(2, 4)), int(rng.integers(3, 6))
        cost = rng.integers(1, 20, size=(n_m, n_j))
        weight = rng.integers(1, 8, size=(n_m, n_j))
        cap = rng.integers(6, 16, size=n_m)
        best = None
        for assign in itertools.product(range(n_m), repeat=n_j):
            load = [0] * n_m
            for j, i in enumerate(assign):
                load[i] += int(weight[i][j])
            if all(load[i] <= cap[i] for i in range(n_m)):
                total = sum(int(cost[i][j]) for j, i in enumerate(assign))
                best = total if best is None else min(best, total)
        if best is None:
            continue
        n_checked += 1
        multipliers = [rng.integers(-5, 25, size=n_j) for _ in range(6)] + [cost.min(axis=0)]
        for u in multipliers:
            bound = int(u.sum()) + sum(ov.knapsack_min_cost((cost[i] - u).tolist(), weight[i].tolist(), int(cap[i]))["cost"]
                                       for i in range(n_m))
            assert bound <= best
            n_positive += bound > 0
        # with u_j = cheapest machine for job j every reduced cost is >= 0, so the bound is the sum of column minima
        u = cost.min(axis=0)
        bound = int(u.sum()) + sum(ov.knapsack_min_cost((cost[i] - u).tolist(), weight[i].tolist(), int(cap[i]))["cost"]
                                   for i in range(n_m))
        assert bound == int(cost.min(axis=0).sum())
    assert n_checked > 30 and n_positive > n_checked


# ---------------------------------------------------------- certificate_profile


def test_certificate_profile_minimisation():
    p = ov.certificate_profile(-100.0, 95.0, sense="min", baseline_score=-110.0)
    assert (p["objective"], p["bound"], p["baseline_objective"]) == (100.0, 95.0, 110.0)
    assert p["gap"] == {"abs": 5.0, "rel": 0.05}  # the brief's gap vector: primal 100, dual 95
    assert p["consistent"] is True and p["status"] == "gap_certified"
    assert (p["evidence_level"], p["evidence_rank"], p["bound_level"]) == ("L3", 3, "independent")
    assert p["improvement"]["abs"] == 10.0 and p["improvement"]["rel"] == pytest.approx(10.0 / 110.0)
    assert p["improvement"]["gap_closed"] == pytest.approx(10.0 / 15.0)  # baseline gap 15, champion gap 5
    assert any("remaining gap" in s for s in p["unproven"]) and any("model" in s for s in p["unproven"])
    assert p["notes"] == [] and p["sense"] == "min"
    # the way certify.py reads it
    g = p.get("gap") or {}
    assert f"relative gap {g['rel']:.4%}" == "relative gap 5.0000%"


def test_certificate_profile_maximisation_mirrors_the_convention():
    # value 95 with a checked upper bound of 100: bound_score = -100, so that a higher bound score is a tighter bound
    p = ov.certificate_profile(95.0, -100.0, sense="max", baseline_score=90.0)
    assert (p["objective"], p["bound"], p["baseline_objective"]) == (95.0, 100.0, 90.0)
    assert p["gap"]["abs"] == 5.0 and p["gap"]["rel"] == pytest.approx(5.0 / 95.0)
    assert p["evidence_level"] == "L3" and p["improvement"]["abs"] == 5.0 and p["improvement"]["gap_closed"] == pytest.approx(0.5)
    # the same scores read as a minimisation describe cost -95 with lower bound -100: the gap is identical
    q = ov.certificate_profile(95.0, -100.0, sense="min")
    assert (q["objective"], q["bound"]) == (-95.0, -100.0) and q["gap"] == p["gap"]
    # of several bound scores the kit keeps the maximum, which is the tighter bound in both senses
    assert ov.certificate_profile(95.0, max(-100.0, -98.0), sense="max")["gap"]["abs"] == 3.0
    assert ov.certificate_profile(-100.0, max(95.0, 97.0), sense="min")["gap"]["abs"] == 3.0


def test_certificate_profile_evidence_ladder():
    assert ov.certificate_profile(None)["evidence_level"] == "L0"
    assert ov.certificate_profile(None, 95.0)["status"] == "no_checked_solution"
    primal_only = ov.certificate_profile(-100.0, baseline_score=-110.0)
    assert primal_only["evidence_level"] == "L1" and primal_only["status"] == "no_bound"
    assert primal_only["gap"] == {"abs": None, "rel": None} and primal_only["consistent"] is None
    assert primal_only["bound_level"] is None and primal_only["improvement"] == {"abs": 10.0, "rel": pytest.approx(1 / 11), "gap_closed": None}
    assert any("no certified bound" in s for s in primal_only["unproven"])
    assert ((primal_only.get("gap") or {}).get("rel")) is None  # certify.py then reports "not run"
    for level, expected in (("solver_attested", "L2"), ("replicated", "L2"), ("independent", "L3"), ("exact", "L4"),
                            ("EXACT", "L4")):
        p = ov.certificate_profile(-100.0, 95.0, bound_level=level)
        assert p["evidence_level"] == expected and p["evidence"] == ov.EVIDENCE_LEVELS[expected]
    unknown = ov.certificate_profile(-100.0, 95.0, bound_level="trust me")
    assert unknown["evidence_level"] == "L2" and any("bound_level" in s for s in unknown["notes"])
    assert set(ov.EVIDENCE_LEVELS) == {"L0", "L1", "L2", "L3", "L4"}
    # proven optimal: nothing about a remaining gap is left unproven
    optimal = ov.certificate_profile(-100.0, 100.0)
    assert optimal["gap"] == {"abs": 0.0, "rel": 0.0} and not any("remaining gap" in s for s in optimal["unproven"])


def test_certificate_profile_refuses_a_bound_that_contradicts_a_checked_solution():
    crossed = ov.certificate_profile(-100.0, 105.0)  # "lower bound" 105 on a cost of 100
    assert crossed["consistent"] is False and crossed["status"] == "inconsistent" and crossed["evidence_level"] == "L0"
    assert crossed["gap"] == {"abs": None, "rel": None} and crossed["improvement"]["gap_closed"] is None
    assert "contradict" in crossed["evidence"] and (crossed["objective"], crossed["bound"]) == (100.0, 105.0)
    # a bound that the BASELINE beats is just as wrong, even if the champion does not beat it
    assert ov.certificate_profile(-100.0, 98.0, baseline_score=-97.0)["status"] == "inconsistent"
    assert ov.certificate_profile(-100.0, 98.0, baseline_score=-99.0)["status"] == "gap_certified"
    assert ov.certificate_profile(95.0, -90.0, sense="max")["status"] == "inconsistent"  # upper bound 90 below value 95
    # rounding-level crossings are tolerated: tol * max(1, |objective|, |bound|) = 1e-7 here
    near = ov.certificate_profile(-100.0, 100.0 + 5e-8)
    assert near["consistent"] is True and near["gap"]["abs"] == pytest.approx(5e-8, rel=1e-6)
    assert ov.certificate_profile(-100.0, 100.0 + 5e-7)["consistent"] is False
    assert ov.certificate_profile(-100.0, 100.0 + 5e-7, tol=1e-6)["consistent"] is True
    # a champion worse than the baseline shows as a negative improvement, not as an error
    worse = ov.certificate_profile(-100.0, 80.0, baseline_score=-90.0)
    assert worse["improvement"]["abs"] == -10.0 and worse["improvement"]["gap_closed"] == pytest.approx(-1.0)


def test_certificate_profile_never_raises_on_thin_input():
    odd = [None, float("nan"), float("inf"), "abc", "12.5", True, [], object(), 1e308, -1e308, 0, 3]
    keys = {"sense", "objective", "bound", "baseline_objective", "primal_score", "bound_score", "baseline_score", "gap",
            "consistent", "evidence_level", "evidence_rank", "evidence", "bound_level", "status", "improvement", "unproven",
            "notes"}
    for primal, bound, base in itertools.product(odd, repeat=3):
        for sense in ("min", "max", "MINIMIZE", "bogus", None, 7):
            p = ov.certificate_profile(primal, bound, sense=sense, baseline_score=base)
            assert set(p) == keys and p["evidence_level"] in ov.EVIDENCE_LEVELS
            assert p["evidence_rank"] == int(p["evidence_level"][1])
            rel = p["gap"]["rel"]
            assert rel is None or rel >= 0.0
            assert (p["status"] == "gap_certified") == (rel is not None)
            json.dumps(p)
    p = ov.certificate_profile("12.5", "abc", sense="bogus", baseline_score=float("nan"), bound_level=None, tol="x")
    assert p["primal_score"] == 12.5 and p["bound_score"] is None and p["objective"] is None and p["evidence_level"] == "L1"
    assert len(p["notes"]) == 3  # bound_score, baseline_score, sense
    assert ov.certificate_profile(-100.0, 95.0, sense="bogus")["gap"] == {"abs": 5.0, "rel": 0.05}  # the gap needs no sense


# ------------------------------------------------------------- module contract


def test_records_are_json_serialisable_and_functions_documented():
    families, cost, upper, int_idx = _facility()
    P, q = _portfolio()
    records = [
        ov.round_then_check(_facility_point((1, 1, 1), HIGHS_Y), families, integer_idx=int_idx, lower=0.0, upper=upper),
        ov.dual_bound_lp(LP_C, LP_A, LP_B, [0, F(2, 3)], [0, 0], [3, 3]),
        ov.dual_bound_lp(LP_C, LP_A, LP_B, [0, 0.5], [0, 0], [3, None], exact=False),
        ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, 1], [0, 0], [10, 10]),
        ov.farkas_infeasibility_check(FARKAS_ROWS, [-1, 2], [0, 0], [10, None]),
        ov.qp_dual_bound(P, q, [0.01] * 8, 0.123), ov.qp_dual_bound(P, q, [0.01] * 8, 0.123, exact=True),
        ov.kkt_residuals(P, q, [0.125] * 8, [0.0] * 8, 0.02), ov.gap(100, 95), ov.gap(1, -math.inf),
        ov.primal_integral([(2, 12), (5, 10)], 10, 10), ov.performance_profile({"A": [1, None], "B": [2, 3]}, [1, 2]),
        ov.paired_instance_test(PAIRED_D, [0.0] * 10), ov.mak_morton_wood_interval([1, 2, 3]),
        ov.knapsack_min_cost([-10, -7], [5, 4], 7), ov.certificate_profile(-100.0, 95.0, baseline_score=-110.0),
        {"value": ov.recompute_objective(cost, [0.0] * 21), "sgm": ov.shifted_geometric_mean([1, 10], 1),
         "inflation": ov.selection_inflation(20), "primal_gap": ov.primal_gap(12, 10)},
    ]
    for rec in records:
        assert json.loads(json.dumps(rec)) is not None
    for name in ov.__all__:
        obj = getattr(ov, name)
        if callable(obj):
            assert obj.__doc__ and len(obj.__doc__.strip()) > 80, name


def test_numpy_inputs_give_the_same_records_as_lists():
    """Evaluators hold their data in arrays; every function must take them exactly like lists."""
    families, cost, upper, int_idx = _facility()
    point = _facility_point((1, 1, 1), HIGHS_Y)
    as_lists = ov.round_then_check(point, families, integer_idx=int_idx, lower=0.0, upper=upper)
    arrays = [{"name": f["name"], "A": np.array(f["A"]), "sense": f["sense"], "b": np.asarray(f["b"], dtype=float) if isinstance(f["b"], list) else f["b"]}
              for f in families]
    as_arrays = ov.round_then_check(np.array(point), arrays, integer_idx=np.array(int_idx), lower=np.zeros(21), upper=np.array(upper),
                                    tol_abs=np.float64(1e-9), tol_rel=np.float32(0.0))
    assert as_arrays == as_lists
    assert ov.recompute_objective(np.array(cost), np.array(point)) == ov.recompute_objective(cost, point)
    assert ov.dual_bound_lp(np.array(LP_C), np.array(LP_A), np.array(LP_B), np.array([0.25, 0.5]), np.zeros(2), np.full(2, 3.0)) == \
        ov.dual_bound_lp(LP_C, LP_A, LP_B, [0.25, 0.5], [0, 0], [3, 3])
    P, q = _portfolio()
    lam, nu = [0.01] * 8, 0.123
    assert ov.qp_dual_bound(np.array(P), np.array(q), np.array(lam), np.float64(nu)) == ov.qp_dual_bound(P, q, lam, nu)
    assert ov.kkt_residuals(np.array(P), np.array(q), np.full(8, 0.125), np.zeros(8), np.float64(0.02)) == \
        ov.kkt_residuals(P, q, [0.125] * 8, [0.0] * 8, 0.02)
    rows = [(np.array([1, 1]), "<=", np.int64(1)), (np.array([1.0, 1.0]), ">=", np.float64(3.0))]
    assert ov.farkas_infeasibility_check(rows, np.array([-1.0, 1.0]), np.zeros(2), np.full(2, 10.0))["exact"]["margin"] == "2"
    assert ov.gap(np.float64(100.0), np.float32(95.0))["rel"] == 0.05
    assert ov.primal_integral(np.array([[2.0, 12.0], [5.0, 10.0]]), np.int64(10), np.float64(10.0))["primal_integral"] == pytest.approx(2.5)
    assert ov.performance_profile({"A": np.array([1.0, 2.0, 4.0, 10.0]), "B": np.array([2.0, 2.0, 1.0, np.inf])}, np.array([1, 2, 4]))["profiles"] == {
        "A": [0.75, 0.75, 1.0], "B": [0.5, 0.75, 0.75]}
    assert ov.shifted_geometric_mean(np.array([1, 10, 100]), np.int64(10)) == pytest.approx(18.924895, abs=5e-7)
    assert ov.paired_instance_test(np.array(PAIRED_D), np.zeros(10))["wilcoxon_p"] == 7 / 1024
    assert ov.mak_morton_wood_interval(np.arange(1.0, 6.0))["point"] == 3.0
    assert ov.selection_inflation(np.int64(10)) == pytest.approx(1.5388, abs=5e-5)
    assert ov.knapsack_min_cost(np.array([-10, -7, -4, 3]), np.array([5, 4, 3, 1]), np.int64(7))["x"] == [0, 1, 1, 0]
    assert ov.certificate_profile(np.float64(-100.0), np.float64(95.0), baseline_score=np.int64(-110))["gap"] == {"abs": 5.0, "rel": 0.05}
    json.dumps([as_arrays, ov.knapsack_min_cost(np.array([-10, -7]), np.array([5, 4]), np.int64(7))])  # no numpy scalars leak out


def test_functions_accept_json_keyword_arguments():
    """The `swarm stats` calculator calls every public function with a JSON object of keyword arguments."""
    call = json.loads('{"c": [-1, -2], "A": [[1, 1], [1, 3]], "b": [4, 6], "lam": ["0", "2/3"], "lower": [0, 0], "upper": [3, 3]}')
    assert ov.dual_bound_lp(**call)["exact"] == "-5"
    call = json.loads('{"x": [0.5, 0.9999999], "families": [{"name": "cap", "A": [[1, 1]], "sense": "<=", "b": [1.4]}],'
                      ' "integer_idx": [1], "lower": 0, "upper": [1, null]}')
    rec = ov.round_then_check(**call)
    assert rec["feasible"] is False and rec["x_rounded"] == [0.5, 1.0] and _family(rec, "cap")["max_abs"] == pytest.approx(0.1)
    call = json.loads('{"rows": [[[1, 1], "<=", 1], [[1, 1], ">=", 3]], "y": [-1, 1], "lower": [0, 0], "upper": [10, 10]}')
    assert ov.farkas_infeasibility_check(**call)["certified"] is True
    call = json.loads('{"times": {"A": [1, 2, 4, 10], "B": [2, 2, 1, null]}, "taus": [1, 2, 4]}')
    assert ov.performance_profile(**call)["profiles"]["B"] == [0.5, 0.75, 0.75]
    call = json.loads('{"trace": [[2, 12], [5, 10]], "best": 10, "horizon": 10}')
    assert ov.primal_integral(**call)["primal_integral"] == pytest.approx(2.5)
    call = json.loads('{"costs": [-10, -7, -4, 3], "weights": [5, 4, 3, 1], "capacity": 7}')
    assert ov.knapsack_min_cost(**call)["cost"] == -11
    stats_cli = pytest.importorskip("swarmlab.stats_cli")
    if hasattr(stats_cli, "registry"):
        reg = stats_cli.registry()
        for name in ov.__all__:
            if callable(getattr(ov, name)):
                assert reg[f"opt_verify.{name}"] is getattr(ov, name)
