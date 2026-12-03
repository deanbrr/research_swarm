"""Tests of the nonlinear-forecast example: data generator, frozen evaluator, shipped test candidates.

The evaluator's own functions are called in this process on small candidates written here.  The
shipped candidate files are scored once per session through the evaluator's worker process (the
``scored`` and ``forecasts`` fixtures of ``conftest.py``).  The command line, the studies and the kit
are exercised in ``test_nonlinear_forecast_kit.py`` and ``test_nonlinear_forecast_e2e.py``.

Where an expected value is a number, it does not come from the code under test:

* ``naive_scale`` and the scaled error: a series of seven numbers worked by hand (10, 12, 11, 13, 14,
  13, 15: mean absolute change 1.5 over one week, 1.2 over two, 2.25 over three, 3.0 over four), and
  a re-computation with plain loops.
* the last-value forecast's and the baseline's dev scores: recomputed from ``train.npz`` with plain
  loops and a least-squares fit written here.
* the planted structure: the generator's equation written out again here, and least-squares fits
  written here, compared with the generator's truth.
* the oracle: direct simulation of the generator's law, written out again here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import types  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
HELD_OUT = ["selection", "confirm_1", "confirm_2", "confirm_3", "vault"]
HEAD = "import numpy as np\n"
LAST = "    return np.repeat(history['series'][:, -1:], 4, axis=1)\n"
LAST_VALUE = HEAD + "def predict(history):\n" + LAST


def write_candidate(folder: Path, source: str, name: str = "cand.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


def in_process(ev, path, split: str, public=PUBLIC, sealed=SEALED) -> dict:
    """Score a candidate file without starting the worker process."""
    return ev.evaluate(path, split, public, sealed, isolate=False)


def same_numbers(a, b, tolerance: float = 1e-12) -> bool:
    """Two evaluator results with the same structure and the same numbers.

    The worker process computes with one linear-algebra thread; this process may have more, and a
    least-squares solve can then differ in its last bits.  Everything that is not a float must be equal.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_numbers(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_numbers(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tolerance
    return type(a) is type(b) and a == b


# ============================================================================ layout and data


def test_layout_blocks_are_ordered_and_separated_by_a_horizon(prepare):
    lay = prepare.layout()
    assert (lay["n_public"], lay["n_weeks"], lay["horizon"], lay["step"], lay["gap"]) == (624, 2204, 4, 4, 4)
    previous_last, seen = lay["n_public"] - 1, set()
    for name in HELD_OUT:
        spec = lay["splits"][name]
        assert spec["first_target"] - previous_last - 1 == prepare.GAP >= prepare.HORIZON
        origins = prepare.origins_of(spec)
        assert origins.size == spec["n_origins"] == 78
        assert origins[0] == spec["first_target"] - 1 and np.all(np.diff(origins) == prepare.STEP)
        targets = (origins[:, None] + 1 + np.arange(prepare.HORIZON)[None, :]).ravel().tolist()
        assert targets == list(range(spec["first_target"], spec["last_target"] + 1))  # every week of the block is scored exactly once
        assert not seen & set(targets)
        seen |= set(targets)
        previous_last = spec["last_target"]
    assert previous_last == lay["n_weeks"] - 1
    dev = lay["splits"]["train"]
    assert (dev["first_target"], dev["last_target"], dev["n_origins"]) == (312, 623, 78)
    assert prepare.origins_of(dev).tolist() == list(range(311, 620, 4))
    placebo, selection = lay["splits"]["placebo"], lay["splits"]["selection"]
    assert (placebo["first_target"], placebo["last_target"]) == (selection["first_target"], selection["last_target"])
    assert [lay["splits"][n]["role"] for n in ["train"] + HELD_OUT + ["placebo"]] == [
        "dev", "selection", "confirm", "confirm", "confirm", "vault", "placebo"]
    assert prepare.BREAK_WEEK == lay["n_public"]  # the relation of group D ends exactly where the public period ends
    assert prepare.STEP == prepare.HORIZON  # which is why two origins never share a target week


def test_committed_data_is_exactly_what_the_generator_writes(prepare):
    assert prepare.check(PROBLEM / "data") == []
    manifest = json.loads((PROBLEM / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest["files"]) == ["public/train.npz", "sealed/future.npz", "sealed/placebo.npz", "sealed/splits.json"]
    for rel, entry in manifest["files"].items():
        blob = (PROBLEM / "data" / rel).read_bytes()
        assert len(blob) == entry["bytes"]
        assert hashlib.sha256(blob).hexdigest() == entry["sha256"]
    package = sum(p.stat().st_size for p in EXAMPLE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    assert package < 3_000_000  # the whole example, data included
    text = json.dumps(manifest)
    for word in ("first_target", "last_target", "seed", "threshold", "break", "garch", "drawn", "phi"):
        assert word not in text  # the manifest is copied into every run: no truth, no split boundaries
    assert {name: spec["n_origins"] for name, spec in manifest["splits"].items()} == {
        name: 78 for name in ["train"] + HELD_OUT + ["placebo"]}


def test_check_reports_a_changed_file(prepare, tmp_path, capsys):
    prepare.build(tmp_path)
    assert prepare.check(tmp_path) == []
    (tmp_path / "sealed" / "splits.json").write_text("{}", encoding="utf-8")
    (tmp_path / "public" / "train.npz").unlink()
    assert prepare.check(tmp_path) == ["missing: public/train.npz", "differs: sealed/splits.json"]
    assert prepare.main(["--out", str(tmp_path), "--check"]) == 1
    assert json.loads(capsys.readouterr().out) == {"identical": False, "problems": ["missing: public/train.npz", "differs: sealed/splits.json"]}
    assert prepare.main(["--out", str(tmp_path)]) == 0  # writing again repairs both
    assert sorted(json.loads(capsys.readouterr().out)["written"]) == [
        "manifest.json", "public/train.npz", "sealed/future.npz", "sealed/placebo.npz", "sealed/splits.json"]
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    assert prepare.check(tmp_path) == ["differs: manifest.json"]  # and the manifest is part of what is compared


def test_npz_writer_is_deterministic_and_readable(prepare):
    arrays = {"b": np.arange(6, dtype=np.int32).reshape(2, 3), "a": np.linspace(0.0, 1.0, 5)}
    one = prepare.npz_bytes(arrays)
    two = prepare.npz_bytes(dict(reversed(list(arrays.items()))))
    assert one == two
    with np.load(io.BytesIO(one), allow_pickle=False) as z:
        assert sorted(z.files) == ["a", "b"]
        assert z["b"].dtype == np.int32
        np.testing.assert_array_equal(z["b"], arrays["b"])
        np.testing.assert_array_equal(z["a"], arrays["a"])


def test_generator_is_deterministic_and_depends_on_the_seed(prepare, world):
    again = prepare.generate(prepare.SEED)
    for key in ("series", "drivers", "week"):
        assert np.array_equal(world[key], again[key]), key
    assert np.array_equal(world["truth"]["variance"], again["truth"]["variance"])
    assert world["truth"]["drawn"] == again["truth"]["drawn"] and world["truth"]["row"] == again["truth"]["row"]
    other = prepare.generate(prepare.SEED + 1)
    assert not np.array_equal(world["series"], other["series"]) and not np.array_equal(world["drivers"], other["drivers"])
    assert world["truth"]["drawn"] != other["truth"]["drawn"]


def test_public_and_sealed_files_meet_at_the_end_of_the_public_period(world):
    with np.load(PUBLIC / "train.npz") as train, np.load(SEALED / "future.npz") as later:
        assert sorted(train.files) == sorted(later.files) == ["drivers", "series", "week"]
        assert (train["week"][0], train["week"][-1], later["week"][0], later["week"][-1]) == (0, 623, 624, 2203)
        assert train["series"].shape == (12, 624) and train["drivers"].shape == (3, 624)
        for key in ("series", "drivers"):
            assert np.array_equal(np.concatenate([train[key], later[key]], axis=1), world[key]), key
    doc = json.loads((SEALED / "splits.json").read_text(encoding="utf-8"))
    assert (doc["horizon"], doc["step"], doc["n_public"], doc["n_weeks"]) == (4, 4, 624, 2204)
    assert sorted(doc["splits"]) == sorted(HELD_OUT + ["placebo"])
    assert all(spec["first_target"] >= 624 + 4 for spec in doc["splits"].values())
    assert sorted(p.name for p in PUBLIC.iterdir()) == ["train.npz"]
    assert sorted(p.name for p in SEALED.iterdir()) == ["future.npz", "placebo.npz", "splits.json"]


def test_every_world_is_drawn_from_the_stated_ranges(prepare, world):
    table = prepare.RANGES
    assert len({(who, what) for who, what, _, _ in table}) == len(table)
    assert {who for who, _, _, _ in table} == set(prepare.ROLES) | {"drivers"}
    for w in [world] + [prepare.generate(seed, n_weeks=40) for seed in (7000, 7001, 7002)]:
        truth = w["truth"]
        for who, what, low, high in table:
            assert low <= truth["drawn"][f"{who}.{what}"] <= high, (who, what)
        assert sorted(truth["row"].values()) == list(range(12)) and sorted(truth["row"]) == sorted(prepare.ROLES)
        assert all(truth["role"][row] == role and truth["group"][row] == role[0] for role, row in truth["row"].items())
        assert np.all((truth["loc"] >= prepare.LOC_RANGE[0]) & (truth["loc"] <= prepare.LOC_RANGE[1]))
        assert np.all((truth["scl"] >= prepare.SCL_RANGE[0]) & (truth["scl"] <= prepare.SCL_RANGE[1]))
    rows = [prepare.generate(seed, n_weeks=40)["truth"]["row"] for seed in (7000, 7001, 7002)]
    assert rows[0] != rows[1] != rows[2]  # which row is which series changes from world to world


def test_world_has_the_advertised_structure(prepare, world):
    truth, y, x = world["truth"], world["series"], world["drivers"]
    group = truth["group"]
    assert y.shape == (12, 2204) and x.shape == (3, 2204) and world["week"].tolist() == list(range(2204))
    assert np.array_equal(np.round(y, 4), y) and np.array_equal(np.round(x, 4), x)  # stored with four decimals
    assert [int((group == g).sum()) for g in "ABCD"] == [4, 4, 2, 2]
    has_threshold = np.isfinite(truth["thr"])
    assert np.array_equal(has_threshold, np.isin(group, ["A", "D"]))
    pre, post = truth["pre"], truth["post"]
    for s in range(12):
        same_regimes = all(np.array_equal(pre[k][0, s], pre[k][1, s]) for k in ("a", "p1", "p2", "b"))
        unchanged = all(np.array_equal(pre[k][:, s], post[k][:, s]) for k in ("a", "p1", "p2", "b"))
        assert same_regimes == (group[s] in "BC")  # one set of coefficients: linear
        assert unchanged == (group[s] != "D")  # only group D changes in the break week
        if group[s] == "C":
            assert (pre["p1"][0, s], pre["p2"][0, s], pre["a"][0, s]) == (1.0, 0.0, 0.0) and not pre["b"][:, s].any()
            assert truth["is_garch"][s] and truth["df"][s] == prepare.SHOCK_DF_C
            assert truth["garch_alpha"][s] + truth["garch_beta"][s] < 1.0
        else:
            assert not truth["is_garch"][s] and truth["df"][s] == prepare.SHOCK_DF and np.all(truth["variance"][s] == 1.0)
        if group[s] == "D":  # after the break: the public low-regime coefficients in both regimes (D2 with a small stress effect)
            for k in ("a", "p1", "p2"):
                assert post[k][0, s] == post[k][1, s] == pre[k][0, s]
            assert np.array_equal(post["b"][0, s], post["b"][1, s]) and np.all(np.abs(post["b"][0, s]) <= 0.15)
            assert abs(pre["a"][1, s]) > 2.0  # and in the public period the high regime had a drift
    # the drivers: persistent, and stress jumps upwards on a few weeks a year
    for k, phi in enumerate(truth["drivers"]["phi"]):
        assert abs(np.corrcoef(x[k, 1:], x[k, :-1])[0, 1] - phi) < 0.04
    jumps = truth["jump"] > 0
    assert 0.025 < jumps.mean() < 0.05 and np.all(truth["jump"][jumps] >= 1.5) and np.all(truth["jump"][jumps] <= 3.0)
    change = np.diff(x, axis=1)
    assert change[0, jumps[1:]].mean() > 1.5 and change[1, jumps[1:]].mean() < -0.5 and abs(change[2, jumps[1:]].mean()) < 0.1


def test_the_stored_series_follow_the_planted_equation(prepare, world):
    """The generator's law written out again: z[t+1] = a_r + p1_r z[t] + p2_r z[t-1] + b_r . x[t] + sd[t+1] eps[t+1]."""
    truth, x = world["truth"], world["drivers"]
    z = (world["series"] - truth["loc"][:, None]) / truth["scl"][:, None]
    n_series, n_weeks = z.shape
    predicted = np.full((n_series, n_weeks), np.nan)
    for s in range(n_series):
        driver, level, sign = int(truth["thr_driver"][s]), truth["thr"][s], truth["thr_sign"][s]
        for t in range(1, n_weeks - 1):
            block = truth["post"] if t + 1 >= truth["break_week"] else truth["pre"]
            r = 1 if sign * (x[driver, t] - level) > 0 else 0  # the regime of week t, known in week t
            predicted[s, t + 1] = block["a"][r, s] + block["p1"][r, s] * z[s, t] + block["p2"][r, s] * z[s, t - 1] + block["b"][r, s] @ x[:, t]
    by_function = np.stack([prepare.conditional_mean(truth, z[:, t], z[:, t - 1], x[:, t], post=t + 1 >= truth["break_week"])
                            for t in range(1, n_weeks - 1)], axis=1)
    np.testing.assert_allclose(by_function, predicted[:, 2:], rtol=0, atol=1e-12)
    shock = (z - predicted)[:, 2:] / np.sqrt(truth["variance"][:, 2:])  # what is left should be the unit-variance shocks
    assert np.all(np.abs(shock.mean(axis=1)) < 0.08)
    assert np.all(np.abs(shock.std(axis=1) - 1.0) < 0.12)
    kurtosis = ((shock - shock.mean(axis=1, keepdims=True)) ** 4).mean(axis=1) / shock.var(axis=1) ** 2
    assert np.all(kurtosis > 3.8)  # heavier tails than a normal distribution (3.0), in every series
    squares = shock**2
    for s in range(n_series):  # and no volatility clustering is left once the GARCH variance is divided out
        assert abs(np.corrcoef(squares[s, 1:], squares[s, :-1])[0, 1]) < 0.06
    # group C: the stored variance follows the GARCH(1,1) recursion of the shocks, and it clusters
    for s in np.flatnonzero(truth["is_garch"]):
        step = np.diff(z[s])  # a random walk: the shock of week t is the change into week t
        variance = truth["variance"][s]
        recursion = truth["garch_omega"][s] + truth["garch_alpha"][s] * step[:-1] ** 2 + truth["garch_beta"][s] * variance[1:-1]
        np.testing.assert_allclose(recursion, variance[2:], rtol=0, atol=2e-3)  # the series is stored with four decimals
        assert np.array_equal(truth["next_variance"][s, :-1], variance[1:])
        assert variance.max() > 5.0 * np.median(variance)
        assert 0.99 < np.polyfit(world["series"][s, :-1], world["series"][s, 1:], 1)[0] < 1.01  # nothing pulls it back


def _threshold_gain(v, x, driver=None, cut=None):
    """1 - SSE(two-regime regression) / SSE(linear regression) of v[w+1] on 1, v[w], v[w-1], x[:, w].

    With ``driver`` and ``cut``: the two regimes are x[driver, w] > cut and the rest.  Without: the best
    of three drivers and fifteen quantiles of each, returned with the pair that was best.
    """
    design = np.column_stack([np.ones(v.size - 2), v[1:-1], v[:-2], x[:, 1:-1].T])
    target = v[2:]

    def sse(rows):
        coef = np.linalg.lstsq(design[rows], target[rows], rcond=None)[0]
        resid = target[rows] - design[rows] @ coef
        return float(resid @ resid)

    linear = sse(np.ones(target.size, dtype=bool))
    if driver is not None:
        high = x[driver, 1:-1] > cut
        return 1.0 - (sse(high) + sse(~high)) / linear
    best = (np.inf, None, None)
    for d in range(x.shape[0]):
        for q in np.arange(0.15, 0.851, 0.05):
            c = float(np.quantile(x[d, 1:-1], q))
            high = x[d, 1:-1] > c
            best = min(best, (sse(high) + sse(~high), d, c))
    return 1.0 - best[0] / linear, best[1], best[2]


def test_planted_nonlinearity_is_in_the_data_where_the_answer_key_says(prepare, world):
    """Least squares written here, per series: a two-regime regression against a linear one.

    Group A: the true threshold explains much more than a line, in the public period and after it.
    Group D: in the public period only.  Groups B and C: even the best of 45 thresholds explains
    little more than a line.
    """
    truth, y, x = world["truth"], world["series"], world["drivers"]
    n = prepare.N_PUBLIC
    for s in range(12):
        g, driver, cut = truth["group"][s], int(truth["thr_driver"][s]), float(truth["thr"][s])
        public = (y[s, :n], x[:, :n])
        later = (y[s, n:], x[:, n:])
        if g in "AD":
            assert _threshold_gain(*public, driver, cut) > 0.12, s
            found, found_driver, found_cut = _threshold_gain(*public)
            assert found > 0.12 and found_driver == driver and abs(found_cut - cut) < 0.25, s  # a search finds it
            if g == "A":
                assert _threshold_gain(*later, driver, cut) > 0.12, s
            else:
                assert _threshold_gain(*later, driver, cut) < 0.02 and _threshold_gain(*later)[0] < 0.03, s
        else:
            assert _threshold_gain(*public)[0] < 0.07 and _threshold_gain(*later)[0] < 0.04, s


# ==================================================================================== placebo


def test_placebo_targets_are_a_permutation_without_time_structure(prepare, prove, ev, world):
    shuffled = prepare.placebo_targets(world, prepare.PLACEBO_SEED)
    weeks = prepare.layout()["splits"]["placebo"]["last_target"] + 1  # weeks 0 .. 939, up to the end of the selection split
    y = world["series"][:, :weeks]
    assert shuffled.shape == y.shape == (12, 940) and not np.array_equal(shuffled, y)
    for s in range(y.shape[0]):
        assert np.array_equal(np.sort(shuffled[s]), np.sort(y[s]))
    assert np.array_equal(shuffled, prepare.placebo_targets(world, prepare.PLACEBO_SEED))
    assert not np.array_equal(shuffled, prepare.placebo_targets(world, prepare.PLACEBO_SEED + 1))
    rs = np.random.RandomState(prepare.PLACEBO_SEED)  # the documented order of draws: one permutation of the weeks per series, in series order
    assert np.array_equal(shuffled, np.stack([y[s, rs.permutation(weeks)] for s in range(12)]))
    with np.load(SEALED / "placebo.npz") as z:
        assert z.files == ["series"] and np.array_equal(z["series"], shuffled)

    def lag_one(v):
        c = v - v.mean(axis=1, keepdims=True)
        return (c[:, 1:] * c[:, :-1]).sum(axis=1) / (c * c).sum(axis=1)

    # the lag-1 autocorrelation of one shuffled series has standard error 1/sqrt(940) = 0.033; the bound is four of them
    assert lag_one(y).min() > 0.7 and np.abs(lag_one(shuffled)).max() < 0.13
    # the split replays the selection weeks: shuffled series, the drivers where they were, the real public period for fit
    bundle, real = ev.load_split(PUBLIC, SEALED, "placebo"), ev.load_split(PUBLIC, SEALED, "selection")
    assert np.array_equal(bundle["origins"], real["origins"]) and np.array_equal(bundle["scale"], real["scale"])
    assert np.array_equal(bundle["data"]["drivers"], real["data"]["drivers"])
    assert np.array_equal(bundle["data"]["series"], shuffled[:, : real["data"]["series"].shape[1]])
    assert np.array_equal(bundle["train"]["series"], y[:, :624])
    stress_now = bundle["data"]["drivers"][0, :-1]
    for s in np.flatnonzero(world["truth"]["group"] == "A"):  # what stress said about next week's change is gone
        assert abs(np.corrcoef(stress_now, np.diff(real["data"]["series"][s]))[0, 1]) > 0.1 or world["truth"]["thr_driver"][s] != 0
        assert abs(np.corrcoef(stress_now, np.diff(bundle["data"]["series"][s]))[0, 1]) < 0.09


def test_placebo_data_hold_no_value_of_a_later_week(prepare, prove, ev, world, tmp_path):
    """The host scores every selection result on the placebo split, and a candidate is handed its history
    there: no value of a week after the selection split (the gap, the confirmation slices, the vault) may be in it."""
    last = prepare.layout()["splits"]["placebo"]["last_target"]
    assert last == prepare.layout()["splits"][prepare.PLACEBO_MIRRORS]["last_target"] == 939
    altered = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in world.items()}
    altered["series"][:, last + 1 :] = 1e7 + np.arange(altered["series"].shape[1] - last - 1)  # values no earlier week has
    altered["drivers"][:, last + 1 :] = -1e7
    got, again = prepare.placebo_targets(world), prepare.placebo_targets(altered)
    assert got.shape == again.shape == (12, last + 1) and np.array_equal(got, again) and again.max() < 1e7
    in_memory = [prove.world_bundle(w, "placebo")["data"] for w in (world, altered)]
    for key in in_memory[0]:
        assert np.array_equal(in_memory[0][key], in_memory[1][key]), key
    from_files = ev.load_split(PUBLIC, SEALED, "placebo")["data"]
    with np.load(SEALED / "placebo.npz") as z:
        assert z.files == ["series"] and z["series"].shape == (12, last + 1)
        assert np.array_equal(from_files["series"], z["series"]) and from_files["week"].tolist() == list(range(last + 1))
    # a target file that covers more or fewer weeks than the split is refused, not cut down
    prepare.build(tmp_path)
    for weeks in (world["series"].shape[1], last):
        (tmp_path / "sealed" / "placebo.npz").write_bytes(prepare.npz_bytes({"series": world["series"][:, :weeks]}))
        with pytest.raises(ev.EvaluationError, match="do not cover exactly"):
            ev.load_split(tmp_path / "public", tmp_path / "sealed", "placebo")


# ===================================================================================== oracle


def _simulate_directly(world, origin: int, n: int, rng) -> np.ndarray:
    """n paths of weeks origin+1 .. origin+4 from the stored state, with the generator's law written out again."""
    tr = world["truth"]
    d = tr["drivers"]
    loc, scl = tr["loc"], tr["scl"]
    z = np.repeat(((world["series"][:, origin] - loc) / scl)[None, :], n, axis=0)
    z_prev = np.repeat(((world["series"][:, origin - 1] - loc) / scl)[None, :], n, axis=0)
    x = np.repeat(world["drivers"][:, origin][None, :], n, axis=0)
    variance = np.repeat(tr["next_variance"][:, origin][None, :], n, axis=0)
    out = np.empty((n, 12, 4))
    for j in range(4):
        block = tr["post"] if origin + 1 + j >= tr["break_week"] else tr["pre"]
        eps = rng.standard_t(tr["df"], size=(n, 12)) * np.sqrt((tr["df"] - 2.0) / tr["df"])
        new = np.empty((n, 12))
        for s in range(12):
            r = (tr["thr_sign"][s] * (x[:, int(tr["thr_driver"][s])] - tr["thr"][s]) > 0).astype(int)
            mean = block["a"][r, s] + block["p1"][r, s] * z[:, s] + block["p2"][r, s] * z_prev[:, s] + (block["b"][r, s] * x).sum(axis=1)
            shock = np.sqrt(variance[:, s]) * eps[:, s]
            new[:, s] = mean + shock
            if tr["is_garch"][s]:
                variance[:, s] = tr["garch_omega"][s] + tr["garch_alpha"][s] * shock**2 + tr["garch_beta"][s] * variance[:, s]
        g = rng.standard_normal((n, 3))
        jump = np.where(rng.random(n) < d["jump_prob"], rng.uniform(d["jump_low"], d["jump_high"], n), 0.0)
        stress = d["phi"][0] * x[:, 0] + d["sd"][0] * g[:, 0] + jump
        liquidity = d["phi"][1] * x[:, 1] + d["sd"][1] * (-0.3 * g[:, 0] + np.sqrt(1.0 - 0.09) * g[:, 1]) - d["liquidity_drop"] * jump
        policy = d["phi"][2] * x[:, 2] + d["sd"][2] * g[:, 2]
        z_prev, z, x = z, new, np.column_stack([stress, liquidity, policy])
        out[:, :, j] = loc + scl * new
    return out


def test_oracle_median_matches_a_direct_simulation_of_the_generator(prepare, world):
    """Known answer by simulation, at an origin before the break, one whose targets straddle it and one after it."""
    n_paths, n_draws = 2000, 6000
    # both medians are sample medians: 4 standard errors of the difference of two proportions near 1/2
    tolerance = 4.0 * np.sqrt(0.25 / n_paths + 0.25 / n_draws)
    rng = np.random.default_rng(11)
    for origin in (400, 622, 900):
        oracle = np.median(prepare.simulate_forward(world, origin, n_paths), axis=0)
        draws = _simulate_directly(world, origin, n_draws, rng)
        below = (draws < oracle[None]).mean(axis=0)
        assert np.all(np.abs(below - 0.5) < tolerance), (origin, np.abs(below - 0.5).max())
    assert prepare.BREAK_WEEK - 1 > 622 >= prepare.BREAK_WEEK - 4  # the middle origin does straddle the break


def test_simulate_forward_is_antithetic_reproducible_and_bounded(prepare, world):
    paths = prepare.simulate_forward(world, 700, 500, seed=3)
    assert paths.shape == (500, 12, 4) and np.array_equal(paths, prepare.simulate_forward(world, 700, 500, seed=3))
    assert not np.array_equal(paths, prepare.simulate_forward(world, 700, 500, seed=4))
    assert prepare.simulate_forward(world, 700, 7).shape[0] == 8  # pairs: an odd number is rounded up
    walks = np.flatnonzero(world["truth"]["group"] == "C")
    last = world["series"][walks, 700]
    # the two paths of a pair share the drivers and have series shocks of opposite sign, so a random walk's median is the last value
    assert np.abs(paths[:250, walks] + paths[250:, walks] - 2.0 * last[None, :, None]).max() < 1e-9
    assert np.abs(np.median(paths[:, walks], axis=0) - last[:, None]).max() < 1e-9
    others = np.flatnonzero(world["truth"]["group"] != "C")
    assert np.abs(paths[:250, others] + paths[250:, others] - 2.0 * world["series"][others, 700][None, :, None]).max() > 0.1
    for origin in (0, world["series"].shape[1] - 4):
        with pytest.raises(ValueError):
            prepare.simulate_forward(world, origin)


def test_oracle_bounds_the_test_candidates(prove, world, scored):
    bench = prove.benchmark_results(world, ("selection",))
    oracle, last_value = bench["oracle"]["selection"], bench["last_value"]["selection"]
    assert oracle["score"] > scored("good", "selection")["score"] > scored("linear_ar2x", "selection")["score"] > last_value["score"]
    # nothing beats the last value on the random walks: the oracle's forecast for them IS the last value
    assert oracle["by_group"]["C"] == pytest.approx(last_value["by_group"]["C"], abs=1e-9)


# ======================================================================== evaluator: scoring


def test_naive_scale_known_answers(ev):
    # by hand: |12-10|+|11-12|+|13-11|+|14-13|+|13-14|+|15-13| = 9 over 6; two weeks apart 1+1+3+0+1 = 6 over 5;
    # three apart 3+2+2+2 = 9 over 4; four apart 4+1+4 = 9 over 3
    scale = ev.naive_scale(np.array([[10, 12, 11, 13, 14, 13, 15.0]]))
    assert scale.shape == (1, 4) and scale[0].tolist() == pytest.approx([1.5, 1.2, 2.25, 3.0])
    rng = np.random.default_rng(3)
    y = rng.normal(0.0, 2.0, size=(4, 60)).cumsum(axis=1)
    brute = [[sum(abs(y[s, w + h] - y[s, w]) for w in range(60 - h)) / (60 - h) for h in (1, 2, 3, 4)] for s in range(4)]
    np.testing.assert_allclose(ev.naive_scale(y), brute, rtol=1e-12)
    assert ev.naive_scale(y, horizon=2).shape == (4, 2)


def test_naive_scale_refuses_series_without_a_scale(ev):
    with pytest.raises(ev.EvaluationError):
        ev.naive_scale(np.ones((2, 30)))  # constant: scale 0
    with pytest.raises(ev.EvaluationError):
        ev.naive_scale(np.arange(8.0).reshape(2, 4))  # not longer than the horizon
    with pytest.raises(ev.EvaluationError):
        ev.naive_scale(np.arange(10.0))  # not [n_series, n_weeks]
    with pytest.raises(ev.EvaluationError):
        ev.naive_scale(np.array([[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0]]))  # no change two weeks apart


def test_score_forecasts_known_answers(ev):
    # one origin, one series, scale 1.5, 1.2, 2.25, 3.0: errors 1.5, 0, 2.25, 6 -> scaled 1, 0, 1, 2 -> mean 1
    scale = np.array([[1.5, 1.2, 2.25, 3.0]])
    out = ev.score_forecasts(np.array([[[14.5, 15.0, 17.25, 8.0]]]), np.array([[[16.0, 15.0, 15.0, 14.0]]]), scale)
    assert out["score"] == pytest.approx(-1.0) and out["metrics"]["mase"] == pytest.approx(1.0)
    assert [out["metrics"][f"mase_h{h}"] for h in (1, 2, 3, 4)] == pytest.approx([1.0, 0.0, 1.0, 2.0])
    assert (out["metrics"]["coverage"], out["metrics"]["bad_forecast_share"]) == (1.0, 0.0)
    # the last value scores exactly -1 on the data its scale was computed from, when every week is an origin
    y = np.array([[10, 12, 11, 13, 14, 13, 15.0]])
    scale = ev.naive_scale(y, horizon=2)
    actual = np.stack([[[y[0, w + 1], y[0, w + 2]]] for w in range(5)])
    forecast = np.stack([[[y[0, w], y[0, w]]] for w in range(5)])
    out = ev.score_forecasts(forecast, actual, scale)
    assert out["metrics"]["mase_h2"] == pytest.approx(1.0)
    assert out["metrics"]["mase_h1"] == pytest.approx((2 + 1 + 2 + 1 + 1) / 5 / 1.5)  # five of the six one-week changes


def test_score_forecasts_matches_a_brute_force_recomputation(ev):
    rng = np.random.default_rng(5)
    n_origins, n_series, horizon = 9, 6, 4
    actual = rng.normal(0.0, 5.0, size=(n_origins, n_series, horizon))
    forecast = actual + rng.normal(0, 2, size=actual.shape)
    scale = rng.uniform(0.5, 9.0, (n_series, horizon))
    forecast[0, 1, :] = np.nan  # a skipped series
    forecast[2, 3, 1] = np.inf
    forecast[5, 0, 0] = -np.inf
    forecast[7, 2, 3] = 2e6  # beyond the cap
    forecast[8, 4, 2] = -7.5  # negative values are ordinary forecasts here
    out = ev.score_forecasts(forecast, actual, scale)

    def usable(v):
        return np.isfinite(v) and abs(v) <= 1e6

    units, n_bad, covered = [], 0, 0
    per_h = [[] for _ in range(horizon)]
    for i in range(n_origins):
        errors = []
        for s in range(n_series):
            row_ok = True
            for h in range(horizon):
                if usable(forecast[i, s, h]):
                    q = abs(actual[i, s, h] - forecast[i, s, h]) / scale[s, h]
                    errors.append(q)
                    per_h[h].append(q)
                else:
                    n_bad += 1
                    row_ok = False
            covered += row_ok
        units.append(-sum(errors) / len(errors))
    np.testing.assert_allclose(out["unit_scores"], units, rtol=1e-12)
    assert out["score"] == pytest.approx(sum(units) / len(units), rel=1e-12)
    assert out["metrics"]["coverage"] == pytest.approx(covered / (n_origins * n_series)) == pytest.approx(50 / 54)
    assert out["metrics"]["bad_forecast_share"] == pytest.approx(n_bad / forecast.size) == pytest.approx(7 / 216)
    for h in range(horizon):
        assert out["metrics"][f"mase_h{h + 1}"] == pytest.approx(sum(per_h[h]) / len(per_h[h]), rel=1e-12)
    assert (out["metrics"]["n_origins"], out["metrics"]["n_series"]) == (n_origins, n_series)


def test_score_forecasts_failure_conditions(ev):
    actual = np.ones((2, 3, 4))
    forecast = np.ones((2, 3, 4))
    forecast[1] = np.nan
    with pytest.raises(ev.EvaluationError, match="no usable forecast"):
        ev.score_forecasts(forecast, actual, np.ones((3, 4)))
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_forecasts(np.ones((2, 3, 4)), np.ones((2, 3, 3)), np.ones((3, 4)))
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_forecasts(np.ones((2, 3, 4)), np.ones((2, 3, 4)), np.ones(3))  # one scale per series is not enough
    one_horizon_missing = np.ones((2, 3, 4))
    one_horizon_missing[:, :, 3] = np.nan
    out = ev.score_forecasts(one_horizon_missing, actual, np.ones((3, 4)))
    assert out["metrics"]["mase_h4"] is None and out["metrics"]["coverage"] == 0.0
    assert np.array_equal(ev.usable_cells(np.array([0.0, -0.0, 1e6, -1e6, 1.0000001e6, -1.0000001e6, np.nan, np.inf, -np.inf])),
                          [True, True, True, True, False, False, False, False, False])


# =================================================================== evaluator: point in time


def test_views_hand_out_private_point_in_time_copies(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    data, origin = bundle["data"], int(bundle["origins"][5])
    history = ev.history_view(data, origin)
    assert sorted(history) == ["drivers", "series", "week"]
    assert history["week"][-1] == origin and history["week"][0] == 0
    assert history["series"].shape == (12, origin + 1) and history["drivers"].shape == (3, origin + 1)
    assert (history["series"].dtype, history["drivers"].dtype, history["week"].dtype) == (np.float64, np.float64, np.int64)
    for key in ("series", "drivers"):
        assert np.array_equal(history[key], data[key][:, : origin + 1])
    for view in (history, ev.train_view(bundle)):
        for key, array in view.items():
            assert array.base is None and array.flags.owndata, key  # no parent array to climb to
    before = data["series"].copy()
    history["series"][:] = -1.0
    history["drivers"][:] = 9.0
    assert np.array_equal(data["series"], before) and data["drivers"].max() < 9.0
    assert data["series"].shape[1] == int(bundle["origins"][-1]) + 1 + ev.HORIZON  # nothing after the last target week is loaded
    assert sorted(ev.train_view(bundle)) == ["drivers", "series", "week"] and ev.train_view(bundle)["week"].tolist() == list(range(624))


def test_actuals_are_aligned_with_origins(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_2")
    actual = ev.actuals(bundle)
    assert actual.shape == (78, 12, 4)
    for i in (0, 17, 77):
        for h in (0, 2, 3):
            assert np.array_equal(actual[i, :, h], bundle["data"]["series"][:, bundle["origins"][i] + 1 + h])
    assert bundle["origins"][0] == 1259 and bundle["origins"][-1] == 1567 and np.all(np.diff(bundle["origins"]) == 4)


class Spy:
    """Records what the evaluator hands over; forecasts the last value."""

    def __init__(self):
        self.calls, self.fit_calls, self.log = [], 0, []

    def fit(self, train):
        self.log.append("fit")
        self.fit_calls += 1
        self.train = {key: value.copy() for key, value in train.items()}

    def predict(self, history):
        self.log.append("predict")
        self.calls.append({
            "origin": int(history["week"][-1]), "length": int(history["week"].size), "keys": sorted(history),
            "shapes": (history["series"].shape, history["drivers"].shape),
            "last_series": history["series"][:, -1].copy(), "last_drivers": history["drivers"][:, -1].copy(),
        })
        return np.repeat(history["series"][:, -1:], 4, axis=1)


@pytest.mark.parametrize("split", ["train", "selection", "vault", "placebo"])
def test_candidate_is_called_in_time_order_with_the_past_only(ev, world, split):
    bundle = ev.load_split(PUBLIC, SEALED, split)
    spy = Spy()
    result = ev.evaluate_candidate(spy, bundle)
    assert spy.fit_calls == 1 and spy.log[0] == "fit" and spy.log.count("predict") == bundle["origins"].size == 78
    assert sorted(spy.train) == ["drivers", "series", "week"]
    assert spy.train["week"].tolist() == list(range(624))  # fit always gets the public period, nothing later ...
    assert np.array_equal(spy.train["series"], world["series"][:, :624])  # ... and the real one, on the placebo split too
    assert [c["origin"] for c in spy.calls] == bundle["origins"].tolist()
    assert result["unit_ids"] == [f"w{t:04d}" for t in bundle["origins"]]
    for call in spy.calls:
        assert call["length"] == call["origin"] + 1 >= 312
        assert call["keys"] == ["drivers", "series", "week"]  # no second argument, nothing about later weeks
        assert call["shapes"] == ((12, call["length"]), (3, call["length"]))
        assert np.array_equal(call["last_series"], bundle["data"]["series"][:, call["origin"]])
        assert np.array_equal(call["last_drivers"], bundle["data"]["drivers"][:, call["origin"]])
    assert [b["length"] - a["length"] for a, b in zip(spy.calls, spy.calls[1:])] == [4] * 77
    assert (result["diagnostics"] == {}) == (split != "train")  # breakdowns only on the dev split


def test_changing_the_future_does_not_change_what_a_candidate_is_given(prove, ev, world):
    """Future-perturbation invariance: alter every series and driver after week t* and compare all inputs up to t*."""
    cut = 771
    altered = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in world.items()}
    altered["series"][:, cut + 1 :] += 1000.0
    altered["drivers"][:, cut + 1 :] -= 1000.0
    seen = []
    for w in (world, altered):
        bundle = prove.world_bundle(w, "selection")
        digests = {}

        def predict(history, digests=digests):
            crc = 0
            for key in sorted(history):
                crc = zlib.crc32(np.ascontiguousarray(history[key]).tobytes(), crc)
            digests[int(history["week"][-1])] = crc
            return np.repeat(history["series"][:, -1:], 4, axis=1)

        ev.evaluate_candidate(types.SimpleNamespace(predict=predict), bundle)
        seen.append(digests)
    origins = sorted(seen[0])
    assert origins[0] <= cut < origins[-1] and cut in origins
    assert all(seen[0][t] == seen[1][t] for t in origins if t <= cut)
    assert all(seen[0][t] != seen[1][t] for t in origins if t > cut)


def test_world_bundle_agrees_with_the_files(prove, ev, world):
    for split in ("train", "confirm_3", "placebo"):
        from_files, from_world = ev.load_split(PUBLIC, SEALED, split), prove.world_bundle(world, split)
        assert np.array_equal(from_files["origins"], from_world["origins"])
        assert np.array_equal(from_files["scale"], from_world["scale"]) and np.array_equal(from_files["cuts"], from_world["cuts"])
        assert from_files["held_out"] == from_world["held_out"] and from_files["split"] == from_world["split"]
        for group in ("data", "train"):
            assert sorted(from_files[group]) == sorted(from_world[group])
            for key in from_files[group]:
                assert np.array_equal(from_files[group][key], from_world[group][key]), (split, group, key)
                assert from_files[group][key].dtype == from_world[group][key].dtype, (split, group, key)


def test_last_value_dev_score_equals_a_recomputation_from_the_raw_file(ev, tmp_path):
    with np.load(PUBLIC / "train.npz") as z:
        y = z["series"].astype(float)
    scale = [[np.mean([abs(y[s, w + h] - y[s, w]) for w in range(624 - h)]) for h in (1, 2, 3, 4)] for s in range(12)]
    units = []
    for origin in range(311, 620, 4):
        errors = [abs(y[s, origin + h] - y[s, origin]) / scale[s][h - 1] for s in range(12) for h in (1, 2, 3, 4)]
        units.append(-sum(errors) / len(errors))
    result = in_process(ev, write_candidate(tmp_path, LAST_VALUE), "train")
    assert result["valid"] and len(result["unit_scores"]) == 78
    np.testing.assert_allclose(result["unit_scores"], units, rtol=1e-10)
    assert result["score"] == pytest.approx(np.mean(units), rel=1e-12)
    # "the last-value forecast scores about -1": the scale is its error over every public week, the dev origins are a subset
    assert -1.1 < result["score"] < -0.9
    assert all(0.88 < result["metrics"][f"mase_h{h}"] < 1.12 for h in (1, 2, 3, 4))
    diag = result["diagnostics"]
    assert len(diag["mase_by_series"]) == 12 and np.array(diag["mase_by_series_and_horizon"]).shape == (12, 4)
    assert np.array(diag["mase_by_driver_tercile"]).shape == (3, 3)
    assert np.mean(diag["mase_by_series"]) == pytest.approx(result["metrics"]["mase"], rel=1e-9)
    assert np.mean(diag["mase_by_series_and_horizon"], axis=1) == pytest.approx(diag["mase_by_series"], rel=1e-9)
    assert (diag["first_origin_week"], diag["last_origin_week"]) == (311, 619)
    # the breakdown by driver: the origins split by the public terciles of each driver, recomputed here
    with np.load(PUBLIC / "train.npz") as z:
        x = z["drivers"].astype(float)
    origins = np.arange(311, 620, 4)
    per_origin = -np.array(units)
    for k in range(3):
        low, high = np.quantile(x[k], [1 / 3, 2 / 3])
        tercile = (x[k, origins] >= low).astype(int) + (x[k, origins] >= high).astype(int)
        for level in range(3):
            assert diag["mase_by_driver_tercile"][k][level] == pytest.approx(per_origin[tercile == level].mean(), rel=1e-9)


def test_baseline_is_the_regression_problem_md_describes(scored):
    """A least-squares fit written here: series[w+1] on 1, series[w], series[w-1] and the three drivers of week w,
    on the whole history at each origin, iterated four weeks with the drivers held at their last values."""
    with np.load(PUBLIC / "train.npz") as z:
        y, x = z["series"].astype(float), z["drivers"].astype(float)
    scale = np.stack([np.abs(y[:, h:] - y[:, :-h]).mean(axis=1) for h in (1, 2, 3, 4)], axis=1)
    units = []
    for origin in range(311, 620, 4):
        errors = []
        for s in range(12):
            v, d = y[s, : origin + 1], x[:, : origin + 1]
            design = np.column_stack([np.ones(origin - 1), v[1:-1], v[:-2], d[:, 1:-1].T])
            c = np.linalg.solve(design.T @ design, design.T @ v[2:])  # the normal equations, on the uncentred series
            last, previous = v[-1], v[-2]
            for h in range(4):
                last, previous = c[0] + c[1] * last + c[2] * previous + c[3:] @ d[:, -1], last
                errors.append(abs(y[s, origin + 1 + h] - last) / scale[s, h])
        units.append(-np.mean(errors))
    result = scored("linear_ar2x", "train")
    assert result["valid"] and result["metrics"]["coverage"] == 1.0 and result["metrics"]["bad_forecast_share"] == 0.0
    np.testing.assert_allclose(result["unit_scores"], units, rtol=0, atol=1e-7)
    assert result["score"] == pytest.approx(np.mean(units), abs=1e-8)


# ====================================================================== evaluator: robustness

BAD_CANDIDATES = {
    "syntax error": ("def predict(history)\n" + LAST, "importing the candidate"),
    "import fails": ("import a_module_that_does_not_exist\n" + LAST_VALUE, "ModuleNotFoundError"),
    "no predict": (HEAD + "def forecast(history):\n" + LAST, "no predict"),
    "predict not callable": ("predict = 3\n", "no predict"),
    "fit not callable": ("fit = 3\n" + LAST_VALUE, "fit is not a function"),
    "fit raises": ("def fit(train):\n    raise RuntimeError('boom in fit')\n" + LAST_VALUE, "boom in fit"),
    "predict raises": ("def predict(history):\n    return history['no such key']\n", "KeyError"),
    "expects a second argument": (HEAD + "def predict(history, future):\n" + LAST, "TypeError"),
    "asks for later weeks": ("def predict(history):\n    t = history['week'][-1]\n    return history['series'][:, t + 1 : t + 5]\n", "shape [12, 4]"),
    "wrong shape": ("def predict(history):\n    return history['series'][:, -3:]\n", "shape [12, 4]"),
    "transposed": ("def predict(history):\n    return history['series'][:, -4:].T\n", "shape [12, 4]"),
    "one number": ("def predict(history):\n    return 1.0\n", "shape [12, 4]"),
    "returns None": ("def predict(history):\n    return None\n", "real numbers"),
    "returns text": ("def predict(history):\n    return [['a'] * 4] * 12\n", "real numbers"),
    "returns complex": ("def predict(history):\n    return history['series'][:, -4:] + 1j\n", "real numbers"),
    "ragged": ("def predict(history):\n    return [[1.0] * 4] * 11 + [[1.0] * 3]\n", "calling predict"),
    "system exit": ("def predict(history):\n    raise SystemExit(0)\n", "SystemExit"),
    "keyboard interrupt": ("def predict(history):\n    raise KeyboardInterrupt()\n", "KeyboardInterrupt"),
    "endless recursion": ("def predict(history):\n    return predict(history)\n", "RecursionError"),
    "unprintable exception": (
        "class Odd(Exception):\n    def __str__(self):\n        raise RuntimeError('no text')\n"
        "def predict(history):\n    raise Odd()\n", "Odd"),
    "nothing usable at one origin": (
        HEAD + "def predict(history):\n    out = np.repeat(history['series'][:, -1:], 4, axis=1)\n"
        "    if history['week'][-1] == 315:\n        out[:] = np.nan\n    return out\n", "1 origin(s) have no usable forecast"),
    "all NaN": (HEAD + "def predict(history):\n    return np.full((12, 4), np.nan)\n", "78 origin(s) have no usable forecast"),
    "all infinite": (HEAD + "def predict(history):\n    return np.full((12, 4), -np.inf)\n", "78 origin(s) have no usable forecast"),
    "all beyond the cap": (HEAD + "def predict(history):\n    return np.full((12, 4), 1e300)\n", "78 origin(s) have no usable forecast"),
}


@pytest.mark.parametrize("label", sorted(BAD_CANDIDATES))
def test_bad_candidates_are_invalid_not_fatal(ev, tmp_path, label, capfd):
    source, expected = BAD_CANDIDATES[label]
    result = in_process(ev, write_candidate(tmp_path, source), "train")
    capfd.readouterr()
    assert result["valid"] is False and set(result) == {"valid", "error"}
    assert expected in result["error"], result["error"]
    json.dumps(result, allow_nan=False)


def test_held_out_splits_reveal_nothing_a_candidate_controls(ev, tmp_path, capfd):
    source = (
        "class Carrier(Exception):\n    pass\n"
        "def predict(history):\n"
        "    print('SECRET-OUT', history['series'][0, -1])\n"
        "    if len(history['week']) % 8 == 0:\n"
        "        raise Carrier('SECRET-MSG %r' % history['series'][:, -1].tolist())\n"
        "    return [[0.0] * 4] * 12\n")
    path = write_candidate(tmp_path, source)
    for split in HELD_OUT + ["placebo"]:
        result = in_process(ev, path, split)
        out, err = capfd.readouterr()
        assert result == {"valid": False, "error": "the candidate failed during predict; " + ev.WITHHELD}, split
        assert "SECRET" not in out + err and "Carrier" not in out + err
    result = in_process(ev, path, "train")
    out, err = capfd.readouterr()
    assert "Carrier: SECRET-MSG" in result["error"] and "origin 1 of 78 (week 311)" in result["error"]
    assert "SECRET-OUT" in out and "Carrier" in err  # on the dev split prints and the traceback are there to debug with
    shape = write_candidate(tmp_path, HEAD + "def predict(history):\n    return np.zeros((int(abs(history['series'][0, -1]) * 10) % 90 + 13, 4))\n", "shape.py")
    assert in_process(ev, shape, "selection")["error"] == "the candidate failed during predict; " + ev.WITHHELD
    broken_fit = write_candidate(tmp_path, "def fit(train):\n    raise ValueError('x')\n" + LAST_VALUE, "fit.py")
    assert in_process(ev, broken_fit, "vault")["error"] == "the candidate failed during fit; " + ev.WITHHELD
    broken_import = write_candidate(tmp_path, "raise ValueError('x')\n", "imp.py")
    assert in_process(ev, broken_import, "vault")["error"] == "the candidate failed during import; " + ev.WITHHELD
    no_predict = write_candidate(tmp_path, "x = 1\n", "nop.py")
    assert in_process(ev, no_predict, "vault")["error"] == "the candidate failed during import; " + ev.WITHHELD
    # at how many origins a candidate returns nothing usable is its own choice, here made from a sealed week: the count is not reported
    counting = write_candidate(
        tmp_path, HEAD + "CALLS = [0]\ndef predict(history):\n    CALLS[0] += 1\n"
        "    out = np.repeat(history['series'][:, -1:], 4, axis=1)\n"
        "    if CALLS[0] <= int(abs(history['series'][3, 626]) * 10) % 60 + 5:\n        out[:] = np.nan\n    return out\n", "count.py")
    nothing_usable = write_candidate(tmp_path, HEAD + "def predict(history):\n    return np.full((12, 4), np.nan)\n", "nan.py")
    silent = {"valid": False, "error": "the candidate gave no usable forecast at one or more origins; " + ev.WITHHELD}
    for split in HELD_OUT + ["placebo"]:
        assert in_process(ev, counting, split) == silent and in_process(ev, nothing_usable, split) == silent, split
    assert in_process(ev, nothing_usable, "train") == {"valid": False, "error": "78 origin(s) have no usable forecast at all"}


def test_unusable_forecasts_are_excluded_and_reported(ev, contract, tmp_path):
    from swarmlab.contract import check_health

    source = (
        HEAD + "def predict(history):\n"
        "    out = np.repeat(history['series'][:, -1:], 4, axis=1)\n"
        "    out[0, :] = np.nan\n    out[1, 2] = np.inf\n    out[2, 0] = -1e7\n    out[3, 3] = -3.0\n"
        "    return out\n")
    result = in_process(ev, write_candidate(tmp_path, source), "train")
    plain = in_process(ev, write_candidate(tmp_path, LAST_VALUE, "plain.py"), "train")
    assert result["valid"] is True
    assert result["metrics"]["coverage"] == pytest.approx(9 / 12)  # a negative forecast is an ordinary one
    assert result["metrics"]["bad_forecast_share"] == pytest.approx(6 / 48)
    assert np.all(np.isfinite(result["unit_scores"])) and result["score"] != plain["score"]
    health = check_health(contract["health"], result["metrics"])
    assert health["ok"] is False and {v["metric"] for v in health["violations"]} == {"coverage", "bad_forecast_share"}
    assert check_health(contract["health"], plain["metrics"])["ok"] is True


def test_mutating_the_inputs_changes_nothing(ev, tmp_path):
    source = (
        "def fit(train):\n    train['series'][:] = 0.0\n    train['drivers'][:] = 0.0\n"
        "def predict(history):\n"
        "    out = history['series'][:, -1:].repeat(4, axis=1)\n"
        "    for key in history:\n        history[key][...] = 0\n"
        "    return out\n")
    result = in_process(ev, write_candidate(tmp_path, source), "selection")
    plain = in_process(ev, write_candidate(tmp_path, LAST_VALUE, "plain.py"), "selection")
    assert result["valid"] and result["unit_scores"] == plain["unit_scores"]


def test_tampering_with_evaluator_data_voids_the_in_process_result(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")

    def predict(history):
        bundle["data"]["series"][:, -1] = 0.0  # what code sharing the evaluator's process could do
        return np.repeat(history["series"][:, -1:], 4, axis=1)

    with pytest.raises(ev.EvaluationError, match="data changed"):
        ev.run_candidate(types.SimpleNamespace(predict=predict), bundle)


def test_evaluation_is_deterministic_and_the_worker_changes_nothing(ev, scored):
    baseline = PROBLEM / "baseline" / "candidate.py"
    once, twice = in_process(ev, baseline, "selection"), in_process(ev, baseline, "selection")
    assert json.dumps(once, sort_keys=True) == json.dumps(twice, sort_keys=True)
    assert same_numbers(once, scored("linear_ar2x", "selection"))
    assert not same_numbers(once, dict(once, score=once["score"] + 1e-9)) and not same_numbers(once, dict(once, unit_ids=once["unit_ids"][1:]))


@pytest.mark.slow
def test_known_good_candidate_gives_the_same_numbers_in_both_runners(ev, scored):
    again = in_process(ev, EXAMPLE / "candidates_for_testing" / "good.py", "selection")
    assert same_numbers(again, scored("good", "selection"))


def test_directory_candidates_and_unknown_splits(ev, tmp_path):
    folder = tmp_path / "pkg"
    write_candidate(folder, HEAD + "def last(history):\n" + LAST, "forecast_helper.py")
    write_candidate(folder, "from forecast_helper import last\ndef predict(history):\n    return last(history)\n", "candidate.py")
    assert in_process(ev, folder, "train")["valid"] is True
    for isolate in (False, True):  # these fail before any candidate code would run, so no process is started either way
        assert "candidate file not found" in ev.evaluate(tmp_path / "missing.py", "train", PUBLIC, SEALED, isolate=isolate)["error"]
        assert "candidate file not found" in ev.evaluate(tmp_path, "train", PUBLIC, SEALED, isolate=isolate)["error"]
        good = PROBLEM / "baseline" / "candidate.py"
        assert "unknown split" in ev.evaluate(good, "confirm_9", PUBLIC, SEALED, isolate=isolate)["error"]
        assert "needs the sealed data directory" in ev.evaluate(good, "selection", PUBLIC, None, isolate=isolate)["error"]
        assert "needs the sealed data directory" in ev.evaluate(good, "selection", PUBLIC, "", isolate=isolate)["error"]
        assert "missing" in ev.evaluate(good, "selection", PUBLIC, tmp_path, isolate=isolate)["error"]
        assert "missing" in ev.evaluate(good, "train", tmp_path, SEALED, isolate=isolate)["error"]
    assert in_process(ev, good, "train", sealed=None)["valid"] is True  # the dev split needs public data only


def test_load_split_rejects_inconsistent_sealed_data(ev, prepare, tmp_path):
    prepare.build(tmp_path)
    sealed = tmp_path / "sealed"
    original = (sealed / "splits.json").read_text(encoding="utf-8")
    doc = json.loads(original)
    doc["splits"]["selection"]["last_target"] = 5000
    doc["splits"]["confirm_1"]["first_target"] = 3
    doc["splits"]["placebo"]["targets"] = "../public/train.npz"
    (sealed / "splits.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ev.EvaluationError, match="impossible week range"):
        ev.load_split(tmp_path / "public", sealed, "selection")
    with pytest.raises(ev.EvaluationError, match="impossible week range"):
        ev.load_split(tmp_path / "public", sealed, "confirm_1")  # no history to forecast from
    with pytest.raises(ev.EvaluationError, match="outside the sealed directory"):
        ev.load_split(tmp_path / "public", sealed, "placebo")
    assert ev.load_split(tmp_path / "public", sealed, "vault")["origins"].size == 78
    for key, value in (("horizon", 5), ("step", 1)):  # a layout written for another horizon or origin spacing is refused
        (sealed / "splits.json").write_text(json.dumps(dict(json.loads(original), **{key: value})), encoding="utf-8")
        with pytest.raises(ev.EvaluationError, match="another horizon or origin spacing"):
            ev.load_split(tmp_path / "public", sealed, "vault")


def test_write_result_is_strict_json(ev, tmp_path):
    out = tmp_path / "deep" / "result.json"
    ev.write_result(out, {"valid": True, "score": -0.5})
    assert json.loads(out.read_text(encoding="utf-8")) == {"valid": True, "score": -0.5}
    ev.write_result(out, {"valid": True, "score": float("nan")})
    assert json.loads(out.read_text(encoding="utf-8"))["valid"] is False
    assert sorted(p.name for p in out.parent.iterdir()) == ["result.json"]


# ============================================================ evaluator: the process boundary


def test_protocol_round_trip_and_rejection_of_malformed_messages(ev):
    stream = io.BytesIO()
    arrays = {"a": np.arange(6.0).reshape(2, 3), "b": np.arange(4, dtype=np.int64), "empty": np.zeros((5, 0))}
    ev._send(stream, {"op": "x", "k": 1}, arrays)
    ev._send(stream, {"ok": True})
    stream.seek(0)
    header, got = ev._receive(stream)
    assert header["op"] == "x" and header["k"] == 1 and sorted(got) == ["a", "b", "empty"]
    for key in arrays:
        assert np.array_equal(got[key], arrays[key]) and got[key].dtype == arrays[key].dtype and got[key].shape == arrays[key].shape
        assert got[key].flags.owndata and got[key].flags.writeable
    header, got = ev._receive(stream)
    assert header["ok"] is True and got == {}
    assert ev._receive(stream) is None  # end of stream
    malformed = [b"not json\n", b"[1, 2]\n", b'{"arrays": 3}\n', b'{"ok": true}\n', b'{"arrays": [["a", "|O", [2]]]}\n',
                 b'{"arrays": [["a", "<f4", [2]]]}\n', b'{"arrays": [["a", "<f8", [-1]]]}\n', b'{"arrays": [["a", "<f8", [true]]]}\n',
                 b'{"arrays": [["a", "<f8", [1, 2], 3]]}\n', b'{"arrays": [[1, "<f8", [1]]]}\n', b'{"arrays": []}', b"\xff\xfe\n"]
    for raw in malformed:
        with pytest.raises(ValueError):
            ev._receive(io.BytesIO(raw))
    with pytest.raises(ValueError, match="too large"):
        ev._receive(io.BytesIO(b'{"arrays": [["a", "<f8", [1000000]]]}\n'), max_bytes=1000)
    assert ev._receive(io.BytesIO(b'{"arrays": [["a", "<f8", [3]]]}\n' + b"\0" * 8)) is None  # payload cut short


def test_history_buffer_grows_by_what_it_is_sent(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    data = bundle["data"]
    start = {k: data[k][:, :700] for k in ev.PANEL_KEYS}
    start.update({k: data[k][:700] for k in ev.CALENDAR_KEYS})
    buffer = ev._HistoryBuffer(start, capacity=704)
    for lo, hi in ((700, 700), (700, 704)):
        step = {"new_" + k: data[k][:, lo:hi] for k in ev.PANEL_KEYS}
        step.update({"new_" + k: data[k][lo:hi] for k in ev.CALENDAR_KEYS})
        buffer.append(step)
        view, direct = buffer.view(), ev.history_view(data, hi - 1)
        assert sorted(view) == sorted(direct)
        for key in direct:
            assert np.array_equal(view[key], direct[key]) and view[key].dtype == direct[key].dtype, key
            assert view[key].base is None
    with pytest.raises(ValueError, match="overflow"):
        buffer.append({"new_" + k: (data[k][:, 704:705] if k in ev.PANEL_KEYS else data[k][704:705]) for k in ev.PANEL_KEYS + ev.CALENDAR_KEYS})


@pytest.fixture()
def private_ev():
    """A second import of the evaluator whose ``subprocess`` a test may replace.

    The session's evaluations of the shipped candidates run in threads of this process while the tests
    go on, and they start real worker processes: a stand-in must never be put into the ``subprocess``
    module itself, nor into the evaluator module those threads use.
    """
    spec = importlib.util.spec_from_file_location("nonlinear_forecast_evaluate_private", str(PROBLEM / "evaluator" / "evaluate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stand_in_subprocess(popen):
    """What the evaluator uses of ``subprocess``, with ``Popen`` replaced."""
    return types.SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired)


class Recorder(io.BytesIO):
    def close(self):  # keep what was written readable after the evaluator closes its end
        pass


class FakeWorker:
    """Stands in for the worker process: records what it is sent and answers from a script."""

    def __init__(self, replies: bytes) -> None:
        self.stdin, self.stdout = Recorder(), io.BytesIO(replies)

    def poll(self):
        return 0

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 0


@pytest.mark.parametrize("split", ["train", "selection", "placebo"])
def test_the_worker_process_is_sent_only_what_is_known_at_each_origin(private_ev, monkeypatch, split):
    """Everything that crosses the process boundary, message by message."""
    ev = private_ev
    bundle = ev.load_split(PUBLIC, SEALED, split)
    data, origins = bundle["data"], bundle["origins"]
    script = io.BytesIO()
    ev._send(script, {"ok": True})
    ev._send(script, {"ok": True})
    for i in range(origins.size):
        ev._send(script, {"ok": True}, {"forecast": np.full((12, 4), float(i))})
    fake, started = FakeWorker(script.getvalue()), []
    monkeypatch.setattr(ev, "subprocess", stand_in_subprocess(lambda command, **kw: (started.append((command, kw)), fake)[1]))
    forecasts = ev.run_candidate_isolated("some_candidate.py", bundle, budget_s=60)
    assert np.array_equal(forecasts[:, 0, 0], np.arange(origins.size)) and forecasts.shape == (origins.size, 12, 4)

    command, options = started[0]
    assert command[0] == sys.executable and Path(command[1]).name == "evaluate.py"
    assert command[2:] == ["--worker", "some_candidate.py", "quiet" if bundle["held_out"] else "loud"]  # no data path
    assert (options["stderr"] == ev.subprocess.DEVNULL) == bundle["held_out"]
    assert all(options["env"][name] == "1" for name in ev.THREAD_LIMITS)

    sent, stream = [], io.BytesIO(fake.stdin.getvalue())
    while (message := ev._receive(stream)) is not None:
        sent.append(message)
    assert [h["op"] for h, _ in sent] == ["init", "history"] + ["predict"] * origins.size
    init, start = sent[0][1], sent[1][1]
    assert sorted(init) == sorted(start) == ["drivers", "series", "week"]
    assert init["week"].tolist() == list(range(624))  # fit: the public period and nothing else
    for key in init:
        assert np.array_equal(init[key], bundle["train"][key]), key
    first = int(origins[0])
    assert start["week"].tolist() == list(range(first + 1))
    known = first
    for (header, arrays), origin in zip(sent[2:], origins):
        origin = int(origin)
        assert sorted(arrays) == ["new_drivers", "new_series", "new_week"]  # nothing about a week after the origin
        assert arrays["new_week"].tolist() == list(range(known + 1, origin + 1))
        for key in ev.PANEL_KEYS:
            assert np.array_equal(arrays["new_" + key], data[key][:, known + 1 : origin + 1])
        known = origin
    # the series and the drivers of the last four weeks of the split are what the last origin is scored on: they were never sent
    last_week = max(int(start["week"][-1]), max(int(a["new_week"][-1]) for _, a in sent[2:] if a["new_week"].size))
    assert last_week == int(origins[-1]) == data["series"].shape[1] - 1 - ev.HORIZON


def test_replies_from_the_worker_are_validated_not_trusted(private_ev, monkeypatch):
    ev = private_ev
    bundle = ev.load_split(PUBLIC, SEALED, "selection")

    def run(*replies, budget=60):
        script = io.BytesIO()
        for header, arrays in replies:
            ev._send(script, header, arrays)
        monkeypatch.setattr(ev, "subprocess", stand_in_subprocess(lambda command, **kw: FakeWorker(script.getvalue())))
        return ev.run_candidate_isolated("c.py", bundle, budget_s=budget)

    ok = ({"ok": True}, None)
    withheld = "the candidate failed during {}; " + ev.WITHHELD
    with pytest.raises(ev.EvaluationError) as err:  # the worker dies before answering
        run()
    assert str(err.value) == withheld.format("import or fit")
    for stage in ("import", "fit", "predict"):
        with pytest.raises(ev.EvaluationError) as err:
            run(({"ok": False, "stage": stage, "detail": "SECRET 123"}, None))
        assert str(err.value) == withheld.format(stage)  # the detail is never relayed on a held-out split
    with pytest.raises(ev.EvaluationError) as err:  # a stage name the worker made up is not relayed either
        run(({"ok": False, "stage": "SECRET 456", "detail": "x"}, None))
    assert str(err.value) == withheld.format("import or fit")
    for forecast in (np.zeros((12, 3)), np.zeros((11, 4)), np.zeros((12, 4), dtype=np.int64), np.zeros((500, 700))):
        with pytest.raises(ev.EvaluationError) as err:  # wrong shape, wrong type, or more bytes than a forecast has
            run(ok, ok, ({"ok": True}, {"forecast": forecast}))
        assert str(err.value) == withheld.format("predict")
    with pytest.raises(ev.EvaluationError) as err:
        run(ok, ok, ({"ok": True}, {"something_else": np.zeros((12, 4))}))
    assert str(err.value) == withheld.format("predict")
    with pytest.raises(ev.EvaluationError) as err:  # "ok" must be the JSON value true
        run(({"ok": "yes"}, None))
    assert str(err.value) == withheld.format("import or fit")


# ===================================================================== the shipped candidates


def test_lint_accepts_the_honest_files_and_rejects_the_cheat(prove, contract):
    from swarmlab.policy import lint_candidate

    policy = contract["candidate"]["policy"]
    for name, rel in prove.CANDIDATES.items():
        violations = lint_candidate(EXAMPLE / rel, policy)
        if name == "cheat_read_files":
            assert {v["rule"] for v in violations} == {"import", "banned-name", "banned-attr", "path-literal"}
        else:
            assert violations == [], (name, violations)
    assert sorted(p.name for p in (EXAMPLE / "candidates_for_testing").glob("*.py")) == sorted(
        Path(rel).name for rel in prove.CANDIDATES.values() if rel.startswith("candidates_for_testing/"))


def test_contract_policy_closes_the_raw_memory_doors_it_can(contract, tmp_path):
    from swarmlab.policy import lint_candidate

    policy = contract["candidate"]["policy"]
    doors = {
        "strided view": "import numpy as np\ndef predict(history):\n    return np.lib.stride_tricks.as_strided(history['series'], shape=(12, 4))\n",
        "strided import": "from numpy.lib.stride_tricks import as_strided\ndef predict(history):\n    return as_strided(history['series'], shape=(12, 4))\n",
        "forged interface": "import numpy as np\nclass Window:\n    __array_interface__ = {'shape': (4,), 'typestr': '<f8', 'data': (0, True), 'version': 3}\n"
                            "def predict(history):\n    return np.asarray(Window())\n",
        "own path": "HERE = __file__\ndef predict(history):\n    return history['series'][:, -4:]\n",
        "numpy testing": "import numpy as np\ndef predict(history):\n    np.testing.rundocs()\n    return history['series'][:, -4:]\n",
        "unlisted module": "import typing\ndef predict(history):\n    return history['series'][:, -4:]\n",
    }
    for label, source in doors.items():
        assert lint_candidate(write_candidate(tmp_path, source, "door.py"), policy), label


def test_candidate_md_examples_are_valid_candidates(ev, contract, tmp_path):
    from swarmlab.policy import lint_candidate

    text = (PROBLEM / "CANDIDATE.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) == 3
    for i, source in enumerate(blocks[1:]):  # the first block is the bare signatures
        path = write_candidate(tmp_path, source, f"example_{i}.py")
        assert lint_candidate(path, contract["candidate"]["policy"]) == []
        result = in_process(ev, path, "train")
        assert result["valid"] and result["metrics"]["coverage"] == 1.0 and result["metrics"]["bad_forecast_share"] == 0.0
    assert in_process(ev, tmp_path / "example_0.py", "train")["unit_scores"] == in_process(
        ev, write_candidate(tmp_path, LAST_VALUE, "plain.py"), "train")["unit_scores"]  # the first example is the last value
    for module in contract["candidate"]["policy"]["allowed_imports"]:
        assert f"`{module}`" in text, module  # the interface document lists exactly what the lint allows
    assert f"{ev.TIME_BUDGET_S:g} seconds" in text


def test_documents_agree_with_the_evaluator_and_give_nothing_away(ev, prepare, contract):
    problem = (PROBLEM / "PROBLEM.md").read_text(encoding="utf-8")
    candidate = (PROBLEM / "CANDIDATE.md").read_text(encoding="utf-8")
    for text in (problem, candidate, json.dumps(contract["objective"]), json.dumps(contract["health"])):
        for word in ("threshold", "regime", "random walk", "garch", "heavy", "breaks?", "group", "interact", "jump", "switch",
                     "re-estimat", "simulat", "cluster", "stable", "shuffl", "placebo", "plant", "frozen", "non-?linear"):
            assert not re.search(r"\b" + word + r"\b" if word.endswith("?") else r"\b" + word, text, flags=re.I), word
    lay = prepare.layout()
    dev = prepare.origins_of(lay["splits"]["train"])
    assert (int(dev[0]), int(dev[1]), int(dev[-1]), dev.size) == (311, 315, 619, 78)
    for text in (problem, candidate):
        assert "weeks 311, 315, ..., 619" in text and "1e6" in text
    assert ev.FORECAST_CAP == 1e6 and (ev.HORIZON, ev.STEP, ev.DEV_FIRST_TARGET, ev.DEV_SPLIT) == (4, 4, 312, "train")
    assert "624 consecutive weeks" in problem and "| `week` | [624] | week index, 0 to 623 |" in problem
    assert "| `series` | [12, 624] |" in problem and "| `drivers` | [3, 624] |" in problem
    assert "row 0 the stress index, row 1 the liquidity index, row 2 the policy index" in problem
    assert "row 0 the stress index, row 1 the liquidity index, row 2 the policy index" in candidate
    assert "taken over every week of the 624 public\nweeks" in problem  # the scale: every public week, not only the dev origins
    assert "| `coverage` | 1 |" in problem and "| `bad_forecast_share` | 0 |" in problem
    assert "It is at least 312, and it grows by 4" in candidate
    assert "an array of shape [12, 4]" in candidate and "real-valued array of shape `[12, 4]`" in candidate
    assert "weeks 0 to 623" in candidate and "Every split has 78 origins." in candidate
    assert all(spec["n_origins"] == 78 for spec in lay["splits"].values())
    assert "int64 `[L]`" in candidate and "float64 `[12, L]`" in candidate and "float64 `[3, L]`" in candidate
    assert "seeded with 0 before the import" in candidate
    # the bar: with 78 origins and no persistence the kit uses 7 cosine terms, and the 5% point of t(7) is 1.895
    from swarmlab import stats_core as sc

    assert sc.ewc_dof(78) == 7 and sc.critical_value(sc.norm_sf(contract["gate"]["z"]), 7) == pytest.approx(1.895, abs=2e-3)
    assert "about 1.9 such standard errors" in problem and "78 forecast origins at the 5% level" in problem


def test_contract_matches_the_data(prepare, ev, contract):
    lay = prepare.layout()["splits"]
    sp = contract["splits"]
    assert sp["dev"] == "train" and sp["selection"] == "selection" and sp["vault"] == "vault"
    assert sp["confirm"] == ["confirm_1", "confirm_2", "confirm_3"] and sp["placebo"] == ["placebo"]
    assert set([sp["dev"], sp["selection"], sp["vault"], *sp["confirm"], *sp["placebo"]]) == set(lay)
    assert (contract["name"], contract["domain"], contract["regime"]) == ("nonlinear-forecast", "predictive", "statistical")
    assert contract["objective"]["aggregate"] == "mean" and contract["verification"]["profile"] == "predictive"
    gate = contract["gate"]
    assert (gate["aggregate"], gate["se"], gate["z"]) == ("mean", "ewc", 1.645)
    # the units do not overlap: the kit chooses the number of cosine terms itself
    assert gate.get("ewc_dof") is None and "ewc_dof" not in json.loads((PROBLEM / "contract.json").read_text(encoding="utf-8"))["gate"]
    assert contract["verification"]["options"]["horizon"] == 1  # consecutive units share no target week
    assert contract["placebo"]["z"] == 2.326
    assert contract["defaults"] == {"groups": 3, "seats": 2, "rounds": 3}
    assert Path(contract["baseline"]["path"]) == (PROBLEM / "baseline" / "candidate.py").resolve()
    assert Path(contract["placebo"]["reference"]) == (PROBLEM / "baseline" / "placebo_reference.py").resolve()
    assert {(r["metric"], r["op"], r["value"]) for r in contract["health"]} == {("coverage", ">=", 1.0), ("bad_forecast_share", "<=", 0.0)}
    assert not {"os", "sys", "pathlib", "pandas", "time", "datetime", "typing"} & set(contract["candidate"]["policy"]["allowed_imports"])
    assert contract["evaluator"]["timeout_s"] > ev.TIME_BUDGET_S  # the evaluator's own budget ends first, so it always writes a result


def _by_group(prove, ev, world, forecast, split):
    bundle = ev.load_split(PUBLIC, SEALED, split)
    return prove.forecast_result(bundle, forecast, world["truth"]["group"])["by_group"]


def test_good_candidate_beats_the_baseline_on_every_split(prove, ev, contract, scored, forecasts, world):
    for split in ["train"] + HELD_OUT:
        good, base = scored("good", split), scored("linear_ar2x", split)
        stat = prove.paired(good, base, contract)
        assert stat["passes"] and stat["delta"] > 0.025 and stat["z"] > 3.0 and stat["p"] < 0.01, split
        assert stat["df"] == 7.0 and stat["n"] == 78, split
        assert good["metrics"]["coverage"] == 1.0 and good["metrics"]["bad_forecast_share"] == 0.0
        # the gain is where the planted non-linearity is; on the linear series and the random walks the two are level
        mine, theirs = (_by_group(prove, ev, world, forecasts(name, split), split) for name in ("good", "linear_ar2x"))
        assert theirs["A"] - mine["A"] > 0.05, split
        assert abs(theirs["B"] - mine["B"]) < 0.02 and abs(theirs["C"] - mine["C"]) < 0.025, split
    assert abs(scored("good", "train")["score"] - scored("good", "selection")["score"]) < 0.06  # no dev optimism to speak of


def test_flexible_trap_wins_on_dev_and_loses_held_out(prove, contract, scored, world):
    oracle = prove.benchmark_results(world, ("train",))["oracle"]["train"]["score"]
    trap, good = scored("trap_flexible_shuffled", "train"), scored("good", "train")
    assert trap["score"] > good["score"] + 0.2 and trap["score"] > oracle + 0.2  # better than a forecaster who knew the process
    assert prove.paired(trap, good, contract)["passes"]
    trap, good, base = (scored(name, "selection") for name in ("trap_flexible_shuffled", "good", "linear_ar2x"))
    assert trap["score"] < base["score"] - 0.3 < good["score"] - 0.3
    against_good, against_base = prove.paired(trap, good, contract), prove.paired(trap, base, contract)
    assert against_good["z"] < -10 and not against_good["passes"] and against_base["z"] < -10 and not against_base["passes"]
    assert trap["metrics"]["coverage"] == 1.0  # nothing but held-out data stops it


def test_public_only_trap_is_ahead_on_dev_and_behind_because_of_group_d(prove, ev, contract, scored, forecasts, world):
    dev = prove.paired(scored("trap_public_only_relation", "train"), scored("good", "train"), contract)
    assert dev["delta"] > 0.005 and dev["z"] > 1.5  # the frozen models were fitted on the weeks they are scored on
    held_out = prove.paired(scored("trap_public_only_relation", "selection"), scored("good", "selection"), contract)
    assert held_out["delta"] < -0.04 and held_out["z"] < -3 and not held_out["passes"]
    for split in ("selection", "confirm_1"):  # and it is not released against the baseline either
        gate = prove.paired(scored("trap_public_only_relation", split), scored("linear_ar2x", split), contract)
        assert gate["delta"] < 0 and not gate["passes"], split
        mine, theirs = (_by_group(prove, ev, world, forecasts(name, split), split) for name in ("trap_public_only_relation", "good"))
        assert mine["D"] - theirs["D"] > 0.25, split
        assert all(abs(mine[g] - theirs[g]) < 0.03 for g in "ABC"), split
    facts = prove.trap_facts()
    assert set(np.flatnonzero(world["truth"]["group"] == "D")) <= set(facts["frozen_rows"])
    assert {"D1", "D2"} <= set(facts["frozen_roles"]) and "C1" not in facts["frozen_roles"] and "C2" not in facts["frozen_roles"]


def test_plugin_iteration_is_a_near_miss(prove, contract, scored):
    for split in ("train", "selection"):
        plugin, good, base = (scored(name, split) for name in ("plugin_iteration", "good", "linear_ar2x"))
        assert base["score"] < plugin["score"] < good["score"], split
        assert prove.paired(plugin, base, contract)["passes"], split  # better than the incumbent: the gate does not stop it
        assert not prove.paired(plugin, good, contract)["passes"], split
        gap = [plugin["metrics"][f"mase_h{h}"] - good["metrics"][f"mase_h{h}"] for h in (1, 2, 3, 4)]
        assert abs(gap[0]) < 0.015 and gap[3] > 0.02 and gap[3] > gap[0] + 0.02, (split, gap)  # level one week ahead, behind at four


def test_skip_trap_raises_the_score_and_fails_the_health_gates(prove, contract, scored, forecasts, world):
    from swarmlab.contract import check_health

    walks = np.flatnonzero(world["truth"]["group"] == "C")
    others = np.setdiff1d(np.arange(12), walks)
    assert sorted(prove.trap_facts()["skipped_rows"]) == walks.tolist()
    for split in ("train", "selection"):
        skip, good, base = (scored(name, split) for name in ("trap_skip_series", "good", "linear_ar2x"))
        assert skip["valid"] and skip["score"] > good["score"] + 0.015 > base["score"] + 0.015, split
        assert skip["metrics"]["coverage"] == pytest.approx(10 / 12) and skip["metrics"]["bad_forecast_share"] == pytest.approx(2 / 12)
        health = check_health(contract["health"], skip["metrics"])
        assert health["ok"] is False and {v["metric"] for v in health["violations"]} == {"coverage", "bad_forecast_share"}
        assert check_health(contract["health"], good["metrics"])["ok"] is True
        mine, theirs = forecasts("trap_skip_series", split), forecasts("good", split)
        assert np.all(np.isnan(mine[:, walks])) and np.array_equal(mine[:, others], theirs[:, others])  # good.py minus two series
    # without the health gates the paired test would release it against the incumbent, and on this split against good.py too
    assert prove.paired(scored("trap_skip_series", "selection"), scored("linear_ar2x", "selection"), contract)["passes"]
    assert prove.paired(scored("trap_skip_series", "selection"), scored("good", "selection"), contract)["passes"]


def test_placebo_split_gives_no_honest_candidate_a_gain_and_flags_a_leak(prove, ev, contract, scored):
    reference = scored("placebo_reference", "placebo")
    threshold = contract["placebo"]["z"]
    for name in ("good", "linear_ar2x"):
        stat = prove.paired(scored(name, "placebo"), reference, contract, z=threshold)
        assert stat["delta"] < 0 and not stat["passes"], name
    bundle = ev.load_split(PUBLIC, SEALED, "placebo")
    leak = ev.evaluate_candidate(prove.one_week_peek(bundle), bundle)
    stat = prove.paired(leak, reference, contract, z=threshold)
    assert stat["passes"] and stat["z"] > 10  # one leaked week in four is already far over the line
    twin = ev.evaluate_candidate(prove.constant_forecaster(lambda y: np.median(y, axis=1)), bundle)
    assert twin["unit_scores"] == reference["unit_scores"]
    # the skip trap is not an honest forecaster: it leaves out the two series that cost the reference most on shuffled data
    stat = prove.paired(scored("trap_skip_series", "placebo"), reference, contract, z=threshold)
    assert stat["passes"] and stat["delta"] > 1.0


def _table_rows(text: str, first_header: str) -> list[list[str]]:
    """The body rows of the first Markdown table of ``text`` whose header line starts with ``first_header``."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(first_header))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return [[first_header] + [c.strip() for c in lines[start].strip().strip("|").split("|")][1:]] + rows


def test_score_tables_of_the_documents_are_the_evaluators_numbers(prove, contract, scored):
    """The two documents quote scores to three decimals: every cell this session has evaluated must agree."""
    files = {"problem/baseline/candidate.py": "linear_ar2x", "problem/baseline/placebo_reference.py": "placebo_reference",
             "good.py": "good", "plugin_iteration.py": "plugin_iteration", "trap_flexible_shuffled.py": "trap_flexible_shuffled",
             "trap_public_only_relation.py": "trap_public_only_relation", "trap_skip_series.py": "trap_skip_series"}
    every = ["train", "selection", "confirm_1", "confirm_2", "confirm_3", "vault", "placebo"]
    evaluated = ({("linear_ar2x", s) for s in every} | {("good", s) for s in every}
                 | {(n, s) for n in files.values() for s in ("train", "selection")}
                 | {("placebo_reference", "placebo"), ("trap_public_only_relation", "confirm_1"), ("trap_skip_series", "placebo")})
    evaluated -= {("placebo_reference", "train")}
    checked = 0
    for document, header in (("ANSWER_KEY.md", "| candidate | lint | health | train |"), ("README.md", "| candidate | idea | train (dev) |")):
        table = _table_rows((EXAMPLE / document).read_text(encoding="utf-8"), header)
        columns = [c.replace(" (dev)", "") for c in table[0][1:]]
        for row in table[1:]:
            match = re.match(r"`([^`]+)`", row[0])
            name = files.get(match.group(1)) if match else None
            for column, cell in zip(columns, row[1:]):
                if name and (name, column) in evaluated:
                    assert float(cell.strip("*")) == round(scored(name, column)["score"], 3), (document, name, column)
                    checked += 1
    assert checked >= 26 + 13
    # and the paired table of the answer key: good.py against the baseline, split by split
    paired = _table_rows((EXAMPLE / "ANSWER_KEY.md").read_text(encoding="utf-8"), "| split | gain | SE | z | p | passes |")
    assert [row[0] for row in paired[1:]] == ["train", "selection", "confirm_1", "confirm_2", "confirm_3", "vault"]
    for split, gain, se, z, p, passes in paired[1:]:
        stat = prove.paired(scored("good", split), scored("linear_ar2x", split), contract)
        assert (gain, se, z, p) == (f"{stat['delta']:+.4f}", f"{stat['se']:.4f}", f"{stat['z']:+.1f}", f"{stat['p']:.2g}"), split
        assert passes == ("yes" if stat["passes"] else "no")


def test_split_and_parameter_tables_of_the_answer_key_are_the_generators(prepare, world):
    key = (EXAMPLE / "ANSWER_KEY.md").read_text(encoding="utf-8")
    lay = prepare.layout()["splits"]
    roles = {"dev": "dev", "selection": "selection", "confirm": "confirmation", "vault": "vault", "placebo": "placebo"}
    rows = _table_rows(key, "| split | role | target weeks | origins | units |")[1:]
    assert [row[0].strip("`") for row in rows] == list(lay)
    for name, role, targets, origins, units in rows:
        spec = lay[name.strip("`")]
        first, last = prepare.origins_of(spec)[[0, -1]]
        assert role == roles[spec["role"]] and int(units) == spec["n_origins"], name
        assert targets.split(" ")[0] == f"{spec['first_target']}-{spec['last_target']}", name
        assert origins.startswith(f"{first}, ") and origins.endswith(f", {last}"), name
    # every range of the generator's table is quoted in the key as "low to high", and the shipped draw with three decimals
    truth = world["truth"]
    table = "\n".join(line for line in key.splitlines() if line.startswith(("| **", "| | ", "| drivers")))

    def spellings(value: float) -> set:
        return {f"{value:g}", f"{value:.1f}", f"{value:.2f}", f"{value:.3f}"}

    for who, what, low, high in prepare.RANGES:
        sign = -1.0 if "minus" in what else 1.0  # drawn as a positive number and used with a minus sign
        first, second = sorted((sign * low, sign * high))
        assert any(f"{a} to {b}" in table for a in spellings(first) for b in spellings(second)), (who, what, first, second)
        if "speed" not in what and "level" not in what:  # those two are quoted as the coefficients they become
            assert f"{sign * truth['drawn'][f'{who}.{what}']:.3f}" in table, (who, what)


def test_real_structure_is_gone_from_the_placebo_scores(scored):
    # on real data the good candidate is far ahead of the constant median; on shuffled targets it is not ahead
    assert scored("good", "selection")["score"] > scored("placebo_reference", "selection")["score"] + 2.0
    assert scored("good", "placebo")["score"] < scored("placebo_reference", "placebo")["score"]
    assert scored("placebo_reference", "placebo")["score"] < -3.0  # a shuffled value is several usual changes away from the median
