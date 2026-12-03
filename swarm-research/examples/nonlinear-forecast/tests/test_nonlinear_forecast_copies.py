"""The nonlinear-forecast example's second tool, ``tools/near_copies.py``.

It builds copies of the known-good candidate that stop allowing for something rare and tests them
against it at the gate, and it moves the placebo reference's forecasts a little and tests them at the
placebo control.  The test that runs candidates on a fresh world is marked ``slow``.

Known answers that do not come from the code under test:

* a copy is ``good.py`` with one change in how the next four weeks are simulated.  The last-value
  forecast is not simulated, so it is untouched.  No simulated driver enters the forecast of the
  first week, so a copy that changes only the drivers' paths leaves that week untouched; a copy that
  changes only the regime leaves the linear model untouched.
* absolute error is convex: a forecast a quarter of the way from A to B loses at most a quarter of
  what B loses against A.
* moving a forecast the share 0 of the way anywhere, or multiplying it by 1, leaves it where it was;
  the share 1 puts it on the last value.  A forecaster that is the reference itself gains exactly 0
  and cannot be flagged.
"""

import importlib.util
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
N_PUBLIC = 624


@pytest.fixture(scope="module")
def near():
    spec = importlib.util.spec_from_file_location("nonlinear_forecast_near_copies_under_test", str(EXAMPLE / "tools" / "near_copies.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _recording_module(model: dict) -> tuple[types.SimpleNamespace, list]:
    """A stand-in for ``good.py``: ``_fit`` returns ``model``, ``_simulate`` records the model it is handed."""
    seen: list = []

    def simulate(given, y_last, y_previous, x_last, week):
        seen.append(given)
        return "simulated"

    return types.SimpleNamespace(_fit=lambda y, x: dict(model), _simulate=simulate), seen


# ================================================================================ the copies


def test_no_jumps_replaces_the_weeks_with_the_largest_stress_shocks(near):
    rs = np.random.RandomState(3)
    shocks = np.stack([rs.permutation(100).astype(float), rs.standard_normal(100), rs.standard_normal(100)])
    before = shocks.copy()
    module, seen = _recording_module({})
    assert near.no_jumps(module) is module
    assert module._simulate({"driver_resid": shocks, "other": 7}, None, None, None, 0) == "simulated"
    pool = seen[0]["driver_resid"]
    large = shocks[0] >= 95  # the five largest of 0 .. 99: the share 0.05
    assert near.TRIMMED_SHARE == 0.05 and pool.shape == shocks.shape and seen[0]["other"] == 7
    assert np.array_equal(pool[:, ~large], shocks[:, ~large])  # every other week is where it was
    assert pool[0].max() == 94.0  # no path can draw one of the five
    originals = {tuple(column) for column in shocks[:, ~large].T}
    assert all(tuple(column) in originals for column in pool[:, large].T)  # whole weeks of the history took their place
    assert np.array_equal(shocks, before)  # the fitted model itself was not changed


def test_regime_kept_freezes_the_regime_of_the_origin_week(near):
    model = {"driver": np.array([0, 1, 2, 0]), "cut": np.array([0.5, -1.0, np.inf, 2.0]), "linear": "untouched"}
    module, seen = _recording_module(model)
    near.regime_kept(module)
    module._simulate(model, None, None, np.array([1.0, -2.0, 0.3]), 0)
    # series 0: stress 1.0 is above 0.5, so it is in the high regime and stays there; the others are low and stay low
    assert np.array_equal(seen[0]["cut"], np.array([-np.inf, np.inf, np.inf, np.inf]))
    assert seen[0]["linear"] == "untouched" and np.array_equal(model["cut"], np.array([0.5, -1.0, np.inf, 2.0]))


def test_usual_regime_kept_freezes_only_the_regime_a_series_is_usually_in(near):
    # driver 0 is above 0.5 in three weeks of four (usually high); driver 1 is above 0 in one week of four (usually low)
    x = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, -1.0, -1.0, -1.0]])
    model = {"driver": np.array([0, 1, 0, 1]), "cut": np.array([0.5, 0.0, 0.5, 0.0])}
    module, seen = _recording_module(model)
    near.usual_regime_kept(module)
    fitted = module._fit(None, x)
    assert np.array_equal(fitted["usually_high"], np.array([True, False, True, False]))
    module._simulate(fitted, None, None, np.array([1.0, 1.0]), 0)  # both drivers high in the origin week
    # series 0 and 2 are where they usually are: frozen high.  Series 1 and 3 are in their unusual regime: simulated as before
    assert np.array_equal(seen[0]["cut"], np.array([-np.inf, 0.0, -np.inf, 0.0]))
    module._simulate(fitted, None, None, np.array([0.0, -1.0]), 0)  # both drivers low
    assert np.array_equal(seen[1]["cut"], np.array([0.5, np.inf, 0.5, np.inf]))


def test_each_copy_differs_from_good_py_only_where_it_says(near, world):
    y, x = world["series"][:, :N_PUBLIC], world["drivers"][:, :N_PUBLIC]
    good = near.copy_of_good(near.GOOD)._forecasts(y, x, N_PUBLIC - 1)  # [last value, linear, threshold] x series x horizon
    made = {name: near.copy_of_good(name)._forecasts(y, x, N_PUBLIC - 1) for name in near.COPIES}
    assert set(made) == {"no_jumps", "regime_kept", "usual_regime_kept"}
    for name, forecast in made.items():
        assert np.array_equal(forecast[0], good[0]), name  # the last value
        assert np.array_equal(forecast[:, :, 0], good[:, :, 0]), name  # the first week: no simulated driver enters it
        assert not np.array_equal(forecast[2, :, 1:], good[2, :, 1:]), name  # the threshold model, later weeks
    assert not np.array_equal(made["no_jumps"][1, :, 1:], good[1, :, 1:])  # the drivers' paths enter the linear model too
    for name in ("regime_kept", "usual_regime_kept"):
        assert np.array_equal(made[name][1], good[1]), name  # only the regime changed: the linear model is as it was
    # a series is either in its usual regime (then the two regime copies agree) or it is not (then the second is good.py)
    kept, usual = made["regime_kept"][2], made["usual_regime_kept"][2]
    same_as_kept = np.all(usual == kept, axis=1)
    same_as_good = np.all(usual == good[2], axis=1)
    assert np.all(same_as_kept | same_as_good) and same_as_kept.any() and (same_as_good & ~same_as_kept).any()
    # a fresh import every time: the unchanged candidate is not affected by the copies made from it
    assert np.array_equal(near.copy_of_good(near.GOOD)._forecasts(y, x, N_PUBLIC - 1), good)


def test_moved_copies_name_a_copy_that_is_run(near):
    for name, (base, factor, what) in near.MOVED.items():
        assert base in near.COPIES and factor > 0 and name not in near.COPIES and what
    assert len({what for _, what in near.COPIES.values()} | {what for _, _, what in near.MOVED.values()}) == len(near.COPIES) + len(near.MOVED)


# ============================================================== next to the placebo reference


def test_near_reference_known_answers(near):
    reference = np.array([[[2.0, 2.0, 2.0, 2.0], [-4.0, -4.0, -4.0, -4.0]]])  # one origin, two series
    last = np.array([[6.0, -3.0]])
    assert np.array_equal(near.near_reference(reference, last, "towards", 0.0), reference)
    assert np.array_equal(near.near_reference(reference, last, "towards", 1.0), np.array([[[6.0] * 4, [-3.0] * 4]]))
    assert np.allclose(near.near_reference(reference, last, "towards", 0.25), np.array([[[3.0] * 4, [-3.75] * 4]]))
    assert np.allclose(near.near_reference(reference, last, "towards", -0.5), np.array([[[0.0] * 4, [-4.5] * 4]]))
    assert np.array_equal(near.near_reference(reference, last, "times", 1.0), reference)
    assert np.allclose(near.near_reference(reference, last, "times", 1.02), np.array([[[2.04] * 4, [-4.08] * 4]]))
    with pytest.raises(ValueError):
        near.near_reference(reference, last, "plus", 0.1)
    kinds = [(kind, amount) for _, kind, amount in near.NEAR_REFERENCE]
    assert sorted(kinds) == sorted([("towards", 0.001), ("towards", 0.02), ("towards", -0.001), ("towards", -0.02),
                                    ("times", 0.999), ("times", 1.001), ("times", 0.98), ("times", 1.02)])
    assert len({label for label, _, _ in near.NEAR_REFERENCE}) == 8


def test_the_reference_itself_gains_nothing_and_a_shuffle_has_its_own_seed(near, contract, monkeypatch):
    monkeypatch.setattr(near, "NEAR_REFERENCE", (("the reference itself", "towards", 0.0), ("on the last value", "towards", 1.0)))
    rows = near.placebo_rows(7000, 2, contract)
    assert [(r["shuffle"], r["forecaster"]) for r in rows] == [(0, "the reference itself"), (0, "on the last value"),
                                                              (1, "the reference itself"), (1, "on the last value")]
    itself = [r for r in rows if r["forecaster"] == "the reference itself"]
    assert all(r["gain"] == 0.0 and r["flagged"] is False for r in itself)
    # the last value of a shuffled series is far worse than its median (the random walks), and the two shuffles differ
    last = [r for r in rows if r["forecaster"] == "on the last value"]
    assert all(r["gain"] < 0 and r["flagged"] is False for r in last) and last[0]["gain"] != last[1]["gain"]
    # the shuffles depend on the world's seed and their number only
    assert [r["gain"] for r in near.placebo_rows(7000, 2, contract)] == [r["gain"] for r in rows]
    # what is recorded is the placebo rule of ``kit_test`` (``flagged``), not the gate's rule (``released``)
    monkeypatch.setattr(near.prove, "kit_test", lambda *a, **k: {"delta": 1.0, "se": 1.0, "z": 2.0, "p": 0.03, "released": True, "flagged": False})
    assert [r["flagged"] for r in near.placebo_rows(7000, 1, contract)] == [False, False]


# ================================================================================= the study


def test_summarise_counts_what_it_is_given(near, contract):
    def gate(copy, gain, released):
        return {"split": "confirm_1", "copy": copy, "gain": gain, "se": 0.01, "z": gain / 0.01, "p": 0.5, "released": released}

    def placebo(label, gain, flagged):
        return {"shuffle": 0, "forecaster": label, "gain": gain, "z": gain * 100, "p": 0.5, "flagged": flagged}

    label = near.NEAR_REFERENCE[0][0]
    worlds = [
        {"seed": 7000, "gate": [gate("no_jumps", 0.02, True), gate("no_jumps", -0.04, False)], "placebo": [placebo(label, 0.01, True)]},
        {"seed": 7001, "gate": [gate("no_jumps", 0.03, True), gate("no_jumps", 0.01, False)], "placebo": [placebo(label, -0.03, False)]},
    ]
    out = near.summarise(worlds, contract, shuffles=1)
    assert (out["n_worlds"], out["first_seed"], out["last_seed"], out["shuffles"]) == (2, 7000, 7001, 1)
    assert out["alpha"] == pytest.approx(0.05, abs=1e-4) and out["alpha_placebo"] == pytest.approx(0.01, abs=1e-4)
    assert out["min_effect"] == float(contract["gate"].get("min_effect", 0.0) or 0.0)
    row = out["gate"]["no_jumps"]
    assert list(out["gate"]) == ["no_jumps"] and row["slices"] == 4 and row["released_slices"] == 2
    assert row["mean_gain"] == pytest.approx(0.005) and row["ahead"] == 0.75 and row["released"] == 0.5
    # world means -0.01 and +0.02: standard deviation 0.0212, over the square root of two worlds
    assert row["se_of_mean_gain"] == pytest.approx(0.015) and row["largest_gain_released"] == pytest.approx(0.03)
    assert row["mean_z"] == pytest.approx(0.5) and row["max_z"] == pytest.approx(3.0)
    assert out["placebo"] == {label: {"tests": 2, "ahead": 0.5, "flagged": 0.5, "flagged_tests": 1, "mean_z": pytest.approx(-1.0),
                                      "max_z": pytest.approx(1.0)}}
    text = near.render(out)
    assert "| no_jumps | " in text and f"| {label} | 2 | 0.500 | 0.5000 | 1 |" in text and text.isascii() and text.endswith("\n")
    assert "fresh worlds: 2, seeds 7000 to 7001" in text and "shuffles per world: 1" in text


@pytest.mark.slow
def test_study_on_one_fresh_world_keeps_its_forecasts_outside_the_example(near, contract, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    report = near.study(1, contract, shuffles=1, procs=0, cache_dir=cache, splits=("confirm_1",), names=("regime_kept",))
    files = sorted(p.name for p in cache.iterdir())
    assert len(files) == 1 and files[0].startswith("copies-7000-") and files[0].endswith(".npz")
    assert list(report["gate"]) == ["regime_kept", "quarter_regime_kept"]  # the copy that was run, and the one made from it
    kept, quarter = report["gate"]["regime_kept"], report["gate"]["quarter_regime_kept"]
    assert kept["slices"] == quarter["slices"] == 1 and report["n_worlds"] == 1 and len(report["worlds"]) == 1
    # convexity of absolute error: a quarter of the way to a forecast loses at most a quarter of what that forecast loses
    assert quarter["mean_gain"] >= 0.25 * kept["mean_gain"] - 1e-12
    assert all(len(r["placebo"]) == len(near.NEAR_REFERENCE) for r in report["worlds"])
    assert {label: r["tests"] for label, r in report["placebo"].items()} == {label: 1 for label, _, _ in near.NEAR_REFERENCE}
    # the numbers are the evaluator's: the copy's score minus good.py's on that slice of that world
    stored = near.cached_forecasts(7000, ("confirm_1",), ("regime_kept",), cache)
    assert sorted(stored) == ["confirm_1/good", "confirm_1/regime_kept"] and stored["confirm_1/good"].shape == (78, 12, 4)
    bundle = near.prove.world_bundle(near.prepare.generate(7000), "confirm_1")
    score = {name: near.evaluator.result_from_forecasts(bundle, stored[f"confirm_1/{name}"])["score"] for name in ("good", "regime_kept")}
    assert kept["mean_gain"] == pytest.approx(score["regime_kept"] - score["good"], abs=1e-12)
    # a second study reads the file and runs nothing
    monkeypatch.setattr(near, "world_forecasts", lambda *a, **k: pytest.fail("the cached forecasts were not used"))
    again = near.study(1, contract, shuffles=1, procs=0, cache_dir=cache, splits=("confirm_1",), names=("regime_kept",))
    assert again["gate"] == report["gate"] and again["placebo"] == report["placebo"]
    alone = near.study(1, contract, shuffles=1, procs=0, splits=())  # --placebo-only: the same placebo tests, no copy run
    assert alone["gate"] == {} and alone["placebo"] == report["placebo"]
    with pytest.raises(ValueError):
        near.cached_forecasts(7000, ("confirm_1",), ("regime_kept",), EXAMPLE / "tools" / "cache")
    assert not (EXAMPLE / "tools" / "cache").exists()
    # at the gate what is recorded is the gate's rule of ``kit_test`` (``released``), not the placebo rule (``flagged``)
    monkeypatch.setattr(near.prove, "kit_test", lambda *a, **k: {"delta": 1.0, "se": 1.0, "z": 2.0, "p": 0.03, "released": False, "flagged": True})
    assert [(r["copy"], r["released"]) for r in near.gate_rows(7000, stored, contract)] == [("regime_kept", False), ("quarter_regime_kept", False)]
