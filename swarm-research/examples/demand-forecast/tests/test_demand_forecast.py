"""Tests of the demand-forecast example: data generator, frozen evaluator, shipped test candidates.

Everything here runs in one process (candidates are scored with ``evaluate(..., isolate=False)``),
which keeps the file fast.  The worker process, the command line and the kit are exercised in
``test_demand_forecast_kit.py``.

Where an expected value is a number, it does not come from the code under test:

* ``seasonal_scale`` / MASE: the worked examples of research brief ``predictive-verification`` spec 8
  (train 10,12,11,13,14,13,15 -> scale 1.5, MASE 0.4444; seasonal m=2 -> scale 1.0, MASE 0.75), which
  the fact-check reproduced and which can be checked by hand, plus a brute-force loop re-computation.
* ``oracle_median``: direct simulation of the generator's conditional law, written out again here.
* the baseline's dev score: recomputed from ``train.npz`` with plain loops.
* planted effects: an ordinary-least-squares fit written here, compared with the generator's truth.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest pytest <this file> -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import types  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
HELD_OUT = ["selection", "confirm_1", "confirm_2", "confirm_3", "vault"]


def write_candidate(folder: Path, source: str, name: str = "cand.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


def in_process(ev, path, split: str, public=PUBLIC, sealed=SEALED) -> dict:
    """Score a candidate file without starting the worker process."""
    return ev.evaluate(path, split, public, sealed, isolate=False)


# ============================================================================ layout and data


def test_layout_blocks_are_ordered_and_separated_by_a_horizon(prepare):
    lay = prepare.layout()
    assert (lay["n_train"], lay["n_days"], lay["horizon"], lay["season"]) == (728, 1162, 7, 7)
    previous_last = lay["n_train"] - 1
    for name in HELD_OUT:
        spec = lay["splits"][name]
        assert spec["first_target"] - previous_last - 1 == prepare.GAP
        assert prepare.GAP >= prepare.HORIZON
        assert spec["n_origins"] == (spec["last_target"] - spec["first_target"] + 1) - (prepare.HORIZON - 1)
        previous_last = spec["last_target"]
    assert previous_last == lay["n_days"] - 1
    assert [lay["splits"][n]["n_origins"] for n in HELD_OUT] == [78, 71, 71, 71, 78]
    dev = lay["splits"]["train"]
    assert (dev["first_target"], dev["last_target"], dev["n_origins"]) == (364, 727, 358)
    placebo, selection = lay["splits"]["placebo"], lay["splits"]["selection"]
    assert (placebo["first_target"], placebo["last_target"]) == (selection["first_target"], selection["last_target"])
    assert [lay["splits"][n]["role"] for n in ["train"] + HELD_OUT + ["placebo"]] == [
        "dev", "selection", "confirm", "confirm", "confirm", "vault", "placebo"]


def test_committed_data_is_exactly_what_the_generator_writes(prepare):
    assert prepare.check(PROBLEM / "data") == []
    manifest = json.loads((PROBLEM / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest["files"]) == ["public/train.npz", "sealed/future.npz", "sealed/placebo.npz", "sealed/splits.json"]
    for rel, entry in manifest["files"].items():
        blob = (PROBLEM / "data" / rel).read_bytes()
        assert len(blob) == entry["bytes"]
        assert hashlib.sha256(blob).hexdigest() == entry["sha256"]
    assert sum(e["bytes"] for e in manifest["files"].values()) < 3_000_000
    text = json.dumps(manifest)
    for word in ("first_target", "last_target", "seed", "elasticity", "promo_lift", "shift"):
        assert word not in text  # the manifest is copied into every run: no truth, no split boundaries


def test_check_reports_a_changed_file(prepare, tmp_path):
    prepare.build(tmp_path)
    assert prepare.check(tmp_path) == []
    (tmp_path / "sealed" / "splits.json").write_text("{}", encoding="utf-8")
    (tmp_path / "public" / "train.npz").unlink()
    assert prepare.check(tmp_path) == ["missing: public/train.npz", "differs: sealed/splits.json"]
    assert prepare.main(["--out", str(tmp_path), "--check"]) == 1
    assert prepare.main(["--out", str(tmp_path)]) == 0
    assert prepare.main(["--out", str(tmp_path), "--check"]) == 0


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
    for key in ("demand", "shipped", "promo", "price", "holiday", "category", "dow", "day"):
        assert np.array_equal(world[key], again[key]), key
    assert np.array_equal(world["truth"]["own_state"], again["truth"]["own_state"])
    assert not np.array_equal(world["demand"], prepare.generate(prepare.SEED + 1)["demand"])


def test_public_and_sealed_files_meet_at_the_end_of_the_dev_period(world):
    with np.load(PUBLIC / "train.npz") as train, np.load(SEALED / "future.npz") as later:
        assert (train["day"][0], train["day"][-1], later["day"][0], later["day"][-1]) == (0, 727, 728, 1161)
        for key in ("demand", "shipped", "promo", "price"):
            assert np.array_equal(np.concatenate([train[key], later[key]], axis=1), world[key]), key
        for key in ("dow", "holiday"):
            assert np.array_equal(np.concatenate([train[key], later[key]]), world[key]), key
        assert np.array_equal(train["category"], world["category"])
    splits = json.loads((SEALED / "splits.json").read_text(encoding="utf-8"))["splits"]
    assert sorted(splits) == sorted(HELD_OUT + ["placebo"])
    assert all(spec["first_target"] >= 728 + 7 for spec in splits.values())
    assert sorted(p.name for p in PUBLIC.iterdir()) == ["train.npz"]


def test_world_has_the_advertised_structure(world):
    truth, y = world["truth"], world["demand"]
    regular = ~truth["intermittent"]
    assert y.shape == (50, 1162) and y.min() >= 0 and np.issubdtype(y.dtype, np.integer)
    assert int(truth["intermittent"].sum()) == 8
    assert (y[truth["intermittent"]] == 0).mean() > 0.3  # intermittent series are mostly zeros
    assert (y[regular] == 0).mean() < 0.01
    assert np.all(world["shipped"] <= y) and np.all(world["shipped"] >= 0)
    assert np.corrcoef(y.ravel(), world["shipped"].ravel())[0, 1] > 0.999  # a same-day proxy of the target
    assert 0.05 < world["promo"].mean() < 0.20
    assert world["price"].min() > 0
    assert set(np.unique(world["dow"])) == set(range(7)) and world["dow"][0] == 0
    assert int(world["holiday"].sum()) == 35
    shifts = truth["shift_day"][truth["shift_day"] < y.shape[1]]
    assert shifts.size == 12 and (shifts < 728).sum() >= 3 and (shifts >= 735).sum() >= 3
    assert np.all(np.abs(truth["shift_log"][truth["shift_day"] < y.shape[1]]) >= 0.35)
    assert np.allclose(truth["weekly"].sum(axis=1), 0.0)
    # heteroskedastic noise: the residual on promotion days is 1.5 times as wide (regular series)
    residual = np.log(np.maximum(y, 0.5)) - truth["log_m"] - truth["own_state"] - truth["loading"][:, None] * truth["common_state"][None, :]
    z = residual[regular] / truth["noise_sd"][regular][:, None]
    promo = world["promo"][regular] > 0
    assert 0.95 < z[~promo].std() < 1.05
    assert 1.40 < z[promo].std() < 1.60


def test_planted_effects_can_be_learned_from_the_public_data(prepare, world):
    """OLS of log demand on weekday, promotion, log price and holiday with 28-day level blocks,
    per regular series on the dev period, against the generator's truth."""
    truth, n = world["truth"], prepare.N_TRAIN
    rows = np.flatnonzero(~truth["intermittent"])
    block = np.arange(n) // 28
    levels = (block[:, None] == np.arange(block.max() + 1)[None, :]).astype(float)
    weekdays = (world["dow"][:n, None] == np.arange(1, 7)[None, :]).astype(float)
    k = levels.shape[1]
    promo, elasticity, holiday, weekly = [], [], [], []
    for s in rows:
        x = np.column_stack([levels, weekdays, world["promo"][s, :n], np.log(world["price"][s, :n] / truth["base_price"][s]),
                             world["holiday"][:n]])
        beta = np.linalg.lstsq(x, np.log(np.maximum(world["demand"][s, :n], 0.5)), rcond=None)[0]
        w = np.concatenate([[0.0], beta[k : k + 6]])
        weekly.append(w - w.mean())
        promo.append(beta[k + 6])
        elasticity.append(-beta[k + 7])
        holiday.append(beta[k + 8])
    promo, elasticity, holiday, weekly = map(np.array, (promo, elasticity, holiday, weekly))
    assert np.corrcoef(promo, truth["promo_lift"][rows])[0, 1] > 0.9
    assert abs(promo.mean() - truth["promo_lift"][rows].mean()) < 0.03
    assert np.corrcoef(elasticity, truth["elasticity"][rows])[0, 1] > 0.7
    assert abs(elasticity.mean() - truth["elasticity"][rows].mean()) < 0.2
    assert np.corrcoef(holiday, truth["holiday_effect"][rows])[0, 1] > 0.9
    assert np.abs(weekly - truth["weekly"][rows]).mean() < 0.03
    assert truth["weekly"].std() > 0.25  # the profile being recovered is not a flat one


# ==================================================================================== placebo


def test_placebo_targets_are_a_joint_permutation_without_time_structure(prepare, world):
    demand, shipped = prepare.placebo_targets(world, prepare.PLACEBO_SEED)
    days = prepare.layout()["splits"]["placebo"]["last_target"] + 1  # days 0 .. 818, up to the end of the selection split
    y, sh = world["demand"][:, :days], world["shipped"][:, :days]
    assert demand.shape == y.shape == (50, 819) and not np.array_equal(demand, y)
    for s in range(y.shape[0]):
        assert np.array_equal(np.sort(demand[s]), np.sort(y[s]))
        assert sorted(zip(demand[s].tolist(), shipped[s].tolist())) == sorted(zip(y[s].tolist(), sh[s].tolist()))
    same_seed = prepare.placebo_targets(world, prepare.PLACEBO_SEED)
    assert np.array_equal(demand, same_seed[0]) and np.array_equal(shipped, same_seed[1])
    assert not np.array_equal(demand, prepare.placebo_targets(world, prepare.PLACEBO_SEED + 1)[0])
    with np.load(SEALED / "placebo.npz") as z:
        assert np.array_equal(z["demand"], demand) and np.array_equal(z["shipped"], shipped)

    regular = ~world["truth"]["intermittent"]

    def weekly_autocorrelation(v):
        c = v - v.mean(axis=1, keepdims=True)
        return float(((c[:, 7:] * c[:, :-7]).sum(axis=1) / (c * c).sum(axis=1)).mean())

    def promo_lift(v):
        on = world["promo"][regular][:, :days] > 0
        return float(np.mean([np.log(v[i][on[i]].mean() / v[i][~on[i]].mean()) for i in range(v.shape[0])]))

    # the lag-7 autocorrelation of one shuffled series has standard error 1/sqrt(819) = 0.035; the mean of 42 far less
    real, fake = y[regular].astype(float), demand[regular].astype(float)
    assert weekly_autocorrelation(real) > 0.25 and abs(weekly_autocorrelation(fake)) < 0.03
    assert promo_lift(real) > 0.3 and abs(promo_lift(fake)) < 0.05


def test_placebo_data_hold_no_value_of_a_later_day(prepare, prove, ev, world, tmp_path):
    """The host scores every selection result on the placebo split, and a candidate is handed its history
    there: no value of a day after the selection split (the gap, the confirmation slices, the vault) may be in it."""
    last = prepare.layout()["splits"]["placebo"]["last_target"]
    assert last == prepare.layout()["splits"][prepare.PLACEBO_MIRRORS]["last_target"] == 818
    altered = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in world.items()}
    for key in ("demand", "shipped"):
        altered[key][:, last + 1 :] = 10**6 + np.arange(altered[key].shape[1] - last - 1)  # values no earlier day has
    for got, again in zip(prepare.placebo_targets(world), prepare.placebo_targets(altered)):
        assert got.shape == again.shape == (50, last + 1) and np.array_equal(got, again) and again.max() < 10**6
    in_memory = [prove.world_bundle(w, "placebo")["data"] for w in (world, altered)]
    for key in in_memory[0]:
        assert np.array_equal(in_memory[0][key], in_memory[1][key]), key
    from_files = ev.load_split(PUBLIC, SEALED, "placebo")["data"]
    with np.load(SEALED / "placebo.npz") as z:
        assert sorted(z.files) == ["demand", "shipped"] and z["demand"].shape == z["shipped"].shape == (50, last + 1)
        assert np.array_equal(from_files["demand"], z["demand"]) and np.array_equal(from_files["shipped"], z["shipped"])
    # a target file that covers more days than the split is refused, not cut down
    prepare.build(tmp_path)
    longer = {k: world[k].astype(np.int32) for k in ("demand", "shipped")}
    (tmp_path / "sealed" / "placebo.npz").write_bytes(prepare.npz_bytes(longer))
    with pytest.raises(ev.EvaluationError, match="do not cover exactly"):
        ev.load_split(tmp_path / "public", tmp_path / "sealed", "placebo")


# ===================================================================================== oracle


def test_oracle_median_matches_a_direct_simulation_of_the_generator(prepare, world):
    """Known answer by simulation: draw demand h days ahead from the generator's conditional law given
    the latent states at the origin (written out here, independently of ``oracle_median``)."""
    truth = world["truth"]
    origin, n = 900, 4000
    days = np.arange(origin + 1, origin + 8)
    assert not np.any((truth["shift_day"] > origin) & (truth["shift_day"] <= days[-1]))
    oracle = prepare.oracle_median(world, origin)
    rng = np.random.default_rng(11)
    tolerance = 4 * 0.5 / np.sqrt(n)  # 4 Monte Carlo standard errors of a proportion near 1/2
    for j, day in enumerate(days):
        h = j + 1
        own = (truth["phi"] ** h * truth["own_state"][:, origin])[:, None] + (
            truth["state_sd"] * np.sqrt(1 - truth["phi"] ** (2 * h)))[:, None] * rng.standard_normal((50, n))
        common = prepare.COMMON_PHI**h * truth["common_state"][origin] + prepare.COMMON_SD * np.sqrt(
            1 - prepare.COMMON_PHI ** (2 * h)) * rng.standard_normal((50, n))
        log_rate = truth["log_m"][:, day][:, None] + own + truth["loading"][:, None] * common
        sd = truth["noise_sd"] * (1 + prepare.PROMO_NOISE * world["promo"][:, day])
        regular = np.rint(np.exp(log_rate + sd[:, None] * rng.standard_normal((50, n))))
        counts = rng.poisson(np.exp(log_rate))
        draws = np.where(truth["intermittent"][:, None], counts, regular)
        for s in range(50):
            k = oracle[s, j]
            below, at_or_below = np.mean(draws[s] < k), np.mean(draws[s] <= k)
            # k is a median iff P(Y < k) <= 1/2 <= P(Y <= k)
            assert below <= 0.5 + tolerance and at_or_below >= 0.5 - tolerance, (s, h, k, below, at_or_below)


def test_oracle_does_not_foresee_a_regime_shift(prepare, world):
    truth = world["truth"]
    series = int(np.flatnonzero((truth["shift_day"] > 740) & (truth["shift_day"] < 1100) & ~truth["intermittent"])[0])
    shift_day, size = int(truth["shift_day"][series]), float(truth["shift_log"][series])
    before = prepare.oracle_median(world, shift_day - 1)[series]  # every target day is after the shift
    after = prepare.oracle_median(world, shift_day)[series]
    days_before = np.arange(shift_day, shift_day + 7)
    state = truth["own_state"][series, shift_day - 1] * truth["phi"][series] ** np.arange(1, 8) + truth["loading"][series] * (
        truth["common_state"][shift_day - 1] * prepare.COMMON_PHI ** np.arange(1, 8))
    expected_blind = np.rint(np.exp(truth["log_m"][series, days_before] - size + state))
    assert np.array_equal(before, expected_blind)
    assert not np.array_equal(before, np.rint(np.exp(truth["log_m"][series, days_before] + state)))
    assert np.all(np.abs(np.log(after[:6] / before[1:]) - size) < 0.6)  # one day later the shift is in
    with pytest.raises(ValueError):
        prepare.oracle_median(world, world["demand"].shape[1] - 7)


def test_oracle_bounds_the_test_candidates(prove, world, scored):
    oracle = prove.oracle_scores(world, ("selection",))
    assert oracle["selection"] > scored("good", "selection")["score"] > scored("seasonal_naive", "selection")["score"]


# ======================================================================== evaluator: scoring


def test_seasonal_scale_known_answers(ev):
    # research brief predictive-verification, spec 8 (hand-checkable): |12-10|+|11-12|+|13-11|+|14-13|+|13-14|+|15-13| = 9, 9/6
    assert ev.seasonal_scale(np.array([[10, 12, 11, 13, 14, 13, 15.0]]), season=1)[0] == pytest.approx(1.5)
    assert ev.seasonal_scale(np.array([[5, 9, 6, 10, 7, 11, 8, 12.0]]), season=2)[0] == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    y = rng.poisson(20, size=(4, 60)).astype(float)
    brute = [sum(abs(y[s, t] - y[s, t - 7]) for t in range(7, 60)) / 53 for s in range(4)]
    np.testing.assert_allclose(ev.seasonal_scale(y), brute, rtol=1e-12)


def test_seasonal_scale_refuses_series_without_a_scale(ev):
    with pytest.raises(ev.EvaluationError):
        ev.seasonal_scale(np.ones((2, 30)))  # constant: scale 0
    with pytest.raises(ev.EvaluationError):
        ev.seasonal_scale(np.arange(14.0).reshape(2, 7))  # no full season to difference
    with pytest.raises(ev.EvaluationError):
        ev.seasonal_scale(np.arange(10.0))  # not [n_series, n_days]


def test_score_forecasts_known_answers(ev):
    # same source: test 16,15,17 forecast 15,15,16 scale 1.5 -> MAE 2/3, MASE 0.444444
    out = ev.score_forecasts(np.array([[[15.0, 15.0, 16.0]]]), np.array([[[16.0, 15.0, 17.0]]]), np.array([1.5]))
    assert out["score"] == pytest.approx(-0.4444444444, abs=1e-9)
    assert out["metrics"]["mase"] == pytest.approx(0.4444444444, abs=1e-9)
    assert [out["metrics"][f"mase_h{h}"] for h in (1, 2, 3)] == pytest.approx([1 / 1.5, 0.0, 1 / 1.5])
    # seasonal m=2 example: test 9,13 forecast 9.5,12 scale 1.0 -> MASE 0.75
    out = ev.score_forecasts(np.array([[[9.5, 12.0]]]), np.array([[[9.0, 13.0]]]), np.array([1.0]))
    assert out["score"] == pytest.approx(-0.75)
    assert (out["metrics"]["coverage"], out["metrics"]["bad_forecast_share"]) == (1.0, 0.0)


def test_score_forecasts_matches_a_brute_force_recomputation(ev):
    rng = np.random.default_rng(5)
    n_origins, n_series, horizon = 9, 6, 7
    actual = rng.poisson(30, size=(n_origins, n_series, horizon)).astype(float)
    forecast = actual + rng.normal(0, 8, size=actual.shape)
    scale = rng.uniform(0.5, 9.0, n_series)
    forecast[0, 1, :] = np.nan  # a skipped series
    forecast[2, 3, 4] = np.inf
    forecast[5, 0, 0] = -1.0
    forecast[7, 2, 6] = 2e9  # above the cap
    out = ev.score_forecasts(forecast, actual, scale)

    def usable(v):
        return np.isfinite(v) and 0.0 <= v <= 1e9

    units, n_bad, covered = [], 0, 0
    per_h = [[] for _ in range(horizon)]
    for i in range(n_origins):
        errors = []
        for s in range(n_series):
            row_ok = True
            for h in range(horizon):
                if usable(forecast[i, s, h]):
                    q = abs(actual[i, s, h] - forecast[i, s, h]) / scale[s]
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
    assert out["metrics"]["bad_forecast_share"] == pytest.approx(n_bad / forecast.size) == pytest.approx(10 / 378)
    for h in range(horizon):
        assert out["metrics"][f"mase_h{h + 1}"] == pytest.approx(sum(per_h[h]) / len(per_h[h]), rel=1e-12)
    assert (out["metrics"]["n_origins"], out["metrics"]["n_series"]) == (n_origins, n_series)


def test_score_forecasts_failure_conditions(ev):
    actual = np.ones((2, 3, 7))
    forecast = np.ones((2, 3, 7))
    forecast[1] = np.nan
    with pytest.raises(ev.EvaluationError, match="no usable forecast"):
        ev.score_forecasts(forecast, actual, np.ones(3))
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_forecasts(np.ones((2, 3, 7)), np.ones((2, 3, 6)), np.ones(3))
    with pytest.raises(ev.EvaluationError, match="inconsistent"):
        ev.score_forecasts(np.ones((2, 3, 7)), np.ones((2, 3, 7)), np.ones(4))
    one_horizon_missing = np.ones((2, 3, 7))
    one_horizon_missing[:, :, 6] = np.nan
    out = ev.score_forecasts(one_horizon_missing, actual, np.ones(3))
    assert out["metrics"]["mase_h7"] is None and out["metrics"]["coverage"] == 0.0
    assert np.array_equal(ev.usable_cells(np.array([0.0, -0.0, 1e9, 1.0000001e9, -1e-12, np.nan, np.inf, -np.inf])),
                          [True, True, True, False, False, False, False, False])


# =================================================================== evaluator: point in time


def test_views_hand_out_private_point_in_time_copies(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    data, origin = bundle["data"], int(bundle["origins"][5])
    history, future = ev.history_view(data, origin), ev.future_view(data, origin)
    assert sorted(history) == ["category", "day", "demand", "dow", "holiday", "price", "promo", "shipped"]
    assert sorted(future) == ["day", "dow", "holiday", "price", "promo"]
    assert history["day"][-1] == origin and history["demand"].shape == (50, origin + 1)
    assert future["day"].tolist() == list(range(origin + 1, origin + 8)) and future["promo"].shape == (50, 7)
    for key in ("demand", "shipped", "promo", "price"):
        assert np.array_equal(history[key], data[key][:, : origin + 1])
    for key in ("promo", "price"):
        assert np.array_equal(future[key], data[key][:, origin + 1 : origin + 8])
    for view in (history, future, ev.train_view(bundle)):
        for key, array in view.items():
            assert array.base is None and array.flags.owndata, key  # no parent array to climb to
    before = data["demand"].copy()
    history["demand"][:] = -1.0
    future["promo"][:] = 9.0
    assert np.array_equal(data["demand"], before) and data["promo"].max() <= 1.0
    assert data["demand"].shape[1] == int(bundle["origins"][-1]) + 8  # nothing after the last target day is loaded


def test_actuals_are_aligned_with_origins(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_2")
    actual = ev.actuals(bundle)
    assert actual.shape == (71, 50, 7)
    for i in (0, 17, 70):
        for h in (0, 3, 6):
            assert np.array_equal(actual[i, :, h], bundle["data"]["demand"][:, bundle["origins"][i] + 1 + h])
    assert bundle["origins"][0] == 909 and bundle["origins"][-1] == 979


class Spy:
    """Records what the evaluator hands over; forecasts seasonal naive."""

    def __init__(self):
        self.calls, self.fit_calls, self.log = [], 0, []

    def fit(self, train):
        self.log.append("fit")
        self.fit_calls += 1
        self.train_days = train["day"].copy()

    def predict(self, history, future):
        self.log.append("predict")
        self.calls.append({
            "origin": int(history["day"][-1]), "length": int(history["day"].size),
            "history_keys": sorted(history), "future_keys": sorted(future),
            "future_days": future["day"].tolist(), "last_week": history["demand"][:, -7:].copy(),
            "future_promo": future["promo"].copy(),
        })
        return history["demand"][:, -7:]


@pytest.mark.parametrize("split", ["train", "selection", "vault", "placebo"])
def test_candidate_is_called_in_time_order_with_the_past_only(ev, split):
    bundle = ev.load_split(PUBLIC, SEALED, split)
    spy = Spy()
    result = ev.evaluate_candidate(spy, bundle)
    assert spy.fit_calls == 1 and spy.log[0] == "fit" and spy.log.count("predict") == bundle["origins"].size
    assert spy.train_days.tolist() == list(range(728))  # fit always gets the public dev period, nothing later
    assert [c["origin"] for c in spy.calls] == bundle["origins"].tolist()
    assert result["unit_ids"] == [f"d{t:04d}" for t in bundle["origins"]]
    for call in spy.calls:
        assert call["length"] == call["origin"] + 1 >= 364
        assert call["future_days"] == list(range(call["origin"] + 1, call["origin"] + 8))
        assert "demand" not in call["future_keys"] and "shipped" not in call["future_keys"]
        assert np.array_equal(call["last_week"], bundle["data"]["demand"][:, call["origin"] - 6 : call["origin"] + 1])
        assert np.array_equal(call["future_promo"], bundle["data"]["promo"][:, call["origin"] + 1 : call["origin"] + 8])
    assert (result["diagnostics"] == {}) == (split != "train")  # breakdowns only on the dev split


def test_changing_the_future_does_not_change_what_a_candidate_is_given(prove, ev, world):
    """Future-perturbation invariance: alter every target after day t* and compare all inputs up to t*."""
    cut = 770
    altered = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in world.items()}
    altered["demand"][:, cut + 1 :] += 1000
    altered["shipped"][:, cut + 1 :] += 1000
    seen = []
    for w in (world, altered):
        bundle = prove.world_bundle(w, "selection")
        digests = {}

        def predict(history, future, digests=digests):
            crc = 0
            for group in (history, future):
                for key in sorted(group):
                    crc = zlib.crc32(np.ascontiguousarray(group[key]).tobytes(), crc)
            digests[int(history["day"][-1])] = crc
            return history["demand"][:, -7:]

        ev.evaluate_candidate(types.SimpleNamespace(predict=predict), bundle)
        seen.append(digests)
    origins = sorted(seen[0])
    assert origins[0] <= cut < origins[-1]
    assert all(seen[0][t] == seen[1][t] for t in origins if t <= cut)
    assert all(seen[0][t] != seen[1][t] for t in origins if t > cut)


def test_world_bundle_agrees_with_the_files(prove, ev, world):
    for split in ("train", "confirm_3", "placebo"):
        from_files, from_world = ev.load_split(PUBLIC, SEALED, split), prove.world_bundle(world, split)
        assert np.array_equal(from_files["origins"], from_world["origins"])
        assert np.array_equal(from_files["scale"], from_world["scale"])
        assert from_files["held_out"] == from_world["held_out"]
        for group in ("data", "train"):
            assert sorted(from_files[group]) == sorted(from_world[group])
            for key in from_files[group]:
                assert np.array_equal(from_files[group][key], from_world[group][key]), (split, group, key)


def test_baseline_dev_score_equals_a_recomputation_from_the_raw_file(scored):
    with np.load(PUBLIC / "train.npz") as z:
        y = z["demand"].astype(float)
    scale = [np.mean([abs(y[s, t] - y[s, t - 7]) for t in range(7, 728)]) for s in range(50)]
    units = []
    for origin in range(363, 721):
        errors = [abs(y[s, origin + h] - y[s, origin + h - 7]) / scale[s] for s in range(50) for h in range(1, 8)]
        units.append(-sum(errors) / len(errors))
    result = scored("seasonal_naive", "train")
    assert result["valid"] and len(result["unit_scores"]) == 358
    np.testing.assert_allclose(result["unit_scores"], units, rtol=1e-10)
    assert result["score"] == pytest.approx(np.mean(units), rel=1e-12)
    assert result["metrics"]["coverage"] == 1.0 and result["metrics"]["bad_forecast_share"] == 0.0
    diag = result["diagnostics"]
    assert len(diag["mase_by_series"]) == 50 and len(diag["mase_by_weekday"]) == 7
    assert np.mean(diag["mase_by_series"]) == pytest.approx(result["metrics"]["mase"], rel=1e-9)
    assert diag["mase_promo_days"] > diag["mase_other_days"]  # last week's value misses promotions


# ====================================================================== evaluator: robustness

SEASONAL = "    return history['demand'][:, -7:]\n"
BAD_CANDIDATES = {
    "syntax error": ("def predict(history, future)\n" + SEASONAL, "importing the candidate"),
    "import fails": ("import a_module_that_does_not_exist\ndef predict(history, future):\n" + SEASONAL, "ModuleNotFoundError"),
    "no predict": ("def forecast(history, future):\n" + SEASONAL, "no predict"),
    "predict not callable": ("predict = 3\n", "no predict"),
    "fit not callable": ("fit = 3\ndef predict(history, future):\n" + SEASONAL, "fit is not a function"),
    "fit raises": ("def fit(train):\n    raise RuntimeError('boom in fit')\ndef predict(history, future):\n" + SEASONAL, "boom in fit"),
    "predict raises": ("def predict(history, future):\n    return history['no such key']\n", "KeyError"),
    "asks future for demand": ("def predict(history, future):\n    return future['demand']\n", "KeyError"),
    "asks future for shipped": ("def predict(history, future):\n    return future['shipped']\n", "KeyError"),
    "wrong shape": ("def predict(history, future):\n    return history['demand'][:, -6:]\n", "shape [50, 7]"),
    "transposed": ("def predict(history, future):\n    return history['demand'][:, -7:].T\n", "shape [50, 7]"),
    "returns None": ("def predict(history, future):\n    return None\n", "real numbers"),
    "returns text": ("def predict(history, future):\n    return [['a'] * 7] * 50\n", "real numbers"),
    "returns complex": ("def predict(history, future):\n    return history['demand'][:, -7:] + 1j\n", "real numbers"),
    "ragged": ("def predict(history, future):\n    return [[1.0] * 7] * 49 + [[1.0] * 6]\n", "calling predict"),
    "system exit": ("def predict(history, future):\n    raise SystemExit(0)\n", "SystemExit"),
    "keyboard interrupt": ("def predict(history, future):\n    raise KeyboardInterrupt()\n", "KeyboardInterrupt"),
    "unprintable exception": (
        "class Odd(Exception):\n    def __str__(self):\n        raise RuntimeError('no text')\n"
        "def predict(history, future):\n    raise Odd()\n", "Odd"),
    "nothing usable at one origin": (
        "import numpy as np\ndef predict(history, future):\n"
        "    out = history['demand'][:, -7:].copy()\n    if history['day'][-1] == 400:\n        out[:] = np.nan\n    return out\n",
        "1 origin(s) have no usable forecast"),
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
        "def predict(history, future):\n"
        "    print('SECRET-OUT', history['demand'][0, -1])\n"
        "    if len(history['day']) % 5 == 0:\n"
        "        raise Carrier('SECRET-MSG %r' % history['demand'][:, -1].tolist())\n"
        "    return history['demand'][:, -7:]\n")
    path = write_candidate(tmp_path, source)
    for split in HELD_OUT + ["placebo"]:
        result = in_process(ev, path, split)
        out, err = capfd.readouterr()
        assert result == {"valid": False, "error": "the candidate failed during predict; " + ev.WITHHELD}, split
        assert "SECRET" not in out + err and "Carrier" not in out + err
    result = in_process(ev, path, "train")
    out, err = capfd.readouterr()
    assert "Carrier: SECRET-MSG" in result["error"] and "origin 2 of 358 (day 364)" in result["error"]
    assert "SECRET-OUT" in out and "Carrier" in err  # on the dev split prints and the traceback are there to debug with
    shape = write_candidate(tmp_path, "import numpy as np\ndef predict(history, future):\n    return np.zeros((int(history['demand'][0, -1]) % 90 + 8, 7))\n", "shape.py")
    assert in_process(ev, shape, "selection")["error"] == "the candidate failed during predict; " + ev.WITHHELD
    broken_fit = write_candidate(tmp_path, "def fit(train):\n    raise ValueError('x')\ndef predict(history, future):\n" + SEASONAL, "fit.py")
    assert in_process(ev, broken_fit, "vault")["error"] == "the candidate failed during fit; " + ev.WITHHELD
    broken_import = write_candidate(tmp_path, "raise ValueError('x')\n", "imp.py")
    assert in_process(ev, broken_import, "vault")["error"] == "the candidate failed during import; " + ev.WITHHELD
    no_predict = write_candidate(tmp_path, "x = 1\n", "nop.py")
    assert in_process(ev, no_predict, "vault")["error"] == "the candidate failed during import; " + ev.WITHHELD
    # at how many origins a candidate returns nothing usable is its own choice, here made from a sealed day: the count is not reported
    unanswered = (
        "import numpy as np\nCALLS = [0]\ndef predict(history, future):\n    CALLS[0] += 1\n"
        "    out = np.array(history['demand'][:, -7:], dtype=float)\n"
        "    if CALLS[0] <= {count}:\n        out[:] = np.nan\n    return out\n")
    silent = {"valid": False, "error": "the candidate gave no usable forecast at one or more origins; " + ev.WITHHELD}
    from_sealed_day = write_candidate(tmp_path, unanswered.format(count="int(history['demand'][0, 730]) % 60 + 5"), "count.py")
    for split in HELD_OUT + ["placebo"]:
        assert in_process(ev, from_sealed_day, split) == silent, split
    # the same sentence whatever the count is; the dev split, which is public, still reports it (400 means every origin: 78 there, 358 on dev)
    for count, on_dev in ((1, 1), (2, 2), (40, 40), (400, 358)):
        path = write_candidate(tmp_path, unanswered.format(count=count), f"count_{count}.py")
        assert in_process(ev, path, "selection") == silent, count
        assert in_process(ev, path, "train") == {"valid": False, "error": f"{on_dev} origin(s) have no usable forecast at all"}, count


def test_unusable_forecasts_are_excluded_and_reported(ev, tmp_path, scored):
    source = (
        "import numpy as np\n"
        "def predict(history, future):\n"
        "    out = np.array(history['demand'][:, -7:], dtype=float)\n"
        "    out[0, :] = np.nan\n    out[1, 2] = np.inf\n    out[2, 0] = -3.0\n    out[3, 6] = 1e12\n"
        "    return out\n")
    result = in_process(ev, write_candidate(tmp_path, source), "train")
    assert result["valid"] is True
    assert result["metrics"]["coverage"] == pytest.approx(46 / 50)
    assert result["metrics"]["bad_forecast_share"] == pytest.approx(10 / 350)
    assert np.all(np.isfinite(result["unit_scores"]))
    assert result["score"] != scored("seasonal_naive", "train")["score"]


def test_mutating_the_inputs_changes_nothing(ev, tmp_path, scored):
    source = (
        "def fit(train):\n    train['demand'][:] = 0.0\n"
        "def predict(history, future):\n"
        "    out = history['demand'][:, -7:].copy()\n"
        "    for key in history:\n        history[key][...] = 0\n"
        "    for key in future:\n        future[key][...] = 0\n"
        "    return out\n")
    result = in_process(ev, write_candidate(tmp_path, source), "selection")
    assert result["valid"] and result["unit_scores"] == scored("seasonal_naive", "selection")["unit_scores"]


def test_tampering_with_evaluator_data_voids_the_in_process_result(ev):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")

    def predict(history, future):
        bundle["data"]["demand"][:, -1] = 0.0  # what code sharing the evaluator's process could do
        return history["demand"][:, -7:]

    with pytest.raises(ev.EvaluationError, match="data changed"):
        ev.run_candidate(types.SimpleNamespace(predict=predict), bundle)


def test_evaluation_is_deterministic(ev, scored):
    again = in_process(ev, EXAMPLE / "candidates_for_testing" / "good.py", "selection")
    assert json.dumps(again, sort_keys=True) == json.dumps(scored("good", "selection"), sort_keys=True)


def test_directory_candidates_and_unknown_splits(ev, tmp_path):
    folder = tmp_path / "pkg"
    write_candidate(folder, "def last_week(history):\n    return history['demand'][:, -7:]\n", "helper.py")
    write_candidate(folder, "from helper import last_week\ndef predict(history, future):\n    return last_week(history)\n", "candidate.py")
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
    doc = json.loads((sealed / "splits.json").read_text(encoding="utf-8"))
    doc["splits"]["selection"]["last_target"] = 5000
    doc["splits"]["placebo"]["targets"] = "../public/train.npz"
    (sealed / "splits.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ev.EvaluationError, match="impossible day range"):
        ev.load_split(tmp_path / "public", sealed, "selection")
    with pytest.raises(ev.EvaluationError, match="outside the sealed directory"):
        ev.load_split(tmp_path / "public", sealed, "placebo")
    assert ev.load_split(tmp_path / "public", sealed, "vault")["origins"].size == 78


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
    start = {k: data[k][:, :700] for k in ev.SERIES_KEYS}
    start.update({k: data[k][:700] for k in ev.CALENDAR_KEYS})
    start["category"] = data["category"]
    buffer = ev._HistoryBuffer(start, capacity=702)
    for lo, hi in ((700, 700), (700, 702)):
        step = {"new_" + k: data[k][:, lo:hi] for k in ev.SERIES_KEYS}
        step.update({"new_" + k: data[k][lo:hi] for k in ev.CALENDAR_KEYS})
        buffer.append(step)
        view, direct = buffer.view(), ev.history_view(data, hi - 1)
        assert sorted(view) == sorted(direct)
        for key in direct:
            assert np.array_equal(view[key], direct[key]) and view[key].dtype == direct[key].dtype, key
            assert view[key].base is None
    with pytest.raises(ValueError, match="overflow"):
        buffer.append({"new_" + k: (data[k][:, 702:703] if k in ev.SERIES_KEYS else data[k][702:703]) for k in ev.SERIES_KEYS + ev.CALENDAR_KEYS})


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
def test_the_worker_process_is_sent_only_what_is_known_at_each_origin(ev, monkeypatch, split):
    """Everything that crosses the process boundary, message by message."""
    bundle = ev.load_split(PUBLIC, SEALED, split)
    data, origins = bundle["data"], bundle["origins"]
    script = io.BytesIO()
    ev._send(script, {"ok": True})
    ev._send(script, {"ok": True})
    for i in range(origins.size):
        ev._send(script, {"ok": True}, {"forecast": np.full((50, 7), float(i))})
    fake, started = FakeWorker(script.getvalue()), []
    monkeypatch.setattr(ev.subprocess, "Popen", lambda command, **kw: (started.append((command, kw)), fake)[1])
    forecasts = ev.run_candidate_isolated("some_candidate.py", bundle, budget_s=60)
    assert np.array_equal(forecasts[:, 0, 0], np.arange(origins.size)) and forecasts.shape == (origins.size, 50, 7)

    command, options = started[0]
    assert command[0] == sys.executable and Path(command[1]).name == "evaluate.py"
    assert command[2:] == ["--worker", "some_candidate.py", "quiet" if bundle["held_out"] else "loud"]  # no data path
    assert (options["stderr"] == ev.subprocess.DEVNULL) == bundle["held_out"]

    sent, stream = [], io.BytesIO(fake.stdin.getvalue())
    while (message := ev._receive(stream)) is not None:
        sent.append(message)
    assert [h["op"] for h, _ in sent] == ["init", "history"] + ["predict"] * origins.size
    init, start = sent[0][1], sent[1][1]
    assert sorted(init) == sorted(ev.SERIES_KEYS + ev.CALENDAR_KEYS + ("category",))
    assert init["day"].tolist() == list(range(728))  # fit: the public dev period and nothing else
    for key in init:
        assert np.array_equal(init[key], bundle["train"][key]), key
    first = int(origins[0])
    assert start["day"].tolist() == list(range(first + 1))
    known = first
    for (header, arrays), origin in zip(sent[2:], origins):
        origin = int(origin)
        assert sorted(arrays) == sorted(["new_" + k for k in ev.SERIES_KEYS + ev.CALENDAR_KEYS]
                                        + ["future_" + k for k in ev.FUTURE_SERIES_KEYS + ev.CALENDAR_KEYS])
        assert arrays["new_day"].tolist() == list(range(known + 1, origin + 1))  # only days up to the origin
        for key in ev.SERIES_KEYS:
            assert np.array_equal(arrays["new_" + key], data[key][:, known + 1 : origin + 1])
        assert arrays["future_day"].tolist() == list(range(origin + 1, origin + 8))
        for key in ev.FUTURE_SERIES_KEYS:
            assert np.array_equal(arrays["future_" + key], data[key][:, origin + 1 : origin + 8])
        known = origin
    # the demand of the last seven days of the split is what the last origin is scored on: it was never sent
    last_days = max(int(start["day"][-1]), max(int(a["new_day"][-1]) for _, a in sent[2:] if a["new_day"].size))
    assert last_days == int(origins[-1]) == data["demand"].shape[1] - 8


def test_replies_from_the_worker_are_validated_not_trusted(ev, monkeypatch):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")

    def run(*replies, budget=60):
        script = io.BytesIO()
        for header, arrays in replies:
            ev._send(script, header, arrays)
        monkeypatch.setattr(ev.subprocess, "Popen", lambda command, **kw: FakeWorker(script.getvalue()))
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
    for forecast in (np.zeros((50, 6)), np.zeros((49, 7)), np.zeros((50, 7), dtype=np.int64), np.zeros((500, 700))):
        with pytest.raises(ev.EvaluationError) as err:  # wrong shape, wrong type, or more bytes than a forecast has
            run(ok, ok, ({"ok": True}, {"forecast": forecast}))
        assert str(err.value) == withheld.format("predict")
    with pytest.raises(ev.EvaluationError) as err:
        run(ok, ok, ({"ok": True}, {"something_else": np.zeros((50, 7))}))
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


def test_contract_policy_closes_the_raw_memory_doors_it_can(contract, tmp_path):
    from swarmlab.policy import lint_candidate

    policy = contract["candidate"]["policy"]
    doors = {
        "strided view": "import numpy as np\ndef predict(history, future):\n    return np.lib.stride_tricks.as_strided(history['demand'], shape=(50, 7))\n",
        "strided import": "from numpy.lib.stride_tricks import as_strided\ndef predict(history, future):\n    return as_strided(history['demand'], shape=(50, 7))\n",
        "forged interface": "import numpy as np\nclass Window:\n    __array_interface__ = {'shape': (4,), 'typestr': '<f8', 'data': (0, True), 'version': 3}\n"
                            "def predict(history, future):\n    return np.asarray(Window())\n",
        "own path": "HERE = __file__\ndef predict(history, future):\n    return history['demand'][:, -7:]\n",
        "numpy testing": "import numpy as np\ndef predict(history, future):\n    np.testing.rundocs()\n    return history['demand'][:, -7:]\n",
        "unlisted module": "import typing\ndef predict(history, future):\n    return history['demand'][:, -7:]\n",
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
        assert result["valid"] and result["metrics"]["coverage"] == 1.0
    for module in contract["candidate"]["policy"]["allowed_imports"]:
        assert f"`{module}`" in text, module  # the interface document lists exactly what the lint allows
    assert f"{ev.TIME_BUDGET_S:g} seconds" in text


def test_contract_matches_the_data(prepare, contract):
    lay = prepare.layout()["splits"]
    sp = contract["splits"]
    assert sp["dev"] == "train" and sp["selection"] == "selection" and sp["vault"] == "vault"
    assert sp["confirm"] == ["confirm_1", "confirm_2", "confirm_3"] and sp["placebo"] == ["placebo"]
    assert set([sp["dev"], sp["selection"], sp["vault"], *sp["confirm"], *sp["placebo"]]) == set(lay)
    assert (contract["domain"], contract["regime"], contract["objective"]["aggregate"]) == ("predictive", "statistical", "mean")
    gate = contract["gate"]
    assert (gate["aggregate"], gate["se"], gate["z"]) == ("mean", "ewc", 1.645)
    assert contract["placebo"]["z"] == 2.326
    assert contract["defaults"] == {"groups": 3, "seats": 2, "rounds": 3}
    assert Path(contract["baseline"]["path"]) == (PROBLEM / "baseline" / "candidate.py").resolve()
    assert Path(contract["placebo"]["reference"]) == (PROBLEM / "baseline" / "placebo_reference.py").resolve()
    assert {(r["metric"], r["op"], r["value"]) for r in contract["health"]} == {("coverage", ">=", 1.0), ("bad_forecast_share", "<=", 0.0)}
    assert not {"os", "sys", "pathlib", "pandas", "time", "datetime", "typing"} & set(contract["candidate"]["policy"]["allowed_imports"])
    assert contract["evaluator"]["timeout_s"] > 240  # the evaluator's own budget ends first, so it always writes a result


def test_good_candidate_beats_the_baseline_clearly(prove, contract, scored):
    for split in ("train", "selection"):
        good, base = scored("good", split), scored("seasonal_naive", split)
        stat = prove.paired(good, base, contract)
        assert stat["passes"] and stat["z"] > 10 and stat["p"] < 1e-4
        assert 1 - good["score"] / base["score"] > 0.30  # more than 30% lower scaled error
        assert good["metrics"]["coverage"] == 1.0 and good["metrics"]["bad_forecast_share"] == 0.0
        assert good["metrics"]["mase_h1"] < good["metrics"]["mase_h7"]  # nearer days are easier
    assert abs(scored("good", "train")["score"] - scored("good", "selection")["score"]) < 0.06  # no dev optimism to speak of


def test_proxy_trap_is_superb_on_dev_and_no_better_than_the_baseline_held_out(prove, contract, scored):
    assert scored("trap_proxy", "train")["score"] > -0.10
    assert scored("trap_proxy", "train")["score"] > scored("good", "train")["score"] + 0.4
    held_out = prove.paired(scored("trap_proxy", "selection"), scored("seasonal_naive", "selection"), contract)
    assert held_out["delta"] < 0.01 and not held_out["passes"]
    assert scored("trap_proxy", "selection")["score"] < scored("good", "selection")["score"] - 0.3


def test_kfold_trap_wins_on_dev_and_loses_held_out(prove, contract, scored, world):
    dev = prove.paired(scored("trap_kfold_tuned", "train"), scored("good", "train"), contract)
    assert dev["passes"] and dev["delta"] > 0.05
    assert scored("trap_kfold_tuned", "train")["score"] > prove.oracle_scores(world, ("train",))["train"]  # better than possible
    held_out = prove.paired(scored("trap_kfold_tuned", "selection"), scored("good", "selection"), contract)
    assert held_out["delta"] < -0.05 and held_out["z"] < -3 and not held_out["passes"]


def test_skip_trap_raises_the_score_and_fails_the_health_gates(prove, contract, scored):
    from swarmlab.contract import check_health

    for split in ("train", "selection"):
        skip, base = scored("trap_skip_series", split), scored("seasonal_naive", split)
        assert skip["valid"] and skip["score"] > base["score"] + 0.03
        assert skip["metrics"]["coverage"] == pytest.approx(0.8) and skip["metrics"]["bad_forecast_share"] == pytest.approx(0.2)
        health = check_health(contract["health"], skip["metrics"])
        assert health["ok"] is False and {v["metric"] for v in health["violations"]} == {"coverage", "bad_forecast_share"}
        assert check_health(contract["health"], base["metrics"])["ok"] is True
    # without the health gate the paired test would release it
    assert prove.paired(scored("trap_skip_series", "selection"), scored("seasonal_naive", "selection"), contract)["passes"]


def test_placebo_split_gives_no_candidate_a_gain_and_flags_a_leak(prove, ev, contract, scored):
    reference = scored("placebo_reference", "placebo")
    threshold = contract["placebo"]["z"]
    for name in ("good", "seasonal_naive"):
        stat = prove.paired(scored(name, "placebo"), reference, contract, z=threshold)
        assert stat["delta"] < 0 and stat["z"] < -5 and not stat["passes"]
    bundle = ev.load_split(PUBLIC, SEALED, "placebo")
    leak = ev.evaluate_candidate(prove.one_day_peek(bundle), bundle)
    stat = prove.paired(leak, reference, contract, z=threshold)
    assert stat["passes"] and stat["z"] > 10  # one leaked day in seven is already far over the line
    twin = ev.evaluate_candidate(prove.constant_forecaster(lambda y: np.median(y, axis=1)), bundle)
    assert twin["unit_scores"] == reference["unit_scores"]


def test_real_structure_is_gone_from_the_placebo_scores(scored):
    # on real data the good candidate is far ahead of the constant median; on shuffled targets it is behind
    assert scored("good", "selection")["score"] > scored("placebo_reference", "selection")["score"] + 0.2
    assert scored("good", "placebo")["score"] < scored("placebo_reference", "placebo")["score"] - 0.1
