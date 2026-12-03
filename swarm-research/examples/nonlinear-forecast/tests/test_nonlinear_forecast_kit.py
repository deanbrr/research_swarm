"""The nonlinear-forecast example beyond one process: the worker, the command line, the proof script and its studies.

Tests that start Python processes (an evaluation is an evaluator plus the worker it launches) or
run a study on a fresh world are marked ``slow``.  The run through the kit itself is in
``test_nonlinear_forecast_e2e.py``.

Known answers that do not come from the code under test:

* the 5% one-sided point of Student-t with 7 degrees of freedom is 1.8946 (tables); 7 is
  floor(0.4 * 78^(2/3)), the kit's number of cosine terms for 78 units without persistence.
* a mirror pair and a switching pair are exact nulls by symmetry: flipping the sign of the
  perturbation, or of the schedule, swaps the two forecasters.
* a schedule that changes side with probability q has spells of 1/q origins on average (geometric).
* the dev score of the last-value forecast is recomputed with loops in ``test_nonlinear_forecast.py``;
  here it is only compared across the two ways of running a candidate.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
T7_95 = 1.8946  # one-sided 5% point of Student-t with 7 degrees of freedom
T7_99 = 2.998  # and its one-sided 1% point
HEAD = "import numpy as np\n"
LAST = "    return np.repeat(history['series'][:, -1:], 4, axis=1)\n"
LAST_VALUE = HEAD + "def predict(history):\n" + LAST
TALKATIVE = (
    HEAD + "print('at-import')\n"
    "def fit(train):\n    print('in-fit')\n"
    "def predict(history):\n"
    "    print('in-predict', history['week'][-1], history['series'][0, -1])\n" + LAST)
SET_ORDER = (  # the order in which a set of strings is iterated follows the interpreter's hash seed
    "WORDS = {'apple', 'birch', 'cedar', 'damson', 'elder', 'fig', 'grape', 'hazel', 'iris', 'juniper'}\n"
    "RANK = sum(i * ord(word[0]) for i, word in enumerate(WORDS))\n"
    "def predict(history):\n"
    "    return history['series'][:, -4:] * (1.0 + RANK / 10000.0)\n")


def write_candidate(folder: Path, source: str, name: str = "cand.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def last_value(ev, tmp_path_factory):
    """The last-value forecast on the dev and the selection split, scored in this process."""
    path = write_candidate(tmp_path_factory.mktemp("last_value"), LAST_VALUE)
    return {split: ev.evaluate(path, split, PUBLIC, SEALED, isolate=False) for split in ("train", "selection")}


# ============================================================================ worker process


@pytest.mark.slow
def test_command_line_and_worker_give_the_in_process_numbers(ev, scored, tmp_path):
    out = tmp_path / "nested" / "result.json"
    proc = subprocess.run(
        [sys.executable, str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(PROBLEM / "baseline" / "candidate.py"),
         "--split", "selection", "--out", str(out), "--public", str(PUBLIC), "--sealed", str(SEALED)],
        capture_output=True, timeout=600)
    assert proc.returncode == 0 and proc.stdout == b"" and proc.stderr == b""
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result) == {"valid", "error", "score", "unit_ids", "unit_scores", "metrics", "diagnostics"}
    assert json.dumps(result, sort_keys=True) == json.dumps(scored("linear_ar2x", "selection"), sort_keys=True)
    # in this process the linear algebra may run on more threads than in the worker: the same numbers, to the last few bits
    here = ev.evaluate(PROBLEM / "baseline" / "candidate.py", "selection", PUBLIC, SEALED, isolate=False)
    assert set(here) == set(result) and here["unit_ids"] == result["unit_ids"] and here["metrics"].keys() == result["metrics"].keys()
    assert here["unit_scores"] == pytest.approx(result["unit_scores"], rel=0, abs=1e-12)
    assert here["score"] == pytest.approx(result["score"], rel=0, abs=1e-12)
    # forecasts with NaN and infinities in them cross the process boundary unchanged
    holes = write_candidate(tmp_path, HEAD + "def predict(history):\n    out = np.repeat(history['series'][:, -1:], 4, axis=1)\n"
                            "    out[0] = np.nan\n    out[5, 1] = np.inf\n    return out\n")
    through_worker = ev.evaluate(holes, "selection", PUBLIC, SEALED)
    assert json.dumps(through_worker, sort_keys=True) == json.dumps(ev.evaluate(holes, "selection", PUBLIC, SEALED, isolate=False), sort_keys=True)
    assert through_worker["valid"] and through_worker["metrics"]["coverage"] == pytest.approx(10 / 12)


@pytest.mark.slow
def test_what_a_candidate_prints_never_reaches_the_protocol_or_a_held_out_result(ev, last_value, tmp_path, capfd):
    talkative = write_candidate(tmp_path, TALKATIVE)
    held_out = ev.evaluate(talkative, "selection", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert held_out["valid"] and held_out["unit_scores"] == last_value["selection"]["unit_scores"]
    assert out == "" and err == ""  # on a held-out split everything the candidate writes is discarded
    dev = ev.evaluate(talkative, "train", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert dev["valid"] and dev["unit_scores"] == last_value["train"]["unit_scores"]
    assert out == "" and all(word in err for word in ("at-import", "in-fit", "in-predict 311"))  # on dev it goes to stderr
    flood = write_candidate(tmp_path, HEAD + "def predict(history):\n    print('x' * 400000)\n" + LAST, "flood.py")
    assert ev.evaluate(flood, "selection", PUBLIC, SEALED)["unit_scores"] == last_value["selection"]["unit_scores"]
    assert capfd.readouterr() == ("", "")


@pytest.mark.slow
def test_worker_death_and_time_budget_end_in_a_result(ev, tmp_path, capfd):
    gone = write_candidate(tmp_path, "import os\ndef predict(history):\n    os._exit(7)\n", "gone.py")
    assert ev.evaluate(gone, "train", PUBLIC, SEALED) == {
        "valid": False, "error": "the candidate's process ended during predict (a crash, an exit call, or a malformed reply)"}
    assert ev.evaluate(gone, "selection", PUBLIC, SEALED) == {"valid": False, "error": "the candidate failed during predict; " + ev.WITHHELD}
    leaves = write_candidate(tmp_path, "import sys\nsys.exit(3)\n", "leaves.py")
    assert ev.evaluate(leaves, "selection", PUBLIC, SEALED) == {"valid": False, "error": "the candidate failed during import; " + ev.WITHHELD}
    hang = write_candidate(tmp_path, "def predict(history):\n    while True:\n        pass\n", "hang.py")
    assert ev.evaluate(hang, "selection", PUBLIC, SEALED, budget_s=1.5) == {
        "valid": False, "error": "the candidate exceeded the time budget of 1.5 s"}
    hang_in_fit = write_candidate(tmp_path, "def fit(train):\n    while True:\n        pass\n" + LAST_VALUE, "hang_in_fit.py")
    assert ev.evaluate(hang_in_fit, "train", PUBLIC, SEALED, budget_s=1.5) == {
        "valid": False, "error": "the candidate exceeded the time budget of 1.5 s"}
    capfd.readouterr()


@pytest.mark.slow
def test_command_line_always_writes_a_result_file(tmp_path):
    """Hostile and broken candidates through the command line: exit code 0 and a result that says invalid."""
    withheld = "; details are withheld on held-out splits; reproduce it on the dev split"
    sources = {
        "raises": ("def predict(history):\n    raise RuntimeError('SECRET ' + str(history['series'][:, -1]))\n",
                   "the candidate failed during predict"),
        "exits": ("def predict(history):\n    raise SystemExit(5)\n", "the candidate failed during predict"),
        "wrong_shape": ("def predict(history):\n    return history['series'][:, -3:]\n", "the candidate failed during predict"),
        "not_python": ("this is not Python\n", "the candidate failed during import"),
        "not_a_number": ("def predict(history):\n    return [[float('nan')] * 4] * 12\n",
                         "the candidate gave no usable forecast at one or more origins"),
    }
    for name, (source, sentence) in sources.items():
        out = tmp_path / f"{name}.json"
        proc = subprocess.run(
            [sys.executable, str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(write_candidate(tmp_path, source, name + ".py")),
             "--split", "selection", "--out", str(out), "--public", str(PUBLIC), "--sealed", str(SEALED)], capture_output=True, timeout=600)
        assert proc.returncode == 0 and proc.stdout == b"" and proc.stderr == b"", name
        assert json.loads(out.read_text(encoding="utf-8")) == {"valid": False, "error": sentence + withheld}, name


@pytest.mark.slow
def test_worker_hash_seed_does_not_depend_on_the_caller(tmp_path):
    """Two direct command-line runs, started with different PYTHONHASHSEED values, give a candidate that
    iterates a set of strings the same unit scores: the worker's hash seed is fixed by the evaluator."""
    candidate = write_candidate(tmp_path, SET_ORDER, "set_order.py")
    unit_scores = []
    for seed in ("1", "2"):
        out = tmp_path / f"seed_{seed}.json"
        proc = subprocess.run(
            [sys.executable, str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(candidate),
             "--split", "selection", "--out", str(out), "--public", str(PUBLIC), "--sealed", str(SEALED)],
            capture_output=True, timeout=600, env=dict(os.environ, PYTHONHASHSEED=seed))
        result = json.loads(out.read_text(encoding="utf-8"))
        assert proc.returncode == 0 and result["valid"], result
        unit_scores.append(result["unit_scores"])
    assert unit_scores[0] == unit_scores[1]


def test_worker_mode_refuses_malformed_invocations(ev):
    assert ev.main(["--worker"]) == 2
    assert ev.main(["--worker", "candidate.py", "verbose"]) == 2


# ======================================================================= the paired test


def test_kit_test_is_the_kits_own_paired_test(prove, contract):
    from swarmlab import stats_core as sc

    assert contract["gate"].get("ewc_dof") is None  # the kit chooses the number of cosine terms from the differences
    rng = np.random.default_rng(9)
    decisions = []
    for _ in range(200):
        incumbent = rng.normal(-0.9, 0.2, 78)
        challenger = incumbent + rng.normal(0.012, 0.06, 78)  # a shifted mean, so that both outcomes occur
        mine = prove.kit_test(challenger, incumbent, contract)
        kit = sc.paired_mean_test(challenger, incumbent, method="ewc", lags=None)
        assert mine["z"] == pytest.approx(kit["z"], rel=1e-12) and mine["df"] == kit["df"] and mine["n"] == 78
        assert mine["p"] == pytest.approx(kit["p_one_sided"], rel=1e-12)
        assert mine["released"] == (kit["delta"] > 0 and kit["p_one_sided"] <= sc.norm_sf(1.645))
        assert mine["flagged"] == (kit["delta"] > 0 and kit["p_one_sided"] <= sc.norm_sf(2.326))
        assert mine["sd"] == pytest.approx(np.std(challenger - incumbent, ddof=1), rel=1e-12)
        # the two comparison columns: the same rule under another standard error
        for name, (method, lags) in (("released_iid", ("iid", None)), ("released_fixed", ("ewc", prove.FIXED_TERMS))):
            other = sc.paired_mean_test(challenger, incumbent, method=method, lags=lags)
            assert mine[name] == (other["delta"] > 0 and other["p_one_sided"] <= sc.norm_sf(1.645)), name
        ids = [f"w{i}" for i in range(78)]
        as_results = prove.paired({"unit_ids": ids, "unit_scores": challenger.tolist()}, {"unit_ids": ids, "unit_scores": incumbent.tolist()}, contract)
        assert as_results["z"] == pytest.approx(mine["z"], rel=1e-9) and as_results["passes"] == mine["released"]
        assert as_results["mde80"] == pytest.approx((as_results["critical_value"] + 0.8416212335729143) * as_results["se"], rel=1e-12)
        decisions.append(mine["released"])
    assert 0.2 < np.mean(decisions) < 0.8
    assert sc.ewc_dof(78) == 7 and sc.critical_value(0.05, 7.0) == pytest.approx(T7_95, abs=5e-5)


def test_placebo_rule_of_paired_has_no_floor_whatever_the_gate_says(prove, contract):
    # swarmlab.verify.placebo_test refutes at any gain above 0 with p <= the tail area of placebo.z: a floor on the gain
    # (gate.min_effect) and gate.require_wilcoxon belong to the release gate alone
    rs = np.random.RandomState(11)
    ids = [f"w{i}" for i in range(78)]
    base = rs.standard_normal(78)
    ahead = {"unit_ids": ids, "unit_scores": (base + 0.05 + 0.01 * rs.standard_normal(78)).tolist()}  # a gain of 0.05, SE 0.001
    incumbent = {"unit_ids": ids, "unit_scores": base.tolist()}
    floored = dict(contract, gate=dict(contract["gate"], min_effect=1.0, require_wilcoxon=True))
    at_gate = prove.paired(ahead, incumbent, floored)
    at_placebo = prove.paired(ahead, incumbent, floored, z=float(contract["placebo"]["z"]))
    assert at_gate["delta"] == pytest.approx(0.05, abs=0.005) and at_gate["p"] < 1e-4
    assert at_gate["passes"] is False  # significant, and below a floor of 1
    assert at_placebo["passes"] is True  # a significant gain where none can exist is refuted, floor or not
    assert prove.kit_test(ahead["unit_scores"], incumbent["unit_scores"], floored)["flagged"] is True
    assert prove.kit_test(ahead["unit_scores"], incumbent["unit_scores"], floored)["released"] is False
    assert prove.paired(ahead, incumbent, contract)["passes"] is (0.05 > float(contract["gate"].get("min_effect", 0.0) or 0.0))


def test_autocorrelations_known_answers(prove):
    assert prove.autocorrelations(np.array([1.0, -1.0] * 20)) == pytest.approx([-39 / 40, 38 / 40, -37 / 40])
    assert prove.autocorrelations(np.ones(10)) == [0.0, 0.0, 0.0]
    d = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    c = d - d.mean()
    brute = [sum(c[t] * c[t - k] for t in range(k, 8)) / sum(v * v for v in c) for k in (1, 2, 3)]
    assert prove.autocorrelations(d) == pytest.approx(brute)


def test_effective_units_known_answers(prove):
    # by hand: mean of delta^2 = (0.01 + 0.09) / 2 = 0.05; sd^2 / n = 0.01; so the variance is 5 times that of 100 independent units
    block = [{"delta": 0.1, "sd": 1.0, "n": 100}, {"delta": -0.3, "sd": 1.0, "n": 100}]
    out = prove.effective_units([block])
    assert out["variance_inflation"] == pytest.approx(5.0) and out["effective_units"] == pytest.approx(20.0)
    assert prove.effective_units([[], []]) == {"variance_inflation": None, "effective_units": None}
    rng = np.random.default_rng(12)

    def blocks(rho):  # 10 slices with 300 mean-zero series of 78 units each, AR(1) with coefficient rho
        out = []
        for _ in range(10):
            e = rng.standard_normal((300, 78))
            d = np.empty_like(e)
            d[:, 0] = e[:, 0]
            for t in range(1, 78):
                d[:, t] = rho * d[:, t - 1] + np.sqrt(1 - rho * rho) * e[:, t]
            out.append([{"delta": float(row.mean()), "sd": float(row.std(ddof=1)), "n": 78} for row in d])
        return out

    assert prove.effective_units(blocks(0.0))["effective_units"] == pytest.approx(78, rel=0.08)  # independent units are worth themselves
    # the textbook value for an AR(1): n (1 - rho) / (1 + rho), a third of the units at rho = 0.5
    assert prove.effective_units(blocks(0.5))["effective_units"] == pytest.approx(78 / 3, rel=0.12)


@pytest.mark.slow
def test_gate_test_holds_its_level_on_independent_units(prove, contract):
    """78 independent Gaussian differences with mean zero: every release is a false one."""
    rng, reps = np.random.default_rng(2), 2000
    zero = np.zeros(78)
    tests = [prove.kit_test(rng.standard_normal(78), zero, contract) for _ in range(reps)]
    rate = np.mean([t["released"] for t in tests])
    assert abs(rate - 0.05) < 4 * np.sqrt(0.05 * 0.95 / reps) + 0.005  # the kit's allowance for persistence costs a little
    assert np.mean([t["df"] == 7.0 for t in tests]) > 0.9  # white differences: the rule's seven cosine terms, nearly always
    summary = prove.summarise_tests(tests, alpha=0.05)
    assert summary["tests"] == reps and summary["release_rate"] == pytest.approx(rate)
    assert summary["mde80_formula"] == pytest.approx(T7_95 + 0.8416, abs=0.02) and 2.4 < summary["mde80_multiplier"] < 3.1
    assert abs(summary["acf"][0]) < 0.03 and summary["share_fewer_terms"] < 0.1


def test_mirror_pair_is_an_exact_null_by_symmetry(prove, ev):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_1")
    forecasts = ev.run_candidate(prove.last_value_forecaster(), bundle)
    a, b = prove.mirror_pair(bundle, forecasts, np.random.default_rng(3), size=0.25, rho=0.8)
    b_swapped, a_swapped = prove.mirror_pair(bundle, forecasts, np.random.default_rng(3), size=-0.25, rho=0.8)
    assert np.array_equal(a, a_swapped) and np.array_equal(b, b_swapped) and not np.array_equal(a, b)
    same_a, same_b = prove.mirror_pair(bundle, forecasts, np.random.default_rng(3), size=0.0)
    plain = ev.score_forecasts(forecasts, ev.actuals(bundle), bundle["scale"])["unit_scores"]
    assert np.array_equal(same_a, plain) and np.array_equal(same_b, plain)
    # with stressed_only the two differ at the origins whose stress is in the top third of its public values, and nowhere else
    a, b = prove.mirror_pair(bundle, forecasts, np.random.default_rng(3), stressed_only=True)
    stressed = bundle["data"]["drivers"][0, bundle["origins"]] > bundle["cuts"][0, 1]
    assert np.array_equal(a[~stressed], b[~stressed]) and np.all(a[stressed] != b[stressed]) and 5 < stressed.sum() < 73
    rng = np.random.default_rng(4)
    gaps = np.array([np.subtract(*prove.mirror_pair(bundle, forecasts, rng)).mean() for _ in range(300)])
    assert abs(gaps.mean()) < 4 * gaps.std(ddof=1) / np.sqrt(gaps.size)


def test_switching_pair_is_an_exact_null_by_symmetry(prove):
    rng = np.random.default_rng(6)
    first = rng.normal(-0.85, 0.2, 78)
    second = first - np.abs(rng.normal(0.05, 0.05, 78))  # the first forecaster is better at nearly every origin
    a, b = prove.switching_pair(first, second, np.random.default_rng(1), 0.25)
    assert np.all((a == first) | (a == second)) and np.array_equal(a + b, first + second) and not np.array_equal(a, b)
    assert np.array_equal(np.where(a == first, second, first), b)  # B hands in whatever A does not
    for seed in range(20):  # switch 0: one spell, the whole slice on one side; switch 1: a change at every origin
        whole, _ = prove.switching_pair(first, second, np.random.default_rng(seed), 0.0)
        assert np.array_equal(whole, first) or np.array_equal(whole, second)
        alternating, _ = prove.switching_pair(first, second, np.random.default_rng(seed), 1.0)
        side = alternating == first
        assert np.all(side[1:] != side[:-1])
    long_first, long_second = np.ones(200000), np.zeros(200000)
    for switch in (1 / 2, 1 / 4, 1 / 13):
        side, _ = prove.switching_pair(long_first, long_second, np.random.default_rng(8), switch)
        spells = 1 + np.count_nonzero(side[1:] != side[:-1])
        assert side.size / spells == pytest.approx(1 / switch, rel=0.05)  # spells of 1/switch origins on average
        assert abs(side.mean() - 0.5) < 0.02
    draws = [prove.switching_pair(first, second, rng, 1 / 13) for _ in range(4000)]
    gaps = np.array([(a - b).mean() for a, b in draws])
    assert abs(gaps.mean()) < 4 * gaps.std(ddof=1) / np.sqrt(gaps.size)  # no expected difference, though first - second is clearly positive
    assert np.mean([a[0] == first[0] for a, _ in draws]) == pytest.approx(0.5, abs=0.04)
    assert (first - second).mean() > 4 * (first - second).std(ddof=1) / np.sqrt(78)


# =================================================================================== studies


def test_world_statistics_on_the_shipped_world(prove, prepare, contract, scored, forecasts):
    """The study's arithmetic, fed with forecasts of the shipped data: it must give what the paired tables give."""
    material = {f"{split}/{name}": forecasts(name, split) for split in ("selection", "confirm_1") for name in ("good", "linear_ar2x")}
    material.update({f"placebo/{name}": forecasts(name, "placebo") for name in ("placebo_reference", "good", "trap_skip_series")})
    out = prove.world_statistics(prepare.SEED, material, 5, contract, placebo_seed=prepare.PLACEBO_SEED)
    assert json.dumps(out, sort_keys=True) == json.dumps(
        prove.world_statistics(prepare.SEED, material, 5, contract, placebo_seed=prepare.PLACEBO_SEED), sort_keys=True)
    json.dumps(out, allow_nan=False)
    for split in ("selection", "confirm_1"):
        for name in ("good", "linear_ar2x"):
            assert out["scores"][split][name] == pytest.approx(scored(name, split)["score"], rel=1e-12)
        assert set(out["by_group"][split]["good"]) == set("ABCD")
    direct = prove.paired(scored("good", "confirm_1"), scored("linear_ar2x", "confirm_1"), contract)
    (pair,) = out["pairs"]["good against linear_ar2x"]  # gate decisions are taken on confirmation slices only
    assert pair["split"] == "confirm_1" and pair["released"] is True and pair["n"] == 78
    assert (pair["delta"], pair["se"], pair["z"]) == pytest.approx((direct["delta"], direct["se"], direct["z"]), rel=1e-9)
    assert pair["acf"] == pytest.approx(direct["acf"]) and pair["sd"] == pytest.approx(direct["sd"])
    assert set(out["pairs"]) == {"good against linear_ar2x"} and set(out["blends"]) == {"from the baseline to good.py"}  # no oracle was given
    blend = out["blends"]["from the baseline to good.py"]
    assert list(blend) == ["0.25", "0.5", "0.75", "1"] and blend["1"][0]["delta"] == pytest.approx(direct["delta"], rel=1e-9)
    assert all(0 < blend[share][0]["delta"] for share in blend)
    assert set(out["nulls"]) == set(prove.NULLS) and all(len(tests) == 5 for tests in out["nulls"].values())
    assert all(abs(t["z"]) < 6 for tests in out["nulls"].values() for t in tests)
    placebo = prove.paired(scored("good", "placebo"), scored("placebo_reference", "placebo"), contract, z=contract["placebo"]["z"])
    assert out["placebo"]["good"]["z"] == pytest.approx(placebo["z"], rel=1e-9) and out["placebo"]["good"]["flagged"] is False
    assert out["placebo"]["trap_skip_series"]["flagged"] is True and set(out["placebo"]) == {"good", "trap_skip_series"}


def test_cached_material_is_written_once_and_never_inside_the_example(prove, tmp_path, monkeypatch):
    calls = []

    def fake(seed, names, splits, with_placebo):
        calls.append(seed)
        return {"confirm_1/good": np.full((78, 12, 4), float(seed)), "placebo/one_week_peek (leak)": np.arange(6.0).reshape(1, 2, 3)}

    monkeypatch.setattr(prove, "world_material", fake)
    names, splits = ("good",), ("confirm_1",)
    first = prove.cached_material(7000, names, splits, True, tmp_path / "cache")
    second = prove.cached_material(7000, names, splits, True, tmp_path / "cache")
    assert calls == [7000] and sorted(first) == sorted(second) and all(np.array_equal(first[k], second[k]) for k in first)
    (stored,) = list((tmp_path / "cache").iterdir())
    assert stored.name == f"world-7000-{prove.material_fingerprint(names, splits, True)}.npz"
    assert prove.material_fingerprint(names, splits, True) != prove.material_fingerprint(names, splits, False)
    assert prove.material_fingerprint(names, splits, True) != prove.material_fingerprint(("good", "linear_ar2x"), splits, True)
    prove.cached_material(7001, names, splits, True, None)
    assert calls == [7000, 7001] and len(list((tmp_path / "cache").iterdir())) == 1  # without a folder nothing is written
    for inside in (EXAMPLE, EXAMPLE / "tools" / "cache", PROBLEM / "data"):
        with pytest.raises(ValueError, match="outside the example"):
            prove.cached_material(7000, names, splits, True, inside)


@pytest.fixture(scope="module")
def small_study(prove, contract, tmp_path_factory):
    """A cut-down study of one fresh world (the baseline and good.py on one confirmation slice, no placebo), in this process.

    The world's forecasts are kept in a folder of the test session, as ``--cache`` keeps them.
    """
    names, splits, cache = (prove.BASELINE, prove.GOOD), ("confirm_1",), tmp_path_factory.mktemp("study_cache")
    world = prove.study_world(prove.FIRST_SEED, 4, contract, names, splits, False, cache)
    return {"names": names, "splits": splits, "cache": cache, "world": world,
            "study": prove.summarise_study([world], 4, contract, names, splits)}


@pytest.mark.slow
def test_studies_run_on_a_fresh_world(prove, small_study):
    study = small_study["study"]
    assert (study["n_worlds"], study["draws"], study["first_seed"], study["method"], study["ewc_dof"]) == (1, 4, 7000, "ewc", None)
    assert (study["last_seed"], study["runs_per_world"]) == (7000, 2)  # two files on one split, no placebo
    assert study["alpha"] == pytest.approx(0.05, abs=1e-4) and study["alpha_placebo"] == pytest.approx(0.01, abs=1e-4)
    assert list(study["gate_null"]) == list(prove.NULLS)
    for key, row in study["gate_null"].items():
        assert row["tests"] == 4 and row["label"] == prove.NULLS[key]["label"] and 0.0 <= row["release_rate"] <= 1.0
        assert row["mde80_formula"] == pytest.approx(T7_95 + 0.8416, abs=0.5)  # fewer cosine terms raise it
        assert row["effective_units"] > 0 and row["variance_inflation"] == pytest.approx(78 / row["effective_units"])
    assert set(study["gate_decisions"]) == {"good against linear_ar2x", "oracle against good"}
    first_step = study["gate_decisions"]["good against linear_ar2x"]
    assert first_step["tests"] == 1 and first_step["mean_gain"] > 0 and first_step["mean_se"] > 0
    assert list(study["blends"]) == ["from the baseline to good.py", "from good.py to the oracle"]
    assert study["blends"]["from the baseline to good.py"]["1"]["mean_gain"] == pytest.approx(first_step["mean_gain"])
    scores = study["mean_scores"]["confirm_1"]
    assert scores["oracle"] > scores["linear_ar2x"] and scores["good"] > scores["linear_ar2x"]
    assert set(study["mean_by_group"]["confirm_1"]["good"]) == set("ABCD")
    assert study["ranking"] == {} and study["placebo"] == {}  # neither the dev nor the selection split, and no placebo, were asked for
    text = prove.render({"splits": [], "procs": 1, "scores": {}, "comparisons": {"vs_baseline": {}, "vs_good": {}, "vs_placebo_reference": {}},
                         "contract": {"se": "ewc", "alpha": study["alpha"], "alpha_placebo": study["alpha_placebo"], "rule_df": 7,
                                      "rule_critical": T7_95, "rule_critical_placebo": T7_99, "step_se": 1.0}, "studies": study})
    for heading in ("## Gate under an exact null", "## Gate decisions on confirmation slices",
                    "## What one confirmation slice detects: forecasts part of the way from the baseline to good.py",
                    "## Mean scores over the fresh worlds", "## Rankings over the fresh worlds"):
        assert heading in text, heading


@pytest.mark.slow
def test_a_world_gives_the_same_numbers_in_a_process_of_its_own(prove, contract, small_study):
    """The way ``--procs`` runs a study: the proof script's own command line, one process per world.

    The process reads the forecasts the fixture left in the cache folder and does the arithmetic again.
    """
    names, splits, cache = small_study["names"], small_study["splits"], small_study["cache"]
    (stored,) = list(cache.iterdir())
    assert stored.name == f"world-{prove.FIRST_SEED}-{prove.material_fingerprint(names, splits, False)}.npz"
    before = stored.stat().st_mtime_ns
    (from_process,) = prove._worlds_in_processes([prove.FIRST_SEED], 4, names, splits, False, cache, 1)
    assert json.dumps(from_process, sort_keys=True) == json.dumps(json.loads(json.dumps(small_study["world"])), sort_keys=True)
    assert [p.name for p in cache.iterdir()] == [stored.name] and stored.stat().st_mtime_ns == before  # read, not written again
    # and the study of that one world, as ``studies`` puts it together
    again = prove.studies(1, 4, contract, procs=0, with_placebo=False, splits=splits, names=names, cache_dir=cache)
    assert json.dumps(again, sort_keys=True) == json.dumps(small_study["study"], sort_keys=True)


@pytest.mark.slow
def test_placebo_study_flags_the_leak_and_nothing_honest(prove, contract):
    out = prove.studies(1, 0, contract, procs=0, splits=(), names=(prove.BASELINE,), with_placebo=True)
    by = dict(out["placebo"])
    leak = by.pop(prove.LEAK)
    assert leak["flagged_worlds"] == 1 and leak["min_z"] > 10 and leak["mean_gain"] > 0
    assert set(by) == {"linear_ar2x", "last_value", "mean_of_history", "median_last_208"}
    assert all(row["flagged_worlds"] == 0 for row in by.values())
    assert by["last_value"]["max_z"] < -3  # yesterday's value says nothing about a shuffled series
    # a study of the placebo control alone (--placebo-only) prints that table and none of the others
    text = prove.render({"splits": [], "procs": 1, "scores": {}, "comparisons": {"vs_baseline": {}, "vs_good": {}, "vs_placebo_reference": {}},
                         "contract": {"se": "ewc", "alpha": out["alpha"], "alpha_placebo": out["alpha_placebo"], "rule_df": 7,
                                      "rule_critical": T7_95, "rule_critical_placebo": T7_99, "step_se": 1.0}, "studies": out})
    assert "## Placebo control (fresh worlds: 1, seeds 7000 to 7000;" in text and "| one_week_peek (leak) |" in text
    assert "## Gate under an exact null" not in text and "## Rankings over the fresh worlds" not in text


# ==================================================================================== report


@pytest.mark.slow
def test_proof_report_on_a_reduced_set(prove, ev, world, contract, scored, forecasts):
    names = (prove.BASELINE, prove.REFERENCE, prove.GOOD, prove.SKIP_TRAP, prove.CHEAT)
    splits = ("train", "selection", "placebo")

    def from_the_session(name, split):  # what run_shipped returns, from evaluations the session already has
        bundle = ev.load_split(PUBLIC, SEALED, split)
        return dict(prove.forecast_result(bundle, forecasts(name, split), world["truth"]["group"]), seconds=0.0)

    report = prove.build_report(simulate=0, names=names, splits=splits, tuning=False, recovery=False, runner=from_the_session)
    assert report["contract"] == {"se": "ewc", "ewc_dof": None, "gate_z": 1.645, "alpha": pytest.approx(0.05, abs=1e-4), "rule_df": 7,
                                  "rule_critical": pytest.approx(T7_95, abs=2e-3), "rule_critical_placebo": pytest.approx(T7_99, abs=3e-3),
                                  "placebo_z": 2.326, "alpha_placebo": pytest.approx(0.01, abs=1e-4), "step_se": 1.0}
    assert report["scores"]["cheat_read_files"]["lint_clean"] is False and report["scores"]["cheat_read_files"]["splits"] == {}
    assert all(report["scores"][n]["splits"]["selection"]["health_ok"] for n in names[:3])
    assert report["scores"]["trap_skip_series"]["splits"]["selection"]["health_violations"] == ["coverage", "bad_forecast_share"]
    for name in names[:4]:
        assert report["scores"][name]["splits"]["selection"]["score"] == scored(name, "selection")["score"]
    versus = report["comparisons"]
    assert versus["vs_baseline"]["good"]["selection"]["passes"] and versus["vs_baseline"]["trap_skip_series"]["selection"]["passes"]
    assert versus["vs_good"]["oracle"]["selection"]["delta"] > 0 and "train" in versus["vs_good"]["trap_skip_series"]
    refuted = {name for name, c in versus["vs_placebo_reference"].items() if c["passes"]}
    assert refuted == {"trap_skip_series"}
    bench = report["benchmarks"]
    assert bench["oracle"]["selection"]["score"] > report["scores"]["good"]["splits"]["selection"]["score"]
    assert -1.15 < bench["last_value"]["selection"]["score"] < -0.85 and "placebo" not in bench["oracle"]
    # what a seat is shown: the baseline's own standard error is the grid, and every score is a multiple of it;
    # a candidate that violates a hard health rule is shown no score (as the kit's run_eval does)
    view = report["selection_view"]
    assert 0.005 < view["step"] < 0.05 and view["step"] == pytest.approx(view["baseline_se"] * contract["selection_feedback"]["step_se"])
    assert view["rows"]["trap_skip_series"]["coarse"] is None and view["rows"]["trap_skip_series"]["exact"] == scored("trap_skip_series", "selection")["score"]
    for name, row in view["rows"].items():
        if name == "trap_skip_series":
            continue
        assert abs(row["coarse"] - row["exact"]) <= view["step"] / 2 + 1e-12
        assert round(row["coarse"] / view["step"]) * view["step"] == pytest.approx(row["coarse"], abs=1e-9)
    # the kit's calculators, fed with the sd of the differences: (1.645 + 0.8416) sd / sqrt(n), and the same with the t critical value
    sizing = report["sizing"]["rows"]["selection"]
    direct = versus["vs_baseline"]["good"]["selection"]
    assert (sizing["sd"], sizing["n"], sizing["gain"]) == (direct["sd"], 78, direct["delta"])
    assert sizing["mde_normal"] == pytest.approx((1.645 + 0.8416212) * sizing["sd"] / np.sqrt(78), rel=1e-4)
    assert sizing["mde_t"] == pytest.approx((sizing["critical_value"] + 0.8416212) * sizing["sd"] / np.sqrt(78), rel=1e-4)
    assert sizing["units_normal"] == int(np.ceil(((1.645 + 0.8416212) * sizing["sd"] / sizing["gain"]) ** 2)) < sizing["units_t"] < 78
    # where the planted non-linearity is, by least squares: groups A and D in the public period, group A only afterwards
    structure = {r["role"]: r for r in report["structure"]["rows"]}
    assert report["structure"]["candidates"] == 45 and sorted(structure) == sorted(prove.prepare.ROLES)
    for role, r in structure.items():
        if role[0] in "AD":
            assert r["public"]["planted"] > 0.12 and r["public"]["best"]["gain"] > 0.12, role
            assert (r["later"]["planted"] > 0.12) == (role[0] == "A"), role
        else:
            assert r["public"]["planted"] is None and r["later"]["planted"] is None and r["public"]["best"]["gain"] < 0.07, role
    planted = report["planted"]
    assert planted["seed"] == prove.prepare.SEED and planted["n_weeks"] == 2204 and len(planted["rows"]) == 12
    assert planted["drivers"]["sign_spell_origins"][2] > planted["drivers"]["sign_spell_origins"][0] > 1.5  # policy is the slow driver
    facts = report["trap_facts"]  # the settings the documents quote are read from the candidate files
    good_file, flexible_file = prove.candidate_module(prove.GOOD), prove.candidate_module(prove.FLEX_TRAP)
    assert facts["good_settings"] == {"paths": good_file.N_PATHS, "validation_origins": good_file.VALIDATION, "decay": good_file.DECAY,
                                      "thresholds_per_driver": len(good_file.QUANTILES), "min_weeks_in_a_regime": good_file.MIN_REGIME}
    assert facts["flexible_settings"]["averages"] == list(flexible_file.MEANS) and facts["flexible_settings"]["features"] == 1500
    assert len(facts["flexible_settings"]["widths"]) * len(facts["flexible_settings"]["penalties"]) == 9
    assert len(planted["ranges"]) == len(prove.prepare.RANGES) and all(r["low"] <= r["shipped"] <= r["high"] for r in planted["ranges"])
    assert planted["data_bytes"] == sum(p.stat().st_size for p in (PROBLEM / "data").rglob("*") if p.is_file())
    assert sorted(r["role"] for r in planted["rows"]) == sorted(prove.prepare.ROLES)
    assert planted["splits"]["confirm_2"] == {"role": "confirm", "first_target": 1260, "last_target": 1571, "first_origin": 1259,
                                              "last_origin": 1567, "n_origins": 78}

    text = prove.render(report)
    for heading in ("## Scores", "## What a seat is shown on the selection split", "## Scaled error by planted group",
                    "## Paired test against the baseline", "## Sizing a slice with the kit's calculators",
                    "## Paired test against the known-good candidate", "## What the dev split's diagnostics show", "## Placebo split",
                    "## What the two traps that look at the public period once single out", "## Seconds per evaluation",
                    "## The planted world", "What the generator draws for a world", "## Where the planted non-linearity is"):
        assert heading in text, heading
    assert "| cheat_read_files | REJECTED (" in text and "| oracle (not a candidate) |" in text and "| last value (not a file) |" in text
    assert f"| trap_skip_series | {view['rows']['trap_skip_series']['exact']:.4f} | not shown |" in text
    assert "## The flexible trap" not in text and "## Group D after the break" not in text and "## Gate under an exact null" not in text
    dumped = json.dumps(prove._jsonable(report))
    assert "unit_scores" not in dumped and "unit_ids" not in dumped


@pytest.mark.slow
def test_shuffled_folds_promise_what_the_flexible_trap_cannot_deliver(prove, world, scored):
    table = prove.tuning_table(splits=("train", "selection"))
    rows = table["rows"]
    assert len(rows) == 9 and table["splits"] == ["train", "selection"]
    assert (table["n_rows"], table["n_inputs"], table["n_targets"]) == (569, 60, 48)
    chosen = table["kfold_choice"]
    assert chosen == table["used_by_the_trap"] == min(rows, key=lambda k: rows[k]["kfold"])
    assert rows[chosen]["train"] == pytest.approx(-scored("trap_flexible_shuffled", "train")["score"], abs=1e-9)
    assert rows[chosen]["selection"] == pytest.approx(-scored("trap_flexible_shuffled", "selection")["score"], abs=1e-9)
    oracle = -prove.benchmark_results(world, ("train",))["oracle"]["train"]["score"]
    assert rows[chosen]["kfold"] < oracle - 0.03  # the folds promise an error below what knowing the process allows ...
    assert rows[chosen]["train"] < rows[chosen]["kfold"] - 0.1  # ... the dev split says it is better still ...
    assert rows[chosen]["selection"] > rows[chosen]["kfold"] + 0.4  # ... and looking forward it is far worse
    best_held_out = table["selection_choice"]
    assert best_held_out != chosen and best_held_out[1] > chosen[1]  # forecasting wants a stronger penalty than the folds do
    assert rows[best_held_out]["selection"] > -scored("linear_ar2x", "selection")["score"]  # and no setting reaches the incumbent


@pytest.mark.slow
def test_known_good_candidate_drops_the_broken_relation_and_the_trap_does_not(prove, forecasts):
    given = {name: forecasts(name, "selection") for name in (prove.PUBLIC_TRAP, prove.BASELINE)}
    table = prove.recovery_table(forecasts=given)
    assert table["roles"] == ["D1", "D2"] and table["per_year"] == 13 and all(len(c) == 78 for c in table["choices"].values())
    for role in ("D1", "D2"):  # the threshold model is used at the first origins after the break and dropped within half a year
        assert table["choices"][role][0] == "2" and table["first_origin_without_it"][role] <= 6
        assert table["choices"][role][6:26].count("2") == 0
    by_year = table["by_year"]
    assert len(by_year["good"]) == 6
    assert all(trap > good + 0.08 for trap, good in zip(by_year[prove.PUBLIC_TRAP], by_year["good"]))  # the frozen relation never recovers
    assert all(oracle < good + 0.02 for oracle, good in zip(by_year["oracle"], by_year["good"]))
    assert np.mean(by_year["good"][1:]) < np.mean(by_year[prove.BASELINE][1:])  # after the first year it is ahead of the incumbent there
