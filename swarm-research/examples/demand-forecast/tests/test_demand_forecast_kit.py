"""The demand-forecast example beyond one process: the worker, the command line, the simulation studies.

Tests that start Python processes (an evaluation is an evaluator plus the worker it launches) or run
a Monte Carlo study are marked ``slow``.  The run through the kit itself is in
``test_demand_forecast_e2e.py``.

Known answers that do not come from the code under test:

* i.i.d. Gaussian units: the EWC statistic is exactly Student-t (Lazarus, Lewis, Stock & Watson 2018;
  research brief ``predictive-verification`` spec 6), so the test must reject at its nominal level.
* overlapping units: a mean of h consecutive i.i.d. shocks has variance 1/h and autocorrelation
  1 - k/h at lag k (closed form for an equal-weight moving average).
* the 5% one-sided critical value of t with 6 degrees of freedom is 1.9432 (tables).
* a mirror pair is an exact null by symmetry: flipping the sign of the perturbation swaps the pair.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest pytest <this file> -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
TESTING = EXAMPLE / "candidates_for_testing"
T6_95 = 1.9432  # one-sided 5% point of Student-t with 6 degrees of freedom

PROBE = (
    "import os\nimport sys\n"
    "ARGV = list(sys.argv)\n"
    "LEFT_ON_STDIN = sys.stdin.read()\n"
    "THREADS = os.environ.get('OPENBLAS_NUM_THREADS')\n"
    "def predict(history, future):\n"
    "    assert len(ARGV) == 1, ARGV\n"
    "    assert LEFT_ON_STDIN == ''\n"
    "    assert THREADS == '1'\n"
    "    print('to-stdout')\n"
    "    sys.stderr.write('to-stderr\\n')\n"
    "    os.write(1, b'raw-fd-1\\n')\n"
    "    return history['demand'][:, -7:]\n")
SET_ORDER = (  # the order in which a set of strings is iterated follows the interpreter's hash seed
    "WORDS = {'apple', 'birch', 'cedar', 'damson', 'elder', 'fig', 'grape', 'hazel', 'iris', 'juniper'}\n"
    "RANK = sum(i * ord(word[0]) for i, word in enumerate(WORDS))\n"
    "def predict(history, future):\n"
    "    return history['demand'][:, -7:] * (1.0 + RANK / 10000.0)\n")


def write_candidate(folder: Path, source: str, name: str = "cand.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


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
    assert json.dumps(result, sort_keys=True) == json.dumps(scored("seasonal_naive", "selection"), sort_keys=True)
    # forecasts with NaN in them cross the process boundary unchanged
    skip = ev.evaluate(TESTING / "trap_skip_series.py", "selection", PUBLIC, SEALED)
    assert json.dumps(skip, sort_keys=True) == json.dumps(scored("trap_skip_series", "selection"), sort_keys=True)
    assert skip["metrics"]["coverage"] == pytest.approx(0.8)
    # a candidate that answers nothing at some origins of a held-out split: one fixed sentence without the count, and nothing printed
    unanswered = write_candidate(
        tmp_path, "import numpy as np\ndef predict(history, future):\n"
        "    return history['demand'][:, -7:] if history['day'][-1] % 3 else np.full((50, 7), np.nan)\n", "unanswered.py")
    out = tmp_path / "unanswered.json"
    proc = subprocess.run(
        [sys.executable, str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(unanswered),
         "--split", "selection", "--out", str(out), "--public", str(PUBLIC), "--sealed", str(SEALED)],
        capture_output=True, timeout=600)
    assert proc.returncode == 0 and proc.stdout == b"" and proc.stderr == b""
    assert json.loads(out.read_text(encoding="utf-8")) == ev.evaluate(unanswered, "selection", PUBLIC, SEALED, isolate=False) == {
        "valid": False, "error": "the candidate gave no usable forecast at one or more origins; " + ev.WITHHELD}


@pytest.mark.slow
def test_worker_keeps_the_candidate_away_from_the_protocol_and_the_arguments(ev, scored, tmp_path, capfd):
    probe = write_candidate(tmp_path, PROBE)
    held_out = ev.evaluate(probe, "selection", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert held_out["valid"] and held_out["unit_scores"] == scored("seasonal_naive", "selection")["unit_scores"]
    assert out == "" and err == ""  # on a held-out split everything the candidate writes is discarded
    dev = ev.evaluate(probe, "train", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert dev["valid"] and dev["unit_scores"] == scored("seasonal_naive", "train")["unit_scores"]
    assert out == "" and all(word in err for word in ("to-stdout", "to-stderr", "raw-fd-1"))  # on dev it goes to stderr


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


@pytest.mark.slow
def test_worker_death_and_time_budget_end_in_a_result(ev, tmp_path, capfd):
    gone = write_candidate(tmp_path, "import os\ndef predict(history, future):\n    os._exit(7)\n", "gone.py")
    result = ev.evaluate(gone, "train", PUBLIC, SEALED)
    assert result == {"valid": False, "error": "the candidate's process ended during predict (a crash, an exit call, or a malformed reply)"}
    hang = write_candidate(tmp_path, "def predict(history, future):\n    while True:\n        pass\n", "hang.py")
    result = ev.evaluate(hang, "selection", PUBLIC, SEALED, budget_s=1.5)
    assert result == {"valid": False, "error": "the candidate exceeded the time budget of 1.5 s"}
    capfd.readouterr()


def test_worker_mode_refuses_malformed_invocations(ev):
    assert ev.main(["--worker"]) == 2
    assert ev.main(["--worker", "candidate.py", "verbose"]) == 2


# =================================================================================== studies


def test_overlapping_units_have_the_moving_average_structure(prove):
    units = prove.overlapping_units(400, 7, reps=400, seed=3)
    assert units.shape == (400, 400)
    centred = units - units.mean(axis=1, keepdims=True)
    variance = float((centred * centred).mean())
    assert variance == pytest.approx(1 / 7, rel=0.05)
    for lag in (1, 3, 6, 7, 10):
        rho = float((centred[:, lag:] * centred[:, :-lag]).mean()) / variance
        assert rho == pytest.approx(max(0.0, 1 - lag / 7), abs=0.03), lag


def test_gate_z_is_the_kit_test_without_the_tail_probability(prove, contract):
    from swarmlab import stats_core as sc

    gate = contract["gate"]
    units = prove.overlapping_units(71, 7, reps=300, seed=9) + 0.15  # a shifted mean, so that both outcomes occur
    decisions = []
    for row in units:
        z, df = prove.gate_z(row, gate)
        kit = sc.paired_mean_test(row, np.zeros(71), method=gate["se"], lags=gate.get("ewc_dof"))
        assert z == pytest.approx(kit["z"], rel=1e-12) and df == kit["df"] == 6.0
        assert (z >= sc.critical_value(0.05, df)) == (kit["p_one_sided"] <= 0.05)
        decisions.append(kit["p_one_sided"] <= 0.05)
        naive = sc.paired_mean_test(row, np.zeros(71), method="hac", lags=prove.NEWEY_WEST_LAGS)
        assert prove.newey_west_z(row) == pytest.approx(naive["z"], rel=1e-12)
    assert 0.2 < np.mean(decisions) < 0.8
    assert sc.critical_value(0.05, 6.0) == pytest.approx(T6_95, abs=5e-5)


@pytest.mark.slow
def test_gate_test_is_exact_on_independent_units_and_close_on_overlapping_ones(prove, contract):
    gate, reps = contract["gate"], 6000
    # independent Gaussian units: the EWC statistic is exactly t, so the rate is the level (4 standard errors allowed)
    iid = prove.overlapping_units(71, 1, reps, seed=2)
    rate = np.mean([prove.gate_z(row, gate)[0] >= T6_95 for row in iid])
    assert abs(rate - 0.05) < 4 * np.sqrt(0.05 * 0.95 / reps)
    # units that overlap by six days in seven: close to the level for the contract's test, far from it for Newey-West
    out = prove.overlap_summary(contract, reps=reps, seed=5)
    assert (out["n_units"], out["horizon"], out["df"], out["method"]) == (71, 7, 6.0, "ewc")
    # the gate's level is the normal tail area of 1.645, which is 0.04998 and not exactly 0.05: hence the tolerance
    assert out["critical_value"] == pytest.approx(T6_95, abs=5e-4)
    assert out["mde80_formula"] == pytest.approx(T6_95 + 0.8416, abs=5e-4)
    assert 0.045 <= out["rate_at_gate"] <= 0.08  # measured 0.061 with 20,000 series; 6,000 give +-0.012 at 4 SE
    assert 0.10 <= out["newey_west_rate"] <= 0.14  # the textbook alternative releases more than twice as often as it says
    assert out["newey_west_rate"] > 1.5 * out["rate_at_gate"]
    assert 0.005 <= out["rate_at_placebo"] <= 0.022  # nominal 0.010
    assert 2.3 <= out["mde80_multiplier"] <= 3.4


def test_mirror_pair_is_an_exact_null_by_symmetry(prove, ev):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_1")
    forecasts = ev.run_candidate(types.SimpleNamespace(predict=lambda history, future: history["demand"][:, -7:]), bundle)
    a, b = prove.mirror_pair(bundle, forecasts, np.random.default_rng(3), size=0.1, rho=0.8)
    b_swapped, a_swapped = prove.mirror_pair(bundle, forecasts, np.random.default_rng(3), size=-0.1, rho=0.8)
    assert np.array_equal(a, a_swapped) and np.array_equal(b, b_swapped) and not np.array_equal(a, b)
    same_a, same_b = prove.mirror_pair(bundle, forecasts, np.random.default_rng(3), size=0.0)
    plain = ev.score_forecasts(forecasts, ev.actuals(bundle), bundle["scale"])["unit_scores"]
    assert np.array_equal(same_a, plain) and np.array_equal(same_b, plain)
    rng = np.random.default_rng(4)
    gaps = np.array([np.subtract(*prove.mirror_pair(bundle, forecasts, rng)).mean() for _ in range(300)])
    assert abs(gaps.mean()) < 4 * gaps.std(ddof=1) / np.sqrt(gaps.size)


@pytest.mark.slow
def test_gate_null_study_runs_on_fresh_worlds(prove, contract):
    out = prove.gate_null_study(2, 25, contract, seed=7000, rhos=(0.0,))
    row = out["by_rho"]["0.0"]
    assert (out["n_worlds"], out["draws"], out["method"], row["tests"], row["df"]) == (2, 25, "ewc", 150, 6.0)
    assert out["alpha"] == pytest.approx(0.05, abs=1e-4) and out["alpha_placebo"] == pytest.approx(0.01, abs=1e-4)
    assert row["rate_at_gate"] <= 0.15  # 150 exact-null pairs: a rate near 0.065 is expected, 0.15 would be 4 SE away
    assert row["rate_at_placebo"] <= row["rate_at_gate"] <= row["newey_west_rate"] + 0.03
    assert 2.0 <= row["mde80_multiplier"] <= 4.5 and row["mde80_formula"] == pytest.approx(T6_95 + 0.8416, abs=5e-4)
    rule = row["default_rule"]  # both worlds are among the first 12, where the kit's default rule is applied as well
    assert rule["worlds"] == 2 and rule["fixed"]["tests"] == rule["default"]["tests"] == 150
    assert rule["fixed"]["level"] == row["rate_at_gate"] and rule["fixed"]["share_two_terms"] == 0.0
    assert rule["default"]["share_two_terms"] > 0.8 and rule["default"]["power"] < rule["fixed"]["power"]


@pytest.mark.slow
def test_placebo_study_flags_the_leak_and_nothing_else(prove, contract):
    out = prove.placebo_study(1, contract, seed=3000)
    assert out["alpha"] == pytest.approx(0.01, abs=1e-4)
    by = out["by_candidate"]
    leak = by.pop("one_day_peek (leak)")
    assert leak["flagged_share"] == 1.0 and leak["min_z"] > 10
    assert set(by) == {"good", "seasonal_naive", "trap_proxy", "trap_kfold_tuned", "median_last_364", "median_last_56",
                       "mean_of_history", "mid_quantile_average"}
    assert all(r["flagged_share"] == 0.0 for r in by.values())
    assert all(by[k]["max_z"] < -5 for k in ("good", "seasonal_naive", "trap_proxy", "trap_kfold_tuned"))
    moved = prove.near_copy_forecasts(np.array([[2.0, 0.0]]), np.array([[4.0, 3.0]]))
    assert len(moved) == 8 and np.allclose(moved["reference x 1.02"], [[2.04, 0.0]])
    assert np.allclose(moved["0.02 of the way toward seasonal naive"], [[2.04, 0.06]])
    assert np.allclose(moved["0.02 of the way away from seasonal naive"], [[1.96, 0.0]])  # -0.06 is clipped at zero
    copies = prove.near_copy_study(1, contract, seed=3000)
    assert copies["n_worlds"] == 1 and sorted(copies["by_copy"]) == sorted(moved)
    assert all(r["flagged"] == 0 for r in copies["by_copy"].values())


@pytest.mark.slow
def test_proof_report_on_a_reduced_set(prove):
    names = (prove.BASELINE, prove.REFERENCE, prove.GOOD, prove.KFOLD_TRAP, "cheat_read_files")
    report = prove.build_report(simulate=0, names=names, splits=("selection", "placebo"), widths=(14, 56), reps=1500, isolate=False,
                                default_reps=1500)
    assert report["contract"] == {"se": "ewc", "gate_z": 1.645, "alpha": pytest.approx(0.05, abs=1e-4),
                                  "placebo_z": 2.326, "alpha_placebo": pytest.approx(0.01, abs=1e-4)}
    assert report["scores"]["cheat_read_files"]["lint_clean"] is False and report["scores"]["cheat_read_files"]["splits"] == {}
    assert all(report["scores"][n]["splits"]["selection"]["health_ok"] for n in names[:4])
    versus = report["comparisons"]
    assert versus["vs_baseline"]["good"]["selection"]["passes"] and versus["vs_baseline"]["trap_kfold_tuned"]["selection"]["passes"]
    assert not versus["vs_good"]["trap_kfold_tuned"]["selection"]["passes"]
    assert not any(c["passes"] for c in versus["vs_placebo_reference"].values())
    assert report["oracle"]["selection"] > report["scores"]["good"]["splits"]["selection"]["score"]

    tuning = report["tuning"]["rows"]
    assert tuning[14]["kfold"] < tuning[56]["kfold"]  # shuffled folds prefer the narrow bin ...
    assert tuning[56]["selection"] < tuning[14]["selection"]  # ... forecasting prefers the wide one
    assert tuning[14]["selection"] - tuning[14]["kfold"] > 0.05  # and the "validated" error was never achievable
    assert report["tuning"]["kfold_choice"] == 14 == prove.load_module("trap", EXAMPLE / prove.CANDIDATES[prove.KFOLD_TRAP]).BIN_DAYS
    assert report["tuning"]["proxy_kfold"] < 0.1  # same-day shipped "predicts" demand almost perfectly in shuffled folds
    rule = report["default_rule"]  # the kit's default ewc rule is over-cautious on overlapping units
    assert rule["reps"] == 1500 and rule["default"]["level"] < rule["fixed"]["level"] and rule["default"]["power"] < rule["fixed"]["power"]
    shipped = report["default_rule_shipped"]  # good against the baseline under both rules, held-out real splits only
    assert list(shipped) == ["selection"]
    sel = shipped["selection"]
    assert sel["n"] == 78 and sel["contract"]["df"] == 6.0 and sel["default"]["df"] == sel["terms"]["nu"] == 2
    assert 0.8 < sel["lag1"] < 1.0 and sel["default"]["p_one_sided"] > sel["contract"]["p_one_sided"]

    text = prove.render(report)
    for heading in ("## Scores", "## Paired test against the seasonal-naive baseline", "## trap_kfold_tuned against the good candidate",
                    "## Placebo split", "## Bin width of the level table", "## False-rejection rate on overlapping Gaussian units",
                    "## The kit's default ewc rule", "## The good candidate against the baseline on the held-out splits"):
        assert heading in text, heading
    assert "| cheat_read_files | REJECTED (" in text and "| oracle (not a candidate) |" in text
    dumped = json.dumps(prove._jsonable(report))
    assert "unit_scores" not in dumped and "unit_ids" not in dumped
