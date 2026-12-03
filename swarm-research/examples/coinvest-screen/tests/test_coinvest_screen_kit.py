"""The coinvest-screen example beyond one process: the worker, the command line, the studies.

Tests that start Python processes (an evaluation is an evaluator plus the worker it launches) or run
a study on fresh worlds are marked ``slow``.  The run through the kit itself is in
``test_coinvest_screen_e2e.py``.

Known answers that do not come from the code under test:

* the 5% and 1% one-sided critical values of Student-t with 11 degrees of freedom are 1.7959 and
  2.7181 (tables);
* with clusters of equal size the cluster-robust statistic of a mean is the one-sample t statistic of
  the cluster means, so for Gaussian cluster means the test rejects at exactly its nominal level;
* a mirror pair is an exact null by symmetry: flipping the sign of the shift swaps the pair;
* the Bonferroni level for three planned gates on one slice is alpha / 3.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -B -m pytest <this file> -q -p no:cacheprovider
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
TESTING = EXAMPLE / "candidates_for_testing"
T11_95, T11_99 = 1.7959, 2.7181  # one-sided 5% and 1% points of Student-t with 11 degrees of freedom

RATE = ("    loss = history['loss']\n    known = ~np.isnan(loss)\n"
        "    out = np.full(current['deal_id'].shape[0], float(loss[known].mean()))\n")
PROBE = (
    "import os\nimport sys\nimport numpy as np\n"
    "ARGV = list(sys.argv)\n"
    "LEFT_ON_STDIN = sys.stdin.read()\n"
    "THREADS = os.environ.get('OPENBLAS_NUM_THREADS')\n"
    "def predict(history, current):\n"
    "    assert len(ARGV) == 1, ARGV\n"
    "    assert LEFT_ON_STDIN == ''\n"
    "    assert THREADS == '1'\n"
    "    print('to-stdout')\n"
    "    sys.stderr.write('to-stderr\\n')\n"
    "    os.write(1, b'raw-fd-1\\n')\n" + RATE + "    return out\n")
SET_ORDER = (  # the order in which a set of strings is iterated follows the interpreter's hash seed
    "import numpy as np\n"
    "WORDS = {'apple', 'birch', 'cedar', 'damson', 'elder', 'fig', 'grape', 'hazel', 'iris', 'juniper'}\n"
    "RANK = sum(i * ord(word[0]) for i, word in enumerate(WORDS))\n"
    "def predict(history, current):\n" + RATE + "    return out * (1.0 + RANK / 100000.0)\n")


def write_candidate(folder: Path, source: str, name: str = "cand.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


def command_line(candidate: Path, split: str, out: Path, *extra: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(candidate), "--split", split, "--out", str(out),
         "--public", str(PUBLIC), "--sealed", str(SEALED), *extra], capture_output=True, timeout=600, env=env)


def without_prob(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "prob"}


# ============================================================================ worker process


@pytest.mark.slow
def test_command_line_and_worker_give_the_in_process_numbers(ev, scored, tmp_path):
    out = tmp_path / "nested" / "result.json"
    proc = command_line(PROBLEM / "baseline" / "candidate.py", "selection", out)
    assert proc.returncode == 0 and proc.stdout == b"" and proc.stderr == b""
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result) == {"valid", "error", "score", "unit_ids", "unit_scores", "unit_clusters", "metrics", "diagnostics"}
    assert json.dumps(result, sort_keys=True) == json.dumps(without_prob(scored("base_rate", "selection")), sort_keys=True)
    # probabilities with NaN in them cross the process boundary unchanged
    skip = ev.evaluate(TESTING / "trap_skip_hard.py", "selection", PUBLIC, SEALED)
    assert json.dumps(skip, sort_keys=True) == json.dumps(without_prob(scored("trap_skip_hard", "selection")), sort_keys=True)
    assert 0.35 < skip["metrics"]["coverage"] < 0.65
    # a fitted model: the same scores from the worker (one numerical thread) as in this process, to the last digits that matter
    good = ev.evaluate(TESTING / "good.py", "train", PUBLIC, SEALED)
    direct = scored("good", "train")
    assert good["unit_ids"] == direct["unit_ids"] and good["unit_clusters"] == direct["unit_clusters"]
    np.testing.assert_allclose(good["unit_scores"], direct["unit_scores"], rtol=1e-9, atol=1e-12)
    assert sorted(good["diagnostics"]) == sorted(direct["diagnostics"]) and good["diagnostics"]["auc"] == pytest.approx(direct["diagnostics"]["auc"])


@pytest.mark.slow
def test_worker_keeps_the_candidate_away_from_the_protocol_and_the_arguments(ev, scored, tmp_path, capfd):
    probe = write_candidate(tmp_path, PROBE)
    held_out = ev.evaluate(probe, "selection", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert held_out["valid"] and held_out["unit_scores"] == scored("base_rate", "selection")["unit_scores"]
    assert out == "" and err == ""  # on a held-out split everything the candidate writes is discarded
    dev = ev.evaluate(probe, "train", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert dev["valid"] and dev["unit_scores"] == scored("base_rate", "train")["unit_scores"]
    assert out == "" and all(word in err for word in ("to-stdout", "to-stderr", "raw-fd-1"))  # on dev it goes to stderr


@pytest.mark.slow
def test_worker_hash_seed_does_not_depend_on_the_caller(tmp_path):
    """Two direct command-line runs, started with different PYTHONHASHSEED values, give a candidate that iterates a set
    of strings the same unit scores: the worker's hash seed is fixed by the evaluator.  Neither run leaves a __pycache__
    beside the candidate, although the caller's environment does not ask for that."""
    candidate = write_candidate(tmp_path / "candidate", SET_ORDER, "set_order.py")
    unit_scores = []
    for seed in ("1", "2"):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
        out = tmp_path / f"seed_{seed}.json"
        proc = command_line(candidate, "selection", out, env=dict(env, PYTHONHASHSEED=seed))
        result = json.loads(out.read_text(encoding="utf-8"))
        assert proc.returncode == 0 and result["valid"], result
        unit_scores.append(result["unit_scores"])
    assert unit_scores[0] == unit_scores[1]
    assert not (candidate.parent / "__pycache__").exists()


@pytest.mark.slow
def test_worker_death_and_time_budget_end_in_a_result(ev, tmp_path, capfd):
    gone = write_candidate(tmp_path, "import os\ndef predict(history, current):\n    os._exit(7)\n", "gone.py")
    assert ev.evaluate(gone, "train", PUBLIC, SEALED) == {
        "valid": False, "error": "the candidate's process ended during predict (a crash, an exit call, or a malformed reply)"}
    assert ev.evaluate(gone, "selection", PUBLIC, SEALED) == {"valid": False, "error": "the candidate failed during predict; " + ev.WITHHELD}
    hang = write_candidate(tmp_path, "def predict(history, current):\n    while True:\n        pass\n", "hang.py")
    assert ev.evaluate(hang, "selection", PUBLIC, SEALED, budget_s=1.5) == {"valid": False, "error": "the candidate exceeded the time budget of 1.5 s"}
    slow_fit = write_candidate(tmp_path, "def fit(train):\n    while True:\n        pass\ndef predict(history, current):\n    return [0.3]\n", "fit.py")
    assert ev.evaluate(slow_fit, "train", PUBLIC, SEALED, budget_s=1.5) == {"valid": False, "error": "the candidate exceeded the time budget of 1.5 s"}
    capfd.readouterr()


def test_worker_mode_refuses_malformed_invocations(ev):
    assert ev.main(["--worker"]) == 2
    assert ev.main(["--worker", "candidate.py", "verbose"]) == 2


HOSTILE = {
    # label: (source, extra arguments, what must come back on the selection split)
    "raises with data in the message": (
        "import numpy as np\ndef predict(history, current):\n    print('SECRET', history['loss'][-3:])\n"
        "    raise RuntimeError('SECRET %r' % history['loss'][-3:].tolist())\n", (), "predict"),
    "wrong number of answers": ("import numpy as np\ndef predict(history, current):\n    return np.zeros(3 + len(current['deal_id']))\n", (), "predict"),
    "ten million answers": ("import numpy as np\ndef predict(history, current):\n    return np.zeros(10_000_000)\n", (), "predict"),
    "exits": ("import os\ndef predict(history, current):\n    os._exit(0)\n", (), "predict"),
    "exits politely": ("def predict(history, current):\n    raise SystemExit(0)\n", (), "predict"),
    "hangs": ("def predict(history, current):\n    while True:\n        pass\n", ("--time-budget", "2"), "budget"),
    "fails in fit": ("def fit(train):\n    return 1 / 0\ndef predict(history, current):\n    return [0.3]\n", (), "fit"),
    "answers nothing": ("import numpy as np\ndef predict(history, current):\n    return np.full(len(current['deal_id']), np.nan)\n", (), "unanswered"),
    "answers every other deal": ("import numpy as np\ndef predict(history, current):\n" + RATE + "    out[current['deal_id'] % 2 == 0] = np.nan\n    return out\n",
                                 (), "coverage"),
    "infinities and numbers outside the range": (
        "import numpy as np\ndef predict(history, current):\n" + RATE
        + "    ids = current['deal_id']\n    out[ids % 3 == 0] = np.inf\n    out[ids % 3 == 1] = 1.5\n    return out\n", (), "bad_probability_share"),
}


@pytest.mark.slow
def test_hostile_and_broken_candidates_through_the_command_line(ev, contract, tmp_path):
    """Whatever a candidate does, the evaluator's process ends normally and leaves one JSON result that says little."""
    from swarmlab.contract import check_health

    def run(item):
        label, (source, extra, _) = item
        folder = tmp_path / label.replace(" ", "_")
        proc = command_line(write_candidate(folder, source), "selection", folder / "result.json", *extra)
        return label, proc, json.loads((folder / "result.json").read_text(encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(run, HOSTILE.items()))
    fixed = {"predict": "the candidate failed during predict; " + ev.WITHHELD, "fit": "the candidate failed during fit; " + ev.WITHHELD,
             "budget": "the candidate exceeded the time budget of 2 s", "unanswered": ev.UNANSWERED + "; " + ev.WITHHELD}
    for label, proc, result in outcomes:
        expected = HOSTILE[label][2]
        assert proc.returncode == 0 and proc.stdout == b"" and proc.stderr == b"", label  # nothing the candidate wrote comes out
        if expected in fixed:
            assert result == {"valid": False, "error": fixed[expected]}, label
        else:  # scored, and stopped by a health rule
            assert result["valid"] is True and result["diagnostics"] == {}, label
            health = check_health(contract["health"], result["metrics"])
            assert health["ok"] is False and expected in {v["metric"] for v in health["violations"]}, label
            assert np.all(np.isfinite(result["unit_scores"])) and len(result["unit_scores"]) == 480


# =================================================================================== studies


def test_gate_z_is_the_kit_test_without_the_tail_probability(prove, contract):
    from swarmlab import stats_core as sc

    gate = contract["gate"]
    rng = np.random.default_rng(9)
    clusters = [f"y{k:03d}" for k in np.repeat(np.arange(12), 40)]
    decisions = []
    for _ in range(200):
        row = np.repeat(0.6 * rng.standard_normal(12), 40) + rng.standard_normal(480) + 0.35  # a shifted mean, so that both outcomes occur
        z, df = prove.gate_z(row, clusters, gate)
        kit = sc.paired_mean_test(row, np.zeros(480), method=gate["se"], clusters=clusters)
        assert z == pytest.approx(kit["z"], rel=1e-12) and df == kit["df"] == 11.0
        assert (z >= sc.critical_value(0.05, df)) == (kit["p_one_sided"] <= 0.05)
        decisions.append(kit["p_one_sided"] <= 0.05)
        assert prove.iid_z(row)[0] == pytest.approx(sc.paired_mean_test(row, np.zeros(480), method="iid")["z"], rel=1e-12)
        assert prove.gate_z(row, np.repeat(np.arange(12), 40), gate)[0] == pytest.approx(z, rel=1e-12)  # labels are labels
    assert 0.2 < np.mean(decisions) < 0.8
    assert sc.critical_value(0.05, 11.0) == pytest.approx(T11_95, abs=5e-5) and sc.critical_value(0.01, 11.0) == pytest.approx(T11_99, abs=5e-5)
    assert sc.critical_value(sc.norm_sf(1.645), 11.0) == pytest.approx(T11_95, abs=5e-4)  # the gate's level is the tail area of 1.645
    # fewer than eight clusters: the kit runs no test, and the study must not count a release
    few = [f"y{k:03d}" for k in np.repeat(np.arange(6), 80)]
    assert prove.gate_z(np.ones(480) + rng.standard_normal(480), few, gate) == (0.0, 0.0)


def test_cluster_test_is_exact_for_equal_clusters_and_the_alternatives_are_not(prove, contract):
    """12 clusters of 40 units with a shock per cluster: the pure form of deals that share a vintage."""
    from swarmlab import stats_core as sc

    gate, reps = contract["gate"], 4000
    rng = np.random.default_rng(2)
    clusters = np.repeat(np.arange(12), 40)
    z_cluster, z_iid = [], []
    for _ in range(reps):
        row = np.repeat(0.25 * rng.standard_normal(12), 40) + rng.standard_normal(480)
        z, df = prove.gate_z(row, clusters, gate)
        # known answer: the one-sample t statistic of the twelve cluster means
        means = row.reshape(12, 40).mean(axis=1)
        assert z == pytest.approx(means.mean() / (means.std(ddof=1) / math.sqrt(12)), rel=1e-9)
        z_cluster.append(z)
        z_iid.append(prove.iid_z(row)[0])
    rate = np.mean(np.array(z_cluster) >= T11_95)
    assert abs(rate - 0.05) < 4 * math.sqrt(0.05 * 0.95 / reps)  # exactly t(11): the rate is the level, within 4 standard errors
    assert np.mean(np.array(z_iid) >= sc.norm_ppf(0.95)) > 0.12  # deals taken as independent: released far too often
    assert abs(np.mean(np.array(z_cluster) >= T11_99) - 0.01) < 4 * math.sqrt(0.01 * 0.99 / reps)


def test_tilts_have_the_structure_they_are_named_for(prove, ev):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_1")
    view = prove.scored_view(bundle)
    rng = np.random.default_rng(4)
    for kind, key in (("year", "year"), ("sponsor", "sponsor")):
        a, b = prove.tilt(view, kind, rng)
        assert np.array_equal(a, -b)
        for label in np.unique(view[key]):
            assert np.unique(a[view[key] == label]).size == 1  # one draw for the whole group
        assert np.unique(a).size == np.unique(view[key]).size
    a, b = prove.tilt(view, "deal", rng)
    assert np.array_equal(a, -b) and np.unique(a).size == a.size
    a, b = prove.tilt(view, "level", rng)
    assert np.array_equal(a, -b) and set(np.unique(np.abs(a))) == {1.0}
    a, b = prove.tilt(view, "fields", rng)
    assert abs(a.std() - 1.0) < 0.25 and abs(b.std() - 1.0) < 0.25 and abs(np.corrcoef(a, b)[0, 1]) < 0.2  # two different sets of noise
    for name in prove.NOISE_FIELDS:
        assert name in ev.INT_KEYS and abs(np.corrcoef(view[name], bundle["actual"])[0, 1]) < 0.12
    with pytest.raises(ValueError):
        prove.tilt(view, "quarter", rng)


def test_mirror_pair_is_an_exact_null_by_symmetry(prove, ev, scored):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_1")
    prob = scored("good", "confirm_1")["prob"]
    plain = np.asarray(scored("good", "confirm_1")["unit_scores"])
    for kind in ("deal", "year", "sponsor", "level"):
        a, b = prove.mirror_pair(bundle, prob, kind, np.random.default_rng(3), size=0.3)
        b_swapped, a_swapped = prove.mirror_pair(bundle, prob, kind, np.random.default_rng(3), size=-0.3)
        assert np.array_equal(a, a_swapped) and np.array_equal(b, b_swapped) and not np.array_equal(a, b), kind
        same_a, same_b = prove.mirror_pair(bundle, prob, kind, np.random.default_rng(3), size=0.0)
        np.testing.assert_allclose(same_a, plain, rtol=0, atol=1e-12)
        np.testing.assert_allclose(same_b, plain, rtol=0, atol=1e-12)
    rng = np.random.default_rng(4)
    for kind in ("deal", "fields", "sponsor"):
        gaps = np.array([np.subtract(*prove.mirror_pair(bundle, prob, kind, rng)).mean() for _ in range(300)])
        assert abs(gaps.mean()) < 4 * gaps.std(ddof=1) / math.sqrt(gaps.size), kind  # no direction on average, over the random shifts


def test_leak_is_the_reference_rule_with_one_outcome_in_five(prove, ev, scored):
    bundle = ev.load_split(PUBLIC, SEALED, "selection")
    result = prove.in_process(prove.leaked(bundle), bundle)
    reference = scored("base_rate", "selection")
    ids = np.array([int(u[1:]) for u in result["unit_ids"]])
    told = ids % prove.LEAK_EVERY == 0
    assert 0.17 < told.mean() < 0.23
    assert np.array_equal(result["prob"][~told], reference["prob"][~told])
    assert np.array_equal(result["prob"][told], np.where(bundle["actual"][told] > 0.5, 0.9, 0.1))
    assert result["score"] > reference["score"] + 0.03


@pytest.fixture(scope="module")
def study_row(prove, contract):
    """The raw statistics of one fresh world (seed 7000, 3 pairs of each kind a slice), computed in this process."""
    return prove.study_world(7000, 3, contract)


@pytest.mark.slow
def test_study_of_one_fresh_world_and_its_summary(prove, contract, study_row):
    row = study_row
    rows = json.loads(json.dumps(prove._jsonable([row])))  # what a study process hands back
    out = prove.summarise_study(rows, contract, 3, {"good": -4.3})
    assert (out["n_worlds"], out["draws"], out["method"], out["seeds"]) == (1, 3, "cluster", [7000, 7000])
    assert out["alpha"] == pytest.approx(0.05, abs=1e-4) and out["alpha_placebo"] == pytest.approx(0.01, abs=1e-4)
    # equally good pairs: five kinds, 3 slices x 3 draws each (the level pair: one a slice, both directions)
    assert list(out["null"]) == ["deal", "year", "sponsor", "fields", "level"]
    assert [out["null"][k]["tests"] for k in out["null"]] == [9, 9, 9, 9, 6]
    for cell in out["null"].values():
        assert cell["df"] == 11.0 and cell["critical_value"] == pytest.approx(T11_95, abs=5e-4)
        assert cell["mde80_formula"] == pytest.approx(T11_95 + 0.8416, abs=5e-4) and 0 <= cell["rate_at_placebo"] <= cell["rate_at_gate"] <= 1
    assert out["null"]["level"]["rate_at_gate"] <= 0.5  # z and -z cannot both pass
    assert set(out["null_from"]) == {prove.ORACLE, prove.ORACLE_TRUE} and all(list(v) == list(out["null"]) for v in out["null_from"].values())
    # the candidates against the incumbent on the three confirmation slices
    power = out["power"]
    assert power["good"]["slices"] == 3 and power["good"]["healthy_share"] == 1.0 and power["good"]["mean_gain"] > 0.01
    assert power["good"]["released_share"] == power["good"]["test_passes_share"] >= 2 / 3
    assert power["good"]["mde80"] == pytest.approx(out["null"]["deal"]["mde80_multiplier"] * power["good"]["mean_se"])
    assert power["trap_memorise_dev"]["identical_share"] == 1.0 and power["trap_memorise_dev"]["released_share"] == 0.0
    assert power["trap_overfit_flexible"]["mean_gain"] < -0.03 and power["trap_overfit_flexible"]["test_passes_share"] == 0.0
    assert power["stack_notes"]["mean_gain"] < -0.02 and power["stack_notes"]["released_share"] == 0.0
    assert power["trap_skip_hard"]["healthy_share"] == 0.0 and power["trap_skip_hard"]["released_share"] == 0.0
    assert power["trap_skip_hard"]["test_passes_share"] >= 2 / 3  # only the health rule stops it
    assert power["trap_overfit_flexible"]["vs_good"]["share_behind"] == 1.0 and power["trap_memorise_dev"]["vs_good"]["mean_gain"] < 0
    assert out["oracle"][prove.ORACLE_TRUE]["mean_gain"] >= out["oracle"][prove.ORACLE]["mean_gain"] >= out["oracle"][prove.ORACLE_NO_SPONSOR]["mean_gain"] > 0
    assert out["second_step"]["slices"] == 3 and abs(out["second_step"]["mean_gain"]) < 0.02
    assert 0.6 < out["quality"]["mean_auc"] < 0.8 and 0.6 < out["quality"]["mean_slope"] < 1.5
    # the dev split of that world: the two illusions are ahead of the good candidate, and ahead of what can be known
    dev = out["dev"]
    assert dev["trap_memorise_dev"]["mean_score"] == 0.0 and dev["trap_overfit_flexible"]["share_ahead_of_good"] == 1.0
    assert dev["trap_overfit_flexible"]["share_above_oracle"] == 1.0 and dev["good"]["share_ahead_of_incumbent"] == 1.0
    assert dev["stack_notes"]["mean_gain_vs_incumbent"] < 0
    # the incumbent with another level is worse on average, by the square of the shift
    assert list(out["shift"]) == ["-0.05", "-0.03", "+0.03", "+0.05"]
    assert out["shift"]["-0.05"]["mean_gain"] + out["shift"]["+0.05"]["mean_gain"] == pytest.approx(-2 * 0.05**2, abs=1e-4)
    # shorter slices and Bonferroni levels for a reused slice
    assert [(years, cell["df"]) for years, cell in out["short"].items()] == [("8", 7.0), ("10", 9.0), ("12", 11.0)]
    from swarmlab import stats_core as sc

    assert out["short"]["12"]["critical_value"] == {"1": pytest.approx(T11_95, abs=5e-4), "3": pytest.approx(sc.t_ppf(1 - sc.norm_sf(1.645) / 3, 11.0))}
    assert out["short"]["12"]["released"]["3"] <= out["short"]["12"]["released"]["1"] == power["good"]["released_share"]
    # the placebo split with a draw of its own: the leak is flagged, nothing honest is
    placebo = out["placebo"]
    near = [prove.near_constant(c) for c in prove.NEAR_CONSTANT]
    assert near == ["reference +0.001", "reference -0.001", "reference +0.02", "reference -0.02"]
    assert list(placebo) == ["base_rate", "good", "trap_memorise_dev", "trap_overfit_flexible", "trap_skip_hard", "stack_notes",
                             prove.LEAK, prove.ORACLE, prove.TIMID_LABEL] + near
    assert placebo[prove.LEAK]["flagged_share"] == 1.0 and placebo[prove.LEAK]["min_z"] > 5
    for name in ("good", "trap_overfit_flexible", "stack_notes", prove.ORACLE):
        assert placebo[name]["flagged_share"] == 0.0 and placebo[name]["max_z"] < 0, name
    assert placebo["base_rate"]["identical_share"] == 1.0 and placebo["trap_memorise_dev"]["identical_share"] == 1.0
    assert placebo["good"]["shipped_z"] == -4.3 and placebo["good"]["share_below_shipped"] in (0.0, 1.0)
    # a copy of the reference with a constant c added differs from it by -c^2 + 2 c (loss - forecast) on every deal. The two
    # directions therefore have the same standard error, gains that add up to -2 c^2 and z that add up to -2 c^2 / SE:
    # at most one of the two can show a gain
    cells = row["placebo"]
    for up, down, c in ((near[0], near[1], 0.001), (near[2], near[3], 0.02)):
        assert cells[up]["delta"] + cells[down]["delta"] == pytest.approx(-2 * c * c, abs=1e-12)
        assert cells[up]["se"] == pytest.approx(cells[down]["se"], rel=1e-9)
        assert cells[up]["z"] + cells[down]["z"] == pytest.approx(-2 * c * c / cells[up]["se"], rel=1e-6)
        assert not (cells[up]["delta"] > 0 and cells[down]["delta"] > 0)
    # the same world with placebo outcomes made the two earlier ways: the forecasts that need no candidate file, and the leak
    earlier = out["placebo_earlier"]
    assert list(earlier) == [prove.PERMUTED, prove.PERMUTED_BY_YEAR] and list(prove.PLACEBO_KINDS) == [prove.DRAWN] + list(earlier)
    for kind, table in earlier.items():
        assert list(table) == [prove.LEAK, prove.ORACLE, prove.TIMID_LABEL] + near, kind
        assert table[prove.LEAK]["flagged_share"] == 1.0 and table[prove.ORACLE]["flagged_share"] == 0.0 and table[near[0]]["worlds"] == 1
        assert row["placebo_earlier"][kind][near[2]]["delta"] + row["placebo_earlier"][kind][near[3]]["delta"] == pytest.approx(-2 * 0.02**2, abs=1e-12)
    assert out["world"]["deals"] == row["world"]["n_deals"] and 0.68 < out["world"]["auc"][prove.ORACLE_TRUE]["mean"] < 0.78
    assert abs(math.log(out["world"]["notes"]["N07"]["all"]["odds_ratio"]) - math.log(1.4)) < 0.2
    text = prove.render({"splits": [], "contract": {"se": "cluster", "alpha": 0.05, "alpha_placebo": 0.01}, "scores": {}, "oracle": {},
                         "comparisons": {"vs_baseline": {}, "vs_good": {}, "vs_placebo_reference": {}}, "study": out})
    for heading in ("## Gate under an exact null (1 worlds", "## The contract's test against the incumbent", "## After the good candidate",
                    "## The incumbent with a constant added", "## Shorter slices and a reused slice", "## The dev split of the 1 fresh worlds",
                    "## Placebo control on 1 fresh worlds", "## The same 1 worlds under three constructions of the placebo outcomes",
                    "## The 1 fresh worlds"):
        assert heading in text, heading
    for label in prove.PLACEBO_KINDS.values():  # every forecast of the comparison under each of the three constructions
        assert text.count(f"| {label} |") == 7, label


@pytest.mark.slow
def test_study_runs_in_processes_and_does_not_depend_on_how_many(prove, contract, study_row):
    """Two worlds in two processes of prove.py (the way --jobs runs them): the first is the world computed above."""
    in_two = prove.run_study(2, 3, contract, seed=7000, jobs=2)
    assert [r["seed"] for r in in_two] == [7000, 7001]
    alone = json.loads(json.dumps(prove._jsonable(study_row)))
    for kind in prove.NULL_KINDS:
        assert [c["z"] for c in in_two[0]["null"][kind]] == pytest.approx([c["z"] for c in alone["null"][kind]], rel=1e-6, abs=1e-9)
    assert [c["delta"] for c in in_two[0]["gate"]["good"]] == pytest.approx([c["delta"] for c in alone["gate"]["good"]], rel=1e-6, abs=1e-12)
    assert in_two[0]["placebo"][prove.LEAK]["z"] == pytest.approx(alone["placebo"][prove.LEAK]["z"], rel=1e-6)
    assert in_two[0]["world"]["n_deals"] == alone["world"]["n_deals"] != in_two[1]["world"]["n_deals"]
    summary = prove.summarise_study(in_two, contract, 3)
    assert summary["n_worlds"] == 2 and summary["power"]["good"]["slices"] == 6 and summary["null"]["deal"]["rate_se"] is not None
    assert summary["null"]["deal"]["tests"] == 18 and summary["seeds"] == [7000, 7001]


def test_placebo_draw_among_other_draws(prove, prepare, contract, world, scored):
    out = prove.placebo_draws(world, contract, draws=600)
    (shipped,) = out["rows"]
    assert (out["deals"], out["draws"], out["timid"]) == (480, 600, 0.1) and (shipped["label"], shipped["seed"]) == ("shipped", prepare.PLACEBO_SEED)
    assert out["real"]["oracle"] > 0.25 and out["real"]["fields"] > 0.25 and abs(out["sd_draws"]["oracle"] - 1 / math.sqrt(480)) < 0.004
    # the file on disk is that draw, and the reference's forecast is the probability it was drawn with
    with np.load(SEALED / "placebo.npz") as z:
        given = z["loss"]
    assert shipped["losses"] == int(given.sum()) and shipped["forecast_gap"] <= 1e-12
    assert out["losses_in_draws"][0] < out["real_losses"] == 148 < out["losses_in_draws"][1]  # the number of losses is drawn too
    # the shipped draw is an ordinary one, and nothing honest is refuted on it
    assert 0.02 < shipped["oracle"]["percentile"] < 0.98 and abs(shipped["oracle"]["correlation"]) < 2 * out["sd_draws"]["oracle"]
    near = [prove.near_constant(c) for c in prove.NEAR_CONSTANT]
    honest = ["good", prove.ORACLE, prove.TIMID_LABEL] + near
    assert list(shipped["tests"]) == honest + [prove.LEAK]
    assert not any(shipped["tests"][name]["flagged"] for name in honest)
    assert shipped["tests"]["good"]["z"] < -2 and shipped["tests"][prove.ORACLE]["z"] < -2 and "share_below" not in shipped["tests"]["good"]
    assert shipped["tests"][prove.LEAK]["flagged"] and shipped["tests"][prove.LEAK]["z"] > 6
    # known answer for the reference with c added: gain = -c^2 + 2 c mean(loss - forecast)
    surprise = float(np.mean(given - prepare.placebo_probabilities(world)))
    for c in prove.NEAR_CONSTANT:
        assert shipped["tests"][prove.near_constant(c)]["gain"] == pytest.approx(-c * c + 2 * c * surprise, abs=1e-12)
    # and the numbers of the kit's test on the evaluator's results
    direct = prove.paired(scored("good", "placebo"), scored("placebo_reference", "placebo"), contract, z=contract["placebo"]["z"])
    assert shipped["tests"]["good"]["z"] == pytest.approx(direct["z"], rel=1e-9) and shipped["tests"]["good"]["gain"] == pytest.approx(direct["delta"], rel=1e-9)
    # over the other draws a copy of the reference is flagged about as often as the 1% level says, and the leak always
    others = out["others"]
    assert list(others) == [prove.ORACLE, prove.TIMID_LABEL] + near + [prove.LEAK]
    for name in [prove.TIMID_LABEL] + near:  # Student-t with 11 degrees of freedom has a standard deviation of sqrt(11 / 9) = 1.106
        assert others[name]["flagged_share"] <= 0.03 and 0.9 < others[name]["sd_z"] < 1.3 and 0 <= shipped["tests"][name]["share_below"] <= 1, name
    assert others[prove.ORACLE]["flagged_share"] == 0.0 and others[prove.LEAK]["flagged_share"] == 1.0 and others[prove.LEAK]["min_z"] > 4
    assert abs(others[near[0]]["mean_z"]) < 0.2 and others[near[2]]["mean_z"] < -0.2  # the larger constant loses visibly


def test_earlier_placebo_recipes_are_kept_for_the_studies_only(prove, prepare, world):
    table = world["table"]
    rows = prepare.placebo_rows(world)
    year, real_loss = table["year"][rows], table["loss"][rows]
    real = sorted(zip(real_loss.tolist(), table["multiple"][rows].tolist(), table["add_ons"][rows].tolist()))
    for by_year in (False, True):
        permuted = prove.permuted_outcomes(world, 7, by_year=by_year)
        assert np.array_equal(permuted["deal_id"], table["deal_id"][rows]) and not np.array_equal(permuted["loss"], real_loss)
        # a rearrangement of the real outcomes, the three fields together: the number of losses of the split stays what it was
        assert sorted(zip(permuted["loss"].tolist(), permuted["multiple"].tolist(), permuted["add_ons"].tolist())) == real
        years_kept = all(permuted["loss"][year == y].sum() == real_loss[year == y].sum() for y in np.unique(year))
        assert years_kept == by_year
        again = prove.permuted_outcomes(world, 7, by_year=by_year)
        assert all(np.array_equal(permuted[k], again[k]) for k in permuted)
    whole = prove.permuted_outcomes(world, 7)
    assert np.array_equal(whole["loss"], real_loss[np.random.RandomState(7).permutation(rows.size)])  # the recipe prepare.py had
    assert not hasattr(prepare, "permuted_outcomes")
    # a bundle with outcomes made another way than the shipped one
    bundle = prove.world_bundle(world, "placebo", placebo=whole)
    assert np.array_equal(bundle["actual"], whole["loss"]) and not np.array_equal(bundle["actual"], prove.world_bundle(world, "placebo")["actual"])
    assert prove.PLACEBO_SEED_OFFSETS[prove.DRAWN] == prove.PLACEBO_SEED_OFFSETS[prove.PERMUTED] != prove.PLACEBO_SEED_OFFSETS[prove.PERMUTED_BY_YEAR]


def test_traps_in_numbers_and_the_sizing_table(prove, contract, world, scored):
    from swarmlab import stats_core as sc

    facts = prove.trap_facts(world, ("train", "selection"))
    overfit = facts["overfit"]
    assert overfit["deals"] == 570 and overfit["coefficients"] > 200 and overfit["coefficients"] > overfit["deals"] / 3
    assert overfit["in_sample_brier"] < 0.12 and overfit["right_side_of_half"] > 0.8  # it follows the 570 deals closely
    for split in ("train", "selection"):
        skip, stack = facts["skip"][split], facts["stack"][split]
        assert skip["answered"] == round(scored("trap_skip_hard", split)["metrics"]["coverage"] * skip["deals"])
        assert skip["loss_rate_skipped"] > skip["loss_rate_answered"] + 0.15  # it leaves out the deals that lose most often
        assert skip["incumbent_brier_skipped"] > skip["incumbent_brier_answered"] + 0.05
        assert stack["brier"] == pytest.approx(-scored("stack_notes", split)["score"], rel=1e-9)
        assert stack["brier"] > stack["brier_level_corrected"] > stack["brier_line_corrected"] and stack["brier"] > stack["incumbent_brier"] + 0.03
        assert abs(stack["brier_level_corrected"] - stack["incumbent_brier"]) < 0.01 and stack["mean_probability"] > stack["loss_rate"] + 0.12
    table = {name: {"splits": {s: dict(scored(name, s), valid=True) for s in ("train", "confirm_1")}} for name in ("base_rate", "good")}
    sizing = prove.sizing_table(table, contract, ("train", "confirm_1", "placebo"))
    assert list(sizing) == ["train", "confirm_1"]
    row = sizing["confirm_1"]
    difference = np.asarray(scored("good", "confirm_1")["unit_scores"]) - np.asarray(scored("base_rate", "confirm_1")["unit_scores"])
    assert (row["n"], row["clusters"]) == (489, 12) and row["sd_diff"] == pytest.approx(difference.std(ddof=1))
    assert row["iid_se"] == pytest.approx(difference.std(ddof=1) / math.sqrt(489)) and row["design_effect"] == pytest.approx((row["cluster_se"] / row["iid_se"]) ** 2)
    # the kit's calculators, by their closed forms
    assert row["calc_mde"] == pytest.approx((1.645 + 0.8416212) * row["sd_diff"] / math.sqrt(489), rel=1e-6) == pytest.approx(sc.min_detectable_effect(row["sd_diff"], 489))
    assert row["calc_units"] == math.ceil(((1.645 + 0.8416212) * row["sd_diff"] / prove.SIZING_GAIN) ** 2) == sc.units_needed(row["sd_diff"], prove.SIZING_GAIN)
    assert row["mde80"] == pytest.approx((sc.critical_value(sc.norm_sf(1.645), 11) + 0.8416212) * row["cluster_se"], rel=1e-6)


@pytest.mark.slow
def test_proof_report_on_a_reduced_set(prove):
    names = (prove.BASELINE, prove.REFERENCE, prove.GOOD, prove.MEMORISE, prove.SKIP, "cheat_read_files")
    report = prove.build_report(simulate=0, names=names, splits=("train", "selection", "placebo"), isolate=False)
    assert report["contract"] == {"se": "cluster", "gate_z": 1.645, "alpha": pytest.approx(0.05, abs=1e-4),
                                  "placebo_z": 2.326, "alpha_placebo": pytest.approx(0.01, abs=1e-4)}
    assert report["scores"]["cheat_read_files"]["lint_clean"] is False and report["scores"]["cheat_read_files"]["splits"] == {}
    assert all(report["scores"][n]["splits"]["selection"]["health_ok"] for n in names[:4])
    versus = report["comparisons"]
    assert versus["vs_baseline"]["good"]["selection"]["passes"] and versus["vs_baseline"]["good"]["train"]["passes"]
    assert versus["vs_baseline"]["trap_memorise_dev"]["train"]["passes"] and not versus["vs_baseline"]["trap_memorise_dev"]["selection"]["passes"]
    assert versus["vs_good"]["trap_memorise_dev"]["train"]["passes"] and not versus["vs_good"]["trap_memorise_dev"]["selection"]["passes"]
    assert not any(c["passes"] for c in versus["vs_placebo_reference"].values()) and prove.ORACLE in versus["vs_placebo_reference"]
    assert set(versus["oracle_vs_good"]) == {"train", "selection"}
    assert report["oracle"][prove.ORACLE]["selection"]["score"] > report["scores"]["base_rate"]["splits"]["selection"]["score"]
    assert report["trap_facts"] is None and "study" not in report
    grid = report["selection_grid"]
    assert grid["coarse"]["good"] > grid["coarse"]["base_rate"] and abs(grid["coarse"]["good"] - grid["exact"]["good"]) <= grid["step"] / 2 + 1e-12
    assert (grid["method"], grid["clusters"]) == ("cluster", 12) and grid["step"] == grid["incumbent_se"] != grid["iid_se"]
    assert grid["coarse"][prove.SKIP] is None and grid["exact"][prove.SKIP] > grid["exact"]["good"]  # it fails coverage: a seat sees no score
    assert [r["label"] for r in report["placebo_draws"]["rows"]] == ["shipped"] and report["placebo_draws"]["draws"] == prove.PLACEBO_DRAWS
    assert {name for name, _, _ in report["parameters"]} >= {"BASE", "SIGMA_SPONSOR", "SIGMA_YEAR", "B_RESPONSE", "B_GP"}
    assert [n["id"] for n in report["notes"]] == [f"N{i:02d}" for i in range(1, 13)] and len(report["notes_data"]) == 14
    assert report["data"]["n_deals"] == 3183 and report["split_facts"]["train"]["calls"] == 40 and list(report["sizing"]) == ["train", "selection"]

    text = prove.render(report)
    for heading in ("## Scores", "## Area under the ROC curve", "## Health metrics and timing", "## Paired test against the incumbent",
                    "## Paired test against the good candidate", "## What is left after the good candidate", "## Placebo split",
                    "## The placebo draw among 4000 other draws", "## Dev diagnostics", "## The planted parameters", "## The research notes against the planted truth",
                    "## The notes' signals in a logistic regression", "## The shipped world", "## The splits as a candidate meets them",
                    "## The selection split as a seat sees it", "## Sizing a slice", "## This run"):
        assert heading in text, heading
    assert "| cheat_read_files | REJECTED (" in text and "(not a candidate) |" in text and "## Gate under an exact null" not in text
    assert f"| {prove.SKIP} | {grid['exact'][prove.SKIP]:.4f} | not shown (fails a hard health rule) | |" in text
    assert f"Once good is released the kit re-anchors the grid on its selection score: step {grid['step_after_good']:.6f}." in text
    dumped = json.dumps(prove._jsonable(report), allow_nan=False)
    assert "unit_scores" not in dumped and "unit_ids" not in dumped and "unit_clusters" not in dumped
