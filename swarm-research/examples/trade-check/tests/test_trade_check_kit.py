"""The trade-check example beyond one process: the worker, the command line, the studies of tools/prove.py.

Tests that start Python processes (an evaluation is an evaluator plus the worker it launches) or run
a study on a fresh world are marked ``slow``.  The run through the kit itself is in
``test_trade_check_e2e.py``.

Known answers that do not come from the code under test:

* independent Gaussian units: the contract's test (equal-weighted cosine long-run variance, Student-t
  reference) must reject near its nominal level; the kit measured 0.053 on slices of 60 such units.
* the 5% one-sided critical value of Student-t with 7 degrees of freedom is 1.8946 (tables), and 80
  days give floor(0.4 * 80^(2/3)) = 7 cosine terms.
* a mirror pair and a swap pair are exact nulls by symmetry: exchanging the two checkers of a pair
  exchanges their scores.
* the sign of a Gaussian AR(1) with coefficient sin(pi r / 2) has lag-1 correlation r (the arcsine law).
* the counts of the shipped world quoted in ANSWER_KEY.md, recounted here from the tickets.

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

import numpy as np  # noqa: E402
import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
TESTING = EXAMPLE / "candidates_for_testing"
T7_95 = 1.8946  # one-sided 5% point of Student-t with 7 degrees of freedom
SHARES = "import numpy as np\ndef _rows(day):\n    return np.tile([0.92, 0.016, 0.016, 0.016, 0.016, 0.016], (day['tickets']['seq'].size, 1))\n"

PROBE = (
    "import os\nimport sys\n"
    "ARGV = list(sys.argv)\n"
    "LEFT_ON_STDIN = sys.stdin.read()\n"
    "THREADS = os.environ.get('OPENBLAS_NUM_THREADS')\n" + SHARES +
    "def check(day):\n"
    "    assert len(ARGV) == 1, ARGV\n"
    "    assert LEFT_ON_STDIN == ''\n"
    "    assert THREADS == '1'\n"
    "    print('to-stdout')\n"
    "    sys.stderr.write('to-stderr\\n')\n"
    "    os.write(1, b'raw-fd-1\\n')\n"
    "    return _rows(day)\n")
WORDS = "{'apple', 'birch', 'cedar', 'damson', 'elder', 'fig', 'grape', 'hazel', 'iris', 'juniper'}"
SET_ORDER = (  # the order in which a set of strings is iterated follows the interpreter's hash seed
    "import numpy as np\n"
    f"RANK = sum(i * ord(word[0]) for i, word in enumerate({WORDS}))\n"
    "def check(day):\n"
    "    clean = 0.9 + RANK / 1e6\n"
    "    return np.tile([clean] + [(1.0 - clean) / 5.0] * 5, (day['tickets']['seq'].size, 1))\n")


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
    assert json.dumps(result, sort_keys=True) == json.dumps(scored("baseline", "selection"), sort_keys=True)
    assert len(result["unit_ids"]) == 80 and result["unit_ids"][0] == "d0251" and result["diagnostics"] == {}
    # rows with NaN in them cross the process boundary unchanged, and so do the health metrics they cause
    skip = ev.evaluate(TESTING / "trap_skip_unpriced.py", "selection", PUBLIC, SEALED)
    inside = scored("trap_skip_unpriced", "selection")
    assert skip["valid"] and skip["metrics"] == pytest.approx(inside["metrics"], rel=1e-9)
    assert skip["unit_scores"] == pytest.approx(inside["unit_scores"], rel=1e-6, abs=1e-9) and skip["metrics"]["coverage"] < 1.0
    # a fitted candidate on the dev split: the worker builds the same training view from the tables it is sent
    good = ev.evaluate(TESTING / "good.py", "train", PUBLIC, SEALED)
    assert good["valid"] and good["unit_scores"] == pytest.approx(scored("good", "train")["unit_scores"], rel=1e-6, abs=1e-9)
    assert good["diagnostics"]["by_class"]["duplicate"]["tickets"] == scored("good", "train")["diagnostics"]["by_class"]["duplicate"]["tickets"]


@pytest.mark.slow
def test_worker_keeps_the_candidate_away_from_the_protocol_and_the_arguments(ev, tmp_path, capfd):
    probe = write_candidate(tmp_path, PROBE)
    plain = write_candidate(tmp_path, SHARES + "def check(day):\n    return _rows(day)\n", "plain.py")
    held_out = ev.evaluate(probe, "selection", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert held_out["valid"] and held_out["unit_scores"] == ev.evaluate(plain, "selection", PUBLIC, SEALED, isolate=False)["unit_scores"]
    assert out == "" and err == ""  # on a held-out split everything the candidate writes is discarded
    dev = ev.evaluate(probe, "train", PUBLIC, SEALED)
    out, err = capfd.readouterr()
    assert dev["valid"] and dev["unit_scores"] == ev.evaluate(plain, "train", PUBLIC, SEALED, isolate=False)["unit_scores"]
    assert out == "" and all(word in err for word in ("to-stdout", "to-stderr", "raw-fd-1"))  # on dev it goes to stderr


@pytest.mark.slow
def test_worker_death_and_time_budget_end_in_a_result(ev, tmp_path, capfd):
    gone = write_candidate(tmp_path, "import os\n" + SHARES + "def check(day):\n    os._exit(7)\n", "gone.py")
    assert ev.evaluate(gone, "train", PUBLIC, SEALED) == {
        "valid": False, "error": "the candidate's process ended during check (a crash, an exit call, or a malformed reply)"}
    assert ev.evaluate(gone, "selection", PUBLIC, SEALED) == {"valid": False, "error": "the candidate failed during check; " + ev.WITHHELD}
    hang = write_candidate(tmp_path, SHARES + "def check(day):\n    while True:\n        pass\n", "hang.py")
    assert ev.evaluate(hang, "selection", PUBLIC, SEALED, budget_s=1.5) == {"valid": False, "error": "the candidate exceeded the time budget of 1.5 s"}
    slow_fit = write_candidate(tmp_path, SHARES + "def fit(train):\n    while True:\n        pass\ndef check(day):\n    return _rows(day)\n", "fit.py")
    assert ev.evaluate(slow_fit, "train", PUBLIC, SEALED, budget_s=1.5) == {"valid": False, "error": "the candidate exceeded the time budget of 1.5 s"}
    raises = write_candidate(tmp_path, SHARES + "def check(day):\n    raise ValueError('SECRET %r' % day['tickets']['premium'].tolist())\n", "raises.py")
    assert ev.evaluate(raises, "vault", PUBLIC, SEALED) == {"valid": False, "error": "the candidate failed during check; " + ev.WITHHELD}
    assert "SECRET" in ev.evaluate(raises, "train", PUBLIC, SEALED)["error"]
    capfd.readouterr()


@pytest.mark.slow
def test_worker_hash_seed_does_not_depend_on_the_caller(tmp_path):
    """Two direct command-line runs, started with different PYTHONHASHSEED values, give a candidate that
    iterates a set of strings the same unit scores: the worker's hash seed is fixed by the evaluator."""
    rank = f"print(sum(i * ord(word[0]) for i, word in enumerate({WORDS})))"
    ranks = {subprocess.run([sys.executable, "-B", "-c", rank], capture_output=True, text=True, timeout=60,
                            env=dict(os.environ, PYTHONHASHSEED=seed)).stdout for seed in ("1", "2")}
    assert len(ranks) == 2  # under these two seeds the candidate's own answers differ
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
def test_placebo_reference_answers_the_distribution_of_the_placebo_labels(prepare, ev, world):
    """The shipped reference, run in the worker process on the shipped placebo split, gives every ticket exactly the
    class distribution its placebo label was drawn from (``prepare.placebo_probabilities``)."""
    bundle = ev.load_split(PUBLIC, SEALED, "placebo")
    rows = ev.run_candidate_isolated(PROBLEM / "baseline" / "placebo_reference.py", bundle)
    drawn_from = prepare.placebo_probabilities(world)
    assert rows.shape == drawn_from.shape == (1503, 6) and np.abs(rows - drawn_from).max() <= 1e-12
    assert np.array_equal(bundle["labels"], prepare.placebo_labels(world))


def test_worker_mode_refuses_malformed_invocations(ev):
    assert ev.main(["--worker"]) == 2
    assert ev.main(["--worker", "candidate.py", "verbose"]) == 2


# ================================================================== the shipped world, counted


def test_planted_summary_counts_what_the_answer_key_quotes(prove, world):
    pl = prove.planted_summary(world)
    tk = world["tickets"]
    label = tk["label"]
    assert pl["tickets"] == 12804 and round(pl["tickets_per_day"], 1) == 19.7
    assert sum(pl["purpose"].values()) == pytest.approx(1.0) and sum(pl["product"].values()) == pytest.approx(1.0) and sum(pl["market_states"].values()) == pytest.approx(1.0)
    # every wrong ticket is in exactly one row of the table of details
    assert {k: sum(r["tickets"] for r in by.values()) for k, by in pl["details"].items()} == {
        name: int((label == k).sum()) for k, name in enumerate(prove.CLASSES) if k}
    assert {k: {d: r["tickets"] for d, r in by.items()} for k, by in pl["details"].items()} == {
        "price": {"atm": 40, "gross": 85, "spread": 67}, "side": {"exchanged": 200}, "size": {"x0.1": 92, "x10": 95, "x100": 19},
        "duplicate": {"copy": 188}, "stale": {"yesterday": 196}}
    assert pl["details"]["stale"]["yesterday"]["unchanged"] == 21 == pl["stale_by_market"]["closed"]["unchanged"] == pl["stale_by_market"]["closed"]["tickets"]
    assert sum(r["tickets"] for r in pl["stale_by_market"].values()) == 196 and pl["details"]["price"]["gross"]["within_wide"] == 0
    assert sum(pl["side_by_context"].values()) == 200 and pl["side_by_context"]["hedge"] == pl["hedges"]["side"] == pl["hedges"]["side_adding"]
    assert pl["hedges"]["clean_adding"] == 0 and pl["hedges"]["clean"] > 3000
    z = pl["size"]
    assert z["hedge"] + z["erratic_client"] + z["block_client"] + z["other"] == z["tickets"] == 206 and z["over_limit"] == 25 and z["clean_over_limit"] == 0
    c = pl["counterparties"]
    assert (len(c["one_way"]), len(c["splitters"]), len(c["block"]), len(c["erratic"]), len(c["problem"]), len(c["fx_clients"])) == (8, 8, 3, 7, 4, 10)
    assert c["one_way_usual_side"] == c["one_way_clean"] and 0.2 <= c["split_range"][0] <= c["split_range"][1] <= 0.35
    tw = pl["twins"]
    assert tw["clean"] == tw["clean_of_splitters"] == 564 and tw["duplicates"] == tw["duplicates_repeating"] == 188 and tw["other_classes_repeating"] == 0
    assert pl["tell"] == {"public_wrong": 381, "public_wrong_tagged": 381, "public_clean": 4614, "public_clean_tagged": 0, "later": 7809, "later_tagged": 0}
    assert pl["problem"] == {"public": [146, 509], "later": [54, 781]} and pl["others"] == {"public": [235, 4486], "later": [547, 7028]}
    twin = prove.repeats_earlier_ticket(tk)
    brute = [any(all(tk[f][i] == tk[f][j] for f in ("desk", "counterparty", "underlying", "product", "side", "quantity", "strike", "expiry_days",
                                                    "premium", "purpose")) for j in np.flatnonzero(tk["day"] == tk["day"][i]) if j < i)
             for i in np.flatnonzero(tk["day"] <= 12)]
    assert twin[tk["day"] <= 12].tolist() == brute and sum(brute) > 3
    summary = prove.data_summary(world)
    assert summary["periods"]["train"] == {"days": 250, "tickets": 4995, "by_class": {"clean": 4614, "price": 82, "side": 79, "size": 61, "duplicate": 80, "stale": 79},
                                           "wrong_share": pytest.approx(381 / 4995)}
    assert [summary["periods"][s]["tickets"] for s in prove.HELD_OUT] == [1503, 1627, 1607, 1502, 1570]
    assert summary["tickets_per_day"] == [10, 31] and summary["book_size"] == [560, 725] and summary["bytes"] < 3_000_000
    text = "\n".join(prove._planted_lines(pl))
    assert "381 of 381 wrong public tickets" in text and "0 of 7809 later tickets" in text and "| price | gross | 85 | 0 | 0 | 0 |" in text


# =================================================================================== studies


def test_ar1_draws_have_the_requested_persistence(prove):
    rng = np.random.default_rng(4)
    r = 0.8
    z = prove._ar1_normal(rng, (40000, 3), math.sin(0.5 * math.pi * r))
    assert z.shape == (40000, 3) and abs(z.mean()) < 0.03 and z.var() == pytest.approx(1.0, rel=0.05)
    assert np.corrcoef(z[1:, 0], z[:-1, 0])[0, 1] == pytest.approx(math.sin(0.5 * math.pi * r), abs=0.01)
    sign = np.where(z > 0, 1.0, -1.0)
    assert np.corrcoef(sign[1:, 1], sign[:-1, 1])[0, 1] == pytest.approx(r, abs=0.02)  # the arcsine law: a coin with persistence r
    assert np.corrcoef(z[:, 0], z[:, 1])[0, 1] == pytest.approx(0.0, abs=0.05)
    white = prove._ar1_normal(rng, (20000, 1), 0.0)
    assert abs(np.corrcoef(white[1:, 0], white[:-1, 0])[0, 1]) < 0.02


def test_null_pairs_are_exact_nulls_by_symmetry(prove, ev, world):
    bundle = ev.load_split(PUBLIC, SEALED, "confirm_1")
    fitted = {name: prove._fitted(name, bundle["train"]) for name in ("placebo_reference", "baseline")}
    rows = ev.run_candidate(fitted["baseline"], bundle)
    other = ev.run_candidate(fitted["placebo_reference"], bundle)
    day, n_days = ev.ticket_days(bundle), bundle["days"].size
    plain = ev.score_rows(rows, bundle["labels"], day, n_days)["unit_scores"]
    plain_other = ev.score_rows(other, bundle["labels"], day, n_days)["unit_scores"]
    for rho in (0.0, 0.8):
        a, b = prove.mirror_pair(bundle, rows, np.random.default_rng(3), size=0.5, rho=rho)
        b_swapped, a_swapped = prove.mirror_pair(bundle, rows, np.random.default_rng(3), size=-0.5, rho=rho)
        assert np.array_equal(a, a_swapped) and np.array_equal(b, b_swapped) and not np.array_equal(a, b)
        same_a, same_b = prove.mirror_pair(bundle, rows, np.random.default_rng(3), size=0.0, rho=rho)
        assert np.allclose(same_a, plain, atol=1e-12) and np.array_equal(same_a, same_b)
        a, b = prove.swap_pair(bundle, rows, other, np.random.default_rng(3), rho=rho)
        b_swapped, a_swapped = prove.swap_pair(bundle, other, rows, np.random.default_rng(3), rho=rho)
        assert np.array_equal(a, a_swapped) and np.array_equal(b, b_swapped) and not np.array_equal(a, b)
        assert np.allclose(a + b, plain + plain_other, atol=1e-12)  # every ticket is answered once from each set
        same_a, same_b = prove.swap_pair(bundle, rows, rows, np.random.default_rng(3), rho=rho)
        assert np.array_equal(same_a, plain) and np.array_equal(same_b, plain)
    # sides by volatility: one coin per underlying, so the other side of every underlying is the other checker
    above = prove.volatility_sides(world, bundle["days"])
    assert above.shape == (80, 5) and above.dtype == bool and prove.design_key(prove.VOLATILITY_SWAP, None) in prove.STRESS_DESIGNS
    held_out = prove.volatility_sides(world, np.arange(251, 651)).sum(axis=0)  # the median of the 400 held-out days: half are above it
    assert held_out.max() <= 200 and held_out.min() >= 190
    a, b = prove.swap_pair(bundle, rows, other, np.random.default_rng(3), above=above)
    b_swapped, a_swapped = prove.swap_pair(bundle, rows, other, np.random.default_rng(3), above=~above)
    assert np.array_equal(a, a_swapped) and np.array_equal(b, b_swapped) and not np.array_equal(a, b)
    assert np.allclose(a + b, plain + plain_other, atol=1e-12)
    always = np.ones((80, 5), dtype=bool)  # an underlying that stays on one side: one checker answers for it on every day
    a, b = prove.swap_pair(bundle, rows, other, np.random.default_rng(3), above=always)
    coin = np.random.default_rng(3).random(5) < 0.5
    und, day = bundle["tables"]["ticket_underlying"][bundle["rows"]], ev.ticket_days(bundle)
    assert np.array_equal(a, ev.score_rows(np.where(coin[und][:, None], rows, other), bundle["labels"], day, 80)["unit_scores"])
    rng = np.random.default_rng(4)
    gaps = np.array([np.subtract(*prove.swap_pair(bundle, rows, other, rng)).mean() for _ in range(300)])
    assert abs(gaps.mean()) < 4 * gaps.std(ddof=1) / np.sqrt(gaps.size)
    gaps = np.array([np.subtract(*prove.mirror_pair(bundle, rows, rng)).mean() for _ in range(300)])
    assert abs(gaps.mean()) < 4 * gaps.std(ddof=1) / np.sqrt(gaps.size)


def test_gate_decision_is_the_kit_test(prove, contract):
    from swarmlab import stats_core as sc

    rng = np.random.default_rng(9)
    alpha = sc.norm_sf(contract["gate"]["z"])
    assert sc.ewc_dof(80) == 7 and sc.critical_value(0.05, 7.0) == pytest.approx(T7_95, abs=5e-5)
    decisions = []
    for _ in range(200):
        a, b = rng.standard_normal(80) + 0.25, rng.standard_normal(80)
        verdict = prove.gate_decision(a, b, contract)
        kit = sc.paired_mean_test(a, b, method="ewc", lags=None)
        assert verdict["z"] == pytest.approx(kit["z"], rel=1e-12) and verdict["df"] == kit["df"] == 7.0
        assert verdict["passes"] == (kit["delta"] > 0 and kit["p_one_sided"] <= alpha)
        assert verdict["shortfall"] == pytest.approx(sc.critical_value(alpha, 7.0) - kit["z"], rel=1e-9, abs=1e-9)
        assert verdict["passes"] == (verdict["shortfall"] <= 1e-12)
        decisions.append(verdict["passes"])
        strict = prove.gate_decision(a, b, contract, z=contract["placebo"]["z"])
        assert strict["z"] == verdict["z"] and (not strict["passes"] or verdict["passes"])
        # the two other verdicts on the same statistic: the placebo control's, and the gate's without the minimum gain
        assert verdict["refuted"] == strict["passes"] and strict["refuted"] is None
        assert verdict["passes_without_floor"] == (kit["delta"] > 0 and kit["p_one_sided"] <= alpha) and (verdict["passes_without_floor"] or not verdict["passes"])
    assert 0.2 < np.mean(decisions) < 0.8  # a shifted mean, so that both outcomes occur
    other = prove.gate_variant(contract, 2)
    assert other["gate"]["ewc_dof"] == 2 and contract["gate"].get("ewc_dof") is None and prove.gate_variant(contract, None)["gate"]["ewc_dof"] is None
    assert prove.gate_decision(a, b, other)["df"] == 2.0
    assert prove.in_blocks(np.arange(12.0), 5).tolist() == [2.0, 7.0] and prove.in_blocks(np.arange(80.0), 5).size == 16
    assert prove.in_blocks(np.arange(6.0), 1).tolist() == list(range(6))


@pytest.mark.slow
def test_contract_test_keeps_its_level_on_independent_days(prove, contract):
    """80 independent Gaussian unit differences with mean zero: every release is a false one."""
    rng = np.random.default_rng(2)
    reps = 3000
    zero = np.zeros(80)
    released = np.mean([prove.gate_decision(rng.standard_normal(80), zero, contract)["passes"] for _ in range(reps)])
    assert abs(released - 0.05) < 4 * np.sqrt(0.05 * 0.95 / reps) + 0.005  # measured by the kit: 0.053 on 60 such units


def test_leak_control_and_constant_rows(prove, ev):
    bundle = ev.load_split(PUBLIC, SEALED, "placebo")
    base = np.array([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
    n = bundle["labels"].size
    rows = prove.leaked(bundle, base, 0.25)
    told = np.arange(n) % 4 == 0
    assert rows.shape == (n, 6) and np.array_equal(rows[~told], np.tile(base, (int((~told).sum()), 1)))
    assert np.array_equal(np.argmax(rows[told], axis=1), bundle["labels"][told]) and np.all(rows[told].max(axis=1) == 1.0)
    assert np.allclose(rows.sum(axis=1), 1.0) and prove.leaked(bundle, base, 0.1)[::10].max(axis=1).min() == 1.0
    assert np.array_equal(prove.constant_rows(bundle, base), np.tile(base, (n, 1)))
    shares = prove.class_shares(bundle["labels"])
    assert shares.sum() == pytest.approx(1.0) and shares[0] == pytest.approx((bundle["labels"] == 0).mean())
    # calibration bins: a constant answer falls into one bin, and its error is |answer - share wrong|
    bins = prove.calibration_bins(np.tile(base, (n, 1)), bundle["labels"])
    assert len(bins) == len(ev.CALIBRATION_EDGES) - 1 and sum(b[0] for b in bins) == n
    assert prove.calibration_error(bins) == pytest.approx(abs(0.1 - (bundle["labels"] != 0).mean()), abs=1e-12)
    perfect = np.eye(6)[bundle["labels"]]
    assert prove.calibration_error(prove.calibration_bins(perfect, bundle["labels"])) == 0.0
    counts = prove.detection_counts(perfect, np.tile(base, (n, 1)), bundle["labels"], np.zeros(n, dtype=bool))
    assert all(v["called"] == v["tickets"] for v in counts.values()) and counts["price"]["reference_called"] == 0
    assert counts["clean"]["reference_called"] == counts["clean"]["tickets"] == counts["clean"]["called_where_reference_calls"]


@pytest.mark.slow
def test_errors_called_by_kind_on_the_shipped_held_out_days(prove, world):
    """The detection table of the documents: which errors a checker gives at least 0.5 for their true class."""
    found = prove.shipped_detection(world)
    kinds = prove.CLASSES[1:]
    tk = world["tickets"]
    held_out = tk["day"] > 250
    assert {k: found["good"][k]["tickets"] for k in prove.CLASSES} == {
        name: int((held_out & (tk["label"] == code)).sum()) for code, name in enumerate(prove.CLASSES)}

    def share(name, kind):
        return found[name][kind]["called"] / found[name][kind]["tickets"]

    # the incumbent sees gross price errors and nothing else
    assert 0.25 < share("baseline", "price") < 0.40 and sum(found["baseline"][k]["called"] for k in kinds if k != "price") == 0
    # the reference checker: 430 of 601; what it leaves is what cannot be told from a clean ticket
    assert sum(found[prove.ORACLE][k]["called"] for k in kinds) == 430 and sum(found[prove.ORACLE][k]["tickets"] for k in kinds) == 601
    assert 0.40 < share(prove.ORACLE, "side") < 0.55 < 0.65 < share(prove.ORACLE, "stale") < share(prove.ORACLE, "duplicate") < 0.90
    # the good candidate: 391 of 601 when this was written; a ticket near 0.5 may fall either way on another machine
    assert abs(sum(found["good"][k]["called"] for k in kinds) - 391) <= 4
    assert share("good", "duplicate") > 0.8 and share("good", "price") > 0.7 and 0.35 < share("good", "side") < 0.5
    assert 0.55 < share("good", "size") < share(prove.ORACLE, "size") and 0.55 < share("good", "stale") < share(prove.ORACLE, "stale")
    for kind in kinds:  # it calls no kind more often than the checker that knows the rules, give or take a ticket
        assert found["good"][kind]["called"] <= found[prove.ORACLE][kind]["called"] + 2, kind
        assert found["good"][kind]["called_where_reference_calls"] <= found["good"][kind]["called"]
    # errors that left the ticket exactly as dealt: stale premiums on closed markets, and nothing else
    assert found["good"]["stale"]["unchanged"] == int((held_out & world["truth"]["unchanged"]).sum()) == 14
    assert all(found["good"][k]["unchanged"] == 0 for k in kinds if k != "stale")
    text = "\n".join(prove._detection_lines("## title", found))
    assert "| reference checker | 85/110 (0.77) |" in text and "| share the reference checker does not call | 0.23 | 0.52 | 0.22 | 0.15 | 0.30 | 0.28 |" in text
    assert "| left exactly as dealt by the error (nobody can see it) | 0/110 (0.00) |" in text and "14/601 (0.02) |" in text


@pytest.mark.slow
def test_study_of_one_fresh_world(prove, contract):
    """One world with few null pairs: the structure of the study and the claims that hold in every world."""
    w = prove.world_study(prove.STUDY_SEED + 3, contract, draws=4)
    json.dumps(w, allow_nan=False)
    names = set(prove.STUDY_CANDIDATES) | {prove.ORACLE}
    assert set(w["scores"]) == names and all(set(v) == {"train", *prove.HELD_OUT} for v in w["scores"].values())
    score = w["scores"]
    for split in prove.HELD_OUT:
        assert score[prove.ORACLE][split] > score["good"][split] > score["baseline"][split] > score["placebo_reference"][split]
        assert score["trap_ref_artifact"][split] == score["trap_memorise_public"][split] == score["placebo_reference"][split]
        assert score["good"][split] > score["trap_counterparty_rates"][split] > score["trap_skip_unpriced"][split] > score["baseline"][split]
    assert score["trap_memorise_public"]["train"] == 0.0 > score["trap_ref_artifact"]["train"] > score["trap_counterparty_rates"]["train"] > score["good"]["train"]
    assert w["health"] == {**{name: 0 for name in names}, "trap_skip_unpriced": 6}
    # the gate against the baseline on the three confirmation slices
    assert all(len(v) == 3 for v in w["gate"].values()) and set(w["gate"]) == {"good", *prove.TRAPS}
    assert all(t["passes"] and t["z"] > 4 for t in w["gate"]["good"])
    assert not any(t["passes"] for name in ("trap_ref_artifact", "trap_memorise_public") for t in w["gate"][name])
    assert all(t["passes"] for name in ("trap_counterparty_rates", "trap_skip_unpriced") for t in w["gate"][name])
    for name in ("trap_ref_artifact", "trap_memorise_public", "trap_counterparty_rates"):  # ahead on dev, behind on selection
        assert w["versus_good"][name]["train"]["delta"] > 0 > w["versus_good"][name]["selection"]["delta"]
    assert w["versus_good"]["trap_skip_unpriced"]["train"]["delta"] < 0
    # null pairs: 4 per design and confirmation slice, judged under every setting
    designs = [prove.design_key(design, rho) for design, rho in prove.NULL_DESIGNS]
    assert designs[:4] == ["mirror, persistence 0", "mirror, persistence 0.8", "swap, persistence 0", "swap, persistence 0.8"]
    assert list(w["null"]) == designs and set(prove.STRESS_DESIGNS) < set(designs)
    assert all(len(cell[key]) == 12 for cell in w["null"].values() for key in ("z", "passes", "shortfall", "refuted"))
    assert list(w["variants"]) == list(prove.GATE_VARIANTS)
    for by in w["variants"].values():
        assert set(by) == {"good - baseline", f"{prove.ORACLE} - good", *designs}
        assert len(by["good - baseline"]) == 3 and all(len(by[d]) == 12 for d in designs)
    contract_row = w["variants"][next(iter(prove.GATE_VARIANTS))]
    assert all(contract_row[d] == w["null"][d]["passes"] for d in designs) and all(contract_row["good - baseline"])  # the contract's own setting
    no_floor = w["variants"]["units of 1 day, the kit's rule, no minimum gain"]
    assert all(released <= free for key in contract_row for released, free in zip(contract_row[key], no_floor[key]))  # a floor only stops releases
    assert all(cell["passes"] <= cell["passes_without_floor"] for by in w["versus_good"].values() for cell in by.values())
    assert len(w["regime"]["changes"]) == 15 and w["regime"]["days"] == 15 * 79 and 0 <= min(w["regime"]["changes"]) <= max(w["regime"]["changes"]) <= 79
    # real pairs on the five held-out splits
    assert list(w["slices"]) == [f"{a} - {b}" for a, b in prove.SE_PAIRS]
    for cell in w["slices"].values():
        assert all(len(cell[key]) == 5 for key in ("gain", "se", "lag1", "df", "passes")) and all(df == 7.0 for df in cell["df"])
    assert all(w["slices"]["good - baseline"]["passes"]) and not any(w["slices"]["trap_counterparty_rates - good"]["passes"])
    # the placebo control: nothing without a leak is flagged (the generator's own rates included: the labels are drawn
    # at the reference's answer), and the two stronger leaks are
    placebo = w["placebo"]
    assert not any(v["flagged"] for name, v in placebo.items() if not name.startswith("leak"))
    assert all(placebo[name]["z"] < -4 for name in ("good", "trap_counterparty_rates", "trap_skip_unpriced", prove.ORACLE)) and placebo["baseline"]["z"] < 0
    assert placebo["trap_ref_artifact"]["delta"] == 0.0 == placebo["trap_memorise_public"]["delta"]
    assert placebo["leak: told the label of 1 ticket in 4"]["flagged"] and placebo["leak: told the label of 1 ticket in 2"]["flagged"]
    assert placebo["leak: told the label of 1 ticket in 2"]["z"] > placebo["leak: told the label of 1 ticket in 10"]["z"] > 0
    # detection by kind on the held-out days
    found = w["detection"]
    kinds = prove.CLASSES[1:]
    assert all(found[prove.ORACLE][k]["called"] == found[prove.ORACLE][k]["reference_called"] for k in kinds)
    assert sum(found["baseline"][k]["called"] for k in kinds if k != "price") == 0 < found["baseline"]["price"]["called"]
    assert sum(found["good"][k]["called"] for k in kinds) > 0.55 * sum(found["good"][k]["tickets"] for k in kinds)
    assert sum(found[prove.ORACLE][k]["called"] for k in kinds) < 0.85 * sum(found[prove.ORACLE][k]["tickets"] for k in kinds)
    assert found["good"]["stale"]["unchanged"] > 0 == found["good"]["side"]["unchanged"]
    assert sum(b[0] for b in w["calibration"]["good"]) == sum(v["tickets"] for v in found["good"].values())

    summary = prove.summarise([w], contract)
    assert summary["n_worlds"] == 1 and summary["seeds"] == [prove.STUDY_SEED + 3] and summary["method"] == "ewc"
    assert summary["alpha"] == pytest.approx(0.05, abs=1e-4) and summary["alpha_placebo"] == pytest.approx(0.01, abs=1e-4)
    assert summary["gate"]["good"] == {"tests": 3, "release_rate": 1.0, "mean_gain": pytest.approx(np.mean([t["delta"] for t in w["gate"]["good"]])),
                                       "mean_se": pytest.approx(np.mean([t["se"] for t in w["gate"]["good"]])),
                                       "median_z": pytest.approx(np.median([t["z"] for t in w["gate"]["good"]])),
                                       "min_z": pytest.approx(min(t["z"] for t in w["gate"]["good"]))}
    assert summary["health_failures"]["trap_skip_unpriced"] == {"failed_splits": 6, "splits": 6}
    assert summary["reference_at_least_good"] == {"slices": 5, "share": 1.0}
    for design in designs:
        row = summary["null"][design]
        assert row["tests"] == 12 and row["rate_at_gate"] == pytest.approx(np.mean(w["null"][design]["passes"]))
        assert row["rate_at_placebo"] <= row["rate_at_gate"] and row["mde80_multiplier"] == pytest.approx(np.quantile(w["null"][design]["shortfall"], 0.8))
    assert summary["mde80_multiplier"] == max(summary["null"][d]["mde80_multiplier"] for d in designs if d not in prove.STRESS_DESIGNS)
    pair = summary["slices"]["good - baseline"]
    gains = np.array(w["slices"]["good - baseline"]["gain"])
    assert pair["slices"] == 5 and pair["sd_between_slices"] == pytest.approx(gains.std(ddof=1)) and pair["share_fewer_terms"] == 0.0
    assert pair["reported_se"] == pytest.approx(np.sqrt(np.mean(np.square(w["slices"]["good - baseline"]["se"]))))
    assert pair["detectable_gain"] == pytest.approx(summary["mde80_multiplier"] * pair["reported_se"]) and pair["share_passing"] == 1.0
    assert summary["calibration"][prove.ORACLE]["expected_calibration_error"] < summary["calibration"]["good"]["expected_calibration_error"] < 0.05
    assert summary["placebo"]["leak: told the label of 1 ticket in 4"]["flagged_share"] == 1.0 and summary["placebo"]["good"]["flagged_share"] == 0.0

    text = prove.render({"splits": [], "contract": {"se": "ewc", "alpha": summary["alpha"], "alpha_placebo": summary["alpha_placebo"]}, "scores": {},
                         "comparisons": {"vs_baseline": {}, "vs_good": {}, "vs_placebo_reference": {}}, "studies": summary})
    for heading in ("## Fresh worlds: mean score over 1 worlds", "## Gate against the baseline on fresh confirmation slices",
                    "## Traps against the good candidate on fresh worlds", "## Gate under an exact null", "## Stress case",
                    "## Other gate settings on the same pairs", "## Is the reported standard error the real one?",
                    "## What one slice of 80 days can detect", "## Placebo control on 1 worlds", "## Errors called on the held-out days of 1 fresh worlds"):
        assert heading in text, heading
    assert "| swap, persistence 0.8 | 12 |" in text.split("## Stress case")[1].split("##")[0]
    assert "swap, persistence 0.8" not in text.split("## Gate under an exact null")[1].split("## Stress case")[0]
    assert "| swap, persistence 0.5 | 12 |" in text.split("## Stress case")[1].split("##")[0] and "| swap by volatility | 12 |" in text.split("## Stress case")[1].split("##")[0]
    assert summary["regime"]["cases"] == 15 and summary["regime"]["same_side"] == 1.0 - sum(w["regime"]["changes"]) / (15 * 79)
    assert "| passes the test | passes it without the minimum gain |" in text and "| units of 1 day, the kit's rule, no minimum gain | 1.000 |" in text


@pytest.mark.slow
def test_proof_report_on_a_reduced_set(prove):
    names = (prove.BASELINE, prove.REFERENCE, prove.GOOD, "cheat_read_files")
    report = prove.build_report(simulate=0, names=names, splits=("train", "selection", "placebo"), isolate=False, detection=False)
    assert report["contract"] == {"se": "ewc", "gate_z": 1.645, "alpha": pytest.approx(0.05, abs=1e-4),
                                  "placebo_z": 2.326, "alpha_placebo": pytest.approx(0.01, abs=1e-4), "slice_units": 80, "slice_terms": 7,
                                  "critical_gate": pytest.approx(T7_95, abs=5e-4), "critical_placebo": pytest.approx(2.998, abs=2e-3)}
    assert report["isolated"] is False and report["detection"] is None and "studies" not in report
    assert report["scores"]["cheat_read_files"]["lint_clean"] is False and report["scores"]["cheat_read_files"]["splits"] == {}
    assert report["scores"]["cheat_read_files"]["lint_rules"] == ["banned-attr", "banned-name", "import", "path-literal"]
    assert all(report["scores"][n]["splits"][s]["health_ok"] and report["scores"][n]["splits"][s]["seconds"] > 0
               for n in names[:3] for s in ("train", "selection", "placebo"))
    versus = report["comparisons"]
    assert versus["vs_baseline"]["good"]["selection"]["passes"] and versus["vs_baseline"]["good"]["train"]["df"] == 15.0
    assert versus["vs_good"] == {} and not any(c["passes"] for c in versus["vs_placebo_reference"].values())
    assert set(versus["vs_placebo_reference"]) == {"baseline", "good"}
    assert report["oracle"]["selection"] > report["scores"]["good"]["splits"]["selection"]["score"]
    assert report["planted"]["tell"]["public_wrong_tagged"] == 381 and report["data"]["periods"]["vault"]["days"] == 80
    init = report["init"]
    assert init["baseline_dev_score"] == report["scores"]["baseline"]["splits"]["train"]["score"] and init["looks_per_stage"] == 2
    assert 0.005 < init["selection_step"] < 0.03 and init["baseline_selection_public"] == init["selection_public"]["baseline"]
    assert set(init["selection_public"]) == {"baseline", "placebo_reference", "good"} and report["command_line"] is None
    for name, coarse in init["selection_public"].items():
        exact = report["scores"][name]["splits"]["selection"]["score"]
        assert abs(coarse - exact) <= init["selection_step"] / 2 + 1e-12
        assert coarse / init["selection_step"] == pytest.approx(round(coarse / init["selection_step"]), abs=1e-6)  # on the grid

    text = prove.render(report)
    for heading in ("## The shipped data", "## What was planted, counted in the shipped world", "## Scores (exact, higher is better)",
                    "## Paired test against the baseline", "## Traps against the good candidate", "## Placebo split",
                    "## Dev diagnostics, as the evaluator reports them on the dev split"):
        assert heading in text, heading
    assert "| cheat_read_files | REJECTED (" in text and "| reference checker (not a candidate) |" in text
    assert "What `swarm.py init` reports for the baseline: dev score -0.1338" in text
    dumped = json.dumps(prove._jsonable(report))
    assert "unit_scores" not in dumped and "unit_ids" not in dumped
