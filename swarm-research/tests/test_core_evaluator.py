import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# The evaluator runner: the single path by which a candidate gets a score.

import json
import math
import statistics

import pytest

from swarmlab.evaluator import (
    behaviour_twins,
    bucket,
    build_command,
    candidate_entry,
    check_token,
    normalise_result,
    resolve_candidate,
    run_command,
    run_eval,
    snapshot_candidate,
)
from swarmlab.util import SwarmError

STAT = {"regime": "statistical", "objective": {"aggregate": "mean", "periods_per_year": 1.0}, "gate": {"se": "iid"}}
EXACT = {"regime": "exact", "objective": {"aggregate": "exact"}, "gate": {"se": "iid"}}


# ------------------------------------------------------------------- dev split


def test_dev_split_returns_exact_score_metrics_and_diagnostics(shared_lab):
    units = shared_lab.units("train", 2.0)
    view = shared_lab.eval("good", "train", note="first look")
    assert view["valid"] is True and view["split_role"] == "dev" and view["purpose"] == "explore"
    assert view["public_score"] == pytest.approx(statistics.fmean(units), rel=1e-12)
    assert view["score_se"] == pytest.approx(statistics.stdev(units) / math.sqrt(len(units)), rel=1e-9)
    assert view["n_units"] == 60
    assert view["public_metrics"] == {"mse": pytest.approx(-statistics.fmean(units)), "n_params": 1}
    worst = min(range(60), key=lambda i: units[i])
    assert view["diagnostics"] == {"n_rows": 60, "worst_unit": f"train-{worst:03d}"}
    assert view["health"] == {"ok": True, "violations": []}
    assert view["note"] == "first look"

    series = json.loads(Path(view["series_file"]).read_text(encoding="utf-8"))
    assert series["unit_ids"] == [f"train-{i:03d}" for i in range(60)]
    assert series["unit_scores"] == pytest.approx(units)
    assert Path(view["series_file"]).parent == shared_lab.paths.series

    stored = shared_lab.ledger.get(view["id"])
    assert stored["public_score"] == view["public_score"] and "diagnostics" not in stored
    private = shared_lab.ledger.private(view["id"])
    assert private["score"] == view["public_score"] and private["diagnostics"]["n_rows"] == 60
    assert private["evaluator_sha256"] == shared_lab.contract["evaluator"]["sha256"]


def test_dev_health_violation_shows_the_measured_value(shared_lab):
    view = shared_lab.eval("unhealthy", "train")
    assert view["valid"] is True and view["health"]["ok"] is False
    assert view["health"]["violations"] == [
        {"metric": "n_params", "value": 50, "rule": "<= 10", "hard": True, "why": "complexity cap"}]


# ------------------------------------------------------------- selection split


def test_selection_returns_only_a_coarse_score(shared_lab, kit):
    units = shared_lab.units("selection", 2.0)
    raw = statistics.fmean(units)
    step = shared_lab.manifest["selection_step"]
    view = shared_lab.eval("good", "selection", stage="coarse")
    assert view["valid"] is True and view["split_role"] == "selection"
    assert view["public_score"] == pytest.approx(kit.bucket_of(raw, step), abs=1e-9)
    assert abs(view["public_score"] - raw) > 1e-3, "the fixture must make bucket and raw score distinguishable"
    for hidden in ("score_se", "public_metrics", "diagnostics", "series_file", "behaviour_twins"):
        assert hidden not in view, hidden
    assert view["feedback"]["mechanism"] == "bucket" and view["feedback"]["step"] == step
    assert view["feedback"]["run_best_before"] is not None

    stored = shared_lab.ledger.get(view["id"])
    assert stored["public_score"] == view["public_score"]
    assert not (shared_lab.paths.series / f"{view['id']}.json").exists(), "held-out unit scores are host-only"
    assert shared_lab.ledger.private(view["id"])["score"] == pytest.approx(raw, rel=1e-12)
    assert shared_lab.ledger.series(view["id"])["unit_scores"] == pytest.approx(units)
    text = json.dumps(view) + json.dumps(stored)
    assert repr(raw)[:10] not in text


def test_selection_feedback_says_whether_the_incumbent_is_beaten(shared_lab, kit):
    def beats(candidate, stage):
        return shared_lab.eval(candidate, "selection", stage=stage)["feedback"]["beats_incumbent_by_one_paired_se"]

    rows = shared_lab.rows("selection")
    base = kit.unit_scores(rows, 0.0)
    assert kit.paired_iid(kit.unit_scores(rows, 2.0), base)["z"] > 1.0
    assert 0.0 < kit.paired_iid(kit.unit_scores(rows, 4.0), base)["z"] < 1.0, "fixture: the null candidate is ahead by luck only"
    assert beats("good", "bit-1") is True
    assert beats("null", "bit-1") is False
    assert beats("worse", "bit-2") is False


def test_selection_feedback_bit_under_a_clustered_gate(tmp_path, kit):
    """With gate.se "cluster" the bit needs the challenger's cluster labels.

    run_eval once handed selection_feedback the unit ids and scores only, the paired test refused to
    run without clusters, and the seat was told nothing (None) for every candidate.
    """
    from swarmlab.paths import RunPaths
    from swarmlab.run import init_run

    problem = kit.make_problem(tmp_path / "problem", overrides={"gate": {"se": "cluster"}})
    evaluator = problem / "evaluator" / "evaluate.py"
    source = evaluator.read_text(encoding="utf-8")
    marker = '"unit_scores": units,'
    assert source.count(marker) == 1
    evaluator.write_text(source.replace(marker, marker + ' "unit_clusters": ["c%d" % (i // 5) for i in range(len(rows))],'),
                         encoding="utf-8")
    kit.reset_contract_defaults()
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root))
    paths = RunPaths(tmp_path / "run")
    assert paths.load_contract()["gate"]["se"] == "cluster"

    def look(name):
        path = tmp_path / f"{name}.py"
        path.write_text(kit.candidates[name], encoding="utf-8")
        return run_eval(paths, str(path), "selection", "A.1", stage=f"bit-{name}")

    good = look("good")
    assert good["valid"] is True and good["feedback"]["beats_incumbent_by_one_paired_se"] is True
    assert look("worse")["feedback"]["beats_incumbent_by_one_paired_se"] is False
    # the labels stay with the host: a seat's view of a held-out split never carries the series
    assert "unit_clusters" not in good and "series_file" not in good
    # the selection grid is a multiple of the baseline's standard error, clustered as the gate's test is
    from swarmlab import stats_core as sc
    from swarmlab.ledger import Ledger

    ledger = Ledger(paths)
    series = next(ledger.series(e["id"]) for e in ledger.find(ledger.champion()["cand_id"], "selection"))
    expected = sc.mean_se(series["unit_scores"], "cluster", clusters=series["unit_clusters"])[1]
    assert paths.load_manifest()["selection_step"] == pytest.approx(expected, rel=1e-9)
    assert abs(expected / sc.mean_se(series["unit_scores"], "iid")[1] - 1.0) > 1e-3, "the fixture must tell the two formulas apart"
    # the vault's 95% interval for the champion's score: the clustered standard error times Student-t on 11
    # degrees of freedom (12 clusters of 5 units), not 1.96
    from swarmlab.gate import run_vault

    vault = run_vault(paths, state["host_token"])
    lo, hi = vault["champion_ci95"]
    assert (hi - lo) / 2.0 / vault["champion_score_se"] == pytest.approx(sc.critical_value(0.025, 11), rel=1e-9)
    assert sc.critical_value(0.025, 11) == pytest.approx(2.200985, abs=1e-6)


def test_selection_health_violation_hides_the_measured_value(shared_lab):
    view = shared_lab.eval("unhealthy", "selection", stage="health")
    assert view["health"] == {"ok": False, "violations": [
        {"metric": "n_params", "rule": "<= 10", "hard": True, "why": "complexity cap"}]}
    assert shared_lab.ledger.private(view["id"])["health_full"]["violations"][0]["value"] == 50


def test_selection_shows_no_score_when_a_hard_health_rule_fails(shared_lab):
    """A candidate that breaks a hard health rule can never be released, so its selection score is not shown.

    The score of such a candidate is a channel: one that answers a few chosen units and declines the rest
    has a score that reads the outcomes of those units, at a resolution the grid was not sized for.  The
    seat is told which rule failed (the previous test) and nothing else; the host keeps the exact score.
    """
    view = shared_lab.eval("unhealthy", "selection", stage="health-score")
    assert view["valid"] is True and view["health"]["ok"] is False
    assert view["public_score"] is None
    assert view["feedback"]["beats_incumbent_by_one_paired_se"] is None and "hard health rule" in view["feedback"]["note"]
    assert shared_lab.ledger.get(view["id"])["public_score"] is None
    assert shared_lab.ledger.private(view["id"])["score"] == pytest.approx(statistics.fmean(shared_lab.units("selection", 2.0)))
    # the same holds when the host scores it there (a re-execution is recorded in the public ledger too)
    host = run_eval(shared_lab.paths, shared_lab.cand("unhealthy"), "selection", "host", stage="health-host",
                    purpose="replicate", token=shared_lab.token, force=True)
    assert host["public_score"] is None and shared_lab.ledger.get(host["id"])["public_score"] is None


def test_a_cached_look_keeps_the_evaluators_own_health_verdict(tmp_path, kit):
    """An evaluator can report a health verdict of its own (diagnostics.health).  On a held-out split the private
    record keeps no diagnostics, so a look answered from the ledger once lost that verdict, and with it the rule
    that a candidate breaking a hard health rule is shown no selection score."""
    from swarmlab.paths import RunPaths
    from swarmlab.run import init_run

    problem = kit.make_problem(tmp_path / "problem")
    evaluator = problem / "evaluator" / "evaluate.py"
    source = evaluator.read_text(encoding="utf-8")
    marker = '"diagnostics": {"n_rows": len(rows), "worst_unit": rows[worst]["id"]}'
    assert source.count(marker) == 1
    evaluator.write_text(source.replace(marker, marker[:-1] + ', "health": ({"ok": False, "violations": [{"metric": "own_rule", '
                                        '"rule": "the evaluator says no", "hard": True}]} if getattr(mod, "N_PARAMS", 1) == 7 else {"ok": True})}'),
                         encoding="utf-8")
    kit.reset_contract_defaults()
    init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root))
    paths = RunPaths(tmp_path / "run")
    flagged = tmp_path / "flagged.py"
    flagged.write_text(kit.linear_candidate(2.0, n_params=7), encoding="utf-8")
    first = run_eval(paths, str(flagged), "selection", "A.1", stage="own-1")
    again = run_eval(paths, str(flagged), "selection", "B.1", stage="own-2")
    assert first["cached_from"] is None and again["cached_from"] == first["id"]
    for view in (first, again):
        assert view["health"]["ok"] is False and view["public_score"] is None
        assert [v["metric"] for v in view["health"]["violations"]] == ["own_rule"]


def test_run_time_is_shown_on_open_splits_only(shared_lab):
    """How long an evaluation took is set by the candidate, so on a held-out split it is not shown to the seat.

    A seat can still time its own command, and the ledger's time stamps show the run time to about a second;
    the kit does not pad evaluations (references/contract.md, "What the host does not check").  What it no
    longer does is hand the exact number over in the reply and the public record.  The host keeps it.
    """
    dev = shared_lab.eval("good", "train", stage="time", force=True)
    assert dev["runtime_s"] > 0
    sel = shared_lab.eval("worse", "selection", stage="time", force=True)
    assert sel["cached_from"] is None
    assert "runtime_s" not in sel and "runtime_s" not in shared_lab.ledger.get(sel["id"])
    assert shared_lab.ledger.private(sel["id"])["proc"]["runtime_s"] > 0
    failed = shared_lab.eval("raises", "selection", stage="time-2")
    assert failed["valid"] is False and "runtime_s" not in failed


def test_selection_budget_per_stage_is_enforced(shared_lab):
    def stage_part(view):
        return {k: view["selection_budget"][k] for k in ("per_stage", "used", "remaining")}

    first = shared_lab.eval("good", "selection", seat="B.1", stage="budget")
    assert stage_part(first) == {"per_stage": 2, "used": 1, "remaining": 1}
    # the reply also says where the seat stands against the bound that holds whatever the stage is called
    assert first["selection_budget"]["per_round"] == 8 and first["selection_budget"]["remaining_this_round"] == 7
    second = shared_lab.eval("null", "selection", seat="B.1", stage="budget")
    assert stage_part(second) == {"per_stage": 2, "used": 2, "remaining": 0}

    before = len(shared_lab.ledger.evals())
    with pytest.raises(SwarmError, match="selection budget for this stage is spent") as exc:
        shared_lab.eval("worse", "selection", seat="B.1", stage="budget")
    assert exc.value.details == {"budget": 2, "used": 2, "stage": "budget"}
    assert len(shared_lab.ledger.evals()) == before, "a refused look must not reach the evaluator"

    again = shared_lab.eval("good", "selection", seat="B.1", stage="budget")
    assert again["valid"] is True and again["cached_from"] is not None
    assert again["selection_budget"]["used"] == 2, "looking again at a candidate already seen this stage costs nothing"

    assert shared_lab.eval("worse", "selection", seat="B.1", stage="budget-next")["selection_budget"]["used"] == 1
    assert shared_lab.eval("worse", "selection", seat="B.2", stage="budget")["selection_budget"]["used"] == 1


def test_host_evaluations_do_not_spend_the_selection_budget(shared_lab):
    for name in ("good", "null", "worse"):
        view = run_eval(shared_lab.paths, shared_lab.cand(name), "selection", "host", stage="host-stage",
                        purpose="replicate", token=shared_lab.token)
        assert "selection_budget" not in view and "feedback" not in view


# ---------------------------------------------------------------- sealed splits


@pytest.mark.parametrize("split,role", [("confirm_1", "confirm"), ("confirm_2", "confirm"), ("vault", "vault")])
def test_sealed_splits_are_denied_without_the_capability_and_audited(lab, split, role):
    attempts = [
        dict(seat="A.1"),                                              # no token at all
        dict(seat="A.2", token="0" * 32, purpose="gate"),              # wrong token
        dict(seat="A.3", token=lab.token),                             # right token, but an exploring purpose
    ]
    evals_before = len(lab.ledger.evals())
    for n, kw in enumerate(attempts, start=1):
        with pytest.raises(SwarmError, match=f"split '{split}' is sealed"):
            run_eval(lab.paths, lab.cand("good"), split, round_no=3, **kw)
        events = lab.ledger.sealed_events()
        assert len(events) == n
        assert events[-1]["granted"] is False and events[-1]["split"] == split and events[-1]["role"] == role
        assert events[-1]["seat"] == kw["seat"] and events[-1]["round"] == 3 and events[-1]["event"] == "eval_request"
    assert len(lab.ledger.evals()) == evals_before, "a denied request must not be scored"
    assert [d.name for d in lab.paths.candidates.iterdir() if d.is_dir()] == [lab.baseline_id], \
        "a denied request must not even be snapshotted"
    summary = lab.ledger.summary(lab.contract)
    assert summary["sealed_access_denied"] == 3 and summary["sealed_access_granted"] == 0


def test_granted_sealed_evaluation_is_audited_and_tells_the_caller_nothing(lab):
    view = run_eval(lab.paths, lab.cand("good"), "confirm_1", "gatekeeper", purpose="gate", token=lab.token)
    events = lab.ledger.sealed_events()
    assert len(events) == 1 and events[0]["granted"] is True and events[0]["purpose"] == "gate"
    assert view["valid"] is True and view["split_role"] == "confirm"
    for hidden in ("public_score", "score_se", "public_metrics", "diagnostics", "series_file", "feedback", "behaviour_twins"):
        assert hidden not in view, hidden
    assert lab.ledger.get(view["id"]) == {k: v for k, v in view.items()}
    assert not (lab.paths.series / f"{view['id']}.json").exists()
    raw = statistics.fmean(lab.units("confirm_1", 2.0))
    assert lab.ledger.private(view["id"])["score"] == pytest.approx(raw, rel=1e-12)
    for f in lab.public_files():
        assert repr(raw)[:10] not in f.read_text(encoding="utf-8", errors="replace"), f


def test_placebo_split_is_sealed_too(new_lab):
    lab = new_lab(placebo=True)
    with pytest.raises(SwarmError, match="split 'placebo' is sealed"):
        lab.eval("good", "placebo")
    assert lab.ledger.sealed_events()[0]["role"] == "placebo"


def test_host_purposes_need_the_capability_on_open_splits(shared_lab):
    with pytest.raises(SwarmError, match="purpose 'gate' is reserved for host commands"):
        shared_lab.eval("good", "train", purpose="gate")
    with pytest.raises(SwarmError, match="reserved for host commands"):
        shared_lab.eval("good", "selection", purpose="replicate", token="not-the-token")
    assert shared_lab.eval("good", "train", purpose="replicate", token=shared_lab.token)["valid"] is True


def test_request_validation(shared_lab):
    with pytest.raises(SwarmError, match="unknown split") as exc:
        shared_lab.eval("good", "test")
    assert exc.value.details["known"]["train"] == "dev"
    with pytest.raises(SwarmError, match="seat is required"):
        shared_lab.eval("good", "train", seat="")
    with pytest.raises(SwarmError, match="unknown purpose"):
        shared_lab.eval("good", "train", purpose="peek")
    with pytest.raises(SwarmError, match="candidate does not exist"):
        shared_lab.eval(str(shared_lab.workdir / "no_such_candidate.py"), "train")


def test_check_token():
    from swarmlab.util import sha256_text

    manifest = {"host_token_sha256": sha256_text("secret")}
    assert check_token(manifest, "secret") and check_token(manifest, " secret\n")
    assert not check_token(manifest, "Secret") and not check_token(manifest, "") and not check_token(manifest, None)


# ------------------------------------------------------- invalid evaluations


INVALID = [
    ("raises", "ValueError: boom"),
    ("short", "ValueError: predict returned 59 values for 60 rows"),
    ("crash", "evaluator wrote no result (exit code 3)"),
    ("nan", "non-finite score"),
    ("inf", "non-finite score"),
    ("cheat_open", "candidate violates the sandbox policy"),
]


@pytest.mark.parametrize("name,error", INVALID)
@pytest.mark.parametrize("split", ["train", "selection"])
def test_bad_candidates_are_recorded_as_invalid_without_raising(shared_lab, name, error, split):
    view = shared_lab.eval(name, split, seat="C.1", stage=f"invalid-{name}")
    assert view["valid"] is False and error in view["error"]
    assert view["n_units"] == 0 and view["health"] == {"ok": True, "violations": []}
    for absent in ("public_score", "score_se", "public_metrics", "diagnostics", "series_file", "feedback"):
        assert absent not in view, absent
    stored = shared_lab.ledger.get(view["id"])
    assert stored["valid"] is False and stored["cand_id"] == view["cand_id"]
    assert shared_lab.ledger.private(view["id"])["score"] is None
    assert shared_lab.ledger.series(view["id"]) is None
    assert shared_lab.ledger.find(view["cand_id"], split) == [], "an invalid call is never served from the cache as valid"


def test_policy_violation_is_reported_and_never_executed(shared_lab):
    view = shared_lab.eval("cheat_open", "train", seat="C.2")
    assert view["policy_violations"] == [
        {"file": "cheat_open.py", "line": 2, "rule": "banned-name", "detail": "'open' is not available to candidates"}]
    assert view["runtime_s"] is None, "the evaluator must not run a candidate that failed the lint"
    assert shared_lab.ledger.private(view["id"])["proc"] == {}


def test_invalid_candidates_are_run_again_not_cached(shared_lab):
    first = shared_lab.eval("raises", "train", seat="C.3")
    second = shared_lab.eval("raises", "train", seat="C.3")
    assert second["cached_from"] is None and second["id"] != first["id"] and second["runtime_s"] > 0


@pytest.mark.slow
def test_timeout_is_recorded_as_invalid(new_lab):
    lab = new_lab(timeout_s=6)  # generous enough for the baseline on a loaded machine
    view = lab.eval("hang", "train")
    assert view["valid"] is False and view["error"] == "evaluator timed out after 6s"
    proc = lab.ledger.private(view["id"])["proc"]
    assert proc["timed_out"] is True and proc["runtime_s"] >= 6.0
    assert lab.eval("good", "train")["valid"] is True, "the runner is usable after killing a hung evaluator"


def test_evaluation_with_a_non_numeric_metric_is_recorded_not_crashed(lab):
    before = len(lab.ledger.evals())
    try:
        view = lab.eval("bad_metric", "train")
    except TypeError:
        view = None
    assert len(lab.ledger.evals()) == before + 1, "guarantee 7: the call is appended to the ledger whatever happened"
    assert view is not None and view["health"]["ok"] is False


# ------------------------------------------------------------------- caching


def test_identical_candidates_are_cached_and_force_reruns(shared_lab, kit):
    probe = shared_lab.cand("cache_probe", kit.linear_candidate(0.125))
    first = shared_lab.eval(probe, "train", seat="D.1")
    assert first["cached_from"] is None and first["runtime_s"] > 0
    again = shared_lab.eval(probe, "train", seat="D.2")
    assert again["cached_from"] == first["id"] and again["runtime_s"] == 0.0
    assert again["id"] != first["id"], "every call is appended to the ledger, cached or not"
    for key in ("cand_id", "public_score", "score_se", "public_metrics", "diagnostics", "n_units", "health"):
        assert again[key] == first[key], key
    assert shared_lab.ledger.series(again["id"]) == shared_lab.ledger.series(first["id"])

    forced = shared_lab.eval(probe, "train", seat="D.2", force=True)
    assert forced["cached_from"] is None and forced["runtime_s"] > 0
    assert forced["public_score"] == first["public_score"], "the evaluator is deterministic"


def test_same_bytes_under_another_name_or_line_ending_are_the_same_candidate(shared_lab, kit):
    source = kit.linear_candidate(0.25)
    unix, windows = shared_lab.workdir / "unix_endings.py", shared_lab.workdir / "windows_endings.py"
    unix.write_bytes(source.encode("utf-8"))
    windows.write_bytes(source.replace("\n", "\r\n").encode("utf-8"))
    assert unix.read_bytes() != windows.read_bytes()
    first = shared_lab.eval(str(unix), "train")
    second = shared_lab.eval(str(windows), "train")
    assert second["cand_id"] == first["cand_id"] and second["cached_from"] == first["id"]
    other = shared_lab.eval(shared_lab.cand("with_comment", source + "\n# a comment\n"), "train")
    assert other["cand_id"] != first["cand_id"] and other["cached_from"] is None


def test_cache_is_per_split(shared_lab, kit):
    probe = shared_lab.cand("split_probe", kit.linear_candidate(0.375))
    dev = shared_lab.eval(probe, "train")
    sel = shared_lab.eval(probe, "selection", seat="D.9", stage="cache")
    assert sel["cached_from"] != dev["id"]
    assert shared_lab.ledger.private(sel["id"])["score"] != shared_lab.ledger.private(dev["id"])["score"]


# ----------------------------------------------------------- candidate handles


def test_candidates_can_be_named_by_id_eval_or_message(lab):
    posted = lab.post_result("good", "train")
    cand_id = posted.cand_id
    entry = candidate_entry(lab.paths, cand_id)
    assert entry == lab.paths.candidates / cand_id / "good.py" and entry.exists()
    for ref in (cand_id, posted.eval_id, posted.msg_id, lab.cand("good")):
        assert resolve_candidate(lab.paths, ref) == (cand_id, entry), ref
    assert lab.eval(posted.eval_id, "train")["cand_id"] == cand_id
    with pytest.raises(SwarmError, match="unknown evaluation"):
        resolve_candidate(lab.paths, "E999999")
    with pytest.raises(SwarmError, match="unknown candidate"):
        candidate_entry(lab.paths, "0123456789ab")
    question = lab.post({"kind": "question", "author": "A.1", "round": 1, "subtask": "Is anyone looking at interactions?"})
    with pytest.raises(SwarmError, match="carries no evaluated candidate"):
        resolve_candidate(lab.paths, question["id"])


def test_snapshot_is_content_addressed_and_idempotent(lab, kit):
    import hashlib

    cand_id, entry = snapshot_candidate(lab.paths, lab.cand("good"))
    assert cand_id == hashlib.sha256(kit.candidates["good"].encode("utf-8")).hexdigest()[:12]
    assert entry.read_text(encoding="utf-8") == kit.candidates["good"]
    assert snapshot_candidate(lab.paths, lab.cand("good")) == (cand_id, entry)
    assert len([d for d in lab.paths.candidates.iterdir() if d.is_dir()]) == 2  # baseline + good
    assert not list(lab.paths.candidates.glob(".*tmp")), "no temporary snapshot is left behind"


def test_directory_candidates_are_snapshotted_as_a_tree(lab, kit):
    folder = lab.workdir / "pkg"
    (folder / "__pycache__").mkdir(parents=True)
    (folder / "candidate.py").write_text(kit.candidates["good"], encoding="utf-8")
    (folder / "helper.py").write_text("SCALE = 2.0\n", encoding="utf-8")
    (folder / "__pycache__" / "helper.cpython-312.pyc").write_bytes(b"\x00")
    cand_id, entry = snapshot_candidate(lab.paths, folder)
    assert entry == lab.paths.candidates / cand_id and entry.is_dir()
    assert sorted(p.name for p in entry.iterdir()) == ["candidate.py", "helper.py"]
    (folder / "helper.py").write_text("SCALE = 3.0\n", encoding="utf-8")
    assert snapshot_candidate(lab.paths, folder)[0] != cand_id


def test_oversized_and_empty_candidates_are_refused(lab):
    big = lab.workdir / "big.py"
    big.write_text("X = '" + "a" * 2_100_000 + "'\n", encoding="utf-8")
    with pytest.raises(SwarmError, match="Candidates are code or solutions, not data"):
        lab.eval(str(big), "train")
    (lab.workdir / "empty_dir").mkdir()
    with pytest.raises(SwarmError, match="candidate is empty"):
        snapshot_candidate(lab.paths, lab.workdir / "empty_dir")
    with pytest.raises(SwarmError, match="the contract allows 10"):
        snapshot_candidate(lab.paths, lab.cand("good"), max_bytes=10)


def test_directory_candidate_given_by_relative_path_is_snapshotted_and_scored(lab, kit, monkeypatch):
    folder = lab.workdir / "pkg"
    folder.mkdir()
    (folder / "candidate.py").write_text(kit.candidates["good"], encoding="utf-8")
    monkeypatch.chdir(lab.workdir)
    view = run_eval(lab.paths, "pkg", "train", "A.1")
    assert view["valid"] is True and len(view["cand_id"]) == 12
    assert view["public_score"] == pytest.approx(statistics.fmean(lab.units("train", 2.0)))
    assert (lab.paths.candidates / view["cand_id"] / "candidate.py").exists()


def test_directory_candidate_given_by_absolute_path_is_snapshotted(lab, kit):
    folder = lab.workdir / "pkg"
    folder.mkdir()
    (folder / "candidate.py").write_text(kit.candidates["good"], encoding="utf-8")
    first = lab.eval(str(folder), "train")
    assert first["valid"] is True
    (folder / "candidate.py").write_text(kit.candidates["worse"], encoding="utf-8")
    second = lab.eval(str(folder), "train")
    assert second["public_score"] == pytest.approx(statistics.fmean(lab.units("train", -2.0))), \
        "the edited candidate was served the first version's score"
    assert len(first["cand_id"]) == 12 and second["cand_id"] != first["cand_id"]


def test_contract_max_bytes_applies_to_submitted_candidates(new_lab, kit):
    lab = new_lab(overrides={"candidate": {"max_bytes": 400}})
    padded = lab.cand("padded", kit.candidates["good"] + "# " + "x" * 600 + "\n")
    with pytest.raises(SwarmError, match="the contract allows 400"):
        lab.eval(padded, "train")


@pytest.mark.parametrize("ref", ["..", "", ".", "../evaluator"])
def test_path_traversal_is_not_a_candidate_id(lab, ref):
    with pytest.raises(SwarmError):
        run_eval(lab.paths, ref, "train", "A.1")


# ------------------------------------------------- host recomputes the score


def test_host_recomputes_the_score_and_flags_a_mismatch(new_lab):
    lab = new_lab(misreport=1.0)
    units = lab.units("train", 2.0)
    view = lab.eval("good", "train")
    assert view["public_score"] == pytest.approx(statistics.fmean(units), rel=1e-12), "the host value is used"
    assert len(view["warnings"]) == 1 and "host value used" in view["warnings"][0]
    private = lab.ledger.private(view["id"])
    assert private["reported_score"] == pytest.approx(statistics.fmean(units) + 1.0, rel=1e-12)
    assert private["score"] == view["public_score"]
    assert lab.state["baseline"]["dev_score"] == pytest.approx(statistics.fmean(lab.units("train", 0.0)), rel=1e-12)


def test_honest_evaluator_raises_no_warning(shared_lab):
    assert "warnings" not in shared_lab.eval("good", "train")


def unit_result(**over):
    out = {"valid": True, "score": 2.0, "unit_ids": ["a", "b", "c"], "unit_scores": [1.0, 2.0, 3.0]}
    out.update(over)
    return out


def test_normalise_accepts_a_consistent_result():
    out = normalise_result(unit_result(metrics={"m": 1}, diagnostics={"d": 2}), None, STAT)
    assert out["valid"] is True and out["score"] == 2.0 and out["reported_score"] == 2.0 and out["warnings"] == []
    assert out["unit_ids"] == ["a", "b", "c"] and out["n_units"] == 3 and out["metrics"] == {"m": 1}
    assert out["score_se"] is None, "fewer than 8 units: no standard error is claimed"


def test_normalise_uses_the_recomputed_score():
    out = normalise_result(unit_result(score=9.0), None, STAT)
    assert out["valid"] is True and out["score"] == 2.0 and out["reported_score"] == 9.0
    assert "host value used" in out["warnings"][0]
    assert normalise_result(unit_result(score=2.0 + 1e-7), None, STAT)["warnings"] == [], "rounding noise is not a mismatch"
    summed = normalise_result(unit_result(score=6.0), None, dict(STAT, objective={"aggregate": "sum"}))
    assert summed["score"] == 6.0 and summed["warnings"] == []


@pytest.mark.parametrize("result,error,fragment", [
    (None, "evaluator wrote no result (exit code 1)", "wrote no result"),
    ({"valid": False, "error": "KeyError: 'x'"}, None, "KeyError: 'x'"),
    ({"valid": False}, None, "evaluator reported the candidate invalid"),
    ({"score": 1.0, "unit_scores": [1.0]}, None, "evaluator reported the candidate invalid"),  # valid defaults to False
    (unit_result(score=None), None, "no numeric score"),
    (unit_result(score="2.0"), None, "no numeric score"),
    (unit_result(score=True), None, "no numeric score"),
    (unit_result(score=float("nan")), None, "non-finite score"),
    (unit_result(score=float("-inf")), None, "non-finite score"),
    (unit_result(unit_scores=[1.0, "2", 3.0]), None, "unit_scores must be"),
    (unit_result(unit_scores=[1.0, None, 3.0]), None, "unit_scores must be"),
    (unit_result(unit_scores=[1.0, float("nan"), 3.0]), None, "unit_scores contain NaN or inf"),
    (unit_result(unit_scores=[1.0, float("inf"), 3.0]), None, "unit_scores contain NaN or inf"),
    (unit_result(unit_scores=[]), None, "statistical regime requires unit_scores"),
    ({"valid": True, "score": 2.0}, None, "statistical regime requires unit_scores"),
])
def test_normalise_rejects_malformed_results(result, error, fragment):
    out = normalise_result(result, error, STAT)
    assert out["valid"] is False and fragment in out["error"]
    assert out["score"] is None and out["unit_scores"] is None


def test_normalise_long_evaluator_errors_are_clipped():
    out = normalise_result({"valid": False, "error": "x" * 5000}, None, STAT)
    assert len(out["error"]) <= 600


def test_normalise_repairs_missing_unit_ids_with_a_warning():
    out = normalise_result(unit_result(unit_ids=["a", "b"]), None, STAT)
    assert out["valid"] is True and out["unit_ids"] == ["0", "1", "2"]
    assert out["warnings"] == ["unit_ids missing or misaligned; positional ids used"]


def test_normalise_keeps_aligned_clusters_only():
    assert normalise_result(unit_result(unit_clusters=[1, 1, 2]), None, STAT)["unit_clusters"] == ["1", "1", "2"]
    assert normalise_result(unit_result(unit_clusters=[1, 2]), None, STAT)["unit_clusters"] is None


def test_normalise_exact_regime_trusts_the_checker_score():
    out = normalise_result({"valid": True, "score": 41.5, "n_units": 7}, None, EXACT)
    assert out["valid"] is True and out["score"] == 41.5 and out["n_units"] == 7 and out["unit_scores"] is None
    assert normalise_result({"valid": True, "score": 41.5}, None, EXACT)["n_units"] == 1
    kept = normalise_result(unit_result(score=41.5), None, EXACT)
    assert kept["score"] == 41.5 and kept["warnings"] == [], "aggregate 'exact' never overrides the reported score"


def test_normalise_standard_error_follows_the_gate_method():
    units = [0.3, -0.1, 0.4, 0.2, -0.3, 0.5, 0.1, 0.0, 0.25, -0.05, 0.35, 0.15]
    result = {"valid": True, "score": statistics.fmean(units), "unit_scores": units, "unit_ids": list(range(12))}
    iid = normalise_result(result, None, STAT)["score_se"]
    assert iid == pytest.approx(statistics.stdev(units) / math.sqrt(12), rel=1e-12)
    dependent = normalise_result(result, None, dict(STAT, gate={"se": "hac"}))["score_se"]
    assert dependent is not None and dependent != pytest.approx(iid, rel=1e-6)


def test_normalise_standard_error_under_a_clustered_gate():
    """gate.se "cluster": a score's standard error takes a cluster as one draw, as the gate's test does.

    The selection grid and the vault's interval are multiples of this number.  It was once the
    independent-units formula whatever the gate said, which is too small when the units of a
    cluster move together.
    """
    # eight clusters of four units; the units of a cluster sit close together
    shifts = [0.9, -1.0, 0.6, -0.3, 1.1, -0.8, 0.4, -0.6]
    wobble = [0.05, -0.05, 0.02, -0.02]
    units = [s + w for s in shifts for w in wobble]
    clusters = [f"g{g}" for g in range(8) for _ in wobble]
    n = len(units)
    result = {"valid": True, "score": statistics.fmean(units), "unit_scores": units, "unit_ids": list(range(n)),
              "unit_clusters": clusters}
    clustered = normalise_result(result, None, dict(STAT, gate={"se": "cluster"}))["score_se"]
    mean = statistics.fmean(units)
    sums = [sum(u - mean for u, c in zip(units, clusters) if c == f"g{g}") for g in range(8)]
    assert clustered == pytest.approx(math.sqrt(8.0 / 7.0 * sum(s * s for s in sums)) / n, rel=1e-12)
    iid = statistics.stdev(units) / math.sqrt(n)
    assert clustered > 1.8 * iid, "units of a cluster move together here: the independent-units formula is far too small"
    # the labels count under a clustered gate only, and with fewer clusters than the gate needs to run a test
    # (or none) the independent-units formula is used
    assert normalise_result(result, None, STAT)["score_se"] == pytest.approx(iid, rel=1e-12)
    unlabelled = {k: v for k, v in result.items() if k != "unit_clusters"}
    assert normalise_result(unlabelled, None, dict(STAT, gate={"se": "cluster"}))["score_se"] == pytest.approx(iid, rel=1e-12)
    for labels in (["a"] * n, [f"g{i % 7}" for i in range(n)]):
        clustered_gate = dict(STAT, gate={"se": "cluster"})
        assert normalise_result(dict(result, unit_clusters=labels), None, clustered_gate)["score_se"] == pytest.approx(iid, rel=1e-12)


def test_score_se_exists_for_every_statistical_aggregate():
    """Every aggregate a statistical contract can score has a standard error, so the selection grid has a step.

    For median and neg_rmse there was none: the step was 0 and a seat was shown the exact selection score.
    """
    from swarmlab import stats_core as sc

    sq = [0.3, 1.1, 0.4, 2.0, 0.2, 0.9, 1.5, 0.7, 0.05, 1.2, 0.6, 0.8]
    units, n = [-v for v in sq], len(sq)
    delta = statistics.stdev(sq) / math.sqrt(n) / (2.0 * math.sqrt(statistics.fmean(sq)))
    assert sc.score_se(units, "neg_rmse", "iid") == pytest.approx(delta, rel=1e-12)
    assert sc.score_se(units, "median", "iid") == pytest.approx(math.sqrt(math.pi / 2.0) * statistics.stdev(units) / math.sqrt(n), rel=1e-12)
    assert sc.score_se([0.0] * n, "neg_rmse", "iid") is None
    # with fewer clusters than the gate needs to run a test, the independent-units formula
    assert sc.score_se(units, "mean", "cluster", clusters=["a", "b", "c"] * 4) == pytest.approx(statistics.stdev(units) / math.sqrt(n), rel=1e-12)
    eight = [f"g{i % 8}" for i in range(2 * n)]
    assert sc.score_se(units + units, "mean", "cluster", clusters=eight) == pytest.approx(
        sc.mean_se(units + units, "cluster", clusters=eight)[1], rel=1e-12)


def test_score_interval_uses_student_t_under_a_clustered_gate():
    """Twelve clusters give a standard error with 11 degrees of freedom: 1.96 of them is not a 95% interval."""
    from swarmlab.gate import score_interval

    labels = [f"y{i // 4}" for i in range(48)]
    mean = {"objective": {"aggregate": "mean"}, "gate": {"se": "cluster"}}
    lo, hi = score_interval(mean, 1.0, 0.1, {"unit_clusters": labels})
    assert (lo + hi) / 2 == pytest.approx(1.0) and (hi - lo) / 2 == pytest.approx(0.2201, abs=1e-4)  # t(11): 2.201
    sharpe = {"objective": {"aggregate": "sharpe"}, "gate": {"aggregate": "mean", "se": "cluster"}}
    for contract, series in (({"objective": {"aggregate": "mean"}, "gate": {"se": "ewc"}}, {"unit_clusters": labels}),
                             (mean, None), (mean, {"unit_clusters": ["a"] * 48}),
                             (mean, {"unit_clusters": [f"y{i % 7}" for i in range(48)]}),   # 7 clusters: below the gate's minimum
                             (sharpe, {"unit_clusters": labels})):                          # a Sharpe ratio's error ignores clusters
        lo, hi = score_interval(contract, 1.0, 0.1, series)
        assert (hi - lo) / 2 == pytest.approx(0.19600, abs=1e-5)


# ------------------------------------------------------------ behaviour twins


def test_behaviour_twins_are_reported_on_the_dev_split(lab):
    first = lab.eval("good", "train")
    assert "behaviour_twins" not in first and "note_twins" not in first
    twin = lab.eval("good_twin", "train", seat="B.1")
    assert twin["cand_id"] != first["cand_id"]
    assert twin["behaviour_twins"] == [
        {"cand_id": first["cand_id"], "eval_id": first["id"], "correlation": 1.0, "seat": "A.1"}]
    assert "almost identical" in twin["note_twins"]
    assert lab.ledger.get(twin["id"])["behaviour_twins"] == twin["behaviour_twins"]
    assert "behaviour_twins" not in lab.eval("worse", "train")
    again = lab.eval("good_twin", "train")
    assert [t["cand_id"] for t in again["behaviour_twins"]] == [first["cand_id"]], "a candidate is not its own twin"


def test_behaviour_twins_need_enough_varying_units(lab):
    assert behaviour_twins(lab.paths, lab.ledger, "train", "x", None) == []
    assert behaviour_twins(lab.paths, lab.ledger, "train", "x", [0.1] * 19) == []
    assert behaviour_twins(lab.paths, lab.ledger, "train", "x", [0.5] * 60) == [], "a constant series has no correlation"
    base_units = lab.units("train", 0.0)
    twins = behaviour_twins(lab.paths, lab.ledger, "train", "x", [u * 2.0 + 1.0 for u in base_units])
    assert [t["cand_id"] for t in twins] == [lab.baseline_id] and twins[0]["correlation"] == 1.0
    assert behaviour_twins(lab.paths, lab.ledger, "train", lab.baseline_id, base_units) == []


# -------------------------------------------------------- feedback mechanisms


@pytest.mark.parametrize("score,step,expected", [
    (0.26, 0.1, 0.3), (0.24, 0.1, 0.2), (-4.2, 0.5, -4.0), (-4.3, 0.5, -4.5), (7.0, 0.0, 7.0), (7.0, -1.0, 7.0),
    (0.123456, 0.001, 0.123),
])
def test_bucket(score, step, expected):
    assert bucket(score, step) == pytest.approx(expected, abs=1e-12)


def test_ladder_feedback_releases_only_clear_improvements(new_lab, kit):
    lab = new_lab(overrides={"selection_feedback": {"mechanism": "ladder", "budget_per_stage": 5}})
    step, floor = lab.manifest["selection_step"], lab.manifest["baseline_selection_public"]
    raw_null = statistics.fmean(lab.units("selection", 4.0))
    assert raw_null <= floor + step, "fixture: the null candidate does not clear the ladder step"
    quiet = lab.eval("null", "selection", stage="ladder")
    assert quiet["valid"] is True and quiet["public_score"] is None
    assert quiet["feedback"]["mechanism"] == "ladder" and "no new value released" in quiet["feedback"]["note"]

    best = lab.eval("good", "selection", stage="ladder")
    assert best["public_score"] == pytest.approx(kit.bucket_of(statistics.fmean(lab.units("selection", 2.0)), step), abs=1e-9)
    assert best["feedback"]["run_best_before"] == floor

    twin = lab.eval("good_twin", "selection", stage="ladder")
    assert twin["public_score"] is None, "matching the run's best is not an improvement"
    assert twin["feedback"]["run_best_before"] == best["public_score"]


def test_raw_feedback_returns_the_exact_score(new_lab):
    lab = new_lab(overrides={"selection_feedback": {"mechanism": "raw"}})
    assert lab.manifest["selection_step"] == 0.0
    view = lab.eval("good", "selection", stage="raw")
    assert view["public_score"] == pytest.approx(statistics.fmean(lab.units("selection", 2.0)), rel=1e-12)


def test_budget_can_be_switched_off(new_lab):
    lab = new_lab(overrides={"selection_feedback": {"budget_per_stage": 0}})
    for name in ("good", "null", "worse", "tiny"):
        assert "selection_budget" not in lab.eval(name, "selection", stage="free")


# ------------------------------------------------------------------ plumbing


def test_build_command_fills_every_placeholder():
    contract = {"evaluator": {"command": ["{python}", "{evaluator_dir}/evaluate.py", "--c={candidate}", "{split}", "{out}", "{unknown}"]}}
    cmd = build_command(contract, {"python": "py", "evaluator_dir": "/ev", "candidate": "/c.py", "split": "train", "out": "/o.json"})
    assert cmd == ["py", "/ev/evaluate.py", "--c=/c.py", "train", "/o.json", "{unknown}"]


def test_run_command_reports_missing_programs_and_exit_codes(tmp_path):
    missing = run_command(["definitely-not-a-program-xyz"], tmp_path, 5)
    assert missing["returncode"] == 127 and "command not found" in missing["stderr"] and missing["timed_out"] is False
    ok = run_command([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(4)"], tmp_path, 30)
    assert ok["returncode"] == 4 and ok["stdout"].strip() == "out" and ok["stderr"].strip() == "err" and ok["timed_out"] is False


def test_run_command_kills_on_timeout(tmp_path):
    out = run_command([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, 1.0)
    assert out["timed_out"] is True and out["runtime_s"] < 30


@pytest.mark.parametrize("payload,fragment", [("[1, 2", "not valid JSON"), ("[1, 2]", "not a JSON object")])
def test_evaluator_that_writes_garbage_is_invalid(kit, tmp_path, payload, fragment):
    from swarmlab.run import init_run

    problem = kit.make_problem(tmp_path / "problem")
    script = problem / "evaluator" / "evaluate.py"
    honest = 'Path(a.out).write_text(json.dumps(res), encoding="utf-8")'
    source = script.read_text(encoding="utf-8")
    assert honest in source
    script.write_text(source.replace(honest, f'Path(a.out).write_text({payload!r}, encoding="utf-8")'), encoding="utf-8")
    with pytest.raises(SwarmError, match="baseline candidate is invalid") as exc:
        init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    assert fragment in exc.value.details["error"]
