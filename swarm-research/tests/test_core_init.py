import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# init_run / run_state: the moment the goalposts are fixed.

import hashlib
import json
import math
import re
import statistics

import pytest

from swarmlab.contract import evaluator_intact
from swarmlab.evaluator import run_eval
from swarmlab.paths import RunPaths
from swarmlab.run import init_run, load_round_states, read_token, run_state, save_round_state
from swarmlab.util import SwarmError, sha256_path, sha256_text


# ------------------------------------------------------------- what init creates


def test_init_returns_state_and_a_host_token(shared_lab):
    state = shared_lab.state
    assert state["name"] == "fixture-regression" and state["regime"] == "statistical"
    assert re.fullmatch(r"[0-9a-f]{32}", state["host_token"])
    manifest = shared_lab.manifest
    assert manifest["host_token_sha256"] == sha256_text(state["host_token"])
    assert "host_token" not in manifest, "the capability itself must not sit in the public manifest"
    assert shared_lab.paths.host_token.read_text(encoding="utf-8") == state["host_token"]
    assert read_token(shared_lab.paths) == state["host_token"]
    assert (shared_lab.paths.host / "README.txt").exists()


def test_the_token_appears_nowhere_outside_the_host_directory(shared_lab):
    token = shared_lab.token
    for f in shared_lab.public_files():
        assert token not in f.read_text(encoding="utf-8", errors="replace"), f


def test_run_directory_layout(shared_lab):
    p = shared_lab.paths
    for d in p.all_dirs():
        assert d.is_dir(), d
    assert (p.context / "PROBLEM.md").read_text(encoding="utf-8").startswith("# Fixture problem")
    assert (p.context / "CANDIDATE.md").exists()
    assert json.loads(p.data_manifest.read_text(encoding="utf-8"))["splits"]["train"] == 60
    assert p.contract.exists() and p.manifest.exists() and p.champion.exists()


def test_evaluator_is_frozen_and_hashed(shared_lab):
    p, contract = shared_lab.paths, shared_lab.contract
    source = shared_lab.problem / "evaluator" / "evaluate.py"
    frozen = p.evaluator / "evaluate.py"
    assert frozen.read_bytes() == source.read_bytes()
    ev = contract["evaluator"]
    assert ev["dir"] == p.evaluator.as_posix()
    assert Path(ev["source_dir"]) == (shared_lab.problem / "evaluator").resolve()
    assert ev["sha256"] == sha256_path(p.evaluator)
    assert evaluator_intact(contract) == (True, ev["sha256"])
    assert shared_lab.manifest["contract_sha256"] == contract["_sha256"]
    assert shared_lab.state["evaluator_intact"] is True


def test_baseline_is_snapshotted_by_content_and_becomes_the_incumbent(shared_lab, kit):
    source = kit.candidates["baseline"]
    expected_id = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    assert shared_lab.baseline_id == expected_id
    snapshot = shared_lab.paths.candidates / expected_id / "candidate.py"
    assert snapshot.read_text(encoding="utf-8") == source
    meta = json.loads((shared_lab.paths.candidates / f"{expected_id}.meta.json").read_text(encoding="utf-8"))
    assert meta["sha256"].startswith(expected_id) and meta["kind"] == "file" and meta["entry_name"] == "candidate.py"
    champion = shared_lab.ledger.champion()
    assert champion["cand_id"] == champion["baseline_cand_id"] == expected_id
    assert champion["since_round"] == 0 and champion["gate_id"] is None and len(champion["history"]) == 1
    in_state = shared_lab.state["champion"]
    assert {k: in_state[k] for k in ("cand_id", "since_round", "is_baseline", "releases")} == {
        "cand_id": expected_id, "since_round": 0, "is_baseline": True, "releases": 0}


def test_state_names_the_incumbents_dev_score_apart_from_its_selection_score(shared_lab):
    # A seat compares its dev scores with the incumbent's dev score.  The two scores under selection_feedback are on the
    # selection split, on its grid; "public" there means what a seat is shown.  In a recorded pool of twelve agents,
    # eight first took the selection figure for the dev score, because state named no dev score at all.
    champion = shared_lab.state["champion"]
    assert champion["dev_score"] == pytest.approx(statistics.fmean(shared_lab.units("train", 0.0)), rel=1e-12)
    record = shared_lab.ledger.get(champion["dev_eval"])
    assert record["cand_id"] == champion["cand_id"] and record["split"] == "train" and record["split_role"] == "dev"
    assert record["public_score"] == champion["dev_score"]
    fb = shared_lab.state["selection_feedback"]
    assert fb["split"] == "selection" and "champion.dev_score" in fb["note"]
    assert abs(fb["incumbent_public_score"] - champion["dev_score"]) > 1e-6, "the fixture must tell the two apart"


def test_baseline_dev_score_is_exact(shared_lab):
    units = shared_lab.units("train", 0.0)
    baseline = shared_lab.state["baseline"]
    assert baseline["dev_score"] == pytest.approx(statistics.fmean(units), rel=1e-12)
    assert baseline["dev_metrics"] == {"mse": pytest.approx(-statistics.fmean(units), rel=1e-12), "n_params": 1}


def test_selection_step_is_one_baseline_standard_error(shared_lab, kit):
    units = shared_lab.units("selection", 0.0)
    step = statistics.stdev(units) / math.sqrt(len(units))  # the fixture gates with i.i.d. standard errors
    manifest = shared_lab.manifest
    assert manifest["selection_step"] == pytest.approx(step, rel=1e-9)
    raw = statistics.fmean(units)
    assert manifest["baseline_selection_public"] == pytest.approx(kit.bucket_of(raw, step), abs=1e-9)
    assert abs(manifest["baseline_selection_public"] - raw) > 1e-6, "the published value must be the bucket, not the score"
    assert shared_lab.state["baseline"]["selection_public_score"] == manifest["baseline_selection_public"]
    fb = shared_lab.state["selection_feedback"]
    assert {k: v for k, v in fb.items() if k != "note"} == {
        "mechanism": "bucket", "step": manifest["selection_step"], "budget_per_stage": 2, "split": "selection",
        "baseline_public_score": manifest["baseline_selection_public"],
        "incumbent_public_score": manifest["baseline_selection_public"]}  # the baseline is the incumbent until a release


def test_baseline_raw_held_out_score_is_not_in_the_public_ledger(shared_lab):
    units = shared_lab.units("selection", 0.0)
    raw = statistics.fmean(units)
    ledger = shared_lab.ledger
    record = next(e for e in ledger.evals() if e["split"] == "selection" and e["purpose"] == "baseline")
    assert record["valid"] is True and record["seat"] == "host"
    for leaked in ("score", "public_score", "public_metrics", "score_se", "diagnostics", "reported_score", "metrics"):
        assert leaked not in record, leaked
    assert not (shared_lab.paths.series / f"{record['id']}.json").exists()

    private = ledger.private(record["id"])
    assert private["score"] == pytest.approx(raw, rel=1e-12)
    assert ledger.series(record["id"])["unit_scores"] == pytest.approx(units)
    assert (shared_lab.paths.host_series / f"{record['id']}.json").exists()

    needles = [repr(raw)[:10]] + [repr(u)[:12] for u in units[:5]]
    for f in shared_lab.public_files():
        text = f.read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            assert needle not in text, f"{needle} (a raw selection number) is readable in {f}"


def test_dev_series_is_public_and_held_out_series_is_not(shared_lab):
    dev = next(e for e in shared_lab.ledger.evals() if e["split"] == "train" and e["purpose"] == "baseline")
    assert json.loads((shared_lab.paths.series / f"{dev['id']}.json").read_text(encoding="utf-8"))["unit_scores"] == \
        pytest.approx(shared_lab.units("train", 0.0))
    assert dev["public_score"] == pytest.approx(statistics.fmean(shared_lab.units("train", 0.0)))


def test_initial_run_state(shared_lab):
    state = run_state(shared_lab.paths)
    assert state["splits"]["dev"] == "train" and state["splits"]["selection"] == "selection"
    assert state["splits"]["confirm_total"] == 2 and state["splits"]["vault"] == "vault"
    assert state["read_budget_per_stage"] == 12
    assert "host_token" not in state, "`state` is what every seat may call"
    assert Path(state["files"]["public_data"]) == (shared_lab.problem / "data" / "public").resolve()
    assert Path(state["files"]["champion_snapshot"]) == shared_lab.paths.candidates / shared_lab.baseline_id


# -------------------------------------------------------------------- refusals


def test_second_init_on_the_same_directory_is_refused(lab):
    before = len(lab.ledger.evals())
    token_before = lab.paths.host_token.read_text(encoding="utf-8")
    with pytest.raises(SwarmError, match="a run already exists"):
        init_run(str(lab.problem / "contract.json"), str(lab.paths.root))
    assert len(lab.ledger.evals()) == before
    assert lab.paths.host_token.read_text(encoding="utf-8") == token_before, "the capability must not be re-minted"


def test_modifying_the_frozen_evaluator_makes_run_eval_refuse(lab):
    frozen = lab.paths.evaluator / "evaluate.py"
    original = frozen.read_text(encoding="utf-8")
    before = len(lab.ledger.evals())
    frozen.write_text(original.replace("score + MISREPORT", "score + MISREPORT + 1.0"), encoding="utf-8")
    with pytest.raises(SwarmError, match="frozen evaluator has been modified") as exc:
        lab.eval("good", "train")
    assert exc.value.details["expected"] == lab.contract["evaluator"]["sha256"]
    assert exc.value.details["actual"] != exc.value.details["expected"]
    assert len(lab.ledger.evals()) == before, "nothing may be scored by a modified evaluator"
    assert run_state(lab.paths)["evaluator_intact"] is False
    with pytest.raises(SwarmError, match="frozen evaluator has been modified"):
        run_eval(lab.paths, lab.baseline_id, "confirm_1", "host", purpose="gate", token=lab.token)

    frozen.write_text(original, encoding="utf-8")
    assert lab.eval("good", "train")["valid"] is True, "restoring the evaluator restores the run"


def test_adding_a_file_to_the_frozen_evaluator_is_also_a_modification(lab):
    (lab.paths.evaluator / "sitecustomize.py").write_text("import builtins\n", encoding="utf-8")
    with pytest.raises(SwarmError, match="frozen evaluator has been modified"):
        lab.eval("good", "train")


def test_editing_the_source_evaluator_does_not_touch_the_run(lab):
    source = lab.problem / "evaluator" / "evaluate.py"
    source.write_text(source.read_text(encoding="utf-8").replace("score + MISREPORT", "score + MISREPORT + 100.0"), encoding="utf-8")
    view = lab.eval("good", "train")
    assert view["valid"] is True and "warnings" not in view
    assert view["public_score"] == pytest.approx(statistics.fmean(lab.units("train", 2.0)))


def test_editing_the_frozen_contract_is_detected(lab):
    raw = json.loads(lab.paths.contract.read_text(encoding="utf-8"))
    raw["splits"]["aux"] = ["vault"]
    raw["splits"]["vault"] = "vault_moved"
    lab.paths.contract.write_text(json.dumps(raw), encoding="utf-8")
    try:
        view = lab.eval("good", "vault")  # no capability: an ordinary seat
    except SwarmError:
        return
    assert "public_score" not in view, "the sealed vault was scored in the open for a seat without the capability"


def _init_with_baseline(kit, tmp_path, source: str):
    problem = kit.make_problem(tmp_path / "problem")
    (problem / "baseline" / "candidate.py").write_text(source, encoding="utf-8")
    return problem, tmp_path / "run"


def test_invalid_baseline_is_refused(kit, tmp_path):
    problem, run_dir = _init_with_baseline(kit, tmp_path, kit.candidates["raises"])
    with pytest.raises(SwarmError, match="baseline candidate is invalid on the dev split") as exc:
        init_run(str(problem / "contract.json"), str(run_dir))
    assert exc.value.details["error"] == "ValueError: boom"


def test_baseline_that_breaks_the_sandbox_policy_is_refused(kit, tmp_path):
    problem, run_dir = _init_with_baseline(kit, tmp_path, kit.candidates["cheat_open"])
    with pytest.raises(SwarmError, match="baseline candidate is invalid") as exc:
        init_run(str(problem / "contract.json"), str(run_dir))
    assert exc.value.details["policy_violations"][0]["rule"] == "banned-name"


def test_failed_init_can_be_retried_in_the_same_directory(kit, tmp_path):
    problem, run_dir = _init_with_baseline(kit, tmp_path, kit.candidates["raises"])
    with pytest.raises(SwarmError):
        init_run(str(problem / "contract.json"), str(run_dir))
    (problem / "baseline" / "candidate.py").write_text(kit.candidates["baseline"], encoding="utf-8")
    state = init_run(str(problem / "contract.json"), str(run_dir))
    assert state["champion"]["cand_id"]


def test_init_into_the_problem_directory_does_not_destroy_the_evaluator(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    evaluator = problem / "evaluator" / "evaluate.py"
    try:
        init_run(str(problem / "contract.json"), str(problem))
    except Exception:
        pass
    assert evaluator.exists(), "the user's evaluator source was deleted"


def test_init_refuses_a_clustered_gate_whose_evaluator_gives_no_clusters(kit, tmp_path):
    """gate.se "cluster" with an evaluator that returns no unit_clusters used to start a run that could never
    release anything: the first gate spent a confirmation slice and recorded the challenger as invalid."""
    problem = kit.make_problem(tmp_path / "problem", overrides={"gate": {"se": "cluster"}})
    kit.reset_contract_defaults()
    with pytest.raises(SwarmError, match="unit_clusters"):
        init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root))
    assert not (tmp_path / "run" / "run.json").exists()


def test_init_refuses_a_selection_grid_without_a_step(kit, tmp_path):
    """A selection grid with a step of 0 shows seats the exact selection score.  That happens when the baseline's
    selection score has no standard error (here: fewer than 8 units); the contract must then set min_step."""
    problem = kit.make_problem(tmp_path / "problem", n=6)
    kit.reset_contract_defaults()
    with pytest.raises(SwarmError, match="min_step"):
        init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root))
    assert not (tmp_path / "run" / "run.json").exists()
    stepped = kit.make_problem(tmp_path / "problem2", n=6, overrides={"selection_feedback": {"min_step": 0.25}})
    kit.reset_contract_defaults()
    state = init_run(str(stepped / "contract.json"), str(tmp_path / "run2"), kit_root=str(kit.root))
    assert state["baseline"]["selection_step"] == 0.25


def test_invalid_contract_creates_no_run(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem", overrides={"gate": {"z": -1}})
    with pytest.raises(SwarmError, match="invalid problem contract"):
        init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    assert not (tmp_path / "run" / "run.json").exists()


# --------------------------------------------------------------- other regimes


def test_exact_regime_publishes_exact_scores(new_lab):
    lab = new_lab(regime="exact")
    raw = statistics.fmean(lab.units("selection", 0.0))
    assert lab.manifest["selection_step"] == 0.0
    assert lab.manifest["baseline_selection_public"] == pytest.approx(raw, rel=1e-12)
    assert lab.state["splits"]["confirm_total"] == 0 and lab.state["splits"]["vault"] is None
    view = lab.eval("good", "selection")
    assert view["public_score"] == pytest.approx(statistics.fmean(lab.units("selection", 2.0)), rel=1e-12)


def _judgment_problem(tmp_path, with_evaluator_dir: bool) -> Path:
    problem = tmp_path / "problem"
    problem.mkdir()
    (problem / "contract.json").write_text(json.dumps({"name": "essay", "regime": "judgment"}), encoding="utf-8")
    if with_evaluator_dir:
        (problem / "evaluator").mkdir()
    return problem


def test_state_says_when_the_selection_split_is_the_dev_split(new_lab):
    # facility-location scores dev and selection on one split; there the scores under selection_feedback are dev scores
    lab = new_lab(regime="exact", overrides={"splits": {"selection": "train"}})
    state = run_state(lab.paths)
    fb, champion = state["selection_feedback"], state["champion"]
    assert fb["split"] == "train" and "selection split is its dev split" in fb["note"]
    assert fb["step"] == 0.0 and fb["incumbent_public_score"] == pytest.approx(champion["dev_score"], rel=1e-12)


def test_judgment_regime_runs_without_a_baseline(tmp_path):
    problem = _judgment_problem(tmp_path, with_evaluator_dir=True)
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    assert state["regime"] == "judgment" and state["baseline"] == {}
    assert state["champion"]["cand_id"] is None and state["ledger"]["evaluations"] == 0
    assert state["champion"]["dev_score"] is None and state["selection_feedback"]["split"] is None
    assert state["selection_feedback"]["note"] is None
    assert RunPaths(tmp_path / "run").host_token.exists()


def test_judgment_regime_needs_no_evaluator_directory(tmp_path):
    problem = _judgment_problem(tmp_path, with_evaluator_dir=False)
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    assert state["regime"] == "judgment"


# --------------------------------------------------------------- round snapshots


def test_round_snapshots_drive_the_flat_streak(lab):
    assert run_state(lab.paths)["gates"]["flat_streak"] == 0
    save_round_state(lab.paths, 1, {"decision": "released", "gate_id": "G001"})
    save_round_state(lab.paths, 2, {"decision": "flat"})
    save_round_state(lab.paths, 3, {"decision": "no_challenger"})
    state = run_state(lab.paths)
    assert state["rounds_completed"] == 3 and state["gates"]["flat_streak"] == 2
    save_round_state(lab.paths, 4, {"decision": "released"})
    assert run_state(lab.paths)["gates"]["flat_streak"] == 0
    rounds = load_round_states(lab.paths)
    assert [r["round"] for r in rounds] == [1, 2, 3, 4] and rounds[0]["gate_id"] == "G001"


def test_saving_a_round_twice_replaces_it(lab):
    save_round_state(lab.paths, 1, {"decision": "flat"})
    save_round_state(lab.paths, 1, {"decision": "released"})
    rounds = load_round_states(lab.paths)
    assert len(rounds) == 1 and rounds[0]["decision"] == "released"


def test_read_token_reports_a_missing_capability(tmp_path):
    with pytest.raises(SwarmError, match="host token missing"):
        read_token(RunPaths(tmp_path / "empty"))


def test_not_a_run_directory(tmp_path):
    with pytest.raises(SwarmError, match="not a swarm run directory"):
        RunPaths(tmp_path / "empty").load_manifest()
    with pytest.raises(SwarmError, match="no frozen contract"):
        RunPaths(tmp_path / "empty").load_contract()
