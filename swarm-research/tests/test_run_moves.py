"""A run folder can be moved or copied: it uses the frozen evaluator inside itself, and says so plainly when the
problem's data is no longer where the run was created from."""
from __future__ import annotations

import shutil

import pytest

from swarmlab.evaluator import run_eval
from swarmlab.paths import RunPaths
from swarmlab.report import build_report
from swarmlab.run import init_run, run_state
from swarmlab.util import SwarmError


@pytest.fixture
def moved(kit, tmp_path):
    """A run created in one place and then moved to another; the place it was created in no longer exists."""
    problem = kit.make_problem(tmp_path / "problem")
    kit.reset_contract_defaults()
    init_run(str(problem / "contract.json"), str(tmp_path / "made-here" / "run"), kit_root=str(kit.root))
    shutil.copytree(tmp_path / "made-here" / "run", tmp_path / "kept" / "run")
    shutil.rmtree(tmp_path / "made-here")
    return RunPaths(tmp_path / "kept" / "run"), problem, tmp_path


def test_a_moved_run_answers_state_and_report(moved):
    paths, _, _ = moved
    contract = paths.load_contract()
    assert contract["evaluator"]["dir"] == paths.evaluator.as_posix()      # its own copy, where the folder is now
    state = run_state(paths)
    assert state["evaluator_intact"] is True
    assert "Swarm research report" in build_report(paths)


def test_a_moved_run_still_scores_candidates(moved, kit):
    paths, _, tmp = moved
    cand = tmp / "c.py"
    cand.write_text(kit.candidates["good"], encoding="utf-8")
    view = run_eval(paths, str(cand), "train", "A.1", round_no=1, stage="r1e1")
    assert view["valid"] is True and view["n_units"] == kit.n_units


def test_the_recorded_hash_still_guards_the_moved_evaluator(moved):
    paths, _, _ = moved
    target = next(p for p in paths.evaluator.rglob("*.py"))
    target.write_text(target.read_text(encoding="utf-8") + "\n# edited after the run was frozen\n", encoding="utf-8")
    assert run_state(paths)["evaluator_intact"] is False


def test_a_run_without_its_evaluator_says_so_instead_of_crashing(moved):
    paths, _, _ = moved
    shutil.rmtree(paths.evaluator)
    assert run_state(paths)["evaluator_intact"] is False


def test_a_missing_data_folder_is_named_when_something_has_to_be_scored(moved, kit):
    paths, problem, tmp = moved
    shutil.move(str(problem / "data"), str(tmp / "data-moved-away"))
    assert run_state(paths)["evaluator_intact"] is True                     # reading the run needs no data
    assert "Swarm research report" in build_report(paths)
    cand = tmp / "c.py"
    cand.write_text(kit.candidates["good"], encoding="utf-8")
    with pytest.raises(SwarmError, match="data folder is not where this run was created from"):
        run_eval(paths, str(cand), "train", "A.1", round_no=1, stage="r1e1")
