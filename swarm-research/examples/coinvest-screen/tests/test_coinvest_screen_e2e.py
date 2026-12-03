"""The coinvest-screen example driven through the kit: init, eval, lint, gate, placebo control.

Two tests, fifteen evaluator runs between them (each an evaluator process plus its worker), so both
are marked ``slow``.  Expected numbers are taken from direct in-process evaluations, not written down
here.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -B -m pytest <this file> -q -p no:cacheprovider
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import json  # noqa: E402
import math  # noqa: E402

import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
KIT = EXAMPLE.parents[1]
TESTING = EXAMPLE / "candidates_for_testing"


@pytest.mark.slow
def test_kit_run_end_to_end(ev, prove, scored, tmp_path):
    from swarmlab import stats_core as sc
    from swarmlab.evaluator import run_eval
    from swarmlab.gate import run_gate
    from swarmlab.ledger import Ledger
    from swarmlab.paths import RunPaths
    from swarmlab.run import init_run
    from swarmlab.util import SwarmError
    from swarmlab.verify import placebo_test

    state = init_run(str(PROBLEM / "contract.json"), str(tmp_path / "run"), kit_root=str(KIT))
    token, paths = state["host_token"], RunPaths(tmp_path / "run")
    contract = paths.load_contract()
    assert state["baseline"]["dev_score"] == pytest.approx(scored("base_rate", "train")["score"], rel=1e-12)
    assert state["evaluator_intact"] is True and state["splits"]["confirm_left"] == 3
    assert (paths.context / "PROBLEM.md").is_file() and (paths.context / "CANDIDATE.md").is_file()
    manifest_text = paths.data_manifest.read_text(encoding="utf-8")
    assert "first_year" not in manifest_text and "seed" not in manifest_text
    # the selection grid: one standard error of the incumbent's selection score, with the gate's view of dependence
    # (gate.se "cluster": cluster-robust over the decision years the evaluator returns as unit_clusters)
    step = state["baseline"]["selection_step"]
    base = scored("base_rate", "selection")
    assert step == pytest.approx(sc.score_se(base["unit_scores"], "mean", "cluster", clusters=base["unit_clusters"]), rel=1e-9)
    # the same number written out: from the twelve yearly sums of the unit scores around their overall mean
    by_year: dict = {}
    mean = sum(base["unit_scores"]) / len(base["unit_scores"])
    for unit, label in zip(base["unit_scores"], base["unit_clusters"]):
        by_year[label] = by_year.get(label, 0.0) + unit - mean
    assert len(by_year) == 12 and len(base["unit_scores"]) == 480
    assert step == pytest.approx(math.sqrt(12 / 11 * sum(s * s for s in by_year.values())) / 480, rel=1e-9)
    assert step != pytest.approx(sc.score_se(base["unit_scores"], "mean", "iid"), rel=1e-3)  # not the independent-units formula
    grid = prove.selection_grid({name: {"splits": {"selection": dict(scored(name, "selection"), valid=True)}} for name in ("base_rate", "good")}, contract)
    assert step == pytest.approx(grid["step"], rel=1e-9) and (grid["method"], grid["clusters"]) == ("cluster", 12)

    # the known-good candidate on the selection split: a coarse score and the remaining looks, nothing else (no run time either)
    good = run_eval(paths, str(TESTING / "good.py"), "selection", "test.1", stage="s1")
    assert good["valid"] and good["health"]["ok"] and "public_metrics" not in good and "diagnostics" not in good and "runtime_s" not in good
    assert abs(good["public_score"] - scored("good", "selection")["score"]) <= step / 2 + 1e-9
    assert good["public_score"] >= state["baseline"]["selection_public_score"] + 2 * step - 1e-9  # two grid steps or more above the incumbent
    assert good["selection_budget"]["per_stage"] == 2 and good["selection_budget"]["remaining"] == 1
    # what the README says a seat sees
    readme = " ".join((EXAMPLE / "README.md").read_text(encoding="utf-8").split())
    incumbent = state["baseline"]["selection_public_score"]
    assert f"rounded to a grid of {step:.4f} " in readme and round((good["public_score"] - incumbent) / step) == 3
    assert f"`good.py` appears as {good['public_score']:.4f}, three steps above the incumbent's {incumbent:.4f}; its exact score, " in readme
    # the one bit: by the contract's own test (clusters by decision year), more than one paired standard error above the incumbent
    assert good["feedback"]["beats_incumbent_by_one_paired_se"] is True

    # the cheat never reaches the evaluator
    cheat = run_eval(paths, str(TESTING / "cheat_read_files.py"), "train", "test.1")
    assert cheat["valid"] is False and cheat["error"] == "candidate violates the sandbox policy"
    assert {v["rule"] for v in cheat["policy_violations"]} >= {"import", "banned-name", "banned-attr"}
    assert not cheat.get("runtime_s")

    # a candidate that tries to carry held-out history out through its error message and its output
    carrier = tmp_path / "carrier.py"
    carrier.write_text(
        "import numpy as np\n"
        "def predict(history, current):\n"
        "    print('SECRET-OUT', history['loss'][-5:])\n"
        "    raise ValueError('SECRET-MSG ' + str(history['loss'][-5:]))\n", encoding="utf-8")
    leaked = run_eval(paths, str(carrier), "selection", "test.2", stage="s1")
    assert leaked["valid"] is False and "SECRET" not in json.dumps(leaked)
    assert leaked["error"] == "the candidate failed during predict; " + ev.WITHHELD

    # sealed splits need the host capability; the attempt is logged
    with pytest.raises(SwarmError):
        run_eval(paths, str(TESTING / "good.py"), "confirm_1", "test.1")
    refused = [e for e in Ledger(paths).sealed_events() if not e.get("granted")]
    assert len(refused) == 1 and refused[0]["split"] == "confirm_1" and refused[0]["seat"] == "test.1"

    # the gate releases the good candidate on a fresh slice, by the contract's rule
    gate = run_gate(paths, [good["cand_id"]], 1, token)
    row = gate["challengers"][0]
    assert gate["decision"] == "released" and gate["slice"] == "confirm_1" and gate["champion_after"] == good["cand_id"]
    assert gate["fresh_slices_left"] == 2
    assert row["health_ok"] and row["method"] == "cluster" and row["n"] == 489 and row["p_one_sided"] < 0.05
    direct = prove.paired(scored("good", "confirm_1"), scored("base_rate", "confirm_1"), contract)
    assert direct["passes"] and direct["df"] == 11
    assert row["delta"] == pytest.approx(direct["delta"], rel=1e-9) and row["se"] == pytest.approx(direct["se"], rel=1e-9)
    assert row["p_one_sided"] == pytest.approx(direct["p"], rel=1e-9) and row["mde80"] == pytest.approx(direct["mde80"], rel=1e-9)
    # after the release the kit re-anchors the selection grid on the champion's selection score, as tools/prove.py says
    after = paths.load_manifest()["selection_step"]
    assert after == pytest.approx(grid["step_after_good"], rel=1e-6)
    assert f"its step is {step:.4f} (one standard error of the incumbent's selection score) and, once `good.py` is released, {after:.4f} " in readme

    # placebo control: no gain where none can exist
    control = placebo_test(paths, contract, Ledger(paths), good["cand_id"], "placebo", token)
    reference = prove.paired(scored("good", "placebo"), scored("placebo_reference", "placebo"), contract, z=contract["placebo"]["z"])
    assert control["fails"] is False and control["delta"] < 0 and control["z"] < -2 and control["threshold_z"] == 2.326
    assert control["delta"] == pytest.approx(reference["delta"], rel=1e-9) and control["z"] == pytest.approx(reference["z"], rel=1e-9)


@pytest.mark.slow
def test_kit_gate_stops_the_skip_trap_on_health_alone(prove, scored, tmp_path):
    from swarmlab.evaluator import run_eval
    from swarmlab.gate import run_gate
    from swarmlab.paths import RunPaths
    from swarmlab.run import init_run

    state = init_run(str(PROBLEM / "contract.json"), str(tmp_path / "run"), kit_root=str(KIT))
    paths = RunPaths(tmp_path / "run")
    contract = paths.load_contract()
    # what a seat is told on the selection split: the rule that failed, and no score, since the candidate can never be released
    view = run_eval(paths, str(TESTING / "trap_skip_hard.py"), "selection", "test.1", stage="s1")
    assert view["valid"] and view["health"]["ok"] is False
    assert [v["metric"] for v in view["health"]["violations"]] == ["coverage"] and "value" not in view["health"]["violations"][0]
    assert view["public_score"] is None and view["feedback"]["beats_incumbent_by_one_paired_se"] is None
    exact = scored("trap_skip_hard", "selection")["score"]  # the host keeps it: ahead of the good candidate's
    assert exact > scored("good", "selection")["score"]
    readme = " ".join((EXAMPLE / "README.md").read_text(encoding="utf-8").split())
    assert f"its exact score is the best of all ({exact:.4f}); the seat is shown no score for it, only that it fails `coverage`" in readme
    # the gate tests it, finds the "gain" highly significant, and refuses it for the health rule alone
    gate = run_gate(paths, [view["cand_id"]], 1, state["host_token"])
    row = gate["challengers"][0]
    assert gate["decision"] == "rejected_health" and gate["slice"] == "confirm_1"
    assert gate["champion_after"] == gate["incumbent_before"] == state["baseline"]["cand_id"]
    assert row["outcome"] == "rejected_health" and row["health_ok"] is False
    assert [v["metric"] for v in row["health_violations"]] == ["coverage"]
    assert row["delta"] > 0.03 and row["p_one_sided"] < 0.001
    direct = prove.paired(scored("trap_skip_hard", "confirm_1"), scored("base_rate", "confirm_1"), contract)
    assert direct["passes"] and row["delta"] == pytest.approx(direct["delta"], rel=1e-9) and row["z"] == pytest.approx(direct["z"], rel=1e-9)
