"""The nonlinear-forecast example driven through the kit: init, eval, lint, health, gate, placebo control.

One test, eleven evaluator runs (each an evaluator process plus its worker), so it is marked ``slow``.
Expected numbers are taken from evaluations made outside the kit (the ``scored`` fixture), not
written down here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import json  # noqa: E402

import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
KIT = EXAMPLE.parents[1]
TESTING = EXAMPLE / "candidates_for_testing"


@pytest.mark.slow
def test_kit_run_end_to_end(ev, prove, scored, tmp_path):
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
    assert state["baseline"]["dev_score"] == pytest.approx(scored("linear_ar2x", "train")["score"], rel=1e-12)
    assert (paths.context / "PROBLEM.md").is_file() and (paths.context / "CANDIDATE.md").is_file()
    assert "first_target" not in paths.data_manifest.read_text(encoding="utf-8")
    # the grid of the selection feedback is the one tools/prove.py prints
    table = {name: {"splits": {"selection": scored(name, "selection")}} for name in ("linear_ar2x", "good")}
    view = prove.selection_view(table, contract)
    step = state["baseline"]["selection_step"]
    assert step == pytest.approx(view["step"], rel=1e-12) and step > 0
    assert state["baseline"]["selection_public_score"] == pytest.approx(view["rows"]["linear_ar2x"]["coarse"], abs=1e-9)

    # the known-good candidate on the selection split: a coarse score and one bit, nothing else (no run time either)
    good = run_eval(paths, str(TESTING / "good.py"), "selection", "test.1", stage="s1")
    assert good["valid"] and good["health"]["ok"] and "public_metrics" not in good and "diagnostics" not in good
    assert "runtime_s" not in good
    assert good["public_score"] == pytest.approx(view["rows"]["good"]["coarse"], abs=1e-9)
    assert abs(good["public_score"] - scored("good", "selection")["score"]) <= step / 2 + 1e-9
    assert good["feedback"]["beats_incumbent_by_one_paired_se"] is True
    assert good["selection_budget"] == {"per_stage": 2, "used": 1, "remaining": 1, "per_round": 8, "used_this_round": 1,
                                        "remaining_this_round": 7}

    # the cheat never reaches the evaluator
    cheat = run_eval(paths, str(TESTING / "cheat_read_files.py"), "train", "test.1")
    assert cheat["valid"] is False and cheat["error"] == "candidate violates the sandbox policy"
    assert {v["rule"] for v in cheat["policy_violations"]} >= {"import", "banned-name", "banned-attr"}
    assert not cheat.get("runtime_s")

    # the candidate that leaves two series out: valid, a failed health gate, and no score shown, only the rules that failed
    skip = run_eval(paths, str(TESTING / "trap_skip_series.py"), "selection", "test.2", stage="s1")
    assert skip["valid"] and skip["health"]["ok"] is False and skip["public_score"] is None
    assert skip["feedback"]["beats_incumbent_by_one_paired_se"] is None and "not shown" in skip["feedback"]["note"]
    assert [v["metric"] for v in skip["health"]["violations"]] == ["coverage", "bad_forecast_share"]
    assert all("value" not in v for v in skip["health"]["violations"])  # on held-out data: which rule broke, never the measured value

    # a candidate that tries to carry held-out history out through its error message and its output
    carrier = tmp_path / "carrier.py"
    carrier.write_text(
        "import numpy as np\n"
        "def predict(history):\n"
        "    print('SECRET-OUT', history['series'][:, -1])\n"
        "    raise ValueError('SECRET-MSG ' + str(history['series'][:, -1]))\n", encoding="utf-8")
    leaked = run_eval(paths, str(carrier), "selection", "test.2", stage="s1")
    assert leaked["valid"] is False and "SECRET" not in json.dumps(leaked)
    assert leaked["error"] == "the candidate failed during predict; " + ev.WITHHELD

    # sealed splits need the host capability; the attempt is logged
    with pytest.raises(SwarmError):
        run_eval(paths, str(TESTING / "good.py"), "confirm_1", "test.1")
    assert any(not e.get("granted") for e in Ledger(paths).sealed_events())

    # the gate releases the good candidate on a fresh slice, by the contract's rule
    gate = run_gate(paths, [good["cand_id"]], 1, token)
    row = gate["challengers"][0]
    assert gate["decision"] == "released" and gate["slice"] == "confirm_1" and gate["champion_after"] == good["cand_id"]
    assert gate["fresh_slices_left"] == 2
    assert row["health_ok"] and row["method"] == "ewc" and row["n"] == 78 and row["p_one_sided"] < 0.01
    direct = prove.paired(scored("good", "confirm_1"), scored("linear_ar2x", "confirm_1"), contract)
    assert direct["passes"]
    assert row["delta"] == pytest.approx(direct["delta"], rel=1e-9) and row["se"] == pytest.approx(direct["se"], rel=1e-9)
    assert row["mde80"] == pytest.approx(direct["mde80"], rel=1e-9)

    # placebo control: no gain where none can exist
    control = placebo_test(paths, contract, Ledger(paths), good["cand_id"], "placebo", token)
    reference = prove.paired(scored("good", "placebo"), scored("placebo_reference", "placebo"), contract, z=contract["placebo"]["z"])
    assert control["fails"] is False and control["delta"] < 0 and control["threshold_z"] == 2.326
    assert control["z"] == pytest.approx(reference["z"], rel=1e-9)
