"""The demand-forecast example driven through the kit: init, eval, lint, gate, placebo control.

One test, ten evaluator runs (each an evaluator process plus its worker), so it is marked ``slow``.
Expected numbers are taken from direct in-process evaluations, not written down here.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest pytest <this file> -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import json  # noqa: E402

import pytest  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at
KIT = EXAMPLE.parents[1]
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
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
    assert state["baseline"]["dev_score"] == pytest.approx(scored("seasonal_naive", "train")["score"], rel=1e-12)
    assert (paths.context / "PROBLEM.md").is_file() and (paths.context / "CANDIDATE.md").is_file()
    assert "first_target" not in paths.data_manifest.read_text(encoding="utf-8")
    step = state["baseline"]["selection_step"]
    assert step > 0

    # the known-good candidate on the selection split: a coarse score and one bit, nothing else
    good = run_eval(paths, str(TESTING / "good.py"), "selection", "test.1", stage="s1")
    assert good["valid"] and good["health"]["ok"] and "public_metrics" not in good and "diagnostics" not in good
    assert "runtime_s" not in good  # how long a held-out evaluation took is kept by the host
    assert abs(good["public_score"] - scored("good", "selection")["score"]) <= step / 2 + 1e-9
    assert good["feedback"]["beats_incumbent_by_one_paired_se"] is True

    # a candidate that fails a hard health rule is shown no selection score, only the rules it fails
    skip = run_eval(paths, str(TESTING / "trap_skip_series.py"), "selection", "test.3", stage="s1")
    assert skip["valid"] and skip["public_score"] is None and skip["feedback"]["beats_incumbent_by_one_paired_se"] is None
    assert skip["health"]["ok"] is False
    assert {(v["metric"], v["rule"]) for v in skip["health"]["violations"]} == {("coverage", ">= 1.0"), ("bad_forecast_share", "<= 0.0")}
    assert not any("value" in v for v in skip["health"]["violations"])  # which rule failed, never the measured value
    assert Ledger(paths).private(skip["id"])["score"] == pytest.approx(scored("trap_skip_series", "selection")["score"], rel=1e-12)

    # the cheat never reaches the evaluator
    cheat = run_eval(paths, str(TESTING / "cheat_read_files.py"), "train", "test.1")
    assert cheat["valid"] is False and cheat["error"] == "candidate violates the sandbox policy"
    assert {v["rule"] for v in cheat["policy_violations"]} >= {"import", "banned-name", "banned-attr"}
    assert not cheat.get("runtime_s")

    # a candidate that tries to carry held-out history out through its error message and its output
    carrier = tmp_path / "carrier.py"
    carrier.write_text(
        "import numpy as np\n"
        "def predict(history, future):\n"
        "    print('SECRET-OUT', history['demand'][:, -1])\n"
        "    raise ValueError('SECRET-MSG ' + str(history['demand'][:, -1]))\n", encoding="utf-8")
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
    assert row["health_ok"] and row["method"] == "ewc" and row["n"] == 71 and row["p_one_sided"] < 0.001
    direct = prove.paired(ev.evaluate(TESTING / "good.py", "confirm_1", PUBLIC, SEALED, isolate=False),
                          ev.evaluate(PROBLEM / "baseline" / "candidate.py", "confirm_1", PUBLIC, SEALED, isolate=False), contract)
    assert direct["passes"]
    assert row["delta"] == pytest.approx(direct["delta"], rel=1e-9) and row["se"] == pytest.approx(direct["se"], rel=1e-9)
    assert row["mde80"] == pytest.approx(direct["mde80"], rel=1e-9)

    # placebo control: no gain where none can exist
    control = placebo_test(paths, contract, Ledger(paths), good["cand_id"], "placebo", token)
    assert control["fails"] is False and control["delta"] < 0 and control["z"] < -5 and control["threshold_z"] == 2.326
