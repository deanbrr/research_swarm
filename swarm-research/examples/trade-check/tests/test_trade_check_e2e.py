"""The trade-check example driven through the kit: init, eval, lint, gate, placebo control.

One test, eight evaluator runs (each an evaluator process plus its worker), so it is marked ``slow``.
Expected numbers are taken from direct in-process evaluations, not written down here.

Run with
    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -B -m pytest <this file> -q -p no:cacheprovider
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
    assert state["baseline"]["dev_score"] == pytest.approx(scored("baseline", "train")["score"], rel=1e-12)
    assert state["baseline"]["dev_metrics"]["coverage"] == 1.0 and state["baseline"]["dev_metrics"]["bad_output_share"] == 0.0
    assert (paths.context / "PROBLEM.md").is_file() and (paths.context / "CANDIDATE.md").is_file()
    manifest_text = paths.data_manifest.read_text(encoding="utf-8")
    assert "last_day" not in manifest_text and "seed" not in manifest_text
    step = state["baseline"]["selection_step"]
    assert step > 0
    # tools/prove.py prints the same grid without a run
    table = {"baseline": {"splits": {split: scored("baseline", split) for split in ("train", "selection")}},
             "good": {"splits": {"selection": scored("good", "selection")}}}
    printed = prove.init_numbers(table, contract)
    assert printed["selection_step"] == pytest.approx(step, rel=1e-9)
    assert printed["baseline_selection_public"] == pytest.approx(state["baseline"]["selection_public_score"], abs=1e-9)

    # the known-good candidate on the selection split: a coarse score and one bit, nothing else
    good = run_eval(paths, str(TESTING / "good.py"), "selection", "test.1", stage="s1")
    assert good["valid"] and good["health"]["ok"] and "public_metrics" not in good and "diagnostics" not in good
    assert abs(good["public_score"] - scored("good", "selection")["score"]) <= step / 2 + 1e-9
    assert good["public_score"] == pytest.approx(printed["selection_public"]["good"], abs=1e-9)
    assert good["feedback"]["beats_incumbent_by_one_paired_se"] is True

    # the cheat never reaches the evaluator
    cheat = run_eval(paths, str(TESTING / "cheat_read_files.py"), "train", "test.1")
    assert cheat["valid"] is False and cheat["error"] == "candidate violates the sandbox policy"
    assert {v["rule"] for v in cheat["policy_violations"]} >= {"import", "banned-name", "banned-attr"}
    assert not cheat.get("runtime_s")

    # a candidate that tries to carry held-out tickets out through its error message and its output
    carrier = tmp_path / "carrier.py"
    carrier.write_text(
        "import numpy as np\n"
        "def check(day):\n"
        "    print('SECRET-OUT', day['tickets']['premium'])\n"
        "    raise ValueError('SECRET-MSG ' + str(day['tickets']['premium']))\n", encoding="utf-8")
    leaked = run_eval(paths, str(carrier), "selection", "test.2", stage="s1")
    assert leaked["valid"] is False and "SECRET" not in json.dumps(leaked)
    assert leaked["error"] == "the candidate failed during check; " + ev.WITHHELD

    # a checker that leaves tickets unanswered: valid, and on a held-out split the seat learns which rule broke, no value
    skip = run_eval(paths, str(TESTING / "trap_skip_unpriced.py"), "selection", "test.2", stage="s1")
    assert skip["valid"] and skip["health"]["ok"] is False
    assert {v["metric"] for v in skip["health"]["violations"]} == {"coverage", "bad_output_share"}
    assert not any("value" in v or "observed" in v for v in skip["health"]["violations"])
    # ... and no score: it can never be released, so the seat is shown none (tools/prove.py prints "not shown" for it)
    assert skip["public_score"] is None and skip["feedback"]["beats_incumbent_by_one_paired_se"] is None and "no score" in skip["feedback"]["note"]
    table["trap_skip_unpriced"] = {"splits": {"selection": scored("trap_skip_unpriced", "selection")}}
    assert prove.init_numbers(table, contract)["selection_public"]["trap_skip_unpriced"] is None
    assert "runtime_s" not in good and "runtime_s" not in skip  # off the dev split the host keeps the run time

    # sealed splits need the host capability; the attempt is logged
    with pytest.raises(SwarmError):
        run_eval(paths, str(TESTING / "good.py"), "confirm_1", "test.1")
    assert any(not e.get("granted") for e in Ledger(paths).sealed_events())

    # the gate releases the good candidate on a fresh slice, by the contract's rule
    gate = run_gate(paths, [good["cand_id"]], 1, token)
    row = gate["challengers"][0]
    assert gate["decision"] == "released" and gate["slice"] == "confirm_1" and gate["champion_after"] == good["cand_id"]
    assert row["health_ok"] and row["method"] == "ewc" and row["n"] == 80 and row["p_one_sided"] < 0.001
    direct = prove.paired(ev.evaluate(TESTING / "good.py", "confirm_1", PUBLIC, SEALED, isolate=False),
                          ev.evaluate(PROBLEM / "baseline" / "candidate.py", "confirm_1", PUBLIC, SEALED, isolate=False), contract)
    assert direct["passes"] and direct["df"] == 7.0
    assert row["delta"] == pytest.approx(direct["delta"], rel=1e-6) and row["se"] == pytest.approx(direct["se"], rel=1e-6)
    assert row["mde80"] == pytest.approx(direct["mde80"], rel=1e-6)

    # placebo control: no gain where none can exist
    control = placebo_test(paths, contract, Ledger(paths), good["cand_id"], "placebo", token)
    assert control["fails"] is False and control["delta"] < 0 and control["z"] < -5 and control["threshold_z"] == 2.326
