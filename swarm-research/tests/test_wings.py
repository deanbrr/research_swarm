"""Several sessions on one run: the lead and its wings (swarmlab/wings.py and the `wing` commands)."""
from __future__ import annotations

import threading
import time

import pytest

from swarmlab import wings
from swarmlab.paths import RunPaths
from swarmlab.run import init_run
from swarmlab.util import SwarmError


def charter(lab, round_no: int, author: str = "director", channel: str = "A") -> dict:
    return lab.post({"kind": "charter", "author": author, "round": round_no, "channel": channel,
                     "subtask": f"Round {round_no} charter, group {channel}: does the slope survive costs?",
                     "result": f"Group {channel} tests the slope under doubled costs in round {round_no}.",
                     "rationale": "Written from the problem statement."})


def test_a_run_with_one_session_never_waits(lab):
    """The lead always asks before it verifies.  With no wing the answer is immediate."""
    charter(lab, 1)
    t0 = time.monotonic()
    st = wings.wait(lab.paths, 1, timeout=60)
    assert st["ready"] is True and st["joined"] == 0 and time.monotonic() - t0 < 2.0
    closed = wings.close_round(lab.paths, 1)
    assert closed["closed"] is True and closed["unfinished"] == []


def test_a_round_is_open_from_the_lead_charters_until_it_is_closed(lab):
    assert wings.round_status(lab.paths, 1)["open"] is False
    with pytest.raises(SwarmError, match="not open for wings"):
        wings.join(lab.paths, 1, 2)
    charter(lab, 1, author="director.w3", channel="A3")       # a wing director's charter opens nothing
    assert wings.round_status(lab.paths, 1)["open"] is False
    charter(lab, 1)
    assert wings.round_status(lab.paths, 1)["open"] is True
    assert wings.next_round(lab.paths, 0, timeout=0) == {"open": True, "finished": False, "round": 1, "after": 0}
    assert wings.join(lab.paths, 1, 2)["status"] == "running"
    wings.close_round(lab.paths, 1)
    with pytest.raises(SwarmError, match="closed"):
        wings.join(lab.paths, 1, 3)
    assert wings.next_round(lab.paths, 0, timeout=0)["open"] is False      # round 1 is gone; round 2 is not open yet
    charter(lab, 2)
    assert wings.next_round(lab.paths, 1, timeout=0)["round"] == 2


def test_the_lead_waits_for_wings_that_joined_and_no_longer(lab):
    charter(lab, 1)
    wings.join(lab.paths, 1, 2)
    wings.join(lab.paths, 1, "3", "A3,B3")
    st = wings.wait(lab.paths, 1, timeout=0)
    assert st["ready"] is False and st["running"] == ["2", "3"]
    threading.Timer(0.5, lambda: (wings.done(lab.paths, 1, 2, posted=7), wings.done(lab.paths, 1, 3, posted=4))).start()
    t0 = time.monotonic()
    st = wings.wait(lab.paths, 1, timeout=30)
    assert st["ready"] is True and st["done"] == ["2", "3"] and time.monotonic() - t0 < 20
    assert [w["posted"] for w in st["wings"]] == [7, 4]


def test_a_wing_that_dies_does_not_hold_the_run_for_ever(lab):
    charter(lab, 1)
    wings.join(lab.paths, 1, 2)
    st = wings.wait(lab.paths, 1, timeout=1)
    assert st["ready"] is False
    closed = wings.close_round(lab.paths, 1)
    assert closed["unfinished"] == ["2"]
    with pytest.raises(SwarmError, match="closed"):
        wings.join(lab.paths, 1, 2)


def test_expected_wings_are_waited_for_even_before_they_join(lab):
    charter(lab, 1)
    wings.open_round(lab.paths, 1, expect=1)
    assert wings.wait(lab.paths, 1, timeout=0)["ready"] is False        # one wing is expected and none has joined
    wings.join(lab.paths, 1, 2)
    wings.done(lab.paths, 1, 2)
    assert wings.wait(lab.paths, 1, timeout=0)["ready"] is True


def test_wing_ids_and_group_ids_are_checked(lab):
    charter(lab, 1)
    for bad in ("1", "10", "w2", "", "A"):
        with pytest.raises(SwarmError, match="2 to 9"):
            wings.join(lab.paths, 1, bad)
    with pytest.raises(SwarmError, match="capital letter followed by 2"):
        wings.join(lab.paths, 1, 2, "A3")
    with pytest.raises(SwarmError, match="never joined"):
        wings.done(lab.paths, 1, 4)
    wings.join(lab.paths, 1, 2, "A2,B2")
    wings.done(lab.paths, 1, 2)
    with pytest.raises(SwarmError, match="already reported"):
        wings.join(lab.paths, 1, 2)


def test_wings_stop_when_the_lead_ends_the_run(lab):
    charter(lab, 1)
    wings.close_round(lab.paths, 1)
    assert wings.next_round(lab.paths, 1, timeout=0) == {"open": False, "finished": False, "after": 1}
    wings.finish(lab.paths, "certified")
    assert wings.next_round(lab.paths, 1, timeout=30)["finished"] is True
    with pytest.raises(SwarmError, match="ended"):
        wings.open_round(lab.paths, 2)


def test_wing_commands_are_host_commands(kit, cli, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    kit.reset_contract_defaults()
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root), seat_keys=True)
    paths = RunPaths(tmp_path / "run")
    run, host = str(paths.root), state["host_key"]
    seat = cli("--run", run, "--key", host, "key", "--seat", "A.1").json["keys"]["A.1"]
    assert cli("--run", run, "--key", seat, "wing", "status").code == 2          # a seat's key runs no wing command
    assert cli("--run", run, "wing", "wait", "--round", "1", "--timeout", "0").code == 2
    out = cli("--run", run, "--key", host, "wing", "wait", "--round", "1", "--timeout", "0")
    assert out.code == 0 and out.json["ready"] is True and out.json["joined"] == 0
    assert cli("--run", run, "--key", host, "wing", "open", "--round", "1", "--expect", "1").json["open"] is True
    assert cli("--run", run, "--key", host, "wing", "join", "--round", "1", "--wing", "2", "--groups", "A2").json["status"] == "running"
    assert cli("--run", run, "--key", host, "wing", "done", "--round", "1", "--wing", "2", "--posted", "3").json["status"] == "done"
    assert cli("--run", run, "--key", host, "wing", "close", "--round", "1").json["closed"] is True
    assert cli("--run", run, "--key", host, "wing", "finish").code == 0
    assert cli("--run", run, "--key", host, "wing", "next", "--after", "1", "--timeout", "0").json["finished"] is True
