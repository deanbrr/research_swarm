"""The ending of a run that has no evaluator: the ballot is dealt and the votes are counted by code (swarmlab/panel.py)."""
from __future__ import annotations

import json

import pytest

from swarmlab import panel
from swarmlab.paths import RunPaths
from swarmlab.run import init_run
from swarmlab.util import SwarmError


def ballot(n: int = 6) -> list[dict]:
    return [{"id": f"F{i}", "text": f"Finding number {i} stated as a full sentence.", "teams": 1 + (i % 3),
             "challenge": "The sample is small.", "challenge_verdict": ("stands", "weakened", "falls")[i % 3], "gap": i == n}
            for i in range(1, n + 1)]


def vote(judge, top, least=None, table=1, needs="a second source"):
    return {"judge": judge, "seat": "a sceptical outsider", "table": table, "top": top, "least_trusted": least, "needs": needs}


def test_points_are_three_two_one_and_ties_follow_the_stated_rule():
    votes = [vote("j1", ["F1", "F2", "F3"], "F6"), vote("j2", ["F2", "F1", "F4"], "F6", table=2), vote("j3", ["F4", "F5"], "F2", table=3)]
    out = panel.tally(ballot(), votes)
    by = {f["id"]: f for f in out["findings"]}
    assert (by["F1"]["points"], by["F2"]["points"], by["F3"]["points"], by["F4"]["points"], by["F5"]["points"]) == (5, 5, 1, 4, 2)
    assert by["F1"]["firsts"] == 1 and by["F2"]["named_by"] == 2 and by["F6"]["least_trusted"] == 2
    # F1 and F2 tie on points; F2 has a least-trusted vote against it, so F1 ranks first
    assert out["ranking"][:3] == ["F1", "F2", "F4"]
    assert out["unranked"] == ["F6"] and out["judges"] == 3 and out["tables"] == 3
    assert out["limits"] == panel.LIMITS and len(out["needs"]) == 3


def test_ties_on_points_and_trust_go_to_the_finding_more_teams_reached():
    b = ballot(4)                       # teams: F1 2, F2 3, F3 1, F4 2
    out = panel.tally(b, [vote("j1", ["F1"]), vote("j2", ["F2"])])
    assert out["ranking"][:2] == ["F2", "F1"]


def test_a_vote_for_something_that_is_not_on_the_ballot_is_dropped_and_reported():
    out = panel.tally(ballot(), [vote("j1", ["F9", "F1", "F1", "F2", "F3", "F4"], "F77"), "not a vote"])
    by = {f["id"]: f for f in out["findings"]}
    assert (by["F1"]["points"], by["F2"]["points"], by["F3"]["points"], by["F4"]["points"]) == (3, 2, 1, 0)
    assert out["judges"] == 1
    text = " | ".join(out["problems"])
    assert "'F9' is not on the ballot" in text and "F1 named twice" in text and "F4 was dropped" in text
    assert "least trusted 'F77'" in text and "vote 2 is not an object" in text


def test_every_table_reads_the_ballot_from_a_different_place():
    ids = [f"F{i}" for i in range(1, 10)]
    tables = panel.deal(ids, 3)
    assert [t[0] for t in tables] == ["F1", "F4", "F7"]
    assert all(sorted(t) == sorted(ids) for t in tables)
    # every finding is read early at one table, in the middle at another and late at the third
    for fid in ids:
        thirds = sorted(t.index(fid) // 3 for t in tables)
        assert thirds == [0, 1, 2]
    assert panel.deal(ids, 1) == [ids]


@pytest.mark.parametrize("bad, why", [
    ([], "non-empty"),
    ([{"id": "A1", "text": "A full sentence here."}], "id must be F1"),
    ([{"id": "F1", "text": "short"}], "full sentence"),
    ([{"id": "F1", "text": "A full sentence here."}, {"id": "F1", "text": "Another full sentence."}], "twice"),
    ([{"id": "F1", "text": "A full sentence here.", "challenge_verdict": "maybe"}], "challenge_verdict"),
    ([{"id": "F1", "text": "A full sentence here.", "teams": -1}], "teams"),
    ([{"id": f"F{i}", "text": "A full sentence here."} for i in range(1, 17)], "at most 15"),
])
def test_a_malformed_ballot_is_refused_with_its_reasons(bad, why):
    with pytest.raises(SwarmError) as err:
        panel.tally(bad, [])
    assert why in (str(err.value) + " " + " ".join(err.value.details.get("problems", [])))


def test_the_tally_command_is_a_host_command_and_writes_the_record(kit, cli, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    kit.reset_contract_defaults()
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root), seat_keys=True)
    paths = RunPaths(tmp_path / "run")
    run, host = str(paths.root), state["host_key"]
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / "ballot.json").write_text(json.dumps(ballot()), encoding="utf-8")
    votes = paths.root / "tmp" / "votes.json"
    votes.parent.mkdir(parents=True, exist_ok=True)
    votes.write_text(json.dumps({"votes": [vote("judge.1.1", ["F3", "F1"], "F6"), vote("judge.1.2", ["F3"], "F6")]}), encoding="utf-8")
    seat = cli("--run", run, "--key", host, "key", "--seat", "A.1").json["keys"]["A.1"]
    assert cli("--run", run, "--key", seat, "panel", "tally", "--ballot", "reports/ballot.json", "--votes", "tmp/votes.json").code == 2
    out = cli("--run", run, "--key", host, "panel", "tally", "--ballot", "reports/ballot.json", "--votes", "tmp/votes.json")
    assert out.code == 0 and out.json["ranking"][:2] == ["F3", "F1"] and out.json["judges"] == 2
    saved = json.loads((paths.reports / "panel.json").read_text(encoding="utf-8"))
    assert saved["ranking"] == out.json["ranking"] and saved["limits"]
    report = cli("--run", run, "report")
    text = (paths.reports / "REPORT.md").read_text(encoding="utf-8")
    assert report.code == 0 and "The panel's ranking" in text and "the same model" in text

    # the written findings: drafted under a neutral name, kept by the host as reports/FINDINGS.md
    draft = paths.root / "tmp" / "panel-answer.md"
    draft.write_text("# Findings\n\n" + "The answer in three sentences, with what the panel is unsure of. " * 6, encoding="utf-8")
    keys = cli("--run", run, "--key", host, "key", "--seat", "consolidator,A.1").json["keys"]
    assert cli("--run", run, "--key", keys["A.1"], "panel", "publish", "--file", "tmp/panel-answer.md", "--seat", "A.1").code == 2
    assert cli("--run", run, "--key", keys["A.1"], "panel", "publish", "--file", "tmp/panel-answer.md", "--seat", "consolidator").code == 2
    short = paths.root / "tmp" / "short.md"
    short.write_text("too short", encoding="utf-8")
    assert cli("--run", run, "--key", keys["consolidator"], "panel", "publish", "--file", "tmp/short.md", "--seat", "consolidator").code == 2
    out = cli("--run", run, "--key", keys["consolidator"], "panel", "publish", "--file", "tmp/panel-answer.md", "--seat", "consolidator")
    assert out.code == 0 and out.json["findings_file"].endswith("reports/FINDINGS.md")
    assert (paths.reports / "FINDINGS.md").read_text(encoding="utf-8").startswith("# Findings")
    assert "The written findings" in (paths.reports / "REPORT.md").read_text(encoding="utf-8")
    assert cli("--run", run, "--key", host, "panel", "publish", "--file", "tmp/panel-answer.md").code == 0      # the host may too
