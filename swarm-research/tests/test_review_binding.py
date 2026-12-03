"""What a verdict's label may stand for, and what a seat may claim about itself.

Second round of review findings: the gate and the certificate took "verified" and "replication" at face
value, and a seat could declare its own stage.  Fixture problem (conftest.py): y = 2x + e.
"""

from __future__ import annotations

import json

import pytest

from swarmlab.auth import check_seat_key, read_seat_secret, seat_key
from swarmlab.certify import certify
from swarmlab.contract import load_contract
from swarmlab.gate import pick_challengers, run_gate_auto
from swarmlab.ladder import _reading
from swarmlab.ledger import Ledger
from swarmlab.paths import RunPaths
from swarmlab.run import init_run, run_state
from swarmlab.util import SwarmError
from swarmlab.verify import verify_round


def _result(lab, kit, beta=2.0, seat="A.1", round_no=1, name=None):
    name = name or f"s_{str(beta).replace('.', '_')}"
    lab.cand(name, kit.linear_candidate(beta))
    return lab.post_result(str(lab.workdir / f"{name}.py"), "selection", seat=seat, round_no=round_no, stage=f"r{round_no}e1",
                           subtask=f"How does the slope {beta} predictor ({name}) score on the selection split?")


def _verdict(lab, target, author, lens, verdict="verified", evidence=None, supersedes=None, text=None):
    draft = {"kind": "verdict", "author": author, "round": 1, "target": target, "verdict": verdict, "lens": lens,
             "subtask": f"Does {target} hold up under the {lens} lens ({author})?",
             "result": text or f"Checked {target} within the {lens} lens: provenance of constants, perturbation and a held-out fold. Verdict {verdict}.",
             "rationale": f"Review of {target}" + (f", scored as {evidence['eval_id']}" if evidence and evidence.get("eval_id") else "") + ".",
             "refs": [target] + ([evidence["eval_id"]] if evidence and evidence.get("eval_id") else [])}
    if evidence:
        draft["evidence"] = evidence
    if supersedes:
        draft["supersedes"] = supersedes
    return lab.post(draft)


def _released(lab, kit, beta=2.0):
    res = _result(lab, kit, beta)
    verify_round(lab.paths, lab.token, 1)
    assert run_gate_auto(lab.paths, 1, lab.token)["decision"] == "released"
    return res


def _rebuild(lab, kit, beta, author="replicator", name="rebuilt"):
    """The replicator scores a candidate of its own on the dev split; returns the evaluation id."""
    path = lab.cand(name, kit.linear_candidate(beta) + "\n# rebuilt from the method card\n")
    return lab.eval(path, "train", seat=author, stage="replicate")["id"]


# ------------------------------------------------------------ the gate wants the host's own check


def test_a_reviewers_verdict_does_not_replace_the_hosts_re_execution(lab, kit):
    res = _result(lab, kit)
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage")          # status becomes "verified" on this alone
    assert lab.status(res.msg_id) == "verified"
    pick = pick_challengers(lab.paths, 1, require_review=True)
    assert pick["qualified"] == [] and "the host has not re-executed it" in pick["passed_over"][0]["why"]
    out = run_gate_auto(lab.paths, 1, lab.token, require_review=True)
    assert out["decision"] == "no_challenger" and "re-executed by the host" in out["note"]
    assert Ledger(lab.paths).gates() == []


def test_a_withdrawn_verdict_proves_nothing_at_the_gate(lab, kit):
    res = _result(lab, kit)
    verify_round(lab.paths, lab.token, 1)
    first = _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage")
    assert [q["cand_id"] for q in pick_challengers(lab.paths, 1, require_review=True)["qualified"]] == [res.cand_id]
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage", verdict="inconclusive", supersedes=[first["id"]],
             text="On reflection the held-out fold was not independent of the fit, so my earlier verdict is withdrawn; the fold test with fresh rows would settle it.")
    pick = pick_challengers(lab.paths, 1, require_review=True)
    assert pick["qualified"] == [] and "no reviewer has examined it" in pick["passed_over"][0]["why"]


def test_a_refutation_must_be_the_reviewers_own_demonstration(lab, kit):
    res = _result(lab, kit)
    verify_round(lab.paths, lab.token, 1)
    baseline_eval = Ledger(lab.paths).find(lab.baseline_id, "train")[0]["id"]      # somebody else's evaluation
    with pytest.raises(SwarmError) as exc:
        _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage", verdict="refuted", evidence={"eval_id": baseline_eval})
    assert "was not requested by you" in str(exc.value.details)
    own = lab.eval("worse", "train", seat="skeptic.leakage.M1")["id"]
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage", verdict="refuted", evidence={"eval_id": own})
    assert lab.status(res.msg_id) == "contested"


# ------------------------------------------------------------ a replication the host can recompute


def test_a_replication_verdict_with_nothing_behind_it_does_not_open_the_vault(lab, kit):
    res = _released(lab, kit)
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage")
    _verdict(lab, res.msg_id, "replicator", "replication", text="Scratch check only: no rebuild was made, but the method card reads plausibly to me.")
    with pytest.raises(SwarmError, match="has not been through certification review") as exc:
        certify(lab.paths, lab.token)
    assert "cites no evaluation" in exc.value.message
    assert Ledger(lab.paths).vault_opens() == []


def test_a_faithful_rebuild_is_confirmed_by_the_hosts_own_comparison(lab, kit):
    res = _released(lab, kit)
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage")
    eid = _rebuild(lab, kit, 2.0)
    _verdict(lab, res.msg_id, "replicator", "replication", evidence={"eval_id": eid})
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "certified", out["reasons"]
    cert = json.loads((lab.paths.reports / "certificate.json").read_text(encoding="utf-8"))
    check = cert["champion_record"]["replication_checks"][0]
    assert check["backed"] and check["result"] == "pass" and check["correlation"] >= 0.995
    assert check["rebuilt_candidate"] != res.cand_id
    row = next(c for c in cert["checks"] if c["check"] == "clean-room replication")
    assert "cannot check that the rebuild was made without seeing" in row["scope"]


def test_a_rebuild_that_behaves_differently_is_not_a_replication_whatever_it_says(lab, kit):
    res = _released(lab, kit)
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage")
    eid = _rebuild(lab, kit, -1.0)                                     # a different method altogether
    _verdict(lab, res.msg_id, "replicator", "replication", evidence={"eval_id": eid})   # ...claimed "verified"
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "supported"
    assert any("does not behave like the champion" in r for r in out["reasons"])


def test_citing_the_champions_own_snapshot_is_not_a_rebuild(lab, kit):
    res = _released(lab, kit)
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage")
    same = lab.eval(res.cand_id, "train", seat="replicator", stage="replicate")["id"]
    _verdict(lab, res.msg_id, "replicator", "replication", evidence={"eval_id": same})
    with pytest.raises(SwarmError, match="has not been through certification review") as exc:
        certify(lab.paths, lab.token)
    assert "nothing was rebuilt" in exc.value.message


def test_the_certificate_does_not_count_a_withdrawn_refutation(lab, kit):
    res = _released(lab, kit)
    own = lab.eval("worse", "train", seat="skeptic.overfit.M1")["id"]
    refuted = _verdict(lab, res.msg_id, "skeptic.overfit.M1", "overfit", verdict="refuted", evidence={"eval_id": own})
    _verdict(lab, res.msg_id, "skeptic.overfit.M1", "overfit", supersedes=[refuted["id"]],
             text="The variant I scored changed two things at once; with only the suspected term removed the score is unchanged. My refutation is withdrawn and the claim held.")
    _verdict(lab, res.msg_id, "replicator", "replication", evidence={"eval_id": _rebuild(lab, kit, 2.0)})
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "certified", out["reasons"]
    cert = json.loads((lab.paths.reports / "certificate.json").read_text(encoding="utf-8"))
    by_id = {v["id"]: v for v in cert["champion_record"]["verdicts"]}
    assert by_id[refuted["id"]]["standing"] is False
    assert "1 verdict(s) were withdrawn" in next(c for c in cert["checks"] if c["check"] == "adversarial review")["detail"]


def test_an_inconclusive_reviewer_is_not_a_review(lab, kit):
    res = _released(lab, kit)
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage", verdict="inconclusive",
             text="Could not settle it: the fold test needs rows the dev split does not have. A fresh-data check would decide.")
    _verdict(lab, res.msg_id, "replicator", "replication", evidence={"eval_id": _rebuild(lab, kit, 2.0)})
    with pytest.raises(SwarmError, match="the ones on record are inconclusive"):
        certify(lab.paths, lab.token)


def test_a_result_the_host_never_re_executed_caps_the_tier(new_lab, kit):
    from swarmlab.gate import run_gate

    lab = new_lab()
    res = _result(lab, kit)
    assert run_gate(lab.paths, [res.cand_id], 1, lab.token)["decision"] == "released"   # the Python API, with no verify
    _verdict(lab, res.msg_id, "skeptic.leakage.M1", "leakage")
    _verdict(lab, res.msg_id, "replicator", "replication", evidence={"eval_id": _rebuild(lab, kit, 2.0)})
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "supported" and any("never re-executed by the host" in r for r in out["reasons"])


# ------------------------------------------------------------------ units cannot be left out


def test_a_candidate_scored_on_fewer_units_fails_a_health_gate(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    f = problem / "evaluator" / "evaluate.py"
    src = f.read_text(encoding="utf-8")
    old_units = 'units = [-(r["y"] - float(p)) ** 2 for r, p in zip(rows, pred)]'
    assert old_units in src and '"unit_ids": [r["id"] for r in rows]' in src
    # an evaluator that quietly drops the rows a candidate declines to predict
    src = src.replace(old_units, 'rows = [r for r, p in zip(rows, pred) if p is not None]\n    pred = [p for p in pred if p is not None]\n    ' + old_units)
    f.write_text(src, encoding="utf-8")
    kit.reset_contract_defaults()
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    paths = RunPaths(tmp_path / "run")
    from swarmlab.evaluator import run_eval

    skipper = tmp_path / "skipper.py"
    skipper.write_text("def predict(rows):\n    return [None if abs(r['x']) > 1.5 else 2.0 * r['x'] for r in rows]\n", encoding="utf-8")
    view = run_eval(paths, str(skipper), "selection", "A.1", round_no=1, stage="r1e1")
    assert view["valid"] is True and view["health"]["ok"] is False
    assert view["health"]["violations"][0]["metric"] == "units_scored"
    # the counts are chosen by the candidate (which units it declines): a held-out reply leaves them out, the dev split shows them
    held_out = view["health"]["violations"][0]
    assert "value" not in held_out and not any(ch.isdigit() for ch in held_out["problem"])
    dev = run_eval(paths, str(skipper), "train", "A.1", round_no=1, stage="r1e1")
    assert dev["health"]["violations"][0]["metric"] == "units_scored" and "units" in dev["health"]["violations"][0]["value"]
    honest = tmp_path / "honest.py"
    honest.write_text(kit.candidates["good"], encoding="utf-8")
    assert run_eval(paths, str(honest), "selection", "B.1", round_no=1, stage="r1e1")["health"]["ok"] is True
    assert state["champion"]["cand_id"]


# ------------------------------------------------------------------------------- stage keys


@pytest.fixture
def keyed(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    kit.reset_contract_defaults()
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root), seat_keys=True)
    return RunPaths(tmp_path / "run"), state, tmp_path


def test_a_stage_key_works_with_its_stage_only(keyed):
    paths, _, _ = keyed
    secret = read_seat_secret(paths)
    blind = seat_key(secret, "A.1", "r1e1")
    assert blind != seat_key(secret, "A.1") and blind != seat_key(secret, "A.1", "r1e2")
    assert check_seat_key(paths, "A.1", blind, "r1e1") is True          # the key proves the stage
    assert check_seat_key(paths, "A.1", seat_key(secret, "A.1"), "r1e1") is False   # a stage-free key: stage on trust
    for stage in ("r1e2", None, "r2e1"):
        with pytest.raises(SwarmError, match="seat key"):
            check_seat_key(paths, "A.1", blind, stage)
    with pytest.raises(SwarmError, match="seat key"):
        check_seat_key(paths, "A.2", blind, "r1e1")


def test_a_blind_stage_seat_cannot_read_ahead_by_relabelling_its_stage(keyed, cli, kit):
    paths, state, tmp = keyed
    run, host = str(paths.root), state["host_key"]

    def keys(stage):
        return cli("--run", run, "--key", host, "key", "--seat", "A.1,A.2", "--stage", stage).json["keys"]

    k1, k2 = keys("r1e1"), keys("r1e2")
    cand = tmp / "c.py"
    cand.write_text(kit.candidates["good"], encoding="utf-8")
    e = cli("--run", run, "--key", k1["A.2"], "--stage", "r1e1", "eval", "--candidate", str(cand), "--split", "train", "--seat", "A.2", "--round", "1")
    assert e.code == 0, e.stdout
    msg = tmp / "m.json"
    msg.write_text(json.dumps({"kind": "result", "author": "A.2", "round": 1,
                               "subtask": "How does the slope two predictor score on the dev split?",
                               "result": f"Slope two scored on the dev split as {e.json['id']}.", "rationale": f"Scored as {e.json['id']}.",
                               "refs": [e.json["id"]], "evidence": {"eval_id": e.json["id"]}}), encoding="utf-8")
    posted = cli("--run", run, "--key", k1["A.2"], "--stage", "r1e1", "bb", "post", "--file", str(msg)).json["posted"]

    def a1(key, stage, *args):
        return cli("--run", run, "--key", key, "--stage", stage, *args)

    assert a1(k1["A.1"], "r1e1", "bb", "search", "--q", "slope predictor", "--seat", "A.1").json["count"] == 0
    assert a1(k1["A.1"], "r1e1", "bb", "read", "--ids", posted, "--seat", "A.1").code == 2
    assert a1(k1["A.1"], "r1e1", "bb", "thread", "--id", posted, "--seat", "A.1").code == 2
    assert a1(k1["A.1"], "r1e1", "bb", "find", "--eval", e.json["id"], "--seat", "A.1").json["count"] == 0
    # claiming the exchange stage with the blind-stage key is refused
    relabel = a1(k1["A.1"], "r1e2", "bb", "search", "--q", "slope predictor", "--seat", "A.1")
    assert relabel.code == 2 and "works only with the stage it was issued for" in relabel.json["error"]
    # with the key the orchestrator issues for the exchange stage, the peer's message is there
    assert a1(k2["A.1"], "r1e2", "bb", "search", "--q", "slope predictor", "--seat", "A.1").json["count"] == 1
    assert a1(k2["A.1"], "r1e2", "bb", "thread", "--id", posted, "--seat", "A.1").json["nodes"][0]["id"] == posted


def test_board_lookups_need_an_identity_in_a_keyed_run(keyed, cli):
    paths, state, _ = keyed
    run = str(paths.root)
    for command in (["bb", "search", "--q", "anything"], ["bb", "thread", "--id", "M000001"], ["bb", "find", "--cand", "abc"]):
        out = cli("--run", run, *command)
        assert out.code == 2 and "needs --seat" in out.json["error"], out.stdout
    assert cli("--run", run, "--key", state["host_key"], "bb", "search", "--q", "anything").code == 0   # the host may look


def test_roles_are_matched_on_the_first_part_of_an_id_not_a_prefix(keyed, cli):
    paths, state, _ = keyed
    run, host = str(paths.root), state["host_key"]
    keys = cli("--run", run, "--key", host, "key", "--seat", "directorX,coordinator.1,director,hostile.1").json["keys"]
    for seat in ("directorX",):
        out = cli("--run", run, "--key", keys[seat], "bb", "dump", "--seat", seat)
        assert out.code == 2 and "coordination roles" in out.json["error"]
    assert cli("--run", run, "--key", keys["director"], "bb", "dump", "--seat", "director").code == 0
    # "hostile.1" is not the host: it cannot post a host-only kind or run a host command
    assert cli("--run", run, "--key", keys["hostile.1"], "verify", "--round", "1").code == 2


def test_research_and_leap_seats_work_under_their_own_keys(keyed, cli, tmp_path):
    """Deep research posts as scout.<share>.<n>, its lead as scout.<share>; the synthesist reads the whole board
    and posts conjectures.  Each under its own key, none with another's."""
    paths, state, _ = keyed
    run, host = str(paths.root), state["host_key"]
    keys = cli("--run", run, "--key", host, "key", "--seat", "scout.2,scout.2.1,synthesist,A.1").json["keys"]

    def post(seat, msg, key=None):
        f = tmp_path / f"{seat.replace('.', '_')}_{msg['kind']}.json"
        f.write_text(json.dumps(dict(msg, author=seat, round=1)), encoding="utf-8")
        return cli("--run", run, "--key", key or keys[seat], "bb", "post", "--file", str(f))

    src = post("scout.2.1", {"kind": "source", "subtask": "Does the effect survive trading costs?",
                             "result": "The cited passage reports that the profit falls sharply once costs are charged.",
                             "rationale": "A source read for the field share.",
                             "evidence": {"url": "https://example.org/paper", "quote": "profits are greatly reduced after trading costs are taken into account"}})
    assert src.code == 0, src.stdout
    sid = src.json["posted"]
    assert cli("--run", run, "--key", keys["scout.2"], "bb", "read", "--ids", sid, "--seat", "scout.2").code == 0
    syn = post("scout.2", {"kind": "fact", "subtask": "What do the sources of the field share establish?",
                           "result": f"One source ({sid}) reports that the profit falls once costs are charged; no second independent source was found.",
                           "rationale": f"Synthesis of the share; rests on {sid}.", "refs": [sid]})
    assert syn.code == 0 and syn.json["warnings"] == [], syn.stdout
    # the synthesist is a coordination role: it may read everything, and it posts hypotheses, not findings
    assert cli("--run", run, "--key", keys["synthesist"], "bb", "dump", "--seat", "synthesist").code == 0
    leap = post("synthesist", {"kind": "conjecture", "subtask": "Would a filter from another field remove the cost drag?",
                               "result": f"Join {sid} with the synthesis {syn.json['posted']}: treat the position as a state to be tracked, not rebuilt.",
                               "rationale": f"Transplant; combines {sid} and {syn.json['posted']}. First test: one dev evaluation.",
                               "refs": [sid, syn.json["posted"]], "confidence": 0.1})
    assert leap.code == 0, leap.stdout
    # an exploring seat is not a coordination role, and nobody posts under another seat's key
    assert cli("--run", run, "--key", keys["A.1"], "bb", "dump", "--seat", "A.1").code == 2
    assert post("synthesist", {"kind": "conjecture", "subtask": "x?", "result": "an idea posted under the wrong key",
                               "rationale": "none", "confidence": 0.1}, key=keys["A.1"]).code == 2


def test_a_probe_of_an_open_split_leaves_the_run_certifiable(keyed, cli, kit):
    paths, state, tmp = keyed
    run, host = str(paths.root), state["host_key"]
    cand = tmp / "c.py"
    cand.write_text(kit.candidates["good"], encoding="utf-8")
    assert cli("--run", run, "--key", host, "probe", "--candidate", str(cand), "--split", "no_such_split").code == 2
    assert cli("--run", run, "--key", host, "probe", "--candidate", str(cand), "--split", "train").code == 0
    assert run_state(paths)["acceptance_run"] is False
    assert cli("--run", run, "--key", host, "probe", "--candidate", str(cand), "--split", "selection").code == 0
    assert run_state(paths)["acceptance_run"] is True


# ------------------------------------------------------------------------- contract and ladder


def test_a_reused_slice_needs_its_planned_number_of_gates(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem", confirm=1, overrides={"gate": {"reuse": "alpha_spending"}})
    with pytest.raises(SwarmError) as exc:
        load_contract(problem / "contract.json")
    assert any("needs gate.max_gates" in p for p in exc.value.details["problems"])


def test_the_ladder_says_when_its_pool_is_empty():
    base = {"graded_at_n": 2.0, "n_budget": 2.0, "pool_size": 2, "budget": {"basis": "measured"}}
    idle = _reading(dict(base, level=3, independent_agents=2, independent_agents_without_a_finalist=2))
    assert "NOT INFORMATIVE" in idle and "exchanged" not in idle
    some = _reading(dict(base, level=1, independent_agents=4, independent_agents_without_a_finalist=1))
    assert "1 of the 4 independent agents produced no finalist" in some
