"""Seat keys, exact-score challenger ranking, grid re-anchoring, reused-slice privacy and the
guards around ``init`` and candidate paths.

These use the fixture problem of ``conftest.py`` (y = 2x + e, unit score = -(y - prediction)^2).
"""

from __future__ import annotations

import json
import math
import statistics

import pytest

from swarmlab.gate import pick_challengers, run_gate_auto
from swarmlab.ledger import Ledger
from swarmlab.paths import RunPaths
from swarmlab.run import check_seat_key, init_run, read_seat_secret, run_state
from swarmlab.util import SwarmError, seat_key
from swarmlab.verify import finalist_table, verify_round

# ------------------------------------------------------------------- seat keys


def test_seat_key_matches_the_value_the_orchestration_script_derives():
    # The workflow script derives the same key in JavaScript; tests/check_workflows.py compares the two
    # implementations, and this pins the Python side to a value computed independently in QuickJS.
    import hashlib
    import hmac

    secret = "0123456789abcdef0123456789abcdef"
    assert seat_key(secret, "A.1") == "b209e411c47b241798258303"
    assert seat_key(secret, "A.1") == hmac.new(secret.encode(), b"A.1", hashlib.sha256).hexdigest()[:24]
    assert seat_key(secret, "A.1") != seat_key(secret, "A.2")
    assert seat_key(secret[:-1] + "e", "A.1") != seat_key(secret, "A.1")


def test_runs_without_seat_keys_accept_any_seat(lab):
    assert lab.manifest["seat_keys"] is False
    check_seat_key(lab.paths, "A.1", None)  # no error
    assert read_seat_secret(lab.paths) is None


@pytest.fixture
def keyed(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    kit.reset_contract_defaults()
    state = init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root), seat_keys=True)
    paths = RunPaths(tmp_path / "run")
    cand = tmp_path / "good.py"
    cand.write_text(kit.candidates["good"], encoding="utf-8")
    return paths, state, str(cand)


def test_seat_keys_bind_a_command_to_its_seat(keyed):
    paths, state, _ = keyed
    assert state["seat_keys"] is True and run_state(paths)["seat_keys"] is True
    secret = read_seat_secret(paths)
    assert secret and len(secret) == 32
    mine = seat_key(secret, "A.1")
    check_seat_key(paths, "A.1", mine)
    for seat, key in (("A.1", None), ("A.1", ""), ("A.1", seat_key(secret, "A.2")), ("A.2", mine), ("skeptic.leakage", mine)):
        with pytest.raises(SwarmError, match="seat key"):
            check_seat_key(paths, seat, key)
    with pytest.raises(SwarmError, match="host identities"):
        check_seat_key(paths, "host.verify", mine)


def test_the_seat_secret_is_in_no_public_file_and_no_state(keyed):
    paths, state, _ = keyed
    secret = read_seat_secret(paths)
    # init hands the secret and the host key to whoever created the run, once; nothing shows them again
    assert state["seat_secret"] == secret and state["host_key"] == seat_key(secret, "host")
    later = json.dumps(run_state(paths))
    assert secret not in later and state["host_key"] not in later
    assert run_state(paths)["seat_key_fingerprint"] and run_state(paths)["seat_key_fingerprint"] not in (secret, state["host_key"])
    for f in paths.root.rglob("*"):
        if f.is_file() and ".host" not in f.relative_to(paths.root).parts:
            text = f.read_text(encoding="utf-8", errors="replace")
            assert secret not in text and state["host_key"] not in text, f


def test_cli_refuses_a_seat_without_its_key(keyed, cli, tmp_path):
    paths, state, cand = keyed
    run, token = str(paths.root), state["host_token"]

    refused = cli("--run", run, "eval", "--candidate", cand, "--split", "train", "--seat", "A.1")
    assert refused.code == 2 and "seat key" in refused.json["error"]

    keys = cli("--run", run, "key", "--seat", "A.1,skeptic.leakage", "--token", token)
    assert keys.code == 0 and set(keys.json["keys"]) == {"A.1", "skeptic.leakage"}
    assert cli("--run", run, "key", "--seat", "A.1", "--token", "wrong").code == 2
    assert cli("--run", run, "key", "--seat", "host.verify", "--token", token).code == 2

    mine = keys.json["keys"]["A.1"]
    stolen_id = cli("--run", run, "eval", "--candidate", cand, "--split", "train", "--seat", "B.1", "--key", mine)
    assert stolen_id.code == 2, "another seat's id must not work with my key"
    ok = cli("--run", run, "eval", "--candidate", cand, "--split", "train", "--seat", "A.1", "--key", mine)
    assert ok.code == 0 and ok.json["valid"] is True

    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps({
        "kind": "conjecture", "author": "skeptic.leakage", "round": 1, "confidence": 0.5,
        "subtask": "Can an explorer sign a message as a skeptic?", "result": "An explorer tries to post under a skeptic identity.",
        "rationale": "none"}), encoding="utf-8")
    assert cli("--run", run, "bb", "post", "--file", str(forged), "--key", mine).code == 2
    assert cli("--run", run, "bb", "post", "--file", str(forged), "--key", keys.json["keys"]["skeptic.leakage"]).code == 0


def test_host_commands_need_the_host_key_or_the_token(keyed, cli):
    paths, state, cand = keyed
    run, host_key = str(paths.root), state["host_key"]
    mine = cli("--run", run, "--key", host_key, "key", "--seat", "A.1").json["keys"]["A.1"]
    before = len(Ledger(paths).sealed_events())
    for command in (["token"], ["key", "--seat", "A.2"], ["verify", "--round", "1"], ["gate", "--auto", "--round", "1"],
                    ["gate", "--preview", "--round", "1"], ["vault"], ["certify"], ["round", "save", "--round", "1", "--json", "{}"],
                    ["probe", "--candidate", cand, "--split", "vault"]):
        for key in (None, mine, "0" * 24):
            args = ["--run", run] + (["--key", key] if key else []) + command
            out = cli(*args)
            assert out.code == 2 and "host command" in out.json["error"], (command, key, out.json)
    events = Ledger(paths).sealed_events()[before:]
    assert len(events) == 27 and all(e["event"] == "host_command" and e["granted"] is False for e in events), "every refusal is on record"
    # the vault cannot be scored through `eval`, whatever is typed
    out = cli("--run", run, "--key", mine, "eval", "--candidate", cand, "--split", "vault", "--seat", "A.1")
    assert out.code == 2 and "sealed" in out.json["error"]
    assert cli("--run", run, "--key", mine, "eval", "--candidate", cand, "--split", "vault", "--seat", "A.1", "--purpose", "vault").code == 2
    # with the host key the same commands run, and no token is ever shown
    ok = cli("--run", run, "--key", host_key, "verify", "--round", "1")
    assert ok.code == 0 and ok.json["checked"] == 0
    assert cli("--run", run, "--key", host_key, "gate", "--auto", "--round", "1").json["decision"] == "no_challenger"
    assert Ledger(paths).vault_opens() == []


def test_the_cli_creates_keyed_runs_and_never_prints_the_token(kit, cli, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    out = cli("init", "--contract", str(problem / "contract.json"), "--run", str(tmp_path / "run"))
    assert out.code == 0 and out.json["seat_keys"] is True
    assert "host_token" not in out.json and len(out.json["host_key"]) == 24 and len(out.json["seat_secret"]) == 32
    token = (tmp_path / "run" / ".host" / "token").read_text(encoding="utf-8").strip()
    assert token not in out.stdout
    open_run = cli("init", "--contract", str(problem / "contract.json"), "--run", str(tmp_path / "open"), "--no-seat-keys")
    assert open_run.json["seat_keys"] is False and "host_key" not in open_run.json


def test_an_acceptance_probe_makes_the_run_uncertifiable(keyed, cli):
    paths, state, cand = keyed
    run, host_key = str(paths.root), state["host_key"]
    out = cli("--run", run, "--key", host_key, "probe", "--candidate", cand, "--split", "vault")
    assert out.code == 0 and out.json["valid"] is True and out.json["host_view"]["score"] is not None
    assert run_state(paths)["acceptance_run"] is True
    refused = cli("--run", run, "--key", host_key, "certify")
    assert refused.code == 2 and "acceptance probes" in refused.json["error"]


# ---------------------------------------- challengers are ranked on exact scores


def _three_in_one_bucket(lab, kit):
    """Three near-identical predictors posted by three seats; returns {cand_id: exact selection score}."""
    exact = {}
    for seat, beta in (("A.1", 1.9), ("B.1", 2.0), ("C.1", 2.1)):
        name = f"beta_{str(beta).replace('.', '_')}"
        lab.cand(name, kit.linear_candidate(beta))
        r = lab.post_result(str(lab.workdir / f"{name}.py"), "selection", seat=seat, round_no=1, stage="r1e1",
                            subtask=f"How does the slope {beta} predictor score on the selection split?")
        exact[r.cand_id] = statistics.fmean(lab.units("selection", beta))
        assert lab.ledger.get(r.eval_id)["public_score"] == pytest.approx(0.0, abs=1e-9), "all three sit in one bucket"
    return exact


def test_finalists_are_ranked_by_exact_score_without_showing_it(lab, kit):
    exact = _three_in_one_bucket(lab, kit)
    verify_round(lab.paths, lab.token, 1)
    table = finalist_table(lab.paths, 1, "selection", per_channel=5)
    assert [row["cand_id"] for row in table] == sorted(exact, key=exact.get, reverse=True)
    assert [row["rank"] for row in table] == [1, 2, 3]
    for row in table:
        assert not any("raw" in key for key in row), "the exact score never leaves the host"
        assert row["selection_public_score"] == pytest.approx(0.0, abs=1e-9)
    assert "selection_raw" in finalist_table(lab.paths, 1, "selection", with_private=True)[0]  # host-side callers only


def test_the_gate_takes_the_best_exact_score_not_the_first_in_the_bucket(lab, kit):
    exact = _three_in_one_bucket(lab, kit)
    best = max(exact, key=exact.get)
    verify_round(lab.paths, lab.token, 1)
    pick = pick_challengers(lab.paths, 1)
    assert [q["cand_id"] for q in pick["qualified"]] == sorted(exact, key=exact.get, reverse=True)
    assert "exact selection score" in pick["ranked_by"]
    assert not any("raw" in key for q in pick["qualified"] for key in q)
    out = run_gate_auto(lab.paths, 1, lab.token)
    assert out["decision"] == "released" and out["champion_after"] == best
    assert out["champion_message"] == next(q["message_id"] for q in pick["qualified"] if q["cand_id"] == best)


def test_a_candidate_no_better_than_the_incumbent_spends_no_slice(lab, kit):
    exact = _three_in_one_bucket(lab, kit)
    verify_round(lab.paths, lab.token, 1)
    first = run_gate_auto(lab.paths, 1, lab.token)
    assert first["decision"] == "released"
    left = run_state(lab.paths)["splits"]["confirm_left"]
    # round 2 offers nothing new: the two losers are still on the board, and neither beats the new incumbent
    second = run_gate_auto(lab.paths, 2, lab.token)
    assert second["decision"] == "no_challenger" and second["champion_message"] is None
    assert run_state(lab.paths)["splits"]["confirm_left"] == left
    assert {p["cand_id"] for p in second["selection"]["passed_over"]} == set(exact) - {first["champion_after"]}


# ----------------------------------------- the selection grid follows the incumbent


def test_the_selection_grid_is_reanchored_on_a_released_champion(lab, kit):
    before = lab.manifest["selection_step"]
    r = lab.post_result("good", "selection", seat="A.1", round_no=1, stage="r1e1")
    verify_round(lab.paths, lab.token, 1)
    out = run_gate_auto(lab.paths, 1, lab.token)
    assert out["champion_after"] == r.cand_id
    units = lab.units("selection", 2.0)
    step = statistics.stdev(units) / math.sqrt(len(units))  # the fixture gates with i.i.d. standard errors
    manifest = lab.manifest
    assert manifest["selection_step"] == pytest.approx(step, rel=1e-9) and manifest["selection_step"] < before / 3
    assert manifest["selection_step_history"] == [{"step": before, "until_champion": r.cand_id}]
    public = kit.bucket_of(statistics.fmean(units), step)
    assert out["selection"]["incumbent_selection_public_after"] == pytest.approx(public, abs=1e-9)
    assert run_state(lab.paths)["selection_feedback"]["incumbent_public_score"] == pytest.approx(public, abs=1e-9)
    assert run_state(lab.paths)["selection_feedback"]["baseline_public_score"] == manifest["baseline_selection_public"]
    # the dev score state names is the new champion's, from its first evaluation on the dev split
    dev = lab.eval("good", "train", seat="A.1", round_no=2, stage="r2e1")
    champion = run_state(lab.paths)["champion"]
    assert champion["cand_id"] == r.cand_id
    assert champion["dev_score"] == dev["public_score"] and champion["dev_eval"] == dev["id"]
    assert champion["dev_score"] == pytest.approx(statistics.fmean(lab.units("train", 2.0)), rel=1e-9)


# ------------------------------------------------ a reused slice says pass or fail


def test_a_reused_confirmation_slice_publishes_decisions_only(new_lab, kit):
    lab = new_lab(confirm=1, overrides={"gate": {"reuse": "alpha_spending", "max_gates": 3}})
    r = lab.post_result("good", "selection", seat="A.1", round_no=1, stage="r1e1")
    verify_round(lab.paths, lab.token, 1)
    out = run_gate_auto(lab.paths, 1, lab.token)
    assert out["decision"] == "released" and out["champion_after"] == r.cand_id
    shown = out["challengers"][0]
    assert shown["outcome"] == "released" and shown["delta"] is None and shown["z"] is None and shown["se"] is None

    ledger = Ledger(lab.paths)
    public = ledger.gates()[0]
    assert "stat" not in public["challengers"][0] and "withheld" in public["statistics"]
    full = ledger.gates(private=True)[0]
    truth = kit.paired_iid(lab.units("confirm_1", 2.0), lab.units("confirm_1", 0.0))
    assert full["challengers"][0]["stat"]["delta"] == pytest.approx(truth["delta"], rel=1e-9)

    # nothing an agent may read carries the confirmation statistic
    digits = f"{truth['delta']:.6f}"[:7]
    for f in lab.public_files():
        assert digits not in f.read_text(encoding="utf-8", errors="replace"), f
    board = [m for m in lab.bb.all(refresh=True) if m["kind"] == "gate"][0]
    assert "paired gain" not in board["result"] and "RELEASED" in board["result"]

    # the slice is still there for the next gate, at a stricter threshold than a single test would use
    state = run_state(lab.paths)["splits"]
    assert state["reused_slice"] is True and state["confirm_left"] == 2   # three planned gates, one used
    assert public["z_threshold"] > 1.645 and public["consumes_slice"] is False


def test_a_reused_slice_stops_at_its_planned_gates(new_lab, kit):
    lab = new_lab(confirm=1, overrides={"gate": {"reuse": "alpha_spending", "max_gates": 2}})
    for round_no, beta in ((1, 1.0), (2, 1.5), (3, 2.0)):
        lab.cand(f"b{round_no}", kit.linear_candidate(beta))
        lab.post_result(str(lab.workdir / f"b{round_no}.py"), "selection", seat=f"A.{round_no}", round_no=round_no,
                        stage=f"r{round_no}e1", subtask=f"How does the slope {beta} predictor score on the selection split?")
        verify_round(lab.paths, lab.token, round_no)
        out = run_gate_auto(lab.paths, round_no, lab.token)
        if round_no <= 2:
            assert out["decision"] == "released" and out["fresh_slices_left"] == 2 - round_no
        else:
            assert out["decision"] == "no_slice", out
    assert run_state(lab.paths)["splits"]["confirm_left"] == 0


def test_a_fresh_slice_is_published_in_full(lab):
    lab.post_result("good", "selection", seat="A.1", round_no=1, stage="r1e1")
    verify_round(lab.paths, lab.token, 1)
    out = run_gate_auto(lab.paths, 1, lab.token)
    assert out["challengers"][0]["delta"] is not None
    assert "stat" in Ledger(lab.paths).gates()[0]["challengers"][0]  # a spent slice has nothing left to protect
    assert Ledger(lab.paths).host_gates()[0]["challengers"][0]["stat"]["delta"] == out["challengers"][0]["delta"]


# ------------------------------------------------- guards around init and candidates


def test_init_needs_a_new_or_empty_directory(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("mine", encoding="utf-8")
    kit.reset_contract_defaults()
    with pytest.raises(SwarmError, match="not empty"):
        init_run(str(problem / "contract.json"), str(busy))
    assert [p.name for p in busy.iterdir()] == ["notes.txt"] and (busy / "notes.txt").read_text(encoding="utf-8") == "mine"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert init_run(str(problem / "contract.json"), str(empty))["champion"]["cand_id"]


def test_a_failed_init_leaves_an_existing_empty_directory_empty(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    (problem / "baseline" / "candidate.py").write_text(kit.candidates["raises"], encoding="utf-8")
    target = tmp_path / "run"
    target.mkdir()
    kit.reset_contract_defaults()
    with pytest.raises(SwarmError, match="baseline candidate is invalid"):
        init_run(str(problem / "contract.json"), str(target))
    assert target.is_dir() and list(target.iterdir()) == []


@pytest.mark.parametrize("which", ["host", "ledger", "evaluator", "run", "sealed"])
def test_the_runs_own_stores_cannot_be_submitted_as_a_candidate(lab, which):
    target = {"host": lab.paths.host, "ledger": lab.paths.root / "ledger", "evaluator": lab.paths.root / "evaluator",
              "run": lab.paths.root, "sealed": lab.problem / "data" / "sealed"}[which]
    stored_before = sorted(p.name for p in lab.paths.candidates.iterdir())
    with pytest.raises(SwarmError, match="candidate cannot"):
        lab.eval(str(target), "train")
    assert sorted(p.name for p in lab.paths.candidates.iterdir()) == stored_before, "nothing was copied into the store"
    for f in lab.paths.candidates.rglob("*"):
        if f.is_file():
            assert lab.token not in f.read_text(encoding="utf-8", errors="replace")


def test_a_file_inside_the_host_directory_cannot_be_submitted_either(lab):
    with pytest.raises(SwarmError, match="candidate cannot"):
        lab.eval(str(lab.paths.host_token), "train")


# ------------------------------------------ looks are counted on the host's clock


def test_relabelling_the_stage_does_not_buy_unlimited_selection_looks(lab, kit):
    # 2 looks per stage; at most 4 stages' worth between two gates, whatever the stage is called
    for i in range(8):
        lab.cand(f"probe{i}", kit.linear_candidate(1.0 + i / 100))
        view = lab.eval(str(lab.workdir / f"probe{i}.py"), "selection", seat="A.1", round_no=1, stage=f"made-up-{i}")
        assert view["valid"] is True
    lab.cand("probe8", kit.linear_candidate(1.5))
    with pytest.raises(SwarmError, match="selection budget for this round is spent"):
        lab.eval(str(lab.workdir / "probe8.py"), "selection", seat="A.1", round_no=1, stage="yet-another-label")
    with pytest.raises(SwarmError, match="selection budget for this round is spent"):
        lab.eval(str(lab.workdir / "probe8.py"), "selection", seat="A.1", round_no=7, stage="r7e1")  # a claimed round is a label too
    assert lab.eval(str(lab.workdir / "probe0.py"), "selection", seat="A.1", stage="made-up-0")["cached_from"], "re-asking is free"
    assert lab.eval(str(lab.workdir / "probe8.py"), "selection", seat="B.1", stage="r1e1")["valid"], "another seat has its own looks"
    # closing the round on the host's clock (a gate) gives the seat its looks back
    run_gate_auto(lab.paths, 1, lab.token)
    import time

    time.sleep(1.1)  # record timestamps have one-second resolution
    assert lab.eval(str(lab.workdir / "probe8.py"), "selection", seat="A.1", round_no=2, stage="r2e1")["valid"] is True
