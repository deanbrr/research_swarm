"""The gate's integrity rules: one attempt per candidate, one decision per round, a closed run stays closed,
looks cannot be raced, a release must follow from the host's own records.

Every test here pins a defect that an adversarial review reproduced on an earlier version of the kit.
Fixture problem (conftest.py): y = 2x + e; candidates are slopes; the baseline predicts 0.
"""

from __future__ import annotations

import json
import threading

import pytest

from swarmlab.certify import certify
from swarmlab.credit import compute_credit, suggest_allocation
from swarmlab.evaluator import run_eval
from swarmlab.gate import pick_challengers, run_gate, run_gate_auto
from swarmlab.ladder import init_many, run_ladder
from swarmlab.ledger import Ledger
from swarmlab.run import init_run, run_state
from swarmlab.util import SwarmError
from swarmlab.verify import verify_round


def _post(lab, kit, beta, seat="A.1", round_no=1, name=None):
    name = name or f"slope_{str(beta).replace('.', '_').replace('-', 'm')}"
    lab.cand(name, kit.linear_candidate(beta))
    return lab.post_result(str(lab.workdir / f"{name}.py"), "selection", seat=seat, round_no=round_no, stage=f"r{round_no}e1",
                           subtask=f"How does the slope {beta} predictor ({name}) score on the selection split?")


def _reviewed(lab, msg_id, author="skeptic.leakage.M1", lens="leakage", verdict="verified"):
    return lab.post({
        "kind": "verdict", "author": author, "round": 1, "target": msg_id, "verdict": verdict, "lens": lens,
        "subtask": f"Does {msg_id} hold up under the {lens} lens?",
        "result": f"Attacked {msg_id} within the {lens} lens: perturbation, provenance of constants and a held-out fold; it held.",
        "rationale": f"Review of {msg_id}.", "refs": [msg_id],
    })


def _replicated(lab, kit, msg_id, beta=2.0):
    """A replication the host can recompute: the replicator scores its own rebuild on the dev split and cites it."""
    path = lab.cand("rebuilt_by_replicator", kit.linear_candidate(beta) + "\n# rebuilt from the method card\n")
    eid = lab.eval(path, "train", seat="replicator", stage="replicate")["id"]
    return lab.post({
        "kind": "verdict", "author": "replicator", "round": 1, "target": msg_id, "verdict": "verified", "lens": "replication",
        "subtask": f"Does a rebuild from the method card reproduce {msg_id}?",
        "result": f"Rebuilt from the card and scored as {eid}: the dev score matches the stated one and the per-unit scores track the champion's.",
        "rationale": f"Rebuild of {msg_id}, scored as {eid}.", "refs": [msg_id, eid], "evidence": {"eval_id": eid},
    })


# ------------------------------------------------------------ one attempt per candidate

# Data seed 11 of the fixture: the null candidate (slope 4, the baseline's expected loss) loses nothing on
# selection, FAILS nothing on confirm_1 ... the useful seed here is one where it fails the first slice and would
# pass the second.  Seed 6 was found by search: z on confirm_1 = -0.01, on confirm_2 = 2.05.
NULL_SEED = None


def _null_seed(kit):
    """A data seed where the null candidate looks fine on selection, fails confirm_1 and would pass confirm_2."""
    # through the fixture, not "import conftest": that name is ambiguous when the examples' tests share the session
    for seed in range(1, 4000):
        z = {}
        for split in ("selection", "confirm_1", "confirm_2"):
            rows = kit.make_rows(split, kit.n_units, seed, kit.noise_sd)
            z[split] = kit.paired_iid(kit.unit_scores(rows, 4.0), kit.unit_scores(rows, 0.0))["z"]
        if z["selection"] > 0.3 and z["confirm_1"] < 0.5 and z["confirm_2"] > 2.2:
            return seed
    raise AssertionError("no suitable seed")


def test_a_candidate_that_failed_the_gate_is_not_offered_again(new_lab, kit):
    seed = _null_seed(kit)
    lab = new_lab(seed=seed, confirm=3)
    assert kit.paired_iid(lab.units("confirm_2", 4.0), lab.units("confirm_2", 0.0))["z"] > 2.2, "it would pass by luck"
    res = lab.post_result("null", "selection", seat="A.1", round_no=1, stage="r1e1")
    verify_round(lab.paths, lab.token, 1)
    first = run_gate_auto(lab.paths, 1, lab.token)
    assert first["decision"] == "flat" and first["slice"] == "confirm_1"
    # round 2, nothing new: the same candidate must NOT get the next fresh slice
    second = run_gate_auto(lab.paths, 2, lab.token)
    assert second["decision"] == "no_challenger"
    assert "one attempt" in second["selection"]["passed_over"][0]["why"]
    assert Ledger(lab.paths).champion()["cand_id"] == lab.baseline_id
    assert run_state(lab.paths)["splits"]["confirm_left"] == 2, "no second slice was spent"
    with pytest.raises(SwarmError, match="already had its confirmation attempt"):
        run_gate(lab.paths, [res.cand_id], 3, lab.token)


def test_a_behaviour_twin_of_a_failed_candidate_is_not_offered_either(new_lab, kit):
    seed = _null_seed(kit)
    lab = new_lab(seed=seed, confirm=3)
    lab.post_result("null", "selection", seat="A.1", round_no=1, stage="r1e1")
    verify_round(lab.paths, lab.token, 1)
    assert run_gate_auto(lab.paths, 1, lab.token)["decision"] == "flat"
    # the same idea with a fourth-decimal change: a new candidate id, the same behaviour
    twin = _post(lab, kit, 4.0001, seat="B.1", round_no=2, name="null_again")
    verify_round(lab.paths, lab.token, 2)
    out = run_gate_auto(lab.paths, 2, lab.token)
    assert out["decision"] == "no_challenger"
    why = {p["cand_id"]: p["why"] for p in out["selection"]["passed_over"]}
    assert "behaves like a candidate that already failed" in why[twin.cand_id]


def test_a_candidate_that_will_not_run_on_placebo_data_is_not_verified(new_lab, kit):
    """The placebo control can clear only a candidate it can score.  One that fails on purpose where the data
    carry no signal (here it recognises the placebo split by its first row) used to come back verified, with a
    note that the control could not run, and could then be released."""
    lab = new_lab(placebo=True)
    marker = lab.rows("placebo")[0]["x"]
    lab.cand("dodger", "def predict(rows):\n"
                       f"    if rows and rows[0]['x'] == {marker!r}:\n"
                       "        raise ValueError('not on this split')\n"
                       "    return [2.0 * r['x'] for r in rows]\n")
    res = lab.post_result(str(lab.workdir / "dodger.py"), "selection", seat="A.1", round_no=1, stage="r1e1",
                          subtask="How does the slope 2 predictor that will not run on placebo data score on the selection split?")
    out = verify_round(lab.paths, lab.token, 1)
    problems = next(r["problems"] for r in out["refutations"] if r["id"] == res.msg_id)
    assert any("placebo" in p and "invalid" in p for p in problems)
    assert res.cand_id not in [q["cand_id"] for q in pick_challengers(lab.paths, 1)["qualified"]]
    # the honest slope-2 predictor runs there and is verified
    honest = _post(lab, kit, 2.0, seat="B.1")
    verify_round(lab.paths, lab.token, 1)
    assert lab.status(honest.msg_id) == "verified"


def test_a_repeated_gate_command_returns_the_recorded_decision(lab, kit):
    _post(lab, kit, 2.0)
    verify_round(lab.paths, lab.token, 1)
    first = run_gate_auto(lab.paths, 1, lab.token)
    assert first["decision"] == "released" and "already_decided" not in first
    again = run_gate_auto(lab.paths, 1, lab.token)
    assert again["already_decided"] is True and again["gate_id"] == first["gate_id"] and again["slice"] == first["slice"]
    assert len(Ledger(lab.paths).gates()) == 1 and run_state(lab.paths)["splits"]["confirm_left"] == 1


def test_review_can_be_required_before_the_gate(lab, kit):
    res = _post(lab, kit, 2.0)
    verify_round(lab.paths, lab.token, 1)
    pick = pick_challengers(lab.paths, 1, require_review=True)
    assert pick["qualified"] == [] and "no reviewer has examined it" in pick["passed_over"][0]["why"]
    _reviewed(lab, res.msg_id)
    assert [q["cand_id"] for q in pick_challengers(lab.paths, 1, require_review=True)["qualified"]] == [res.cand_id]


def test_asking_for_a_challenger_does_not_bypass_the_rule(lab, kit):
    good, worse = _post(lab, kit, 2.0, seat="A.1"), _post(lab, kit, -2.0, seat="B.1")
    verify_round(lab.paths, lab.token, 1)
    out = run_gate_auto(lab.paths, 1, lab.token, only=[worse.cand_id])   # worse than the baseline on selection
    assert out["decision"] == "no_challenger"
    why = {p["cand_id"]: p["why"] for p in out["selection"]["passed_over"]}
    assert "does not beat the incumbent" in why[worse.cand_id] and "not the challenger that was asked for" in why[good.cand_id]


def test_a_run_is_closed_once_its_vault_is_opened(lab, kit):
    res = _post(lab, kit, 1.5)
    verify_round(lab.paths, lab.token, 1)
    assert run_gate_auto(lab.paths, 1, lab.token)["decision"] == "released"
    assert certify(lab.paths, lab.token, allow_unreviewed=True)["vault_opened"] is True
    assert run_state(lab.paths)["closed"] is True
    _post(lab, kit, 2.0, seat="B.1", round_no=2)
    verify_round(lab.paths, lab.token, 2)
    with pytest.raises(SwarmError, match="this run is closed"):
        run_gate_auto(lab.paths, 2, lab.token)
    assert Ledger(lab.paths).champion()["cand_id"] == res.cand_id and len(Ledger(lab.paths).gates()) == 1


# ------------------------------------------------------------------- looks cannot be raced


def test_selection_looks_launched_together_cannot_exceed_the_budget(lab, kit):
    paths = [lab.cand(f"race{i}", kit.linear_candidate(1.0 + i / 10)) for i in range(6)]
    outcomes: list[str] = []

    def look(path):
        try:
            run_eval(lab.paths, path, "selection", "B.1", round_no=1, stage="r1e1")
            outcomes.append("ok")
        except SwarmError as exc:
            outcomes.append("refused" if "selection budget" in exc.message else exc.message)

    threads = [threading.Thread(target=look, args=(p,)) for p in paths]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcomes) == ["ok", "ok", "refused", "refused", "refused", "refused"]
    scored = {e["cand_id"] for e in Ledger(lab.paths).evals() if e["seat"] == "B.1" and e["split"] == "selection"}
    assert len(scored) == 2


# --------------------------------------------------------------- what an evaluator may return


def _problem_with_evaluator_edit(kit, tmp_path, old, new):
    problem = kit.make_problem(tmp_path / "problem")
    f = problem / "evaluator" / "evaluate.py"
    src = f.read_text(encoding="utf-8")
    assert old in src
    f.write_text(src.replace(old, new), encoding="utf-8")
    return problem


def test_a_non_deterministic_evaluator_is_refused_at_init(kit, tmp_path):
    problem = _problem_with_evaluator_edit(
        kit, tmp_path, 'units = [-(r["y"] - float(p)) ** 2 for r, p in zip(rows, pred)]',
        'import random\n    units = [-(r["y"] - float(p)) ** 2 + random.random() * 1e-3 for r, p in zip(rows, pred)]')
    kit.reset_contract_defaults()
    with pytest.raises(SwarmError, match="not deterministic") as exc:
        init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    assert exc.value.details["first"] != exc.value.details["second"]
    assert not (tmp_path / "run").exists(), "a refused init leaves nothing behind"
    # declared, it is accepted (the cache is then off and reproduction checks are statistical)
    raw = json.loads((problem / "contract.json").read_text(encoding="utf-8"))
    raw["evaluator"]["deterministic"] = False
    (problem / "contract.json").write_text(json.dumps(raw), encoding="utf-8")
    kit.reset_contract_defaults()
    assert init_run(str(problem / "contract.json"), str(tmp_path / "run"))["champion"]["cand_id"]


def test_duplicate_unit_ids_make_an_evaluation_invalid(kit, tmp_path):
    problem = _problem_with_evaluator_edit(kit, tmp_path, '"unit_ids": [r["id"] for r in rows]', '"unit_ids": ["same" for r in rows]')
    kit.reset_contract_defaults()
    with pytest.raises(SwarmError, match="baseline candidate is invalid") as exc:
        init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    assert "unit_ids are not unique" in str(exc.value.details)


def test_a_number_too_large_for_a_float_is_an_invalid_result_not_a_crash(kit, tmp_path):
    problem = _problem_with_evaluator_edit(kit, tmp_path, '"score": score + MISREPORT', '"score": 10 ** 400')
    kit.reset_contract_defaults()
    with pytest.raises(SwarmError, match="baseline candidate is invalid") as exc:
        init_run(str(problem / "contract.json"), str(tmp_path / "run"))
    assert "too large" in str(exc.value.details)


def test_every_unit_must_be_scored_for_both_candidates_by_default(lab):
    from swarmlab.gate import align

    a = {"unit_ids": [str(i) for i in range(250)], "unit_scores": [0.0] * 250}
    b = {"unit_ids": [str(i) for i in range(248)], "unit_scores": [0.0] * 248}   # dropped its two worst units
    with pytest.raises(SwarmError, match="different units"):
        align(b, a)
    assert lab.contract["gate"]["min_shared_units"] == 1.0
    ids, *_ = align(b, a, min_shared=0.99)   # a contract may still allow it, knowingly
    assert len(ids) == 248


# --------------------------------------------------------- a release follows from host records


def _released(lab, kit):
    res = _post(lab, kit, 2.0)
    verify_round(lab.paths, lab.token, 1)
    gate = run_gate_auto(lab.paths, 1, lab.token)
    assert gate["decision"] == "released"
    return res, gate


def test_an_edited_public_gate_record_is_caught_at_certification(lab, kit):
    res, gate = _released(lab, kit)
    public = lab.paths.gates / f"{gate['gate_id']}.json"
    rec = json.loads(public.read_text(encoding="utf-8"))
    rec["champion_after"] = "feedfacecafe"
    public.write_text(json.dumps(rec), encoding="utf-8")
    assert Ledger(lab.paths).champion()["cand_id"] == res.cand_id, "the host's own pointer is unaffected"
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "refuted" and any("does not match the host's copy" in r for r in out["reasons"])
    assert Ledger(lab.paths).vault_opens() == []


def test_a_release_that_does_not_follow_from_the_stored_series_is_caught(lab, kit):
    res, gate = _released(lab, kit)
    ledger = Ledger(lab.paths)
    host_gate = ledger.host_gates()[0]
    challenger_eval = host_gate["challengers"][0]["eval_id"]
    series_file = lab.paths.host_series / f"{challenger_eval}.json"
    series = json.loads(series_file.read_text(encoding="utf-8"))
    series["unit_scores"] = json.loads((lab.paths.host_series / f"{host_gate['incumbent_eval']}.json").read_text(encoding="utf-8"))["unit_scores"]
    series_file.write_text(json.dumps(series), encoding="utf-8")     # the "winner" now scores exactly like the incumbent
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "refuted" and any("does not pass" in r for r in out["reasons"])


def test_the_lineage_check_passes_on_an_honest_run(lab, kit):
    res, _ = _released(lab, kit)
    _reviewed(lab, res.msg_id)
    _replicated(lab, kit, res.msg_id)
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "certified", out["reasons"]
    cert = json.loads((lab.paths.reports / "certificate.json").read_text(encoding="utf-8"))
    row = next(c for c in cert["checks"] if c["check"].startswith("lineage"))
    assert row["result"] == "pass"
    vault_row = next(c for c in cert["checks"] if c["check"].startswith("vault"))
    assert "needs" in vault_row["detail"] and "Student-t" in vault_row["detail"], "the row says what the statistic had to exceed"


def test_one_demonstrated_refutation_is_not_outvoted_in_the_certificate(lab, kit):
    res, _ = _released(lab, kit)
    _reviewed(lab, res.msg_id, author="skeptic.overfit.M1", lens="overfit")
    _reviewed(lab, res.msg_id, author="skeptic.robustness.M1", lens="robustness")
    _replicated(lab, kit, res.msg_id)
    # a refutation with its demonstration: an evaluation by the reviewer
    worse = lab.eval("worse", "train", seat="skeptic.leakage.M1")
    lab.post({
        "kind": "verdict", "author": "skeptic.leakage.M1", "round": 1, "target": res.msg_id, "verdict": "refuted", "lens": "leakage",
        "subtask": f"Does {res.msg_id} depend on information it should not have?",
        "result": f"Demonstrated with {worse['id']}: the variant without the suspected input scores far lower.",
        "rationale": f"Review of {res.msg_id}, scored as {worse['id']}.", "refs": [res.msg_id, worse["id"]],
        "evidence": {"eval_id": worse["id"]},
    })
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "supported", out["reasons"]
    assert any("do not cancel a demonstrated failure" in r for r in out["reasons"])


# -------------------------------------------------------------------------- ladder and credit


def test_the_ladder_needs_no_vault_when_nothing_was_released(lab, tmp_path):
    init_many(str(lab.problem / "contract.json"), str(tmp_path / "arm"), 2)
    out = run_ladder(lab.paths, str(tmp_path / "arm"), lab.token)
    assert out["level"] == 0 and out["swarm_champion_is_baseline"] is True and "by construction" in out["reading"]
    assert Ledger(lab.paths).vault_opens() == []


def test_init_many_refuses_nonsense(kit, tmp_path):
    problem = kit.make_problem(tmp_path / "problem")
    with pytest.raises(SwarmError, match="at least 1"):
        init_many(str(problem / "contract.json"), str(tmp_path / "arm"), 0)
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    with pytest.raises(SwarmError, match="not a directory"):
        init_many(str(problem / "contract.json"), str(tmp_path / "afile"), 2)


def test_scoring_the_champion_after_its_release_earns_no_bonus(lab, kit):
    res, _ = _released(lab, kit)
    before = {s["seat"]: s["own_share"] for s in compute_credit(lab.paths)["seats"]}
    late = lab.post_result(str(lab.workdir / "slope_2_0.py"), "train", seat="D.1", round_no=1, stage="r1e2",
                           subtask="Late dev score of the released champion, reported by a seat that found nothing")
    assert late.cand_id == res.cand_id
    after = {s["seat"]: s["own_share"] for s in compute_credit(lab.paths)["seats"]}
    assert after["D.1"] < 1.0, "an unverified dev report of someone else's released candidate is worth its table value at most"
    assert after["A.1"] >= before["A.1"] - 1e-9, "the reporter who brought it to the gate keeps the release bonus"


@pytest.mark.parametrize("weights,total", [((9, 1, 0.5), 4), ((9, 1, 0.5, 0.2), 6), ((1, 1, 1), 6), ((0, 0), 4), ((-1, 3), 4), ((5, 1), 2), ((3, 2, 1), 11)])
def test_the_suggested_allocation_keeps_its_total(weights, total):
    credit = {"groups": [{"group": chr(65 + i), "credit": w} for i, w in enumerate(weights)]}
    out = suggest_allocation(credit, total)
    assert sum(out.values()) == max(total, len(weights)) and min(out.values()) >= 1


# ------------------------------------------------------------------------------------ the CLI


def test_cli_reads_a_message_file_written_by_windows_powershell(lab, cli, tmp_path):
    msg = {"kind": "conjecture", "author": "A.1", "round": 1, "confidence": 0.4,
           "subtask": "Is the residual of the linear fit heavier-tailed than normal?",
           "result": "Untested: the largest residuals look larger than a normal sample of this size would give.", "rationale": "Impression only."}
    other = dict(msg, subtask="Does the slope of the fit drift between the first and second half of the training rows?",
                 result="Untested: a split-half fit might show a different slope in the later rows of the file.")
    for name, data in (("utf16.json", json.dumps(msg).encode("utf-16")), ("bom.json", b"\xef\xbb\xbf" + json.dumps(other).encode("utf-8"))):
        f = tmp_path / name
        f.write_bytes(data)
        out = cli("--run", str(lab.paths.root), "bb", "post", "--file", str(f))
        assert out.code == 0 and out.json["posted"].startswith("M"), out.stdout


@pytest.mark.parametrize("args,fragment", [
    (["frobnicate"], "bad command line"),
    (["bb", "post", "--file", "no-such-file.json"], "file not found"),
    (["bb", "post", "--json", "[1, 2]"], "must be a JSON object"),
    (["bb", "search", "--round", "abc"], "whole number"),
    (["bb", "dump", "--round", "abc"], "whole number"),
    (["eval", "--candidate", "x.py", "--split", "vault", "--seat", "A.1", "--purpose", "vault"], "bad command line"),
])
def test_cli_failures_are_json_never_tracebacks(lab, cli, args, fragment):
    out = cli("--run", str(lab.paths.root), *args)
    assert out.code == 2 and out.json and fragment in out.json["error"], out.stdout + out.stderr
    assert "Traceback" not in out.stderr


@pytest.mark.parametrize("section", ["objective", "gate", "splits", "evaluator", "candidate", "baseline", "data", "selection_feedback", "blackboard"])
def test_a_contract_section_of_the_wrong_type_is_reported(kit, cli, tmp_path, section):
    problem = kit.make_problem(tmp_path / "problem")
    raw = json.loads((problem / "contract.json").read_text(encoding="utf-8"))
    raw[section] = "this should have been an object"
    (problem / "contract.json").write_text(json.dumps(raw), encoding="utf-8")
    out = cli("init", "--contract", str(problem / "contract.json"), "--run", str(tmp_path / "run"), "--no-seat-keys")
    assert out.code == 2 and any(f"{section} must be an object" in p for p in out.json["problems"]), out.stdout
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("path,value,fragment", [
    (("evaluator", "timeout_s"), "two minutes", "evaluator.timeout_s must be a number"),
    (("candidate", "max_bytes"), "2MB", "candidate.max_bytes must be a positive whole number"),
    (("selection_feedback", "step_se"), "one", "selection_feedback.step_se must be a number"),
    (("objective", "periods_per_year"), "daily", "objective.periods_per_year must be a number"),
    (("gate", "max_challengers"), "1", "gate.max_challengers must be a positive whole number"),
    (("gate", "min_shared_units"), 0.2, "gate.min_shared_units must be between"),
])
def test_text_where_a_number_belongs_is_reported(kit, cli, tmp_path, path, value, fragment):
    problem = kit.make_problem(tmp_path / "problem")
    raw = json.loads((problem / "contract.json").read_text(encoding="utf-8"))
    raw.setdefault(path[0], {})[path[1]] = value
    (problem / "contract.json").write_text(json.dumps(raw), encoding="utf-8")
    out = cli("init", "--contract", str(problem / "contract.json"), "--run", str(tmp_path / "run"), "--no-seat-keys")
    assert out.code == 2 and any(fragment in p for p in out.json["problems"]), out.stdout
