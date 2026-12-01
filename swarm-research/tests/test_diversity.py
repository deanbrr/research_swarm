"""How alike the candidates are that the seats put forward (``swarmlab/diversity.py``, ``swarm diversity``).

The fixture problem is y = 2x + noise with a baseline that predicts 0, scored per unit as -(y - prediction)^2.
Two kinds of test.  Real evaluations through the kit's runner pin what is compared: which candidate stands for a
seat, which evaluations count, which round.  Ledger records with per-unit scores built for the purpose pin the
arithmetic: there the residual left after the incumbent is regressed out is known exactly, so every number the
command prints has an answer worked out beforehand.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from swarmlab import diversity
from swarmlab.report import build_report
from swarmlab.run import save_round_state
from swarmlab.util import SwarmError

# the planted slope, used on half of the units only: two repairs of the baseline that touch disjoint units
POS = 'def predict(rows):\n    return [2.0 * r["x"] if r["x"] > 0 else 0.0 for r in rows]\n'
NEG = 'def predict(rows):\n    return [2.0 * r["x"] if r["x"] < 0 else 0.0 for r in rows]\n'
# two small departures from the planted truth, again on disjoint units
BUMP_POS = 'def predict(rows):\n    return [2.0 * r["x"] + (0.5 if r["x"] > 0 else 0.0) for r in rows]\n'
BUMP_NEG = 'def predict(rows):\n    return [2.0 * r["x"] + (0.5 if r["x"] < 0 else 0.0) for r in rows]\n'


def dev(lab, name, seat, stage="r1e1", round_no=1, source=None):
    """A real evaluation on the dev split."""
    ref = lab.cand(name, source) if source is not None else name
    return lab.eval(ref, "train", seat, round_no=round_no, stage=stage)


def finalist(lab, name, seat, stage="r1e1", round_no=1, source=None):
    """A real evaluation on the selection split: the seat brings this candidate forward."""
    ref = lab.cand(name, source) if source is not None else name
    return lab.eval(ref, "selection", seat, round_no=round_no, stage=stage)


def incumbent_series(lab) -> tuple[list[str], np.ndarray]:
    e = lab.ledger.find(lab.baseline_id, "train")[0]
    s = lab.ledger.series(e["id"])
    return [str(u) for u in s["unit_ids"]], np.array(s["unit_scores"], dtype=float)


def directions(lab, k: int) -> np.ndarray:
    """k orthonormal per-unit patterns, each orthogonal to a constant and to the incumbent's scores.

    A candidate whose scores are the incumbent's plus such a pattern leaves exactly that pattern when the incumbent
    is regressed out, so how alike two such candidates are is the cosine between their patterns.
    """
    _ids, b = incumbent_series(lab)
    rng = np.random.default_rng(11)
    m = np.column_stack([np.ones_like(b), b, rng.normal(size=(len(b), k))])
    q, _ = np.linalg.qr(m)
    return q[:, 2:2 + k].T


def record(lab, seat, cand, scores=None, *, stage="r1e1", round_no=1, split="train", role="dev", unit_ids=None,
           score=None, healthy=True, valid=True):
    """Append a ledger record directly (no evaluator): a dev evaluation with these per-unit scores, or a bare one."""
    ids, _b = incumbent_series(lab)
    ids = list(unit_ids) if unit_ids is not None else ids
    public = {"round": round_no, "stage": stage, "seat": seat, "purpose": "explore", "split": split, "split_role": role,
              "cand_id": cand, "valid": valid, "error": None, "n_units": len(ids), "health": {"ok": healthy, "violations": []}}
    if score is None and scores is not None:
        score = float(np.mean(scores))
    if score is not None:
        public["public_score"] = score
    series = None if scores is None else {"unit_ids": ids, "unit_scores": [float(v) for v in scores]}
    return lab.ledger.record(public, {"score": score}, series, series_is_public=(role == "dev"))


# ------------------------------------------------------------------ pure functions


def test_lines_join_seats_through_chains_of_alike_pairs():
    seats = ["A.1", "A.2", "B.1", "B.2"]
    pairs = [("A.1", "A.2", 0.90), ("A.2", "B.1", 0.85), ("A.1", "B.1", 0.50), ("B.1", "B.2", 0.10), ("A.1", "B.2", None)]
    assert diversity.lines_of(seats, pairs) == [["A.1", "A.2", "B.1"], ["B.2"]]
    # the threshold is the convention: raise it and the chain breaks at its weakest link
    assert diversity.lines_of(seats, pairs, threshold=0.88) == [["A.1", "A.2"], ["B.1"], ["B.2"]]
    # a pair that could not be compared joins nobody
    assert diversity.lines_of(["A.1", "B.2"], [("A.1", "B.2", None)]) == [["A.1"], ["B.2"]]


def test_correlation_aligns_units_and_refuses_what_it_cannot_measure():
    ids = [f"u{i:02d}" for i in range(40)]
    rng = np.random.default_rng(3)
    a = rng.normal(size=40)
    same, n = diversity.correlation(ids, a, ids, a.copy())
    assert n == 40 and same == pytest.approx(1.0)
    # the second series lists its units in another order: alignment is by unit id, not by position
    order = list(rng.permutation(40))
    shuffled, _ = diversity.correlation(ids, a, [ids[i] for i in order], a[order])
    assert shuffled == pytest.approx(1.0)
    opposite, _ = diversity.correlation(ids, a, ids, -a)
    assert opposite == pytest.approx(-1.0)
    assert diversity.correlation(ids, a, ids, np.zeros(40)) == (None, 40)              # a constant has no correlation
    assert diversity.correlation(ids[:10], a[:10], ids[:10], a[:10]) == (None, 10)     # too few units
    assert diversity.correlation(ids, a, ["other"] * 40, a)[0] is None                 # no unit in common


def test_the_incumbent_is_regressed_out_not_subtracted():
    rng = np.random.default_rng(5)
    ids = [f"u{i:03d}" for i in range(200)]
    b = rng.normal(size=200) * 5.0                      # a weak incumbent: its own pattern is large
    ref = dict(zip(ids, b))
    x, y = rng.normal(size=200), rng.normal(size=200)   # two unrelated candidates, unrelated to the incumbent too
    sx, _, rx = diversity.residual(dict(zip(ids, x)), ref)
    sy, _, ry = diversity.residual(dict(zip(ids, y)), ref)
    assert (sx, sy) == ("ok", "ok")
    regressed, _ = diversity.correlation(ids, rx, ids, ry)
    subtracted = float(np.corrcoef(x - b, y - b)[0, 1])
    assert abs(regressed) < 0.2          # unrelated candidates measure as unrelated
    assert subtracted > 0.9              # plain differences against a weak incumbent would have called them one line
    # a strong incumbent: candidates are the incumbent plus a small change, and what is left is that change
    d = rng.normal(size=200) * 0.1
    d = d - d.mean() - (np.dot(d - d.mean(), b - b.mean()) / np.dot(b - b.mean(), b - b.mean())) * (b - b.mean())
    state, _, r = diversity.residual(dict(zip(ids, b + d)), ref)
    assert state == "ok" and np.allclose(r, d, atol=1e-9)


def test_what_cannot_be_compared_is_named():
    ids = [f"u{i:02d}" for i in range(30)]
    rng = np.random.default_rng(9)
    b = rng.normal(size=30)
    ref = dict(zip(ids, b))
    assert diversity.residual(dict(ref), ref)[0] == "follows"                                   # the incumbent itself
    assert diversity.residual(dict(zip(ids, 0.5 * b + 3.0)), ref)[0] == "follows"               # a rescaled copy of it
    assert diversity.residual(dict(zip(ids, np.full(30, 1.25))), ref)[0] == "constant"          # no variation at all
    assert diversity.residual(dict(zip(ids[:12], b[:12] + rng.normal(size=12))), ref)[0] == "few units"
    assert diversity.residual(dict(zip(["z%d" % i for i in range(30)], b)), ref)[0] == "few units"   # no unit shared
    state, keys, r = diversity.residual(dict(zip(ids, b + rng.normal(size=30))), None)          # no reference at all
    assert state == "ok" and len(keys) == 30 and abs(float(r.mean())) < 1e-12


# ----------------------------------------------------------- what stands for a seat


def test_the_same_idea_from_two_seats_is_one_line(lab):
    a = dev(lab, "good", "A.1")
    b = dev(lab, "good_twin", "B.1")
    out = diversity.measure(lab.paths, 1)
    v = out["first_drafts"]
    assert out["available"] and out["incumbent"] == lab.baseline_id and out["incumbent_is_baseline"]
    assert [s["cand_id"] for s in v["seats"]] == [a["cand_id"], b["cand_id"]]
    assert {s["put_forward_as"] for s in v["seats"]} == {"best on dev"}
    assert v["alike"]["min"] > 0.999 and v["distinct_lines"] == 1 and v["lines"] == [["A.1", "B.1"]] and v["one_idea"]
    assert "variants of one thing" in v["reading"]
    assert out["end_of_round"] is None and "one stage" in out["note"]   # a single stage: the first drafts are the end
    assert out["brief"]["first_drafts_lines"] == 1 and out["brief"]["end_lines"] == 1 and out["brief"]["first_drafts_one_idea"]


def test_repairs_on_different_units_are_two_lines(lab):
    dev(lab, "pos", "A.1", source=POS)
    dev(lab, "neg", "B.1", source=NEG)
    v = diversity.measure(lab.paths, 1)["first_drafts"]
    assert v["seats_compared"] == 2 and v["alike"]["max"] < 0.5
    assert v["distinct_lines"] == 2 and v["lines"] == [["A.1"], ["B.1"]] and not v["one_idea"]
    assert v["closest_lines_alike"] == v["alike"]["max"]
    # independent arithmetic: regress the baseline's unit scores out of each candidate's with numpy alone
    rows = lab.rows("train")
    base = np.array(lab.units("train", 0.0))
    pos = np.array([-(r["y"] - (2.0 * r["x"] if r["x"] > 0 else 0.0)) ** 2 for r in rows])
    neg = np.array([-(r["y"] - (2.0 * r["x"] if r["x"] < 0 else 0.0)) ** 2 for r in rows])
    design = np.column_stack([np.ones_like(base), base])
    left = [c - design @ np.linalg.lstsq(design, c, rcond=None)[0] for c in (pos, neg)]
    assert v["alike"]["max"] == pytest.approx(float(np.corrcoef(left[0], left[1])[0, 1]), abs=1e-5)


def test_a_seat_is_represented_by_the_finalist_it_brought_forward(lab):
    seen = []
    real = diversity._series_map
    try:
        diversity._series_map = lambda ledger, eval_id: (seen.append(eval_id), real(ledger, eval_id))[1]
        dev(lab, "good", "A.1")                              # its best score on dev by far ...
        pos = dev(lab, "pos", "A.1", source=POS)
        finalist(lab, "pos", "A.1", source=POS)              # ... but this is what it took to the selection split
        neg = dev(lab, "neg", "B.1", source=NEG)             # this seat brought nothing forward
        v = diversity.measure(lab.paths, 1)["first_drafts"]
    finally:
        diversity._series_map = real
    by = {s["seat"]: s for s in v["seats"]}
    assert by["A.1"]["cand_id"] == pos["cand_id"] and by["A.1"]["put_forward_as"] == "finalist"
    assert by["A.1"]["eval_id"] == pos["id"]                 # the numbers come from its DEV evaluation
    assert by["B.1"]["cand_id"] == neg["cand_id"] and by["B.1"]["put_forward_as"] == "best on dev"
    assert v["distinct_lines"] == 2
    # nothing of the selection split is read: every series that was opened belongs to a dev evaluation
    assert seen and all(lab.ledger.get(i)["split"] == "train" for i in set(seen))


def test_a_control_brought_to_selection_and_copies_of_the_incumbent_do_not_stand_for_a_seat(lab):
    good = dev(lab, "good", "A.1")
    dev(lab, "worse", "A.1")
    finalist(lab, "worse", "A.1")       # scores below the incumbent on dev: a control, not what the seat stands on
    dev(lab, "tie", "A.1")              # behaves exactly like the baseline: not a draft
    dev(lab, "unhealthy", "B.1")        # the planted truth with a model the health gate rejects ...
    twin = dev(lab, "good_twin", "B.1")  # ... and the same behaviour, healthy: this one stands for the seat
    dev(lab, "tie", "C.1")              # this seat produced nothing but a copy of the incumbent
    dev(lab, "good", "skeptic.overfit.M000001")          # reviewers and the replicator are not seats,
    dev(lab, "good", "replicator")                       # whatever stage id their evaluations carry
    v = diversity.measure(lab.paths, 1)["first_drafts"]
    by = {s["seat"]: s for s in v["seats"]}
    assert sorted(by) == ["A.1", "B.1"]
    assert by["A.1"]["cand_id"] == good["cand_id"] and by["A.1"]["put_forward_as"] == "best on dev"
    assert by["B.1"]["cand_id"] == twin["cand_id"]
    assert v["follows_incumbent"] == ["C.1"] and "C.1 put forward nothing that differs from the incumbent" in v["reading"]


def test_first_drafts_and_the_end_of_the_round_are_separate_views(lab):
    dev(lab, "pos", "A.1", "r1e1", source=POS)
    dev(lab, "neg", "B.1", "r1e1", source=NEG)
    dev(lab, "neg", "C.1", "r1e1", source=NEG)     # this seat stopped after its first stage
    dev(lab, "good", "A.1", "r1e2")                # after the exchange A.1 and B.1 hold the planted truth
    dev(lab, "good_twin", "B.1", "r1e2")
    out = diversity.measure(lab.paths, 1)
    first, end = out["first_drafts"], out["end_of_round"]
    assert first["scope"].endswith("r1e1") and first["lines"] == [["B.1", "C.1"], ["A.1"]]
    # the end of the round is everything a seat did in it: C.1 is still there, on what it had
    assert end["lines"] == [["A.1", "B.1"], ["C.1"]] and [s["stage"] for s in end["seats"]] == ["r1e2", "r1e2", "r1e1"]
    assert out["note"] is None
    assert "first drafts: 3 seats" in out["summary"] and "end of round: 3 seats" in out["summary"]
    b = out["brief"]
    assert (b["first_drafts_seats"], b["first_drafts_lines"], b["end_seats"], b["end_lines"]) == (3, 2, 3, 2)
    assert b["measured"] is True and not b["first_drafts_one_idea"] and not b["end_one_idea"]


def test_the_round_comes_from_the_stage_id_and_an_open_round_is_measured_only_when_named(lab):
    dev(lab, "good", "A.1", "r1e1", round_no=1)
    dev(lab, "good_twin", "B.1", "r1e1", round_no=1)
    dev(lab, "pos", "A.1", "r2e1", round_no=1, source=POS)    # the stage id says round 2; a mistyped --round does not move it
    dev(lab, "neg", "B.1", "r2e1", round_no=2, source=NEG)
    with pytest.raises(SwarmError, match="name the round"):
        diversity.measure(lab.paths)                           # no round is closed yet
    save_round_state(lab.paths, 1, {"decision": "no_challenger", "champion_after": lab.baseline_id})
    assert diversity.measure(lab.paths)["round"] == 1          # round 2 is being explored: it is not the default
    assert diversity.measure(lab.paths, 2)["first_drafts"]["distinct_lines"] == 2
    assert diversity.measure(lab.paths, 1)["first_drafts"]["distinct_lines"] == 1
    nothing = diversity.measure(lab.paths, 3)
    assert nothing["available"] is False and "round 3" in nothing["why"] and "not measured" in nothing["summary"]
    assert nothing["brief"] == {"summary": nothing["summary"], "measured": False, "first_drafts_seats": 0, "first_drafts_lines": 0,
                                "first_drafts_alike": -2.0, "first_drafts_one_idea": False, "end_seats": 0, "end_lines": 0,
                                "end_alike": -2.0, "end_one_idea": False}


def test_candidates_are_compared_against_the_incumbent_of_that_round(lab):
    good = dev(lab, "good", "A.1", "r1e1")
    dev(lab, "bump_pos", "A.1", "r2e1", round_no=2, source=BUMP_POS)
    dev(lab, "bump_neg", "B.1", "r2e1", round_no=2, source=BUMP_NEG)
    before = diversity.measure(lab.paths, 2)
    assert before["incumbent"] == lab.baseline_id
    # the gate of round 1 releases the planted truth: from round 2 on it is THAT which is taken out of every candidate
    lab.ledger.set_champion(good["cand_id"], 1, "G001")
    after = diversity.measure(lab.paths, 2)
    assert after["incumbent"] == good["cand_id"] and after["incumbent_is_baseline"] is False
    # against the baseline the two share the planted truth; with the truth taken out only their disjoint bumps are left
    assert after["first_drafts"]["alike"]["max"] < before["first_drafts"]["alike"]["max"] - 0.2
    assert after["first_drafts"]["alike"]["max"] < 0.2 and after["first_drafts"]["distinct_lines"] == 2
    # round 1 itself was explored against the baseline, whatever was released at its end
    assert diversity.measure(lab.paths, 1)["incumbent"] == lab.baseline_id


# ------------------------------------------------------------- the arithmetic, exactly


def test_known_patterns_give_the_lines_and_numbers_worked_out_beforehand(lab):
    ids, b = incumbent_series(lab)
    u = directions(lab, 4)
    c85 = 0.85
    s85 = math.sqrt(1.0 - c85 ** 2)
    a1 = u[0]
    a2 = c85 * u[0] + s85 * u[1]                       # 0.85 alike with A.1
    b1 = (2 * c85 ** 2 - 1) * u[0] + 2 * c85 * s85 * u[1]   # 0.85 alike with A.2, and only 0.445 alike with A.1
    c1 = u[2]                                          # unrelated to all three
    # C.1 lists its units in another order: alignment has to be by unit id
    order = np.random.default_rng(2).permutation(len(ids))
    record(lab, "A.1", "cand-a1", b + a1)
    record(lab, "A.2", "cand-a2", b + a2)
    record(lab, "B.1", "cand-b1", b + b1)
    record(lab, "C.1", "cand-c1", (b + c1)[order], unit_ids=[ids[i] for i in order])
    v = diversity.measure(lab.paths, 1, all_pairs=True)["first_drafts"]
    alike = {(p["a"], p["b"]): p["alike"] for p in v["pairs"]}
    assert alike[("A.1", "A.2")] == pytest.approx(0.85, abs=1e-6)
    assert alike[("A.2", "B.1")] == pytest.approx(0.85, abs=1e-6)
    assert alike[("A.1", "B.1")] == pytest.approx(2 * 0.85 ** 2 - 1, abs=1e-6)
    assert all(abs(alike[(s, "C.1")]) < 1e-6 for s in ("A.1", "A.2", "B.1"))
    # single linkage joins the chain A.1 - A.2 - B.1, and the line says how far apart its ends are
    assert v["lines"] == [["A.1", "A.2", "B.1"], ["C.1"]] and v["distinct_lines"] == 2
    assert v["lines_detail"][0]["least_alike_inside"] == pytest.approx(0.445, abs=1e-6)
    assert v["lines_detail"][1]["least_alike_inside"] is None
    assert v["closest_lines_alike"] == pytest.approx(0.0, abs=1e-6)
    assert v["within_groups_mean"] == pytest.approx(0.85, abs=1e-6)                       # A.1 with A.2
    assert v["between_groups_mean"] == pytest.approx((0.85 + 0.445 + 0.0 * 3) / 5, abs=1e-6)
    assert v["alike"]["min"] == pytest.approx(0.0, abs=1e-6) and v["alike"]["max"] == pytest.approx(0.85, abs=1e-6)
    assert "A.1 A.2 B.1 (its least alike pair 0.45)" in v["reading"] and "The closest two lines are" in v["reading"]


def test_a_chain_is_not_called_one_idea(lab):
    _ids, b = incumbent_series(lab)
    u = directions(lab, 2)
    c, s = 0.85, math.sqrt(1.0 - 0.85 ** 2)
    record(lab, "A.1", "cand-a1", b + u[0])
    record(lab, "B.1", "cand-b1", b + c * u[0] + s * u[1])
    record(lab, "C.1", "cand-c1", b + (2 * c * c - 1) * u[0] + 2 * c * s * u[1])
    out = diversity.measure(lab.paths, 1)
    v = out["first_drafts"]
    assert v["distinct_lines"] == 1 and v["one_idea"] is False            # its ends are 0.445 alike, below 0.5
    assert "joined as a chain" in v["reading"] and "not one idea" in v["reading"]
    assert "variants of one thing" not in v["reading"]
    assert out["brief"]["first_drafts_lines"] == 1 and out["brief"]["first_drafts_one_idea"] is False
    assert "a chain and not one idea" in out["summary"]
    # three seats that really are one thing: every pair above the loose bound
    for seat, mix in (("A.1", 0.0), ("B.1", 0.3), ("C.1", -0.3)):
        record(lab, seat, f"cand2-{seat}", b + u[0] + mix * u[1], stage="r2e1", round_no=2)
    again = diversity.measure(lab.paths, 2)["first_drafts"]
    assert again["distinct_lines"] == 1 and again["one_idea"] is True and "variants of one thing" in again["reading"]


def test_a_seat_that_cannot_be_compared_is_not_counted_as_a_line(lab):
    ids, b = incumbent_series(lab)
    u = directions(lab, 2)
    record(lab, "A.1", "cand-a1", b + u[0])
    record(lab, "B.1", "cand-b1", b + u[0] + 0.2 * u[1])
    record(lab, "C.1", "cand-c1", None, score=-1.0)                                  # scored, but no per-unit scores
    record(lab, "D.1", "cand-d1", (b + u[1])[:12], unit_ids=ids[:12])                # only 12 units
    v = diversity.measure(lab.paths, 1)["first_drafts"]
    assert [s["seat"] for s in v["seats"]] == ["A.1", "B.1"] and v["distinct_lines"] == 1
    why = {x["seat"]: x["why"] for x in v["not_comparable"]}
    assert why == {"C.1": "no per-unit scores on the dev split", "D.1": "fewer than 20 units shared with the incumbent"}
    assert "C.1 could not be compared (no per-unit scores on the dev split)" in v["reading"]


def test_without_per_unit_scores_the_round_is_not_measured(lab):
    record(lab, "A.1", "cand-a1", None, score=-1.0)
    record(lab, "B.1", "cand-b1", None, score=-2.0)
    out = diversity.measure(lab.paths, 1)
    assert out["available"] is False and "returns no per-unit scores" in out["why"]
    assert out["brief"]["measured"] is False and out["brief"]["first_drafts_lines"] == 0 and out["brief"]["first_drafts_seats"] == 0
    assert "differs from the incumbent" not in json.dumps(out)      # it must not say the seats produced nothing new


def test_too_few_units_to_compare_is_not_measured(new_lab):
    lab = new_lab(n=12)
    dev(lab, "good", "A.1")
    dev(lab, "pos", "B.1", source=POS)
    out = diversity.measure(lab.paths, 1)
    assert out["available"] is False and "fewer than 20 units" in out["why"]
    assert out["brief"]["measured"] is False and out["brief"]["first_drafts_lines"] == 0


def test_one_comparable_seat_is_not_a_measurement(lab):
    dev(lab, "good", "A.1")
    dev(lab, "tie", "B.1")
    out = diversity.measure(lab.paths, 1)
    assert out["available"] is False and "fewer than two seats" in out["why"] and "B.1" in out["why"]
    assert out["first_drafts"]["seats_compared"] == 1 and out["first_drafts"]["alike"] is None
    assert out["brief"]["first_drafts_lines"] == 0 and out["brief"]["first_drafts_alike"] == -2.0


def test_measuring_writes_nothing(lab):
    dev(lab, "good", "A.1")
    dev(lab, "pos", "B.1", source=POS)
    before = {p: p.stat().st_mtime_ns for p in lab.paths.root.rglob("*")}
    diversity.measure(lab.paths, 1, all_pairs=True)
    diversity.exploration_over(lab.paths, 1)
    after = {p: p.stat().st_mtime_ns for p in lab.paths.root.rglob("*")}
    assert before == after


def test_a_bad_threshold_or_round_is_refused(lab):
    dev(lab, "good", "A.1")
    for bad in (0, -0.2, 1.5, "high"):
        with pytest.raises(SwarmError):
            diversity.measure(lab.paths, 1, threshold=bad)
    with pytest.raises(SwarmError):
        diversity.measure(lab.paths, 0)


# ----------------------------------------------------------------------------- CLI


def test_the_command_is_the_hosts(lab, cli):
    dev(lab, "pos", "A.1", source=POS)
    dev(lab, "neg", "B.1", source=NEG)
    refused = cli("--run", lab.paths.root, "diversity", "--round", "1")
    assert refused.code == 2 and "error" in refused.json
    plain = cli("--run", lab.paths.root, "diversity", "--round", "1", "--token", lab.token)
    assert plain.code == 0 and plain.json["first_drafts"]["distinct_lines"] == 2
    assert "pairs" not in plain.json["first_drafts"] and "saved_to" not in plain.json
    pairs = cli("--run", lab.paths.root, "diversity", "--round", "1", "--pairs", "--token", lab.token)
    assert pairs.json["first_drafts"]["pairs"] == [{"a": "A.1", "b": "B.1", "alike": pairs.json["first_drafts"]["alike"]["max"]}]
    bad = cli("--run", lab.paths.root, "diversity", "--round", "1", "--threshold", "1.5", "--token", lab.token)
    assert bad.code == 2 and "threshold" in bad.json["error"]


def test_save_keeps_one_file_and_only_when_nobody_is_drafting(lab, cli):
    dev(lab, "pos", "A.1", source=POS)
    dev(lab, "neg", "B.1", source=NEG)
    target = lab.paths.context / "diversity-r1.json"
    run = ("--run", lab.paths.root, "diversity")
    no_round = cli(*run, "--save", "--token", lab.token)
    assert no_round.code == 2 and "--round" in no_round.json["error"]
    # the round is open (no `wing close`, no snapshot): measured for the host, not written where seats read
    open_round = cli(*run, "--round", "1", "--save", "--token", lab.token)
    assert open_round.code == 0 and open_round.json["saved_to"] is None and "not been closed" in open_round.json["not_saved"]
    assert open_round.json["brief"]["measured"] is True and not target.exists()
    # the lead closes the round for wings, as the loop does before it verifies
    assert cli(*run[:2], "wing", "close", "--round", "1", "--token", lab.token).code == 0
    saved = cli(*run, "--round", "1", "--save", "--token", lab.token)
    assert saved.code == 0 and saved.json["saved_to"] == target.as_posix()
    first_bytes = target.read_bytes()
    on_disk = json.loads(first_bytes)
    assert on_disk["round"] == 1 and on_disk["summary"] == saved.json["summary"] and "ts" not in on_disk
    # saving the same measurement again leaves the file as it is, byte for byte
    again = cli(*run, "--round", "1", "--save", "--token", lab.token)
    assert again.code == 0 and again.json["saved_to"] == target.as_posix() and target.read_bytes() == first_bytes
    # a different measurement of the same round does not replace it unless asked to
    other = cli(*run, "--round", "1", "--save", "--threshold", "0.3", "--token", lab.token)
    assert other.code == 0 and other.json["saved_to"] is None and "already holds" in other.json["not_saved"]
    assert target.read_bytes() == first_bytes
    forced = cli(*run, "--round", "1", "--save", "--replace", "--threshold", "0.3", "--token", lab.token)
    assert forced.json["saved_to"] == target.as_posix() and json.loads(target.read_bytes())["same_line_at"] == 0.3


def test_save_waits_for_a_wing_that_has_not_finished(lab, cli):
    dev(lab, "pos", "A.1", source=POS)
    dev(lab, "neg", "B.1", source=NEG)
    wings = lab.paths.state / "wings"
    wings.mkdir(parents=True, exist_ok=True)
    (wings / "r001.w2.json").write_text(json.dumps({"round": 1, "wing": "2", "status": "running", "groups": ["A2"]}), encoding="utf-8")
    (wings / "r001.closed.json").write_text(json.dumps({"round": 1, "unfinished": ["2"], "done": []}), encoding="utf-8")
    out = cli("--run", lab.paths.root, "diversity", "--round", "1", "--save", "--token", lab.token)
    assert out.code == 0 and out.json["saved_to"] is None and "wing session(s) 2" in out.json["not_saved"]
    assert not (lab.paths.context / "diversity-r1.json").exists()
    (wings / "r001.w2.json").write_text(json.dumps({"round": 1, "wing": "2", "status": "done", "groups": ["A2"]}), encoding="utf-8")
    done = cli("--run", lab.paths.root, "diversity", "--round", "1", "--save", "--token", lab.token)
    assert done.json["saved_to"] and (lab.paths.context / "diversity-r1.json").exists()


# -------------------------------------------------------------------------- report


def test_the_report_shows_only_rounds_in_which_nobody_is_drafting(lab):
    dev(lab, "pos", "A.1", source=POS)
    dev(lab, "neg", "B.1", source=NEG)
    assert "How different the lines were" not in build_report(lab.paths)   # round 1 is still open
    save_round_state(lab.paths, 1, {"decision": "no_challenger", "champion_after": lab.baseline_id})
    dev(lab, "good", "A.1", "r2e1", round_no=2)                             # round 2 is being explored
    dev(lab, "good_twin", "B.1", "r2e1", round_no=2)
    text = build_report(lab.paths)
    assert "## How different the lines were" in text
    rows = [line for line in text.splitlines() if line.startswith("| ") and "A.1" in line and "B.1" in line]
    assert len(rows) == 1 and rows[0].startswith("| 1 | 2 |") and "2: A.1; B.1" in rows[0]
    assert "Round 1, first drafts: 2 seats" in text and "Round 2" not in text
    # a closed round on which a wing is still working is left out as well
    wings = lab.paths.state / "wings"
    wings.mkdir(parents=True, exist_ok=True)
    (wings / "r001.w2.json").write_text(json.dumps({"round": 1, "wing": "2", "status": "running"}), encoding="utf-8")
    assert "How different the lines were" not in build_report(lab.paths)
