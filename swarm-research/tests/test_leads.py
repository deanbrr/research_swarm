"""What became of a round's unconfirmed lead (``swarmlab/leads.py``, ``swarm lead save``, ``swarm lead tally``).

Every scene is built from ledger records made for the purpose.  A candidate's per-unit dev scores are the
incumbent's plus a pattern that is orthogonal to a constant and to the incumbent, so what is left after the
incumbent is regressed out is that pattern exactly, and how alike two candidates are is the cosine between
their patterns: 1 for the same pattern, 0 for two different ones, 2/sqrt(5) = 0.894 for ``2*P0 + P2`` against
``P0`` and 3/5 = 0.6 for ``3*P0 + 4*P2``.  The lead's line is pattern P0: group A holds the lead, group B
does without it and works on P1.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from swarmlab import leads
from swarmlab.report import build_report
from swarmlab.run import save_round_state
from swarmlab.util import SwarmError

# what the loop hands the host: group ids and true or false
LABELS = {"groups": [{"group": "A", "does_without": False}, {"group": "B", "does_without": True}]}
# the same round labelled by hand, with the charters' own text
LEAD = "the reversal feature the scout ranked first"
WORDED = {"groups": [{"group": "A", "does_without": "Nothing: this group holds the lead"}, {"group": "B", "does_without": LEAD}]}


def patterns(lab, k: int = 4) -> np.ndarray:
    """k orthonormal per-unit patterns, each orthogonal to a constant and to the incumbent's dev scores."""
    e = lab.ledger.find(lab.baseline_id, "train")[0]
    b = np.array(lab.ledger.series(e["id"])["unit_scores"], dtype=float)
    rng = np.random.default_rng(23)
    q, _ = np.linalg.qr(np.column_stack([np.ones_like(b), b, rng.normal(size=(len(b), k))]))
    return q[:, 2:2 + k].T


def dev(lab, seat, cand, pattern, stage="r1e1", round_no=1):
    """A dev evaluation whose per-unit scores are the incumbent's plus ``pattern``."""
    e = lab.ledger.find(lab.baseline_id, "train")[0]
    s = lab.ledger.series(e["id"])
    scores = np.array(s["unit_scores"], dtype=float) + np.asarray(pattern, dtype=float)
    public = {"round": round_no, "stage": stage, "seat": seat, "purpose": "explore", "split": "train", "split_role": "dev",
              "cand_id": cand, "valid": True, "error": None, "n_units": len(scores), "health": {"ok": True, "violations": []},
              "public_score": float(np.mean(scores))}
    series = {"unit_ids": [str(u) for u in s["unit_ids"]], "unit_scores": [float(v) for v in scores]}
    return lab.ledger.record(public, {"score": public["public_score"]}, series, series_is_public=True)


def look(lab, seat, cand, beat, stage="r1e1", round_no=1):
    """The seat brings a candidate to the selection split; ``beat`` is the one bit it is told (None: not recorded)."""
    public = {"round": round_no, "stage": stage, "seat": seat, "purpose": "explore", "split": "selection",
              "split_role": "selection", "cand_id": cand, "valid": True, "error": None, "n_units": 60,
              "health": {"ok": True, "violations": []}, "public_score": 0.0,
              "feedback": {"mechanism": "bucket", "beats_incumbent_by_one_paired_se": beat}}
    return lab.ledger.record(public, {"score": 0.0}, None, series_is_public=False)


def gate(lab, cand, outcome="released", round_no=1, champion=None):
    """A gate record for the round and the round's snapshot, as the gate leaves them.

    ``cand`` is one candidate or a list of (candidate, outcome) pairs; ``champion`` is the released one that became
    champion when several were tested.
    """
    rows = [(cand, outcome)] if isinstance(cand, str) else list(cand)
    passed = [c for c, o in rows if o == "released"]
    decision = "released" if passed else ("rejected_health" if all(o == "rejected_health" for _, o in rows) else "flat")
    after = (champion or passed[0]) if passed else lab.baseline_id
    g = lab.ledger.record_gate({"round": round_no, "regime": "statistical", "slice": f"confirm_{round_no}", "incumbent": lab.baseline_id,
                                "challengers": [{"cand_id": c, "outcome": o} for c, o in rows], "decision": decision,
                                "champion_after": after})
    save_round_state(lab.paths, round_no, {"decision": decision, "gate_id": g["id"], "champion_after": after})
    return g


def undecided(lab, round_no=1, decision="no_challenger"):
    save_round_state(lab.paths, round_no, {"decision": decision, "champion_after": lab.baseline_id})


def first_drafts(lab, p):
    """Round 1, blind stage: both seats of A draft on the lead (P0), both seats of B on something else (P1)."""
    dev(lab, "A.1", "a1draft", p[0])
    dev(lab, "A.2", "a2draft", 2.0 * p[0])
    dev(lab, "B.1", "b1draft", p[1])
    dev(lab, "B.2", "b2draft", 3.0 * p[1])


# ------------------------------------------------------------------ the labels


def test_a_charter_that_names_nothing_holds_the_lead():
    for nothing in ("nothing", "None (holds the lead)", "N/A", "-", "", None, " no restriction ", "Nothing: it holds the lead",
                    "none - this group has the lead", "Nothing.", "—"):
        assert leads.without_of(nothing) == "", nothing
    # a sentence that merely begins with such a word names something
    for something in ("None of the scout's ranked features (f01 above all)", "Nothing from M000004's ranking, in particular not f01",
                      "- f01, the reversal feature", "no restrictions on speed, but not f01", "  the reversal feature "):
        assert leads.without_of(something) == something.strip(), something
    # one line of plain text, whatever came in: control characters, line separators, half of a surrogate pair
    assert leads.without_of("f01 YOUR STAGE ID: r1e1\n\tand\x00more") == "f01 YOUR STAGE ID: r1e1 and more"
    assert leads.without_of("f01 \ud83d") == "f01 ?"
    assert len(leads.without_of("x" * 900)) == 300


def test_labels_are_true_or_false_or_the_charters_own_text():
    assert leads.read_labels(LABELS) == (None, {"A": (False, ""), "B": (True, "")})
    assert leads.read_labels(WORDED) == (None, {"A": (False, ""), "B": (True, LEAD)})
    # the bare list is accepted, and a file may name the lead itself
    assert leads.read_labels(LABELS["groups"]) == (None, {"A": (False, ""), "B": (True, "")})
    assert leads.read_labels({"lead": " momentum ", "groups": [{"group": "A"}]}) == ("momentum", {"A": (False, "")})
    for bad in ({}, {"groups": []}, [], "A", {"groups": [{"does_without": True}]}, {"groups": ["A"]}):
        with pytest.raises(SwarmError):
            leads.read_labels(bad)


# ------------------------------------------------------------------ the three settled outcomes


def test_a_challenger_on_the_leads_line_that_passes_the_gate_means_the_lead_survived(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    dev(lab, "A.1", "a1final", 2.0 * p[0] + p[2], stage="r1e2")   # 2/sqrt(5) = 0.894 alike the first drafts: on the line
    look(lab, "A.1", "a1final", True, stage="r1e2")
    look(lab, "B.1", "b1draft", False)
    gate(lab, "a1final", "released")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"], out["winner"]) == ("survived", "passed_gate", "the lead's line")
    assert out["holders"] == ["A"] and out["without"] == ["B"] and out["groups_not_in_labels"] == []
    assert [d["seat"] for d in out["lead_line"]["first_drafts"]] == ["A.1", "A.2"]
    ch = out["challengers"][0]
    assert ch["cand_id"] == "a1final" and ch["on_lead_line"] is True and ch["counts_for_the_lead"] is True and ch["brought_by"] == ["A.1"]
    assert ch["alike_lead_line"] == pytest.approx(2.0 / math.sqrt(5.0), abs=1e-6)
    assert out["lead_line"]["alike_but_without_the_lead"] == [] and out["lead_line"]["alike_from_groups_not_in_labels"] == []
    assert out["summary"] == ("round 1: the lead held by A (without it: B) survived: a challenger on the lead's line passed the gate; "
                              "the round's new champion came from the lead's line")


def test_a_challenger_on_the_line_that_shows_no_gain_is_a_failure_at_the_gate(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.2", "a2draft", True)
    look(lab, "B.1", "b1draft", False)
    gate(lab, "a2draft", "flat")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"], out["winner"]) == ("failed_gate", "flat_at_gate", None)
    assert out["challengers"][0]["alike_lead_line"] == 1.0   # a first draft of a group that held the lead is the line


def test_when_nothing_on_the_line_beats_the_incumbent_the_lead_failed_on_selection(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    look(lab, "A.2", "a2draft", False)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "released")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"], out["winner"]) == ("failed_selection", "none_passed_selection", "another line")
    assert [c["cand_id"] for c in out["lead_line"]["brought_to_selection"]] == ["a1draft", "a2draft"]
    assert out["challengers"][0]["on_lead_line"] is False and out["challengers"][0]["alike_lead_line"] == pytest.approx(0.0, abs=1e-6)
    assert "2 candidate(s)" in out["reading"] and out["reading"].endswith("the round's new champion came from another line")


def test_a_seat_that_left_the_line_does_not_speak_for_the_lead(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    # A.2 drops the lead in the second stage: 3*P0 + 4*P2 is 0.6 alike the first drafts, below the 0.8 of a line
    dev(lab, "A.2", "a2other", 3.0 * p[0] + 4.0 * p[2], stage="r1e2")
    look(lab, "A.1", "a1draft", False)
    look(lab, "A.2", "a2other", True, stage="r1e2")
    gate(lab, "a2other", "released")
    out = leads.record(lab.paths, 1, LABELS)
    # the release is A.2's, and it is not the lead's: what stayed on the line failed on the selection split
    assert out["outcome"] == "failed_selection" and out["winner"] == "another line"
    assert out["challengers"][0]["alike_lead_line"] == pytest.approx(0.6, abs=1e-6)
    assert [c["cand_id"] for c in out["lead_line"]["brought_to_selection"]] == ["a1draft"]
    # the 0.8 is the convention of the line count, and moving it moves the answer
    looser = leads.record(lab.paths, 1, LABELS, threshold=0.5)
    assert looser["outcome"] == "survived" and looser["winner"] == "the lead's line" and looser["same_line_at"] == 0.5


def test_a_round_without_a_challenger_is_still_decided(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    look(lab, "A.2", "a2draft", False)
    undecided(lab)
    out = leads.record(lab.paths, 1, LABELS)
    assert out["outcome"] == "failed_selection" and out["winner"] is None and out["challengers"] == []
    assert out["decision"] == "no_challenger" and "2 candidate(s)" in out["reading"]


def test_when_two_challengers_pass_the_winner_is_the_one_that_became_champion(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", True)
    look(lab, "B.1", "b1draft", True)
    # both pass on the shared slice; the gate makes the stronger one, group B's, the champion
    gate(lab, [("a1draft", "released"), ("b1draft", "released")], champion="b1draft")
    out = leads.record(lab.paths, 1, LABELS)
    assert out["outcome"] == "survived" and out["winner"] == "another line"
    assert out["reading"] == "a challenger on the lead's line passed the gate; the round's new champion came from another line"


# ------------------------------------------------------------------ what held-out data did not settle


@pytest.mark.parametrize("case, detail, why", [
    ("nothing brought", "nothing_brought", "no candidate on the lead's line was brought to the selection split"),
    ("passed, not the challenger", "passed_selection_not_at_gate", "but the gate did not test it"),
    ("passed, no slice left", "passed_selection_not_at_gate", "but the gate did not test it (no fresh slice was left)"),
    ("health", "challenger_not_scored", "turned away for its health"),
    ("invalid", "challenger_not_scored", "turned away for its health or could not be scored"),
    ("bit not recorded", "selection_bit_unknown", "was not recorded for every candidate"),
    ("one bit unknown beside a no", "selection_bit_unknown", "was not recorded for every candidate"),
    ("challenger without scores", "challenger_not_comparable", "could not be compared with the lead's line"),
])
def test_what_held_out_data_did_not_settle_is_unresolved(lab, case, detail, why):
    p = patterns(lab)
    first_drafts(lab, p)
    if case == "nothing brought":
        look(lab, "B.1", "b1draft", True)
        gate(lab, "b1draft", "released")
    elif case == "passed, not the challenger":
        look(lab, "A.1", "a1draft", True)
        look(lab, "B.1", "b1draft", True)
        gate(lab, "b1draft", "flat")
    elif case == "passed, no slice left":
        look(lab, "A.1", "a1draft", True)
        undecided(lab, decision="no_slice")
    elif case in ("health", "invalid"):
        look(lab, "A.1", "a1draft", True)
        gate(lab, "a1draft", "rejected_health" if case == "health" else "invalid")
    elif case == "bit not recorded":
        look(lab, "A.1", "a1draft", None)
        undecided(lab)
    elif case == "one bit unknown beside a no":
        look(lab, "A.1", "a1draft", False)
        look(lab, "A.2", "a2draft", None)     # this one may have beaten the incumbent: "none did" is not established
        undecided(lab)
    else:
        look(lab, "A.1", "a1draft", False)
        gate(lab, "neverscored", "flat")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"]) == ("unresolved", detail) and why in out["reading"], out["reading"]


def test_a_candidate_like_the_line_from_a_group_that_did_without_the_lead_leaves_it_unresolved(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    # a seat of the group that did without the lead brings a candidate that is 0.894 alike the lead's line, and it is released
    dev(lab, "B.2", "b2like", 2.0 * p[0] + p[2], stage="r1e2")
    look(lab, "B.2", "b2like", True, stage="r1e2")
    look(lab, "A.1", "a1draft", False)
    gate(lab, "b2like", "released")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"]) == ("unresolved", "strays") and "behave like the lead's line" in out["reading"]
    assert [s["cand_id"] for s in out["lead_line"]["alike_but_without_the_lead"]] == ["b2like"]
    # where the champion came from is not said when the records cannot tell the lead apart
    assert out["winner"] is None and "champion came from" not in out["reading"]
    assert out["challengers"][0]["on_lead_line"] is True and out["challengers"][0]["counts_for_the_lead"] is False


def test_a_control_scored_on_dev_only_is_not_what_a_seat_put_forward(lab):
    p = patterns(lab)
    dev(lab, "A.1", "a1draft", p[0])
    dev(lab, "A.2", "a2draft", 2.0 * p[0])
    dev(lab, "B.1", "b1draft", p[1])
    # B.2 scores the lead once as a control, as its charter allows, and brings nothing to the selection split:
    # the line count takes the control for its first draft, and the record must not take it for a stray
    dev(lab, "B.2", "b2control", 2.0 * p[0])
    look(lab, "A.1", "a1draft", True)
    gate(lab, "a1draft", "released")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["winner"]) == ("survived", "the lead's line")
    assert out["lead_line"]["alike_but_without_the_lead"] == []


def test_groups_the_labels_do_not_name_are_not_guessed_at(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    # a wing session added group B2; its seat brings a candidate 0.894 alike the lead's line, and the gate releases it
    dev(lab, "B2.1", "wing", 2.0 * p[0] + p[2])
    look(lab, "B2.1", "wing", True)
    look(lab, "A.1", "a1draft", False)
    gate(lab, "wing", "released")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"], out["winner"]) == ("unresolved", "unlabelled_group", None)
    assert out["groups_not_in_labels"] == ["B2"] and "(B2)" in out["reading"]
    assert [s["cand_id"] for s in out["lead_line"]["alike_from_groups_not_in_labels"]] == ["wing"]
    # with the wing's label the same ledger can be read: B2 did without the lead, so its candidate is a stray
    told = {"groups": LABELS["groups"] + [{"group": "B2", "does_without": True}]}
    assert leads.record(lab.paths, 1, told)["detail"] == "strays"
    # had B2 held the lead, its candidate would count for it
    held = {"groups": LABELS["groups"] + [{"group": "B2", "does_without": False}]}
    assert (leads.record(lab.paths, 1, held)["outcome"], leads.record(lab.paths, 1, held)["winner"]) == ("survived", "the lead's line")


@pytest.mark.parametrize("wing_bit, wing_gate, outcome, detail", [
    (True, "released", "unresolved", "unlabelled_group"),            # it got through, and nobody knows whether it holds the lead
    (True, None, "unresolved", "unlabelled_group"),                  # past the selection split and never tested
    (None, None, "unresolved", "unlabelled_group"),                  # its bit was not recorded
    (True, "flat", "failed_selection", "none_passed_selection"),     # turned down by the gate: whatever it held did not get through
    (False, None, "failed_selection", "none_passed_selection"),      # failed on the selection split
])
def test_a_group_the_labels_do_not_name_may_hold_the_lead_on_an_angle_of_its_own(lab, wing_bit, wing_gate, outcome, detail):
    p = patterns(lab)
    first_drafts(lab, p)
    dev(lab, "A2.1", "wing", p[2])           # a wing's group, on a line unlike the labelled groups' first drafts
    look(lab, "A2.1", "wing", wing_bit)
    look(lab, "A.1", "a1draft", False)
    if wing_gate:
        gate(lab, "wing", wing_gate)
    else:
        undecided(lab)
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"], out["winner"]) == (outcome, detail, None)
    assert out["groups_not_in_labels"] == ["A2"] and (detail != "unlabelled_group" or "(A2)" in out["reading"])
    if wing_gate == "released":
        # with its label the same ledger reads: A2 held the lead, and its candidate got through
        full = {"groups": LABELS["groups"] + [{"group": "A2", "does_without": False}]}
        known = leads.record(lab.paths, 1, full)
        assert (known["outcome"], known["winner"]) == ("survived", "the lead's line")


def test_a_release_nobody_brought_forward_this_round_leaves_a_failure_open(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    gate(lab, "b1draft", "released")         # an earlier round's finalist: no seat brought it to the selection split in this round
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["detail"], out["winner"]) == ("unresolved", "challenger_from_earlier_round", None)
    assert "brought to the selection split in an earlier round" in out["reading"]


# ------------------------------------------------------------------ settled by a later gate


def test_a_line_that_the_gate_tests_one_round_later_is_settled_then(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", True)        # the lead's line passes the selection split ...
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "flat")             # ... and the rule takes the other finalist to the gate
    one = leads.save(lab.paths, 1, LABELS)
    assert one["detail"] == "passed_selection_not_at_gate"
    waiting = leads.tally(lab.paths.root)
    assert waiting["settled_by_held_out_data"] == 0 and waiting["unresolved_why"] == {"passed_selection_not_at_gate": 1}
    # round 2 names no lead; its gate takes the finalist that is still waiting, and releases it
    dev(lab, "A.1", "a_new", p[3], stage="r2e1", round_no=2)
    gate(lab, "a1draft", "released", round_no=2)
    t = leads.tally(lab.paths.root)
    assert (t["survived"], t["unresolved"], t["settled_by_held_out_data"]) == (1, 0, 1)
    row = t["rows"][0]
    assert (row["round"], row["outcome"], row["detail"], row["settled_in_round"]) == (1, "survived", "passed_gate_later", 2)
    # the round's own file is as it was, and the report tells of the later test too
    assert json.loads((lab.paths.context / "lead-r1.json").read_text(encoding="utf-8"))["outcome"] == "unresolved"
    text = build_report(lab.paths)
    assert "| survived |" in text and "the gate of round 2 then tested it and it passed" in text


def test_a_later_gate_is_counted_once(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", True)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "flat")
    leads.save(lab.paths, 1, LABELS)
    # round 2: A.1 brings the same candidate again, the gate tests it and finds no gain
    dev(lab, "A.1", "a1draft", p[0], stage="r2e1", round_no=2)
    dev(lab, "B.1", "b_new", p[1], stage="r2e1", round_no=2)
    look(lab, "A.1", "a1draft", True, stage="r2e1", round_no=2)
    gate(lab, "a1draft", "flat", round_no=2)
    # without a record of round 2, the later gate settles round 1
    t = leads.tally(lab.paths.root)
    assert [(r["round"], r["outcome"], r["detail"]) for r in t["rows"]] == [(1, "failed_gate", "flat_at_gate_later")]
    # with a record of round 2 that counts that gate for its own lead, the test is counted under round 2 only
    two = leads.save(lab.paths, 2, LABELS)
    assert two["outcome"] == "failed_gate" and two["challengers"][0]["counts_for_the_lead"] is True
    t = leads.tally(lab.paths.root)
    assert [(r["round"], r["outcome"], r["detail"]) for r in t["rows"]] == [
        (1, "unresolved", "counted_in_a_later_round"), (2, "failed_gate", "flat_at_gate")]
    assert (t["failed_gate"], t["settled_by_held_out_data"]) == (1, 1) and "was not taken to the gate" not in t["reading"]


def test_an_unlabelled_group_off_the_line_that_failed_changes_nothing(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    dev(lab, "C2.1", "elsewhere", p[3])      # a wing's group on a line of its own, which failed on the selection split
    look(lab, "C2.1", "elsewhere", False)
    look(lab, "A.1", "a1draft", False)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "released")
    out = leads.record(lab.paths, 1, LABELS)
    assert (out["outcome"], out["winner"]) == ("failed_selection", "another line") and out["groups_not_in_labels"] == ["C2"]


def test_a_challenger_from_an_earlier_round_is_not_covered_by_this_rounds_labels(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", True)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "flat")
    one = leads.record(lab.paths, 1, LABELS)
    assert one["detail"] == "passed_selection_not_at_gate"
    # round 2: new drafts, nobody brings a1draft again, and the gate now tests it as last round's untested finalist
    dev(lab, "A.1", "a1new", 1.5 * p[0], stage="r2e1", round_no=2)
    dev(lab, "B.1", "b1new", 1.5 * p[1], stage="r2e1", round_no=2)
    look(lab, "A.1", "a1new", False, stage="r2e1", round_no=2)
    gate(lab, "a1draft", "flat", round_no=2)
    two = leads.record(lab.paths, 2, LABELS)
    assert (two["outcome"], two["detail"]) == ("unresolved", "challenger_from_earlier_round")
    assert two["challengers"][0]["on_lead_line"] is True and two["challengers"][0]["brought_by"] == []
    # and round 1 knows nothing of round 2's gate
    assert leads.record(lab.paths, 1, LABELS)["detail"] == "passed_selection_not_at_gate"


def test_only_this_rounds_looks_and_gate_count(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "released")
    # round 2: the same candidate is brought again and passes; a second gate tests it
    dev(lab, "A.1", "a1draft", p[0], stage="r2e1", round_no=2)
    look(lab, "A.1", "a1draft", True, stage="r2e1", round_no=2)
    gate(lab, "a1draft", "flat", round_no=2)
    one = leads.record(lab.paths, 1, LABELS)
    assert one["outcome"] == "failed_selection" and [c["cand_id"] for c in one["challengers"]] == ["b1draft"]
    assert one["lead_line"]["brought_to_selection"][0]["beat_incumbent_on_selection"] is False
    two = leads.record(lab.paths, 2, LABELS)
    assert two["outcome"] == "failed_gate" and [c["cand_id"] for c in two["challengers"]] == ["a1draft"]
    assert two["lead_line"]["brought_to_selection"][0]["beat_incumbent_on_selection"] is True


def test_a_gate_the_host_kept_no_copy_of_still_counts(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.2", "a2draft", True)
    g1 = gate(lab, "a2draft", "flat")
    gate(lab, "b1draft", "flat", round_no=2)
    # an older run continued by a newer kit: the host has a copy of the second gate and none of the first
    (lab.paths.host / "gates" / f"{g1['id']}.json").unlink()
    assert leads.record(lab.paths, 1, LABELS)["outcome"] == "failed_gate"


def test_no_group_holding_the_lead_and_no_measurable_draft_are_unresolved(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    undecided(lab)
    nobody = leads.record(lab.paths, 1, [{"group": "A", "does_without": True}, {"group": "B", "does_without": True}])
    assert nobody["detail"] == "no_holders" and nobody["outcome"] == "unresolved" and nobody["holders"] == []
    # group C held the lead and drafted nothing that can be measured
    absent = leads.record(lab.paths, 1, [{"group": "C", "does_without": False}, {"group": "B", "does_without": True}])
    assert absent["detail"] == "no_measurable_draft" and "lead's line is unknown" in absent["reading"]


def test_how_the_lead_is_worded(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    undecided(lab)
    # true and false say nothing of what the lead was: the record looks in the charter file of a group that did without it
    assert leads.record(lab.paths, 1, LABELS)["lead"] is None
    charter = lab.paths.groups / "B" / "charter-r1.md"
    charter.parent.mkdir(parents=True, exist_ok=True)
    charter.write_text("# Group B, round 1\n\n| field | value |\n|---|---|\n| does without | f01, in any form: raw or smoothed. |\n"
                       "\nGroup B does without f01 for the whole round.\n", encoding="utf-8")
    assert leads.record(lab.paths, 1, LABELS)["lead"] == "f01, in any form: raw or smoothed."
    charter.write_text("**Does without:** the scout's feature\n", encoding="utf-8")
    assert leads.record(lab.paths, 1, LABELS)["lead"] == "the scout's feature"
    # text in the labels comes first: what most charters do without, unless the labels name the lead
    rows = [{"group": "A", "does_without": "nothing"}, {"group": "B", "does_without": "f01"},
            {"group": "C", "does_without": "f01"}, {"group": "D", "does_without": "carry"}]
    assert leads.record(lab.paths, 1, rows)["lead"] == "f01"
    assert leads.record(lab.paths, 1, {"lead": "the scout's feature", "groups": rows})["lead"] == "the scout's feature"
    assert leads.record(lab.paths, 1, WORDED)["lead"] == LEAD
    # every group held it: there is a lead only if the labels name it
    both = [{"group": "A", "does_without": False}, {"group": "B", "does_without": "none"}]
    none = leads.record(lab.paths, 1, both)
    assert none["lead"] is None and none["outcome"] is None and none["detail"] == "no_lead" and "no lead" in none["summary"]
    named = leads.record(lab.paths, 1, {"lead": "f01", "groups": both})
    assert named["holders"] == ["A", "B"] and [d["seat"] for d in named["lead_line"]["first_drafts"]] == ["A.1", "A.2", "B.1", "B.2"]


# ------------------------------------------------------------------ what is refused


def test_an_open_round_an_exact_run_and_a_bad_round_are_refused(lab, new_lab):
    p = patterns(lab)
    first_drafts(lab, p)
    with pytest.raises(SwarmError, match="has not been decided"):
        leads.record(lab.paths, 1, LABELS)
    with pytest.raises(SwarmError, match="1 or more"):
        leads.record(lab.paths, 0, LABELS)
    with pytest.raises(SwarmError, match="whole number"):
        leads.record(lab.paths, "one", LABELS)
    undecided(lab)
    with pytest.raises(SwarmError, match="threshold"):
        leads.record(lab.paths, 1, LABELS, threshold=1.5)
    exact = new_lab(regime="exact")
    with pytest.raises(SwarmError, match="statistical regime"):
        leads.record(exact.paths, 1, LABELS)


def test_recording_evaluates_and_writes_nothing(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "released")
    before = {f: f.stat().st_mtime_ns for f in lab.paths.root.rglob("*") if f.is_file()}
    n = len(lab.ledger.evals())
    out = leads.record(lab.paths, 1, LABELS)
    assert len(lab.ledger.evals()) == n
    assert {f: f.stat().st_mtime_ns for f in lab.paths.root.rglob("*") if f.is_file()} == before
    # nothing of the gate's statistics or of a held-out score is in the record
    text = json.dumps(out)
    assert all(word not in text for word in ('"stat"', "p_one_sided", '"delta"', '"score"'))
    # a record that is not on file is not passed on as an outcome
    assert leads.brief(out) == {"summary": "not recorded: the record was worked out and not saved", "recorded": False,
                                "outcome": "", "winner": ""}


# ------------------------------------------------------------------ the command


def test_lead_save_is_the_hosts_and_keeps_one_record_per_round(lab, cli, tmp_path):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "released")
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(WORDED), encoding="utf-8")
    run = ("--run", lab.paths.root, "lead", "save", "--round", "1", "--file", labels)
    refused = cli(*run)
    assert refused.code == 2 and "host command" in refused.json["error"]
    target = lab.paths.context / "lead-r1.json"
    assert not target.exists()
    saved = cli(*run, "--token", lab.token)
    assert saved.code == 0 and saved.json["saved_to"] == target.as_posix() and saved.json["outcome"] == "failed_selection"
    assert saved.json["lead"] == LEAD
    assert saved.json["brief"] == {"summary": saved.json["summary"], "recorded": True, "outcome": "failed_selection",
                                   "winner": "another line"}
    first_bytes = target.read_bytes()
    on_disk = json.loads(first_bytes)
    assert on_disk["round"] == 1 and on_disk["outcome"] == "failed_selection" and "ts" not in on_disk and "saved_to" not in on_disk
    # the same record again leaves the file as it is, byte for byte; --brief prints the four fields and no charter wording
    again = cli(*run, "--brief", "--token", lab.token)
    assert again.code == 0 and again.json == saved.json["brief"] and target.read_bytes() == first_bytes
    assert LEAD not in json.dumps(again.json) and "reversal" not in again.json["summary"]
    # a different record of the same round does not replace it unless asked to, and is not passed on as the outcome
    other = cli(*run, "--threshold", "0.3", "--token", lab.token)
    assert other.code == 0 and other.json["saved_to"] is None and "already holds" in other.json["not_saved"]
    assert other.json["brief"]["recorded"] is False and other.json["brief"]["outcome"] == "" and target.read_bytes() == first_bytes
    assert other.json["brief"]["summary"].startswith("not recorded: ")
    forced = cli(*run, "--threshold", "0.3", "--replace", "--token", lab.token)
    assert forced.json["saved_to"] == target.as_posix() and json.loads(target.read_bytes())["same_line_at"] == 0.3
    # a round that named no lead leaves no file
    nothing = tmp_path / "nothing.json"
    nothing.write_text(json.dumps([{"group": "A", "does_without": False}]), encoding="utf-8")
    gate(lab, "b2draft", "flat", round_no=2)
    none = cli("--run", lab.paths.root, "lead", "save", "--round", "2", "--file", nothing, "--token", lab.token)
    assert none.code == 0 and none.json["saved_to"] is None and "no lead" in none.json["not_saved"]
    assert not (lab.paths.context / "lead-r2.json").exists()
    # every attempt, granted or refused, is in the audit log
    events = [e for e in lab.ledger.sealed_events() if e.get("command") == "lead save"]
    assert [e["granted"] for e in events][:2] == [False, True]


def test_nothing_is_kept_while_a_wing_is_still_working_on_the_round(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "released")
    wings = lab.paths.state / "wings"
    wings.mkdir(parents=True, exist_ok=True)
    (wings / "r001.w2.json").write_text(json.dumps({"round": 1, "wing": "2", "status": "running", "groups": ["A2"]}), encoding="utf-8")
    out = leads.save(lab.paths, 1, LABELS)
    assert out["saved_to"] is None and "wing session(s) 2" in out["not_saved"] and out["brief"]["recorded"] is False
    assert not (lab.paths.context / "lead-r1.json").exists()
    (wings / "r001.w2.json").write_text(json.dumps({"round": 1, "wing": "2", "status": "done", "groups": ["A2"]}), encoding="utf-8")
    assert leads.save(lab.paths, 1, LABELS)["saved_to"] == (lab.paths.context / "lead-r1.json").as_posix()


# ------------------------------------------------------------------ the tally


def kept(root, run, round_no, outcome, detail="", lead="a lead", winner=None, run_id=None, name=None):
    """A run directory (it holds run.json) with one kept record."""
    d = root / run / "context"
    d.mkdir(parents=True, exist_ok=True)
    (root / run / "run.json").write_text(json.dumps({"run_id": run_id or run, "host_token_sha256": f"hash-of-{run_id or run}"}), encoding="utf-8")
    (d / (name or f"lead-r{round_no}.json")).write_text(
        json.dumps({"round": round_no, "lead": lead, "holders": ["A"], "without": ["B"], "outcome": outcome, "detail": detail,
                    "winner": winner}), encoding="utf-8")


def test_the_tally_adds_up_the_records_of_every_run_under_a_directory(tmp_path, cli):
    root = tmp_path / "runs"
    kept(root, "one", 1, "failed_selection", "none_passed_selection", winner="another line")
    kept(root, "one", 2, "survived", "passed_gate", winner="the lead's line")
    kept(root, "two", 1, "failed_gate", "flat_at_gate")
    kept(root, "problem/runs/three", 1, "unresolved", "passed_selection_not_at_gate", lead=None)   # three levels down is still found
    kept(root, "a/b/c/too-deep", 1, "survived", "passed_gate")                                      # four levels down is not
    kept(root, "four", 1, None)                                                                     # a round that named no lead
    kept(root, "five", 1, "survived", "passed_gate")
    (root / "five" / "context" / "lead-r1.json").write_text("{ not json", encoding="utf-8")
    kept(root, "one-backup", 1, "failed_selection", "none_passed_selection", run_id="one")          # a backup of a run counts once
    kept(root, "two", 1, "failed_gate", "flat_at_gate", name="lead-r1 - Copy.json")                 # a stray copy of a file is not a record
    kept(root, "two", 7, "survived", "passed_gate", name="lead-r9.json")                            # nor is a file that names another round
    stray = root / "two" / "groups" / "A" / "seat-1" / "context"                                    # a folder called context is not a run
    stray.mkdir(parents=True)
    (stray / "lead-r1.json").write_text(json.dumps({"round": 1, "lead": "x", "outcome": "survived"}), encoding="utf-8")
    out = leads.tally(root)
    assert (out["runs"], out["rounds_with_a_lead"]) == (3, 4)
    assert (out["survived"], out["failed_gate"], out["failed_selection"], out["unresolved"]) == (1, 1, 1, 1)
    assert out["settled_by_held_out_data"] == 3 and out["runs_with_a_settled_round"] == 2
    assert out["share_survived"] == pytest.approx(1 / 3, abs=1e-4) and out["unresolved_why"] == {"passed_selection_not_at_gate": 1}
    assert [(r["run"], r["round"], r["outcome"]) for r in out["rows"]] == [
        ("one", 1, "failed_selection"), ("one", 2, "survived"), ("problem/runs/three", 1, "unresolved"), ("two", 1, "failed_gate")]
    assert out["rows"][2]["lead"] == "(not worded: see the charters of B)"
    assert "In 1 of the 3 round(s)" in out["reading"] and "too few to call a rate" in out["reading"]
    assert "In 1 of those the line passed the selection split and was not taken to the gate" in out["reading"]
    # what is not counted is named, not silently dropped
    assert {(x["file"], x["why"][:9]) for x in out["not_counted"]} == {
        ("one-backup/context/lead-r1.json", "a copy of"), ("five/context/lead-r1.json", "not a rec"),
        ("four/context/lead-r1.json", "not a rec"), ("two/context/lead-r1 - Copy.json", "not a rec"),
        ("two/context/lead-r9.json", "not a rec")}
    # the command needs no key, and with a run directory it tallies that run
    by_cli = cli("lead", "tally", "--dir", root)
    assert by_cli.code == 0 and by_cli.json["rows"] == out["rows"]
    one = leads.tally(root / "one")
    assert one["rounds_with_a_lead"] == 2 and one["rows"][0]["run"] == "one"
    assert leads.tally(root / "two" / "context")["reading"] == "no lead records under this directory"
    missing = cli("lead", "tally", "--dir", tmp_path / "nowhere")
    assert missing.code == 2 and "not a directory" in missing.json["error"]


def test_the_interval_and_when_the_tally_calls_a_rate(tmp_path):
    # Jeffreys: Beta(x + 1/2, n - x + 1/2), with the bound at 0 or 1 when none or all survived
    assert leads.interval(0, 0) is None
    assert leads.interval(0, 2) == [0.0, 0.5693]
    assert leads.interval(2, 2) == [0.4307, 1.0]
    lo, hi = leads.interval(3, 12)
    from scipy.stats import beta
    assert lo == round(float(beta.ppf(0.05, 3.5, 9.5)), 4) and hi == round(float(beta.ppf(0.95, 3.5, 9.5)), 4)
    assert 0.09 < lo < 0.12 and 0.45 < hi < 0.50
    # twelve settled rounds from six runs: a rate is called, with what it assumes
    spread = tmp_path / "spread"
    for i in range(12):
        kept(spread, f"run{i // 2}", 1 + i % 2, "survived" if i < 3 else "failed_gate", "passed_gate" if i < 3 else "flat_at_gate")
    out = leads.tally(spread)
    assert out["settled_by_held_out_data"] == 12 and out["runs_with_a_settled_round"] == 6
    assert out["share_survived"] == 0.25 and out["share_survived_interval_90"] == [lo, hi]
    assert "too few" not in out["reading"] and f"between {lo:.0%} and {hi:.0%}" in out["reading"]
    assert "are not independent" in out["reading"] and "was not taken to the gate" not in out["reading"]
    # twelve rounds of ONE run are one run's story, not a rate
    single = tmp_path / "single"
    for i in range(12):
        kept(single, "long-run", i + 1, "failed_selection", "none_passed_selection")
    one = leads.tally(single)
    assert one["settled_by_held_out_data"] == 12 and one["runs_with_a_settled_round"] == 1
    assert "too few to call a rate" in one["reading"] and "between" not in one["reading"]
    none_settled = tmp_path / "none"
    kept(none_settled, "r", 1, "unresolved", "nothing_brought")
    t = leads.tally(none_settled)
    assert t["share_survived"] is None and t["share_survived_interval_90"] is None and "settled none of them" in t["reading"]


# ------------------------------------------------------------------ the report


def test_the_report_has_a_row_for_every_kept_record(lab):
    p = patterns(lab)
    first_drafts(lab, p)
    look(lab, "A.1", "a1draft", False)
    look(lab, "B.1", "b1draft", True)
    gate(lab, "b1draft", "released")
    assert "unconfirmed lead" not in build_report(lab.paths)
    leads.save(lab.paths, 1, WORDED)
    text = build_report(lab.paths)
    assert "## What became of each round's unconfirmed lead" in text
    rows = [line for line in text.splitlines() if line.startswith("| 1 | the reversal feature")]
    assert len(rows) == 1 and "| A | B | failed on the selection split |" in rows[0] and "or more alike)" not in rows[0]
    assert "swarm lead tally" in text
    # a record kept with another threshold says so in its row, and a damaged record does not cost the report
    leads.save(lab.paths, 1, WORDED, threshold=0.5, replace=True)
    assert "(one line at 0.5 or more alike)" in build_report(lab.paths)
    (lab.paths.context / "lead-r1.json").write_text(json.dumps({"round": 1, "lead": {"x": 1}, "outcome": "survived",
                                                                "holders": [1, 2], "without": "B", "reading": 7}), encoding="utf-8")
    damaged = build_report(lab.paths)
    assert "## What became of each round's unconfirmed lead" in damaged and "| 1 2 | nobody | survived |" in damaged
    (lab.paths.context / "lead-r1.json").write_text("{ not json", encoding="utf-8")
    assert "unconfirmed lead" not in build_report(lab.paths)
