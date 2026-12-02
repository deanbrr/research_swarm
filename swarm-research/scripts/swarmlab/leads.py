"""What became of a round's unconfirmed lead, and how often such leads survive: one record per round, a tally over runs.

A lead is anything that says where the gain is and that the gate has not released (roles/director.md,
"Different starts").  The director gives it to at most half of the groups; the others do without it.  That
rule costs something when the lead is real and saves a round when it is not, so whether it pays depends on
how often unconfirmed leads survive fresh data.  One run cannot say.  This module writes down, for every
round that named a lead, what became of it, and adds the records of many runs up.

What is recorded.  The labels say which groups held the lead and which did without it.  Everything else
comes from the ledger:

    the lead's line       the first drafts (stage ``r<N>e1``) of the groups that held the lead.  A candidate
                          is "on the lead's line" when it is one of them, or 0.8 or more alike one of them by
                          the measure of diversity.py (the incumbent's per-unit dev scores regressed out,
                          the residuals correlated).
    counts for the lead   a candidate on the lead's line that a seat of a group that held the lead brought
                          to the selection split in this round
    outcome               survived           a challenger that counts for the lead passed the gate
                          failed_gate        the gate tested such a challenger on fresh data and found no gain
                          failed_selection   candidates that count for the lead were brought to the selection
                                             split and none beat the incumbent there by one paired standard
                                             error
                          unresolved         held-out data did not settle it, or the records cannot tell the
                                             lead apart; ``detail`` says which

When the records cannot tell.  A candidate that behaves like the lead's line and was brought forward only by
a group that did without the lead, or by a group the labels do not name, makes the round unresolved: the
line then does not isolate the lead.  A group the labels do not name may also hold the lead on an angle of
its own, so a round is not called a failure while a candidate of such a group is still standing (released,
or past the selection split and not turned down by the gate).  The groups of a wing session are not in the
lead session's labels, so this is what a wing's work does to a record.  A challenger that nobody brought to
the selection split in this round is treated the same way: this round's labels do not cover it.

Settled later.  A line that passed the selection split and was not taken to the gate is unresolved in its own
round.  If the gate of a later round tests that very candidate, the tally and the report count that test
(``followed_up``); the record file of the round is not rewritten.

What it is not.  "On the lead's line" is behaviour on the dev split, not a reading of the code: a seat that
kept the lead and changed everything else can fall off the line, and a seat that dropped the lead and kept
the rest can stay on it.  A lead that failed one test is not thereby false: one confirmation slice misses
real gains too, so what is counted is how often leads survive, not how often they are true.  The selection
outcome is one coarse bit.  A line that passed the selection split and that no gate ever tested stays
unresolved, while one that failed there is counted at once, which leans the count against leads.  Rounds of
one run are not independent of each other, and a handful of rounds is not a rate.

Nothing here reads held-out scores.  The selection split contributes the one bit every seat was already
told (did the candidate beat the incumbent by one paired standard error), the gate its public outcome.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .blackboard import is_exploring_seat
from .diversity import SAME_LINE, _round_of, _series_map, correlation, exploration_over, group_of, incumbent_during, measure, residual
from .ledger import Ledger
from .paths import RunPaths
from .util import SwarmError, dumps, load_records, read_json, write_text_atomic

OUTCOMES = ("survived", "failed_gate", "failed_selection", "unresolved")
OUTCOME_TEXT = {
    "survived": "survived",
    "failed_gate": "failed at the gate",
    "failed_selection": "failed on the selection split",
    "unresolved": "unresolved",
}
# why a round came out as it did (``detail``); the three that are not "unresolved" are named here
SETTLED = {"passed_gate": "survived", "flat_at_gate": "failed_gate", "none_passed_selection": "failed_selection"}
ENOUGH, ENOUGH_RUNS = 10, 5   # fewer settled rounds, or fewer runs they come from, and the tally calls no rate
# What a charter writes when its group does without nothing: the word alone, or with a reason set off by
# punctuation ("Nothing (it holds the lead)", "None: ...").  A sentence that merely begins with such a word
# ("None of the scout's features") names something.  The loop's withoutOf reads a charter the same way.
_NOTHING = re.compile(r"^(nothing|none|nil|n/a|not applicable|no restriction)\s*($|[.,;:!()\[\]\-–—])", re.IGNORECASE)
_DASH = re.compile(r"^[-–—]+\s*$")
_NAME = re.compile(r"^lead-r([0-9]{1,9})\.json$")
# a charter file's own line for it: "| does without | ... |", "**Does without:** ...", "does_without: ..."
_WORDED = re.compile(r"(?im)^[\s|*_>#-]*does[ _]without[*_`\s]*(?:this round)?[*_`\s]*[:|][*_\s]*(.+?)[\s|]*$")


def _clean(text: Any, limit: int = 300) -> str:
    """One line of plain text: no control characters, no half of a surrogate pair, at most ``limit`` characters."""
    t = str(text if text is not None else "").encode("utf-8", "replace").decode("utf-8")
    return re.sub(r"[\x00-\x1f\x7f  \s]+", " ", t).strip()[:limit].strip()


def without_of(text: Any) -> str:
    """What a group does without, or '' when its charter names nothing."""
    t = _clean(text)
    return "" if (not t or _NOTHING.match(t) or _DASH.match(t)) else t


def read_labels(raw: Any) -> tuple[str | None, dict[str, tuple[bool, str]]]:
    """(the lead if the labels name it, {group: (does it do without the lead, its wording or '')}).

    Accepts ``{"lead": "...", "groups": [{"group": "A", "does_without": false}, ...]}`` or the bare list.
    ``does_without`` is true or false, or the charter's own text, in which case "nothing" and its like are false.
    """
    lead = None
    rows = raw
    if isinstance(raw, dict):
        lead = _clean(raw.get("lead")) or None
        rows = raw.get("groups")
    if not isinstance(rows, list) or not rows:
        raise SwarmError('the labels must list the round\'s groups: {"groups": [{"group": "A", "does_without": false}, ...]}')
    groups: dict[str, tuple[bool, str]] = {}
    for row in rows:
        name = _clean(row.get("group"), 40) if isinstance(row, dict) else ""
        if not name:
            raise SwarmError("every entry of the labels needs a group", got=row)
        v = row.get("does_without")
        if isinstance(v, bool):
            groups[name] = (v, "")
        else:
            t = without_of(v)
            groups[name] = (bool(t), t)
    return lead, groups


def _charter_wording(paths: RunPaths, round_no: int, without: list[str]) -> str | None:
    """How a charter file of a group that did without the lead words it; None when no file says it on a line of its own."""
    for g in without:
        try:
            text = (paths.groups / g / f"charter-r{int(round_no)}.md").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = _WORDED.search(text)
        t = without_of(m.group(1)) if m else ""
        if t:
            return t
    return None


def record(paths: RunPaths, round_no: int, labels: Any, threshold: float = SAME_LINE) -> dict:
    """What became of the lead of one decided round.  Reads the ledger; evaluates and writes nothing."""
    contract = paths.load_contract()
    if contract.get("regime") != "statistical":
        raise SwarmError("a lead's fate is decided on held-out data, so it is recorded only in the statistical regime",
                         regime=contract.get("regime"))
    try:
        r = int(round_no)
    except (TypeError, ValueError):
        raise SwarmError("--round must be a whole number")
    if r < 1:
        raise SwarmError("--round must be 1 or more", got=r)
    stated, groups = read_labels(labels)
    snapshot = read_json(paths.state / f"round-{r:03d}.json", default=None)
    if not isinstance(snapshot, dict) or not snapshot.get("decision"):
        raise SwarmError(f"round {r} has not been decided yet: a lead is recorded after the round's gate")
    decision = snapshot.get("decision")
    without = sorted(g for g, v in groups.items() if v[0])
    holders = sorted(g for g, v in groups.items() if not v[0])
    out: dict[str, Any] = {"round": r, "lead": None, "holders": holders, "without": without, "same_line_at": threshold,
                           "decision": decision}
    if not without and not stated:
        out.update(outcome=None, detail="no_lead", winner=None,
                   reading="no group did without anything, so this round had no lead under the different-starts rule")
        out["summary"] = summary_line(out)
        return out
    worded = [v[1] for v in groups.values() if v[1]]
    out["lead"] = stated or (sorted(worded, key=lambda t: (-worded.count(t), t))[0] if worded else _charter_wording(paths, r, without))

    ledger = Ledger(paths)
    evals = ledger.evals()
    # the host's own copy of a gate where it kept one, the public record where it did not (an older round of an older run)
    gates = [g for g in ledger.gates(private=True) if str(g.get("round")) == str(r)]
    dev = contract["splits"].get("dev")
    sel = contract["splits"].get("selection")

    m = measure(paths, r, threshold)
    threshold = out["same_line_at"] = m["same_line_at"]
    first = [row for row in ((m.get("first_drafts") or {}).get("seats") or []) if row.get("cand_id")]
    drafts = [row for row in first if row.get("group") in holders]
    draft_ids = [row["cand_id"] for row in drafts]

    on_dev: dict[str, list[dict]] = {}
    for e in evals:
        if e.get("split") == dev and e.get("valid") and e.get("cand_id"):
            on_dev.setdefault(e["cand_id"], []).append(e)

    def series_of(cand_id: str | None) -> dict | None:
        for e in on_dev.get(cand_id or "", []):
            ser = _series_map(ledger, e["id"])
            if ser is not None:
                return ser
        return None

    incumbent, _ = incumbent_during(ledger, r)
    ref = series_of(incumbent)
    cache: dict[str, tuple] = {}

    def resid_of(cand_id: str) -> tuple:
        if cand_id not in cache:
            ser = series_of(cand_id)
            cache[cand_id] = ("no series", [], None) if ser is None else residual(ser, ref)
        return cache[cand_id]

    def alike_line(cand_id: str) -> float | None:
        """How alike a candidate is to the nearest first draft of a group that held the lead (None: not measurable)."""
        if cand_id in draft_ids:
            return 1.0
        state, ids, res = resid_of(cand_id)
        if state != "ok":
            return None
        best = None
        for d in draft_ids:
            ds, dids, dres = resid_of(d)
            if ds != "ok":
                continue
            c, _n = correlation(ids, res, dids, dres)
            if c is not None and (best is None or c > best):
                best = c
        return best

    # every candidate an exploring seat brought to the selection split in this round, with the one bit it was told
    looks: dict[str, dict] = {}
    seen_groups: set[str] = set()
    for e in evals:
        if e.get("purpose") != "explore" or not e.get("valid") or not is_exploring_seat(e.get("seat")) or _round_of(e) != r:
            continue
        seen_groups.add(group_of(e["seat"]))
        if e.get("split") == sel and sel != dev and e.get("cand_id"):
            c = looks.setdefault(e["cand_id"], {"seats": [], "bits": []})
            if e["seat"] not in c["seats"]:
                c["seats"].append(e["seat"])
            c["bits"].append((e.get("feedback") or {}).get("beats_incumbent_by_one_paired_se"))
    not_in_labels = sorted(seen_groups - set(groups))

    def beat(c: dict) -> bool | None:
        return True if any(b is True for b in c["bits"]) else (None if any(b is None for b in c["bits"]) else False)

    def standing(seats: list[str]) -> str:
        """Whose candidate this is, by the groups that brought it forward in this round."""
        gs = {group_of(s) for s in seats}
        if not gs:
            return "nobody"
        if gs & set(holders):
            return "holder"
        return "without" if gs <= set(without) else "unlabelled"

    # line_looks count for the lead; strays and unknown are like the line and came from a group that did without the
    # lead, or from one the labels do not name; outsiders are that last kind of group's candidates off the line
    line_looks, strays, unknown, outsiders = [], [], [], []
    for cid in sorted(looks):
        a = alike_line(cid)
        who = standing(looks[cid]["seats"])
        row = {"cand_id": cid, "seats": sorted(looks[cid]["seats"]), "alike_lead_line": None if a is None else round(a, 6),
               "beat_incumbent_on_selection": beat(looks[cid])}
        if a is not None and a >= threshold:
            {"holder": line_looks, "without": strays}.get(who, unknown).append(row)
        elif who == "unlabelled":
            outsiders.append(row)

    challengers = []
    for g in gates:
        for ch in g.get("challengers") or []:
            cid = ch.get("cand_id")
            if not cid:
                continue
            a = alike_line(cid)
            seats = sorted((looks.get(cid) or {}).get("seats") or [])
            on_line = bool(a is not None and a >= threshold)
            who = standing(seats)
            challengers.append({"gate": g.get("id"), "slice": g.get("slice"), "cand_id": cid, "outcome": ch.get("outcome"),
                                "brought_by": seats, "brought_by_a_group_that": {"holder": "held the lead", "without": "did without it",
                                                                                 "unlabelled": "is not in the labels"}.get(who, "(nobody, this round)"),
                                "alike_lead_line": None if a is None else round(a, 6),
                                "on_lead_line": on_line, "counts_for_the_lead": bool(on_line and who == "holder")})

    counted = [c for c in challengers if c["counts_for_the_lead"]]
    # A candidate nobody can place (its group is not in the labels, or it was not brought forward this round) may hold
    # the lead on an angle of its own.  While one of them is still standing (released, or past the selection split and
    # not turned down by the gate) the records cannot say that the lead did not get through.
    flat_ids = {c["cand_id"] for c in challengers if c["outcome"] == "flat"}
    standing_strangers = ([c for c in outsiders if c["beat_incumbent_on_selection"] is not False and c["cand_id"] not in flat_ids]
                          + [c for c in challengers if not c["on_lead_line"] and c["outcome"] == "released"
                             and c["brought_by_a_group_that"] in ("is not in the labels", "(nobody, this round)")])

    def doubt() -> tuple[str, str] | None:
        if not standing_strangers:
            return None
        if any(c.get("brought_by_a_group_that") == "(nobody, this round)" for c in standing_strangers):
            return "challenger_from_earlier_round", ("the gate released a candidate that was brought to the selection split in an earlier "
                                                     "round, and this round's labels do not say whether it holds the lead")
        named = sorted({group_of(s) for c in standing_strangers for s in (c.get("seats") or c.get("brought_by") or [])} - set(groups))
        return "unlabelled_group", (f"a candidate of group(s) the labels do not name ({', '.join(named)}) passed the selection split or "
                                    "the gate, and it is not known whether they held the lead")

    if not holders:
        detail, why = "no_holders", "no group held the lead this round, so nothing built on it was put to a test"
    elif not drafts:
        detail, why = "no_measurable_draft", "no first draft of a group that held the lead could be measured, so the lead's line is unknown"
    elif strays:
        detail, why = "strays", (f"{len(strays)} candidate(s) of groups that did without the lead behave like the lead's line, "
                                 "so what happened to the line says nothing about the lead")
    elif unknown:
        named = sorted({group_of(s) for row in unknown for s in row["seats"]} - set(groups))
        detail, why = "unlabelled_group", (f"{len(unknown)} candidate(s) like the lead's line came from group(s) the labels do not name "
                                           f"({', '.join(named)}), so it is not known whether they held the lead")
    elif any(c["outcome"] == "released" for c in counted):
        detail, why = "passed_gate", "a challenger on the lead's line passed the gate"
    elif any(c["on_lead_line"] and not c["brought_by"] for c in challengers):
        detail, why = "challenger_from_earlier_round", ("the challenger on the lead's line was brought to the selection split in an earlier "
                                                        "round, so this round's labels do not say whether it holds the lead")
    elif any(c["alike_lead_line"] is None for c in challengers):
        detail, why = "challenger_not_comparable", "a challenger at the gate could not be compared with the lead's line"
    elif any(c["outcome"] == "flat" for c in counted):
        detail, why = doubt() or ("flat_at_gate", "the gate tested a challenger on the lead's line on fresh data and found no gain")
    elif counted:
        detail, why = "challenger_not_scored", ("the challenger on the lead's line was turned away for its health or could not be scored, "
                                                "so its gain was not decided")
    elif not line_looks:
        detail, why = "nothing_brought", "no candidate on the lead's line was brought to the selection split"
    elif any(c["beat_incumbent_on_selection"] for c in line_looks):
        detail, why = "passed_selection_not_at_gate", ("a candidate on the lead's line beat the incumbent on the selection split, but the gate "
                                                       "did not test it" + (" (no fresh slice was left)" if decision == "no_slice" else ""))
    elif any(c["beat_incumbent_on_selection"] is None for c in line_looks):
        detail, why = "selection_bit_unknown", "the selection split's answer was not recorded for every candidate on the lead's line"
    else:
        detail, why = doubt() or ("none_passed_selection", f"{len(line_looks)} candidate(s) on the lead's line were brought to the "
                                                           "selection split and none beat the incumbent there")
    # Where the round's new champion came from, said only when the records can tell: the lead's line when the champion
    # counts for the lead, another line when a labelled group brought it this round and it is unlike the lead's line.
    winner = None
    champion = next((g.get("champion_after") for g in gates if g.get("champion_after") and g.get("champion_after") != g.get("incumbent")), None)
    told_apart = detail not in ("no_holders", "no_measurable_draft", "strays", "unlabelled_group", "challenger_not_comparable",
                                "challenger_from_earlier_round")
    row = next((c for c in challengers if c["cand_id"] == champion), None) if champion else None
    if row and told_apart and row["alike_lead_line"] is not None:
        if row["counts_for_the_lead"]:
            winner = "the lead's line"
        elif not row["on_lead_line"] and row["brought_by_a_group_that"] in ("held the lead", "did without it"):
            winner = "another line"
    out.update(outcome=SETTLED.get(detail, "unresolved"), detail=detail, winner=winner,
               reading=why + (f"; the round's new champion came from {winner}" if winner else ""),
               groups_not_in_labels=not_in_labels,
               lead_line={"first_drafts": [{"seat": d["seat"], "cand_id": d["cand_id"]} for d in drafts],
                          "brought_to_selection": line_looks, "alike_but_without_the_lead": strays,
                          "alike_from_groups_not_in_labels": unknown},
               challengers=challengers, incumbent=incumbent)
    out["summary"] = summary_line(out)
    return out


def summary_line(out: dict) -> str:
    """One sentence for a log or a result.  It carries group ids and the host's own wording, nothing a charter wrote."""
    if out.get("outcome") is None:
        return f"round {out.get('round')}: no lead: {out.get('reading')}"
    held = ", ".join(out.get("holders") or []) or "no group"
    spared = ", ".join(out.get("without") or []) or "no group"
    return (f"round {out.get('round')}: the lead held by {held} (without it: {spared}) "
            f"{OUTCOME_TEXT.get(out.get('outcome'), out.get('outcome'))}: {out.get('reading')}")


def brief(out: dict) -> dict:
    """What an orchestrator carries: strings and one boolean, and an outcome only for a record that is on file."""
    if not out.get("saved_to"):
        return {"summary": f"not recorded: {out.get('not_saved') or 'the record was worked out and not saved'}",
                "recorded": False, "outcome": "", "winner": ""}
    return {"summary": str(out.get("summary") or ""), "recorded": True,
            "outcome": str(out.get("outcome") or ""), "winner": str(out.get("winner") or "")}


def saved_path(paths: RunPaths, round_no: int) -> Path:
    return paths.context / f"lead-r{int(round_no)}.json"


def save(paths: RunPaths, round_no: int, labels: Any, threshold: float = SAME_LINE, replace: bool = False) -> dict:
    """Work out the record of a round and keep it as ``context/lead-r<N>.json``.  A round is written once."""
    out = record(paths, round_no, labels, threshold)
    target = saved_path(paths, out["round"])
    over, why = exploration_over(paths, out["round"])
    if out.get("outcome") is None:
        out["saved_to"], out["not_saved"] = None, "the round named no lead, so there is nothing to keep"
    elif not over:
        # the file sits where every seat can read it, and it names first drafts: not while somebody may still be drafting
        out["saved_to"], out["not_saved"] = None, why
    else:
        text = dumps(out)
        same = target.exists() and target.read_text(encoding="utf-8") == text
        if target.exists() and not same and not replace:
            out["saved_to"], out["not_saved"] = None, (f"{target.as_posix()} already holds a different record of round {out['round']}; "
                                                       "it was left as it is (--replace overwrites it)")
        else:
            if not same:
                write_text_atomic(target, text)
            out["saved_to"] = target.as_posix()
    out["brief"] = brief(out)
    return out


def _kept(f: Path) -> dict | None:
    """A kept record, or None for a file that is not one (unreadable, not JSON, a round other than its name says)."""
    name = _NAME.match(f.name)
    if not name:
        return None
    try:
        d = read_json(f, default=None)
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("outcome") not in OUTCOMES:
        return None
    try:
        if int(d.get("round")) != int(name.group(1)):
            return None
    except (TypeError, ValueError):
        return None
    d["round"] = int(name.group(1))
    for key in ("holders", "without"):
        d[key] = [str(x) for x in d[key]] if isinstance(d.get(key), list) else []
    return d


def saved_records(paths: RunPaths) -> list[dict]:
    """The lead records kept for a run, by round."""
    rows = [d for d in (_kept(f) for f in paths.context.glob("lead-r*.json")) if d is not None]
    return sorted(rows, key=lambda d: d["round"])


def followed_up(records: list[dict], gates: list[dict]) -> list[dict]:
    """The records of one run, with what a later gate settled.

    A line that passed the selection split and was not taken to the gate is unresolved in its own round.  When the
    gate of a later round tests one of those very candidates, that test settles it, and the row says in which round.
    A test that the later round's own record already counts for its lead is not counted a second time.  The record
    files are left as they are: this is worked out from them and the public gate records each time.
    """
    by_round = {d["round"]: d for d in records}

    def round_of(g: dict) -> int:
        try:
            return int(g.get("round"))
        except (TypeError, ValueError):
            return 0

    later = sorted((g for g in gates if isinstance(g, dict)), key=lambda g: (round_of(g), str(g.get("id"))))
    out = []
    for d in records:
        looks = (d.get("lead_line") or {}).get("brought_to_selection") if isinstance(d.get("lead_line"), dict) else None
        waiting = {c.get("cand_id") for c in (looks or []) if isinstance(c, dict) and c.get("beat_incumbent_on_selection") is True}
        if d.get("detail") == "passed_selection_not_at_gate" and waiting:
            for g in later:
                q = round_of(g)
                tested = [ch for ch in (g.get("challengers") or []) if isinstance(ch, dict) and ch.get("cand_id") in waiting
                          and ch.get("outcome") in ("released", "flat")] if q > d["round"] else []
                if not tested:
                    continue
                own = (by_round.get(q) or {}).get("challengers")
                counted_there = {c.get("cand_id") for c in (own if isinstance(own, list) else [])
                                 if isinstance(c, dict) and c.get("counts_for_the_lead")}
                if tested[0].get("cand_id") in counted_there:
                    d = dict(d, detail="counted_in_a_later_round", settled_in_round=q,
                             reading=f"{d.get('reading')}; the gate of round {q} then tested it, which round {q}'s own record counts")
                else:
                    passed = any(ch["outcome"] == "released" for ch in tested)
                    d = dict(d, outcome="survived" if passed else "failed_gate",
                             detail="passed_gate_later" if passed else "flat_at_gate_later", settled_in_round=q,
                             reading=f"{d.get('reading')}; the gate of round {q} then tested it and " + ("it passed" if passed else "found no gain"))
                break
        out.append(d)
    return out


def _public_gates(run: Path) -> list[dict]:
    """A run's public gate records; none when the folder is missing or cannot be read."""
    try:
        return load_records(run / "ledger" / "gates", "G")
    except Exception:  # noqa: BLE001 - a damaged ledger must not stop a count over many runs
        return []


def interval(survived: int, tested: int, level: float = 0.90) -> list[float] | None:
    """Jeffreys interval for the share of settled leads that survived (None without data)."""
    if tested <= 0:
        return None
    from scipy.stats import beta  # local import keeps the other commands fast

    lo = float(beta.ppf((1 - level) / 2, survived + 0.5, tested - survived + 0.5)) if survived > 0 else 0.0
    hi = float(beta.ppf(1 - (1 - level) / 2, survived + 0.5, tested - survived + 0.5)) if survived < tested else 1.0
    return [round(lo, 4), round(hi, 4)]


def tally(root: str | Path) -> dict:
    """Add up the lead records of every run under a directory (the run itself, or runs up to three levels below it).

    A run is a directory that holds ``run.json``; its records are ``context/lead-r<N>.json``.  A copy of a run
    counts once: runs are told apart by the id in ``run.json``.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise SwarmError(f"not a directory: {root.as_posix()}")
    runs: set[Path] = set()
    for depth in range(4):
        runs.update(p.parent for p in root.glob("*/" * depth + "run.json"))
    rows, skipped, seen = [], [], {}
    for run in sorted(runs):
        name = run.relative_to(root).as_posix() if run != root else run.name
        try:
            man = read_json(run / "run.json", default=None)
        except (OSError, ValueError):
            man = None
        man = man if isinstance(man, dict) else {}
        ident = (str(man.get("run_id") or ""), str(man.get("host_token_sha256") or "")) if (man.get("run_id") or man.get("host_token_sha256")) else ("", name)
        mine = []
        for f in sorted((run / "context").glob("lead-r*.json")):
            rel = f.relative_to(root).as_posix()
            d = _kept(f)
            if d is None:
                skipped.append({"file": rel, "why": "not a record: unreadable, misnamed, or a round that named no lead"})
                continue
            if (ident, d["round"]) in seen:
                skipped.append({"file": rel, "why": f"a copy of {seen[(ident, d['round'])]}"})
                continue
            seen[(ident, d["round"])] = rel
            mine.append(d)
        for d in followed_up(sorted(mine, key=lambda d: d["round"]), _public_gates(run) if mine else []):
            lead = _clean(d.get("lead"), 160) or f"(not worded: see the charters of {', '.join(d['without']) or 'the round'})"
            rows.append({"run": name, "round": d["round"], "lead": lead, "holders": d["holders"], "without": d["without"],
                         "outcome": d["outcome"], "detail": str(d.get("detail") or ""), "settled_in_round": d.get("settled_in_round"),
                         "winner": d.get("winner")})
    rows.sort(key=lambda x: (x["run"], x["round"]))
    counts = {o: sum(1 for x in rows if x["outcome"] == o) for o in OUTCOMES}
    tested = counts["survived"] + counts["failed_gate"] + counts["failed_selection"]
    runs_tested = len({x["run"] for x in rows if x["outcome"] != "unresolved"})
    why_not: dict[str, int] = {}
    for x in rows:
        if x["outcome"] == "unresolved":
            why_not[x["detail"] or "unknown"] = why_not.get(x["detail"] or "unknown", 0) + 1
    out: dict[str, Any] = {"root": root.as_posix(), "runs": len({x["run"] for x in rows}), "rounds_with_a_lead": len(rows), **counts,
                           "unresolved_why": dict(sorted(why_not.items())),
                           "settled_by_held_out_data": tested, "runs_with_a_settled_round": runs_tested,
                           "share_survived": round(counts["survived"] / tested, 4) if tested else None,
                           "share_survived_interval_90": interval(counts["survived"], tested), "rows": rows,
                           "not_counted": skipped}
    if not rows:
        out["reading"] = "no lead records under this directory"
    elif not tested:
        out["reading"] = f"{len(rows)} round(s) named a lead; held-out data settled none of them"
    else:
        lo, hi = out["share_survived_interval_90"]
        waiting = why_not.get("passed_selection_not_at_gate", 0)
        out["reading"] = (
            f"In {counts['survived']} of the {tested} round(s) that held-out data settled, the lead survived "
            f"({counts['failed_gate']} failed at the gate, {counts['failed_selection']} on the selection split); they come from "
            f"{runs_tested} run(s). {counts['unresolved']} more round(s) were not settled."
            + (f" In {waiting} of those the line passed the selection split and was not taken to the gate; leaving them out leans "
               "the count against leads." if waiting else "")
            + (" That is too few to call a rate." if (tested < ENOUGH or runs_tested < ENOUGH_RUNS) else
               f" If these rounds were independent, between {lo:.0%} and {hi:.0%} of such leads would survive (90% interval); rounds "
               "of one run, and runs of one problem, are not independent, so the true range is wider.")
            + " A lead that failed one test is not thereby false: one slice misses real gains too.")
    return out


def cli(args, _paths, _load_json_arg):
    if getattr(args, "lead_cmd", None) == "tally":
        # reads the records the host kept, which every seat can read as well: no authority is needed
        where = getattr(args, "dir", None)
        return tally(where if where else _paths(args).root)
    from .auth import authorize_host

    paths = _paths(args)
    authorize_host(paths, "lead save", token=getattr(args, "token", None), key=getattr(args, "key", None), round=args.round)
    thr = getattr(args, "threshold", None)
    out = save(paths, args.round, _load_json_arg(args), SAME_LINE if thr is None else thr, bool(getattr(args, "replace", False)))
    # --brief prints the four fields an orchestrator carries and none of the charters' wording
    return out["brief"] if getattr(args, "brief", False) else out
