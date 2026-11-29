"""The panel: how a run without an evaluator ends.

A problem in the judgment regime has no executable check, so nothing can be certified.  What the swarm
can still do is the careful version of asking several people: findings pooled from groups that worked
apart go on a ballot without their authors, each with the strongest challenge it faced, and judges who
saw none of the earlier work say which three they would act on and which one they trust least.

This module does the two things that must not be done by eye: it deals the ballot to each table in a
different order, so that no finding is always read first, and it counts the votes.

A ballot is a list of findings:

    {"id": "F1", "text": "...", "teams": 2, "challenge": "...", "challenge_verdict": "stands", "gap": false}

``teams`` is the number of groups that reached the finding independently.  ``gap`` marks a finding that
is itself a gap: something several groups or challengers said could not be checked.

A vote is one judge's answer:

    {"judge": "judge.1.2", "seat": "the person who carries the risk", "table": 1,
     "top": ["F3", "F1", "F7"], "least_trusted": "F2", "needs": "one sentence"}

The ranking is by points (3, 2, 1 for a judge's first, second and third), then by fewer "least trusted"
votes, then by more teams, then by ballot order.  It is a ranking of findings to verify.  It is not proof.
"""
from __future__ import annotations

import re
from typing import Any

from .util import SwarmError

POINTS = (3, 2, 1)
VERDICTS = ("stands", "weakened", "falls", "not challenged")
MAX_BALLOT = 15
FINDING_ID = re.compile(r"^F[1-9][0-9]?$")
LIMITS = [
    "Every team, challenger and judge is the same model. They share its blind spots, so agreement between them is weaker "
    "evidence than agreement between independent people. Read the ranking as the order in which to verify the findings, not as proof.",
    "A source can be cited for something it does not say. Check the sources yourself before acting on a finding.",
    "The panel ranks findings. The decision belongs to the person who asked.",
]


def check_ballot(ballot: Any) -> list[dict]:
    """Return the ballot with every field in its place, or raise naming every problem."""
    if not isinstance(ballot, list) or not ballot:
        raise SwarmError("a ballot is a non-empty list of findings")
    problems: list[str] = []
    out: list[dict] = []
    seen: set[str] = set()
    for i, f in enumerate(ballot, 1):
        if not isinstance(f, dict):
            problems.append(f"entry {i} is not an object")
            continue
        fid, text = f.get("id"), f.get("text")
        if not isinstance(fid, str) or not FINDING_ID.match(fid):
            problems.append(f"entry {i}: id must be F1, F2, ...; got {fid!r}")
            continue
        if fid in seen:
            problems.append(f"{fid} appears twice")
        seen.add(fid)
        if not isinstance(text, str) or len(text.strip()) < 12:
            problems.append(f"{fid}: text must be a full sentence")
        teams = f.get("teams", 0)
        if isinstance(teams, bool) or not isinstance(teams, int) or teams < 0:
            problems.append(f"{fid}: teams is the number of groups that reached it (0 or more); got {teams!r}")
            teams = 0
        verdict = f.get("challenge_verdict") or "not challenged"
        if verdict not in VERDICTS:
            problems.append(f"{fid}: challenge_verdict is one of {', '.join(VERDICTS)}; got {verdict!r}")
        out.append({"id": fid, "text": str(text or "").strip(), "teams": teams, "challenge": str(f.get("challenge") or "").strip(),
                    "challenge_verdict": verdict, "gap": bool(f.get("gap"))})
    if len(out) > MAX_BALLOT:
        problems.append(f"a ballot holds at most {MAX_BALLOT} findings; got {len(out)}")
    if problems:
        raise SwarmError("the ballot is not valid", problems=problems)
    return out


def deal(ids: list[str], tables: int) -> list[list[str]]:
    """The order in which each table reads the ballot: the same circle, started at evenly spaced places."""
    n = len(ids)
    try:
        k = int(tables)
    except (TypeError, ValueError):
        raise SwarmError(f"tables is a whole number from 1 up; got {tables!r}") from None
    if n == 0 or k < 1:
        raise SwarmError("dealing needs at least one finding and one table")
    return [ids[(t * n) // k:] + ids[:(t * n) // k] for t in range(k)]


def tally(ballot: Any, votes: Any) -> dict:
    """Count the votes.  A vote that names something not on the ballot loses that entry, and the result says so."""
    findings = check_ballot(ballot)
    if not isinstance(votes, list):
        raise SwarmError("votes is a list with one entry per judge")
    order = {f["id"]: i for i, f in enumerate(findings)}
    score = {f["id"]: {"points": 0, "named_by": 0, "firsts": 0, "least_trusted": 0} for f in findings}
    problems: list[str] = []
    needs: list[dict] = []
    tables: set[Any] = set()
    counted = 0
    for i, v in enumerate(votes, 1):
        if not isinstance(v, dict):
            problems.append(f"vote {i} is not an object and was not counted")
            continue
        who = str(v.get("judge") or f"judge {i}")
        top = v.get("top") if isinstance(v.get("top"), list) else []
        used: list[str] = []
        for fid in top:
            if not isinstance(fid, str) or fid not in order:
                problems.append(f"{who}: {fid!r} is not on the ballot and was dropped")
            elif fid in used:
                problems.append(f"{who}: {fid} named twice; counted once")
            elif len(used) < len(POINTS):
                used.append(fid)
            else:
                problems.append(f"{who}: more than {len(POINTS)} findings named; {fid} was dropped")
        for place, fid in enumerate(used):
            score[fid]["points"] += POINTS[place]
            score[fid]["named_by"] += 1
            score[fid]["firsts"] += 1 if place == 0 else 0
        least = v.get("least_trusted")
        if isinstance(least, str) and least in order:
            score[least]["least_trusted"] += 1
        elif least not in (None, ""):
            problems.append(f"{who}: least trusted {least!r} is not on the ballot and was dropped")
        if str(v.get("needs") or "").strip():
            needs.append({"judge": who, "seat": str(v.get("seat") or ""), "needs": str(v.get("needs")).strip()[:600]})
        if v.get("table") is not None:
            tables.add(v.get("table"))
        counted += 1
    rows = [dict(f, **score[f["id"]]) for f in findings]
    rows.sort(key=lambda r: (-r["points"], r["least_trusted"], -r["teams"], order[r["id"]]))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return {
        "findings": rows, "ranking": [r["id"] for r in rows], "judges": counted, "tables": len(tables) or (1 if counted else 0),
        "points_per_judge": list(POINTS), "unranked": [r["id"] for r in rows if r["points"] == 0],
        "needs": needs, "problems": problems, "limits": list(LIMITS),
        "rule": "points 3, 2, 1 for a judge's first, second and third; ties go to fewer least-trusted votes, then to more teams",
    }
