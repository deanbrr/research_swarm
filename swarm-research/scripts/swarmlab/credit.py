"""Credit: which seats and groups actually moved the swarm forward.

The director reallocates seats between groups every round, and needs a signal
for it that cannot be gamed by volume.  The rule follows the Shapley credit of
"Recursive Collective Intelligence" (He et al., Section 4.3 and Appendix K.2),
whose experiment showed why the obvious alternatives fail: paying each agent
for its own success, or paying everyone the team's reward, both make agents
report more and worse claims and collapse the group's precision.  The three
properties that fix it are kept here:

* **A wrong claim is charged to its author.**  A refuted message costs its
  author a penalty, so volume is not free.
* **A duplicated finding is split between its reporters.**  Re-posting what
  someone else found halves its worth to each, which removes the reason to copy.
* **Credit flows along citations.**  A fraction ``beta`` of every positive
  share is passed to the authors of the messages it builds on, so the seat
  whose dead end or fact made a result possible is paid for it.

Each seat's final credit blends its own share with the mean (``alpha``), as in
the paper (alpha = 0.25, beta = 0.5).

What a message is worth before flow:

    verified evidence            1.0
    unverified evidence          0.25   (it exists and is backed, but unchecked)
    contested                    0.0
    refuted                     -1.0    (charged to the author)
    conjecture / question        0.0    (earns only through citation flow)
    the result behind a release +10.0   (shared by every seat that reported that candidate)
"""

from __future__ import annotations

from typing import Any

from .blackboard import Blackboard, EVIDENCE_KINDS
from .ledger import Ledger
from .paths import RunPaths
from .util import as_list, clip, id_number

ALPHA = 0.25
BETA = 0.5
VALUE = {"verified": 1.0, "unverified": 0.25, "contested": 0.0, "refuted": -1.0, "superseded": 0.1, "open": 0.0}
RELEASE_BONUS = 10.0
NON_SEAT_PREFIXES = ("host", "director", "consolidator", "skeptic", "verifier", "gatekeeper", "replicator", "framer")


def is_seat(author: str) -> bool:
    return bool(author) and not author.startswith(NON_SEAT_PREFIXES)


def compute_credit(paths: RunPaths, upto_round: int | None = None, alpha: float = ALPHA, beta: float = BETA) -> dict:
    bb = Blackboard(paths)
    ledger = Ledger(paths)
    msgs = [m for m in bb.all(refresh=True) if upto_round is None or int(m.get("round", 0)) <= upto_round]
    status = bb.status_map(msgs)
    by_id = {m["id"]: m for m in msgs}
    cited = bb.cited_by(msgs)

    # released candidate -> the number of the gate's announcement on the blackboard.  Messages are numbered in the
    # order they were stored, so "existed when the gate decided" means a smaller number than that announcement.
    # (Timestamps have one-second resolution: a report posted in the same second as the gate would pass for earlier.)
    announced = {r: id_number(m["id"]) for m in msgs if m.get("kind") == "gate" for r in as_list(m.get("refs")) if str(r).startswith("G")}
    release_mark: dict[str, float] = {}
    for g in ledger.gates():
        if g.get("decision") == "released" and (upto_round is None or int(g.get("round", 0)) <= upto_round):
            release_mark.setdefault(g["champion_after"], announced.get(g["id"], float("inf")))
    released = set(release_mark)

    # ---- base value of each contribution
    base: dict[str, float] = {}
    for m in msgs:
        kind = m.get("kind")
        if not is_seat(m.get("author", "")):
            continue
        if kind in EVIDENCE_KINDS:
            base[m["id"]] = VALUE.get(status[m["id"]], 0.0)
        elif kind in ("conjecture", "question"):
            base[m["id"]] = 0.0

    # ---- a finding reported several times is split among its reporters
    by_candidate: dict[tuple[str, str], list[str]] = {}
    for mid, v in base.items():
        m = by_id[mid]
        ev = m.get("evidence") or {}
        if m.get("kind") == "result" and ev.get("cand_id") and v > 0:
            by_candidate.setdefault((ev["cand_id"], str(ev.get("split"))), []).append(mid)
    duplicates = 0
    for group in by_candidate.values():
        if len(group) > 1:
            duplicates += len(group) - 1
            # the finding is worth what its best report is worth, split among the reports; a report never gets
            # more than it would have earned alone (an unverified copy of a verified result is still unverified)
            share = max(base[g] for g in group) / len(group)
            for g in group:
                base[g] = min(base[g], share)

    # ---- the release bonus goes to whoever reported the released candidate
    for cand in released:
        # only reports that existed when the gate decided: scoring an already-released champion afterwards finds nothing
        reporters = [mid for mid in base
                     if by_id[mid].get("kind") == "result" and (by_id[mid].get("evidence") or {}).get("cand_id") == cand
                     and status[mid] != "refuted" and id_number(mid) < release_mark.get(cand, float("inf"))]
        for mid in reporters:
            base[mid] += RELEASE_BONUS / len(reporters)

    # ---- flow beta of every positive share upstream along citations
    value = dict(base)
    flow_in: dict[str, float] = {mid: 0.0 for mid in base}
    flow_out: dict[str, float] = {mid: 0.0 for mid in base}
    for mid in sorted(base, key=id_number, reverse=True):  # refs always point to older ids
        upstream = [r for r in as_list(by_id[mid].get("refs")) if r in base and r != mid and status[r] != "refuted"]
        if value[mid] <= 0 or not upstream:
            continue
        passed = beta * value[mid]
        value[mid] -= passed
        flow_out[mid] = passed
        for r in upstream:
            value[r] += passed / len(upstream)
            flow_in[r] += passed / len(upstream)

    # ---- per seat
    seats: dict[str, dict[str, Any]] = {}
    for mid, v in value.items():
        m = by_id[mid]
        s = seats.setdefault(m["author"], {
            "seat": m["author"], "group": m.get("channel"), "messages": 0, "verified": 0, "unverified": 0, "refuted": 0,
            "cited_by_others": 0, "own_share": 0.0, "flow_in": 0.0, "flow_out": 0.0,
        })
        s["messages"] += 1
        st = status[mid]
        if st in ("verified", "unverified", "refuted"):
            s[st] += 1
        s["cited_by_others"] += sum(1 for c in cited.get(mid, []) if by_id.get(c, {}).get("author") != m["author"])
        s["own_share"] += v
        s["flow_in"] += flow_in[mid]
        s["flow_out"] += flow_out[mid]
    mean_share = (sum(s["own_share"] for s in seats.values()) / len(seats)) if seats else 0.0
    for s in seats.values():
        s["credit"] = round(alpha * mean_share + (1.0 - alpha) * s["own_share"], 4)
        for k in ("own_share", "flow_in", "flow_out"):
            s[k] = round(s[k], 4)

    groups: dict[str, dict[str, Any]] = {}
    for s in seats.values():
        g = groups.setdefault(s["group"], {"group": s["group"], "seats": 0, "credit": 0.0, "verified": 0, "refuted": 0, "messages": 0})
        g["seats"] += 1
        for k in ("credit", "verified", "refuted", "messages"):
            g[k] += s[k]
    for g in groups.values():
        g["credit"] = round(g["credit"], 4)
        g["credit_per_seat"] = round(g["credit"] / g["seats"], 4) if g["seats"] else 0.0
        g["precision"] = round(g["verified"] / (g["verified"] + g["refuted"]), 3) if (g["verified"] + g["refuted"]) else None

    top = sorted(value.items(), key=lambda kv: kv[1], reverse=True)[:10]
    return {
        "upto_round": upto_round, "alpha": alpha, "beta": beta,
        "seats": sorted(seats.values(), key=lambda s: s["credit"], reverse=True),
        "groups": sorted(groups.values(), key=lambda g: g["credit"], reverse=True),
        "most_valuable_messages": [
            {"id": mid, "value": round(v, 3), "kind": by_id[mid]["kind"], "group": by_id[mid].get("channel"),
             "status": status[mid], "subtask": clip(by_id[mid].get("subtask", ""), 120)}
            for mid, v in top if v > 0
        ],
        "duplicated_findings": duplicates,
        "released_candidates": sorted(released),
        "note": "Credit ranks contribution to verified, cited and released evidence; it is an allocation signal, not a measure of truth.",
    }


def suggest_allocation(credit: dict, total_seats: int, min_per_group: int = 1, explore_share: float = 0.25) -> dict[str, int]:
    """Seats per group for the next round: proportional to credit, with a floor.

    ``explore_share`` of the seats is spread evenly regardless of credit, so a
    line that has not paid off yet is thinned, not starved (the diversity floor).
    """
    groups = [g["group"] for g in credit.get("groups", [])]
    if not groups:
        return {}
    weights = {g["group"]: max(g["credit"], 0.0) for g in credit["groups"]}
    total_w = sum(weights.values())
    n = len(groups)
    total_seats = max(int(total_seats), n * min_per_group)
    # every group gets its floor; the remaining seats are shared by ideal quota, largest remainder first,
    # so the result always adds up to exactly total_seats
    spare = total_seats - n * min_per_group
    even = explore_share / n
    ideal = {g: spare * (even + (1 - explore_share) * (weights[g] / total_w if total_w > 0 else 1.0 / n)) for g in groups}
    out = {g: min_per_group + int(ideal[g]) for g in groups}
    left = total_seats - sum(out.values())
    for g in sorted(groups, key=lambda g: (ideal[g] - int(ideal[g]), weights[g]), reverse=True):
        if left <= 0:
            break
        out[g] += 1
        left -= 1
    return out


def cli(args, _paths, _load_json_arg):
    paths = _paths(args)
    credit = compute_credit(paths, getattr(args, "round", None))
    total = sum(g["seats"] for g in credit["groups"])
    credit["suggested_allocation_same_total"] = suggest_allocation(credit, total) if total else {}
    return credit
