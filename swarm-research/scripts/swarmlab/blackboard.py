"""The evidence blackboard: how agents of a swarm talk to each other.

This is the channel through which a discovery in one group changes what another
group does next.  Its rules are taken from what was measured in "Recursive
Collective Intelligence" (He et al., arXiv:2611.32606) rather than from taste:

* **Evidence, not arguments.**  Groups that forwarded facts beat every
  selection rule over independent agents; groups that exchanged conclusions and
  reasons did not, because readers adopt a confident conclusion in place of the
  facts they lack.  So a message here is a small typed record whose claim must
  be backed by something a third party can re-run or re-read, and the *host*
  checks that backing at publish time (the paper's host rejected every
  forwarded line that was not a real fact).  For evaluator results the host
  goes further and writes the numbers itself from the ledger, so a score can
  never be mis-stated or invented.
* **Append-only, addressable, cited.**  A message gets the next address and is
  never edited or deleted; references must exist and the rationale must name
  each one and say what it contributes.  References therefore form a DAG that
  is the provenance record of every later result.
* **Ranked by use.**  Search is BM25 relevance plus a citation weight
  (w <- w + 0.3(1-w) per citing message, decaying each round), so findings other
  agents actually built on surface first.  Authors stay hidden from readers, so
  nothing is believed because of who said it (a ``question`` shows who asked,
  because the answer has to reach that seat).
* **Attention is scarce.**  Every full read is logged and capped per seat and
  stage.  Reading is coordination cost; the log is also lineage (what a seat
  had seen when it produced a result).
* **First drafts are independent.**  In the first stage of a round (stage id
  ``r<N>e1``) ``search`` leaves out and ``read`` refuses the round-N messages of
  other exploring seats, and a seat that posts what a same-round peer already
  posted, without recorded contact with it, is stored as an independent
  replication instead of being handed the peer's text.

* **Numbers are quoted, not retold.**  A fact or dead end backed by an output
  file must quote the lines of that file it rests on, and the host checks each
  quote is in the file as whole tokens: a quote may not drop a sign, digits or
  an exponent (the paper's document board accepted a digest only when every
  quote was verbatim from a document the poster had opened itself).
* **The host reads only where seats may read.**  An artifact or ``file:``
  reference must lie inside the run directory and outside ``<run>/.host``;
  anything else is refused before the file is opened, with one fixed reason, so
  the quote check cannot be used to probe files a seat is not meant to see.

Status is never stored: it is derived from the ``verdict`` messages that point
at a message, so a refutation is itself an auditable, citable record.  It is
not a tally: one standing refutation keeps a message from being ``verified``
whatever other reviewers say (see ``derive_status``).  Whether an author had
actually been shown a message it cites is recorded too (``provenance``):
existing is not the same as having been read.

What the host does not check: that a quoted line means what the message says,
that an evaluation cited by a reviewer shows what the verdict claims, and that
a stage id passed to ``search`` or ``read`` is the stage the caller is really
in.  Those are for reviewers and for the orchestrator.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

from .paths import RunPaths
from .textindex import BM25, jaccard, tokenize
from .util import (SwarmError, append_record, as_list, clip, id_number, load_record, load_records, now_iso,
                   sha256_bytes, sha256_file)

SCHEMA = "swarm-msg/1"

# kind -> what backs the claim
KINDS: dict[str, str] = {
    "result": "a candidate scored by the frozen evaluator (evidence.eval_id; the host fills in the numbers)",
    "fact": "a reproducible observation about the data or problem (evidence.eval_id, or evidence.artifact = a text file in the run "
            "directory with evidence.quotes [+command], or a cited message)",
    "dead_end": "an approach that was tried and failed, with the evidence that it failed (eval_id, or a text artifact with quotes)",
    "method": "a reusable component other seats can call (evidence.artifact = path to code inside the run directory)",
    "source": "external knowledge: evidence.url plus a verbatim evidence.quote",
    "conjecture": "an untested hypothesis (needs confidence in (0,1); quarantined from fact searches)",
    "question": "a request for something another seat or group could supply",
    "verdict": "the outcome of checking exactly one other message (target, verdict, lens; 'refuted' needs evidence.eval_id or a "
               "quoted artifact)",
    "digest": "the consolidated shared context released for a round (consolidator only)",
    "charter": "a group's instructions for a round (director only)",
    "gate": "a release decision (host only)",
}

EVIDENCE_KINDS = {"result", "fact", "dead_end", "method", "source"}
OPEN_KINDS = {"conjecture", "question"}
VERDICTS = {"verified", "refuted", "inconclusive"}
RESTRICTED_AUTHORS = {"digest": ("consolidator",), "charter": ("director",), "gate": ("host",)}
VERDICT_AUTHORS = ("skeptic", "verifier", "host", "replicator", "gatekeeper", "consolidator")

LIMITS = {"subtask": 300, "result": 2400, "rationale": 1500, "refs": 32, "quote_min": 30, "tags": 12,
          "artifact_quotes": 8, "artifact_quote_min": 6, "artifact_quote_max": 300, "artifact_text_bytes": 20_000_000,
          "round_max": 100_000, "ref_chars": 2000, "path_chars": 1024, "url_chars": 2000, "lineage": 32}
BROADCAST_KINDS = {"digest", "charter", "gate"}  # delivered to every seat by the orchestrator
DUPLICATE_JACCARD = 0.82
CITE_GAIN = 0.3  # paper, Appendix H
DEFAULT_DECAY = 0.9  # per round (the paper decays 0.98 per fine-grained step)

# Record ids: a letter and 1-18 ASCII digits.  The bound keeps int() on an id safe (Python refuses to convert
# digit strings longer than 4300 characters), and no store ever reaches 18 digits.
_REF_RE = re.compile(r"^(M|E|G)[0-9]{1,18}$")
# a record id standing as a token of its own in running text: not inside a longer word, number or id
_ID_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([MEG])([0-9]{1,18})(?![A-Za-z0-9_])")
_EVAL_ID_RE = re.compile(r"^E[0-9]{1,18}$")
# a seat id ("A.2", "I.12") or a role id ("director", "host.verify", "skeptic.source-check")
_AUTHOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}(?:\.[A-Za-z0-9][A-Za-z0-9_-]{0,31}){0,2}$")
_CHANNEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")


def _json_type(value: Any) -> str:
    """What a JSON value is, in the words of a rejection reason."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, (list, tuple)):
        return "a list"
    if isinstance(value, dict):
        return "an object"
    return type(value).__name__


def _has_control_chars(text: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 for c in text)


def _holds_unstorable_text(value: Any) -> bool:
    """True when a JSON value holds a string that cannot be written as UTF-8 (a lone surrogate, ``"\\ud800"``).

    Such a string passes ``json.loads`` and would fail only when the record is written, with a traceback and an
    empty temporary file left in the store; it is refused before anything else looks at the draft.
    """
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            try:
                v.encode("utf-8")
            except UnicodeEncodeError:
                return True
        elif isinstance(v, dict):
            stack.extend(v.keys())
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
    return False


def _is_host(author: Any) -> bool:
    """True for the host's ids: ``host`` and ``host.<part>`` (``host.verify``).  Not for ``hostile.1`` or ``hosts``.

    The same test as ``auth.check_seat_key``, which refuses these ids to seats in a run with seat keys.
    """
    return isinstance(author, str) and author.split(".")[0] == "host"


# --------------------------------------------------------------------------- store


class Blackboard:
    def __init__(self, paths: RunPaths) -> None:
        self.paths = paths
        self._cache: list[dict] | None = None

    # ---- raw access
    def all(self, refresh: bool = False) -> list[dict]:
        if self._cache is None or refresh:
            self._cache = load_records(self.paths.msgs, "M")
        return self._cache

    def get(self, msg_id: str) -> dict | None:
        return load_record(self.paths.msgs, msg_id)

    # ---- derived views
    def verdicts_by_target(self, msgs: list[dict] | None = None) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for m in msgs if msgs is not None else self.all():
            if m.get("kind") == "verdict" and m.get("target"):
                out.setdefault(m["target"], []).append(m)
        return out

    def status_map(self, msgs: list[dict] | None = None) -> dict[str, str]:
        """Status of every message (see ``derive_status``).

        A message counts as superseded only when an evidence-bearing message BY THE SAME AUTHOR names it in
        ``supersedes``.  ``post`` refuses any other supersession; the rule is applied here as well so that a
        board written before that rule, or by another writer, cannot remove someone else's message this way.
        """
        msgs = msgs if msgs is not None else self.all()
        verdicts = self.verdicts_by_target(msgs)
        by_id = {m["id"]: m for m in msgs}
        superseded: set[str] = set()
        for m in msgs:
            if m.get("kind") not in EVIDENCE_KINDS:
                continue
            for s in as_list(m.get("supersedes")):
                old = by_id.get(s) if isinstance(s, str) else None
                if old is not None and s != m["id"] and old.get("author") == m.get("author"):
                    superseded.add(s)
        return {m["id"]: derive_status(m, verdicts.get(m["id"], []), m["id"] in superseded) for m in msgs}

    def cited_by(self, msgs: list[dict] | None = None) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for m in msgs if msgs is not None else self.all():
            if m.get("kind") in ("verdict", "gate"):
                continue  # being checked or announced is not being built upon
            for r in as_list(m.get("refs")):
                if isinstance(r, str) and r.startswith("M"):
                    out.setdefault(r, []).append(m["id"])
        return out

    def citation_weights(self, msgs: list[dict] | None = None, decay: float = DEFAULT_DECAY) -> dict[str, float]:
        """w <- w + 0.3(1-w) per citing message; w <- decay*w at each round boundary.

        A message's weight starts at 0 in its own round, gains for every later message that cites it (verdicts
        do not count) and decays once per round up to the latest round on the board.  Citations dated before the
        round of the message they cite are not counted.  ``decay`` is clamped to [0, 1].

        The cost grows with the number of citations and not with the round numbers: a stretch of rounds without
        a citation is applied as one power of ``decay``.  (Stepping through every round up to the largest round
        number on the board made a single message with round 30000000 turn each search into a 40-second one.)
        """
        msgs = msgs if msgs is not None else self.all()
        if not msgs:
            return {}
        decay = min(1.0, max(0.0, float(decay)))
        by_id = {m["id"]: m for m in msgs}
        citing_rounds: dict[str, list[int]] = {}
        for m in msgs:
            if m.get("kind") == "verdict":
                continue  # being checked is not being built upon
            for r in as_list(m.get("refs")):
                if isinstance(r, str) and r in by_id and r != m["id"]:
                    citing_rounds.setdefault(r, []).append(_round_of(m))
        last_round = max(_round_of(m) for m in msgs)
        weights: dict[str, float] = {}
        for mid, rounds in citing_rounds.items():
            start = _round_of(by_id[mid])
            counts: dict[int, int] = {}
            for r in rounds:
                if start <= r <= last_round:
                    counts[r] = counts.get(r, 0) + 1
            w, at = 0.0, start
            for r in sorted(counts):
                w *= decay ** (r - at)
                for _ in range(counts[r]):
                    w += CITE_GAIN * (1.0 - w)
                at = r
            weights[mid] = w * decay ** (last_round - at)
        return weights

    # ---- publishing
    def post(self, draft: dict, ledger_lookup=None, allow_duplicate: bool = False, audit=None) -> dict:
        """Validate and publish one message.  Returns the stored record.

        ``ledger_lookup(eval_id) -> eval record | None`` lets the host verify and
        fill in evaluator-backed evidence.

        ``audit(event: dict)`` is called for every evidence path of the draft that points outside the area
        evidence may live in (outside the run directory, or inside ``<run>/.host``).  Such a draft is rejected
        and nothing is written to the board; the callback is how the attempt gets recorded.  Without a
        callback the attempt leaves no trace.

        Duplicates.  A draft that nearly repeats an existing message of the same kind is refused, and the reply
        names that message, with one exception: when every message it repeats was posted in the same round by
        ANOTHER exploring seat and the read log holds no read or search hit of it for the draft's author, the
        draft is stored as an independent replication.  Its record gets ``replicates`` (the id of the earliest
        such message) and the reply carries nothing of the other message.  "No recorded contact" is what the
        read log says; a seat that read the board's files directly is not detected here.
        """
        msgs = self.all(refresh=True)
        clean, warnings = validate(draft, self.paths, msgs, ledger_lookup, audit)
        dups = [] if allow_duplicate else find_duplicates(clean, msgs)
        if dups:
            # A seat that arrives at a finding a peer posted in the same round, without any recorded contact with the
            # peer's message, has replicated it independently: that is evidence, and handing it the peer's text here
            # would end its independence.  Every other duplicate is refused as before.
            seen = set().union(*self.contacts(clean["author"]))
            known = [d for d in dups if not (
                is_exploring_seat(clean["author"]) and is_exploring_seat(d.get("author")) and d.get("author") != clean["author"]
                and _round_of(d) == clean["round"] and d["id"] not in seen)]
            if known:
                dup = known[0]
                raise SwarmError(
                    "duplicate of an existing message: cite and extend it instead of re-posting "
                    "(pass allow_duplicate only if this is genuinely an independent replication; credit is split)",
                    duplicate_of=dup["id"], duplicate_subtask=dup.get("subtask"), duplicate_result=clip(dup.get("result", ""), 240),
                )
            clean["replicates"] = min(dups, key=lambda d: id_number(d["id"]))["id"]

        prov = self.provenance(clean["author"], [r for r in clean["refs"] if r.startswith("M")], msgs)
        if prov:
            clean["provenance"] = prov
            unseen = [r for r, how in prov.items() if how == "unseen"]
            if unseen:
                warnings.append(f"cited without a recorded read or search hit: {', '.join(unseen)} "
                                "(allowed, but flagged in the provenance report)")

        def build(rec_id: str) -> dict:
            rec = {"schema": SCHEMA, "id": rec_id, "ts": now_iso()}
            rec.update(clean)
            return rec

        stored = append_record(self.paths.msgs, "M", build)
        self._cache = None
        if warnings:
            stored = dict(stored)
            stored["_warnings"] = warnings
        return stored

    def contacts(self, seat: str) -> tuple[set[str], set[str]]:
        """What the read log holds for ``seat``: (ids it read in full, ids a search showed it as headers)."""
        read: set[str] = set()
        shown: set[str] = set()
        for r in load_records(self.paths.reads, "R"):
            if r.get("seat") != seat:
                continue
            (shown if r.get("mode") == "shown" else read).update(i for i in as_list(r.get("ids")) if isinstance(i, str))
        return read, shown

    def provenance(self, author: str, refs: list[str], msgs: list[dict]) -> dict[str, str]:
        """How ``author`` came to know each cited message: own | read | shown | role | broadcast | digest | unseen.

        ``role`` marks a citation by a coordination role (host, director, consolidator, gatekeeper).  Reading the
        whole board is their job and they do it through ``bb dump``, which is not a budgeted read, so an
        unlogged citation by one of them says nothing about the lineage.  ``unseen`` is reserved for seats and
        reviewers that cite something they have no recorded contact with.
        """
        if not refs:
            return {}
        coordinator = str(author).split(".")[0] in ("host", "director", "consolidator", "gatekeeper")
        by_id = {m["id"]: m for m in msgs}
        read, shown = self.contacts(author)
        in_digest = {x for m in msgs if m.get("kind") == "digest" for x in as_list(m.get("refs"))}
        out: dict[str, str] = {}
        for ref in refs:
            m = by_id.get(ref)
            if m is None:
                continue
            if m.get("author") == author:
                out[ref] = "own"
            elif ref in read:
                out[ref] = "read"
            elif ref in shown:
                out[ref] = "shown"
            elif coordinator:
                out[ref] = "role"
            elif m.get("kind") in BROADCAST_KINDS:
                out[ref] = "broadcast"
            elif ref in in_digest:
                out[ref] = "digest"
            else:
                out[ref] = "unseen"
        return out

    # ---- reading
    def search(
        self,
        query: str = "",
        k: int = 8,
        kinds: Iterable[str] | None = None,
        channel: str | None = None,
        since: str | None = None,
        rounds: Iterable[int] | None = None,
        statuses: Iterable[str] | None = None,
        include_open: bool = False,
        include_refuted: bool = False,
        exclude_author: str | None = None,
        decay: float = DEFAULT_DECAY,
        seat: str | None = None,
        stage: str | None = None,
    ) -> list[dict]:
        """Headers of the best-matching messages (BM25 relevance plus citation weight), at most ``k``.

        Blind stage.  When ``seat`` is given and ``stage`` is the first stage of a round (``r<N>e1``), messages
        of round N written by OTHER exploring seats are left out, so a seat drafting blind is not shown its
        peers' same-round findings.  Messages by scouts, the director, the host, the consolidator and other
        roles, the seat's own messages and everything from other rounds stay visible.  The stage id is the
        caller's own statement: a search made without a seat, or under another stage id, is not filtered.
        """
        blind = blind_round(stage) if seat else None
        msgs = self.all(refresh=True)
        status = self.status_map(msgs)
        cited = self.cited_by(msgs)
        weights = self.citation_weights(msgs, decay)
        kinds = set(kinds) if kinds else None
        rounds = set(int(r) for r in rounds) if rounds else None
        statuses = set(statuses) if statuses else None
        since_n = id_number(since) if since else 0

        pool: list[dict] = []
        for m in msgs:
            kind = m.get("kind")
            st = status[m["id"]]
            if kinds is not None:
                if kind not in kinds:
                    continue
            else:
                if kind in ("verdict", "gate", "charter"):
                    continue
                if kind in OPEN_KINDS and not include_open:
                    continue
            if statuses is not None:
                if st not in statuses:
                    continue
            elif st in ("refuted", "superseded") and not include_refuted:
                continue
            if channel and m.get("channel") != channel:
                continue
            if rounds is not None and _round_of(m) not in rounds:
                continue
            if since_n and id_number(m["id"]) <= since_n:
                continue
            if exclude_author and m.get("author") == exclude_author:
                continue
            if blind is not None and _hidden_in_blind_stage(m, seat, blind):
                continue
            pool.append(m)

        q = tokenize(query or "")
        if q and pool:
            bm = BM25([_doc_tokens(m) for m in pool])
            rel = bm.scores(q)
            top = max(rel) if rel else 0.0
            ranked = [
                (weights.get(m["id"], 0.0) + (r / top if top > 0 else 0.0), -id_number(m["id"]), m)
                for m, r in zip(pool, rel)
                if r > 0
            ]
            # relevance + use, ties to the OLDER message (larger -id first)
            ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
            chosen = [m for _, _, m in ranked[:k]]
        else:
            # no query: newest first, most-used first within that
            chosen = sorted(pool, key=lambda m: (id_number(m["id"])), reverse=True)[:k]
        if seat and chosen:  # a header is enough to cite from, so being shown one is lineage
            ids = [m["id"] for m in chosen if m.get("author") != seat]
            if ids:
                append_record(self.paths.reads, "R", lambda rid: {
                    "id": rid, "ts": now_iso(), "seat": seat, "stage": stage, "mode": "shown", "ids": ids,
                    "query": clip(query or "", 120)})
        return [header(m, status[m["id"]], cited.get(m["id"], []), weights.get(m["id"], 0.0)) for m in chosen]

    def read(self, ids: Iterable[str], seat: str, stage: str, budget: int | None = None, round_no: int | None = None) -> dict:
        """Full text of up to 8 messages; logged, and capped by the reading budget.

        Blind stage.  When ``stage`` is the first stage of a round (``r<N>e1``), a request that includes a
        message of round N written by another exploring seat is refused as a whole, with the ids concerned;
        nothing is logged or charged.  The same messages can be read from the exchange stage on.
        """
        ids = [i for i in dict.fromkeys(ids) if i]
        if not ids:
            raise SwarmError("no message ids given")
        if len(ids) > 8:
            raise SwarmError("read at most 8 messages per call")
        msgs = self.all(refresh=True)
        by_id = {m["id"]: m for m in msgs}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SwarmError("unknown message ids", missing=missing)
        blind = blind_round(stage)
        if blind is not None:
            hidden = [i for i in ids if _hidden_in_blind_stage(by_id[i], seat, blind)]
            if hidden:
                raise SwarmError(
                    f"blind draft stage ({stage}): messages that other seats posted in round {blind} cannot be read until "
                    "the exchange stage. Draft from your charter, the digest and earlier rounds; ask again without these ids",
                    not_readable_yet=hidden, readable_from=f"r{blind}e2")

        prior = [r for r in load_records(self.paths.reads, "R")
                 if r.get("seat") == seat and r.get("stage") == stage and r.get("mode", "read") == "read"]
        already = {i for r in prior for i in r.get("ids", [])}
        own = {i for i in ids if by_id[i].get("author") == seat}
        fresh = [i for i in ids if i not in already and i not in own]  # re-reads and own messages are free
        used = len({i for i in already if by_id.get(i, {}).get("author") != seat})
        if budget is not None and used + len(fresh) > budget:
            raise SwarmError(
                "reading budget exhausted for this stage: decide from headers (bb search) which messages matter most",
                budget=budget, used=used, requested_new=len(fresh), remaining=max(0, budget - used),
            )
        if fresh:
            append_record(
                self.paths.reads, "R",
                lambda rid: {"id": rid, "ts": now_iso(), "seat": seat, "stage": stage, "round": round_no, "mode": "read", "ids": fresh},
            )
        status = self.status_map(msgs)
        cited = self.cited_by(msgs)
        verdicts = self.verdicts_by_target(msgs)
        out = []
        for i in ids:
            m = by_id[i]
            out.append(full_view(m, status[i], cited.get(i, []), verdicts.get(i, [])))
        return {
            "messages": out,
            "reading_budget": None if budget is None else {"budget": budget, "used": used + len(fresh), "remaining": max(0, budget - used - len(fresh))},
        }

    def thread(self, msg_id: str, max_nodes: int = 200, seat: str | None = None, stage: str | None = None) -> dict:
        """Everything upstream of a message: its provenance sub-DAG.

        Called without ``seat`` and ``stage`` it shows every node.  When both are given and ``stage`` is a blind
        stage ``r<N>e1``, the round-N messages of other exploring seats are withheld as in ``read``: asking for
        one as the root is refused, and one met upstream appears as ``{"id": ..., "withheld": "blind stage"}``.
        """
        msgs = self.all(refresh=True)
        by_id = {m["id"]: m for m in msgs}
        if msg_id not in by_id:
            raise SwarmError(f"unknown message id {msg_id}")
        blind = blind_round(stage) if seat else None
        if blind is not None and _hidden_in_blind_stage(by_id[msg_id], seat, blind):
            raise SwarmError(
                f"blind draft stage ({stage}): messages that other seats posted in round {blind} cannot be read until "
                "the exchange stage", not_readable_yet=[msg_id], readable_from=f"r{blind}e2")
        status = self.status_map(msgs)
        seen: dict[str, dict] = {}
        edges: list[list[str]] = []
        frontier = [msg_id]
        while frontier and len(seen) < max_nodes:
            cur = frontier.pop(0)
            if cur in seen or cur not in by_id:
                continue
            m = by_id[cur]
            if blind is not None and _hidden_in_blind_stage(m, seat, blind):
                seen[cur] = {"id": cur, "withheld": "blind stage"}
                continue
            seen[cur] = {
                "id": cur, "kind": m.get("kind"), "round": m.get("round"), "channel": m.get("channel"),
                "author": m.get("author"), "status": status[cur], "subtask": m.get("subtask"),
                "result": clip(m.get("result", ""), 200), "evidence": _evidence_summary(m),
            }
            for r in as_list(m.get("refs")):
                edges.append([cur, r])
                if isinstance(r, str) and r.startswith("M"):
                    frontier.append(r)
        return {"root": msg_id, "nodes": list(seen.values()), "edges": edges, "truncated": bool(frontier)}


# -------------------------------------------------------------------- seats and stages

ROLE_IDS = frozenset({"host", "director", "consolidator", "skeptic", "verifier", "gatekeeper", "replicator", "framer",
                      "scout", "scribe", "redteam", "synthesist", "judge"})
_SEAT_RE = re.compile(r"^([A-Za-z0-9]+)\.([0-9]+)$")
_BLIND_STAGE_RE = re.compile(r"^r([0-9]{1,9})e0*1$", re.IGNORECASE)


def is_exploring_seat(author: Any) -> bool:
    """True for the id of an exploring seat: ``<group>.<number>`` such as ``A.1`` or ``B.12``.

    Role ids are not seats even when they end in a number (``scout.2``, ``skeptic.1``): the part before the dot
    is checked against ROLE_IDS.
    """
    m = _SEAT_RE.match(author) if isinstance(author, str) else None
    return bool(m) and m.group(1).lower() not in ROLE_IDS


def blind_round(stage: Any) -> int | None:
    """The round number N when ``stage`` is the blind first stage ``r<N>e1`` of a round, else None."""
    m = _BLIND_STAGE_RE.match(stage.strip()) if isinstance(stage, str) else None
    return int(m.group(1)) if m else None


def _round_of(m: dict) -> int:
    """The round of a stored message as an integer (0 when the stored value is not a number)."""
    try:
        return int(m.get("round", 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _hidden_in_blind_stage(m: dict, seat: str | None, round_no: int) -> bool:
    """Is ``m`` a same-round message of another exploring seat, which a blind-stage reader must not be shown?"""
    return _round_of(m) == round_no and m.get("author") != seat and is_exploring_seat(m.get("author"))


# ---------------------------------------------------------------------- validation


def validate(draft: dict, paths: RunPaths, msgs: list[dict], ledger_lookup=None, audit=None) -> tuple[dict, list[str]]:
    """Return (clean message fields, warnings) or raise SwarmError listing every problem.

    Every field is checked for its JSON type and range before it is used, so a malformed draft is
    rejected with one plain reason per violation and never with a traceback:

    * ``kind`` one of KINDS; ``author`` a short identifier (seat id ``A.2`` or role id ``skeptic.leakage``);
      ``round`` a whole number from 0 to LIMITS["round_max"]; ``channel`` a short identifier.
    * ``subtask``, ``result``, ``rationale``, ``target``, ``verdict``, ``lens``, ``seat_stage``, ``variant``
      strings; ``confidence`` a number; ``decisive`` true/false.
    * ``refs``, ``tags``, ``supersedes``, ``lineage`` and ``evidence.quotes`` lists of strings (a single
      string is read as a list of one); ``evidence`` an object whose ``eval_id``, ``artifact``, ``command``,
      ``url``, ``quote`` and ``retrieved`` are strings.

    A field that is absent or null counts as not given, except ``round``: absent means round 0, null is
    rejected.  A draft that holds text which cannot be stored as UTF-8 (a lone surrogate) is rejected whole.
    Nothing is written by this function.

    ``audit(event: dict)``, when given, is called once for every evidence path that was refused because it
    points outside the area evidence may live in (see ``_locate``); the caller decides where that is recorded.
    """
    if not isinstance(draft, dict):
        raise SwarmError("message must be a JSON object")
    if _holds_unstorable_text(draft):
        raise SwarmError("message rejected by the blackboard host; nothing was written", problems=[
            "the message holds text that is not valid Unicode (a lone surrogate, \\ud800-\\udfff) and cannot be stored: "
            "remove that character"])
    problems: list[str] = []
    warnings: list[str] = []
    by_id = {m["id"]: m for m in msgs}
    mistyped: set[str] = set()  # fields already rejected for their type: no second reason for the same field

    def string(obj: dict, key: str, label: str) -> str:
        value = obj.get(key)
        if value is None:
            return ""
        if not isinstance(value, str):
            problems.append(f"{label} must be a string, not {_json_type(value)}")
            mistyped.add(label)
            return ""
        return value

    def strings(obj: dict, key: str, label: str, what: str) -> list[str]:
        value = obj.get(key)
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) for x in value):
            problems.append(f"{label} must be a list of strings ({what})")
            mistyped.add(label)
            return []
        return [x for x in value if x.strip()]

    kind = draft.get("kind")
    kind = kind.strip() if isinstance(kind, str) else kind
    if not isinstance(kind, str) or kind not in KINDS:
        raise SwarmError(f"unknown kind {kind!r}", allowed=KINDS)

    author = string(draft, "author", "author").strip()
    if "author" not in mistyped:
        if not author:
            problems.append("author is required (your seat id, e.g. 'A.2', or your role id)")
        elif not _AUTHOR_RE.match(author):
            problems.append("author must be a short identifier: your seat id such as 'A.2' or your role id such as "
                            "'skeptic.leakage' (letters, digits, '-' and '_', at most two dots, no spaces)")
            mistyped.add("author")
    author_ok = bool(author) and "author" not in mistyped

    channel = string(draft, "channel", "channel").strip()
    if not channel:
        channel = author.partition(".")[0] if (author_ok and "." in author) else "global"
    elif not _CHANNEL_RE.match(channel):
        problems.append("channel must be a short identifier: a group id such as 'A', or 'global'")

    round_no = 0
    raw_round = draft.get("round", 0)
    # the range is tested before any conversion: math.isfinite() and float comparisons raise on a 400-digit integer
    if isinstance(raw_round, int) and not isinstance(raw_round, bool) and 0 <= raw_round <= LIMITS["round_max"]:
        round_no = raw_round
    elif (isinstance(raw_round, float) and math.isfinite(raw_round) and 0 <= raw_round <= LIMITS["round_max"]
            and raw_round == int(raw_round)):
        round_no = int(raw_round)
    else:
        problems.append(f"round must be a whole number from 0 to {LIMITS['round_max']} (the current round number)")

    subtask = " ".join(string(draft, "subtask", "subtask").split())
    result = string(draft, "result", "result").strip()
    rationale = string(draft, "rationale", "rationale").strip()
    if not subtask and "subtask" not in mistyped:
        problems.append("subtask is required: phrase it the way a later searcher would phrase the question this answers")
    if len(subtask) > LIMITS["subtask"]:
        problems.append(f"subtask is {len(subtask)} chars; limit {LIMITS['subtask']}")
    if not result and kind != "question" and "result" not in mistyped:
        problems.append("result is required: state the finding itself, with its numbers")
    if len(result) > LIMITS["result"]:
        problems.append(f"result is {len(result)} chars; limit {LIMITS['result']} (put detail in an artifact file and cite it)")
    if len(rationale) > LIMITS["rationale"]:
        problems.append(f"rationale is {len(rationale)} chars; limit {LIMITS['rationale']}")

    restricted = RESTRICTED_AUTHORS.get(kind)
    if restricted and author.split(".")[0] not in restricted:
        problems.append(f"only {'/'.join(restricted)} may post kind={kind}")
    if kind == "verdict" and author.split(".")[0] not in VERDICT_AUTHORS:
        problems.append(f"only verification roles ({', '.join(VERDICT_AUTHORS)}) may post verdicts")

    audit_failures: list[str] = []

    def refuse_place(field: str, given: str) -> None:
        """One fixed reason for evidence outside the allowed area, and a record of the attempt for the audit log."""
        problems.append(ARTIFACT_PLACE)
        if audit is None:
            return
        raw_author = draft.get("author")
        try:
            audit({"event": "blackboard_evidence_path_refused", "granted": False, "field": field, "path": clip(given, 300),
                   "seat": author if author_ok else clip(str(raw_author), 64), "kind": kind, "round": round_no})
        except Exception as exc:  # the rejection must still reach the author; the failure to record it is reported with it
            audit_failures.append(f"{type(exc).__name__}: {exc}")

    # ---- references: must exist, and the rationale must say what each one contributes
    refs = [r.strip() for r in strings(draft, "refs", "refs", "ids such as M000012 or E000123, file:<path>, or a URL")]
    refs = list(dict.fromkeys(refs))
    named = _ids_named(rationale)
    if len(refs) > LIMITS["refs"]:
        problems.append(f"{len(refs)} references; limit {LIMITS['refs']}")
    for r in refs:
        if len(r) > LIMITS["ref_chars"] or _has_control_chars(r):
            problems.append(f"a reference must be at most {LIMITS['ref_chars']} characters with no control characters: {clip(r, 60)!r}")
        elif _REF_RE.match(r):
            if r.startswith("M") and r not in by_id:
                problems.append(f"reference {r} does not exist on the blackboard")
            elif r.startswith("E") and (ledger_lookup is None or ledger_lookup(r) is None):
                problems.append(f"reference {r} is not in the evaluation ledger")
            elif r.startswith("G") and load_record(paths.gates, r) is None:
                problems.append(f"reference {r} is not a recorded gate decision")
            if (r[0], int(r[1:])) not in named and kind not in ("digest", "charter", "gate"):
                problems.append(f"rationale must name reference {r} and state what it contributes")
        elif r.startswith("file:"):
            real = _locate(paths, r)  # RunPaths.resolve reads file:<path> and file:// URLs alike, as for an artifact
            if real is None:
                refuse_place("refs", r)
            elif not real.is_file():
                problems.append(f"referenced file does not exist (or is not a regular file): {r[5:]}")
        elif r.startswith(("http://", "https://")):
            pass
        else:
            problems.append(f"unrecognised reference {r!r} (use M…, E…, G…, file:<path> or a URL)")

    raw_evidence = draft.get("evidence")
    if raw_evidence is None:
        evidence: dict = {}
    elif isinstance(raw_evidence, dict):
        evidence = raw_evidence
    else:
        problems.append('evidence must be a JSON object such as {"eval_id": "E000123"}, not ' + _json_type(raw_evidence))
        mistyped.add("evidence")
        evidence = {}
    ev = {key: string(evidence, key, f"evidence.{key}").strip()
          for key in ("eval_id", "artifact", "command", "url", "quote", "retrieved")}
    quotes = strings(evidence, "quotes", "evidence.quotes", "exact substrings of the artifact")
    # An evaluation id is used to name a ledger file, so its form is checked before any lookup.
    eval_given = bool(ev["eval_id"]) or bool({"evidence", "evidence.eval_id"} & mistyped)
    if ev["eval_id"] and not _EVAL_ID_RE.match(ev["eval_id"]):
        problems.append(f"evidence.eval_id must be an evaluation id such as E000123, not {clip(ev['eval_id'], 40)!r}")
        ev["eval_id"] = ""
    artifact_given = bool(ev["artifact"]) or bool({"evidence", "evidence.artifact"} & mistyped)
    if ev["artifact"] and (len(ev["artifact"]) > LIMITS["path_chars"] or _has_control_chars(ev["artifact"])):
        problems.append(f"evidence.artifact must be a path of at most {LIMITS['path_chars']} characters with no control characters")
        ev["artifact"] = ""
    clean_ev: dict[str, Any] = {}

    def need_eval() -> dict | None:
        eid = ev["eval_id"]
        if not eid:
            return None
        rec = ledger_lookup(eid) if ledger_lookup else None
        if rec is None:
            problems.append(f"evidence.eval_id {eid} is not in the evaluation ledger")
            return None
        return rec

    def take_artifact() -> bool:
        """Check evidence.artifact (and its quotes) and copy it into clean_ev.  True when it was accepted so far."""
        art = ev["artifact"]
        if not art:
            return False
        real = _locate(paths, art)  # decided from the path alone, before anything is opened
        if real is None:
            refuse_place("evidence.artifact", art)
            return False
        if not real.exists():
            problems.append(f"evidence.artifact does not exist: {art}")
            return False
        quotes_mistyped = "evidence.quotes" in mistyped
        if kind in ("fact", "dead_end") or quotes or quotes_mistyped:
            # the claim rests on what the file says, so the host must be able to read it as text and check the quotes
            body, digest, why_not = _artifact_text(real)
            if body is None:
                problems.append(
                    f"evidence.artifact {art} {why_not}. A fact or dead_end, and any artifact that is quoted, must be a text "
                    f"file the host can read (UTF-8, or UTF-16 with a byte-order mark, at most "
                    f"{LIMITS['artifact_text_bytes'] // 1_000_000} MB): save the output as text and quote the lines the claim rests on")
                return False
            clean_ev["artifact"] = real.relative_to(paths.root.resolve()).as_posix()
            clean_ev["artifact_sha256"] = digest
            if quotes:
                if len(quotes) > LIMITS["artifact_quotes"]:
                    problems.append(f"at most {LIMITS['artifact_quotes']} quotes")
                haystack = _quote_form(body)
                kept = []
                for q in quotes[: LIMITS["artifact_quotes"]]:
                    needle = _quote_form(q)
                    kept.append(needle)
                    if not (LIMITS["artifact_quote_min"] <= len(needle) <= LIMITS["artifact_quote_max"]):
                        problems.append(f"each quote must be {LIMITS['artifact_quote_min']}-{LIMITS['artifact_quote_max']} characters: {needle[:60]!r}")
                        continue
                    found = _quote_status(haystack, needle)
                    if found == "absent":
                        problems.append(f"quote is not verbatim in {art}: {needle[:80]!r}")
                    elif found != "whole":
                        problems.append(
                            f"quote is cut out of a longer number or word in {art}: {needle[:80]!r}. Verbatim means whole "
                            "tokens: extend the quote so that it starts and ends at the edge of a number (with its sign, "
                            "digits, decimals and exponent) or of a word"
                            + (" (it occurs too often to check every place: quote a more specific line)" if found == "unchecked" else ""))
                clean_ev["quotes"] = kept
                clean_ev["quotes_verified"] = True
            elif not quotes_mistyped:
                problems.append(
                    f"an artifact-backed {kind} must quote the output it rests on: add evidence.quotes, 1-8 exact "
                    "substrings of the artifact (for example the line that holds the number you report)"
                    + ("; if the claim rests on the evaluation alone, leave evidence.artifact out" if eval_given else ""))
        else:
            # code, or a file cited without a claim about its contents: a regular file or a directory
            if not (real.is_file() or real.is_dir()):
                problems.append(f"evidence.artifact is neither a file nor a directory: {art}")
                return False
            clean_ev["artifact"] = real.relative_to(paths.root.resolve()).as_posix()
            if real.is_file():
                try:
                    clean_ev["artifact_sha256"] = sha256_file(real)
                except OSError as exc:
                    problems.append(f"evidence.artifact could not be read ({type(exc).__name__}): {art}")
                    return False
        if ev["command"]:
            clean_ev["command"] = clip(ev["command"], 600)
        return True

    if kind == "result":
        rec = need_eval()
        if rec is None and not eval_given:
            problems.append("kind=result needs evidence.eval_id from `swarm eval` — a result IS an evaluator record")
        if rec is not None:
            if not rec.get("valid"):
                problems.append(f"evaluation {rec['id']} was invalid ({rec.get('error')}); post it as a dead_end if the failure is informative")
            elif rec.get("split_role") not in ("dev", "aux", "selection") and not _is_host(author):
                problems.append(f"evaluation {rec['id']} is a host evaluation on a held-out split; it cannot back a result message")
            if author_ok and rec.get("seat") != author:
                # A result is its author's own evaluator record; someone else's score is cited, not re-posted.
                problems.append(
                    f"evaluation {rec['id']} was requested by another seat, so it cannot be posted as your result: cite the "
                    "other seat's result message in refs instead (find it with `bb find --eval`), or score the candidate "
                    "yourself with `swarm eval` and post that evaluation")
            clean_ev.update(_eval_evidence(rec))
    elif kind in ("fact", "dead_end", "method"):
        rec = need_eval()
        has_eval = rec is not None
        if has_eval:
            clean_ev.update(_eval_evidence(rec))
        has_art = take_artifact()
        has_cite = any(r.startswith("M") for r in refs)
        # "needs evidence" is said only when none was offered; evidence that was offered and rejected has its own reason
        if kind == "method" and not has_art and not artifact_given:
            problems.append("kind=method needs evidence.artifact: the path of the reusable code")
        elif kind == "dead_end" and not (has_eval or has_art or eval_given or artifact_given):
            problems.append("kind=dead_end needs the evidence that it failed: evidence.eval_id or evidence.artifact (a log/output file)")
        elif kind == "fact" and not (has_eval or has_art or has_cite or eval_given or artifact_given):
            problems.append(
                "kind=fact needs backing: evidence.eval_id, or evidence.artifact (+command) that reproduces it, "
                "or a reference to the message it is derived from.  If you cannot back it, post a conjecture."
            )
    elif kind == "source":
        url = ev["url"]
        quote = " ".join(ev["quote"].split())
        if not url.startswith(("http://", "https://")) or len(url) > LIMITS["url_chars"] or _has_control_chars(url):
            problems.append(f"kind=source needs evidence.url (http/https, at most {LIMITS['url_chars']} characters)")
        if len(quote) < LIMITS["quote_min"]:
            problems.append(f"kind=source needs a verbatim evidence.quote of at least {LIMITS['quote_min']} characters")
        clean_ev.update({"url": url, "quote": clip(quote, 1200)})
        if ev["retrieved"]:
            clean_ev["retrieved"] = clip(ev["retrieved"], 80)
    elif kind in ("conjecture", "question", "digest", "charter", "gate", "verdict"):
        take_artifact()
        rec = need_eval()
        if rec is not None:
            clean_ev.update(_eval_evidence(rec))

    clean: dict[str, Any] = {
        "round": round_no, "channel": channel, "author": author, "kind": kind,
        "subtask": subtask, "result": result, "rationale": rationale, "refs": refs,
    }
    if clean_ev:
        clean["evidence"] = clean_ev

    conf = draft.get("confidence")
    if conf is not None or kind == "conjecture":
        # only a float can lie strictly between 0 and 1 (and an integer of 400 digits would make isfinite() raise)
        if isinstance(conf, float) and math.isfinite(conf) and 0.0 < conf < 1.0:
            clean["confidence"] = conf
        else:
            problems.append("confidence must be a number strictly between 0 and 1: the probability that the claim "
                            "is true (required for conjectures)")

    if kind == "verdict":
        target = string(draft, "target", "target").strip()
        verdict = string(draft, "verdict", "verdict").strip()
        lens = string(draft, "lens", "lens").strip() or "general"
        if target not in by_id and "target" not in mistyped:
            problems.append(f"verdict.target {clip(target, 40)!r} does not exist")
        if verdict not in VERDICTS and "verdict" not in mistyped:
            problems.append(f"verdict must be one of {sorted(VERDICTS)}")
        if target and target not in refs:
            refs.append(target)
        clean.update({"target": target, "verdict": verdict, "lens": clip(lens, 60)})
        decisive = draft.get("decisive")
        if decisive is not None and not isinstance(decisive, bool):
            problems.append(f"decisive must be true or false, not {_json_type(decisive)}")
        elif decisive:
            # only mechanical re-execution by the host is decisive on its own
            if _is_host(author):
                clean["decisive"] = True
            else:
                warnings.append("decisive ignored: only host (mechanical) verdicts are decisive")
        if verdict == "refuted" and _is_host(author):
            # the host's refutations are its own mechanical checks; the check and its outcome are the result text
            if not (clean_ev or len(result) >= 40):
                problems.append("a refutation must say exactly what failed (result) and should carry evidence")
        elif verdict == "refuted":
            # a reviewer refutes only with a demonstration a third party can re-run or re-read (roles/skeptic.md)
            quoted = bool(clean_ev.get("artifact") and clean_ev.get("quotes_verified"))
            target_eval = ((by_id.get(target) or {}).get("evidence") or {}).get("eval_id")
            if clean_ev.get("eval_id") and clean_ev["eval_id"] == target_eval and not quoted:
                problems.append(
                    f"evaluation {target_eval} is the one the target itself rests on, so it demonstrates nothing new: a "
                    "'refuted' verdict needs the evaluation (or the quoted output) of your own check")
            elif clean_ev.get("eval_id") and not quoted and ledger_lookup is not None and (
                    (ledger_lookup(clean_ev["eval_id"]) or {}).get("seat") != author):
                problems.append(
                    f"evaluation {clean_ev['eval_id']} was not requested by you: a 'refuted' verdict is demonstrated by an "
                    "evaluation of your own (score the variant that shows the failure under your seat id), or by a "
                    "quoted output file")
            elif not (clean_ev.get("eval_id") or quoted):
                if clean_ev.get("artifact"):
                    problems.append("an artifact that backs a 'refuted' verdict must be quoted: add evidence.quotes, the "
                                    "exact lines of the saved output that show the failure")
                elif not (eval_given or artifact_given):
                    problems.append(
                        "a 'refuted' verdict must carry its demonstration: evidence.eval_id (the evaluation that shows the "
                        "failure) or evidence.artifact with evidence.quotes (the saved output that shows it). If you "
                        "could not demonstrate the failure, the verdict is 'inconclusive' with the test that would settle it")

    tags = [clip(t.lower(), 40) for t in strings(draft, "tags", "tags", "short keywords")][: LIMITS["tags"]]
    if tags:
        clean["tags"] = tags
    sup = list(dict.fromkeys(s.strip() for s in strings(draft, "supersedes", "supersedes", "message ids such as M000012")))
    if sup:
        bad = [s for s in sup if s not in by_id]
        if bad:
            problems.append(f"supersedes unknown messages: {[clip(s, 40) for s in bad[:8]]}")
        known = [by_id[s] for s in sup if s in by_id]
        if kind == "verdict":
            # withdrawing a verdict: the reviewer's own earlier verdict on the same target, or (host only) anyone's
            for old in known:
                if old.get("kind") != "verdict" or old.get("target") != clean.get("target"):
                    problems.append(f"a verdict can supersede only an earlier verdict on the same target; {old['id']} is not one")
                elif old.get("verdict") == "refuted" and old.get("decisive"):
                    problems.append(f"{old['id']} is a decisive host refutation (a failed re-execution); it cannot be superseded")
                elif old.get("author") != author and not _is_host(author):
                    problems.append(f"verdict {old['id']} can be superseded only by its own author or by the host")
        elif kind not in EVIDENCE_KINDS:
            problems.append(f"a {kind} cannot supersede another message: only evidence-bearing messages (result, fact, "
                            "dead_end, method, source) may, and only their author's own earlier messages")
        else:
            for old in known:
                if old.get("kind") in ("verdict", "digest", "charter", "gate"):
                    problems.append(f"{old['id']} is a {old.get('kind')}; a {kind} cannot supersede it")
                elif old.get("author") != author:
                    problems.append(
                        f"supersedes {old['id']}: a message can be superseded only by its own author. To dispute another "
                        "seat's message, post the experiment that decides it; reviewers post a verdict")
        clean["supersedes"] = sup
    for extra, limit in (("seat_stage", 60), ("variant", 300)):
        value = string(draft, extra, extra).strip()
        if len(value) > limit:
            problems.append(f"{extra} is {len(value)} chars; limit {limit}")
        elif value:
            clean[extra] = value
    lineage = strings(draft, "lineage", "lineage", "ids of the messages, evaluations or candidates this descends from")
    if len(lineage) > LIMITS["lineage"] or any(len(x) > 80 for x in lineage):
        problems.append(f"lineage holds at most {LIMITS['lineage']} ids of at most 80 characters each")
    elif lineage:
        clean["lineage"] = [x.strip() for x in lineage]

    if problems:
        details: dict[str, Any] = {"problems": list(dict.fromkeys(problems))}
        if audit_failures:
            details["audit_failed"] = audit_failures
        raise SwarmError("message rejected by the blackboard host; nothing was written", **details)
    return clean, warnings


def _ids_named(text: str) -> set[tuple[str, int]]:
    """The record ids a text names, as (letter, number) pairs.

    An id counts only where it stands as a token of its own: ``E6`` is not named by ``SE60``, ``E60`` or
    ``E6_old``.  Leading zeros do not matter (``E6`` and ``E000006`` are the same record).  This shows that
    the id was written down, not that the text says anything true about it.
    """
    return {(m.group(1), int(m.group(2))) for m in _ID_TOKEN_RE.finditer(text)}


def _eval_evidence(rec: dict) -> dict:
    """The authoritative numbers of an evaluation, copied from the ledger by the host."""
    out = {
        "eval_id": rec["id"], "split": rec.get("split"), "cand_id": rec.get("cand_id"),
        "valid": bool(rec.get("valid")), "score": rec.get("public_score", rec.get("score")),
        "n_units": rec.get("n_units"),
    }
    health = rec.get("health") or {}
    out["health_ok"] = bool(health.get("ok", True))
    metrics = rec.get("public_metrics") or {}
    if metrics:
        out["metrics"] = {k: metrics[k] for k in list(metrics)[:12]}
    return out


def find_duplicates(clean: dict, msgs: list[dict]) -> list[dict]:
    """Every stored message that ``clean`` nearly repeats, newest first.

    Same kind, and either the same evaluator record (results) or a token-set Jaccard similarity of subtask plus
    result of at least DUPLICATE_JACCARD.  Verdicts, digests, charters, gates and questions are never duplicates,
    and drafts with fewer than six distinct tokens are not compared.
    """
    if clean["kind"] in ("verdict", "digest", "charter", "gate", "question"):
        return []
    mine = set(tokenize(clean["subtask"] + " " + clean["result"]))
    if len(mine) < 6:
        return []
    ev = clean.get("evidence") or {}
    out: list[dict] = []
    for m in reversed(msgs):
        if m.get("kind") != clean["kind"]:
            continue
        other_ev = m.get("evidence") or {}
        # the same evaluator record posted twice is a duplicate by definition
        if clean["kind"] == "result" and ev.get("eval_id") and ev.get("eval_id") == other_ev.get("eval_id"):
            out.append(m)
        elif jaccard(mine, tokenize(str(m.get("subtask", "")) + " " + str(m.get("result", "")))) >= DUPLICATE_JACCARD:
            out.append(m)
    return out


def find_duplicate(clean: dict, msgs: list[dict]) -> dict | None:
    """The newest stored message that ``clean`` nearly repeats, or None (see ``find_duplicates``)."""
    dups = find_duplicates(clean, msgs)
    return dups[0] if dups else None


# -------------------------------------------------------------------------- status


def standing_verdicts(verdicts: list[dict]) -> list[dict]:
    """The verdicts on ONE target that still count (``verdicts`` is the list for that target).

    A verdict stops counting only when a later verdict on the same target names it in ``supersedes`` and that
    later verdict was posted by the same author or by the host (``host`` or ``host.<part>``; a stored verdict
    without an author withdraws nothing).  A decisive host refutation (a failed
    re-execution) is never withdrawn.  Nothing else removes a verdict: not a later verdict that does not name
    it, and not any number of verdicts by other reviewers.
    """
    by_id = {v.get("id"): v for v in verdicts}
    withdrawn: set[str] = set()
    # newest first: a verdict that has itself been withdrawn withdraws nothing (so withdrawing a withdrawal
    # puts the original verdict back)
    for later in sorted(verdicts, key=lambda v: id_number(v["id"]), reverse=True):
        if later.get("id") in withdrawn:
            continue
        for s in as_list(later.get("supersedes")):
            old = by_id.get(s) if isinstance(s, str) else None
            if old is None or old is later or id_number(later["id"]) <= id_number(old["id"]):
                continue
            if old.get("verdict") == "refuted" and old.get("decisive"):
                continue
            who = later.get("author")
            if isinstance(who, str) and who and (who == old.get("author") or _is_host(who)):
                withdrawn.add(s)
    return [v for v in verdicts if v.get("id") not in withdrawn]


def derive_status(msg: dict, verdicts: list[dict], superseded: bool = False) -> str:
    """unverified | verified | refuted | contested | superseded | open | n/a

    ``verdicts`` are the verdict messages that target ``msg``.  Claims are not settled by counting them
    (CONSTITUTION.md, rule 9), so the rule is, in this order, over the standing verdicts (``standing_verdicts``):

    1. a decisive host refutation (the mechanical re-execution failed)      -> ``refuted``, whatever else was posted
    2. at least one refutation and no ``verified`` verdict                  -> ``refuted``
    3. superseded by its own author                                         -> ``superseded``
    4. at least one refutation together with any number of ``verified``     -> ``contested`` (never ``verified``)
    5. at least one ``verified`` and no refutation                          -> ``verified``
    6. otherwise ``open`` for conjectures and questions, else ``unverified``

    So one standing refutation cannot be outvoted by other lenses, and a majority of refutations does not make a
    message ``refuted`` against a ``verified`` verdict either: both end as ``contested``, which the release gate
    does not accept.  A refutation is lifted only by a later verdict that supersedes it, from the reviewer who
    posted it or from the host.  A refuted message stays refuted when its author supersedes it (rules 1-2 come
    before rule 3), so the record of the refutation is not erased by re-posting.

    What this does not judge: whether a verdict's evidence is any good.  ``post`` requires a reviewer's
    refutation to carry an evaluation or a quoted artifact; a stored ``refuted`` verdict is taken as it stands,
    and ``inconclusive`` verdicts do not change the status.
    """
    kind = msg.get("kind")
    if kind in ("verdict", "digest", "charter", "gate"):
        return "n/a"
    standing = standing_verdicts(verdicts)
    refuted = [v for v in standing if v.get("verdict") == "refuted"]
    verified = [v for v in standing if v.get("verdict") == "verified"]
    if any(v.get("decisive") for v in refuted):
        return "refuted"
    if refuted and not verified:
        return "refuted"
    if superseded:
        return "superseded"
    if refuted:
        return "contested"
    if verified:
        return "verified"
    return "open" if kind in OPEN_KINDS else "unverified"


# --------------------------------------------------------------------------- views


def _doc_tokens(m: dict) -> list[str]:
    ev = m.get("evidence") or {}
    text = " ".join(
        [m.get("subtask", ""), m.get("subtask", ""), m.get("result", ""), m.get("rationale", ""),
         " ".join(m.get("tags", [])), str(ev.get("quote", "")), str(m.get("variant", ""))]
    )
    return tokenize(text)


def _evidence_summary(m: dict) -> dict | None:
    ev = m.get("evidence")
    if not ev:
        return None
    keep = {k: ev[k] for k in ("eval_id", "split", "score", "health_ok", "cand_id", "artifact", "url") if k in ev}
    return keep or None


def header(m: dict, status: str, cited_by: list[str], weight: float = 0.0) -> dict:
    """Compact view used by search: enough to decide whether to spend a read.

    Authors are left out, so that nothing is believed because of who said it, with one exception: a
    ``question`` shows its author, because whoever answers has to know which seat asked.
    """
    h = {
        "id": m["id"], "kind": m.get("kind"), "status": status, "round": m.get("round"),
        "channel": m.get("channel"), "subtask": m.get("subtask"), "result": clip(m.get("result", ""), 260),
        "cited_by": len(cited_by),
    }
    if m.get("kind") == "question":
        h["author"] = m.get("author")
    ev = _evidence_summary(m)
    if ev:
        h["evidence"] = ev
    if m.get("kind") == "conjecture":
        h["confidence"] = m.get("confidence")
    if weight:
        h["use_weight"] = round(weight, 3)
    return h


def full_view(m: dict, status: str, cited_by: list[str], verdicts: list[dict], show_author: bool = False) -> dict:
    """Full text of one message with the verdicts on it.

    The author is shown for a ``question`` (the answer goes to the seat that asked) and when ``show_author`` is
    set (host and coordination views); otherwise it is left out.  A verdict that a later verdict has withdrawn
    (see ``standing_verdicts``) is listed with ``"withdrawn": true``.
    """
    standing = {x.get("id") for x in standing_verdicts(verdicts)}
    v = {
        "id": m["id"], "kind": m.get("kind"), "status": status, "round": m.get("round"),
        "channel": m.get("channel"), "subtask": m.get("subtask"), "result": m.get("result"),
        "rationale": m.get("rationale"), "refs": m.get("refs", []), "evidence": m.get("evidence"),
        "cited_by": cited_by[-8:],
        "verdicts": [
            dict({"id": x["id"], "verdict": x.get("verdict"), "lens": x.get("lens"), "why": clip(x.get("result", ""), 300)},
                 **({} if x.get("id") in standing else {"withdrawn": True}))
            for x in verdicts
        ],
    }
    for k in ("confidence", "tags", "target", "verdict", "lens", "supersedes", "replicates", "variant"):
        if m.get(k) is not None:
            v[k] = m[k]
    if show_author or m.get("kind") == "question":
        v["author"] = m.get("author")
    return v


ARTIFACT_PLACE = (
    "evidence.artifact and file: references must name a file inside the run directory and outside its .host directory, "
    "as a plain path (no ':' stream suffix). Save the output in your seat directory and cite that file.")

_HOST_DIR = ".host"


def _is_host_name(part: str) -> bool:
    """True for ``.host`` in any letter case, also with the trailing dots or spaces that Windows ignores."""
    return part.rstrip(" .").casefold() == _HOST_DIR


def _locate(paths: RunPaths, given: str) -> Path | None:
    """Where ``given`` points, if evidence may live there; otherwise None.

    Evidence may live inside the run directory and outside ``<run>/.host``.  The answer is computed from the
    spelling of the path and from the links on the way to it (``Path.resolve``), and from nothing else: no file is
    opened, and the answer is the same whether or not the file exists.  Refused: anything that resolves outside
    the run directory or to the run directory itself, anything in ``.host`` (as written, or after links are
    followed), a ``:`` after the drive (NTFS alternate data streams such as ``name::$DATA``), and drive-relative
    Windows paths.  The returned path has all links resolved.

    This keeps the host from reading private files on a seat's behalf.  It does not stop a process that can read
    the disk from opening those files itself: in this kit that is a rule (CONSTITUTION.md, rule 2), not a sandbox.
    """
    try:
        p = paths.resolve(given)
        if not p.is_absolute() or ":" in os.path.splitdrive(str(p))[1]:
            return None
        root = paths.root.resolve()
        real = p.resolve()
        inside = real.relative_to(root)  # ValueError when outside the run directory
        if not inside.parts or _is_host_name(inside.parts[0]):
            return None
        try:  # the same test on the path as written, for spellings the file system would fold into .host
            written = Path(os.path.normpath(str(p))).relative_to(root)
        except ValueError:
            written = None  # reaches the run through a link or another spelling of its directory; `real` decides
        if written is not None and written.parts and _is_host_name(written.parts[0]):
            return None
    except (ValueError, OSError, RuntimeError):
        return None
    return real


def _artifact_text(p: Path) -> tuple[str | None, str | None, str]:
    """(text, sha256 of the bytes, "") of a text artifact, or (None, None, why it cannot be quoted from).

    Text means a regular file of at most LIMITS["artifact_text_bytes"] bytes that decodes as UTF-8 (with or
    without a byte-order mark) or, when it starts with a UTF-16 byte-order mark, as UTF-16, and holds no NUL
    character.  UTF-16 is read because Windows PowerShell 5.1 writes redirected output that way.
    """
    if p.is_dir():
        return None, None, "is a directory"
    if not p.is_file():
        return None, None, "is not a regular file"
    try:
        size = p.stat().st_size
        if size > LIMITS["artifact_text_bytes"]:
            return None, None, f"is {size} bytes"
        data = p.read_bytes()
    except OSError as exc:
        return None, None, f"could not be read ({type(exc).__name__})"
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        return None, None, "is not UTF-8 or UTF-16 text"
    if "\x00" in text:
        return None, None, "is not text (it holds NUL characters)"
    return text, sha256_bytes(data), ""


# ----------------------------------------------------------------- verbatim quotes

# plus, hyphen-minus, minus sign, figure dash, en dash, small hyphen-minus, fullwidth hyphen-minus
_SIGNS = "+-\u2212\u2012\u2013\ufe63\uff0d"
QUOTE_OCCURRENCE_CAP = 200_000


def _quote_form(text: str) -> str:
    """The form in which quotes and artifacts are compared: Unicode NFC, every run of whitespace one space."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _wordish(c: str) -> bool:
    return c.isalnum() or c == "_"


def _digit_group(s: str, k: int) -> bool:
    """Exactly three digits at s[k:], not followed by a fourth: a thousands group after a comma."""
    return len(s[k:k + 3]) == 3 and s[k:k + 3].isdigit() and not s[k + 3:k + 4].isdigit()


def _starts_mid_token(hay: str, i: int, q: str) -> bool:
    """Does the occurrence of ``q`` at ``hay[i]`` start inside a number or word of ``hay``?"""
    if unicodedata.combining(q[0]):
        return True  # the quote starts on an accent of the character before it
    if i == 0:
        return False
    before, first = hay[i - 1], q[0]
    number = first.isdigit() or (first == "." and q[1:2].isdigit())
    signed = first in _SIGNS and (q[1:2].isdigit() or (q[1:2] == "." and q[2:3].isdigit()))
    if _wordish(first) and _wordish(before):
        return True  # inside a word or a run of digits: "10.52" quoted as "0.52", "E000123" as "000123"
    if number and (before in _SIGNS or before == "."):
        return True  # the sign or the integer part was cut off: "-0.31" quoted as "0.31", "0.31" as "31"
    if first == "." and number and before.isdigit():
        return True  # "10.52" quoted as ".52"
    if number and before == "," and i >= 2 and hay[i - 2].isdigit() and _digit_group(q, 0):
        return True  # "1,234" quoted as "234"
    if signed and _wordish(before):
        return True  # "1.25e-07" quoted as "-07", the range "0.1-0.5" quoted as "-0.5"
    return False


def _ends_mid_token(hay: str, j: int, q: str) -> bool:
    """Does the occurrence of ``q`` that ends just before ``hay[j]`` stop inside a number or word of ``hay``?"""
    if j >= len(hay):
        return False
    after, nxt, last = hay[j], hay[j + 1:j + 2], q[-1]
    if unicodedata.combining(after):
        return True  # the quote drops an accent of its last character
    if _wordish(last) and _wordish(after):
        return True  # the word or the digits go on: "1.25e-07" quoted as "1.25", "0.3100" as "0.31"
    if last.isdigit() and after == "." and nxt.isdigit():
        return True  # the decimals were cut off: "10.52" quoted as "10"
    if last == "." and after.isdigit():
        return True  # "10.52" quoted as "10."
    if last.isdigit() and after == "," and _digit_group(hay, j + 1):
        return True  # "1,234" quoted as "1"
    if last in "eE" and q[-2:-1].isdigit() and after in _SIGNS and nxt.isdigit():
        return True  # "1.25e-07" quoted as "1.25e"
    if last in _SIGNS and (after.isdigit() or (after == "." and nxt.isdigit())):
        return True  # the quote ends on the sign of the number that follows
    return False


def _quote_status(haystack: str, needle: str) -> str:
    """How ``needle`` occurs in ``haystack`` (both already in ``_quote_form``).

    ``"whole"``     at least one occurrence starts and ends at token boundaries: the quote is verbatim.
    ``"partial"``   it occurs, but every occurrence is cut out of a longer number or word.
    ``"unchecked"`` as "partial" for the first QUOTE_OCCURRENCE_CAP occurrences; the rest were not looked at.
    ``"absent"``    it does not occur.

    A token boundary is judged from the characters next to the match (see ``_starts_mid_token`` and
    ``_ends_mid_token``): a quote may not drop a sign, leading or trailing digits, a decimal part, a thousands
    group, an exponent, or the rest of a word.  What this does NOT catch: a decimal comma ("0,52" quoted as
    "52"), a unit or percent sign after the number, and words or lines left out around the quote.  It checks
    that the quoted characters are in the file as whole tokens, not that they mean what the message says.
    """
    i = haystack.find(needle)
    if i < 0:
        return "absent"
    seen = 0
    while i >= 0:
        if not _starts_mid_token(haystack, i, needle) and not _ends_mid_token(haystack, i + len(needle), needle):
            return "whole"
        seen += 1
        if seen >= QUOTE_OCCURRENCE_CAP:
            return "unchecked"
        i = haystack.find(needle, i + 1)
    return "partial"
