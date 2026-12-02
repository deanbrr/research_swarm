"""The run report: assembled from the run directory by code, not written by an agent.

Every number in it is read from the ledger, the blackboard or the certificate, so the report cannot
say something the records do not.  (The best-documented failure of automated research pipelines is
a clean write-up of results that were never obtained.)  An orchestrator may add a narrative
summary next to it, but this file is the one to trust.
"""

from __future__ import annotations

from typing import Any

from .blackboard import Blackboard
from .credit import compute_credit
from .ledger import Ledger
from .paths import RunPaths
from .run import load_round_states, run_state
from .util import clip, now_iso, read_json, write_text_atomic


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        if x != x:
            return "n/a"
        return f"{x:.{nd}g}"
    return str(x)


def _brief(v: Any, limit: int = 420) -> str:
    """A nested statistic on one line: scalar fields only, numbers rounded, long tails cut."""
    if isinstance(v, dict):
        parts = []
        for k, x in v.items():
            if isinstance(x, dict):
                inner = ", ".join(f"{a} {_fmt(b)}" for a, b in x.items() if not isinstance(b, (dict, list)) and b is not None)
                parts.append(f"{k} ({inner})" if inner else str(k))
            elif isinstance(x, list):
                if x and all(not isinstance(y, (dict, list)) for y in x):
                    parts.append(f"{k} [{', '.join(_fmt(y) for y in x[:8])}{', ...' if len(x) > 8 else ''}]")
            elif x is not None:
                parts.append(f"{k} {_fmt(x)}")
        return clip("; ".join(parts), limit)
    if isinstance(v, list):
        if all(not isinstance(y, (dict, list)) for y in v):
            return clip(", ".join(_fmt(y) for y in v), limit)
        return clip("; ".join(_brief(y, 160) for y in v[:6]), limit)
    return _fmt(v)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |")
    return out


def build_report(paths: RunPaths) -> str:
    contract = paths.load_contract()
    state = run_state(paths)
    ledger = Ledger(paths)
    bb = Blackboard(paths)
    msgs = bb.all(refresh=True)
    status = bb.status_map(msgs)
    cert = read_json(paths.reports / "certificate.json", default=None)
    ladder = read_json(paths.reports / "ladder.json", default=None)
    wf = read_json(paths.reports / "workflow_result.json", default=None)
    credit = compute_credit(paths)
    L: list[str] = []
    add = L.append

    add(f"# Swarm research report: {contract.get('name')}")
    add("")
    add(f"Generated {now_iso()} from the run directory `{paths.root.as_posix()}`. Every number below is read from the "
        "ledger, the blackboard or the certificate.")
    add("")

    # ------------------------------------------------------------------ verdict
    add("## Verdict")
    add("")
    if cert:
        add(f"**{str(cert.get('tier', '')).replace('_', ' ').upper()}.** {cert.get('headline', '')}")
        add("")
        now_champion = (ledger.champion() or {}).get("cand_id")
        if cert.get("champion") and now_champion and cert.get("champion") != now_champion:
            add(f"**This certificate does not cover the run's current champion.** It was issued for `{cert.get('champion')}`; "
                f"the champion on record is now `{now_champion}`. Nothing in this report says anything about the latter.")
            add("")
        vault = cert.get("vault") or {}
        stat = vault.get("vs_baseline") or {}
        if cert.get("regime") == "statistical" and vault:
            L.extend(_table(["", "champion", "baseline"], [
                ["score on the vault", _fmt(vault.get("champion_score")), _fmt(vault.get("baseline_score"))],
                ["standard error", _fmt(vault.get("champion_score_se")), _fmt(vault.get("baseline_score_se"))],
            ]))
            add("")
            if stat:
                from .certify import _needs

                add(f"Paired gain on the vault: **{_fmt(stat.get('delta'))}** (standard error {_fmt(stat.get('se'))}, "
                    f"z = {_fmt(stat.get('z'), 3)}, {stat.get('n')} units, test: {stat.get('method')}). "
                    f"To count, it {_needs(contract, stat)}. "
                    f"Units won / lost: {stat.get('wins')} / {stat.get('losses')}.")
                add("")
        elif vault:
            add(f"Champion {_fmt(vault.get('champion_score'), 8)} against baseline {_fmt(vault.get('baseline_score'), 8)} "
                f"under the independent checker (improvement {_fmt(vault.get('improvement'), 8)}).")
            add("")
        if cert.get("reasons"):
            add("Why this tier:")
            add("")
            for r in cert["reasons"]:
                add(f"- {r}")
            add("")
    elif contract.get("regime") == "judgment":
        add("This problem has no executable check, so nothing here is certified. What the run produces is evidence with its "
            "sources, the digest of what stands, and, once the panel has sat, a ranking of findings to verify.")
        add("")
    else:
        add("No certificate has been produced for this run yet (`swarm certify`). Nothing below is a verified result.")
        add("")

    # -------------------------------------------------------------------- panel
    panel = read_json(paths.reports / "panel.json", default=None)
    if isinstance(panel, dict) and panel.get("findings"):
        add("## The panel's ranking")
        add("")
        add(f"{panel.get('judges')} judge(s) at {panel.get('tables')} table(s), none of whom saw the earlier work or knew which group "
            f"wrote what, each named the three findings they would act on and the one they trust least. Rule: {panel.get('rule')}.")
        add("")
        L.extend(_table(["rank", "finding", "points", "named by", "least trusted", "groups that reached it", "strongest challenge"], [
            [str(f.get("rank")), ("(a gap) " if f.get("gap") else "") + str(f.get("text", "")).replace("|", "/"), str(f.get("points")),
             str(f.get("named_by")), str(f.get("least_trusted")), str(f.get("teams")),
             f"{f.get('challenge_verdict')}: {str(f.get('challenge') or '-').replace('|', '/')}"]
            for f in panel["findings"]]))
        add("")
        if panel.get("needs"):
            add("What the judges would need to see before acting:")
            add("")
            for n in panel["needs"]:
                add(f"- {n.get('seat') or n.get('judge')}: {n.get('needs')}")
            add("")
        if panel.get("problems"):
            add("Votes that could not be counted as cast: " + "; ".join(str(x) for x in panel["problems"]))
            add("")
        add("Limits of this ranking:")
        add("")
        for line in panel.get("limits") or []:
            add(f"- {line}")
        add("")
        if (paths.reports / "FINDINGS.md").exists():
            add(f"The written findings (answer, disagreements, what could not be checked, next checks): `{(paths.reports / 'FINDINGS.md').as_posix()}`")
            add("")

    # ------------------------------------------------------------------- checks
    if cert and cert.get("checks"):
        add("## What was checked")
        add("")
        L.extend(_table(["check", "result", "what it covers", "detail"],
                    [[c["check"], c["result"], c.get("scope", ""), clip(c.get("detail", ""), 220)] for c in cert["checks"]]))
        add("")
        add("## What was not checked")
        add("")
        for u in cert.get("unchecked", []):
            add(f"- {u}")
        add("")

    # ------------------------------------------------------------------- ladder
    if ladder:
        add("## Was the swarm worth it? (equal-budget ladder)")
        add("")
        add(ladder.get("reading", ""))
        add("")
        if ladder.get("rungs"):
            L.extend(_table(["level", "the swarm beats", "reference", "margin", "SE", "z", "confirmed"],
                        [[r["level"], {"single": "one independent agent", "selected": "best-on-validation of n independent agents",
                                       "oracle": "best-with-hindsight of n independent agents"}[r["reference"]],
                          _fmt(r["reference_value"]), _fmt(r["margin"]), _fmt(r["se"]), _fmt(r["z"], 3), _fmt(r["confirmed"])]
                         for r in ladder["rungs"]]))
            add("")
        b = ladder.get("budget") or {}
        add(f"Budget: {_fmt(b.get('n_budget'), 3)} independent-agent equivalents ({b.get('basis')}); pool of "
            f"{ladder.get('independent_agents')} independent agents, {ladder.get('independent_agents_without_a_finalist')} of which produced no finalist.")
        add("")
    else:
        add("## Was the swarm worth it?")
        add("")
        add("Not measured. Without an independent arm at the same budget, this run shows what the swarm found, not that a "
            "swarm was needed to find it. Run the equal-budget ladder to know.")
        add("")

    # ------------------------------------------------------------------- rounds
    add("## How the run went")
    add("")
    gates = ledger.gates(private=bool(ledger.vault_opens()))  # withheld statistics appear only after certification
    rounds = load_round_states(paths)
    if rounds:
        gate_by_id = {g["id"]: g for g in gates}
        rows = []
        for r in rounds:
            g = gate_by_id.get(r.get("gate_id") or "", {})
            ch = (g.get("challengers") or [{}])[0] if g else {}
            st = ch.get("stat") or {}
            rows.append([r.get("round"), r.get("decision"), g.get("slice") or "", ch.get("cand_id", ""),
                         _fmt(st.get("delta")), _fmt(st.get("se")), _fmt(st.get("z"), 3), _fmt(st.get("mde80")), r.get("champion_after", "")])
        L.extend(_table(["round", "decision", "fresh slice", "challenger", "paired gain", "SE", "z", "detectable gain (80%)", "champion after"], rows))
        add("")
        add("A *flat* round means the challenger did not beat the incumbent on fresh data by the required margin; "
            "*no_challenger* means no verified finalist that had not already been tested beat the incumbent on the selection "
            "split, so no slice was spent. A candidate gets one confirmation attempt.")
        add("")
    led = state["ledger"]
    add(f"- Evaluations: {led['evaluations']} in total; **{led['selection_trials']} distinct candidates** were scored on the "
        f"selection split (this is the number of trials every selection score must be discounted for).")
    add(f"- Release gates: {led['gates']} attempted, {led['released']} released; confirmation slices used "
        f"{led['confirm_slices_consumed']} of {led['confirm_slices_total']}.")
    add(f"- Audit log (host commands and requests to evaluate held-out data): {led['sealed_access_granted']} granted, "
        f"{led['sealed_access_denied']} refused; vault opened {led['vault_opens']} time(s).")
    bbs = state["blackboard"]
    add(f"- Blackboard: {bbs['messages']} messages; by kind {bbs['by_kind']}; evidence by status {bbs['by_status']}.")
    add("")
    if cert and (cert.get("lineage") or {}).get("chance_of_at_least_one_false_release_if_all_challengers_were_null") is not None:
        p = cert["lineage"]["chance_of_at_least_one_false_release_if_all_challengers_were_null"]
        n_gates = int(cert["lineage"]["gates_attempted"] or 0)
        add(("One release gate was attempted: " if n_gates == 1 else
             f"Each gate is an honest test at its own level, but {n_gates} gates were attempted: ")
            + f"if every challenger had been worthless, the chance of at least one release would have been {_fmt(p, 3)}. "
            "The vault test above is the single pre-registered comparison and does not carry that inflation.")
        add("")

    # ------------------------------------------------------- how different the lines were
    # Only rounds in which nobody is drafting any more: earlier, this would tell a seat about its peers.
    if rounds and contract.get("regime") != "judgment":
        from .diversity import exploration_over, measure

        def cell(v: dict | None) -> list[str]:
            if not v or not v.get("alike") or v["seats_compared"] < 2:
                return ["n/a", "n/a", "n/a"]
            a = v["alike"]
            return [str(v["seats_compared"]), f"{a['min']:.2f} to {a['max']:.2f} (mean {a['mean']:.2f})",
                    f"{v['distinct_lines']}: " + "; ".join(" ".join(d["seats"]) for d in v["lines_detail"])]

        div_rows, readings = [], []
        for r in rounds:
            try:
                rn = int(r.get("round"))
                if not exploration_over(paths, rn)[0]:
                    continue
                d = measure(paths, rn)
            except Exception:  # an old or unusual run must not cost the report
                continue
            if not d.get("available"):
                continue
            first, end = d.get("first_drafts"), d.get("end_of_round") or d.get("first_drafts")
            div_rows.append([d["round"], *cell(first), *cell(end)])
            for label, v in (("first drafts", first), ("end of round", d.get("end_of_round"))):
                if v and v.get("alike") and v["seats_compared"] >= 2:
                    readings.append(f"Round {d['round']}, {label}: {v['reading']}")
        if div_rows:
            add("## How different the lines were")
            add("")
            L.extend(_table(["round", "first drafts: seats", "how alike", "distinct lines",
                             "end of round: seats", "how alike", "distinct lines"], div_rows))
            add("")
            add("A round keeps the best of its lines, which helps only if the lines differ. Each seat is represented by the "
                "candidate it last brought to the selection split (its best on the dev split if it brought none). *Alike* is how "
                "closely two such candidates move together, unit by unit on the dev split, once what each shares with the "
                "incumbent has been regressed out; seats joined by pairs at 0.8 or more are counted as one line. First drafts "
                "are the blind stage, in which the host withholds the other seats' messages of the round. This describes "
                "behaviour on open data: it does not say which line is right, and 0.8 is a convention, not a test.")
            add("")
            for line in readings:
                add(f"- {line}")
            if readings:
                add("")

    # ------------------------------------------------------- what became of each round's lead
    if contract.get("regime") == "statistical":
        lead_rows = []
        try:   # a damaged record must not cost the report
            from .diversity import SAME_LINE
            from .leads import OUTCOME_TEXT, followed_up, saved_records

            for d in followed_up(saved_records(paths), ledger.gates()):
                why = clip(str(d.get("reading") or ""), 220)
                if d.get("same_line_at") not in (None, SAME_LINE):
                    why += f" (one line at {d.get('same_line_at')} or more alike)"
                lead_rows.append([d["round"], clip(str(d.get("lead") or "(not worded: see the charters)"), 90),
                                  " ".join(d["holders"]) or "nobody", " ".join(d["without"]) or "nobody",
                                  OUTCOME_TEXT.get(d["outcome"], d["outcome"]), why])
        except Exception:
            lead_rows = []
        if lead_rows:
            add("## What became of each round's unconfirmed lead")
            add("")
            L.extend(_table(["round", "the lead", "held by", "did without it", "what became of it", "why"], lead_rows))
            add("")
            add("A lead is something that says where the gain is and that no gate has released. The director gives it to at "
                "most half of the groups. This table follows the candidates that behave like those groups' first drafts (0.8 "
                "or more alike on the dev split, unless a row says otherwise) and that those groups brought to the selection "
                "split, through that split and the gate. *Failed* means that held-out data did not support them in one test, "
                "which can also happen to a real effect; *unresolved* means that held-out data did not settle it, or that the "
                "records cannot tell the lead apart. `swarm lead tally --dir <a directory of runs>` adds these records up "
                "over runs.")
            add("")

    # --------------------------------------------------------------- provenance
    champ = (ledger.champion() or {}).get("cand_id")
    champ_msgs = [m for m in msgs if m.get("kind") == "result" and (m.get("evidence") or {}).get("cand_id") == champ]
    if champ_msgs and champ != (ledger.champion() or {}).get("baseline_cand_id"):
        add("## Where the champion came from")
        add("")
        nodes: dict[str, dict] = {}
        for cm in champ_msgs:  # a candidate is usually reported twice (dev, then selection); its lineage is both threads
            for n in bb.thread(cm["id"], max_nodes=40)["nodes"]:
                nodes.setdefault(n["id"], n)
        add(f"The champion is candidate `{champ}` (code: `candidates/{champ}/`), reported in {', '.join(m['id'] for m in champ_msgs)}. "
            "Everything upstream of those messages on the blackboard:")
        add("")
        L.extend(_table(["message", "kind", "round", "group", "by", "status", "what"],
                    [[n["id"], n["kind"], n.get("round"), n.get("channel"), n.get("author"), n.get("status"), clip(n.get("subtask") or "", 110)]
                     for n in sorted(nodes.values(), key=lambda n: n["id"])[:40]]))
        add("")
        def known(m: dict, how: str) -> str:
            # runs recorded before coordination roles had their own label stored "unseen" for them
            coordinator = str(m.get("author", "")).split(".")[0] in ("host", "director", "consolidator", "gatekeeper")
            return "role" if (how == "unseen" and coordinator) else how

        how_known: dict[str, int] = {}
        for m in msgs:
            for how in (m.get("provenance") or {}).values():
                how_known[known(m, how)] = how_known.get(known(m, how), 0) + 1
        if how_known:
            add("How authors came to know what they cited: " + ", ".join(f"{k} {v}" for k, v in sorted(how_known.items()))
                + ". (*read* and *shown* are logged contacts; *role* is a coordination role that reads the whole board.)")
            add("")
        unseen = [f"{m['id']} cites {r}" for m in msgs for r, how in (m.get("provenance") or {}).items() if known(m, how) == "unseen"]
        if unseen:
            add(f"Citations by a seat or reviewer with no recorded contact ({len(unseen)}): {', '.join(unseen[:12])}"
                + (" ..." if len(unseen) > 12 else "") + ". These are allowed but mean the lineage is not fully logged.")
            add("")

    # ------------------------------------------------------------------- credit
    if credit["groups"]:
        add("## Which lines of work paid off")
        add("")
        L.extend(_table(["group", "seats", "messages", "verified", "refuted", "credit"],
                    [[g["group"], g["seats"], g["messages"], g["verified"], g["refuted"], _fmt(g["credit"])] for g in credit["groups"]]))
        add("")
        add("Credit charges refuted claims to their author, splits duplicated findings, and passes half of every "
            "positive share to the messages it built on. It ranks contribution; it is not a measure of truth.")
        add("")
        if credit["most_valuable_messages"]:
            add("Most valuable evidence:")
            add("")
            for m in credit["most_valuable_messages"][:8]:
                add(f"- `{m['id']}` ({m['kind']}, group {m['group']}, {m['status']}): {m['subtask']}")
            add("")

    # -------------------------------------------------------------- dead ends
    dead = [m for m in msgs if m.get("kind") == "dead_end" and status[m["id"]] not in ("refuted", "superseded")]
    refuted = [m for m in msgs if status[m["id"]] == "refuted"]
    if dead or refuted:
        add("## What did not work")
        add("")
        for m in dead[:25]:
            add(f"- `{m['id']}` (group {m.get('channel')}): {clip(m.get('subtask', ''), 120)} - {clip(m.get('result', ''), 200)}")
        if len(dead) > 25:
            add(f"- ... and {len(dead) - 25} more dead ends on the blackboard")
        if refuted:
            add("")
            add(f"Claims withdrawn after verification ({len(refuted)}): " + ", ".join(f"`{m['id']}`" for m in refuted[:30]))
        add("")

    # ---------------------------------------------------------------- statistics
    if cert and cert.get("domain_statistics"):
        ds = cert["domain_statistics"]
        add("## Domain statistics")
        add("")
        if isinstance(ds.get("summary"), str) and ds["summary"]:
            add(ds["summary"])
            add("")
        for w in ds.get("warnings") or []:
            add(f"- Warning: {w}")
        if ds.get("warnings"):
            add("")
        scalars = [[k, _fmt(v)] for k, v in ds.items()
                   if k not in ("summary", "warnings") and not isinstance(v, (dict, list)) and v is not None]
        if scalars:
            L.extend(_table(["statistic", "value"], scalars))
            add("")
        for k, v in ds.items():
            if k in ("summary", "warnings") or not isinstance(v, (dict, list)) or not v:
                continue
            add(f"- **{k}**: {_brief(v)}")
        add("")
        s = cert.get("search") or {}
        if s.get("selection_trials", 0) > 1:
            add(f"The best of {s['selection_trials']} selection scores is optimistic by about {s['selection_optimism_in_standard_errors']} "
                "standard errors even when nothing real was found, which is why this report quotes the vault, not the selection split.")
            add("")

    # ---------------------------------------------------------------------- cost
    if wf and wf.get("output_tokens"):
        ot = wf["output_tokens"]
        add("## Where the tokens went")
        add("")
        L.extend(_table(["kind of work", "output tokens"], [[k, v] for k, v in (ot.get("by_kind") or {}).items()]))
        add("")
        add("These counts come from the session's shared token meter, read between phases. If anything else ran in the "
            "session while the swarm did, it is included here; the split is then indicative only.")
        usage = wf.get("usage") or {}
        if usage.get("subagent_tokens"):
            add(f"The swarm's own agents used **{usage['subagent_tokens']:,} tokens** in {usage.get('agent_count', '?')} sessions"
                + (f" over {float(usage['duration_ms']) / 60000:.0f} minutes" if usage.get("duration_ms") else "")
                + " (from the workflow's completion record). Use this figure as the swarm's cost on the ladder.")
        add("")
        share = ot.get("exploration_share")
        add(f"Share spent exploring (scouts and seats): {_fmt(share, 3)}. The rest is direction, verification, consolidation and gating. "
            "Self-organising agent groups have been measured spending about two thirds of their tokens on coordination; "
            "a designed loop should stay well below that.")
        add("")

    add("## Files")
    add("")
    add(f"- Champion code: `{paths.root.as_posix()}/candidates/{champ}/`")
    add(f"- Certificate (machine-readable): `{(paths.reports / 'certificate.json').as_posix()}`")
    add(f"- Shared context of the last round: `{paths.context.as_posix()}/`")
    add(f"- Blackboard: `{paths.msgs.as_posix()}/`, ledger: `{paths.evals.as_posix()}/`, gates: `{paths.gates.as_posix()}/`")
    add("")
    return "\n".join(L)


def cli(args, _paths, _load_json_arg):
    paths = _paths(args)
    text = build_report(paths)
    out = paths.resolve(args.out) if getattr(args, "out", None) else paths.reports / "REPORT.md"
    write_text_atomic(out, text)
    return {"report_file": out.as_posix(), "bytes": len(text.encode("utf-8")), "lines": text.count("\n") + 1}
