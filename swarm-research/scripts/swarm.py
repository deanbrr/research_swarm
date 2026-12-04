# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""swarm - command line host for a research swarm.

Every agent of the swarm, and the orchestrator, talks to a run through this one
program.  It prints exactly one JSON document on stdout; a failure is a JSON
object with an ``error`` key and exit status 2, so callers never have to parse
prose.

    uv run swarm.py init    --contract <problem>/contract.json --run <run_dir>
    uv run swarm.py --run <run_dir> state
    uv run swarm.py --run <run_dir> --key <seat key> eval  --candidate <path> --split train --seat A.1 --round 1 --stage r1e1
    uv run swarm.py --run <run_dir> --key <seat key> bb post   --file msg.json
    uv run swarm.py --run <run_dir> --key <seat key> bb search --q "transaction costs momentum" --seat A.1
    uv run swarm.py --run <run_dir> --key <host key> verify --round 1
    uv run swarm.py --run <run_dir> --key <host key> gate --auto --round 1
    uv run swarm.py --run <run_dir> --key <host key> certify

Who may run what.  ``init`` creates a run with seat keys unless told otherwise: every seat's commands
need that seat's key, and the host commands (verify, diversity, gate, lead save, vault, certify, ladder, probe,
key, token, round save, wing, panel) need the host key, or the host token with ``--token``.  See ``swarmlab/auth.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swarmlab.util import SwarmError, dumps  # noqa: E402

KIT_ROOT = Path(__file__).resolve().parent.parent
COORDINATION = ("host", "director", "consolidator", "skeptic", "verifier", "gatekeeper", "replicator", "framer", "scribe",
                "coordinator", "orchestrator", "synthesist", "scout")


# ----------------------------------------------------------------------------- input


def _read_text_any(path: str) -> str:
    """Read a text file whatever wrote it.

    Windows PowerShell 5.1 redirection writes UTF-16 with a byte-order mark, and some editors write
    cp1252; an agent that produced its message that way should not be told its JSON is invalid.
    """
    p = Path(path).expanduser()
    if not p.exists():
        raise SwarmError(f"file not found: {path}")
    if p.is_dir():
        raise SwarmError(f"{path} is a directory; give the path of a file")
    data = p.read_bytes()
    for bom, enc in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(bom):
            return data.decode(enc)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _load_json_arg(args: argparse.Namespace):
    if getattr(args, "file", None):
        text = sys.stdin.read() if args.file == "-" else _read_text_any(args.file)
    elif getattr(args, "json", None):
        text = args.json
    else:
        raise SwarmError("give the payload with --file <path.json> (recommended), --file - (stdin) or --json '<object>'")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SwarmError(f"payload is not valid JSON: {exc}")


def _object(payload, what: str) -> dict:
    if not isinstance(payload, dict):
        raise SwarmError(f"{what} must be a JSON object (named fields), not {type(payload).__name__}")
    return payload


def _paths(args: argparse.Namespace):
    from swarmlab.paths import RunPaths

    run = args.run or os.environ.get("SWARM_RUN")
    if not run:
        raise SwarmError("no run directory: pass --run <dir> before the command (or set SWARM_RUN)")
    p = RunPaths(run)
    if not p.manifest.exists():
        raise SwarmError(f"not a swarm run directory: {p.root}")
    return p


def _csv(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def _ints(value: str | None, what: str) -> list[int]:
    try:
        return [int(v) for v in _csv(value)]
    except ValueError:
        raise SwarmError(f"{what} must be a whole number or a comma list of whole numbers (got {value!r})")


def _host(args: argparse.Namespace, command: str, **detail) -> str:
    """Authenticate a host command; returns the host token for the functions that take it."""
    from swarmlab.auth import authorize_host

    return authorize_host(_paths(args), command, token=getattr(args, "token", None), key=getattr(args, "key", None), **detail)


def _keyed(p) -> bool:
    return bool(p.load_manifest().get("seat_keys"))


def _stage(args: argparse.Namespace) -> str | None:
    return getattr(args, "stage", None)


def _as_seat(p, args: argparse.Namespace, seat: str | None, command: str, need_seat: bool = True) -> None:
    """Check the caller's key for ``seat`` (and for its stage, when the key is a stage key).

    In a run with seat keys every board lookup is made as somebody: without an identity the host cannot apply
    the blind stage or log the contact.  The host key may look at anything.
    """
    from swarmlab.auth import check_seat_key, is_host_key

    if not _keyed(p) or is_host_key(p, args.key):
        return
    if not seat:
        if need_seat:
            raise SwarmError(f"`{command}` needs --seat <your seat id> in a run with seat keys (your command prefix carries the key)")
        return
    check_seat_key(p, seat, args.key, _stage(args))


def _is_coordination(seat: str | None) -> bool:
    return str(seat or "").split(".")[0] in COORDINATION


# ------------------------------------------------------------------------ commands


def cmd_init(args):
    from swarmlab.run import init_run

    if not args.run:
        raise SwarmError("init needs --run <new run directory>")
    keyed = not args.no_seat_keys
    state = init_run(args.contract, args.run, kit_root=str(KIT_ROOT), label=args.label, seat_keys=keyed)
    if keyed:
        # the creator of a keyed run works with the host key (and an orchestrator with the seat secret);
        # the host token stays in the host's directory and never needs to be handed around
        state.pop("host_token", None)
        state["credentials_note"] = (
            "host_key: put it in the host's command prefix as --key to run host commands (verify, gate, certify, key, ...). "
            "seat_secret: for an orchestration script that derives each agent's key; otherwise mint keys with "
            "`key --seat A.1,A.2`. Give a seat only its own key. Neither value is shown again by any command.")
    return state


def cmd_init_many(args):
    from swarmlab.ladder import init_many

    out = init_many(args.contract, args.root, args.count, kit_root=str(KIT_ROOT))
    out["note"] = ("each directory is a private run for ONE independent agent, created without seat keys; "
                   "the comparison is graded from the swarm run with `ladder`, and how far apart the agents ended can be "
                   "read from the pool alone with `ladder --pool-only`")
    return out


def cmd_state(args):
    from swarmlab.run import load_round_states, run_state

    state = run_state(_paths(args))
    if args.rounds:
        state["round_states"] = [{k: v for k, v in r.items() if k != "gate_output"} for r in load_round_states(_paths(args))]
    return state


def cmd_token(args):
    """Host only: the capability for sealed splits.  Audited."""
    from swarmlab.auth import read_token
    from swarmlab.ledger import Ledger

    p = _paths(args)
    if _keyed(p):
        token = _host(args, "token")
        Ledger(p).log_sealed(event="token_issued", role="host", seat="host", granted=True)
        return {"host_token": token, "note": "you already hold the host key, which every host command accepts; the token is "
                                             "only needed by code that calls the Python API"}
    Ledger(p).log_sealed(event="token_issued", role="host", seat=args.seat or "unknown", granted=True)
    return {"host_token": read_token(p),
            "note": "this run has no seat keys, so anyone who can run this command gets the capability: use such runs by "
                    "hand only. Never pass the token to an exploring agent."}


def cmd_key(args):
    """Host only: the seat keys an orchestrator hands to the agents it launches."""
    from swarmlab.auth import SEAT_ID, read_seat_secret, seat_key

    p = _paths(args)
    if not _keyed(p):
        return {"seat_keys": False, "keys": {}, "note": "this run was created without seat keys; no --key is needed"}
    _host(args, "key")
    secret = read_seat_secret(p)
    seats = _csv(args.seat)
    bad = [s for s in seats if s.split(".")[0] == "host" or not SEAT_ID.match(s)]
    if bad:
        raise SwarmError("not seat ids (letters, digits, '.', '_' and '-'; the host has no seat key to hand out)", seats=bad)
    stage = _stage(args)
    if stage:
        return {"seat_keys": True, "stage": stage, "keys": {s: seat_key(secret, s, stage) for s in seats},
                "note": f"stage keys: each works only together with --stage {stage}. Give an exploring agent the prefix "
                        f"`... --key <its key> --stage {stage}`; it then cannot read ahead of that stage or relabel its looks"}
    return {"seat_keys": True, "keys": {s: seat_key(secret, s) for s in seats},
            "note": "give each agent a command prefix that ends in --key <its own key>; never post keys anywhere. For "
                    "exploring seats prefer stage keys (add --stage <stage id>): the blind first stage then binds"}


def cmd_eval(args):
    from swarmlab.auth import check_seat_key
    from swarmlab.evaluator import run_eval

    check_seat_key(_paths(args), args.seat, args.key, _stage(args))
    return run_eval(_paths(args), args.candidate, args.split, args.seat, args.round, _stage(args), purpose="explore",
                    note=args.note, force=args.force)


def cmd_probe(args):
    """Host only: score a candidate on ANY split while framing a problem.  Marks the run as uncertifiable."""
    from swarmlab.evaluator import run_eval
    from swarmlab.ledger import Ledger
    from swarmlab.util import write_json_atomic

    p = _paths(args)
    token = _host(args, "probe", split=args.split)
    view = run_eval(p, args.candidate, args.split, "host.probe", 0, "acceptance", purpose="probe", token=token, force=args.force)
    priv = Ledger(p).private(view["id"]) or {}
    view["host_view"] = {k: priv.get(k) for k in ("score", "score_se", "metrics", "health_full")}
    if view.get("split_role") in ("dev", "aux"):
        view["note_probe"] = "an open split: any seat could have scored this with `eval`; the run is unaffected"
        return view
    # the evaluator ran on held-out data outside the gate: from here on this run cannot be certified
    manifest = p.load_manifest()
    if not manifest.get("acceptance_run"):
        manifest["acceptance_run"] = True
        write_json_atomic(p.manifest, manifest)
    view["note_probe"] = ("acceptance probe: this run has now seen its held-out data outside the gate and can never be "
                          "certified. Use it to test the evaluator, then create a fresh run for the search.")
    return view


def cmd_lint(args):
    from swarmlab.policy import lint_candidate

    p = _paths(args)
    contract = p.load_contract()
    target = Path(args.candidate)
    if not target.exists():
        raise SwarmError(f"candidate does not exist: {args.candidate}")
    violations = lint_candidate(target, contract["candidate"].get("policy"))
    return {"clean": not violations, "violations": violations,
            "allowed_imports": contract["candidate"].get("policy", {}).get("allowed_imports")}


def cmd_seat(args):
    from swarmlab.auth import check_seat_key

    p = _paths(args)
    check_seat_key(p, args.seat, args.key, _stage(args))
    d = p.seat_dir(args.seat)
    d.mkdir(parents=True, exist_ok=True)
    notebook = d / "NOTEBOOK.md"
    return {"seat": args.seat, "workdir": d.as_posix(), "notebook": notebook.as_posix(), "notebook_exists": notebook.exists()}


def _coordination_reader(p, args, command: str) -> None:
    """`bb dump` shows every message in full, with authors: coordination roles and the host only."""
    from swarmlab.auth import check_seat_key, is_host_key

    if not _keyed(p) or is_host_key(p, args.key):
        return
    seat = getattr(args, "seat", None)
    if not seat:
        raise SwarmError(f"`bb {command}` shows every message in full. In a run with seat keys it is for coordination roles: "
                         "pass --seat <your role id> (your command prefix carries the key).")
    check_seat_key(p, seat, args.key, _stage(args))
    if not _is_coordination(seat):
        raise SwarmError(f"`bb {command}` is for coordination roles (director, consolidator, synthesist, scouts, skeptics, replicator, scribe) and "
                         "the host. Exploring seats use `bb search` and `bb read`, which are logged and budgeted.")


def cmd_bb(args):
    import inspect

    from swarmlab.auth import check_seat_key
    from swarmlab.blackboard import KINDS, LIMITS, Blackboard
    from swarmlab.ledger import Ledger

    p = _paths(args)
    bb = Blackboard(p)
    contract = p.load_contract()
    decay = float(contract.get("blackboard", {}).get("decay", 0.9))
    if args.bb_cmd == "kinds":
        return {"kinds": KINDS, "limits": LIMITS,
                "fields": ["kind", "author", "round", "channel", "subtask", "result", "rationale", "refs", "evidence",
                           "confidence", "tags", "supersedes", "target", "verdict", "lens"]}
    if args.bb_cmd == "post":
        draft = _object(_load_json_arg(args), "a message")
        author = draft.get("author")
        if not isinstance(author, str) or not author:
            raise SwarmError("the message needs an author: your seat or role id, as a string")
        check_seat_key(p, author, args.key, _stage(args))
        ledger = Ledger(p)
        kwargs = {"ledger_lookup": ledger.get, "allow_duplicate": args.allow_duplicate}
        if "audit" in inspect.signature(bb.post).parameters:  # rejected attempts to cite the host's files are recorded
            kwargs["audit"] = lambda event: ledger.log_sealed(**dict({"event": "artifact_probe", "granted": False}, **event))
        stored = bb.post(draft, **kwargs)
        out = {"posted": stored["id"], "kind": stored["kind"], "evidence": stored.get("evidence"),
               "warnings": stored.get("_warnings", [])}
        if stored.get("replicates"):
            out["replicates"] = stored["replicates"]
        return out
    if args.bb_cmd == "search":
        _as_seat(p, args, args.seat, "bb search")
        hits = bb.search(
            args.q or "", k=args.k, kinds=_csv(args.kind) or None, channel=args.channel, since=args.since,
            rounds=_ints(args.round, "--round") or None, statuses=_csv(args.status) or None,
            include_open=args.include_open, include_refuted=args.include_refuted,
            exclude_author=args.seat if args.not_mine else None, decay=decay,
            seat=args.seat, stage=_stage(args),
        )
        return {"hits": hits, "count": len(hits), "note": "headers only; `bb read --ids` costs reading budget"}
    if args.bb_cmd == "read":
        if not args.seat:
            raise SwarmError("--seat is required for reads (they are logged and budgeted)")
        check_seat_key(p, args.seat, args.key, _stage(args))
        budget = contract.get("blackboard", {}).get("read_budget_per_stage")
        if _is_coordination(args.seat):
            budget = None  # coordination roles read as much as their job needs
        return bb.read(_csv(args.ids), args.seat, _stage(args) or "none", budget, args.round)
    if args.bb_cmd == "thread":
        _as_seat(p, args, args.seat, "bb thread")
        return bb.thread(args.id, seat=args.seat, stage=_stage(args))
    if args.bb_cmd == "find":
        if not (args.cand or args.eval):
            raise SwarmError("give --cand <candidate id> or --eval <evaluation id>")
        from swarmlab.blackboard import _hidden_in_blind_stage, blind_round, header

        _as_seat(p, args, args.seat, "bb find")
        msgs = bb.all(refresh=True)
        status, cited = bb.status_map(msgs), bb.cited_by(msgs)
        blind = blind_round(_stage(args)) if args.seat else None
        hits = [m for m in msgs
                if ((args.cand and (m.get("evidence") or {}).get("cand_id") == args.cand)
                    or (args.eval and (m.get("evidence") or {}).get("eval_id") == args.eval))
                and not (blind is not None and _hidden_in_blind_stage(m, args.seat, blind))]
        return {"hits": [header(m, status[m["id"]], cited.get(m["id"], [])) for m in hits], "count": len(hits)}
    if args.bb_cmd == "stats":
        msgs = bb.all(refresh=True)
        status = bb.status_map(msgs)
        out: dict = {"messages": len(msgs), "by_kind": {}, "by_status": {}, "by_channel": {}, "by_round": {}}
        for m in msgs:
            for key, val in (("by_kind", m["kind"]), ("by_channel", str(m.get("channel"))), ("by_round", str(m.get("round")))):
                out[key][val] = out[key].get(val, 0) + 1
            if status[m["id"]] != "n/a":
                out["by_status"][status[m["id"]]] = out["by_status"].get(status[m["id"]], 0) + 1
        return out
    if args.bb_cmd == "dump":
        from swarmlab.blackboard import full_view

        _coordination_reader(p, args, "dump")
        msgs = bb.all(refresh=True)
        status, cited, verdicts = bb.status_map(msgs), bb.cited_by(msgs), bb.verdicts_by_target(msgs)
        kinds, rounds = set(_csv(args.kind)), set(_ints(args.round, "--round"))
        rows = [full_view(m, status[m["id"]], cited.get(m["id"], []), verdicts.get(m["id"], []), show_author=True)
                for m in msgs
                if (not kinds or m["kind"] in kinds) and (not rounds or int(m.get("round", 0)) in rounds)
                and (not args.channel or m.get("channel") == args.channel)]
        return {"messages": rows, "count": len(rows)}
    raise SwarmError(f"unknown bb command {args.bb_cmd}")


def cmd_gate(args):
    from swarmlab.evaluator import resolve_candidate
    from swarmlab.gate import pick_challengers, run_gate_auto

    p = _paths(args)
    only = None
    if args.challenger:
        only = [resolve_candidate(p, ref)[0] for ref in args.challenger]
    if args.preview:
        if _keyed(p):
            _host(args, "gate --preview")  # the order of the finalists is host knowledge
        return pick_challengers(p, args.round, require_review=args.require_review, only=only)
    if not (args.auto or args.challenger):
        raise SwarmError("give --auto to let the rule pick the challenger, or --challenger <id> to ask for one "
                         "(it still has to qualify under the same rule)")
    token = _host(args, "gate", round=args.round)
    return run_gate_auto(p, args.round, token, seat=args.seat, require_review=args.require_review, only=only)


def cmd_vault(args):
    from swarmlab.gate import run_vault

    token = _host(args, "vault")
    return run_vault(_paths(args), token, allow_reopen=args.allow_reopen)


def cmd_ledger(args):
    from swarmlab.auth import check_seat_key, is_host_key
    from swarmlab.ledger import Ledger

    p = _paths(args)
    ledger = Ledger(p)
    contract = p.load_contract()
    if args.ledger_cmd == "summary":
        return ledger.summary(contract)
    if args.ledger_cmd == "evals":
        seat = args.seat
        if _keyed(p) and not is_host_key(p, args.key):
            # a seat sees its own evaluations; what other seats tried reaches it through the blackboard
            if not seat:
                raise SwarmError("pass --seat <your seat id>: in a run with seat keys a seat lists its own evaluations")
            check_seat_key(p, seat, args.key, _stage(args))
        rows = [e for e in ledger.evals()
                if (not seat or e.get("seat") == seat) and (not args.split or e.get("split") == args.split)]
        keep = ("id", "round", "stage", "seat", "split", "cand_id", "valid", "public_score", "health", "purpose", "error")
        return {"evals": [{k: e.get(k) for k in keep} for e in rows[-max(1, args.last):]], "count": len(rows)}
    if args.ledger_cmd == "gates":
        from swarmlab.gate import _public_gate

        return {"gates": [_public_gate(g, None) for g in ledger.gates()]}
    if args.ledger_cmd == "sealed":
        return {"events": ledger.sealed_events()}
    raise SwarmError(f"unknown ledger command {args.ledger_cmd}")


def cmd_round(args):
    from swarmlab.run import load_round_states, save_round_state

    p = _paths(args)
    if args.round_cmd == "save":
        # a round snapshot moves the host's clock (selection looks are counted from it) and feeds the stop rule
        _host(args, "round save", round=args.round)
        payload = _object(_load_json_arg(args), "a round snapshot")
        payload.pop("gate_output", None)  # only the gate writes its own output into a snapshot
        if (p.state / f"round-{int(args.round):03d}.json").exists():
            raise SwarmError(f"round {args.round} already has a snapshot; a decided round is not rewritten")
        return save_round_state(p, args.round, payload)
    return {"rounds": [{k: v for k, v in r.items() if k != "gate_output"} for r in load_round_states(p)]}


def cmd_wing(args):
    """More than one session on one run: see swarmlab/wings.py.  Host commands, in the lead and in the wings."""
    from swarmlab import wings
    from swarmlab.auth import authorize_host

    p = _paths(args)
    what = args.wing_cmd
    changes = what in ("open", "join", "done", "close", "finish")
    # waiting and looking are asked many times over; only what changes the state goes into the audit log
    authorize_host(p, f"wing {what}", token=getattr(args, "token", None), key=getattr(args, "key", None), log=changes,
                   **({"round": args.round} if getattr(args, "round", None) is not None else {}))
    if what == "open":
        return wings.open_round(p, args.round, args.expect)
    if what == "join":
        return wings.join(p, args.round, args.wing, args.groups)
    if what == "done":
        return wings.done(p, args.round, args.wing, args.posted, args.note or "")
    if what == "close":
        return wings.close_round(p, args.round)
    if what == "finish":
        return wings.finish(p, args.note or "")
    if what == "wait":
        return wings.wait(p, args.round, args.expect, args.timeout)
    if what == "next":
        return wings.next_round(p, args.after, args.timeout)
    return wings.status(p, args.round)


def cmd_panel(args):
    """The ending of a run without an evaluator: count the judges' votes (swarmlab/panel.py) and keep the record."""
    from swarmlab import panel
    from swarmlab.util import read_json, write_json_atomic

    p = _paths(args)
    if args.panel_cmd == "publish":
        # the consolidator writes the findings; the host keeps them.  Either may publish, nobody else.
        from swarmlab.auth import is_host_key
        from swarmlab.report import build_report
        from swarmlab.util import write_text_atomic

        seat = getattr(args, "seat", None)
        if getattr(args, "token", None) or (_keyed(p) and is_host_key(p, args.key)):
            _host(args, "panel publish")
        elif str(seat or "").split(".")[0] == "consolidator":
            _as_seat(p, args, seat, "panel publish")     # checks the consolidator's key in a run with seat keys
        else:
            raise SwarmError("`panel publish` is for the consolidator (--seat consolidator, with its key) or the host")
        src = p.resolve(args.file)
        if not src.is_file():
            raise SwarmError(f"no such file: {src.as_posix()}")
        text = _read_text_any(src)
        if len(text.strip()) < 200:
            raise SwarmError("the findings are too short to be the written findings (under 200 characters)")
        p.reports.mkdir(parents=True, exist_ok=True)
        target = p.reports / "FINDINGS.md"
        write_text_atomic(target, text if text.endswith("\n") else text + "\n")
        report = p.reports / "REPORT.md"
        write_text_atomic(report, build_report(p))
        return {"findings_file": target.as_posix(), "characters": len(text), "report_file": report.as_posix()}
    _host(args, "panel tally")
    ballot_file, votes_file = p.resolve(args.ballot), p.resolve(args.votes)
    for f in (ballot_file, votes_file):
        if not f.is_file():
            raise SwarmError(f"no such file: {f.as_posix()}")
    ballot = read_json(ballot_file)
    votes = read_json(votes_file)
    if isinstance(votes, dict):
        votes = votes.get("votes")
    out = panel.tally(ballot, votes)
    out["ballot_file"] = ballot_file.as_posix()
    target = p.resolve(args.out) if args.out else p.reports / "panel.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target, out)
    out["panel_file"] = target.as_posix()
    return out


def cmd_report(args):
    from swarmlab.report import build_report
    from swarmlab.util import write_text_atomic

    p = _paths(args)
    text = build_report(p)
    out = p.resolve(args.out) if args.out else p.reports / "REPORT.md"
    if out.is_dir():
        raise SwarmError(f"--out {args.out} is a directory; give a file name")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out, text)
    return {"report_file": out.as_posix(), "bytes": len(text.encode("utf-8")), "lines": text.count("\n") + 1}


def _lazy(module: str, func: str):
    def run(args):
        import importlib

        try:
            mod = importlib.import_module(f"swarmlab.{module}")
        except ModuleNotFoundError as exc:
            raise SwarmError(f"this build of the kit has no '{module}' module", detail=str(exc))
        return getattr(mod, func)(args, _paths, _load_json_arg)

    return run


def cmd_selftest(args):
    from swarmlab import selftest

    return selftest.run(verbose=args.verbose)


# -------------------------------------------------------------------------- parser


class _Parser(argparse.ArgumentParser):
    """An argument parser whose usage errors are JSON like every other failure."""

    def error(self, message):  # noqa: D102
        raise SwarmError(f"bad command line: {message}", usage=self.format_usage().strip())


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="swarm", description="Host for a research swarm run.")
    ap.add_argument("--run", help="run directory (or set SWARM_RUN)")
    ap.add_argument("--compact", action="store_true", help="single-line JSON output")
    ap.add_argument("--key", help="your key in a run with seat keys: a seat's key, or the host key for host commands")
    ap.add_argument("--stage", help="the stage you are working in (a stage key is valid only with its stage)")
    # agents put --run in different places; accept it (and --key) after the subcommand too
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--key", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--stage", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--compact", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    hostc = argparse.ArgumentParser(add_help=False)
    hostc.add_argument("--token", help="the host token (alternative to the host key in --key)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", parents=[common], help="create a run from a problem contract")
    s.add_argument("--contract", required=True)
    s.add_argument("--label")
    s.add_argument("--seat-keys", action="store_true", help="(the default; kept so that older command lines still work)")
    s.add_argument("--no-seat-keys", action="store_true",
                   help="create a run with no identity checks: any caller may act as any seat and fetch the host token. "
                        "For work by hand only")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("init-many", parents=[common],
                       help="create N separate runs from one contract (one private run per independent agent)")
    s.add_argument("--contract", required=True)
    s.add_argument("--root", required=True, help="directory that will hold agent-01, agent-02, ...")
    s.add_argument("--count", type=int, required=True)
    s.set_defaults(fn=cmd_init_many)

    s = sub.add_parser("state", parents=[common], help="what an orchestrator needs to decide the next step")
    s.add_argument("--rounds", action="store_true", help="include saved round snapshots")
    s.set_defaults(fn=cmd_state)

    s = sub.add_parser("token", parents=[common, hostc], help="HOST: the capability for sealed splits (audited)")
    s.add_argument("--seat", help="who is asking (runs without seat keys)")
    s.set_defaults(fn=cmd_token)

    s = sub.add_parser("key", parents=[common, hostc],
                       help="HOST: seat keys for the agents you are about to launch (with --stage: keys valid for that stage only)")
    s.add_argument("--seat", required=True, help="comma list of seat ids, e.g. A.1,A.2,skeptic.leakage")
    s.set_defaults(fn=cmd_key)

    s = sub.add_parser("eval", parents=[common], help="score a candidate with the frozen evaluator (the only way to get a score)")
    s.add_argument("--candidate", required=True, help="path, candidate id, E… or M… id")
    s.add_argument("--split", required=True)
    s.add_argument("--seat", required=True)
    s.add_argument("--round", type=int, default=0)
    s.add_argument("--note")
    s.add_argument("--force", action="store_true", help="re-run even if this candidate was already scored on this split")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("probe", parents=[common, hostc],
                       help="HOST, framing only: score a candidate on any split, held-out ones included. The run can then "
                            "never be certified; use a scratch run")
    s.add_argument("--candidate", required=True)
    s.add_argument("--split", required=True)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_probe)

    s = sub.add_parser("lint", parents=[common], help="check a candidate against the sandbox policy without scoring it")
    s.add_argument("--candidate", required=True)
    s.set_defaults(fn=cmd_lint)

    s = sub.add_parser("seat", parents=[common], help="create / locate a seat's persistent working directory")
    s.add_argument("--seat", required=True)
    s.set_defaults(fn=cmd_seat)

    b = sub.add_parser("bb", parents=[common], help="the evidence blackboard")
    bsub = b.add_subparsers(dest="bb_cmd", required=True)
    x = bsub.add_parser("kinds", parents=[common], help="message kinds and what must back each")
    x = bsub.add_parser("post", parents=[common], help="publish one evidence message (validated by the host)")
    x.add_argument("--file")
    x.add_argument("--json")
    x.add_argument("--allow-duplicate", action="store_true")
    x = bsub.add_parser("search", parents=[common], help="ranked headers: relevance + how much others built on it")
    x.add_argument("--q", default="")
    x.add_argument("-k", type=int, default=8)
    x.add_argument("--kind", help="comma list")
    x.add_argument("--channel")
    x.add_argument("--since", help="only messages after this id")
    x.add_argument("--round", help="comma list")
    x.add_argument("--status", help="comma list: verified,unverified,refuted,contested,open,superseded")
    x.add_argument("--include-open", action="store_true", help="include conjectures and questions")
    x.add_argument("--include-refuted", action="store_true")
    x.add_argument("--seat", help="your seat id: hits shown to you are logged as lineage")
    x.add_argument("--not-mine", action="store_true", help="hide the calling seat's own messages")
    x = bsub.add_parser("read", parents=[common], help="full text of up to 8 messages (logged; costs reading budget)")
    x.add_argument("--ids", required=True)
    x.add_argument("--seat")
    x.add_argument("--round", type=int)
    x = bsub.add_parser("thread", parents=[common], help="provenance: everything upstream of a message")
    x.add_argument("--id", required=True)
    x.add_argument("--seat", help="your seat id (required in a run with seat keys)")
    x = bsub.add_parser("find", parents=[common], help="messages that report a given candidate or evaluation")
    x.add_argument("--cand")
    x.add_argument("--eval")
    x.add_argument("--seat", help="your seat id (required in a run with seat keys)")
    x = bsub.add_parser("stats", parents=[common], help="message counts")
    x = bsub.add_parser("dump", parents=[common], help="coordination roles and the host: full messages with authors")
    x.add_argument("--kind")
    x.add_argument("--round")
    x.add_argument("--channel")
    x.add_argument("--seat", help="your role id (runs with seat keys)")
    b.set_defaults(fn=cmd_bb)

    s = sub.add_parser("gate", parents=[common, hostc], help="HOST: challenger vs incumbent on a fresh confirmation slice")
    s.add_argument("--challenger", action="append", help="ask for this candidate; it still has to qualify under the rule")
    s.add_argument("--auto", action="store_true", help="choose the challenger by rule (verified, healthy, untested, beats the incumbent on selection)")
    s.add_argument("--preview", action="store_true", help="show who would qualify; spends nothing")
    s.add_argument("--require-review", action="store_true",
                   help="only finalists that at least one reviewer examined and could not break may go to the gate")
    s.add_argument("--round", type=int, required=True)
    s.add_argument("--seat", default="gatekeeper")
    s.set_defaults(fn=cmd_gate)

    s = sub.add_parser("vault", parents=[common, hostc], help="HOST: open the vault once, at the end")
    s.add_argument("--allow-reopen", action="store_true")
    s.set_defaults(fn=cmd_vault)

    l = sub.add_parser("ledger", parents=[common], help="the trial ledger")
    lsub = l.add_subparsers(dest="ledger_cmd", required=True)
    lsub.add_parser("summary", parents=[common])
    x = lsub.add_parser("evals", parents=[common])
    x.add_argument("--seat")
    x.add_argument("--split")
    x.add_argument("--last", type=int, default=50)
    lsub.add_parser("gates", parents=[common])
    lsub.add_parser("sealed", parents=[common])
    l.set_defaults(fn=cmd_ledger)

    r = sub.add_parser("round", parents=[common], help="round snapshots for resume")
    rsub = r.add_subparsers(dest="round_cmd", required=True)
    x = rsub.add_parser("save", parents=[common, hostc], help="HOST: close a round that ran no gate")
    x.add_argument("--round", type=int, required=True)
    x.add_argument("--file")
    x.add_argument("--json")
    rsub.add_parser("list", parents=[common])
    r.set_defaults(fn=cmd_round)

    pn = sub.add_parser("panel", parents=[common], help="HOST: a run without an evaluator ends in a ranking of findings")
    pnsub = pn.add_subparsers(dest="panel_cmd", required=True)
    x = pnsub.add_parser("tally", parents=[common, hostc], help="count the judges' votes on a ballot and keep the record")
    x.add_argument("--ballot", required=True, help="the ballot (JSON list of findings), e.g. reports/ballot.json")
    x.add_argument("--votes", required=True, help="the votes (JSON list, or an object with a \"votes\" list)")
    x.add_argument("--out", help="where to keep the result (default: reports/panel.json)")
    x = pnsub.add_parser("publish", parents=[common, hostc], help="consolidator or host: keep the written findings (reports/FINDINGS.md) and rebuild the report")
    x.add_argument("--file", required=True, help="the draft, a text file inside the run")
    x.add_argument("--seat")
    pn.set_defaults(fn=cmd_panel)

    w = sub.add_parser("wing", parents=[common], help="HOST: several sessions on one run (a lead and its wings)")
    wsub = w.add_subparsers(dest="wing_cmd", required=True)
    x = wsub.add_parser("open", parents=[common, hostc], help="lead: open a round for wings by hand, or say how many are expected")
    x.add_argument("--round", type=int, required=True)
    x.add_argument("--expect", type=int, default=0)
    x = wsub.add_parser("join", parents=[common, hostc], help="wing: add seats to the open round")
    x.add_argument("--round", type=int, required=True)
    x.add_argument("--wing", required=True, help="2 to 9")
    x.add_argument("--groups", help="comma list of this wing's group ids, e.g. A2,B2")
    x = wsub.add_parser("done", parents=[common, hostc], help="wing: its seats have finished the round")
    x.add_argument("--round", type=int, required=True)
    x.add_argument("--wing", required=True)
    x.add_argument("--posted", type=int, default=0)
    x.add_argument("--note")
    x = wsub.add_parser("close", parents=[common, hostc], help="lead: verification starts; the round takes no more wings")
    x.add_argument("--round", type=int, required=True)
    x = wsub.add_parser("wait", parents=[common, hostc], help="lead: block until the wings of a round are done (at most 570 s a call)")
    x.add_argument("--round", type=int, required=True)
    x.add_argument("--expect", type=int)
    x.add_argument("--timeout", type=float)
    x = wsub.add_parser("next", parents=[common, hostc], help="wing: block until a later round is open, or the run has ended")
    x.add_argument("--after", type=int, default=0)
    x.add_argument("--timeout", type=float)
    x = wsub.add_parser("finish", parents=[common, hostc], help="lead: the run is over for wings")
    x.add_argument("--note")
    x = wsub.add_parser("status", parents=[common, hostc])
    x.add_argument("--round", type=int)
    w.set_defaults(fn=cmd_wing)

    s = sub.add_parser("verify", parents=[common, hostc], help="HOST: mechanical re-execution of a round's evidence")
    s.add_argument("--round", type=int)
    s.add_argument("--ids", help="comma list of message ids (default: all evidence up to the round that has no host verdict)")
    s.add_argument("--channel")
    s.set_defaults(fn=_lazy("verify", "cli"))

    s = sub.add_parser("credit", parents=[common], help="who contributed what: Shapley-style credit over the evidence graph")
    s.add_argument("--round", type=int)
    s.set_defaults(fn=_lazy("credit", "cli"))

    s = sub.add_parser("diversity", parents=[common, hostc],
                       help="HOST: how alike the seats' candidates were in a round (dev split; reads the ledger, evaluates nothing)")
    s.add_argument("--round", type=int, help="the round to measure (default: the latest closed round)")
    s.add_argument("--threshold", type=float, help="candidates at least this much alike count as one line (default 0.8)")
    s.add_argument("--pairs", action="store_true", help="list every pair of seats, not only the most and least alike")
    s.add_argument("--save", action="store_true",
                   help="also write context/diversity-r<N>.json for the next round's director; needs --round, and is not "
                        "written while seats of that round may still be drafting")
    s.add_argument("--replace", action="store_true", help="with --save: overwrite an earlier, different measurement of the round")
    s.set_defaults(fn=_lazy("diversity", "cli"))

    ld = sub.add_parser("lead", parents=[common],
                        help="what became of a round's unconfirmed lead, and how often such leads survive held-out data")
    ldsub = ld.add_subparsers(dest="lead_cmd", required=True)
    x = ldsub.add_parser("save", parents=[common, hostc],
                         help="HOST: record what became of the lead of a decided round (reads the ledger, evaluates nothing)")
    x.add_argument("--round", type=int, required=True)
    x.add_argument("--file", help='who held the lead: {"groups": [{"group": "A", "does_without": false}, {"group": "B", "does_without": true}]}')
    x.add_argument("--json")
    x.add_argument("--threshold", type=float, help="candidates at least this much alike count as one line (default 0.8)")
    x.add_argument("--replace", action="store_true", help="overwrite an earlier, different record of the round")
    x.add_argument("--brief", action="store_true", help="print only the summary, whether it was recorded, the outcome and the winner")
    x = ldsub.add_parser("tally", parents=[common], help="add up the lead records of every run under a directory")
    x.add_argument("--dir", help="a directory that holds runs, up to three levels down (default: the run given with --run)")
    ld.set_defaults(fn=_lazy("leads", "cli"))

    s = sub.add_parser("certify", parents=[common, hostc], help="HOST: the final verification battery and certificate")
    s.add_argument("--allow-reopen", action="store_true")
    s.add_argument("--allow-unreviewed", action="store_true",
                   help="open the vault although the champion has no replication or reviewer verdict on record")
    s.set_defaults(fn=_lazy("certify", "cli"))

    s = sub.add_parser("ladder", parents=[common, hostc], help="HOST: equal-budget ladder: did the swarm beat the same compute spent independently?")
    s.add_argument("--independent", required=True,
                   help="the independent arm: a directory holding one run directory per independent agent (see init-many)")
    s.add_argument("--swarm-cost", type=float)
    s.add_argument("--independent-cost", type=float)
    s.add_argument("--pool-only", action="store_true",
                   help="the pool check, with no swarm run: can the contract's own test tell the independent agents apart from "
                        "each other? Statistical regime: their finalists are scored once on the last confirmation slice, in a run "
                        "the command creates for itself. Exact regime: their own results are compared. Run it with --run set to "
                        "one of the pool's own runs")
    s.set_defaults(fn=_lazy("ladder", "cli"))

    s = sub.add_parser("report", parents=[common], help="assemble the final report from the run directory")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("stats", parents=[common], help="verification statistics as a calculator (psr, dsr, pbo, dm, ...)")
    s.add_argument("name")
    s.add_argument("--file")
    s.add_argument("--json")
    s.set_defaults(fn=_lazy("stats_cli", "cli"))

    s = sub.add_parser("selftest", parents=[common], help="known-answer tests for the statistics and the stores")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(fn=cmd_selftest)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
        except Exception:
            pass
    compact = "--compact" in (argv if argv is not None else sys.argv[1:])

    def fail(payload: dict) -> int:
        print(dumps(payload, indent=None if compact else 2))
        return 2

    def swarm_error(exc: SwarmError) -> int:
        payload = {"error": exc.message}
        for key, value in exc.details.items():  # a detail must never replace the message itself
            payload["cause" if key == "error" else key] = value
        return fail(payload)

    try:
        args = build_parser().parse_args(argv)
        result = args.fn(args)
    except SwarmError as exc:
        return swarm_error(exc)
    except json.JSONDecodeError as exc:
        return fail({"error": f"a file that should hold JSON does not: {exc}"})
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError) as exc:
        return fail({"error": f"cannot read or write a file: {exc}"})
    except Exception as exc:  # the promise is one JSON document, whatever went wrong
        import traceback

        traceback.print_exc(file=sys.stderr)
        return fail({"error": f"internal error in the host ({type(exc).__name__}: {exc}). This is a defect in the kit, not in "
                              "your input being merely wrong; the traceback is on stderr.", "type": type(exc).__name__})
    print(dumps(result, indent=None if compact else 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
