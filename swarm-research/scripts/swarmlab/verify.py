"""Mechanical verification: the host re-executes a round's evidence.

This is the cheap, deterministic layer of verification and it runs before any
agent spends judgement on a claim.  It answers only questions a machine can
answer with certainty:

* Is the candidate that was scored still byte-identical to its snapshot?
* Does the evaluator give the same score when run again?
* Does the candidate still pass the sandbox policy and the health gates?
* Do the artifacts that back a fact still exist, unchanged?

A failure here is *decisive*: a result that cannot be reproduced is refuted, no
matter how good the argument for it.  Passing is necessary, not sufficient -
leakage, overfitting and modelling errors are the skeptics' job.
"""

from __future__ import annotations

import math
from typing import Any

from .blackboard import Blackboard, EVIDENCE_KINDS
from .contract import all_splits
from .evaluator import candidate_entry, check_token, run_eval
from .ledger import Ledger
from .paths import RunPaths
from .policy import lint_candidate
from . import stats_core as sc
from .util import SwarmError, read_json, sha256_file, sha256_path

AUTHOR = "host.verify"


def _same(a: float | None, b: float | None, se: float | None, deterministic: bool) -> bool:
    if a is None or b is None:
        return False
    if deterministic:
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
    return abs(a - b) <= 3.0 * (se or 0.0) + 1e-9


def verify_round(paths: RunPaths, token: str, round_no: int | None = None, ids: list[str] | None = None,
                 channel: str | None = None, max_dev: int = 12) -> dict:
    contract, manifest, ledger = paths.load_contract(), paths.load_manifest(), Ledger(paths)
    if not check_token(manifest, token):
        raise SwarmError("mechanical verification is a host command and needs the host capability")
    bb = Blackboard(paths)
    msgs = bb.all(refresh=True)
    verdicts = bb.verdicts_by_target(msgs)
    cited = bb.cited_by(msgs)
    roles = all_splits(contract)
    deterministic = bool(contract["evaluator"].get("deterministic", True))
    placebo_splits = list(contract["splits"].get("placebo") or [])
    policy = contract["candidate"].get("policy")
    is_python = str(contract["candidate"].get("kind", "")).startswith("python")

    def wanted(m: dict) -> bool:
        if m.get("kind") not in EVIDENCE_KINDS:
            return False
        if ids:
            return m["id"] in ids
        if round_no is not None and int(m.get("round", 0)) > int(round_no):
            return False  # earlier rounds' evidence that never got a host verdict is picked up now
        if channel and m.get("channel") != channel:
            return False
        return not any(v.get("author", "").startswith("host") for v in verdicts.get(m["id"], []))

    targets = [m for m in msgs if wanted(m)]
    # Re-execution is the expensive part.  Every result on the split the gate ranks candidates on is
    # re-executed (in the exact regime that split is also the dev split, so no cap may apply to it: a
    # result that is never re-executed can never be released).  Results on other open splits are
    # sampled: the most cited first, up to max_dev per call; the rest get the integrity checks only.
    gate_split = contract["splits"].get("selection") or contract["splits"].get("dev")
    dev_results = [m for m in targets if (m.get("evidence") or {}).get("eval_id")
                   and roles.get((m["evidence"]).get("split")) in ("dev", "aux")
                   and (m["evidence"]).get("split") != gate_split]
    dev_results.sort(key=lambda m: len(cited.get(m["id"], [])), reverse=True)
    skip_reexec = {m["id"] for m in dev_results[max_dev:]}
    # best first, so that if the call is cut short the candidates that matter were checked
    targets.sort(key=lambda m: (((m.get("evidence") or {}).get("split") == gate_split),
                                (m.get("evidence") or {}).get("score") if isinstance((m.get("evidence") or {}).get("score"), (int, float)) else float("-inf")),
                 reverse=True)

    rows: list[dict] = []
    for m in targets:
        ev = m.get("evidence") or {}
        row: dict[str, Any] = {"id": m["id"], "kind": m["kind"], "channel": m.get("channel"), "checks": [], "verdict": None}
        problems: list[str] = []
        notes: list[str] = []

        if ev.get("eval_id"):
            rec = ledger.get(ev["eval_id"])
            priv = ledger.private(ev["eval_id"]) or {}
            if rec is None:
                problems.append(f"evaluation {ev['eval_id']} is missing from the ledger")
            else:
                cid = rec["cand_id"]
                meta = read_json(paths.candidates / f"{cid}.meta.json", default={})
                try:
                    actual = sha256_path(candidate_entry(paths, cid))
                    if meta.get("sha256") and actual != meta["sha256"]:
                        problems.append(f"candidate snapshot {cid} was modified after it was scored")
                    else:
                        row["checks"].append("snapshot intact")
                except SwarmError as exc:
                    problems.append(f"candidate snapshot unreadable: {exc.message}")
                if is_python and not problems:
                    viol = lint_candidate(candidate_entry(paths, cid), policy)
                    if viol:
                        problems.append(f"candidate violates the sandbox policy: {viol[0]['detail']}")
                    else:
                        row["checks"].append("policy clean")
                if rec.get("valid") and not problems and m["id"] not in skip_reexec:
                    again = run_eval(paths, cid, rec["split"], "host", int(m.get("round", 0)), stage="verify",
                                     purpose="replicate", token=token, force=True)
                    again_priv = ledger.private(again["id"]) or {}
                    if not again.get("valid"):
                        problems.append(f"re-execution failed: {again.get('error')}")
                    elif not _same(priv.get("score"), again_priv.get("score"), priv.get("score_se"), deterministic):
                        problems.append("re-execution gave a different score: the result is not reproducible")
                    else:
                        row["checks"].append(f"re-executed as {again['id']}: identical score")
                elif m["id"] in skip_reexec:
                    notes.append("dev result not re-executed this round (sampling cap)")
                # the "proves too much" control: on placebo data no candidate can legitimately beat the reference
                if (not problems and rec.get("valid") and roles.get(rec.get("split")) == "selection"
                        and m.get("kind") == "result" and placebo_splits):
                    for ps in placebo_splits:
                        verdict = placebo_test(paths, contract, ledger, cid, ps, token, int(m.get("round", 0)))
                        if verdict.get("fails"):
                            problems.append(
                                f"proves too much: on placebo split '{ps}', where no real effect can exist, the candidate "
                                f"beats the placebo reference by {verdict['delta']:.4g} (SE {verdict['se']:.4g}, z {verdict['z']:.2f}). "
                                "A gain on data with no signal means leakage or an artefact of the evaluation.")
                        elif verdict.get("candidate_invalid"):
                            problems.append(
                                f"cannot be checked by the placebo control: the candidate is invalid on placebo split '{ps}' "
                                f"({verdict['error']}). A result the control cannot score is not verified; make the "
                                "candidate run on data that carry no signal.")
                        elif verdict.get("error"):
                            notes.append(f"placebo check on '{ps}' could not run: {verdict['error']}")
                        else:
                            row["checks"].append(f"placebo '{ps}': no gain (z {verdict.get('z', 0):.2f})")
                health = rec.get("health") or {}
                row["health_ok"] = bool(health.get("ok", True))
                row["split_role"] = roles.get(rec.get("split"))
                row["public_score"] = rec.get("public_score")
                row["cand_id"] = cid
                if not row["health_ok"]:
                    notes.append("violates a health gate, so it is not eligible as a challenger: "
                                 + "; ".join(f"{v.get('metric')} {v.get('rule', v.get('problem', ''))}" for v in health.get("violations", [])[:3]))

        if ev.get("artifact"):
            p = paths.resolve(ev["artifact"])
            if not p.exists():
                problems.append(f"evidence artifact no longer exists: {ev['artifact']}")
            elif p.is_file() and ev.get("artifact_sha256") and sha256_file(p) != ev["artifact_sha256"]:
                problems.append(f"evidence artifact changed after it was cited: {ev['artifact']}")
            else:
                row["checks"].append("artifact intact")

        if problems:
            row["verdict"] = "refuted"
            row["problems"] = problems
        elif ev.get("eval_id") and any(c.startswith("re-executed") for c in row["checks"]):
            row["verdict"] = "verified"
        row["notes"] = notes
        rows.append(row)

        if row["verdict"]:
            text = ("Mechanical check failed: " + "; ".join(problems)) if problems else (
                "Mechanical check passed: " + "; ".join(row["checks"]) + ("." if not notes else ". Note: " + " ".join(notes)))
            draft = {
                "kind": "verdict", "author": AUTHOR, "channel": "global", "round": int(m.get("round", 0)),
                "target": m["id"], "verdict": row["verdict"], "lens": "mechanical",
                "subtask": f"Does the evidence behind {m['id']} reproduce?", "result": text,
                "rationale": f"Host re-execution of {m['id']}.", "refs": [m["id"]],
            }
            if row["verdict"] == "refuted":
                draft["decisive"] = True
            try:
                posted = bb.post(draft, ledger_lookup=ledger.get)
                row["verdict_id"] = posted["id"]
            except SwarmError as exc:
                row["post_error"] = exc.message

    sel_split = contract["splits"].get("selection")
    finalists = finalist_table(paths, round_no, sel_split)
    return {
        "round": round_no, "checked": len(rows),
        "verified": sum(1 for r in rows if r["verdict"] == "verified"),
        "refuted": sum(1 for r in rows if r["verdict"] == "refuted"),
        "integrity_only": sum(1 for r in rows if r["verdict"] is None),
        "refutations": [{"id": r["id"], "problems": r.get("problems")} for r in rows if r["verdict"] == "refuted"],
        "finalists": finalists,
    }


def placebo_test(paths: RunPaths, contract: dict, ledger: Ledger, cand_id: str, split: str, token: str, round_no: int = 0) -> dict:
    """Does the candidate show a significant gain where none can exist?

    Both the candidate and the placebo reference are scored on the placebo split (data built so that
    the inputs carry no information about the outcome) and compared with the gate's paired test.  A
    significant gain cannot be skill, so it is decisive evidence of leakage or of an evaluator artefact.
    """
    from .evaluator import snapshot_candidate
    from .gate import paired_statistic

    try:
        ref_id, _ = snapshot_candidate(paths, contract["placebo"]["reference"], int(contract["candidate"].get("max_bytes", 2_000_000)))
        ref = run_eval(paths, ref_id, split, "host", round_no, stage="placebo", purpose="replicate", token=token)
        if not ref.get("valid"):
            return {"fails": False, "error": f"the placebo reference is invalid there: {ref.get('error') or 'no reason given'}"}
        cand = run_eval(paths, cand_id, split, "host", round_no, stage="placebo", purpose="replicate", token=token)
        if not cand.get("valid"):
            # the control cannot clear what it cannot score: a candidate can fail on purpose where there is no signal
            return {"fails": False, "candidate_invalid": True, "error": cand.get("error") or "invalid on placebo data"}
        cs, rs = ledger.series(cand["id"]), ledger.series(ref["id"])
        if not cs or not rs:
            return {"fails": False, "error": "no unit scores on placebo data"}
        if contract["gate"].get("aggregate") == "sharpe":
            # The reference on placebo data is usually a flat position, whose Sharpe is undefined.  The
            # question here is simpler anyway: is the candidate's mean net return above the reference's?
            from .gate import align

            se = contract["gate"].get("se")
            _, c_arr, r_arr, _ = align(cs, rs, float(contract["gate"].get("min_shared_units", 1.0) or 1.0))
            stat = sc.paired_mean_test(c_arr, r_arr, method=se if se in ("iid", "hac", "ewc") else "ewc",
                                       lags=contract["gate"].get("hac_lags") if se == "hac" else contract["gate"].get("ewc_dof"))
        else:
            stat = paired_statistic(contract, cs, rs)
    except SwarmError as exc:
        return {"fails": False, "error": exc.message}
    z_thr = float(contract["placebo"].get("z", 2.326) or 2.326)
    import math

    significant = stat["p_one_sided"] <= sc.norm_sf(z_thr)
    fails = bool(math.isfinite(stat.get("delta", float("nan"))) and stat["delta"] > 0 and significant)
    return {"fails": fails, "delta": stat["delta"], "se": stat["se"], "z": stat["z"], "split": split, "threshold_z": z_thr}


def finalist_table(paths: RunPaths, round_no: int | None, selection_split: str | None, per_channel: int = 3,
                   with_private: bool = False) -> list[dict]:
    """Result messages on the selection split that are still standing, best first within each group.

    Ranking uses the EXACT selection scores, which only the host holds: the coarse public scores that
    seats are shown put most good candidates in the same bucket, and a rule that ranked on those would
    pick among them arbitrarily.  The exact values never leave this function unless ``with_private``.
    """
    bb = Blackboard(paths)
    ledger = Ledger(paths)
    msgs = bb.all(refresh=True)
    status = bb.status_map(msgs)
    champion = (ledger.champion() or {}).get("cand_id")
    by_channel: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for m in msgs:
        ev = m.get("evidence") or {}
        if m.get("kind") != "result" or ev.get("split") != selection_split:
            continue
        if round_no is not None and int(m.get("round", 0)) > int(round_no):
            continue
        if status[m["id"]] in ("refuted", "superseded") or not ev.get("health_ok", True) or not ev.get("valid", True):
            continue
        cid = ev.get("cand_id")
        if not cid or cid in seen or cid == champion:
            continue
        seen.add(cid)
        raw = (ledger.private(ev.get("eval_id", "")) or {}).get("score")
        by_channel.setdefault(m.get("channel", "?"), []).append({
            "message_id": m["id"], "cand_id": cid, "eval_id": ev.get("eval_id"), "channel": m.get("channel"),
            "round": m.get("round"), "selection_public_score": ev.get("score"), "status": status[m["id"]],
            "subtask": m.get("subtask"), "_raw": raw,
        })

    def rank(r: dict) -> tuple:
        return (r["_raw"] is not None, r["_raw"] if r["_raw"] is not None else 0.0)

    out: list[dict] = []
    for rows in by_channel.values():
        rows.sort(key=rank, reverse=True)
        out.extend(rows[:per_channel])
    out.sort(key=rank, reverse=True)
    for i, r in enumerate(out, start=1):
        r["rank"] = i  # by exact selection score; the score itself stays with the host
        raw = r.pop("_raw")
        if with_private:
            r["selection_raw"] = raw
    return out


def cli(args, _paths, _load_json_arg):
    from .auth import authorize_host

    args.token = authorize_host(_paths(args), "verify", token=getattr(args, "token", None), key=getattr(args, "key", None))
    return _cli(args, _paths, _load_json_arg)


def _cli(args, _paths, _load_json_arg):
    ids = [i.strip() for i in (args.ids or "").split(",") if i.strip()] or None
    return verify_round(_paths(args), args.token, args.round, ids, args.channel)
