"""The certificate: what was checked, how, what it showed, and what was NOT checked.

Exploration is allowed to be noisy because it ends here.  The certificate is assembled by the host
from the ledger, the blackboard and one look at the vault; no agent's opinion enters it.  Each line
is a check with its scope, so a reader can see exactly which claim rests on which evidence and
where the evidence stops.  That last part matters: the lesson of the machine-checked mathematics
results is that "the checker accepted it" is a statement about the thing that was checked, which
is not always the thing that was claimed.

Tiers
-----
certified        the champion beats the baseline on the vault by the contract's test, it
                 reproduces, nothing refutes it, and the secondary checks that exist all pass.
supported        it beats the baseline on the vault, but a secondary check is missing,
                 inconclusive or adverse (no clean-room replication, a contested red team, a
                 multiplicity-adjusted statistic below its bar).
unconfirmed      it does not beat the baseline on the vault.  Whatever the selection scores said,
                 the improvement is not established.
refuted          a decisive check failed: not reproducible, a placebo gain, a tampered artifact,
                 or an integrity violation.
no_improvement   the swarm never released a challenger; the vault stays sealed for a later run.
"""

from __future__ import annotations

import math
from typing import Any

from . import stats_core as sc
from .blackboard import Blackboard
from .contract import all_splits, data_intact, evaluator_intact
from .evaluator import candidate_entry, check_token, run_eval
from .gate import run_vault
from .ledger import Ledger
from .paths import RunPaths
from .policy import lint_candidate
from .util import SwarmError, now_iso, read_json, sha256_path, write_json_atomic

HOST_SEATS = ("host", "gatekeeper", "verifier", "certifier", "orchestrator", "coordinator")


def _check(checks: list, name: str, result: str, scope: str, detail: str = "", **extra: Any) -> None:
    row = {"check": name, "result": result, "scope": scope, "detail": detail}
    row.update(extra)
    checks.append(row)


def _domain_profile(contract: dict, ledger: Ledger, champ_id: str, vault: dict) -> dict:
    """Multiplicity-adjusted and domain-specific statistics; never raises."""
    profile = (contract.get("verification") or {}).get("profile") or contract.get("domain")
    sel = contract["splits"].get("selection")
    ppy = float(contract["objective"].get("periods_per_year", 1.0) or 1.0)
    out: dict[str, Any] = {"profile": profile}
    try:
        if profile == "finance":
            from . import stats_finance as sf

            cands, _, matrix = ledger.trial_matrix(sel)
            champ_series = next((ledger.series(e["id"]) for e in ledger.find(champ_id, sel)), None)
            vault_series = ledger.series(vault.get("champion_eval", "")) if vault.get("champion_eval") else None
            out.update(sf.certificate_profile(
                (champ_series or {}).get("unit_scores"), matrix if matrix.size else None,
                (vault_series or {}).get("unit_scores"), ppy))
        elif profile == "predictive":
            from . import stats_predictive as sp

            cs = ledger.series(vault.get("champion_eval", "")) if vault.get("champion_eval") else None
            bs = ledger.series(vault.get("baseline_eval", "")) if vault.get("baseline_eval") else None
            _, _, matrix = ledger.trial_matrix(sel)
            if cs and bs:
                out.update(sp.certificate_profile(cs["unit_scores"], bs["unit_scores"],
                                                  h=int((contract.get("verification") or {}).get("options", {}).get("horizon", 1)),
                                                  clusters=cs.get("unit_clusters"), trial_matrix=matrix if matrix.size else None))
            else:
                out["note"] = "no vault series available for the predictive profile"
        elif profile == "optimization":
            from . import opt_verify as ov

            bound = None
            for split, role in all_splits(contract).items():
                if role == "aux" and "bound" in split:
                    scores = [(ledger.private(e["id"]) or {}).get("score") for e in ledger.evals()
                              if e.get("split") == split and e.get("valid")]
                    scores = [s for s in scores if s is not None]
                    if scores:
                        bound = max(scores)
            sense = (contract.get("verification") or {}).get("options", {}).get("sense", "min")
            out.update(ov.certificate_profile(vault.get("champion_score"), bound, sense=sense, baseline_score=vault.get("baseline_score")))
        else:
            out["note"] = "no domain profile for this problem"
    except ModuleNotFoundError as exc:
        out["error"] = f"domain module not available: {exc}"
    except Exception as exc:  # a statistics failure must not lose the certificate
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _g(x: Any) -> str:
    """A number for a sentence: five significant digits, or the value as it is when it is not a number."""
    return f"{x:.5g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _replication_check(paths: RunPaths, contract: dict, ledger: Ledger, champ_id: str, verdict: dict, token: str) -> dict:
    """What the host can establish about one replication verdict.

    A replication is a claim the host can test: the replicator scored a candidate it rebuilt, so the
    evaluation it cites exists, belongs to it, is of a DIFFERENT candidate than the champion, and its
    per-unit dev scores either track the champion's or do not.  A verdict that cites no such evaluation is
    a sentence, and does not count ("backed" is False).
    """
    import numpy as np

    out = {"verdict_id": verdict.get("id"), "by": verdict.get("author"), "claims": verdict.get("verdict"),
           "backed": False, "result": "warn", "detail": ""}
    eid = (verdict.get("evidence") or {}).get("eval_id")
    rec = ledger.get(eid) if eid else None
    roles = all_splits(contract)
    if rec is None:
        out["detail"] = "the verdict cites no evaluation of the replicator's own"
        return out
    if rec.get("seat") != verdict.get("author"):
        out["detail"] = f"the cited evaluation {eid} was not requested by the replicator"
        return out
    if rec.get("cand_id") == champ_id:
        out["detail"] = f"the cited evaluation {eid} is of the champion's own snapshot: nothing was rebuilt"
        return out
    if not rec.get("valid") or roles.get(rec.get("split")) not in ("dev", "aux"):
        out["detail"] = f"the cited evaluation {eid} is not a valid score on an open split"
        return out
    mine = ledger.series(eid)
    ref_eval = next(iter(ledger.find(champ_id, rec["split"])), None)
    if ref_eval is None:  # the champion was never scored on that open split: score it now
        view = run_eval(paths, champ_id, rec["split"], "host", purpose="certify", token=token, stage="certify")
        ref_eval = view if view.get("valid") else None
    ref = ledger.series(ref_eval["id"]) if ref_eval else None
    a = np.asarray((mine or {}).get("unit_scores") or [], dtype=float)
    b = np.asarray((ref or {}).get("unit_scores") or [], dtype=float)
    if a.size == 0 or a.shape != b.shape:
        out["detail"] = "the rebuilt candidate and the champion were not scored on the same units"
        return out
    out["backed"] = True
    same = bool(np.max(np.abs(a - b)) <= 1e-9 * max(1.0, float(np.max(np.abs(b)))))
    corr = 1.0 if same else (float(np.corrcoef(a, b)[0, 1]) if float(a.std()) > 0 and float(b.std()) > 0 else float("nan"))
    out.update({"rebuilt_candidate": rec.get("cand_id"), "eval_id": eid, "split": rec.get("split"),
                "correlation": None if corr != corr else round(corr, 5), "max_abs_unit_difference": float(np.max(np.abs(a - b))),
                "rebuilt_score": (ledger.private(eid) or {}).get("score"),
                "champion_score": (ledger.private(ref_eval["id"]) or {}).get("score")})
    behaves = corr == corr and corr >= 0.995
    told = f"rebuilt candidate {rec.get('cand_id')} ({eid}): correlation with the champion's per-unit scores " \
           f"{'n/a' if corr != corr else format(corr, '.4f')}, largest per-unit difference {out['max_abs_unit_difference']:.3g}"
    if verdict.get("verdict") == "verified":
        out["result"] = "pass" if behaves else "fail"
        out["detail"] = told + ("" if behaves else "; the replicator says 'verified' but the rebuild does not behave like the champion (0.995 needed)")
    elif verdict.get("verdict") == "refuted":
        out["result"] = "warn" if behaves else "fail"
        out["detail"] = told + ("; the replicator says 'refuted' although the rebuild behaves like the champion" if behaves else "; the rebuild behaves differently")
    else:
        out["detail"] = told + "; the replicator's verdict is inconclusive"
    return out


def _lineage_problems(contract: dict, ledger: Ledger, champion: dict) -> list[str]:
    """Does the champion follow from the host's own records?  (Empty list = yes.)

    The pointer that names the champion and the gate records agents read are ordinary files.  Before
    anything is certified the host re-derives the lineage from what only it wrote: its copies of the gate
    records and the per-unit series of the evaluations those gates ran.  A champion no gate released, or
    a "release" whose statistic does not reproduce from the stored series, is not certified.
    """
    from .gate import paired_statistic, passes

    host_gates = ledger.host_gates()
    if host_gates is None:
        return []  # a run recorded before the host kept its own copies: nothing to re-derive
    problems: list[str] = []
    derived = ledger.derived_champion()
    if champion.get("cand_id") != derived:
        problems.append(f"the champion pointer names {champion.get('cand_id')} but the host's gate records release {derived}")
    public = {g["id"]: g for g in ledger.gates()}
    for g in host_gates:
        pub = public.get(g["id"])
        if pub is None or pub.get("decision") != g.get("decision") or pub.get("champion_after") != g.get("champion_after"):
            problems.append(f"the public record of gate {g['id']} does not match the host's copy")
        if g.get("decision") != "released" or g.get("regime") != "statistical":
            continue
        winner = next((r for r in g.get("challengers", []) if r.get("cand_id") == g.get("champion_after")), None)
        inc, cha = ledger.series(g.get("incumbent_eval", "")), ledger.series((winner or {}).get("eval_id", ""))
        if not winner or not inc or not cha:
            problems.append(f"gate {g['id']} released a candidate but the evaluations it rests on are not in the host's store")
            continue
        try:
            stat = paired_statistic(contract, cha, inc)
        except SwarmError as exc:
            problems.append(f"gate {g['id']}: the release cannot be recomputed ({exc.message})")
            continue
        if not passes(stat, float(g.get("z_threshold", contract["gate"]["z"])), float(g.get("min_effect", 0.0) or 0.0),
                      bool(contract["gate"].get("require_wilcoxon"))):
            problems.append(f"gate {g['id']}: recomputed from the stored series, the challenger does not pass (z {stat.get('z', 0.0):.2f})")
    return problems


def certify(paths: RunPaths, token: str, allow_reopen: bool = False, allow_unreviewed: bool = False) -> dict:
    contract, manifest, ledger = paths.load_contract(), paths.load_manifest(), Ledger(paths)
    if not check_token(manifest, token):
        raise SwarmError("certification is a host command and needs the host capability")
    if manifest.get("acceptance_run"):
        raise SwarmError(
            "this run was used for acceptance probes of held-out splits (`swarm probe`), so nothing in it can be "
            "certified: its held-out data has been looked at outside the gate. Create a fresh run for the search.")
    bb = Blackboard(paths)
    msgs = bb.all(refresh=True)
    status = bb.status_map(msgs)
    verdicts = bb.verdicts_by_target(msgs)
    champion = ledger.champion() or {}
    champ_id, base_id = champion.get("cand_id"), champion.get("baseline_cand_id")
    regime = contract["regime"]
    sel = contract["splits"].get("selection") or contract["splits"].get("dev")
    checks: list[dict] = []
    reasons: list[str] = []
    decisive_fail = False
    secondary_gap = False

    # ------------------------------------------------------------------- integrity
    ok_eval, _ = evaluator_intact(contract)
    _check(checks, "evaluator unchanged", "pass" if ok_eval else "fail",
           "the evaluator directory hashes to the value frozen when the run started")
    data = data_intact(contract)
    _check(checks, "data unchanged", "pass" if data["ok"] else "fail",
           "public and held-out data directories match their fingerprints from the start of the run",
           detail="" if data["ok"] else f"changed: {[c['which'] for c in data['changed']]}")
    sealed = ledger.sealed_events()
    denied = [s for s in sealed if not s.get("granted")]
    odd = [s for s in sealed if s.get("granted") and s.get("event") == "eval_request"
           and not str(s.get("seat", "")).startswith(HOST_SEATS)]
    issued = [s for s in sealed if s.get("event") in ("token_read", "token_issued") and s.get("granted")]
    vault_split = contract["splits"].get("vault")
    early_vault = [s for s in sealed if s.get("granted") and s.get("event") == "eval_request" and vault_split
                   and s.get("split") == vault_split and s.get("purpose") not in ("vault", "ladder")]
    keyed = bool(manifest.get("seat_keys"))
    access = "fail" if (odd or early_vault) else ("warn" if (denied or (keyed and issued)) else "pass")
    _check(checks, "held-out data access", access,
           "every request that went through the host (an evaluation on a held-out split, a host command, the issue of the "
           "host token), granted or denied, is in the audit log; this does not detect a process that read the files directly",
           detail=(f"{len(sealed)} events; {len(denied)} denied; {len(odd)} held-out evaluations granted to a non-host seat; "
                   f"{len(early_vault)} evaluations on the vault outside certification; host token issued {len(issued)} time(s)"),
           denied_by=sorted({str(s.get('seat')) for s in denied}), granted_to_non_host=sorted({str(s.get('seat')) for s in odd}))
    if not ok_eval or not data["ok"] or odd or early_vault:
        decisive_fail = True
        reasons.append("integrity: the evaluator, the data, or held-out access was compromised")
    else:
        if denied:
            reasons.append(f"{len(denied)} denied attempt(s) to reach held-out data or a host command were logged (see the audit trail)")
        if keyed and issued:
            reasons.append(f"the host token was issued {len(issued)} time(s) through `swarm token`; in a run with seat keys no "
                           "agent needs it, so check who asked (audit trail)")
    lineage_problems = _lineage_problems(contract, ledger, champion)
    _check(checks, "lineage follows from the host's records", "fail" if lineage_problems else "pass",
           "the champion is the one the host's own gate records release, and each release is recomputed from the stored "
           "per-unit series of the evaluations it rests on",
           detail="; ".join(lineage_problems[:3]))
    if lineage_problems:
        decisive_fail = True
        reasons.append("the champion does not follow from the host's gate records: " + lineage_problems[0])

    gates = ledger.gates(private=True)
    alpha = sc.norm_sf(float(contract["gate"]["z"]))
    stat_gates = [g for g in gates if g.get("regime") == "statistical"]
    lineage = {
        "gates_attempted": len(gates), "releases": sum(1 for g in gates if g.get("decision") == "released"),
        "per_gate_alpha": alpha if regime == "statistical" else None,
        "chance_of_at_least_one_false_release_if_all_challengers_were_null":
            (1.0 - (1.0 - alpha) ** len(stat_gates)) if (regime == "statistical" and contract["gate"].get("alpha_schedule") != "spending") else
            (alpha if regime == "statistical" else None),
        "history": [{"gate": g["id"], "round": g.get("round"), "decision": g.get("decision"), "slice": g.get("slice"),
                     "challengers": [{"cand_id": r["cand_id"], "outcome": r["outcome"], "delta": (r.get("stat") or {}).get("delta"),
                                      "se": (r.get("stat") or {}).get("se"), "z": (r.get("stat") or {}).get("z"),
                                      "median_unbiased_delta": (r.get("stat") or {}).get("median_unbiased_delta"),
                                      "mde80": (r.get("stat") or {}).get("mde80")} for r in g.get("challengers", [])]}
                    for g in gates],
    }
    trials = ledger.summary(contract)
    n_trials = trials.get("selection_trials", 0)

    cert: dict[str, Any] = {
        "schema": "swarm-certificate/1", "ts": now_iso(), "run": paths.root.as_posix(), "problem": contract.get("name"),
        "domain": contract.get("domain"), "regime": regime, "objective": contract.get("objective"),
        "champion": champ_id, "baseline": base_id, "contract_sha256": contract.get("_sha256"),
        "evaluator_sha256": contract["evaluator"].get("sha256"), "lineage": lineage,
        "search": {"selection_trials": n_trials, "evaluations": trials.get("evaluations"), "by_split": trials.get("by_split"),
                   "selection_optimism_in_standard_errors": round(sc.expected_max_normal(max(1, n_trials)), 3) if n_trials > 1 else 0.0,
                   # the familiar "t > 2" (or "t > 3") hurdle is too lax once many candidates were tried:
                   # this is the two-sided 5% Bonferroni hurdle for the number of candidates in the ledger
                   "selection_t_hurdle_for_this_many_trials": round(sc.norm_ppf(1.0 - 0.025 / max(1, n_trials)), 3),
                   "note": "the best of N noisy selection scores is inflated by about this many standard errors even with no real "
                           "effect; this is why selection scores are never reported as results"},
    }

    # --------------------------------------------------------- nothing was released
    if not champ_id or champ_id == base_id:
        cert.update({"tier": "no_improvement", "checks": checks, "vault": None,
                     "headline": "No challenger was released: the baseline is still the incumbent. The vault was left sealed.",
                     "reasons": reasons + ["no challenger passed the release gate"],
                     "unchecked": ["nothing to certify"]})
        write_json_atomic(paths.reports / "certificate.json", cert)
        return _summary(cert, paths)

    # ------------------------------------------------------- the champion's record
    champ_msgs = [m for m in msgs if m.get("kind") == "result" and (m.get("evidence") or {}).get("cand_id") == champ_id]
    champ_sel = [m for m in champ_msgs if (m.get("evidence") or {}).get("split") == sel] or champ_msgs
    from .auth import role_of
    from .blackboard import standing_verdicts

    posted = [v for m in champ_msgs for v in verdicts.get(m["id"], [])]
    # only verdicts that still stand count: one its reviewer withdrew proves nothing either way
    all_verdicts = [v for m in champ_msgs for v in standing_verdicts(verdicts.get(m["id"], []))]
    standing_ids = {v["id"] for v in all_verdicts}
    mech = [v for v in all_verdicts if role_of(v.get("author")) == "host" and v.get("lens") == "mechanical"]
    reviewers = [v for v in all_verdicts if role_of(v.get("author")) == "skeptic"]
    skeptic = [v for v in reviewers if v.get("verdict") in ("verified", "refuted")]   # an inconclusive verdict settled nothing
    redteam = [v for v in skeptic if str(v.get("lens", "")).startswith("redteam")]
    repl = [v for v in all_verdicts if v.get("lens") == "replication" and role_of(v.get("author")) == "replicator"]
    repl_checks = [_replication_check(paths, contract, ledger, champ_id, v, token) for v in repl]
    repl_backed = [c for c in repl_checks if c["backed"]]
    cert["champion_record"] = {
        "result_messages": [m["id"] for m in champ_msgs], "status": {m["id"]: status[m["id"]] for m in champ_msgs},
        "verdicts": [{"id": v["id"], "by": v.get("author"), "lens": v.get("lens"), "verdict": v.get("verdict"),
                      "standing": v["id"] in standing_ids, "why": (v.get("result") or "")[:400]} for v in posted],
        "replication_checks": repl_checks,
        "reported_by": sorted({m.get("author") for m in champ_msgs}), "groups": sorted({m.get("channel") for m in champ_msgs}),
    }

    meta = read_json(paths.candidates / f"{champ_id}.meta.json", default={})
    try:
        intact = (not meta.get("sha256")) or sha256_path(candidate_entry(paths, champ_id)) == meta["sha256"]
    except SwarmError:
        intact = False
    _check(checks, "champion snapshot intact", "pass" if intact else "fail", "the scored code is byte-identical to its snapshot")
    if str(contract["candidate"].get("kind", "")).startswith("python"):
        viol = lint_candidate(candidate_entry(paths, champ_id), contract["candidate"].get("policy")) if intact else []
        _check(checks, "sandbox policy", "pass" if not viol else "fail",
               "static check that the candidate touches no file, network or interpreter facility; not a security sandbox",
               detail="; ".join(v["detail"] for v in viol[:3]))
        if viol:
            decisive_fail = True
            reasons.append("the champion violates the candidate sandbox policy")
    if not intact:
        decisive_fail = True
        reasons.append("the champion's snapshot was modified after scoring")

    first_look = regime == "statistical" and not ledger.vault_opens()
    if first_look and not decisive_fail and not allow_unreviewed and (not repl_backed or not skeptic):
        missing = []
        if not repl_backed:
            missing.append("replication verdict that cites the replicator's own evaluation of a rebuilt candidate"
                           + (f" ({repl_checks[-1]['detail']})" if repl_checks else ""))
        if not skeptic:
            missing.append("reviewer verdict of 'verified' or 'refuted'" + (" (the ones on record are inconclusive)" if reviewers else ""))
        raise SwarmError(
            "the vault can be opened once, and this champion has not been through certification review: there is no "
            + " and no ".join(missing) + " on its result messages. Run the method card, the replication and the red team "
            "first (the loop's certification phase does), or pass --allow-unreviewed to open the vault anyway; the "
            "certificate can then be 'supported' at best.", champion=champ_id, result_messages=[m["id"] for m in champ_msgs])

    # reproducibility: score it again, now
    # (on a split where the champion already has a recorded score: the selection split, else the dev split)
    repro_split = next((sp for sp in (sel, contract["splits"].get("dev")) if sp and ledger.find(champ_id, sp)), None)
    if intact and repro_split is None:
        _check(checks, "reproducible", "not run",
               "the champion has no recorded score on the selection or dev split to compare a re-run with")
        secondary_gap = True
        reasons.append("the champion was never scored on the selection or dev split, so its reproducibility could not be checked")
    elif intact:
        again = run_eval(paths, champ_id, repro_split, "host", purpose="certify", token=token, stage="certify", force=True)
        first = next((ledger.private(e["id"]) for e in ledger.find(champ_id, repro_split) if e["id"] != again["id"]), None) or {}
        now_priv = ledger.private(again["id"]) or {}
        same = (again.get("valid") and first.get("score") is not None
                and math.isclose(first["score"], now_priv.get("score", float("nan")), rel_tol=1e-6, abs_tol=1e-9))
        if not contract["evaluator"].get("deterministic", True) and again.get("valid") and first.get("score") is not None:
            same = abs(first["score"] - now_priv.get("score", float("nan"))) <= 3.0 * (first.get("score_se") or 0.0) + 1e-9
        _check(checks, "reproducible", "pass" if same else "fail",
               f"re-running the frozen evaluator on the split '{repro_split}' returns the recorded score")
        if not same:
            decisive_fail = True
            reasons.append("the champion's score does not reproduce")

    if any(v.get("verdict") == "refuted" and v.get("decisive") for v in all_verdicts):
        decisive_fail = True
        reasons.append("a decisive mechanical check refuted the champion")
    mech_result = ("pass" if any(v.get("verdict") == "verified" for v in mech) and not any(v.get("verdict") == "refuted" for v in mech)
                   else ("fail" if any(v.get("verdict") == "refuted" for v in mech) else "not run"))
    _check(checks, "mechanical verification", mech_result,
           "host re-execution during the round: snapshot, policy, identical score, placebo control where the contract defines one",
           detail=f"{len(mech)} host verdict(s)")
    if mech_result == "not run":
        secondary_gap = True
        reasons.append("the champion's result was never re-executed by the host during the search (`verify`)")

    placebo_splits = list(contract["splits"].get("placebo") or [])
    if placebo_splits and intact:
        from .verify import placebo_test

        for ps in placebo_splits:
            res = placebo_test(paths, contract, ledger, champ_id, ps, token)
            _check(checks, f"placebo control ({ps})", "fail" if res.get("fails") else ("warn" if res.get("error") else "pass"),
                   "on data built so that no real effect can exist, the champion shows no significant gain over the placebo reference",
                   detail=res.get("error") or f"gain {res.get('delta', float('nan')):.4g}, SE {res.get('se', float('nan')):.4g}, z {res.get('z', 0.0):.2f}")
            if res.get("fails"):
                decisive_fail = True
                reasons.append(f"the champion shows a significant gain on placebo data ({ps}): leakage or an evaluation artefact")
            elif res.get("error"):
                # a control that could not run has not cleared the champion: like any missing secondary check
                secondary_gap = True
                reasons.append(f"the placebo control on {ps} could not be run: {res['error']}")
    elif regime == "statistical":
        _check(checks, "placebo control", "not run",
               "the contract defines no placebo split, so there is no control case on which a gain must NOT appear")

    n_ref_sk = sum(1 for v in skeptic if v.get("verdict") == "refuted")
    n_ver_sk = sum(1 for v in skeptic if v.get("verdict") == "verified")
    if skeptic:
        res = "pass" if n_ref_sk == 0 else "fail"  # one demonstrated failure is not outvoted by reviewers who found none
        _check(checks, "adversarial review", res,
               "reviewer agents, one lens each, posted verdicts on the champion; a refutation had to carry its "
               "demonstration, a 'verified' verdict is the reviewer's word that its attacks failed. All reviewers are "
               "instances of one model family, so their errors are correlated: treat this as weaker than it looks",
               detail=f"{n_ver_sk} could not break it, {n_ref_sk} refuted it, {len(reviewers) - len(skeptic)} inconclusive; "
                      f"of these {len(redteam)} were the final red team; {len(posted) - len(all_verdicts)} verdict(s) were withdrawn")
        if res == "fail":
            secondary_gap = True
            reasons.append(f"{n_ref_sk} reviewer verdict(s) refute the champion (see champion_record.verdicts); reviewers who "
                           "found nothing do not cancel a demonstrated failure")
    else:
        _check(checks, "adversarial review", "not run", "no standing reviewer verdict of 'verified' or 'refuted' targets the champion")
        secondary_gap = True
        reasons.append("no adversarial review of the champion was recorded")

    if repl_checks:
        last = repl_checks[-1]
        _check(checks, "clean-room replication", last["result"],
               "the replicator's rebuilt candidate was scored by the evaluator, and the host compared its per-unit "
               "dev scores with the champion's (correlation, largest difference). The host cannot check that the rebuild "
               "was made without seeing the champion's code: that rests on the replicator's instructions",
               detail=last["detail"])
        if last["result"] != "pass":
            secondary_gap = True
            reasons.append("the replication did not reproduce the champion: " + last["detail"] if last["result"] == "fail"
                           else "the replication is not established: " + last["detail"])
    else:
        _check(checks, "clean-room replication", "not run", "no standing replication verdict by the replicator targets the champion")
        secondary_gap = True
        reasons.append("no clean-room replication was recorded")

    # ------------------------------------------------------------------- the vault
    vault: dict[str, Any] = {}
    stored_vault = read_json(paths.reports / "vault.json", default=None)
    if decisive_fail:
        _check(checks, "vault", "not run", "the vault was left sealed because a decisive check had already failed")
    else:
        # Re-running certify must not take a second look at the vault: if it was already opened for this
        # same champion, the stored result is reused as it is.
        stored = stored_vault
        if stored and stored.get("champion") == champ_id and (regime != "statistical" or ledger.vault_opens()) and not allow_reopen:
            vault = dict(stored, reused_from=stored.get("ts"))
        else:
            vault = run_vault(paths, token, allow_reopen=allow_reopen)
        if regime == "statistical":
            stat = vault.get("vs_baseline") or {}
            healthy = bool((vault.get("champion_health") or {}).get("ok", True))
            res = "pass" if (vault.get("beats_baseline") and healthy) else "fail"
            needs = _needs(contract, stat)
            _check(checks, "vault: champion vs baseline", res,
                   "one paired test on data no decision of this run depended on; this is the only unbiased estimate in the run",
                   detail=(f"paired gain {stat.get('delta', float('nan')):.5g}, SE {stat.get('se', float('nan')):.5g}, "
                           f"z {stat.get('z', 0.0):.2f} ({needs}); champion {_g(vault.get('champion_score'))}, "
                           f"baseline {_g(vault.get('baseline_score'))}, {vault.get('n_units')} units") if stat else "no paired statistic")
            if vault.get("stained"):
                secondary_gap = True
                reasons.append("the vault had been opened before: this is not a first look")
            if not healthy:
                # a hard health limit is part of the contract: on a confirmation slice the same violation is a rejection
                vault["beats_baseline"] = False
                reasons.append("the champion violates a hard health limit on the vault, so it does not meet the contract on untouched data")
        else:
            vault["beats_baseline"] = bool((vault.get("improvement") or 0) > 0 and vault.get("champion_valid"))
            res = "pass" if (vault.get("improvement") or 0) > 0 and vault.get("champion_valid") and vault.get("reproducible") is not False else "fail"
            _check(checks, "final exact check", res,
                   "the independent checker accepts the champion and its recomputed objective improves on the baseline",
                   detail=f"champion {vault.get('champion_score')}, baseline {vault.get('baseline_score')}, improvement {vault.get('improvement')}")

    profile = _domain_profile(contract, ledger, champ_id, vault) if vault else {"note": "not computed"}
    dsr = profile.get("dsr") if isinstance(profile.get("dsr"), (int, float)) else (profile.get("dsr") or {}).get("dsr") if isinstance(profile.get("dsr"), dict) else None
    if contract.get("domain") == "finance" and vault:
        if dsr is None:
            _check(checks, "deflated Sharpe ratio", "not run", "not computable from this run's trials", detail=str(profile.get("error") or ""))
        else:
            # Informational, not a gate: it describes the SELECTION period, which the champion was chosen
            # on, and "DSR > 0.95" is far stricter than a 5% test (its size is well under 1% once tens of
            # trials are involved).  The vault comparison above is the pre-registered test.
            _check(checks, "deflated Sharpe ratio", "info",
                   "how distinguishable the champion's selection-period Sharpe is from the best of that many skill-less "
                   "trials; describes the search, does not decide the tier",
                   detail=f"DSR {dsr:.3f} over {n_trials} trials (0.95 is the conventional, conservative bar)")
    if contract.get("domain") == "optimization" and vault and profile.get("consistent") is False:
        _check(checks, "certified optimality gap", "fail",
               "the checked bound lies on the wrong side of the checked objective: one of the evaluator's two checks "
               "(the solution checker or the bound checker) must be wrong",
               detail=str(profile.get("status") or "inconsistent"))
        decisive_fail = True
        reasons.append("the bound and the objective contradict each other: the evaluator's checks cannot both be right")
    elif contract.get("domain") == "optimization" and vault:
        g = profile.get("gap") or {}
        if g.get("rel") is not None:
            _check(checks, "certified optimality gap", "pass" if g["rel"] <= 0.01 else "info",
                   "distance between the checked objective and the best independently checked bound",
                   detail=f"relative gap {g['rel']:.4%}")
        else:
            _check(checks, "certified optimality gap", "not run", "no independently checked bound was produced: optimality is unproven")

    # ------------------------------------------------------------------------ tier
    primary = bool(vault) and (vault.get("beats_baseline") if regime == "statistical" else
                               ((vault.get("improvement") or 0) > 0 and vault.get("champion_valid")))
    if decisive_fail:
        tier = "refuted"
    elif not primary:
        tier = "unconfirmed"
        reasons.insert(0, "the champion does not beat the baseline on the vault by the contract's test"
                       if regime == "statistical" else "the champion does not improve on the baseline under the final exact check")
    elif secondary_gap:
        tier = "supported"
    else:
        tier = "certified"

    stat = (vault.get("vs_baseline") or {}) if vault else {}
    where = "on untouched data" if regime == "statistical" else "under the independent checker"
    headline = {
        "certified": f"Certified: the champion beats the baseline {where}, reproduces, and survived every check that was run.",
        "supported": f"Supported: the champion beats the baseline {where}, but at least one secondary check is missing or adverse.",
        "unconfirmed": ("Unconfirmed: the improvement did not hold on untouched data." if regime == "statistical"
                        else "Unconfirmed: the champion does not improve on the baseline under the final exact check."),
        "refuted": "Refuted: a decisive check failed. Do not use this result.",
    }[tier]
    cert.update({
        "tier": tier, "headline": headline, "reasons": reasons, "checks": checks, "vault": vault or None,
        "domain_statistics": profile,
        "unchecked": [
            "whether the frozen evaluator measures what you actually care about (its cost model, its data, its metric)",
            "performance after the last date or instance in the data, and under conditions absent from it",
            "processes that read held-out files directly instead of going through the evaluator (the audit log cannot see them)",
            "errors shared by every agent: explorers, skeptics and the replicator are instances of one model family",
        ] + (["for real market data: whether the model that wrote the candidate remembers the vault period (use a vault that "
              "post-dates the model's training data, or anonymised data)"] if contract.get("domain") == "finance" else []),
    })
    write_json_atomic(paths.reports / "certificate.json", cert)
    return _summary(cert, paths)


def _needs(contract: dict, stat: dict) -> str:
    """What the vault statistic had to exceed, in words.

    The contract states its threshold as z (1.645 = one-sided 5%).  The decision is a p-value read from the
    statistic's own reference distribution; with a dependence-robust standard error that is a Student-t with
    few degrees of freedom, whose 5% point is larger than 1.645.  Quoting "needs 1.645" next to a statistic
    that needed 1.74 misstates the test.
    """
    z = float(contract["gate"]["z"])
    alpha = sc.norm_sf(z)
    df = stat.get("df")
    if df and "bootstrap" not in str(stat.get("method", "")):
        crit = sc.critical_value(alpha, df)
        return f"needs {crit:.3f}: the contract's z of {z:g} is a one-sided {alpha:.3g} test, read here on Student-t with {df:g} degrees of freedom"
    return f"needs p <= {alpha:.3g}, the contract's z of {z:g}; p here {stat.get('p_one_sided', float('nan')):.3g}"


def _summary(cert: dict, paths: RunPaths) -> dict:
    vault = cert.get("vault") or {}
    stat = vault.get("vs_baseline") or {}
    return {
        "ok": True, "tier": cert["tier"], "headline": cert["headline"], "certificate_file": (paths.reports / "certificate.json").as_posix(),
        "vault_opened": bool(vault) and cert.get("regime") == "statistical", "beats_baseline": bool(vault.get("beats_baseline")),
        "champion_vault_score": vault.get("champion_score"), "baseline_vault_score": vault.get("baseline_score"),
        "paired_gain": stat.get("delta") if stat else vault.get("improvement"), "paired_se": stat.get("se"), "paired_z": stat.get("z"),
        "selection_trials": (cert.get("search") or {}).get("selection_trials"), "reasons": cert.get("reasons", []),
        "checks": [{"check": c["check"], "result": c["result"]} for c in cert.get("checks", [])],
    }


def cli(args, _paths, _load_json_arg):
    from .auth import authorize_host

    paths = _paths(args)
    token = authorize_host(paths, "certify", token=getattr(args, "token", None), key=getattr(args, "key", None))
    return certify(paths, token, allow_reopen=args.allow_reopen, allow_unreviewed=bool(getattr(args, "allow_unreviewed", False)))
