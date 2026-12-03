"""The release gate and the vault: where exploration ends and verification begins.

The gate is the paper's *gated recursion* (He et al., Section 4.4) transplanted
from "generations of a model" to "generations of a solution":

    A challenger replaces the incumbent only if it beats it on a FRESH
    confirmation slice that no earlier round has used, paired unit by unit,
    by more than a threshold measured in standard errors, while staying inside
    the health gates.  Otherwise the round is flat and the incumbent stays.

Why each part matters:

* *Fresh slice.*  "A confirmation set reused over many rounds inflates the score
  of the generation it once selected."  Selection happens on the selection
  split, where the swarm may overfit as much as it likes; the decision happens
  on data that had no part in the selection, so the test is an honest test.
* *Paired.*  Challenger and incumbent are scored on the same units, so the
  noise they share cancels and small real gains become detectable.
* *Health gates.*  "A gain can come from a cheaper behaviour" - a strategy that
  improves its Sharpe by not trading, a forecast that improves by refusing to
  forecast the hard series.  Hard limits on such metrics are part of the gate.

The vault is the last, single-use slice.  It is opened once, after the search
is over, and gives the only estimate in the whole run that no decision ever
depended on.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import stats_core as sc
from .contract import all_splits
from .evaluator import check_token, resolve_candidate, run_eval
from .ledger import Ledger
from .paths import RunPaths
from .util import SwarmError, now_iso, read_json, write_json_atomic


# ---------------------------------------------------------------- paired statistic


def align(a: dict, b: dict, min_shared: float = 1.0) -> tuple[list[str], np.ndarray, np.ndarray, list[str] | None]:
    """Put two unit series on their shared units, in the first series' order.

    A paired test is only meaningful on the same units.  By default every unit must be present in both
    series: a candidate that returns no score for its two worst units must not be compared on the rest.
    A contract whose evaluator legitimately drops units can lower ``gate.min_shared_units``.
    """
    ia, ib = [str(x) for x in a["unit_ids"]], [str(x) for x in b["unit_ids"]]
    xa, xb = np.asarray(a["unit_scores"], float), np.asarray(b["unit_scores"], float)
    clusters = a.get("unit_clusters")
    if ia == ib:
        return ia, xa, xb, clusters
    pos_b = {u: i for i, u in enumerate(ib)}
    keep = [i for i, u in enumerate(ia) if u in pos_b]
    if len(keep) < min_shared * max(len(ia), len(ib)):
        raise SwarmError("challenger and incumbent were scored on different units; a paired comparison is impossible",
                         challenger_units=len(ia), incumbent_units=len(ib), shared=len(keep))
    ids = [ia[i] for i in keep]
    return ids, xa[keep], xb[[pos_b[u] for u in ids]], ([clusters[i] for i in keep] if clusters else None)


def paired_statistic(contract: dict, challenger: dict, incumbent: dict) -> dict:
    """The contract's paired test of challenger > incumbent on shared units."""
    gate = contract["gate"]
    agg, se = gate["aggregate"], gate["se"]
    ppy = float(contract["objective"].get("periods_per_year", 1.0) or 1.0)
    _, c, i, clusters = align(challenger, incumbent, float(gate.get("min_shared_units", 1.0) or 1.0))
    if c.size < 8:
        return {"statistic": "none", "delta": float(c.mean() - i.mean()), "se": float("inf"), "z": 0.0,
                "p_one_sided": 0.5, "n": int(c.size), "method": "too_few_units"}
    # hac_lags is the Newey-West truncation lag; ewc_dof the number of cosine terms (both default to a rule)
    lags = gate.get("hac_lags") if se == "hac" else (gate.get("ewc_dof") if se == "ewc" else None)
    block, B = gate.get("block"), int(gate.get("bootstrap_B", 2000))
    if agg == "sharpe":
        if se == "bootstrap":
            stat = sc.bootstrap_paired(c, i, lambda x: sc.sharpe(x, ppy), B=B, block=block)
        else:
            stat = sc.sharpe_diff_test(c, i, lags=lags, periods_per_year=ppy,
                                       method=se if se in ("iid", "hac", "ewc") else "ewc")
    elif agg in ("mean", "sum"):
        if se == "bootstrap":
            stat = sc.bootstrap_paired(c, i, lambda x: float(x.mean()), B=B, block=block)
        else:
            if se == "cluster" and clusters is None:
                raise SwarmError("gate.se='cluster' needs the evaluator to return unit_clusters")
            stat = sc.paired_mean_test(c, i, method=se, lags=lags, clusters=clusters)
        if agg == "sum":
            n = stat["n"]
            for k in ("delta", "se", "challenger", "incumbent"):
                stat[k] = stat[k] * n
    else:  # aggregates without a closed-form paired test
        stat = sc.bootstrap_paired(c, i, lambda x: sc.aggregate(x, agg, ppy), B=B, block=block)
    w = sc.wilcoxon_signed_rank(c - i)
    stat["wilcoxon_p"] = w["p_one_sided"]
    stat["wins"], stat["losses"] = w["wins"], w["losses"]
    stat["n_informative"] = w["n"]  # units on which challenger and incumbent actually differ
    if w["n"] < 25 and w["p_one_sided"] > stat["p_one_sided"]:
        # A normal-theory test is anti-conservative when only a handful of units differ (a 3-0 split
        # "clears" 1.645 standard errors with an exact p of 0.125).  Below 25 informative units the
        # exact signed-rank p-value decides.
        stat["p_parametric"] = stat["p_one_sided"]
        stat["p_one_sided"] = w["p_one_sided"]
        stat["note"] = (f"only {w['n']} units differ between challenger and incumbent: the exact signed-rank "
                        "p-value is used instead of the normal-theory one")
    return stat


def passes(stat: dict, z_threshold: float, min_effect: float, require_wilcoxon: bool = False) -> bool:
    if not (math.isfinite(stat.get("delta", float("nan"))) and stat["delta"] > min_effect):
        return False
    alpha = sc.norm_sf(z_threshold)
    if require_wilcoxon and stat.get("wilcoxon_p") is not None and stat["wilcoxon_p"] > alpha:
        return False  # the mean is carried by a few units; the ranks do not agree
    # The threshold is stated in standard errors (z), but the decision is taken on the p-value, read
    # from the reference distribution of the statistic actually used.  "1.645 standard errors" is a 5%
    # test only with many degrees of freedom; with a dependence-robust variance on a short slice the
    # same 5% needs a larger multiple.
    return stat["p_one_sided"] <= alpha


# --------------------------------------------------------------------------- slices


def next_slice(contract: dict, ledger: Ledger) -> tuple[str | None, int]:
    """(slice to use for the next gate, number of fresh slices left after it)."""
    confirm = list(contract["splits"].get("confirm") or [])
    if contract["gate"].get("reuse") == "alpha_spending":
        # one slice, tested at alpha / planned gates: once the planned gates are used the budget is spent
        from .run import gates_left

        left = gates_left(contract, ledger)
        return ((confirm[0], left - 1) if (confirm and left > 0) else (None, 0))
    used = ledger.consumed_slices()
    free = [s for s in confirm if s not in used]
    return (free[0] if free else None), max(0, len(free) - 1)


def z_threshold(contract: dict, ledger: Ledger) -> tuple[float, str]:
    """Threshold for this gate.  Fresh slices test at gate.z each time; a reused
    slice spends alpha across the planned number of gates (Bonferroni)."""
    z = float(contract["gate"]["z"])
    if contract["gate"].get("reuse") != "alpha_spending":
        if contract["gate"].get("alpha_schedule") == "spending":
            attempt = sum(1 for g in ledger.gates() if g.get("regime") == "statistical") + 1
            a = sc.spending_alpha(sc.norm_sf(z), attempt)
            return sc.norm_ppf(1.0 - a), (f"fresh slice, attempt {attempt}: tests at {a:.4g} so that every release of this "
                                         f"run together is valid at {sc.norm_sf(z):.3g}")
        return z, f"one-sided z >= {z:g} on a fresh slice"
    from .run import planned_gates

    planned = planned_gates(contract)
    alpha = sc.norm_sf(z) / max(1, planned)
    return sc.norm_ppf(1.0 - alpha), f"reused slice: alpha {sc.norm_sf(z):.4g} split over {planned} planned gates"


# ----------------------------------------------------------------------------- gate


def champion_selection_raw(ledger: Ledger, contract: dict) -> float | None:
    """The incumbent's exact selection score.  Host only."""
    champion = ledger.champion() or {}
    sel = contract["splits"].get("selection") or contract["splits"].get("dev")
    return next(((ledger.private(e["id"]) or {}).get("score") for e in ledger.find(champion.get("cand_id"), sel)), None)


def champion_selection_public(paths: RunPaths, ledger: Ledger, contract: dict, manifest: dict) -> float | None:
    """The incumbent's coarse selection score: what seats are told they have to beat."""
    from .evaluator import bucket

    raw = champion_selection_raw(ledger, contract)
    if raw is None:
        return manifest.get("baseline_selection_public")
    return bucket(raw, float(manifest.get("selection_step") or 0.0))


def _selection_series(ledger: Ledger, cand_id: str, split: str):
    ser = next((ledger.series(e["id"]) for e in ledger.find(cand_id, split)), None)
    units = (ser or {}).get("unit_scores")
    return np.asarray(units, dtype=float) if units else None


def _twin_of_tested(ledger: Ledger, cand_id: str, split: str, tested: dict[str, str]) -> str | None:
    """The gate id of an already-tested candidate that this one imitates on the selection split, if any.

    A candidate that failed its confirmation attempt must not get a second one by changing a comment
    or a fourth decimal: per-unit scores that correlate at 0.995 or more are the same idea.
    """
    if not tested:
        return None
    mine = _selection_series(ledger, cand_id, split)
    if mine is None or mine.size < 20 or float(mine.std()) == 0.0:
        return None
    for other_id, gate_id in tested.items():
        other = _selection_series(ledger, other_id, split)
        if other is None or other.shape != mine.shape or float(other.std()) == 0.0:
            continue
        if float(np.corrcoef(mine, other)[0, 1]) >= 0.995:
            return gate_id
    return None


def pick_challengers(paths: RunPaths, round_no: int, require_review: bool = False, only: list[str] | None = None) -> dict:
    """Deterministic choice of who goes to the gate: no agent's judgement is involved.

    A candidate qualifies when its selection-split result message is ``verified`` (reproduced by the
    host, with no standing refutation), passes the health gates, beats the incumbent's selection score,
    and has not already had a confirmation attempt (nor is a behaviour twin of one that had).  With
    ``require_review`` it must also carry at least one reviewer's "verified" verdict, so a finalist
    nobody attacked is not released.  Qualification and ranking use the EXACT selection scores held by
    the host; what is returned shows only the coarse public scores and the rank.
    """
    from .blackboard import Blackboard
    from .verify import finalist_table

    contract, manifest, ledger = paths.load_contract(), paths.load_manifest(), Ledger(paths)
    sel = contract["splits"].get("selection") or contract["splits"].get("dev")
    floor_raw = champion_selection_raw(ledger, contract)
    table = finalist_table(paths, round_no, sel, per_channel=50, with_private=True)
    tested = ledger.gate_tested()
    from .auth import role_of
    from .blackboard import standing_verdicts

    all_verdicts = Blackboard(paths).verdicts_by_target()
    verdicts = {mid: standing_verdicts(vs) for mid, vs in all_verdicts.items()}  # a withdrawn verdict proves nothing

    def reexecuted(mid: str) -> bool:
        # "verified" as a status can come from a reviewer alone; the gate wants the host's own re-execution
        return any(role_of(v.get("author")) == "host" and v.get("lens") == "mechanical" and v.get("verdict") == "verified"
                   for v in verdicts.get(mid, []))

    wanted = set(only or [])
    qualified, passed_over = [], []
    for row in table:
        raw = row.pop("selection_raw", None)
        if wanted and row["cand_id"] not in wanted:
            passed_over.append({**row, "why": "not the challenger that was asked for"})
        elif not reexecuted(row["message_id"]):
            passed_over.append({**row, "why": "the host has not re-executed it: run `verify` for the round first (a reviewer's "
                                              "verdict does not replace the host's own check)"})
        elif row["cand_id"] in tested:
            passed_over.append({**row, "why": f"already had its confirmation attempt at {tested[row['cand_id']]} and was not "
                                              "released; a candidate gets one attempt"})
        elif row["status"] != "verified":
            passed_over.append({**row, "why": f"status is {row['status']}, not verified"})
        elif raw is None or (floor_raw is not None and raw <= floor_raw):
            passed_over.append({**row, "why": "its selection score does not beat the incumbent's"})
        elif _twin_of_tested(ledger, row["cand_id"], sel, tested):
            passed_over.append({**row, "why": f"behaves like a candidate that already failed at "
                                              f"{_twin_of_tested(ledger, row['cand_id'], sel, tested)} (per-unit selection scores "
                                              "correlate at 0.995 or more); a variant does not buy a second attempt"})
        elif require_review and not any(v.get("verdict") == "verified" and role_of(v.get("author")) != "host"
                                        for v in verdicts.get(row["message_id"], [])):
            passed_over.append({**row, "why": "no reviewer has examined it yet (only the host's re-execution is on record)"})
        else:
            qualified.append(row)
    return {"incumbent_selection_public": champion_selection_public(paths, ledger, contract, manifest),
            "ranked_by": "exact selection score (held by the host; only the rank is shown)",
            "qualified": qualified, "passed_over": passed_over[:20]}


def _refuse_if_closed(contract: dict, ledger: Ledger) -> None:
    if contract.get("regime") == "statistical" and ledger.vault_opens():
        raise SwarmError(
            "this run is closed: its vault has been opened, so its one unbiased look is spent and the certificate "
            "speaks for the champion it was opened for. A new release could never be certified here. Start a new run "
            "(new data for the vault) to continue the search.")


def run_gate_auto(paths: RunPaths, round_no: int, token: str, seat: str = "gatekeeper", require_review: bool = False,
                  only: list[str] | None = None) -> dict:
    """Pick the challenger(s) by rule and run the gate; always closes the round.

    A round is decided once.  Asking again for a round that already has a decision returns that
    decision (``already_decided``) and spends nothing: an orchestrator that retries a command after a
    timeout must not get a second test out of it.
    """
    from .run import gates_left, save_round_state

    contract, manifest, ledger = paths.load_contract(), paths.load_manifest(), Ledger(paths)
    if not check_token(manifest, token):
        ledger.log_sealed(event="gate_request", role="confirm", seat=seat, round=round_no, granted=False)
        raise SwarmError("the release gate needs the host capability; this attempt was recorded")
    earlier = read_json(paths.state / f"round-{int(round_no):03d}.json", default=None)
    if earlier and isinstance(earlier.get("gate_output"), dict):
        return dict(earlier["gate_output"], already_decided=True,
                    note_repeat=f"round {round_no} was decided at {earlier.get('ts')}; that decision is returned, nothing was run")
    _refuse_if_closed(contract, ledger)
    pick = pick_challengers(paths, round_no, require_review=require_review, only=only)
    max_ch = int(contract["gate"].get("max_challengers", 1) or 1)
    chosen = pick["qualified"][:max_ch]
    if not chosen:
        out = {"decision": "no_challenger", "round": round_no, "incumbent_before": (ledger.champion() or {}).get("cand_id"),
               "champion_after": (ledger.champion() or {}).get("cand_id"), "challengers": [],
               "note": ("no finalist qualified, so no confirmation slice was spent. To qualify, a finalist must have been "
                        "re-executed by the host, carry no standing refutation, pass the health gates, beat the incumbent on "
                        "the selection split and not have been tested already" + (", and have a reviewer's verdict" if require_review else "")
                        + ". Each finalist's own reason is under selection.passed_over."),
               "fresh_slices_left": gates_left(contract, ledger) if contract["regime"] == "statistical" else None}
    else:
        out = run_gate(paths, [c["cand_id"] for c in chosen], round_no, token, seat)
    out["selection"] = {"incumbent_selection_public": pick["incumbent_selection_public"], "ranked_by": pick["ranked_by"],
                        "qualified": [{k: c.get(k) for k in ("cand_id", "message_id", "channel", "selection_public_score")} for c in pick["qualified"][:8]],
                        "passed_over": [{k: c.get(k) for k in ("cand_id", "message_id", "channel", "selection_public_score", "why")} for c in pick["passed_over"][:8]]}
    # what the next round is told about the incumbent: its coarse score on the (possibly re-anchored) grid,
    # and the message that reported it
    after = Ledger(paths)
    out["selection"]["incumbent_selection_public_after"] = champion_selection_public(paths, after, contract, paths.load_manifest())
    released_row = next((c for c in pick["qualified"] if c.get("cand_id") == out.get("champion_after")), None)
    out["champion_message"] = released_row.get("message_id") if (released_row and out.get("decision") == "released") else None
    save_round_state(paths, round_no, {"decision": out.get("decision"), "gate_id": out.get("gate_id"),
                                       "champion_after": out.get("champion_after"), "slice": out.get("slice"),
                                       "gate_output": out})
    return out


def run_gate(paths: RunPaths, challengers: list[str], round_no: int, token: str, seat: str = "gatekeeper") -> dict:
    contract, manifest, ledger = paths.load_contract(), paths.load_manifest(), Ledger(paths)
    if not check_token(manifest, token):
        ledger.log_sealed(event="gate_request", role="confirm", seat=seat, round=round_no, granted=False)
        raise SwarmError("the release gate needs the host capability; this attempt was recorded")
    champion = ledger.champion()
    if not champion:
        raise SwarmError("run has no incumbent; was it initialised?")
    incumbent_id = champion["cand_id"]
    _refuse_if_closed(contract, ledger)

    resolved: list[str] = []
    tested = ledger.gate_tested()
    for ref in challengers:
        cid, _ = resolve_candidate(paths, ref, ledger)
        if cid in tested:
            raise SwarmError(
                f"candidate {cid} already had its confirmation attempt at {tested[cid]} and was not released. A candidate "
                "gets one attempt: testing it again on another slice until it passes is not a test.")
        if cid != incumbent_id and cid not in resolved:
            resolved.append(cid)
    dropped: list[str] = []
    max_ch = int(contract["gate"].get("max_challengers", 1) or 1)
    if len(resolved) > max_ch:
        dropped, resolved = resolved[max_ch:], resolved[:max_ch]
    if not resolved:
        return {"decision": "no_challenger", "round": round_no, "incumbent": incumbent_id,
                "note": "no challenger distinct from the incumbent was offered"}

    if contract["regime"] == "exact":
        return _exact_gate(paths, contract, ledger, resolved, dropped, incumbent_id, round_no, token)

    slice_name, left_after = next_slice(contract, ledger)
    if slice_name is None:
        return {"decision": "no_slice", "round": round_no, "incumbent": incumbent_id, "incumbent_before": incumbent_id,
                "champion_after": incumbent_id, "challengers": [], "fresh_slices_left": 0,
                "note": ("every planned gate on the reused confirmation slice has been used" if contract["gate"].get("reuse") == "alpha_spending"
                         else "every fresh confirmation slice has been spent") + "; further gains cannot be confirmed in this run"}
    z_thr, rule = z_threshold(contract, ledger)
    min_effect = float(contract["gate"].get("min_effect", 0.0) or 0.0)

    inc_view = run_eval(paths, incumbent_id, slice_name, seat, round_no, stage=f"gate-r{round_no}", purpose="gate", token=token)
    inc_series = ledger.series(inc_view["id"])
    if not inc_view.get("valid") or not inc_series:
        raise SwarmError("the incumbent could not be evaluated on the confirmation slice", error=inc_view.get("error"))

    rows: list[dict] = []
    for cid in resolved:
        view = run_eval(paths, cid, slice_name, seat, round_no, stage=f"gate-r{round_no}", purpose="gate", token=token)
        row: dict[str, Any] = {"cand_id": cid, "eval_id": view["id"], "valid": bool(view.get("valid")),
                               "health_ok": bool(view.get("health", {}).get("ok", True)),
                               "health_violations": view.get("health", {}).get("violations", [])}
        series = ledger.series(view["id"]) if view.get("valid") else None
        if series:
            try:
                row["stat"] = paired_statistic(contract, series, inc_series)
            except SwarmError as exc:
                # without this the error left no gate record: the same candidate ranked first again on every call
                row["valid"] = False
                row["error"] = f"cannot be compared with the incumbent on this slice: {exc.message}"
        else:
            row["error"] = view.get("error") or "no unit scores"
        rows.append(row)

    testable = [r for r in rows if r.get("stat") and r["valid"]]
    alpha = sc.norm_sf(z_thr)
    if len(testable) > 1:  # several challengers share one slice: control the family-wise error
        adj = sc.holm_adjusted([r["stat"]["p_one_sided"] for r in testable])
        for r, p in zip(testable, adj):
            r["p_holm"] = p
            r["passes"] = bool(p <= alpha and r["stat"]["delta"] > min_effect and r["health_ok"])
    else:
        for r in testable:
            r["passes"] = bool(passes(r["stat"], z_thr, min_effect, bool(contract["gate"].get("require_wilcoxon"))) and r["health_ok"])
    for r in rows:
        r.setdefault("passes", False)
        if not r["valid"]:
            r["outcome"] = "invalid"
        elif not r["health_ok"]:
            r["outcome"] = "rejected_health"
        else:
            r["outcome"] = "released" if r["passes"] else "flat"
        st = r.get("stat")
        if st and math.isfinite(st.get("se", float("inf"))) and st["se"] > 0:
            # the smallest true gain this slice would have detected 4 times in 5
            crit = sc.critical_value(sc.norm_sf(z_thr), st.get("df")) if "bootstrap" not in str(st.get("method", "")) else z_thr
            st["critical_value"] = crit
            st["mde80"] = (crit + 0.8416212335729143) * st["se"]
            if r["passes"] and st.get("z") is not None and math.isfinite(st["z"]):
                # a gain reported because it cleared the bar overstates the truth; this is the corrected value
                m = sc.median_unbiased_gain(float(st["z"]), crit)
                if math.isfinite(m):
                    st["median_unbiased_delta"] = m * st["se"]

    winners = sorted([r for r in rows if r["passes"]], key=lambda r: r["stat"]["z"], reverse=True)
    decision = "released" if winners else ("rejected_health" if rows and all(r["outcome"] == "rejected_health" for r in rows) else "flat")
    new_champion = winners[0]["cand_id"] if winners else incumbent_id
    reused = contract["gate"].get("reuse") == "alpha_spending"
    payload = {
        "round": round_no, "regime": "statistical", "slice": slice_name, "consumes_slice": not reused,
        "incumbent": incumbent_id, "incumbent_eval": inc_view["id"], "challengers": rows, "dropped": dropped,
        "z_threshold": z_thr, "rule": rule, "min_effect": min_effect, "decision": decision, "champion_after": new_champion,
    }
    if reused:
        # This slice will be tested again.  Its exact statistics are feedback an adaptive search could fit to, and the
        # spending schedule pays only for the number of looks, so the swarm is told the decision and nothing else.
        coarse = [{k: r.get(k) for k in ("cand_id", "eval_id", "valid", "health_ok", "health_violations", "passes", "outcome", "error")}
                  for r in rows]
        gate_rec = ledger.record_gate(dict(payload, challengers=coarse,
                                           statistics="withheld until certification: this confirmation slice is reused"),
                                      private=payload)
    else:
        gate_rec = ledger.record_gate(payload)
    if winners:
        ledger.set_champion(new_champion, round_no, gate_rec["id"], note=f"released on {slice_name}")
        _refresh_selection_step(paths, contract, ledger, new_champion)
    _announce(paths, ledger, gate_rec)
    return _public_gate(gate_rec, left_after)


def _refresh_selection_step(paths: RunPaths, contract: dict, ledger: Ledger, champion_id: str) -> None:
    """After a release, re-anchor the selection grid on the new incumbent.

    The grid is a multiple of the incumbent's standard error.  A grid frozen at a weak baseline is
    far too coarse once the incumbent is good: every serious candidate lands in one bucket.
    """
    fb = contract["selection_feedback"]
    if fb.get("mechanism") == "raw":
        return
    sel = contract["splits"].get("selection")
    se = next(((ledger.private(e["id"]) or {}).get("score_se") for e in ledger.find(champion_id, sel)), None)
    if not se:
        return
    manifest = paths.load_manifest()
    step = max(float(fb.get("min_step") or 0.0), float(fb.get("step_se") or 0.0) * float(se))
    history = list(manifest.get("selection_step_history", []))
    history.append({"step": manifest.get("selection_step"), "until_champion": champion_id})
    manifest.update({"selection_step": step, "selection_step_history": history})
    write_json_atomic(paths.manifest, manifest)


def _exact_gate(paths, contract, ledger, resolved, dropped, incumbent_id, round_no, token) -> dict:
    split = contract["splits"].get("selection") or contract["splits"].get("dev")
    tol = float(contract["gate"].get("exact_tolerance", 1e-9) or 0.0)
    inc_view = run_eval(paths, incumbent_id, split, "gatekeeper", round_no, stage=f"gate-r{round_no}", purpose="gate", token=token)
    inc_priv = ledger.private(inc_view["id"]) or {}
    inc_score = inc_priv.get("score") if inc_view.get("valid") else None
    rows = []
    for cid in resolved:
        view = run_eval(paths, cid, split, "gatekeeper", round_no, stage=f"gate-r{round_no}", purpose="gate", token=token, force=True)
        priv = ledger.private(view["id"]) or {}
        score = priv.get("score") if view.get("valid") else None
        health_ok = bool(view.get("health", {}).get("ok", True))
        better = score is not None and (inc_score is None or score > inc_score + tol)
        rows.append({
            "cand_id": cid, "eval_id": view["id"], "valid": bool(view.get("valid")), "health_ok": health_ok,
            "health_violations": view.get("health", {}).get("violations", []), "score": score,
            "passes": bool(better and health_ok and view.get("valid")),
            "outcome": "invalid" if not view.get("valid") else ("rejected_health" if not health_ok else ("released" if better else "flat")),
            "stat": {"statistic": "exact", "delta": (score - inc_score) if (score is not None and inc_score is not None) else None,
                     "se": 0.0, "z": None, "method": "exact_checker"},
        })
    winners = sorted([r for r in rows if r["passes"]], key=lambda r: r["score"], reverse=True)
    new_champion = winners[0]["cand_id"] if winners else incumbent_id
    gate_rec = ledger.record_gate({
        "round": round_no, "regime": "exact", "slice": None, "consumes_slice": False, "split": split,
        "incumbent": incumbent_id, "incumbent_eval": inc_view["id"], "incumbent_score": inc_score, "challengers": rows,
        "dropped": dropped, "rule": f"strictly better objective (tolerance {tol:g}) and feasible under the independent checker",
        "decision": "released" if winners else "flat", "champion_after": new_champion,
    })
    if winners:
        ledger.set_champion(new_champion, round_no, gate_rec["id"], note="exact improvement")
    _announce(paths, ledger, gate_rec)
    return _public_gate(gate_rec, None)


def _public_gate(g: dict, slices_left: int | None) -> dict:
    rows = []
    for r in g["challengers"]:
        st = r.get("stat") or {}
        rows.append({
            "cand_id": r["cand_id"], "outcome": r["outcome"], "valid": r["valid"], "health_ok": r["health_ok"],
            "health_violations": r.get("health_violations", []),
            "delta": st.get("delta"), "se": st.get("se"), "z": st.get("z"), "p_one_sided": st.get("p_one_sided"),
            "p_holm": r.get("p_holm"), "n": st.get("n"), "method": st.get("method"), "score": r.get("score"),
            "wilcoxon_p": st.get("wilcoxon_p"), "wins": st.get("wins"), "losses": st.get("losses"),
            "mde80": st.get("mde80"), "median_unbiased_delta": st.get("median_unbiased_delta"),
            "error": r.get("error"),
        })
    return {"gate_id": g["id"], "round": g["round"], "decision": g["decision"], "slice": g.get("slice"),
            "rule": g.get("rule"), "z_threshold": g.get("z_threshold"), "incumbent_before": g["incumbent"],
            "champion_after": g["champion_after"], "challengers": rows, "dropped_challengers": g.get("dropped", []),
            "fresh_slices_left": slices_left}


def _announce(paths: RunPaths, ledger: Ledger, g: dict) -> None:
    """Put the decision on the blackboard so every group sees what was (and was not) confirmed."""
    from .blackboard import Blackboard

    bb = Blackboard(paths)
    refs = [g["id"]]
    wanted = {r["cand_id"] for r in g["challengers"]}
    for m in bb.all(refresh=True):
        if m.get("kind") == "result" and (m.get("evidence") or {}).get("cand_id") in wanted and m["id"] not in refs:
            refs.append(m["id"])
    parts = []
    for r in g["challengers"]:
        st = r.get("stat") or {}
        if st.get("z") is not None:
            parts.append(f"{r['cand_id']}: {r['outcome']} (paired gain {st.get('delta', float('nan')):.4g}, SE {st.get('se', float('nan')):.4g}, z {st.get('z', 0):.2f})")
        else:
            parts.append(f"{r['cand_id']}: {r['outcome']}" + (f" (gain {st.get('delta'):.6g})" if st.get("delta") is not None else ""))
    where = ((f"fresh slice {g['slice']}" if g.get("consumes_slice", True) else f"the reused slice {g['slice']}")
             if g.get("slice") else "the exact checker")
    try:
        bb.post({
            "kind": "gate", "author": "host", "channel": "global", "round": g["round"],
            "subtask": f"Round {g['round']} release gate: did a challenger beat the incumbent on {where}?",
            "result": f"{g['decision'].upper()}. Incumbent {g['incumbent']} -> champion {g['champion_after']}. " + "; ".join(parts)
                      + f". Rule: {g.get('rule')}.",
            "rationale": "Host decision recorded in the ledger.", "refs": refs[:32],
        }, ledger_lookup=ledger.get)
    except SwarmError:  # never let an announcement failure undo a recorded decision
        pass


# ---------------------------------------------------------------------------- vault


def score_interval(contract: dict, score: float, se: float, series: dict | None) -> list[float]:
    """A 95% interval for a score from its standard error.

    When the standard error was computed from clusters (``gate.se`` "cluster", at least MIN_CLUSTERS
    labels, an aggregate other than a Sharpe ratio, whose error ignores clusters; see
    ``stats_core.score_se``) it has one degree of freedom fewer than there are clusters, so the
    multiple is read from Student-t, as in the gate's own test (2.20 for twelve clusters).
    Otherwise it is 1.96.
    """
    crit = 1.959963984540054
    labels = (series or {}).get("unit_clusters")
    aggregate = (contract.get("objective") or {}).get("aggregate", "mean")
    if contract["gate"].get("se") == "cluster" and aggregate != "sharpe" and labels and len(set(labels)) >= sc.MIN_CLUSTERS:
        crit = sc.critical_value(0.025, len(set(labels)) - 1)
    return [score - crit * se, score + crit * se]


def run_vault(paths: RunPaths, token: str, allow_reopen: bool = False) -> dict:
    """Open the vault: one unbiased look at the champion against the baseline."""
    contract, manifest, ledger = paths.load_contract(), paths.load_manifest(), Ledger(paths)
    if not check_token(manifest, token):
        ledger.log_sealed(event="vault_request", role="vault", seat="?", granted=False)
        raise SwarmError("opening the vault needs the host capability; this attempt was recorded")
    champion = ledger.champion()
    if not champion:
        raise SwarmError("run has no champion")
    champ_id, base_id = champion["cand_id"], champion.get("baseline_cand_id")
    out: dict[str, Any] = {"ts": now_iso(), "regime": contract["regime"], "champion": champ_id, "baseline": base_id,
                           "champion_is_baseline": champ_id == base_id}

    if contract["regime"] != "statistical":
        split = contract["splits"].get("selection") or contract["splits"].get("dev")
        c = run_eval(paths, champ_id, split, "host", purpose="certify", token=token, force=True, stage="final")
        b = run_eval(paths, base_id, split, "host", purpose="certify", token=token, stage="final")
        cp, bp = ledger.private(c["id"]) or {}, ledger.private(b["id"]) or {}
        first = next((ledger.private(e["id"]) for e in ledger.find(champ_id, split)), None) or {}
        out.update({
            "split": split, "champion_score": cp.get("score"), "baseline_score": bp.get("score"),
            "improvement": (cp.get("score") - bp.get("score")) if (cp.get("score") is not None and bp.get("score") is not None) else None,
            "champion_valid": bool(c.get("valid")), "champion_health": c.get("health"), "champion_metrics": cp.get("metrics"),
            "reproducible": (first.get("score") == cp.get("score")) if first else None,
        })
        write_json_atomic(paths.reports / "vault.json", out)
        return out

    vault = contract["splits"]["vault"]
    opens = ledger.vault_opens()
    if opens and not allow_reopen:
        raise SwarmError("the vault has already been opened; a second look would no longer be an unbiased estimate. "
                         "Read reports/vault.json, or pass allow_reopen to record a stained re-open.", first_open=opens[0].get("ts"))
    ledger.log_sealed(event="vault_open", role="vault", split=vault, seat="host", granted=True, reopen=bool(opens),
                      champion=champ_id)
    c = run_eval(paths, champ_id, vault, "host", purpose="vault", token=token, stage="final")
    b = run_eval(paths, base_id, vault, "host", purpose="vault", token=token, stage="final")
    cp, bp = ledger.private(c["id"]) or {}, ledger.private(b["id"]) or {}
    cs, bs = ledger.series(c["id"]), ledger.series(b["id"])
    out.update({
        "split": vault, "vault_opens": len(opens) + 1, "stained": bool(opens),
        "champion_eval": c["id"], "baseline_eval": b["id"], "champion_valid": bool(c.get("valid")),
        "champion_health": c.get("health"), "champion_score": cp.get("score"), "champion_score_se": cp.get("score_se"),
        "baseline_score": bp.get("score"), "baseline_score_se": bp.get("score_se"),
        "champion_metrics": cp.get("metrics"), "baseline_metrics": bp.get("metrics"),
        "n_units": cp.get("n_units"),
    })
    if cp.get("score") is not None and cp.get("score_se"):
        out["champion_ci95"] = score_interval(contract, cp["score"], cp["score_se"], cs)
    if champ_id != base_id and cs and bs and c.get("valid") and b.get("valid"):
        stat = paired_statistic(contract, cs, bs)
        out["vs_baseline"] = stat
        out["beats_baseline"] = bool(passes(stat, float(contract["gate"]["z"]), float(contract["gate"].get("min_effect", 0.0) or 0.0),
                                            bool(contract["gate"].get("require_wilcoxon"))))
    else:
        out["vs_baseline"] = None
        out["beats_baseline"] = False if champ_id == base_id else None
    write_json_atomic(paths.reports / "vault.json", out)
    return out
