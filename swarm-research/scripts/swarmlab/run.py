"""Creating a run and summarising its state.

``init_run`` is the moment the goalposts are fixed: the contract and evaluator
are frozen and hashed, the host capability is minted, and the baseline becomes
the first incumbent.  Everything after that is appended, never rewritten.
"""

from __future__ import annotations

import math
import secrets
import shutil
from pathlib import Path
from typing import Any

from . import auth
from .auth import check_seat_key, read_seat_secret, read_token  # noqa: F401  (re-exported: callers import them from here)
from .blackboard import Blackboard
from .contract import all_splits, contract_hash, evaluator_intact, freeze, load_contract
from .evaluator import bucket, run_eval, snapshot_candidate
from .ledger import Ledger
from .paths import RunPaths
from .util import SwarmError, now_iso, read_json, sha256_text, write_json_atomic, write_text_atomic

RUN_SCHEMA = "swarm-run/1"


def init_run(contract_path: str, run_dir: str, kit_root: str | None = None, label: str | None = None,
             seat_keys: bool = False) -> dict:
    """Create a run directory from a problem contract.  Returns the initial state (with the host token).

    With ``seat_keys`` the run requires every seat to prove who it is with a key the orchestrator
    hands out, so a seat cannot borrow another seat's budget or sign a verdict in another role's name.
    """
    paths = RunPaths(run_dir)
    if paths.manifest.exists():
        raise SwarmError(f"a run already exists at {paths.root}; use `state` to inspect it or choose a new directory")
    existed = paths.root.exists()
    if existed and (not paths.root.is_dir() or any(paths.root.iterdir())):
        raise SwarmError(
            f"{paths.root} is not empty and holds no run. A run needs a new or empty directory of its own (never the "
            "problem directory: a run keeps its own frozen copy of the evaluator)")
    contract = load_contract(contract_path)  # validates; nothing has been created yet
    try:
        return _init_run(paths, contract, kit_root, label, seat_keys)
    except BaseException:
        # A failed init leaves nothing half-made behind, so it can be retried in the same place.
        if existed:
            for child in paths.root.iterdir():
                shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
        else:
            shutil.rmtree(paths.root, ignore_errors=True)
        if paths.manifest.exists():
            paths.manifest.unlink(missing_ok=True)
        raise


def _init_run(paths: RunPaths, contract: dict, kit_root: str | None, label: str | None, seat_keys: bool) -> dict:
    paths.ensure()
    frozen = freeze(contract, paths.root)
    write_json_atomic(paths.contract, frozen)

    token = secrets.token_hex(16)
    paths.host.mkdir(parents=True, exist_ok=True)
    # the host's own record of what the contract was; every later load is checked against it
    write_text_atomic(paths.host / "contract.sha256", contract_hash(read_json(paths.contract)))
    write_text_atomic(paths.host_token, token)
    write_text_atomic(
        paths.host / "README.txt",
        "HOST ONLY. Agents of the swarm must never read anything in this directory.\n"
        "It holds the capability for held-out splits and the raw held-out scores.\n"
        "Reading it invalidates the run's statistical guarantees.\n",
    )
    manifest: dict[str, Any] = {
        "schema": RUN_SCHEMA, "run_id": f"{frozen['name']}-{now_iso().replace(':', '').replace('-', '')}",
        "created": now_iso(), "label": label, "kit_root": str(Path(kit_root).resolve().as_posix()) if kit_root else None,
        "contract_name": frozen["name"], "contract_sha256": frozen["_sha256"], "domain": frozen["domain"],
        "regime": frozen["regime"], "host_token_sha256": sha256_text(token), "seat_keys": bool(seat_keys),
        "selection_step": None,
        "baseline_selection_public": None,
    }
    secret = auth.new_secret() if seat_keys else None
    if secret:
        # a public check value: an orchestrator that copied the secret can confirm it copied it right
        manifest["seat_key_fingerprint"] = auth.fingerprint(secret)
        write_text_atomic(paths.host / "seat_secret", secret)
    write_json_atomic(paths.manifest, manifest)

    # problem brief and candidate interface, copied where every seat can read them
    for src_key, name in (("problem_statement", "PROBLEM.md"),):
        src = frozen.get(src_key)
        if src and Path(src).exists():
            shutil.copy2(src, paths.context / name)
    iface = frozen["candidate"].get("interface_doc")
    if iface and Path(iface).exists():
        shutil.copy2(iface, paths.context / "CANDIDATE.md")
    if frozen["data"].get("manifest") and Path(frozen["data"]["manifest"]).exists():
        shutil.copy2(frozen["data"]["manifest"], paths.data_manifest)

    ledger = Ledger(paths)
    baseline = {}
    if frozen["regime"] != "judgment":
        cand_id, _ = snapshot_candidate(paths, frozen["baseline"]["path"], int(frozen["candidate"].get("max_bytes", 2_000_000)))
        sp = frozen["splits"]
        dev_view = None
        if sp.get("dev"):
            dev_view = run_eval(paths, cand_id, sp["dev"], "host", purpose="baseline", token=token, stage="init")
            if not dev_view.get("valid"):
                raise SwarmError("the baseline candidate is invalid on the dev split; fix the contract before starting a swarm",
                                 error=dev_view.get("error"), stderr=dev_view.get("stderr_tail"),
                                 policy_violations=dev_view.get("policy_violations"))
            if frozen["evaluator"].get("deterministic", True):
                # The cache, the host's re-execution check and the certificate's reproducibility check all assume
                # that scoring the same candidate twice gives the same number.  Find out now, not in round three.
                again = run_eval(paths, cand_id, sp["dev"], "host", purpose="baseline", token=token, stage="init", force=True)
                a = (ledger.private(dev_view["id"]) or {}).get("score")
                b = (ledger.private(again["id"]) or {}).get("score") if again.get("valid") else None
                if a is None or b is None or not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9):
                    raise SwarmError(
                        "the evaluator is not deterministic: scoring the baseline twice on the dev split gave two different "
                        "scores. Fix its random seeds (the usual cause), or declare \"deterministic\": false under "
                        "\"evaluator\" in the contract, which turns the score cache off and makes reproduction checks "
                        "statistical.", first=a, second=b)
        sel_split = sp.get("selection")
        sel_priv: dict = {}
        sel_view = None
        if sel_split and sel_split != sp.get("dev"):
            sel_view = run_eval(paths, cand_id, sel_split, "host", purpose="baseline", token=token, stage="init")
            if not sel_view.get("valid"):
                raise SwarmError("the baseline candidate is invalid on the selection split", error=sel_view.get("error"))
            sel_priv = ledger.private(sel_view["id"]) or {}
        elif dev_view is not None:
            sel_priv = ledger.private(dev_view["id"]) or {}
        if (frozen["regime"] == "statistical" and frozen["gate"].get("se") == "cluster"
                and frozen["gate"].get("aggregate", "mean") in ("mean", "sum")):
            # without labels every gate refuses to test, and the first one spends a slice finding that out (for the
            # other aggregates the gate uses the bootstrap, which needs no labels)
            views = [v for v in (dev_view, sel_view) if v is not None]
            if views and not all((ledger.series(v["id"]) or {}).get("unit_clusters") for v in views):
                raise SwarmError(
                    "gate.se is \"cluster\", but the evaluator returned no unit_clusters (one label per unit, as many as "
                    "unit_scores) for the baseline: no gate could ever run its test. Return the labels, or choose another "
                    "gate.se.")
        fb = frozen["selection_feedback"]
        se = sel_priv.get("score_se")
        step = max(float(fb.get("min_step") or 0.0), float(fb.get("step_se") or 0.0) * float(se)) if se else float(fb.get("min_step") or 0.0)
        if fb.get("mechanism") == "raw" or frozen["regime"] == "exact":
            step = 0.0
        elif frozen["regime"] == "statistical" and not step > 0.0:
            raise SwarmError(
                "the selection grid would have a step of 0, so seats would be shown exact selection scores: the "
                "baseline's selection score has no standard error (fewer than 8 units, or no spread). Set "
                "selection_feedback.min_step in the contract to the coarseness seats should see.",
                score_se=se, step_se=fb.get("step_se"), min_step=fb.get("min_step"))
        manifest["selection_step"] = step
        if sel_priv.get("score") is not None:
            manifest["baseline_selection_public"] = bucket(sel_priv["score"], step)
        write_json_atomic(paths.manifest, manifest)
        ledger.set_champion(cand_id, 0, None, note="baseline incumbent")
        baseline = {"cand_id": cand_id, "dev_score": (dev_view or {}).get("public_score"),
                    "dev_metrics": (dev_view or {}).get("public_metrics"),
                    "selection_public_score": manifest["baseline_selection_public"], "selection_step": step}
    state = run_state(paths)
    state["host_token"] = token
    state["seat_keys"] = bool(seat_keys)
    if secret:
        state["host_key"] = auth.seat_key(secret, auth.HOST_SEAT)
        state["seat_secret"] = secret
    state["baseline"] = baseline
    return state


def run_state(paths: RunPaths) -> dict:
    """Everything an orchestrator needs to decide what to do next (no private scores)."""
    manifest = paths.load_manifest()
    contract = paths.load_contract()
    ledger = Ledger(paths)
    bb = Blackboard(paths)
    msgs = bb.all(refresh=True)
    status = bb.status_map(msgs)
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    rounds_seen = 0
    for m in msgs:
        by_kind[m["kind"]] = by_kind.get(m["kind"], 0) + 1
        st = status[m["id"]]
        if st != "n/a":
            by_status[st] = by_status.get(st, 0) + 1
        rounds_seen = max(rounds_seen, int(m.get("round", 0)))
    gates = ledger.gates()
    confirm = list(contract["splits"].get("confirm") or [])
    used = ledger.consumed_slices()
    snapshots = sorted(paths.state.glob("round-*.json"))
    last_round = 0
    for s in snapshots:
        try:
            last_round = max(last_round, int(s.stem.split("-")[1]))
        except (IndexError, ValueError):
            pass
    # rounds since the last release (a round with no qualifying challenger counts as flat)
    flat_streak = 0
    for s in reversed(snapshots):
        try:
            decision = read_json(s).get("decision")
        except Exception:
            continue
        if decision == "released":
            break
        if decision in ("flat", "rejected_health", "no_challenger", "no_slice"):
            flat_streak += 1
    intact, _ = evaluator_intact(contract)
    champion = ledger.champion() or {}
    sp = contract["splits"]
    from .gate import champion_selection_public  # local import: gate imports this module

    try:
        incumbent_public = champion_selection_public(paths, ledger, contract, manifest)
    except Exception:
        incumbent_public = manifest.get("baseline_selection_public")
    # The incumbent's score on the dev split, which every seat is shown exactly: the number a seat compares its own dev
    # scores with.  (In a recorded pool of twelve agents, eight first wrote the coarse selection score below down as the
    # incumbent's dev score, and one posted a comparison against it before finding the mistake.)
    # The first such evaluation, as everywhere else the kit reads the incumbent's scores (``ledger.find(...)[0]``): with an
    # evaluator that is not deterministic, a later one by any seat would otherwise move everyone's number.
    dev_score, dev_eval = None, None
    if champion.get("cand_id") and sp.get("dev"):
        for e in ledger.evals():
            if (e.get("cand_id") == champion["cand_id"] and e.get("split") == sp["dev"] and e.get("split_role") == "dev"
                    and e.get("valid") and e.get("public_score") is not None):
                dev_score, dev_eval = e["public_score"], e.get("id")
                break
    # What the two scores under selection_feedback are.  "public" in their names means what a seat is shown, not the
    # public data.  A problem may use one split for both roles (facility-location does), and a judgment run has none.
    fb_split = sp.get("selection") or sp.get("dev")
    if contract.get("regime") == "judgment" or not champion.get("cand_id"):
        fb_split, fb_note = None, None
    elif fb_split == sp.get("dev"):
        fb_note = ("this run's selection split is its dev split: these are the incumbent's dev scores as a seat is shown them "
                   "(coarse when step is above 0); champion.dev_score is the exact one")
    else:
        fb_note = ("these are scores on the selection split as a seat is shown them (coarse when step is above 0), not dev "
                   "scores: the incumbent's dev score is champion.dev_score")
    return {
        "run_dir": paths.root.as_posix(), "run_id": manifest.get("run_id"), "name": contract.get("name"),
        "domain": contract.get("domain"), "regime": contract.get("regime"), "kit_root": manifest.get("kit_root"),
        "seat_keys": bool(manifest.get("seat_keys")),
        "objective": contract.get("objective"), "evaluator_intact": intact,
        "seat_key_fingerprint": manifest.get("seat_key_fingerprint"),
        "splits": {"dev": sp.get("dev"), "selection": sp.get("selection"), "confirm_total": len(confirm),
                   # release attempts still possible: fresh slices, or planned gates on a reused slice
                   "confirm_left": gates_left(contract, ledger),
                   "reused_slice": contract["gate"].get("reuse") == "alpha_spending",
                   "vault": sp.get("vault"), "vault_opened": bool(ledger.vault_opens())},
        "closed": bool(ledger.vault_opens()), "acceptance_run": bool(manifest.get("acceptance_run")),
        "champion": {"cand_id": champion.get("cand_id"), "since_round": champion.get("since_round"),
                     "is_baseline": champion.get("cand_id") == champion.get("baseline_cand_id"),
                     "releases": max(0, len(champion.get("history", [])) - 1),
                     # exact, on the dev split; dev_eval is the evaluation that holds its per-unit scores
                     "dev_score": dev_score, "dev_eval": dev_eval},
        "rounds_completed": last_round, "rounds_with_messages": rounds_seen,
        "gates": {"total": len(gates), "released": sum(1 for g in gates if g.get("decision") == "released"),
                  "flat_streak": flat_streak},
        "blackboard": {"messages": len(msgs), "by_kind": by_kind, "by_status": by_status},
        "ledger": ledger.summary(contract),
        "selection_feedback": {"mechanism": contract["selection_feedback"].get("mechanism"),
                               "step": manifest.get("selection_step"),
                               "budget_per_stage": contract["selection_feedback"].get("budget_per_stage"),
                               "split": fb_split,
                               "baseline_public_score": manifest.get("baseline_selection_public"),
                               "incumbent_public_score": incumbent_public,
                               "note": fb_note},
        "read_budget_per_stage": contract.get("blackboard", {}).get("read_budget_per_stage"),
        "defaults": contract.get("defaults"),
        # a file is named only if it exists: a judgment problem has no candidate interface, and a prompt must not send
        # an agent to read a file that is not there
        "files": {"problem": (paths.context / "PROBLEM.md").as_posix() if (paths.context / "PROBLEM.md").exists() else None,
                  "candidate_interface": (paths.context / "CANDIDATE.md").as_posix() if (paths.context / "CANDIDATE.md").exists() else None,
                  "public_data": contract["data"].get("public_dir"), "champion_snapshot": (paths.candidates / champion["cand_id"]).as_posix() if champion.get("cand_id") else None},
    }


def save_round_state(paths: RunPaths, round_no: int, payload: dict) -> dict:
    rec = {"round": int(round_no), "ts": now_iso()}
    rec.update(payload)
    write_json_atomic(paths.state / f"round-{int(round_no):03d}.json", rec)
    return rec


def load_round_states(paths: RunPaths) -> list[dict]:
    return [read_json(p) for p in sorted(paths.state.glob("round-*.json"))]


def planned_gates(contract: dict) -> int:
    """How many gates a reused confirmation slice is split over (gate.max_gates, else the planned rounds, else 3)."""
    return max(1, int(contract["gate"].get("max_gates") or (contract.get("defaults") or {}).get("rounds", 3) or 3))


def gates_left(contract: dict, ledger: Ledger) -> int:
    """Release attempts this run can still make."""
    confirm = list(contract["splits"].get("confirm") or [])
    if contract.get("regime") != "statistical":
        return 0
    if contract["gate"].get("reuse") == "alpha_spending":
        if not confirm:
            return 0
        done = sum(1 for g in ledger.gates() if g.get("regime") == "statistical")
        return max(0, planned_gates(contract) - done)
    used = ledger.consumed_slices()
    return len([s for s in confirm if s not in used])
