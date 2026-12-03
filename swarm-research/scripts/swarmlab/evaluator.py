"""Running the frozen evaluator: the single path by which a candidate gets a score.

What the runner guarantees, in order:

1. the evaluator is byte-identical to the one frozen when the run started;
2. the candidate is snapshotted by content hash before it is scored, so the
   thing that was scored can always be re-scored later;
3. the candidate passes the static policy lint (no file, network or
   interpreter access);
4. held-out splits are reachable only with the host capability, and every
   attempt, granted or denied, is written to the sealed audit log;
5. the headline score is recomputed by the host from the per-unit scores;
6. what the caller is told depends on the split: full diagnostics on the dev
   split, a coarse bucketed score on the selection split (and only a limited
   number of looks per stage), nothing at all on confirmation and vault splits;
7. the call is appended to the ledger whatever happened.

Evaluator output contract (JSON written to ``{out}``), schema ``swarm-eval/1``::

    {"valid": true, "error": null,
     "score": 0.84,                    # higher is better
     "unit_ids": [...], "unit_scores": [...],   # per-unit contributions (paired tests need them)
     "unit_clusters": [...],           # optional cluster label per unit
     "metrics": {...},                 # health-gated quantities and descriptive metrics
     "diagnostics": {...}}             # free-form; shown only for the dev split
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from . import stats_core as sc
from .contract import all_splits, check_health, evaluator_intact
from .ledger import Ledger
from .paths import RunPaths
from .policy import lint_candidate
from .util import SwarmError, clip, iter_tree_files, read_json, sha256_path, sha256_text, write_json_atomic

HOST_PURPOSES = {"gate", "vault", "baseline", "certify", "ladder", "replicate", "probe"}
SEALED_ROLES = {"confirm", "vault", "placebo"}
OPEN_ROLES = {"dev", "aux"}  # exact scores, diagnostics and per-unit series are public
TWIN_CORRELATION = 0.995


# ------------------------------------------------------------------- candidates


def snapshot_candidate(paths: RunPaths, candidate: str | Path, max_bytes: int = 2_000_000) -> tuple[str, Path]:
    """Copy a candidate into the content-addressed store.  Returns (cand_id, entry path)."""
    text = str(candidate).strip()
    if not text or not text.strip("./\\ "):
        raise SwarmError(f"not a candidate: {text!r}. Give the path of a candidate file or folder, a candidate id, "
                         "an evaluation id (E...) or a result message id (M...)")
    src = Path(text).expanduser()
    if not src.is_absolute():
        src = (Path.cwd() / src) if (Path.cwd() / src).exists() else paths.resolve(src)
    if not src.exists():
        raise SwarmError(f"candidate does not exist: {candidate}")
    # A candidate is copied into a store every seat can read, so it must never be (or contain, or sit inside)
    # the host's private directory, the ledger, the frozen evaluator or the sealed data.
    real, run_root = src.resolve(), paths.root.resolve()
    if real == run_root or real in run_root.parents:
        raise SwarmError("a candidate cannot be the run directory or a folder that contains it")
    protected = [paths.root / ".host", paths.root / "ledger", paths.root / "evaluator"]
    try:
        sealed = ((paths.load_contract().get("data") or {}).get("sealed_dir")) if paths.contract.exists() else None
    except SwarmError:
        raise
    if sealed:
        protected.append(Path(sealed))
    for area in protected:
        a = area.resolve()
        if real == a or a in real.parents or real in a.parents:
            raise SwarmError("a candidate cannot be, contain or sit inside the run's host directory, ledger, frozen "
                             "evaluator or the sealed data", candidate=real.as_posix())
    files = [src] if src.is_file() else list(iter_tree_files(src))
    if not files:
        raise SwarmError(f"candidate is empty: {candidate}")
    size = sum(f.stat().st_size for f in files)
    if size > max_bytes:
        raise SwarmError(f"candidate is {size} bytes; the contract allows {max_bytes}. Candidates are code or solutions, not data.")
    digest = sha256_path(src)
    cand_id = digest[:12]
    dst = paths.candidates / cand_id
    meta_path = paths.candidates / f"{cand_id}.meta.json"
    if not dst.exists():
        tmp = paths.candidates / f".{cand_id}.{uuid.uuid4().hex[:8]}.tmp"
        if src.is_file():
            tmp.mkdir(parents=True)
            shutil.copy2(src, tmp / src.name)
        else:
            shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".venv"))
        try:
            os.rename(tmp, dst)
        except OSError:  # another process stored the same candidate first
            shutil.rmtree(tmp, ignore_errors=True)
    if not meta_path.exists():
        write_json_atomic(meta_path, {
            "cand_id": cand_id, "sha256": digest, "kind": "file" if src.is_file() else "dir",
            "entry_name": src.name if src.is_file() else None, "bytes": size, "original": src.as_posix(),
        })
    return cand_id, candidate_entry(paths, cand_id)


def candidate_entry(paths: RunPaths, cand_id: str) -> Path:
    dst = paths.candidates / cand_id
    if not dst.is_dir():
        raise SwarmError(f"unknown candidate {cand_id}")
    meta = read_json(paths.candidates / f"{cand_id}.meta.json", default={})
    if meta.get("kind") == "file" and meta.get("entry_name"):
        return dst / meta["entry_name"]
    return dst


_CAND_ID = re.compile(r"^[0-9a-f]{12}$")  # a content hash prefix; anything else is treated as a path


def resolve_candidate(paths: RunPaths, ref: str, ledger: Ledger | None = None) -> tuple[str, Path]:
    """Accept a candidate id, an eval id, a result-message id, or a path."""
    ref = str(ref).strip()
    if _CAND_ID.match(ref) and (paths.candidates / ref).is_dir():
        return ref, candidate_entry(paths, ref)
    if ref[:1] == "E" and ref[1:].isdigit():
        rec = (ledger or Ledger(paths)).get(ref)
        if rec is None:
            raise SwarmError(f"unknown evaluation {ref}")
        return rec["cand_id"], candidate_entry(paths, rec["cand_id"])
    if ref[:1] == "M" and ref[1:].isdigit():
        from .blackboard import Blackboard

        msg = Blackboard(paths).get(ref)
        cid = ((msg or {}).get("evidence") or {}).get("cand_id")
        if not cid:
            raise SwarmError(f"message {ref} carries no evaluated candidate")
        return cid, candidate_entry(paths, cid)
    limit = 2_000_000
    if paths.contract.exists():
        limit = int((paths.load_contract().get("candidate") or {}).get("max_bytes", limit) or limit)
    return snapshot_candidate(paths, ref, limit)


# --------------------------------------------------------------------- execution


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=20)
        else:
            import signal

            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:  # pragma: no cover - best effort
        try:
            proc.kill()
        except Exception:
            pass


def run_command(cmd: list[str], cwd: Path, timeout: float, env: dict | None = None) -> dict:
    """Run a command with a hard timeout that also kills its children."""
    kwargs: dict[str, Any] = dict(cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    else:
        kwargs["start_new_session"] = True
    start = time.time()
    try:
        proc = subprocess.Popen(cmd, **kwargs)
    except FileNotFoundError as exc:
        return {"returncode": 127, "stdout": "", "stderr": f"command not found: {exc}", "timed_out": False, "runtime_s": 0.0}
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            out, err = proc.communicate(timeout=15)
        except Exception:
            out, err = b"", b""
        timed_out = True
    return {
        "returncode": proc.returncode, "timed_out": timed_out, "runtime_s": round(time.time() - start, 3),
        "stdout": (out or b"").decode("utf-8", "replace"), "stderr": (err or b"").decode("utf-8", "replace"),
    }


def build_command(contract: dict, mapping: dict[str, str]) -> list[str]:
    out = []
    for part in contract["evaluator"]["command"]:
        for key, value in mapping.items():
            part = part.replace("{" + key + "}", value)
        out.append(part)
    return out


def execute_evaluator(paths: RunPaths, contract: dict, entry: Path, split: str) -> dict:
    """Run the evaluator once.  Returns the parsed result plus process information."""
    for key in ("public_dir", "sealed_dir"):
        where = contract["data"].get(key)
        if where and not Path(where).is_dir():
            raise SwarmError(
                f"the problem's data folder is not where this run was created from ({key}: {where}). A run carries its own "
                "evaluator but not the data: put the problem folder back at that place, or start a new run from where it is now. "
                "Commands that only read the run (state, report, the blackboard, credit) do not need the data.")
    workdir = paths.tmp / f"eval-{uuid.uuid4().hex[:12]}"
    workdir.mkdir(parents=True, exist_ok=True)
    out_file = workdir / "result.json"
    mapping = {
        "candidate": entry.as_posix(), "split": split, "out": out_file.as_posix(),
        "evaluator_dir": Path(contract["evaluator"]["dir"]).as_posix(),
        "public_dir": str(contract["data"].get("public_dir") or ""),
        "sealed_dir": str(contract["data"].get("sealed_dir") or ""),
        "run_dir": paths.root.as_posix(), "workdir": workdir.as_posix(),
        "contract_dir": str(contract.get("_contract_dir") or ""), "python": sys.executable,
    }
    env = dict(os.environ)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "SWARM_SPLIT": split})
    proc = run_command(build_command(contract, mapping), workdir, float(contract["evaluator"].get("timeout_s", 900)), env)
    result: dict[str, Any] | None = None
    error: str | None = None
    if proc["timed_out"]:
        error = f"evaluator timed out after {contract['evaluator'].get('timeout_s')}s"
    elif not out_file.exists():
        error = f"evaluator wrote no result (exit code {proc['returncode']})"
    else:
        try:
            result = read_json(out_file)
            if not isinstance(result, dict):
                result, error = None, "evaluator result is not a JSON object"
        except Exception as exc:  # malformed JSON
            error = f"evaluator result is not valid JSON: {exc}"
    shutil.rmtree(workdir, ignore_errors=True)
    return {"result": result, "error": error, "proc": proc}


def normalise_result(result: dict | None, error: str | None, contract: dict) -> dict:
    """Validate evaluator output and recompute the headline score from unit scores."""
    out: dict[str, Any] = {"valid": False, "error": error, "score": None, "reported_score": None, "score_se": None,
                           "n_units": 0, "metrics": {}, "diagnostics": {}, "unit_ids": None, "unit_scores": None,
                           "unit_clusters": None, "warnings": []}
    if result is None:
        return out
    out["metrics"] = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
    out["diagnostics"] = result.get("diagnostics") if isinstance(result.get("diagnostics"), dict) else {}
    if not result.get("valid", False):
        out["error"] = clip(str(result.get("error") or "evaluator reported the candidate invalid"), 600)
        return out
    raw_score = result.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        # a boolean is an int in Python: a True that became 1.0 has silently scored failures before
        out["error"] = "evaluator returned no numeric score (score must be a JSON number)"
        return out
    try:
        reported = float(raw_score)
    except OverflowError:
        out["error"] = "evaluator returned a score too large to be a number"
        return out
    if not math.isfinite(reported):
        out["error"] = "evaluator returned a non-finite score"
        return out
    out["reported_score"] = reported
    score = reported
    units = result.get("unit_scores")
    agg = contract["objective"].get("aggregate", "mean")
    ppy = float(contract["objective"].get("periods_per_year", 1.0) or 1.0)
    if isinstance(units, list) and units:
        if any(isinstance(u, bool) or not isinstance(u, (int, float)) for u in units):
            out["error"] = "unit_scores must be JSON numbers"
            return out
        try:
            arr = [float(u) for u in units]
        except OverflowError:
            out["error"] = "unit_scores contain a value too large to be a number"
            return out
        if not all(math.isfinite(u) for u in arr):
            out["error"] = "unit_scores contain NaN or inf"
            return out
        ids = result.get("unit_ids")
        if not (isinstance(ids, list) and len(ids) == len(arr)):
            ids = list(range(len(arr)))
            out["warnings"].append("unit_ids missing or misaligned; positional ids used")
        ids = [str(i) for i in ids]
        if len(set(ids)) != len(ids):
            # units are paired by id between a challenger and the incumbent: an id that names two units pairs nothing
            out["error"] = "unit_ids are not unique: every unit needs its own id so that candidates can be paired unit by unit"
            return out
        out["unit_scores"], out["unit_ids"] = arr, ids
        clusters = result.get("unit_clusters")
        if isinstance(clusters, list) and len(clusters) == len(arr):
            out["unit_clusters"] = [str(c) for c in clusters]
        out["n_units"] = len(arr)
        if agg != "exact":
            recomputed = sc.aggregate(arr, agg, ppy)
            if not math.isfinite(recomputed):
                out["error"] = (f"the '{agg}' score is undefined for these unit scores (for example a Sharpe ratio of a "
                                "constant series): the candidate cannot be ranked by this objective")
                return out
            if abs(recomputed - reported) > 1e-6 + 1e-4 * abs(recomputed):
                out["warnings"].append(f"evaluator reported score {reported:.6g} but unit scores give {recomputed:.6g}; host value used")
            score = recomputed
            # the same view of dependence as the gate's test: the selection grid and the vault's interval are
            # multiples of this number, and with clustered units the independent-units formula is too small
            gate_se = contract["gate"].get("se")
            out["score_se"] = sc.score_se(arr, agg, "hac" if gate_se in ("hac", "ewc") else ("cluster" if gate_se == "cluster" else "iid"),
                                          ppy, clusters=out["unit_clusters"])
    elif contract.get("regime") == "statistical":
        out["error"] = "statistical regime requires unit_scores (per-unit contributions) from the evaluator"
        return out
    else:
        out["n_units"] = int(result.get("n_units") or 1)
    out["score"], out["valid"] = score, True
    return out


# ---------------------------------------------------------------------- feedback


def bucket(score: float, step: float) -> float:
    if not step or step <= 0:
        return score
    return round(round(score / step) * step, 10)


def selection_feedback(contract: dict, manifest: dict, ledger: Ledger, paths: RunPaths, split: str, raw: float,
                       series: dict | None) -> tuple[float | None, dict]:
    """What the swarm is allowed to learn about a selection-set score.

    The selection split is queried far more often than any other held-out data, so what comes back is
    rationed.  Seats that share a blackboard are, statistically, ONE adaptive analyst, so there is one
    feedback instance for the whole run, not one per seat.

    ``bucket``  the score rounded to a fixed grid (``step_se`` baseline standard errors), plus one bit:
                does it beat the incumbent by more than one paired standard error?
    ``ladder``  Blum & Hardt's leaderboard rule: a new value is released only when it beats the run's
                best so far by more than one step; otherwise the answer is "no improvement" and nothing
                else (plus the same incumbent bit).
    ``raw``     the exact score (no protection; only sensible in exact regimes).

    Worst-case guarantees for reusable holdouts are vacuous at realistic sample sizes; this is a
    leakage limiter, not a certificate.  The certificate comes from the fresh confirmation slices.
    """
    fb = contract["selection_feedback"]
    mech = fb.get("mechanism", "bucket")
    step = float(manifest.get("selection_step") or 0.0)
    prior = [e.get("public_score") for e in ledger.evals()
             if e.get("split") == split and e.get("valid") and e.get("purpose") == "explore" and e.get("public_score") is not None]
    floor = manifest.get("baseline_selection_public")
    known = prior + ([floor] if floor is not None else [])
    run_best = max(known) if known else None

    beats = None
    champion = (ledger.champion() or {}).get("cand_id")
    if series and champion:
        inc = next((ledger.series(e["id"]) for e in ledger.find(champion, split)), None)
        if inc:
            try:
                from .gate import paired_statistic  # local import: gate imports this module

                stat = paired_statistic(contract, series, inc)
                beats = bool(stat["delta"] > 0 and stat["z"] >= 1.0)
            except Exception:
                beats = None

    if mech == "raw" or step <= 0:
        public: float | None = raw
        released = True
    elif mech == "bucket":
        public, released = bucket(raw, step), True
    else:  # ladder: one shared instance for the whole run
        if run_best is None or raw > run_best + step:
            public, released = bucket(raw, step), True
        else:
            public, released = None, False
    info = {"mechanism": mech, "step": step, "run_best_before": run_best,
            "beats_incumbent_by_one_paired_se": beats}
    if not released:
        info["note"] = ("no new value released: this candidate does not beat the run's best selection score by more "
                        "than one step. That is all the selection split will say about it.")
    else:
        info["note"] = "selection scores are deliberately coarse and looks are scarce: iterate on the dev split."
    return public, info


# ------------------------------------------------------------------------ run_eval


def check_token(manifest: dict, token: str | None) -> bool:
    return bool(token) and sha256_text(token.strip()) == manifest.get("host_token_sha256")


def run_eval(
    paths: RunPaths,
    candidate: str,
    split: str,
    seat: str,
    round_no: int = 0,
    stage: str | None = None,
    purpose: str = "explore",
    token: str | None = None,
    note: str | None = None,
    force: bool = False,
) -> dict:
    """Evaluate a candidate.  Returns the PUBLIC view for the caller (private data stays in .host)."""
    contract = paths.load_contract()
    manifest = paths.load_manifest()
    ledger = Ledger(paths)
    roles = all_splits(contract)
    if split not in roles:
        raise SwarmError(f"unknown split {split!r}", known=roles)
    role = roles[split]
    if not seat:
        raise SwarmError("seat is required (who is asking?)")
    if purpose not in HOST_PURPOSES | {"explore"}:
        raise SwarmError(f"unknown purpose {purpose!r}")

    intact, actual = evaluator_intact(contract)
    if not intact:
        raise SwarmError(
            "the frozen evaluator has been modified since the run started; every score from here on would be "
            "meaningless. Restore it or start a new run.", expected=contract["evaluator"].get("sha256"), actual=actual)

    # ---- capability check for held-out splits (always audited)
    if role in SEALED_ROLES:
        granted = check_token(manifest, token) and purpose in HOST_PURPOSES
        ledger.log_sealed(event="eval_request", split=split, role=role, seat=seat, purpose=purpose, round=round_no,
                          granted=granted, candidate=str(candidate)[:200])
        if not granted:
            raise SwarmError(
                f"split '{split}' is sealed. Only the host's gate/vault commands may evaluate on it, and this "
                "attempt has been recorded in the audit log.")
    elif purpose != "explore" and not check_token(manifest, token):
        raise SwarmError(f"purpose '{purpose}' is reserved for host commands")

    cand_id, entry = resolve_candidate(paths, candidate, ledger)

    # ---- selection looks are scarce
    fb_cfg = contract["selection_feedback"]
    if role == "selection" and purpose == "explore" and fb_cfg.get("budget_per_stage"):
        _reserve_selection_look(paths, ledger, fb_cfg, seat, stage, split, cand_id)

    # ---- policy lint
    violations = lint_candidate(entry, contract["candidate"].get("policy")) if contract["candidate"].get("kind", "").startswith("python") else []

    cached_from = None
    cached_health = None
    proc_info: dict[str, Any] = {}
    if violations:
        norm = normalise_result(None, "candidate violates the sandbox policy", contract)
        norm["policy_violations"] = violations[:20]
    else:
        prior = ledger.find(cand_id, split) if (contract["evaluator"].get("deterministic", True) and not force) else []
        priv = ledger.private(prior[0]["id"]) if prior else None
        if priv is not None:
            cached_from = prior[0]["id"]
            ser = ledger.series(cached_from) or {}
            norm = {"valid": True, "error": None, "score": priv.get("score"), "reported_score": priv.get("reported_score"),
                    "score_se": priv.get("score_se"), "n_units": priv.get("n_units", 0), "metrics": priv.get("metrics", {}),
                    "diagnostics": priv.get("diagnostics", {}), "unit_ids": ser.get("unit_ids"), "unit_scores": ser.get("unit_scores"),
                    "unit_clusters": ser.get("unit_clusters"), "warnings": []}
            proc_info = {"runtime_s": 0.0}
            # the health verdict as first measured: on a held-out split the private record keeps no diagnostics,
            # so an evaluator's own verdict (diagnostics.health) could not be recomputed from it
            cached_health = priv.get("health_full")
        else:
            run = execute_evaluator(paths, contract, entry, split)
            norm = normalise_result(run["result"], run["error"], contract)
            proc_info = {"runtime_s": run["proc"]["runtime_s"], "returncode": run["proc"]["returncode"],
                         "timed_out": run["proc"]["timed_out"]}
            if not norm["valid"]:
                proc_info["stderr_tail"] = clip_tail(run["proc"]["stderr"], 1800)
                proc_info["stdout_tail"] = clip_tail(run["proc"]["stdout"], 600)

    health = {"ok": True, "violations": []}
    if norm["valid"]:
        health = check_health(contract.get("health", []), norm["metrics"])
        ev_health = (norm.get("diagnostics") or {}).get("health")
        if isinstance(ev_health, dict) and ev_health.get("ok") is False:
            health = {"ok": False, "violations": health["violations"] + list(ev_health.get("violations", []))}

    if norm["valid"] and norm.get("unit_ids"):
        missing = _unit_gap(contract, ledger, split, cand_id, norm["unit_ids"])
        if missing:
            health = {"ok": False, "violations": health["violations"] + [missing]}
    if cached_from is not None and isinstance(cached_health, dict) and "ok" in cached_health:
        health = cached_health

    full_health = health
    if role not in OPEN_ROLES:
        # on held-out data a health gate is pass/fail: which rule broke, never the measured value
        health = {"ok": health["ok"], "violations": [
            {k: v[k] for k in ("metric", "rule", "problem", "hard", "why") if k in v} for v in health["violations"]]}

    # ---- what the caller may see
    public: dict[str, Any] = {
        "round": round_no, "stage": stage, "seat": seat, "purpose": purpose, "split": split, "split_role": role,
        "cand_id": cand_id, "valid": bool(norm["valid"]), "error": norm["error"], "n_units": norm["n_units"],
        "health": health, "cached_from": cached_from,
    }
    if role in OPEN_ROLES:
        # How long an evaluation takes is up to the candidate.  On a held-out split it would carry what the candidate
        # computed from the held-out data past every fixed sentence, so there only the host keeps it (private proc).
        public["runtime_s"] = proc_info.get("runtime_s")
    if note:
        public["note"] = clip(note, 300)
    if norm.get("policy_violations"):
        public["policy_violations"] = norm["policy_violations"]
    if norm.get("warnings"):
        public["warnings"] = norm["warnings"]
    if norm["valid"]:
        if role in OPEN_ROLES:
            public.update(public_score=norm["score"], score_se=norm["score_se"], public_metrics=norm["metrics"])
            twins = behaviour_twins(paths, ledger, split, cand_id, norm.get("unit_scores"))
            if twins:
                public["behaviour_twins"] = twins
            corr = champion_correlation(paths, ledger, split, cand_id, norm.get("unit_scores"))
            if corr is not None:
                public["champion_correlation"] = corr
        elif role == "selection":
            if not health["ok"]:
                # A candidate that breaks a hard health rule can never be released, so its score here has no use, and
                # it is a channel: one that answers a few chosen units and declines the rest has a score that reads
                # their outcomes.  The caller is told which rule failed (health above) and nothing else.
                public["public_score"] = None
                if purpose == "explore":
                    public["feedback"] = {
                        "mechanism": fb_cfg.get("mechanism", "bucket"), "step": float(manifest.get("selection_step") or 0.0),
                        "beats_incumbent_by_one_paired_se": None,
                        "note": ("no score: this candidate violates a hard health rule (see health), so it cannot be released "
                                 "and its selection score is not shown. Find the cause on the dev split.")}
            elif purpose == "explore":
                ser = {"unit_ids": norm["unit_ids"], "unit_scores": norm["unit_scores"]} if norm.get("unit_scores") else None
                if ser and norm.get("unit_clusters"):
                    ser["unit_clusters"] = norm["unit_clusters"]  # gate.se "cluster": the incumbent bit needs them
                pub, info = selection_feedback(contract, manifest, ledger, paths, split, norm["score"], ser)
                public.update(public_score=pub, feedback=info)
            elif manifest.get("selection_step") is not None:
                public.update(public_score=bucket(norm["score"], float(manifest["selection_step"])))
            # (before the step exists - the baseline at init - nothing is published; the
            #  bucketed baseline score is written to the manifest once the step is known)
        # confirm / vault: nothing beyond validity and health
    else:
        if role in OPEN_ROLES or role == "selection":
            public["stderr_tail"] = proc_info.get("stderr_tail")
            public["stdout_tail"] = proc_info.get("stdout_tail")

    private = {
        "score": norm["score"], "reported_score": norm["reported_score"], "score_se": norm["score_se"],
        "metrics": norm["metrics"], "diagnostics": norm["diagnostics"] if role in OPEN_ROLES else {},
        "evaluator_sha256": contract["evaluator"].get("sha256"), "proc": proc_info, "health_full": full_health,
    }
    series = None
    if norm["valid"] and norm.get("unit_scores") is not None:
        series = {"unit_ids": norm["unit_ids"], "unit_scores": norm["unit_scores"]}
        if norm.get("unit_clusters"):
            series["unit_clusters"] = norm["unit_clusters"]
    stored = ledger.record(public, private, series, series_is_public=(role in OPEN_ROLES))

    view = dict(stored)
    if role in OPEN_ROLES and norm["valid"]:
        view["diagnostics"] = norm["diagnostics"]
        if series is not None:
            view["series_file"] = (paths.series / f"{stored['id']}.json").as_posix()
        if stored.get("behaviour_twins"):
            view["note_twins"] = ("this candidate's per-unit scores are almost identical to candidates already "
                                  "scored; it may be the same idea in other words. Check before spending more on it.")
    if role == "selection" and purpose == "explore" and fb_cfg.get("budget_per_stage"):
        used_now = _looks(paths, ledger, seat, split, stage=stage)
        per_round = int(fb_cfg["budget_per_stage"]) * int(fb_cfg.get("max_stages_per_round", 4) or 4)
        closes = [str(read_json(f, default={}).get("ts", "")) for f in paths.state.glob("round-*.json")]
        round_now = _looks(paths, ledger, seat, split, since_ts=max(closes) if closes else None)
        left_stage = max(0, int(fb_cfg["budget_per_stage"]) - len(used_now))
        left_round = max(0, per_round - len(round_now))
        view["selection_budget"] = {"per_stage": int(fb_cfg["budget_per_stage"]), "used": len(used_now),
                                    "remaining": min(left_stage, left_round),
                                    "per_round": per_round, "used_this_round": len(round_now), "remaining_this_round": left_round}
    return view


def _unit_gap(contract: dict, ledger: Ledger, split: str, cand_id: str, unit_ids: list) -> dict | None:
    """A hard health violation if this candidate was not scored on the units the baseline was scored on.

    Candidates are compared unit by unit, so a candidate that returns no score for the rows it does badly
    on would be ranked on the rest and could not be paired at the gate at all.  The baseline's first
    evaluation on a split defines that split's units.
    """
    base = (ledger.champion() or {}).get("baseline_cand_id")
    if not base or base == cand_id:
        return None
    ref = next((ledger.series(e["id"]) for e in ledger.find(base, split)), None)
    ref_ids = set(str(u) for u in ((ref or {}).get("unit_ids") or []))
    if not ref_ids:
        return None
    mine = set(str(u) for u in unit_ids)
    shared = len(mine & ref_ids)
    need = float(contract["gate"].get("min_shared_units", 1.0) or 1.0)
    if shared >= need * max(len(mine), len(ref_ids)):
        return None
    share = "all of them" if need >= 1.0 else f"at least {need:.0%} of them"
    # the counts go under "value", which a held-out reply leaves out like every measured value: the candidate
    # chooses them by choosing which units to decline
    return {"metric": "units_scored", "hard": True, "rule": f"the same units as the baseline ({share})",
            "problem": "scored on other units than the baseline on this split",
            "value": f"scored on {len(mine)} units, {shared} of which are among the baseline's {len(ref_ids)}",
            "why": "candidates are compared unit by unit; a candidate may not be ranked on a subset of the units"}


def _looks(paths: RunPaths, ledger: Ledger, seat: str, split: str, stage: str | None = "*", since_ts: str | None = None) -> set[str]:
    """Distinct candidates a seat has brought to the selection split: recorded evaluations plus reservations."""
    out: set[str] = set()
    for e in ledger.evals():
        if e.get("seat") != seat or e.get("split") != split or e.get("purpose") != "explore":
            continue
        if stage != "*" and e.get("stage") != stage:
            continue
        if since_ts is not None and str(e.get("ts", "")) <= since_ts:
            continue
        out.add(e.get("cand_id"))
    for f in (paths.root / "ledger" / "looks").glob("*.json"):
        r = read_json(f, default=None) or {}
        if r.get("seat") != seat or r.get("split") != split:
            continue
        if stage != "*" and r.get("stage") != stage:
            continue
        if since_ts is not None and str(r.get("ts", "")) <= since_ts:
            continue
        out.add(r.get("cand_id"))
    return out


def _reserve_selection_look(paths: RunPaths, ledger: Ledger, fb_cfg: dict, seat: str, stage: str | None, split: str,
                            cand_id: str) -> None:
    """Count this look against the seat's budget BEFORE the evaluator runs, under a lock.

    Checking the ledger and then evaluating is a race: six looks launched together all saw "two looks
    used" and all ran.  The check and the reservation therefore happen inside one critical section.
    Two bounds apply: per stage (the label is the caller's), and per seat since the host last closed a
    round, which holds whatever labels are used.
    """
    budget = int(fb_cfg["budget_per_stage"])
    per_round = budget * int(fb_cfg.get("max_stages_per_round", 4) or 4)
    looks_dir = paths.root / "ledger" / "looks"
    looks_dir.mkdir(parents=True, exist_ok=True)
    lock = looks_dir / ".lock"
    deadline = time.time() + 60.0
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except (FileExistsError, PermissionError) as exc:
            # On Windows a lock file that its holder is deleting at this very instant refuses to be created with
            # "permission denied" instead of "file exists".  Both mean the same here: somebody holds it, so wait.
            if isinstance(exc, PermissionError) and os.name != "nt":
                raise
            try:
                if time.time() - lock.stat().st_mtime > 120.0:  # a holder that died long ago
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.time() > deadline:
                raise SwarmError("the selection-look ledger is busy; try again in a moment")
            time.sleep(0.05)
    try:
        used = _looks(paths, ledger, seat, split, stage=stage)
        if cand_id not in used and len(used) >= budget:
            raise SwarmError(
                "selection budget for this stage is spent: iterate on the dev split and bring only finalists "
                "to the selection split.", budget=budget, used=len(used), stage=stage)
        closes = [str(read_json(f, default={}).get("ts", "")) for f in paths.state.glob("round-*.json")]
        in_round = _looks(paths, ledger, seat, split, since_ts=max(closes) if closes else None)
        if cand_id not in in_round and len(in_round) >= per_round:
            raise SwarmError(
                "selection budget for this round is spent: a seat gets at most "
                f"{per_round} selection looks between two round closes, whatever stage labels it uses.",
                budget_per_round=per_round, used=len(in_round))
        if cand_id not in used:
            from .util import now_iso

            write_json_atomic(looks_dir / f"{uuid.uuid4().hex[:16]}.json",
                              {"seat": seat, "stage": stage, "split": split, "cand_id": cand_id, "ts": now_iso()})
    finally:
        # Windows refuses to delete a file that another process has open for an instant (a waiter looking at its
        # age).  Try again briefly; a lock that is left behind is taken over by the next caller after two minutes.
        for _ in range(80):
            try:
                lock.unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.025)


def behaviour_twins(paths: RunPaths, ledger: Ledger, split: str, cand_id: str, unit_scores: list | None,
                    limit: int = 150) -> list[dict]:
    """Earlier candidates whose per-unit scores on this open split are almost identical.

    Two candidates that behave the same are the same idea whatever their code looks like.  Telling a
    seat so is how the swarm avoids the same dead end being walked twice under different notation.
    """
    if not unit_scores or len(unit_scores) < 20:
        return []
    import numpy as np

    mine = np.asarray(unit_scores, dtype=float)
    if float(mine.std()) == 0.0:
        return []
    seen: set[str] = {cand_id}
    out: list[dict] = []
    for e in reversed(ledger.evals()):
        if len(seen) > limit:
            break
        cid = e.get("cand_id")
        if e.get("split") != split or not e.get("valid") or cid in seen:
            continue
        seen.add(cid)
        ser = ledger.series(e["id"])
        other = np.asarray((ser or {}).get("unit_scores") or [], dtype=float)
        if other.shape != mine.shape or float(other.std()) == 0.0:
            continue
        corr = float(np.corrcoef(mine, other)[0, 1])
        if corr >= TWIN_CORRELATION:
            out.append({"cand_id": cid, "eval_id": e["id"], "correlation": round(corr, 5), "seat": e.get("seat")})
    out.sort(key=lambda t: t["correlation"], reverse=True)
    return out[:3]


def champion_correlation(paths: RunPaths, ledger: Ledger, split: str, cand_id: str, unit_scores: list | None) -> dict | None:
    """Correlation of this candidate's per-unit scores with the current champion's on an open split.

    ``behaviour_twins`` lists only the three closest candidates, so a faithful rebuild of the champion can
    fall off that list once a few look-alikes exist.  This states the one comparison a replication needs.
    """
    champion = (ledger.champion() or {}).get("cand_id")
    if not champion or not unit_scores or len(unit_scores) < 20:
        return None
    import numpy as np

    mine = np.asarray(unit_scores, dtype=float)
    ref = next((ledger.series(e["id"]) for e in ledger.find(champion, split)), None)
    other = np.asarray((ref or {}).get("unit_scores") or [], dtype=float)
    if other.shape != mine.shape:
        return None
    if champion == cand_id:
        return {"champion": champion, "correlation": 1.0, "same_candidate": True}
    if float(mine.std()) == 0.0 or float(other.std()) == 0.0:
        return {"champion": champion, "correlation": None, "note": "a constant series has no correlation"}
    return {"champion": champion, "correlation": round(float(np.corrcoef(mine, other)[0, 1]), 5),
            "max_abs_unit_difference": float(np.max(np.abs(mine - other)))}


def clip_tail(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "…" + text[-limit:]
