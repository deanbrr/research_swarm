"""The problem contract: what "solved" means, fixed before the swarm starts.

A swarm is only as trustworthy as the thing that scores it.  The contract pins
that thing down once, as data, and ``freeze`` copies it (and the evaluator it
names) into the run so that nothing an agent does later can move the goalposts.

Three evaluation regimes
------------------------
``exact``        a complete mechanical checker exists (a feasible solution and
                 its objective, a proof).  Better-and-valid is simply better;
                 there is no sampling noise and no multiple-testing problem.
``statistical``  performance is estimated on finite data (backtests, forecast
                 accuracy, heuristic quality over instances).  Releases are
                 gated on FRESH confirmation slices, the selection set gives
                 limited feedback, and a sealed vault is opened once.
``judgment``     no executable checker.  The swarm can still organise evidence
                 and attack claims, but results carry the lowest confidence tier.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

from .util import SwarmError, read_json, sha256_path, sha256_text, dumps

SCHEMA = "swarm-contract/1"
REGIMES = ("exact", "statistical", "judgment")
DOMAINS = ("finance", "optimization", "predictive", "general")
AGGREGATES = ("mean", "sum", "median", "sharpe", "neg_rmse", "exact")
SE_METHODS = ("ewc", "iid", "hac", "cluster", "bootstrap")
FEEDBACK = ("raw", "bucket", "ladder")

DEFAULT_ALLOWED_IMPORTS = [
    "math", "cmath", "statistics", "itertools", "functools", "collections", "dataclasses", "typing",
    "enum", "heapq", "bisect", "operator", "random", "decimal", "fractions", "numbers", "abc", "copy",
    "datetime", "time", "warnings", "re", "string", "json",
    "numpy", "pandas", "scipy", "sklearn", "statsmodels", "numba", "lightgbm", "xgboost", "catboost",
    "cvxpy", "ortools", "highspy", "pyomo", "networkx", "sympy", "arch", "pmdarima", "torch",
]

DEFAULTS: dict[str, Any] = {
    "schema": SCHEMA,
    "domain": "general",
    "regime": "statistical",
    "objective": {"metric": "score", "aggregate": "mean", "periods_per_year": 1.0, "description": ""},
    "candidate": {
        "kind": "python_file", "entry": "candidate.py", "interface_doc": None, "max_bytes": 2_000_000,
        "policy": {"lint": True, "allowed_imports": DEFAULT_ALLOWED_IMPORTS, "extra_banned_names": [], "extra_banned_attrs": []},
    },
    "evaluator": {"dir": "evaluator", "command": None, "timeout_s": 900, "deterministic": True},
    "data": {"public_dir": None, "sealed_dir": None, "manifest": None},
    # dev: open, full diagnostics.  selection: held out, coarse feedback.  confirm: fresh slices, one per
    # release decision.  vault: opened once.  aux: extra open scored splits with no gate (for example
    # "bound", where a candidate is a bound certificate).  placebo: held-out data on which NO candidate
    # can legitimately beat the placebo reference; a significant gain there refutes the candidate.
    "splits": {"dev": "train", "selection": "selection", "confirm": [], "vault": None, "aux": [], "placebo": []},
    "placebo": {"reference": None, "z": 2.326},
    "gate": {
        "aggregate": None, "se": "ewc", "z": 1.645, "min_effect": 0.0, "hac_lags": None, "ewc_dof": None, "block": None,
        "bootstrap_B": 2000, "max_challengers": 1, "reuse": "fresh", "exact_tolerance": 1e-9,
        "require_wilcoxon": False, "min_shared_units": 1.0,
        # "fixed": every gate tests at z (each release is individually valid at that level).
        # "spending": gate r tests at alpha * 6/(pi^2 r^2), so the whole lineage of releases is valid at alpha.
        "alpha_schedule": "fixed",
    },
    # one shared feedback instance for the whole run; very few looks per seat per stage
    "selection_feedback": {"mechanism": "bucket", "step_se": 1.0, "min_step": 0.0, "budget_per_stage": 2},
    "health": [],
    "baseline": {"path": None},
    "verification": {"profile": None, "options": {}},
    "defaults": {"groups": 3, "seats": 2, "rounds": 3},
    "blackboard": {"read_budget_per_stage": 12, "decay": 0.9},
}


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_contract(path: str | Path) -> dict:
    """Read, default-fill, path-resolve and validate a contract file."""
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        p = p / "contract.json"
    if not p.exists():
        raise SwarmError(f"contract not found: {p}")
    raw = read_json(p)
    if not isinstance(raw, dict):
        raise SwarmError("contract must be a JSON object")
    shape = _shape_problems(raw)
    if shape:
        raise SwarmError("invalid problem contract", problems=shape, contract=p.as_posix())
    # merge into a deep copy: the path resolution below writes into nested dicts, and a section the
    # contract does not mention would otherwise be the DEFAULTS object itself
    c = _merge(copy.deepcopy(DEFAULTS), raw)
    base = p.parent
    c["_contract_path"] = p.as_posix()
    c["_contract_dir"] = base.as_posix()

    def resolve(value: str | None) -> str | None:
        if not value:
            return None
        q = Path(value).expanduser()
        return (q if q.is_absolute() else (base / q)).resolve().as_posix()

    c["evaluator"]["dir"] = resolve(c["evaluator"].get("dir"))
    for key in ("public_dir", "sealed_dir", "manifest"):
        c["data"][key] = resolve(c["data"].get(key))
    c["baseline"]["path"] = resolve(c["baseline"].get("path"))
    c["placebo"]["reference"] = resolve(c["placebo"].get("reference")) or c["baseline"]["path"]
    if c.get("problem_statement"):
        c["problem_statement"] = resolve(c["problem_statement"])
    if c["candidate"].get("interface_doc"):
        c["candidate"]["interface_doc"] = resolve(c["candidate"]["interface_doc"])
    if c["gate"].get("aggregate") is None:
        c["gate"]["aggregate"] = c["objective"].get("aggregate", "mean")
    validate_contract(c)
    return c


_SECTIONS = ("objective", "candidate", "evaluator", "data", "splits", "placebo", "gate", "selection_feedback",
             "baseline", "verification", "defaults", "blackboard")
# (section, field, kind): kinds are "number", "posint", "int", "str", "bool", "strlist"
_FIELDS = (
    ("objective", "periods_per_year", "number"), ("objective", "aggregate", "str"), ("objective", "metric", "str"),
    ("candidate", "max_bytes", "posint"), ("candidate", "kind", "str"), ("candidate", "entry", "str"),
    ("evaluator", "timeout_s", "number"), ("evaluator", "deterministic", "bool"), ("evaluator", "dir", "str"),
    ("data", "public_dir", "str"), ("data", "sealed_dir", "str"), ("data", "manifest", "str"),
    ("splits", "dev", "str"), ("splits", "selection", "str"), ("splits", "vault", "str"),
    ("placebo", "z", "number"), ("placebo", "reference", "str"),
    ("gate", "min_effect", "number"), ("gate", "hac_lags", "int"), ("gate", "ewc_dof", "posint"),
    ("gate", "block", "posint"), ("gate", "bootstrap_B", "posint"), ("gate", "max_challengers", "posint"),
    ("gate", "max_gates", "posint"), ("gate", "exact_tolerance", "number"), ("gate", "require_wilcoxon", "bool"),
    ("gate", "min_shared_units", "number"),
    ("selection_feedback", "step_se", "number"), ("selection_feedback", "min_step", "number"),
    ("selection_feedback", "budget_per_stage", "nonnegint"), ("selection_feedback", "max_stages_per_round", "posint"),
    ("baseline", "path", "str"),
    ("blackboard", "read_budget_per_stage", "posint"), ("blackboard", "decay", "number"),
)


def _shape_problems(raw: dict) -> list[str]:
    """Problems of TYPE in a contract as written, found before anything indexes into it.

    A contract is written by people and by agents; a section given as a string, or "two minutes" where
    a number of seconds belongs, has to come back as a sentence that says what to fix, not as a crash.
    """
    problems: list[str] = []
    if "name" in raw and not isinstance(raw["name"], str):
        problems.append("name must be a string")
    for key in ("domain", "regime", "problem_statement"):
        if raw.get(key) is not None and not isinstance(raw[key], str):
            problems.append(f"{key} must be a string")
    for section in _SECTIONS:
        if section in raw and raw[section] is not None and not isinstance(raw[section], dict):
            problems.append(f"{section} must be an object (a set of named fields), not {type(raw[section]).__name__}")
    if "health" in raw and raw["health"] is not None and not isinstance(raw["health"], list):
        problems.append("health must be a list of rules")
    for section, field, kind in _FIELDS:
        sec = raw.get(section)
        if not isinstance(sec, dict) or sec.get(field) is None:
            continue
        v = sec[field]
        ok = {
            "number": isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf"),
            "posint": isinstance(v, int) and not isinstance(v, bool) and v > 0,
            "nonnegint": isinstance(v, int) and not isinstance(v, bool) and v >= 0,
            "int": isinstance(v, int) and not isinstance(v, bool),
            "str": isinstance(v, str),
            "bool": isinstance(v, bool),
        }[kind]
        if not ok:
            want = {"number": "a number", "posint": "a positive whole number", "nonnegint": "a whole number, 0 or more",
                    "int": "a whole number", "str": "a string",
                    "bool": "true or false"}[kind]
            problems.append(f"{section}.{field} must be {want} (got {v!r})")
    cand = raw.get("candidate")
    if isinstance(cand, dict) and cand.get("policy") is not None:
        pol = cand["policy"]
        if not isinstance(pol, dict):
            problems.append("candidate.policy must be an object")
        else:
            for key in ("allowed_imports", "extra_banned_names", "extra_banned_attrs", "allow_attrs"):
                if pol.get(key) is not None and not (isinstance(pol[key], list) and all(isinstance(x, str) for x in pol[key])):
                    problems.append(f"candidate.policy.{key} must be a list of strings")
    ev = raw.get("evaluator")
    if isinstance(ev, dict) and isinstance(ev.get("timeout_s"), (int, float)) and not isinstance(ev.get("timeout_s"), bool) and ev["timeout_s"] <= 0:
        problems.append("evaluator.timeout_s must be positive (seconds)")
    return problems


def validate_contract(c: dict) -> None:
    problems: list[str] = _shape_problems(c)
    if problems:
        raise SwarmError("invalid problem contract", problems=problems, contract=c.get("_contract_path"))
    if not c.get("name"):
        problems.append("name is required")
    if c.get("domain") not in DOMAINS:
        problems.append(f"domain must be one of {DOMAINS}")
    regime = c.get("regime")
    if regime not in REGIMES:
        problems.append(f"regime must be one of {REGIMES}")
    if c["objective"].get("aggregate") not in AGGREGATES:
        problems.append(f"objective.aggregate must be one of {AGGREGATES}")
    if c["gate"].get("aggregate") not in AGGREGATES:
        problems.append(f"gate.aggregate must be one of {AGGREGATES}")
    if c["gate"].get("se") not in SE_METHODS:
        problems.append(f"gate.se must be one of {SE_METHODS}")
    if c["gate"].get("se") == "cluster" and c["gate"].get("aggregate") == "sharpe":
        problems.append("gate.se 'cluster' is not available for the sharpe aggregate (there is no cluster version of the "
                        "Sharpe-difference test here); use 'ewc'")
    msu = c["gate"].get("min_shared_units")
    if isinstance(msu, (int, float)) and not isinstance(msu, bool) and not (0.5 <= msu <= 1.0):
        problems.append("gate.min_shared_units must be between 0.5 and 1.0 (1.0 = every unit must be scored for both candidates)")
    if c["gate"].get("reuse") not in ("fresh", "alpha_spending"):
        problems.append("gate.reuse must be 'fresh' or 'alpha_spending'")
    if c["gate"].get("reuse") == "alpha_spending" and not c["gate"].get("max_gates"):
        problems.append("gate.reuse 'alpha_spending' needs gate.max_gates: how many gates you plan on the one reused "
                        "confirmation slice. Each gate tests at alpha divided by that number, and gates beyond it are refused, "
                        "so it has to be fixed before the search starts")
    if c["selection_feedback"].get("mechanism") not in FEEDBACK:
        problems.append(f"selection_feedback.mechanism must be one of {FEEDBACK}")

    ev = c["evaluator"]
    if regime != "judgment":
        cmd = ev.get("command")
        if not (isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd)):
            problems.append("evaluator.command must be a non-empty list of strings (an argv template)")
        elif not any("{candidate}" in x for x in cmd) or not any("{out}" in x for x in cmd):
            problems.append("evaluator.command must contain the {candidate} and {out} placeholders")
        if not ev.get("dir") or not Path(ev["dir"]).is_dir():
            problems.append(f"evaluator.dir does not exist: {ev.get('dir')}")
        if not c["baseline"].get("path") or not Path(c["baseline"]["path"]).exists():
            problems.append(
                "baseline.path is required and must exist: the naive incumbent every challenger has to beat "
                f"(got {c['baseline'].get('path')})"
            )

    sp = c["splits"]
    lists_ok = True
    for key in ("aux", "placebo", "confirm"):
        if not isinstance(sp.get(key) or [], list):
            problems.append(f"splits.{key} must be a list of split names")
            lists_ok = False
    if regime == "statistical":
        if not sp.get("selection"):
            problems.append("statistical regime needs splits.selection")
        if not isinstance(sp.get("confirm"), list) or not sp["confirm"]:
            problems.append(
                "statistical regime needs splits.confirm: a list of FRESH confirmation slices, one consumed per "
                "release decision (or a single slice with gate.reuse='alpha_spending')"
            )
        if not sp.get("vault"):
            problems.append("statistical regime needs splits.vault: the sealed slice opened exactly once at the end")
        names = ([sp.get("dev"), sp.get("selection"), *(sp.get("confirm") or []), sp.get("vault"),
                  *(sp.get("aux") or []), *(sp.get("placebo") or [])] if lists_ok else [])
        names = [n for n in names if n]
        if not all(isinstance(n, str) for n in names):
            problems.append("split names must be strings")
        elif len(set(names)) != len(names):
            problems.append("split names must be distinct (a slice may play only one role)")
        if c["gate"]["aggregate"] == "exact":
            problems.append("gate.aggregate 'exact' is only for the exact regime")
    if lists_ok and (sp.get("placebo") or []) and c["placebo"].get("reference") and not Path(c["placebo"]["reference"]).exists():
        problems.append(f"placebo.reference does not exist: {c['placebo']['reference']}")
    for rule in c.get("health", []):
        if (not isinstance(rule, dict) or "metric" not in rule or rule.get("op") not in ("<=", ">=", "<", ">", "==", "!=")
                or "value" not in rule):
            problems.append(f"bad health rule {rule!r}: need metric, op (<=,>=,<,>,==,!=) and value")
        elif rule["op"] in ("<=", ">=", "<", ">") and (isinstance(rule["value"], bool) or not isinstance(rule["value"], (int, float))):
            problems.append(f"bad health rule {rule!r}: the value of an ordering rule must be a number")
    z = c["gate"].get("z")
    if not isinstance(z, (int, float)) or z < 0:
        problems.append("gate.z must be a non-negative number (1.645 = one-sided 5%)")
    if problems:
        raise SwarmError("invalid problem contract", problems=problems, contract=c.get("_contract_path"))


def all_splits(c: dict) -> dict[str, str]:
    """split name -> role (dev | selection | confirm | vault | aux | placebo)."""
    sp = c["splits"]
    out: dict[str, str] = {}
    if sp.get("dev"):
        out[sp["dev"]] = "dev"
    if sp.get("selection"):
        out.setdefault(sp["selection"], "selection")
    for s in sp.get("confirm") or []:
        out[s] = "confirm"
    if sp.get("vault"):
        out[sp["vault"]] = "vault"
    for s in sp.get("aux") or []:
        out.setdefault(s, "aux")
    for s in sp.get("placebo") or []:
        out.setdefault(s, "placebo")
    return out


def data_fingerprint(directory: str | None, full_hash_limit: int = 200_000_000) -> dict | None:
    """A cheap, stable fingerprint of a data directory, so silent changes to the data are detectable.

    Files up to ``full_hash_limit`` bytes are hashed in full; larger ones by size plus their first
    and last 4 MB.
    """
    import hashlib

    from .util import iter_tree_files, sha256_file

    if not directory or not Path(directory).is_dir():
        return None
    root = Path(directory)
    h = hashlib.sha256()
    n = total = 0
    for f in iter_tree_files(root):
        size = f.stat().st_size
        n += 1
        total += size
        if size <= full_hash_limit:
            digest = sha256_file(f)
        else:
            part = hashlib.sha256()
            with open(f, "rb") as fh:
                part.update(fh.read(4 << 20))
                fh.seek(max(0, size - (4 << 20)))
                part.update(fh.read(4 << 20))
            digest = f"partial:{size}:{part.hexdigest()}"
        h.update(f"{f.relative_to(root).as_posix()}\0{digest}\n".encode("utf-8"))
    return {"files": n, "bytes": total, "sha256": h.hexdigest()}


def freeze(c: dict, run_root: Path) -> dict:
    """Copy the contract and its evaluator into the run and record their hashes."""
    frozen = {k: v for k, v in c.items()}
    src = c["evaluator"].get("dir")
    if src and c.get("regime") == "judgment" and not Path(src).is_dir():
        src = None  # a judgment problem is graded by reviewers; it needs no evaluator
        frozen["evaluator"] = dict(c["evaluator"], dir=None)
    if src:
        dst = run_root / "evaluator"
        s_real, d_real = Path(src).resolve(), dst.resolve()
        if s_real == d_real or s_real in d_real.parents or d_real in s_real.parents:
            raise SwarmError(
                "the run directory overlaps the problem's evaluator: a run keeps its own frozen copy of the evaluator, "
                "so it must live in a directory of its own, never in the problem directory",
                evaluator=s_real.as_posix(), run=Path(run_root).resolve().as_posix())
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".git"))
        frozen["evaluator"] = dict(c["evaluator"], dir=dst.as_posix(), source_dir=src, sha256=sha256_path(dst))
    if c["baseline"].get("path"):
        frozen["baseline"] = dict(c["baseline"], sha256=sha256_path(c["baseline"]["path"]))
    frozen["data"] = dict(c["data"], fingerprint={
        "public": data_fingerprint(c["data"].get("public_dir")),
        "sealed": data_fingerprint(c["data"].get("sealed_dir")),
    })
    stable = {k: v for k, v in frozen.items() if not k.startswith("_")}
    frozen["_sha256"] = sha256_text(dumps(stable, indent=None))
    return frozen


def contract_hash(c: dict) -> str:
    """Canonical hash of a frozen contract as it sits on disk (keys starting with "_" are bookkeeping)."""
    import json

    stable = {k: v for k, v in c.items() if not k.startswith("_")}
    return sha256_text(json.dumps(stable, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str))


def evaluator_intact(c: dict) -> tuple[bool, str | None]:
    """Has the frozen evaluator been modified since the run started?"""
    ev = c.get("evaluator", {})
    if not ev.get("dir") or not ev.get("sha256"):
        return True, None
    if not Path(ev["dir"]).is_dir():
        return False, None   # the frozen copy is gone: nothing can be scored, and a state query must still answer
    actual = sha256_path(ev["dir"])
    return actual == ev["sha256"], actual


def data_intact(c: dict) -> dict:
    """Compare the data directories with the fingerprints taken when the run was frozen."""
    out: dict[str, Any] = {"ok": True, "changed": []}
    recorded = (c.get("data") or {}).get("fingerprint") or {}
    for key in ("public", "sealed"):
        was = recorded.get(key)
        if not was:
            continue
        now = data_fingerprint(c["data"].get(f"{key}_dir"))
        if not now or now["sha256"] != was["sha256"]:
            out["ok"] = False
            out["changed"].append({"which": key, "was": was, "now": now})
    return out


def check_health(rules: list[dict], metrics: dict) -> dict:
    """Apply the contract's health gates to an evaluation's metrics."""
    violations: list[dict] = []
    for rule in rules or []:
        name, op, limit = rule["metric"], rule["op"], rule.get("value")
        if name not in metrics or metrics[name] is None:
            if rule.get("required", True):
                violations.append({"metric": name, "problem": "metric missing from evaluator output", "hard": bool(rule.get("hard", True))})
            continue
        v = metrics[name]
        try:
            if isinstance(v, bool) or (op in ("<=", ">=", "<", ">") and not isinstance(v, (int, float))):
                raise TypeError("not a number")
            ok = ((op == "<=" and v <= limit) or (op == ">=" and v >= limit) or (op == "<" and v < limit)
                  or (op == ">" and v > limit) or (op == "==" and v == limit) or (op == "!=" and v != limit))
        except TypeError:
            violations.append({"metric": name, "value": v if isinstance(v, (str, int, float, bool)) else repr(v)[:80],
                               "rule": f"{op} {limit}", "problem": "metric is not a number the rule can be applied to",
                               "hard": bool(rule.get("hard", True)), "why": rule.get("why", "")})
            continue
        if not ok:
            violations.append({"metric": name, "value": v, "rule": f"{op} {limit}", "hard": bool(rule.get("hard", True)),
                               "why": rule.get("why", "")})
    return {"ok": not any(v["hard"] for v in violations), "violations": violations}
