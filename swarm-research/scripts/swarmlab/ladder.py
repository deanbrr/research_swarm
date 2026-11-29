"""The equal-budget ladder: was the swarm worth more than the same compute spent independently?

"Recursive Collective Intelligence" (He et al., arXiv:2611.32606) grades a group against
independent agents that were given the same budget, on three rungs:

    level 1   the group beats ONE independent agent
    level 2   the group beats the answer a simple rule commits to from n independent agents
    level 3   the group beats pass@n: the best ANY selection among n independent answers can do

and proves that no rule which picks one of the independent answers can exceed pass@n.  A group
above level 3 therefore produced something through what its members exchanged, not through having
had more attempts.  Most multi-agent systems that "beat a single agent" stop at level 1.

The paper grades categorical answers over many questions.  Here there is one problem and a
continuous score, so the rungs are translated as follows.  Let M(.) be the contract's score on a
comparison split that neither arm ever touched, and take a pool of K independent agents, each of
which nominated one finalist using the selection split.

    single(n)     the expected score of one independent agent          (level 1 reference)
    selected(n)   the expected score of the finalist with the best SELECTION score among n
                  agents: what "run n agents, keep the best on validation" really delivers
                  (the continuous analogue of the vote: a cheap, fixed commit rule)
    oracle(n)     the expected score of the truly best finalist among n agents, chosen with
                  hindsight on the comparison split itself                (pass@n)

Expectations are over which n of the K agents are drawn (without replacement), and have a closed
form: the agent of rank r is the best of a random n-subset with probability C(K-r, n-1) / C(K, n).

The budget n_B is the swarm's cost divided by the mean cost of one independent agent, exactly as
in the paper (cost = completion tokens).  Each rung is tested in order with a one-sided paired test
at 0.025, by a paired block bootstrap over the units of the comparison split in which the oracle
re-picks its winner in every resample.  The oracle is chosen on the same data it is scored on, so
level 3 is a deliberately hard bar: the swarm has to beat even the luckiest pick.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from . import stats_core as sc
from .contract import data_fingerprint
from .evaluator import check_token, run_eval, snapshot_candidate
from .ledger import Ledger
from .paths import RunPaths
from .util import SwarmError, now_iso, write_json_atomic

LEVEL_Z = 1.959963984540054  # one-sided 0.025, as in the paper


def best_of_n_weights(K: int, n: int) -> np.ndarray:
    """w[r] = P(the item of rank r (0 = best) is the best of a random n-subset of K items)."""
    n = max(1, min(int(n), K))
    total = math.comb(K, n)
    return np.array([math.comb(K - 1 - r, n - 1) / total if K - 1 - r >= n - 1 else 0.0 for r in range(K)])


def _interp(curve: list[float], n: float) -> float:
    """Value of a reference curve (index 0 = n of 1) at a possibly fractional budget."""
    K = len(curve)
    n = max(1.0, min(float(n), float(K)))
    lo = int(math.floor(n))
    hi = min(K, lo + 1)
    frac = n - lo
    return curve[lo - 1] * (1.0 - frac) + curve[hi - 1] * frac


def references(metrics: np.ndarray, selection_scores: np.ndarray) -> dict[str, list[float]]:
    """single / selected / oracle reference curves for n = 1..K from per-agent scores."""
    K = len(metrics)
    by_sel = np.argsort(-selection_scores, kind="mergesort")
    by_true = np.argsort(-metrics, kind="mergesort")
    out = {"single": [], "selected": [], "oracle": []}
    for n in range(1, K + 1):
        w = best_of_n_weights(K, n)
        out["single"].append(float(metrics.mean()))
        out["selected"].append(float(w @ metrics[by_sel]))
        out["oracle"].append(float(w @ metrics[by_true]))
    return out


def grade(champion: np.ndarray, pool: np.ndarray, selection_scores: np.ndarray, metric, n_budget: float,
          B: int = 2000, block: int | None = None, seed: int = 20261128) -> dict:
    """Place a swarm result on the ladder.

    champion          per-unit scores of the swarm's champion on the comparison split  [T]
    pool              per-unit scores of each independent agent's finalist             [K, T]
    selection_scores  each finalist's score on the selection split                      [K]
    metric            callable mapping a per-unit series to the headline score
    n_budget          the swarm's cost in independent-agent equivalents
    """
    champion = np.asarray(champion, float)
    pool = np.asarray(pool, float)
    K, T = pool.shape
    if champion.shape[0] != T:
        raise SwarmError("champion and pool were scored on different units")
    capped = n_budget > K
    n_eff = max(1.0, min(float(n_budget), float(K)))

    def contrasts(c: np.ndarray, P: np.ndarray) -> np.ndarray:
        m = np.array([metric(P[k]) for k in range(K)])
        ref = references(m, selection_scores)
        mc = metric(c)
        return np.array([mc - _interp(ref["single"], n_eff), mc - _interp(ref["selected"], n_eff), mc - _interp(ref["oracle"], n_eff)])

    obs = contrasts(champion, pool)
    rng = np.random.default_rng(seed)
    blk = sc.auto_block(T) if block is None else int(block)
    draws = np.empty((B, 3))
    for b in range(B):
        idx = sc.block_indices(T, blk, rng)
        draws[b] = contrasts(champion[idx], pool[:, idx])
    se = draws.std(axis=0, ddof=1)
    z = np.array([sc._safe_ratio(float(o), float(s)) for o, s in zip(obs, se)])

    m_full = np.array([metric(pool[k]) for k in range(K)])
    ref_full = references(m_full, selection_scores)
    mc = float(metric(champion))
    level = 0
    for zi in z:  # rungs are tested in order
        if zi >= LEVEL_Z:
            level += 1
        else:
            break
    names = ("single", "selected", "oracle")
    rungs = []
    for i, name in enumerate(names):
        rungs.append({
            "level": i + 1, "reference": name, "reference_value": _interp(ref_full[name], n_eff),
            "margin": float(obs[i]), "se": float(se[i]), "z": float(z[i]), "p_one_sided": sc.norm_sf(float(z[i])),
            "confirmed": bool(z[i] >= LEVEL_Z),
        })
    # how many independent agents the swarm's result is "worth"
    worth = next((n for n in range(1, K + 1) if ref_full["oracle"][n - 1] >= mc), None)
    return {
        "champion_score": mc, "n_budget": float(n_budget), "pool_size": K, "graded_at_n": n_eff, "capped_at_pool_size": bool(capped),
        "level": level, "rungs": rungs, "curves": ref_full, "pool_scores": [float(x) for x in m_full],
        "independent_agents_needed_to_match_with_hindsight": worth,
        "bootstrap": {"B": B, "block": blk, "seed": seed}, "test": "one-sided paired block bootstrap at 0.025, rungs tested in order",
    }


def grade_exact(champion_score: float, pool_scores: list[float], n_budget: float) -> dict:
    """The ladder for an exact (noise-free) score: comparisons are certain, only the pool is random."""
    m = np.asarray(pool_scores, float)
    K = len(m)
    n_eff = int(max(1, min(round(n_budget), K)))
    ref = references(m, m)  # with an exact checker the best by selection IS the best
    sorted_desc = np.sort(m)[::-1]
    w = best_of_n_weights(K, n_eff)
    p_match = float(sum(w[r] for r in range(K) if sorted_desc[r] >= champion_score))
    single_share = float((m >= champion_score).mean())
    level = 0
    if champion_score > ref["single"][n_eff - 1]:
        level = 1
        if champion_score > ref["oracle"][n_eff - 1]:
            level = 2
            if p_match <= 0.025:
                level = 3
    return {
        "champion_score": float(champion_score), "n_budget": float(n_budget), "pool_size": K, "graded_at_n": n_eff,
        "capped_at_pool_size": bool(n_budget > K), "level": level, "curves": ref, "pool_scores": [float(x) for x in m],
        "share_of_single_agents_matching": single_share,
        "probability_best_of_n_matches": p_match,
        "test": ("exact scores: level 1 = above the mean independent agent; level 2 = above the expected best of n; "
                 "level 3 = fewer than 2.5% of n-subsets of independent agents match or beat it"),
    }


# ----------------------------------------------------------------------- run-level


def independent_runs(root: str | RunPaths) -> list[RunPaths]:
    """The run directories of an independent arm: ``root`` itself, or every run directly below it."""
    base = root.root if isinstance(root, RunPaths) else RunPaths(root).root
    if (base / "run.json").exists():
        return [RunPaths(base)]
    return [RunPaths(p) for p in sorted(base.iterdir()) if p.is_dir() and (p / "run.json").exists()] if base.is_dir() else []


def _finalists(paths: RunPaths) -> list[dict]:
    """One finalist per independent seat of a run: its best valid selection-split result (None if it has none)."""
    from .blackboard import Blackboard
    from .credit import is_seat

    contract = paths.load_contract()
    ledger = Ledger(paths)
    bb = Blackboard(paths)
    msgs = bb.all(refresh=True)
    status = bb.status_map(msgs)
    sel = contract["splits"].get("selection") or contract["splits"].get("dev")
    best: dict[str, dict] = {}
    seats: set[str] = set()
    for e in ledger.evals():
        if e.get("purpose") == "explore" and is_seat(e.get("seat", "")):
            seats.add(e["seat"])
    for m in msgs:
        ev = m.get("evidence") or {}
        seat = m.get("author", "")
        if is_seat(seat):
            seats.add(seat)
        if m.get("kind") != "result" or ev.get("split") != sel or not ev.get("valid", True) or not ev.get("health_ok", True):
            continue
        if status[m["id"]] in ("refuted", "superseded"):
            continue
        score = (ledger.private(ev.get("eval_id", "")) or {}).get("score")
        if score is None:
            continue
        if seat not in best or score > best[seat]["selection_score"]:
            best[seat] = {"seat": seat, "cand_id": ev["cand_id"], "selection_score": float(score), "message_id": m["id"]}
    out = list(best.values())
    for seat in sorted(seats - set(best)):
        out.append({"seat": seat, "cand_id": None, "selection_score": None, "message_id": None})
    if not out:  # a run in which the agent did nothing at all still cost a seat
        out.append({"seat": paths.root.name, "cand_id": None, "selection_score": None, "message_id": None})
    for row in out:
        row["run"] = paths.root.as_posix()
    return out


def run_ladder(swarm: RunPaths, independent_root: str, token: str, swarm_cost: float | None = None,
               independent_cost: float | None = None, B: int = 2000) -> dict:
    """Grade a finished swarm run against an independent arm (one run directory per independent agent).

    Every candidate is scored inside the SWARM run, on the split that no decision of either arm
    depended on (the vault, or the exact checker's split), so one ledger holds the whole comparison.
    """
    from .evaluator import candidate_entry

    contract = swarm.load_contract()
    if not check_token(swarm.load_manifest(), token):
        raise SwarmError("the ladder is a host command and needs the host capability of the swarm run")
    ledger = Ledger(swarm)
    champ = ledger.champion() or {}
    if not champ.get("cand_id"):
        raise SwarmError("the swarm run has no champion")
    base_id = champ.get("baseline_cand_id")
    regime = contract["regime"]
    if regime == "judgment":
        raise SwarmError("the ladder needs a scored problem")
    if champ["cand_id"] == base_id:
        # Nothing to place on a ladder: the swarm's result IS the baseline.  The vault stays sealed.
        out = {"ts": now_iso(), "problem": contract.get("name"), "regime": regime, "swarm_run": swarm.root.as_posix(),
               "independent_root": str(independent_root), "swarm_champion": base_id, "swarm_champion_is_baseline": True,
               "level": 0, "rungs": [], "independent_agents": len(independent_runs(independent_root)),
               "reading": "Level 0 by construction: the swarm released nothing, so its result is the baseline. Any independent "
                          "agent that found an improvement did better; the vault was not opened to measure by how much."}
        write_json_atomic(swarm.reports / "ladder.json", out)
        return out
    if regime == "statistical" and not ledger.vault_opens():
        raise SwarmError("certify the swarm run first: the ladder scores candidates on the vault, and the champion's own "
                         "single look at the vault must come before anything else touches it")

    runs = independent_runs(independent_root)
    if len(runs) < 2:
        raise SwarmError("the independent arm needs at least two agents (run directories) to form a pool", found=len(runs),
                         looked_in=str(independent_root))
    same = {"public": data_fingerprint(contract["data"].get("public_dir")), "sealed": data_fingerprint(contract["data"].get("sealed_dir"))}
    finalists: list[dict] = []
    reads = 0
    for run in runs:
        c = run.load_contract()
        if c.get("name") != contract.get("name") or c["evaluator"].get("sha256") != contract["evaluator"].get("sha256"):
            raise SwarmError("an independent run does not share the swarm's problem and evaluator", run=run.root.as_posix())
        for key in ("public", "sealed"):
            if (data_fingerprint(c["data"].get(f"{key}_dir")) or {}).get("sha256") != (same[key] or {}).get("sha256"):
                raise SwarmError(f"an independent run does not see the same {key} data", run=run.root.as_posix())
        finalists.extend(_finalists(run))
        from .util import load_records

        reads += len(load_records(run.reads, "R"))
    no_finalist = sum(1 for f in finalists if f["cand_id"] is None)

    split = contract["splits"].get("vault") if regime == "statistical" else (contract["splits"].get("selection") or contract["splits"].get("dev"))
    sel_split = contract["splits"].get("selection") or split
    max_bytes = int(contract["candidate"].get("max_bytes", 2_000_000))

    def score(cand_id: str) -> tuple[dict, dict | None, dict]:
        view = run_eval(swarm, cand_id, split, "host", purpose="ladder", token=token, stage="ladder")
        return view, (ledger.series(view["id"]) if view.get("valid") else None), (ledger.private(view["id"]) or {})

    c_view, c_series, c_priv = score(champ["cand_id"])
    if not c_view.get("valid"):
        raise SwarmError("the swarm's champion is invalid on the comparison split", error=c_view.get("error"))
    b_view, b_series, b_priv = score(base_id)
    base_sel = next(((ledger.private(e["id"]) or {}).get("score") for e in ledger.find(base_id, sel_split)), None)

    rows, pool_series, pool_sel, pool_scores = [], [], [], []
    for f in finalists:
        view, series, priv, cid = b_view, b_series, b_priv, base_id  # an agent that produced nothing leaves you with the baseline
        if f["cand_id"]:
            local, _ = snapshot_candidate(swarm, candidate_entry(RunPaths(f["run"]), f["cand_id"]), max_bytes)
            v, s, p = score(local)
            if v.get("valid") and (regime != "statistical" or s):
                view, series, priv, cid = v, s, p, local
        sel_score = f["selection_score"] if (f["selection_score"] is not None and cid != base_id) else (
            base_sel if base_sel is not None else float("-inf"))
        rows.append({"seat": f["seat"], "run": Path(f["run"]).name, "cand_id": cid, "fell_back_to_baseline": cid == base_id})
        pool_sel.append(float(sel_score))
        pool_scores.append(priv.get("score"))
        if series:
            pool_series.append(series)

    K = len(rows)
    c1 = (independent_cost / K) if (independent_cost and K) else None
    if swarm_cost and c1:
        n_budget, budget_basis = swarm_cost / c1, "measured cost (swarm cost / mean cost of one independent agent)"
    else:
        n_budget, budget_basis = float(K), "ASSUMED equal: no costs were supplied, so the pool size is used as the budget"

    ppy = float(contract["objective"].get("periods_per_year", 1.0) or 1.0)
    agg = contract["objective"].get("aggregate", "mean")
    if regime == "statistical":
        ids = [str(u) for u in c_series["unit_ids"]]
        maps = [dict(zip(map(str, s["unit_ids"]), s["unit_scores"])) for s in pool_series]
        keep = [u for u in ids if all(u in m for m in maps)]
        if len(keep) < 0.99 * len(ids):
            raise SwarmError("champion and independent finalists were not scored on the same units")
        pos = {u: i for i, u in enumerate(ids)}
        champ_arr = np.asarray(c_series["unit_scores"], float)[[pos[u] for u in keep]]
        pool_arr = np.array([[m[u] for u in keep] for m in maps], float)
        result = grade(champ_arr, pool_arr, np.asarray(pool_sel, float), lambda x: sc.aggregate(x, agg, ppy), n_budget,
                       B=B, block=contract["gate"].get("block"))
    else:
        result = grade_exact(float(c_priv.get("score")), [float(s) for s in pool_scores], n_budget)

    out: dict[str, Any] = {
        "ts": now_iso(), "problem": contract.get("name"), "regime": regime, "comparison_split": split,
        "swarm_run": swarm.root.as_posix(), "independent_root": str(independent_root),
        "swarm_champion": champ["cand_id"], "swarm_champion_is_baseline": champ["cand_id"] == base_id,
        "budget": {"n_budget": n_budget, "basis": budget_basis, "swarm_cost": swarm_cost,
                   "independent_cost": independent_cost, "cost_of_one_independent_agent": c1},
        "independent_agents": K, "independent_agents_without_a_finalist": no_finalist,
        "independent_blackboard_reads": reads,
        "isolation": ("each independent agent worked in its own run directory; "
                      + ("no blackboard reads were logged" if reads == 0 else f"{reads} blackboard read(s) were logged, which an independent agent should not make")
                      + ". Reads of other agents' files outside the kit's commands cannot be detected."),
        "pool": rows,
    }
    out.update(result)
    out["reading"] = _reading(out)
    write_json_atomic(swarm.reports / "ladder.json", out)
    return out


def _reading(r: dict) -> str:
    level = r.get("level", 0)
    n = r.get("graded_at_n")
    text = {
        0: f"Level 0: at a budget of about {n:.1f} independent agents the swarm did not confirm a gain over a single independent agent. "
           "On this problem the same compute spent on one agent, or on independent attempts, did as well.",
        1: f"Level 1: the swarm beat a single independent agent, but not the finalist that {n:.1f} independent agents would have "
           "picked on validation. Running independent attempts and keeping the best would have done as well for the same cost.",
        2: f"Level 2: the swarm beat what {n:.1f} independent agents deliver when you keep their best on validation, but it did not "
           "confirm a gain over the best of them chosen with hindsight. The gain may come from better selection rather than from exchange.",
        3: f"Level 3: the swarm beat even the best of {n:.1f} independent agents chosen with hindsight. No way of selecting among "
           "these independent attempts reaches this. The comparison does not say which part of the swarm produced the gain "
           "(the division of approaches, exchange between seats, or the verification pressure).",
    }[level]
    idle, pool = int(r.get("independent_agents_without_a_finalist") or 0), int(r.get("independent_agents") or 0)
    if pool and idle >= pool:
        text += (" NOT INFORMATIVE: none of the independent agents produced a finalist, so every one was counted as the "
                 "baseline and the level only says that the swarm beat the baseline.")
    elif idle:
        text += f" {idle} of the {pool} independent agents produced no finalist and were counted as the baseline, which makes the pool easier to beat."
    if r.get("capped_at_pool_size"):
        nb, pool = float(r.get("n_budget") or 0.0), r.get("pool_size")
        text += (f" The swarm cost about {nb:.0f} independent agents but only {pool} were run, so it was graded against {pool}: "
                 "a more lenient test than its budget calls for. "
                 + ("Failing even that is conclusive." if level == 0 else
                    f"Passing it is provisional: run about {nb:.0f} independent agents for the comparison its cost warrants."))
    if "ASSUMED" in str((r.get("budget") or {}).get("basis", "")):
        text += " Budgets were assumed equal, not measured."
    text += " This is one swarm run against one pool: it grades this result, not swarms in general."
    return text


def init_many(contract_path: str, root: str, count: int, kit_root: str | None = None) -> dict:
    """Create ``count`` separate runs from one contract: one private run directory per independent agent.

    These runs have no seat keys: each holds exactly one agent, so there is nobody to be mistaken for.
    """
    from .run import init_run

    if int(count) < 1:
        raise SwarmError("init-many needs --count of at least 1")
    base = RunPaths(root).root
    if base.exists() and not base.is_dir():
        raise SwarmError(f"{base} exists and is not a directory")
    base.mkdir(parents=True, exist_ok=True)
    made, existing = [], []
    for i in range(1, int(count) + 1):
        d = base / f"agent-{i:02d}"
        if (d / "run.json").exists():
            existing.append(d.as_posix())
            continue
        init_run(contract_path, d.as_posix(), kit_root=kit_root, label=f"independent arm {i}")
        made.append(d.as_posix())
    return {"root": base.as_posix(), "created": made, "already_existed": existing, "runs": sorted(made + existing)}


def cli(args, _paths, _load_json_arg):
    from .auth import authorize_host

    paths = _paths(args)
    token = authorize_host(paths, "ladder", token=getattr(args, "token", None), key=getattr(args, "key", None))
    return run_ladder(paths, args.independent, token, args.swarm_cost, args.independent_cost)
