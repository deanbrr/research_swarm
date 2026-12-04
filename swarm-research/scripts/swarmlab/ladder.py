"""The equal-budget ladder: was the swarm worth more than the same compute spent independently?

"Recursive Collective Intelligence" (He et al., arXiv:2611.32606) grades a group against
independent agents that were given the same budget, on three rungs:

    level 1   the group beats ONE independent agent
    level 2   the group beats the answer a simple rule commits to from n independent agents
    level 3   the group beats pass@n: the best ANY selection among n independent answers can do

and proves that no rule which picks one of the independent answers can exceed pass@n.  A group
above level 3 therefore produced something through what its members exchanged, not through having
had more attempts (for single answers to a question; see "What a level does not say" below).
Most multi-agent systems that "beat a single agent" stop at level 1.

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

What a level does not say.  The step from level 3 to "exchange did it" holds for single answers to
a question.  Where work can be carried on it does not: Cai et al., "Fork-and-Flush"
(arXiv:2610.07447), had agents that never communicate restart from the best state so far, and
in mean score over four or five runs that beat the best of the same compute spent on independent
attempts on each of thirteen tasks (no test is reported, and three of the gaps are tiny).  A swarm
above level 3 may owe it to building on its own incumbent from one round to the next.

Whether there was anything to gain.  The same study observes that separate runs of one agent end
far apart, and that this spread is what selection and restarts feed on; its hypothesis, tested on
one family of problems with small models, is that the spread is largest at the edge of what the
model can do.  ``pool_spread`` asks the matching question of the pool: can the contract's own
paired test, the one that decides releases, tell any two of the independent agents apart on the
comparison split?  When it cannot, selection among such agents has nothing to work with, and a
level 0 is weak evidence about swarms.  ``pool_check`` asks it of an independent arm alone, on
data no agent of the pool has seen, before any swarm is run.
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
SPREAD_P = 0.05              # two agents of a pool are told apart at this level, after correction for the number of pairs
LEVEL_P = 0.5                # above this, the most distinct pair is no more distinct than equally good agents usually show
MIN_SPREAD_UNITS = 8         # fewer scored units than this and the agents are not compared


def _same_candidate(a: np.ndarray, b: np.ndarray) -> bool:
    """Two candidates that score the same on every unit, to rounding (the gate's own measure of 'no difference')."""
    return a.shape == b.shape and float(np.max(np.abs(a - b))) <= sc.NOISE_REL * max(sc._rms(a), sc._rms(b))


def _tail(st: dict) -> float:
    """The one-sided p-value of a paired statistic, usable far in the tail.

    A resampling p-value cannot fall below 1 / (B + 1), and multiplied by the number of pairs that floor alone can
    keep every pair from being told apart.  ``stats_core.bootstrap_paired`` reports the larger of the resampled share
    and a Student-t tail; at the floor, where the share says nothing more, the t tail is used.
    """
    p = float(st["p_one_sided"])
    B, z, df = st.get("B"), st.get("z"), st.get("df")
    if "bootstrap" in str(st.get("method", "")) and B and df and z is not None and p <= (1.0 + 1e-9) / (float(B) + 1.0):
        return min(p, float(sc.t_sf(float(z), float(df))))
    return p


def pool_spread(contract: dict, series: list[dict]) -> dict:
    """Can the contract's own paired test tell the agents of a pool apart on the split they were scored on?

    series   one per agent: ``unit_ids``, ``unit_scores`` (and ``unit_clusters`` where the gate needs them),
             all on the same units

    Agents whose candidates score the same on every unit, to rounding, put forward the same thing and count once.
    Every pair of the distinct candidates is put through ``gate.paired_statistic``, the test that decides
    releases.  That yardstick is used on purpose: a difference between attempts that the gate could not see is
    not something that selecting among them can get released.  Each p-value is made two-sided and multiplied by
    the number of pairs, and the smallest of those corrected p-values decides between three verdicts:

        apart     at most ``SPREAD_P``, for a pair whose gain exceeds ``gate.min_effect``.  Agents that are
                  equally good are called apart about as often as that level says, however many pairs there
                  are, PROVIDED the contract's test holds its level on the data.  Measured: 0.04 to 0.06 under
                  the default ``ewc`` with lag-1 autocorrelation up to 0.6, under ``iid`` on independent units
                  and under the bootstrap; where the test itself runs above its level the correction makes it
                  worse (up to 0.52 under ``hac``, 0.78 under ``iid`` on dependent units).
        level     above ``LEVEL_P``: the most distinct pair is no more distinct than the most distinct pair of
                  equally good agents is in at least half of all pools.  It does not show that the agents are
                  equal: with P pairs, a gap under about ``z_needed`` standard errors is not told apart.
        unclear   in between, or some pair could not be tested.  A convention, like ``LEVEL_P`` itself.

    Two definitions were tried first and dropped.  A resampling test of the spread itself called equally good
    agents different 6% to 18% of the time at a nominal 5% when units depend on each other.  Calling a pool
    unclear whenever some pair would pass the gate as a single comparison made 70% of pools of eight equally good
    agents unclear, and more as the pool grew.
    """
    from .gate import paired_statistic

    K = len(series)
    if K < 2:
        return {"measured": False, "why": "fewer than two agents with a finalist to compare"}
    units = min(len(s.get("unit_scores") or []) for s in series)
    if units < MIN_SPREAD_UNITS:
        return {"measured": False, "agents": K, "why": f"fewer than {MIN_SPREAD_UNITS} scored units"}
    arrs = [np.asarray(s["unit_scores"], float) for s in series]
    if not all(np.all(np.isfinite(a)) for a in arrs):
        return {"measured": False, "agents": K, "why": "an agent's per-unit scores on this split are not all finite numbers"}
    ppy = float(contract["objective"].get("periods_per_year", 1.0) or 1.0)
    agg = contract["objective"].get("aggregate", "mean")
    m = np.array([sc.aggregate(a, agg, ppy) for a in arrs], float)
    if not np.all(np.isfinite(m)):
        return {"measured": False, "agents": K, "why": "an agent's score on this split is not a finite number"}
    min_effect = float(contract["gate"].get("min_effect", 0.0) or 0.0)
    # where the contract asks the ranks to agree before it releases, a pair carried by a few units is not told apart either
    ranks_at = sc.norm_sf(float(contract["gate"].get("z", 1.645))) if contract["gate"].get("require_wilcoxon") else None
    distinct: list[int] = []   # one agent per distinct candidate, best score first
    for k in (int(i) for i in np.argsort(-m, kind="mergesort")):
        if not any(_same_candidate(arrs[k], arrs[j]) for j in distinct):
            distinct.append(k)
    D = len(distinct)
    pairs = D * (D - 1) // 2
    told, too_small, untested, smallest, widest, why_not = 0, 0, 0, 1.0, None, ""
    try:
        for a in range(D):
            for b in range(a + 1, D):
                hi, lo = series[distinct[a]], series[distinct[b]]
                st = paired_statistic(contract, hi, lo)
                if float(st.get("delta") or 0.0) < 0.0:   # the gate's aggregate can rank a pair the other way round
                    st = paired_statistic(contract, lo, hi)
                se = float(st.get("se", float("inf")))
                if not math.isfinite(se) or st.get("statistic") == "none":
                    untested += 1   # the gate's test declined (a slice too short for its persistence, too few clusters)
                    why_not = why_not or str(st.get("note") or st.get("method") or "no test was run")
                    continue
                p = min(1.0, 2.0 * _tail(st) * pairs)
                if ranks_at is not None and st.get("wilcoxon_p") is not None and float(st["wilcoxon_p"]) > ranks_at:
                    p = max(p, min(1.0, 2.0 * float(st["wilcoxon_p"]) * pairs))
                if float(st["delta"]) > min_effect:
                    told += int(p <= SPREAD_P)
                    smallest = min(smallest, p)
                else:
                    too_small += int(p <= SPREAD_P)   # a real difference, smaller than anything the contract releases
                if a == 0 and b == D - 1:   # the best against the worst
                    widest = {"gain": float(st["delta"]), "se": se, "p": p}
    except (SwarmError, ValueError) as exc:
        # the comparison of the agents with each other is an addition to the ladder: it must not be what stops a grading
        return {"measured": False, "agents": K, "why": f"the contract's paired test could not be run on a pair of agents ({exc})"}
    if pairs and untested == pairs:
        return {"measured": False, "agents": K, "distinct_candidates": D,
                "why": f"the contract's paired test declined every pair of agents ({why_not})"}
    verdict = "apart" if told else ("unclear" if (untested or smallest <= LEVEL_P) else "level")
    return {
        "measured": True, "agents": K, "distinct_candidates": D, "units": units, "best": float(m.max()), "worst": float(m.min()),
        "sd": float(np.std(m, ddof=1)), "range": float(m.max() - m.min()),
        "pairs": pairs, "pairs_told_apart": told, "pairs_untested": untested, "pairs_apart_by_less_than_min_effect": too_small,
        "smallest_p": float(smallest), "z_needed": (float(sc.norm_ppf(1.0 - SPREAD_P / (2.0 * pairs))) if pairs else None),
        "widest_gap": widest, "verdict": verdict, "agents_differ": verdict == "apart",
        "test": (f"the contract's paired test (gate.se = {contract['gate'].get('se')}) on every pair of distinct candidates, each "
                 f"p-value made two-sided and multiplied by the number of pairs. Apart: the smallest is at most {SPREAD_P}"
                 + (f", for a gain above gate.min_effect = {min_effect:g}" if min_effect > 0 else "")
                 + (" (and, as gate.require_wilcoxon asks, only where the signed ranks agree)" if ranks_at is not None else "")
                 + f". Level: it is above {LEVEL_P}. Unclear: in between, or a pair could not be tested. This holds its error "
                   "rate only as well as the contract's test holds its level on the data."),
    }


def _on_units(s: dict, keep: list[str]) -> dict:
    """A per-unit series cut down to the units in ``keep``, in that order."""
    pos = {str(u): i for i, u in enumerate(s["unit_ids"])}
    idx = [pos[u] for u in keep]
    out = {"unit_ids": list(keep), "unit_scores": [s["unit_scores"][i] for i in idx]}
    if s.get("unit_clusters"):
        out["unit_clusters"] = [s["unit_clusters"][i] for i in idx]
    return out


def spread_exact(pool_scores: list[float], tolerance: float = 1e-9) -> dict:
    """The same question for an exact (noise-free) score: a difference the exact gate would release is real.

    Two scores differ when they are more than ``tolerance`` apart, which is ``gate.exact_tolerance``: the amount by
    which a challenger has to beat the incumbent at the exact gate.  Distinct scores are counted from the best down.
    """
    m = np.asarray(pool_scores, float)
    K = len(m)
    if K < 2:
        return {"measured": False, "why": "fewer than two agents with a finalist to compare"}
    if not np.all(np.isfinite(m)):
        return {"measured": False, "agents": K, "why": "an agent's score is not a finite number"}
    tol = max(0.0, float(tolerance))
    ordered = np.sort(m)[::-1]
    distinct, last = 1, float(ordered[0])
    for value in ordered[1:]:
        if last - float(value) > tol:
            distinct, last = distinct + 1, float(value)
    best = float(ordered[0])
    with np.errstate(over="ignore", invalid="ignore"):
        sd, spread = float(np.std(m, ddof=1)), float(ordered[0] - ordered[-1])
    return {
        "measured": True, "agents": K, "best": best, "worst": float(ordered[-1]),
        "sd": sd if math.isfinite(sd) else None, "range": spread if math.isfinite(spread) else None,
        "distinct_scores": distinct, "agents_at_best": int(np.sum(best - m <= tol)),
        "verdict": "apart" if distinct > 1 else "level", "agents_differ": bool(distinct > 1),
        "test": f"exact scores: two agents differ when their scores are more than gate.exact_tolerance ({tol:g}) apart",
    }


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
            best[seat] = {"seat": seat, "cand_id": ev["cand_id"], "selection_score": float(score), "message_id": m["id"],
                          "eval_id": ev.get("eval_id")}
    out = list(best.values())
    for seat in sorted(seats - set(best)):
        out.append({"seat": seat, "cand_id": None, "selection_score": None, "message_id": None, "eval_id": None})
    if not out:  # a run in which the agent did nothing at all still cost a seat
        out.append({"seat": paths.root.name, "cand_id": None, "selection_score": None, "message_id": None, "eval_id": None})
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
        # how far apart the attempts ended: only agents with a finalist of their own made an attempt (the baseline that
        # stands in for the others on the rungs is not one), on the same units as the rungs
        own = [s for s, row in zip(pool_series, rows) if not row["fell_back_to_baseline"]]
        result["spread"] = pool_spread(contract, [_on_units(s, keep) for s in own])
    else:
        result = grade_exact(float(c_priv.get("score")), [float(s) for s in pool_scores], n_budget)
        result["spread"] = spread_exact([float(s) for s, row in zip(pool_scores, rows) if not row["fell_back_to_baseline"]],
                                        float(contract["gate"].get("exact_tolerance", 1e-9) or 0.0))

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


def _verdict(sp: dict) -> str:
    return sp.get("verdict") or ("apart" if sp.get("agents_differ") else "level")


def _verdict_words(sp: dict) -> str:
    """What a verdict says of the agents.  Not telling agents apart is no proof that they are equal: the words keep to what was tested."""
    noisy = "pairs" in sp
    return {"apart": "differed from each other by more than noise" if noisy else "reached different scores",
            "unclear": "were neither clearly apart nor clearly level",
            "level": "could not be told apart from each other" if noisy else "all reached the same score"}[_verdict(sp)]


def _spread_words(sp: dict, exact_numbers: bool = True) -> str:
    """What was found, for the parenthesis of a reading.

    ``exact_numbers`` False leaves out every score and gap.  That is what the pool check prints and writes beside the
    pool, where its numbers would be statistics of a confirmation slice that no gate has spent.
    """
    if "pairs" not in sp:   # an exact score: nothing here is an estimate
        k = int(sp.get("distinct_scores") or 0)
        return f"{k} distinct score{'s' if k != 1 else ''} among {sp['agents']} agents, from {sp['worst']:.6g} to {sp['best']:.6g}"
    K, D, pairs = int(sp["agents"]), int(sp["distinct_candidates"]), int(sp["pairs"])
    if pairs == 0:
        return f"all {K} put forward the same candidate"
    told, untested = int(sp["pairs_told_apart"]), int(sp.get("pairs_untested") or 0)
    too_small = int(sp.get("pairs_apart_by_less_than_min_effect") or 0)
    among = f"the {'one pair' if pairs == 1 else f'{pairs} pairs'} " + ("of agents" if D == K else f"among their {D} distinct candidates")
    if told:
        text = f"the contract's paired test tells apart {told} of {among}"
    else:
        text = (f"the contract's paired test tells apart none of {among} "
                + ("at the two-sided level" if pairs == 1 else "once the number of pairs is allowed for"))
        if float(sp.get("smallest_p", 1.0)) <= LEVEL_P:
            text += ", though the most distinct pair stands out more than the most distinct pair of equally good agents usually does"
    if too_small:
        text += f"; {too_small} differ by more than noise, but by less than gate.min_effect, the smallest gain the contract releases"
    if untested:
        text += f"; {untested} could not be tested"
    gap = sp.get("widest_gap") or {}
    if exact_numbers and isinstance(gap.get("se"), (int, float)) and math.isfinite(gap["se"]):
        text += f"; the best and the worst are {gap['gain']:.3g} apart, with a standard error of {gap['se']:.3g}"
    if not told and isinstance(sp.get("z_needed"), (int, float)):
        text += f"; two agents have to be about {sp['z_needed']:.1f} standard errors apart to be told apart here"
    return text


def _reading(r: dict) -> str:
    level = r.get("level", 0)
    n = r.get("graded_at_n")
    text = {
        0: f"Level 0: at a budget of about {n:.1f} independent agents the swarm did not confirm a gain over a single independent agent. "
           "On this problem the same compute spent on one agent, or on independent attempts, did as well.",
        1: f"Level 1: the swarm beat a single independent agent, but not the finalist that {n:.1f} independent agents would have "
           "picked on validation. Running independent attempts and keeping the best would have done as well for the same cost.",
        2: f"Level 2: the swarm beat what {n:.1f} independent agents deliver when you keep their best on validation, but it did not "
           "confirm a gain over the best of them chosen with hindsight. The gain may come from better selection rather than from "
           "anything the seats did together.",
        3: f"Level 3: the swarm beat even the best of {n:.1f} independent agents chosen with hindsight. No way of selecting among "
           "these independent attempts reaches this. The comparison does not say which part of the swarm produced the gain "
           "(the division of approaches, exchange between seats, the verification pressure, or building on its own incumbent "
           "from one round to the next, which needs no exchange).",
    }[level]
    idle, pool = int(r.get("independent_agents_without_a_finalist") or 0), int(r.get("independent_agents") or 0)
    # an agent whose finalist could not be scored on the comparison split stands at the baseline just as an idle one does
    fallen = max(idle, sum(1 for row in (r.get("pool") or []) if row.get("fell_back_to_baseline")))
    if pool and fallen >= pool:
        text += (" NOT INFORMATIVE: none of the independent agents produced a finalist"
                 + ("" if idle >= pool else " that could be scored")
                 + ", so every one was counted as the baseline and the level only says that the swarm beat the baseline.")
    elif fallen:
        text += (f" {fallen} of the {pool} independent agents produced no finalist"
                 + ("" if fallen == idle else " that could be scored")
                 + " and were counted as the baseline, which makes the pool easier to beat.")
    sp = r.get("spread") or {}
    if sp.get("measured") and not (pool and fallen >= pool):
        who = "The independent agents" if not fallen else f"The {pool - fallen} independent agents with a finalist of their own"
        said, found, verdict = f" {who} {_verdict_words(sp)}", _spread_words(sp), _verdict(sp)
        if verdict == "apart":
            text += f"{said} ({found})"
            text += ", so there was something to gain on this problem and the swarm did not gain it." if level == 0 else "."
        elif verdict == "unclear":
            text += f"{said} ({found})."
            if level == 0:
                text += " This split cannot say whether there was anything to gain here, so read this level as weak evidence about swarms."
        elif level == 0:
            also = " either" if "pairs" in sp else ""   # the swarm was not told apart from one agent, and nor were they
            text += (f"{said}{also} ({found}). Selection among attempts that are level has nothing to work with, so read this "
                     "level as weak evidence about swarms.")
        else:
            text += f"{said} ({found})."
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


INDEPENDENT_LABEL = "independent arm"   # init-many's mark on the runs it creates
POOL_DIR = ".pool"                      # where the pool check keeps its own scoring run, out of the agents' directories


def _not_an_independent_run(run: RunPaths) -> str | None:
    """Why a run is not one of an independent arm's own runs; None when it is one."""
    manifest = run.load_manifest()
    if manifest.get("seat_keys"):
        return "it has seat keys"
    if not str(manifest.get("label") or "").startswith(INDEPENDENT_LABEL):
        return "it was not created by init-many"
    if Ledger(run).gates():
        return "a gate has been run in it"
    if any(run.state.glob("round-*.json")):
        return "a round has been closed in it"
    return None


def _held_out_looks(run: RunPaths) -> int:
    """How many times held-out data was evaluated in a run, plus one if it was ever probed."""
    granted = sum(1 for s in Ledger(run).sealed_events() if s.get("event") == "eval_request" and s.get("granted"))
    return granted + int(bool(run.load_manifest().get("acceptance_run")))


def _scoring_run(base: Path, contract_path: str, kit_root: str | None) -> tuple[RunPaths, str]:
    """The run the pool check scores in: one of its own, which can never be certified.

    The finalists are not scored inside an agent's run.  That would leave other agents' candidates in its directory
    and a confirmation slice that looks fresh although it has been looked at, with the evaluations cached for a gate.
    """
    from .auth import read_token
    from .run import init_run

    scoring = RunPaths(base / POOL_DIR / "scoring")
    if not (scoring.root / "run.json").exists():
        init_run(contract_path, scoring.root.as_posix(), kit_root=kit_root, label="pool check: scoring only", seat_keys=False)
    manifest = scoring.load_manifest()
    if not (manifest.get("acceptance_run") and manifest.get("pool_check")):
        manifest["acceptance_run"], manifest["pool_check"] = True, True   # held-out data is scored here outside any gate
        write_json_atomic(scoring.manifest, manifest)
    return scoring, read_token(scoring)


def _without_scores(sp: dict) -> dict:
    """A spread with every score, gap and p-value taken out: what may stand where agents can read it."""
    keep = ("measured", "why", "agents", "distinct_candidates", "units", "pairs", "pairs_told_apart", "pairs_untested",
            "pairs_apart_by_less_than_min_effect", "z_needed", "verdict", "agents_differ", "test")
    return {k: sp[k] for k in keep if k in sp}


def pool_check(member: RunPaths, independent_root: str, token: str) -> dict:
    """Before a swarm is paid for: do independent agents end in different places on this problem?

    Takes an independent arm (one run directory per agent, see ``init_many``) and no swarm run.  Only agents that
    brought a finalist are compared: an agent that produced nothing did not end anywhere.

    Statistical regime.  Every finalist is scored once on the LAST confirmation slice, data the kit has shown to no
    agent of the pool.  Comparing them on the selection split would overstate how far apart they are, because each
    was picked there as the best of its agent's looks.  The scoring happens in a run the check creates for itself
    under ``<pool>/.pool/scoring``, marked as one that can never be certified, so no agent's run is touched and no
    slice is left looking fresh after it has been looked at.  A release gate takes the slices in order, so the last
    is the least likely to be needed by a swarm run on the same problem; a contract with one slice for every gate
    (a single slice, or ``gate.reuse = alpha_spending``) is refused, because that slice is the gate's.  What is
    printed and written beside the pool carries the verdict and counts only.  The scores, gaps and p-values, which
    are statistics of a slice no gate has spent, stay under the scoring run's ``.host``.

    Exact regime.  The agents' own results are compared as they stand; nothing is scored.

    ``member`` is the run whose host capability authorised the call; it has to be one of the pool's own runs, and
    every run under the directory has to be one that ``init_many`` made (no seat keys, no gate, no closed round): a
    run that a swarm works in keeps its slices for its gate.
    """
    from .evaluator import candidate_entry
    from .util import load_records

    runs = independent_runs(independent_root)
    if len(runs) < 2:
        raise SwarmError("the pool needs at least two agents (run directories)", found=len(runs), looked_in=str(independent_root))
    if member.root.resolve() not in {r.root.resolve() for r in runs}:
        raise SwarmError("--run must name one of the pool's own runs: its host capability is what authorises the pool check",
                         run=member.root.as_posix(), looked_in=str(independent_root))
    contract = member.load_contract()
    if not check_token(member.load_manifest(), token):
        raise SwarmError("the pool check is a host command and needs the host capability of the run named by --run")
    for run in runs:
        why = _not_an_independent_run(run)
        if why:
            raise SwarmError("the pool check is for the runs of an independent arm, as init-many makes them (one agent each, no "
                             f"seat keys, never gated). A run under --independent is not one: {why}. A run that a swarm works in "
                             "keeps its confirmation slices for its gate. Nothing was scored", run=run.root.as_posix())
    regime = contract["regime"]
    if regime == "judgment":
        raise SwarmError("the pool check needs a scored problem")
    confirm = list(contract["splits"].get("confirm") or [])
    if regime == "statistical" and (len(confirm) < 2 or contract["gate"].get("reuse") == "alpha_spending"):
        raise SwarmError("the pool check scores the finalists on the last confirmation slice, and this contract has one slice for "
                         "every gate to test on (a single confirmation slice, or gate.reuse = alpha_spending). Looking at it here "
                         "would be looking at the slice the gate needs. Give the contract one slice more than the gates you plan "
                         "and create the pool from that contract. Nothing was scored", confirmation_slices=len(confirm))
    same = {key: data_fingerprint(contract["data"].get(f"{key}_dir")) for key in ("public", "sealed")}
    finalists: list[dict] = []
    reads, looked = 0, 0
    for run in runs:
        c = run.load_contract()
        if c.get("name") != contract.get("name") or c["evaluator"].get("sha256") != contract["evaluator"].get("sha256"):
            raise SwarmError("the runs of the pool do not share one problem and evaluator", run=run.root.as_posix())
        for key in ("public", "sealed"):
            if (data_fingerprint(c["data"].get(f"{key}_dir")) or {}).get("sha256") != (same[key] or {}).get("sha256"):
                raise SwarmError(f"the runs of the pool do not see the same {key} data", run=run.root.as_posix())
        finalists.extend(_finalists(run))
        reads += len(load_records(run.reads, "R"))
        looked += int(_held_out_looks(run) > 0)

    base = RunPaths(independent_root).root
    own = [f for f in finalists if f["cand_id"]]
    rows = [{"seat": f["seat"], "run": Path(f["run"]).name, "cand_id": f["cand_id"], "compared": False} for f in finalists]
    row_of = {id(f): row for f, row in zip(finalists, rows)}
    details = None
    if regime == "statistical":
        split = confirm[-1]
        seen = ("a confirmation slice that the kit has shown to no agent of the pool" if not looked else
                "a confirmation slice")
        if len(own) < 2:
            spread: dict[str, Any] = {"measured": False, "why": "fewer than two agents brought a finalist, so nothing was scored"}
        else:
            contract_path = str(contract.get("_contract_path") or "")
            if not contract_path or not Path(contract_path).exists():
                raise SwarmError("the contract the pool was created from is no longer where it was, so the run that scores the "
                                 "finalists cannot be created", contract=contract_path or None)
            scoring, scoring_token = _scoring_run(base, contract_path, member.load_manifest().get("kit_root"))
            ledger = Ledger(scoring)
            max_bytes = int(contract["candidate"].get("max_bytes", 2_000_000))
            scored: list[tuple[dict, dict]] = []
            for f in own:
                local, _ = snapshot_candidate(scoring, candidate_entry(RunPaths(f["run"]), f["cand_id"]), max_bytes)
                view = run_eval(scoring, local, split, "host", purpose="ladder", token=scoring_token, stage="pool")
                s = ledger.series(view["id"]) if (view.get("valid") and (view.get("health") or {}).get("ok", True)) else None
                if (s or {}).get("unit_scores"):
                    scored.append((f, s))
            # a finalist scored on other units than the rest cannot be compared with them: the contract's own rule decides
            share = float(contract["gate"].get("min_shared_units", 1.0) or 1.0)
            ref = max((tuple(map(str, s["unit_ids"])) for _, s in scored), key=len, default=())
            usable = [(f, s) for f, s in scored
                      if len(set(map(str, s["unit_ids"])) & set(ref)) >= share * max(len(s["unit_ids"]), len(ref))]
            keep = [u for u in ref if all(u in set(map(str, s["unit_ids"])) for _, s in usable)]
            for f, _ in usable:
                row_of[id(f)]["compared"] = True
            spread = (pool_spread(contract, [_on_units(s, keep) for _, s in usable]) if len(usable) >= 2 else
                      {"measured": False, "why": "fewer than two finalists could be scored on the slice"})
            details = scoring.host / "pool_spread.json"
            write_json_atomic(details, {"ts": now_iso(), "split": split, "agents": [r for r in rows if r["compared"]], "spread": spread})
    else:
        split, seen = (contract["splits"].get("selection") or contract["splits"].get("dev")), "the split the exact checker scores"
        for f in own:
            row_of[id(f)]["compared"] = f["selection_score"] is not None
        scores = [float(f["selection_score"]) for f in own if f["selection_score"] is not None]
        spread = (spread_exact(scores, float(contract["gate"].get("exact_tolerance", 1e-9) or 0.0)) if len(scores) >= 2 else
                  {"measured": False, "why": "fewer than two agents brought a finalist"})

    shown = spread if regime != "statistical" else _without_scores(spread)
    out: dict[str, Any] = {
        "ts": now_iso(), "problem": contract.get("name"), "regime": regime, "split": split, "split_is": seen,
        "independent_root": base.as_posix(), "independent_agents": len(rows),
        "independent_agents_without_a_finalist": len(rows) - len(own),
        "agents_compared": sum(1 for r in rows if r["compared"]),
        "runs_with_held_out_looks_before": looked, "independent_blackboard_reads": reads, "pool": rows, "spread": shown,
        "verdict": shown.get("verdict") if shown.get("measured") else None,
        "agents_differ": shown.get("agents_differ") if shown.get("measured") else None,
        "details_for_the_host": details.as_posix() if details else None,
    }
    out["reading"] = _pool_reading(out)
    write_json_atomic(base / "pool.json", out)
    out["saved_to"] = (base / "pool.json").as_posix()
    return out


def _pool_reading(r: dict) -> str:
    sp = r.get("spread") or {}
    K, compared, split = int(r["independent_agents"]), int(r.get("agents_compared") or 0), r.get("split")
    if not sp.get("measured"):
        brought = K - int(r.get("independent_agents_without_a_finalist") or 0)
        if brought < 2:
            return (f"NOT INFORMATIVE: {brought} of the {K} independent agents brought a finalist, and it takes two to compare. "
                    "Nothing was scored, and nothing is said about this problem.")
        if compared < 2:
            return (f"NOT INFORMATIVE: only {compared} of the {brought} finalists could be scored on {split}, and it takes two "
                    "to compare. Nothing is said about this problem.")
        return f"Not measured: {sp.get('why', 'the agents could not be compared')}."
    who = f"the {K} independent agents" if compared == K else f"the {compared} of {K} independent agents that brought a finalist"
    said = f"On {split}, {r.get('split_is')}, {who} {_verdict_words(sp)} ({_spread_words(sp, exact_numbers='pairs' not in sp)})."
    if _verdict(sp) == "apart":
        text = f"{said} Separate attempts disagree on this problem: selection among them has something to work with, and a larger run may."
    elif _verdict(sp) == "unclear":
        text = (f"{said} This slice cannot say whether separate attempts disagree on this problem. A longer slice could; more "
                "agents alone would not. Treat the question as open.")
    else:
        text = (f"{said} Selection among attempts like these has nothing to work with, and a ladder on this problem would have "
                "little to separate.")
    looked = int(r.get("runs_with_held_out_looks_before") or 0)
    if looked:
        text += (f" NOTE: held-out data had been evaluated in {looked} of the pool's runs before this check, so that the slice was "
                 "new to every agent is not something the record supports.")
    return text + (" This compares agents that were all given one brief with each other. It is not a result, and it says nothing "
                   "about what a swarm would find.")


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
        init_run(contract_path, d.as_posix(), kit_root=kit_root, label=f"{INDEPENDENT_LABEL} {i}")
        made.append(d.as_posix())
    # anything else that is a run in that directory would be taken for an agent by the ladder, and stops the pool check
    others = sorted(p.name for p in base.iterdir()
                    if p.is_dir() and (p / "run.json").exists() and _not_an_independent_run(RunPaths(p)))
    return {"root": base.as_posix(), "created": made, "already_existed": existing, "runs": sorted(made + existing),
            "not_independent_runs": others}


def cli(args, _paths, _load_json_arg):
    from .auth import authorize_host

    paths = _paths(args)
    pool_only = bool(getattr(args, "pool_only", False))
    token = authorize_host(paths, "ladder", token=getattr(args, "token", None), key=getattr(args, "key", None),
                           **({"pool_only": True, "independent": str(args.independent)} if pool_only else {}))
    if pool_only:
        return pool_check(paths, args.independent, token)
    return run_ladder(paths, args.independent, token, args.swarm_cost, args.independent_cost)
