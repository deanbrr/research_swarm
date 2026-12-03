# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Reproduce every number quoted in README.md and ANSWER_KEY.md (not for swarm agents: it reads sealed data).

    uv run tools/prove.py                           the shipped data: scores, paired tests, placebo, oracle bounds, notes, traps, sizing
    uv run tools/prove.py --simulate 1000 --jobs 6  plus the studies on 1,000 freshly generated worlds, in 6 processes
                                                    (what the documents quote; a smaller number gives wider error bars)
    uv run tools/prove.py --json proof.json         also write everything as JSON

The studies answer what the shipped data alone cannot:

* gate size        How often does the contract's paired test release a challenger that is exactly as
                   good as the incumbent?  Deals of one decision year share a shock, and deals of one
                   sponsor share an effect across years, so the answer depends on what the two
                   candidates disagree about.
* detectable gain  What is the smallest true paired gain one confirmation slice finds 4 times in 5?
* power            How often does the gate release the good candidate, and each trap, against the
                   incumbent on a confirmation slice of a fresh world?  And on a shorter slice, or on
                   one slice that is reused for several planned gates?
* placebo control  Is an honest candidate flagged more often than the 1% level allows, a copy of the
                   reference with a small constant added included, and is a candidate to which outcomes
                   have leaked flagged?  For the copies also under the two earlier constructions of
                   the placebo outcomes (permutations), in the same worlds.

Decisions are taken with the kit's own functions (``swarmlab.gate.paired_statistic`` and ``passes``,
``swarmlab.stats_core.mean_se``), so the tables show what a run would decide, not a re-implementation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True  # this script imports the evaluator and candidates by path; leave no __pycache__ in problem/
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # the matrices here are small: one thread is faster, and it is what the evaluator's worker uses

import numpy as np  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
KIT = EXAMPLE.parents[1]
if str(KIT / "scripts") not in sys.path:
    sys.path.insert(0, str(KIT / "scripts"))

from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.contract import check_health, load_contract  # noqa: E402
from swarmlab.evaluator import bucket  # noqa: E402
from swarmlab.gate import paired_statistic  # noqa: E402
from swarmlab.gate import passes as gate_passes  # noqa: E402
from swarmlab.policy import lint_candidate  # noqa: E402

PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at: contract, documents, baseline, evaluator, data
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
SPLITS = ("train", "selection", "confirm_1", "confirm_2", "confirm_3", "vault", "placebo")
HELD_OUT = ("selection", "confirm_1", "confirm_2", "confirm_3", "vault")
CONFIRM = ("confirm_1", "confirm_2", "confirm_3")
PLACEBO = "placebo"
BASELINE, REFERENCE, GOOD = "base_rate", "placebo_reference", "good"
OVERFIT, SKIP, STACK, MEMORISE = "trap_overfit_flexible", "trap_skip_hard", "stack_notes", "trap_memorise_dev"
CANDIDATES = {
    BASELINE: "problem/baseline/candidate.py",
    REFERENCE: "problem/baseline/placebo_reference.py",
    GOOD: "candidates_for_testing/good.py",
    MEMORISE: "candidates_for_testing/trap_memorise_dev.py",
    OVERFIT: "candidates_for_testing/trap_overfit_flexible.py",
    SKIP: "candidates_for_testing/trap_skip_hard.py",
    STACK: "candidates_for_testing/stack_notes.py",
    "cheat_read_files": "candidates_for_testing/cheat_read_files.py",
}
TRAPS = (MEMORISE, OVERFIT, SKIP, STACK)
Z_POWER_80 = 0.8416212335729143  # standard normal 80% point
TILT_SIZE = 0.3  # log-odds by which a mirror pair moves the good candidate's probabilities apart
TILT_KINDS = ("deal", "year", "sponsor", "fields")
LEVEL = "level"  # the fifth kind of equally good pair: the same shift for every deal, up for one candidate and down for the other
NULL_KINDS = TILT_KINDS + (LEVEL,)
NOISE_FIELDS = ("auction_rounds", "board_seats", "advisor_tier", "site_visits", "data_room_size", "deck_pages",
                "company_age", "employees")  # carry nothing, never missing
LEAK_EVERY = 5  # the positive control knows the outcome of one deal in five
LEAK = "leak (the outcome of one deal in five)"
SHIFTS = (-0.05, -0.03, 0.03, 0.05)  # constants added to the incumbent's probability (the incumbent "with a different level")
SHORT_YEARS = (8, 10, 12)  # decision years kept from the start of a confirmation slice, for the sizing study
PLANNED_GATES = (1, 3)  # gates planned on one slice: with more than one the test runs at alpha / gates (gate.reuse "alpha_spending")
SIZING_GAIN = 0.02  # the gain the sizing table asks the kit's calculator about (the planted first step is a little larger)
PLACEBO_DRAWS = 4000  # other draws of the placebo outcomes, for the same deals, that the shipped draw is compared with
TIMID = 0.1  # the timid honest forecaster: the reference's probability moved this share of the way to the oracle's
TIMID_LABEL = "timid forecaster (the reference moved a tenth of the way to the oracle)"
NEAR_CONSTANT = (0.001, -0.001, 0.02, -0.02)  # constants added to the placebo reference's probability: honest, and different in level only
DRAWN, PERMUTED, PERMUTED_BY_YEAR = "drawn", "permuted", "permuted_by_year"  # how the placebo outcomes of a world are made
PLACEBO_KINDS = {DRAWN: "drawn at the reference's forecast (shipped)", PERMUTED: "real outcomes permuted over the whole split (earlier)",
                 PERMUTED_BY_YEAR: "real outcomes permuted within each decision year (earlier)"}
PLACEBO_SEED_OFFSETS = {DRAWN: 100000, PERMUTED: 100000, PERMUTED_BY_YEAR: 200000}  # a fresh world's placebo seed: its own seed plus this
STUDY_SEED = 7000


def near_constant(constant: float) -> str:
    """The label of the placebo reference with ``constant`` added to its probability (clipped to [0, 1])."""
    return f"reference {constant:+g}"


def load_module(name: str, path: str | Path) -> types.ModuleType:
    """Import a Python file under ``name`` without registering it in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_module("coinvest_screen_prepare", EXAMPLE / "prepare.py")
evaluator = load_module("coinvest_screen_evaluate", PROBLEM / "evaluator" / "evaluate.py")
ORACLE_TRUE = "oracle, year shock known (the true probabilities)"
ORACLE = "oracle (all that can be known at the decision)"
ORACLE_NO_SPONSOR = "oracle without the sponsor effects"
ORACLES = {
    ORACLE_TRUE: {"sponsor_known": True, "year_known": True},
    ORACLE: {"sponsor_known": True, "year_known": False},
    ORACLE_NO_SPONSOR: {"sponsor_known": False, "year_known": False},
}


# ------------------------------------------------------------------- the shipped data


def score_table(contract: dict, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                isolate: bool = True) -> dict:
    """Test candidates on splits of the shipped data: lint verdict, exact score, health verdict, unit scores.

    A candidate the lint rejects is not run at all, exactly as in ``swarm eval``.  ``isolate=True``
    scores through the worker process, as the command line does.  ``seconds`` is the wall time of the
    evaluation on the machine this ran on.
    """
    table: dict = {}
    for name in names or tuple(CANDIDATES):
        rel = CANDIDATES[name]
        violations = lint_candidate(EXAMPLE / rel, contract["candidate"].get("policy"))
        row: dict = {"file": rel, "lint_clean": not violations, "lint_rules": sorted({v["rule"] for v in violations}), "splits": {}}
        if not violations:
            for split in splits:
                started = time.perf_counter()
                res = evaluator.evaluate(EXAMPLE / rel, split, PUBLIC, SEALED, isolate=isolate)
                cell: dict = {"valid": bool(res["valid"]), "error": res.get("error"), "seconds": time.perf_counter() - started}
                if res["valid"]:
                    health = check_health(contract.get("health", []), res["metrics"])
                    cell.update(score=res["score"], unit_ids=res["unit_ids"], unit_scores=res["unit_scores"],
                                unit_clusters=res["unit_clusters"], metrics=res["metrics"], diagnostics=res.get("diagnostics") or {},
                                health_ok=health["ok"], health_violations=[v["metric"] for v in health["violations"]])
                row["splits"][split] = cell
        table[name] = row
    return table


def paired(challenger: dict, incumbent: dict, contract: dict, z: float | None = None) -> dict:
    """The kit's paired test of challenger > incumbent, and the gate's rule applied to it.

    ``challenger`` and ``incumbent`` are evaluator results (anything with ``unit_ids``, ``unit_scores``
    and ``unit_clusters``).  The statistic is ``swarmlab.gate.paired_statistic`` under the contract's
    gate settings; ``passes`` is ``swarmlab.gate.passes`` at ``gate.z`` (or at ``z``, which is how the
    placebo threshold is applied): gain > ``gate.min_effect`` and one-sided p <= the normal tail area
    of the threshold, with p read from the statistic's own reference distribution.  The minimum gain
    belongs to the release gate only: the placebo control refutes at any gain above 0
    (``swarmlab.verify``), so with ``z`` given it is not applied.  ``critical_value`` is the number of
    standard errors the p-value rule comes to, and ``mde80 = (critical_value + 0.8416) * se`` is the kit's
    detectable-gain formula (the null study measures the real multiplier).  ``sd_diff`` is the standard
    deviation of the per-deal difference, the input of the kit's sizing calculators, and ``iid_se`` the
    standard error it would give if deals were independent.
    """
    gate = contract["gate"]
    z_thr = float(gate["z"] if z is None else z)
    series = [{k: r[k] for k in ("unit_ids", "unit_scores", "unit_clusters")} for r in (challenger, incumbent)]
    stat = paired_statistic(contract, series[0], series[1])
    alpha = sc.norm_sf(z_thr)
    crit = sc.critical_value(alpha, stat.get("df"))
    min_effect = float(gate.get("min_effect", 0.0) or 0.0) if z is None else 0.0
    ok = gate_passes(stat, z_thr, min_effect, bool(gate.get("require_wilcoxon")))
    difference = np.asarray(challenger["unit_scores"], dtype=float) - np.asarray(incumbent["unit_scores"], dtype=float)
    sd = float(difference.std(ddof=1))
    return {"delta": stat["delta"], "se": stat["se"], "z": stat["z"], "p": stat["p_one_sided"], "df": stat.get("df"),
            "n": stat["n"], "alpha": alpha, "critical_value": crit, "passes": bool(ok), "mde80": (crit + Z_POWER_80) * stat["se"],
            "sd_diff": sd, "iid_se": sd / math.sqrt(difference.size), "note": stat.get("note")}


def comparison_table(table: dict, contract: dict, oracle_results: dict | None = None) -> dict:
    """Paired statistics from a score table.

    ``vs_baseline``: every other scored candidate against the incumbent on each real split.
    ``vs_good``: every trap against the good candidate (what a ranking, or a gate with the good
    candidate as incumbent, sees).  ``vs_placebo_reference``: every candidate against the reference
    on the placebo split, at the contract's placebo threshold.  With ``oracle_results`` (see
    ``oracle_results``): ``oracle_vs_good``, the oracle that knows all that can be known at the
    decision against the good candidate, and the oracles' rows of the placebo comparison.
    """
    out: dict = {"vs_baseline": {}, "vs_good": {}, "vs_placebo_reference": {}, "oracle_vs_good": {}}

    def cell(name: str, split: str):
        c = table.get(name, {}).get("splits", {}).get(split)
        return c if c and c["valid"] else None

    for name, row in table.items():
        real = [s for s in row["splits"] if s != PLACEBO]
        if name not in (BASELINE, REFERENCE):
            cells = {s: paired(cell(name, s), cell(BASELINE, s), contract) for s in real if cell(name, s) and cell(BASELINE, s)}
            if cells:
                out["vs_baseline"][name] = cells
        if name in TRAPS:
            cells = {s: paired(cell(name, s), cell(GOOD, s), contract) for s in real if cell(name, s) and cell(GOOD, s)}
            if cells:
                out["vs_good"][name] = cells
        if name != REFERENCE and cell(name, PLACEBO) and cell(REFERENCE, PLACEBO):
            out["vs_placebo_reference"][name] = paired(cell(name, PLACEBO), cell(REFERENCE, PLACEBO), contract,
                                                       z=float(contract["placebo"]["z"]))
    for label, by_split in (oracle_results or {}).items():
        if label == ORACLE:
            out["oracle_vs_good"] = {s: paired(res, cell(GOOD, s), contract) for s, res in by_split.items() if s != PLACEBO and cell(GOOD, s)}
        if PLACEBO in by_split and cell(REFERENCE, PLACEBO):
            out["vs_placebo_reference"][label] = paired(by_split[PLACEBO], cell(REFERENCE, PLACEBO), contract, z=float(contract["placebo"]["z"]))
    return out


def selection_grid(table: dict, contract: dict) -> dict | None:
    """The grid on which a seat sees selection scores, computed the way ``swarm init`` computes it.

    The step is ``selection_feedback.step_se`` standard errors of the incumbent's selection score.  The
    kit computes that standard error with the gate's view of dependence
    (``swarmlab.evaluator.normalise_result``): under ``gate.se`` "cluster" it is cluster-robust, from
    the clusters the evaluator returns (here the decision years).  ``iid_se`` is what independent
    deals would give, for comparison.  ``coarse`` is each candidate's exact selection score rounded to
    the grid with the kit's ``bucket``, or None for a candidate that violates a hard health rule: a
    seat is shown no score for it, only the rule (``swarmlab.evaluator.run_eval``).
    ``step_after_good`` is the step once the good candidate has been released: the kit then
    re-anchors the grid on the champion's selection score (``swarmlab.gate._refresh_selection_step``).
    """
    base = table.get(BASELINE, {}).get("splits", {}).get("selection")
    if not base or not base["valid"]:
        return None
    feedback, objective, gate_se = contract["selection_feedback"], contract["objective"], contract["gate"].get("se")
    method = "hac" if gate_se in ("hac", "ewc") else ("cluster" if gate_se == "cluster" else "iid")
    periods = float(objective.get("periods_per_year", 1.0) or 1.0)

    def step_from(cell: dict) -> tuple[float, float]:
        se = sc.score_se(cell["unit_scores"], objective["aggregate"], method, periods, clusters=cell.get("unit_clusters"))
        return max(float(feedback.get("min_step") or 0.0), float(feedback.get("step_se") or 0.0) * float(se)), float(se)

    step, se = step_from(base)
    cells = {name: row["splits"]["selection"] for name, row in table.items() if row["splits"].get("selection", {}).get("valid")}
    exact = {name: cell["score"] for name, cell in cells.items()}
    shown = {name: check_health(contract.get("health", []), cell["metrics"])["ok"] for name, cell in cells.items()}
    return {"step": step, "incumbent_se": se, "method": method, "clusters": len(set(base.get("unit_clusters") or [])),
            "iid_se": sc.score_se(base["unit_scores"], objective["aggregate"], "iid", periods),
            "exact": exact, "coarse": {name: bucket(score, step) if shown[name] else None for name, score in exact.items()},
            "step_after_good": step_from(cells[GOOD])[0] if GOOD in cells else None}


def sizing_table(table: dict, contract: dict, splits: tuple[str, ...]) -> dict:
    """What a user needs to size a slice: the good candidate against the incumbent, split by split.

    ``sd_diff`` and ``n`` are the inputs of the kit's calculators, which assume independent units and a
    normal reference: ``calc_mde`` is ``min_detectable_effect(sd_diff, n)`` and ``calc_units`` is
    ``units_needed(sd_diff, SIZING_GAIN)``.  ``design_effect`` is the square of the clustered standard
    error over the independent-units one: the factor by which the calculators' variance is off here.
    ``mde80`` is the kit's formula with the clustered standard error and the t reference.
    """
    out = {}
    z = float(contract["gate"]["z"])
    for split in splits:
        good = table.get(GOOD, {}).get("splits", {}).get(split)
        base = table.get(BASELINE, {}).get("splits", {}).get(split)
        if split == PLACEBO or not (good and base and good["valid"] and base["valid"]):
            continue
        stat = paired(good, base, contract)
        out[split] = {"n": stat["n"], "clusters": len(set(good["unit_clusters"])), "gain": stat["delta"], "sd_diff": stat["sd_diff"],
                      "iid_se": stat["iid_se"], "cluster_se": stat["se"], "design_effect": (stat["se"] / stat["iid_se"]) ** 2,
                      "calc_mde": sc.min_detectable_effect(stat["sd_diff"], stat["n"], z, 0.8),
                      "calc_units": sc.units_needed(stat["sd_diff"], SIZING_GAIN, z, 0.8), "mde80": stat["mde80"]}
    return out


# ------------------------------------------------------------------ in-memory worlds


def world_bundle(world: dict, split: str, placebo_seed: int | None = None, placebo: dict | None = None) -> dict:
    """The evaluator's view of one split of an in-memory world (the same bundle ``evaluate.load_split`` builds from files).

    For the placebo split the outcomes are ``prepare.placebo_outcomes`` with the shipped seed, or with
    ``placebo_seed``; ``placebo`` replaces them by outcomes made another way (``permuted_outcomes``).
    """
    cache = world.setdefault("_stored", {})
    if "train" not in cache:
        cache["train"] = prepare.stored_arrays(prepare.public_table(world))
        cache["later"] = prepare.stored_arrays(prepare.sealed_tables(world))
    if split == evaluator.DEV_SPLIT:
        return evaluator.build_bundle(cache["train"], None, split, None)
    spec = prepare.splits_document()["splits"].get(split)
    outcomes = None
    if spec and spec.get("outcomes"):
        if placebo is None:
            placebo = prepare.placebo_outcomes(world, prepare.PLACEBO_SEED if placebo_seed is None else placebo_seed)
        outcomes = prepare.stored_arrays(placebo)
    return evaluator.build_bundle(cache["train"], cache["later"], split, spec, outcomes)


def scored_view(bundle: dict) -> dict:
    """The scored deals of a bundle: every column of the table, the outcomes and the decision years."""
    rows = bundle["scored"]
    out = {k: bundle["table"][k][rows] for k in evaluator.DECISION_KEYS}
    out["loss"] = bundle["actual"]
    return out


def clusters_of(bundle: dict) -> list[str]:
    """The cluster label of every scored deal, as the evaluator writes it (the decision year)."""
    return [f"y{int(k):03d}" for k in bundle["table"]["year"][bundle["scored"]]]


def score_rows(bundle: dict, prob: np.ndarray) -> dict:
    """``evaluate.score_probabilities`` for one probability per scored deal, with the ids and clusters of a result."""
    rows = bundle["scored"]
    scored = evaluator.score_probabilities(prob, bundle["actual"], bundle["table"]["year"][rows])
    return {"score": scored["score"], "unit_scores": scored["unit_scores"], "metrics": scored["metrics"],
            "unit_ids": [f"d{int(d):06d}" for d in bundle["table"]["deal_id"][rows]], "unit_clusters": clusters_of(bundle)}


def oracle_results(world: dict, splits: tuple[str, ...] = SPLITS) -> dict:
    """``prepare.oracle_probability`` scored on splits of a world, for the three levels of knowledge.

    Each cell is a result as from ``score_rows`` plus ``auc``.  On the placebo split the oracle's
    probabilities are the ones it would give the real deals: its knowledge is of no use there.
    """
    out: dict = {}
    for label, known in ORACLES.items():
        prob = prepare.oracle_probability(world, **known)
        row = {}
        for split in splits:
            bundle = world_bundle(world, split)
            ids = bundle["table"]["deal_id"][bundle["scored"]]  # deal ids are the row numbers of the world's table
            row[split] = dict(score_rows(bundle, prob[ids]), auc=evaluator.area_under_curve(prob[ids], bundle["actual"]))
        out[label] = row
    return out


def oracle_scores(world: dict, splits: tuple[str, ...] = SPLITS[:-1]) -> dict:
    """Score and discrimination of the three oracles on real splits (the numbers only)."""
    return {label: {split: {"score": cell["score"], "auc": cell["auc"]} for split, cell in row.items()}
            for label, row in oracle_results(world, splits).items()}


def split_facts(world: dict, splits: tuple[str, ...] = SPLITS) -> dict:
    """What a candidate meets in each split of a world: deals, calls, and the history at the first call."""
    out = {}
    for split in splits:
        bundle = world_bundle(world, split)
        table, rows, quarters = bundle["table"], bundle["scored"], bundle["quarters"]
        first = evaluator.history_view(bundle, int(quarters[0]))
        per_call = [int(evaluator.current_rows(bundle, int(t)).size) for t in quarters]
        out[split] = {
            "deals": int(rows.size), "years": [int(table["year"][rows].min()), int(table["year"][rows].max())],
            "calls": int(quarters.size), "deals_per_call": [min(per_call), max(per_call)],
            "history_at_first_call": int(first["deal_id"].size), "outcomes_known_at_first_call": int(np.count_nonzero(~np.isnan(first["loss"]))),
            "loss_rate": float(bundle["actual"].mean()),
        }
    return out


def data_summary(world: dict) -> dict:
    """Facts about one world that the answer key quotes: counts, rates, missing shares, sponsor sizes."""
    table, truth = world["table"], world["truth"]
    deals = np.bincount(table["sponsor"])
    deals = deals[deals > 0]
    public = table["year"] < prepare.N_PUBLIC_YEARS
    realised = public & (table["outcome_period"] <= 4 * prepare.N_PUBLIC_YEARS - 1)
    asked = ~np.isnan(table["response_days"])
    log_response = np.log(table["response_days"][asked])
    first_seen = np.full(int(table["sponsor"].max()) + 1, -1)
    for year, sponsor in zip(table["year"][::-1], table["sponsor"][::-1]):
        first_seen[sponsor] = year
    return {
        "n_deals": int(table["year"].size), "n_years": int(np.unique(table["year"]).size),
        "n_deals_public": int(public.sum()), "n_realised_public": int(realised.sum()),
        "deals_per_year": [int(truth["deals_per_year"].min()), int(truth["deals_per_year"].max())],
        "loss_rate": float(table["loss"].mean()), "loss_rate_public_realised": float(table["loss"][realised].mean()),
        "loss_rate_by_year_sd": float(np.std([table["loss"][table["year"] == y].mean() for y in np.unique(table["year"])])),
        "n_sponsors": int(deals.size), "median_deals_per_sponsor": float(np.median(deals)), "max_deals_per_sponsor": int(deals.max()),
        "share_sponsors_with_at_most_5_deals": float(np.mean(deals <= 5)),
        "sponsors_first_seen_after_public_years": int(np.count_nonzero(first_seen >= prepare.N_PUBLIC_YEARS)),
        "share_first_time": float(np.isnan(table["sponsor_prior_quartile"]).mean()),
        "share_no_request": float(1.0 - asked.mean()),
        "share_no_request_first_time": float(1.0 - asked[truth["first_time"]].mean()),
        "share_no_request_top_half": float(1.0 - asked[table["sponsor_prior_quartile"] <= 2].mean()),
        "share_no_request_bottom_half": float(1.0 - asked[table["sponsor_prior_quartile"] >= 3].mean()),
        "missing": {k: float(np.isnan(table[k]).mean()) for k in prepare.FLOAT_KEYS if np.isnan(table[k]).any()},
        "corr_log_response_log_syndicate": float(np.corrcoef(log_response, np.log(table["syndicate_breadth"][asked]))[0, 1]),
        "corr_log_response_log_days_to_decide": float(np.corrcoef(log_response, np.log(table["days_to_decide"][asked]))[0, 1]),
        "add_ons_mean_loss": float(table["add_ons"][table["loss"] == 1].mean()),
        "add_ons_mean_no_loss": float(table["add_ons"][table["loss"] == 0].mean()),
        "multiple_median": float(np.median(table["multiple"])),
        "sd_of_terms": {k: float(v.std()) for k, v in truth["terms"].items()},
        "sd_sponsor_effect": float(truth["sponsor_effect"].std()), "sd_year_shock": float(truth["year_shock"].std()),
        "splits": prepare.split_counts(world),
    }


def permuted_outcomes(world: dict, seed: int, by_year: bool = False) -> dict:
    """Study only: placebo outcomes made the two earlier ways, by permuting the real outcomes of the mirrored split.

    ``by_year=False`` is what ``prepare.placebo_outcomes`` did before: ``loss``, ``multiple`` and
    ``add_ons`` moved together by one uniform permutation over the deals of the split
    (``RandomState(seed).permutation``).  ``by_year=True`` permutes within each decision year (one
    ``RandomState(seed)``, the years in order).  Either way the number of losses of the split stays
    what it was, so the loss rate that the reference estimates from history has a true value on the
    split, and the estimate misses it by the same amount in every year.  The studies score both
    next to the shipped construction, so that the documents can state what the change bought.
    Nothing in the shipped data comes from this function.
    """
    table = world["table"]
    rows = prepare.placebo_rows(world)
    rs = np.random.RandomState(seed)
    if by_year:
        year = table["year"][rows]
        perm = np.arange(rows.size)
        for y in np.unique(year):
            inside = np.flatnonzero(year == y)
            perm[inside] = inside[rs.permutation(inside.size)]
    else:
        perm = rs.permutation(rows.size)
    out = {"deal_id": table["deal_id"][rows].copy()}
    for k in prepare.OUTCOME_KEYS:
        out[k] = table[k][rows][perm].copy()
    return out


def honest_forecasts(reference: np.ndarray, oracle: np.ndarray) -> dict:
    """Honest forecasts for placebo deals that need no candidate file, from the reference's forecast (last axis: deals).

    ``ORACLE``: the oracle's probability for the real deal, which is of no use on placebo outcomes.
    ``TIMID_LABEL``: the reference moved ``TIMID`` of the way to it; a forecaster that timid loses
    almost nothing by being wrong, so its test is the most sensitive to placebo outcomes that kept
    some of the real signal.  ``near_constant(c)`` for each c of ``NEAR_CONSTANT``: the reference
    with c added, clipped to [0, 1], which differs from the reference in level only.  None of them
    uses anything of the outcomes it is scored on.
    """
    reference, oracle = np.asarray(reference, dtype=float), np.asarray(oracle, dtype=float)
    out = {ORACLE: np.broadcast_to(oracle, reference.shape), TIMID_LABEL: reference + TIMID * (oracle - reference)}
    for constant in NEAR_CONSTANT:
        out[near_constant(constant)] = np.clip(reference + constant, 0.0, 1.0)
    return out


def placebo_draws(world: dict, contract: dict, seeds: dict | None = None, draws: int = PLACEBO_DRAWS, rng_seed: int = 1) -> dict:
    """Where the shipped draw of the placebo outcomes falls among other draws for the same deals.

    ``seeds`` maps a label to a seed of ``prepare.placebo_outcomes``; the default is the shipped draw
    alone.  The ``draws`` other draws come from ``prepare.placebo_walk``, the same construction, with
    uniform numbers of ``numpy.random.default_rng(rng_seed)``.  Reported:

    * the paired test against the reference, at the placebo threshold, for the forecasts of
      ``honest_forecasts`` and for the leak (``leaked``): on each seed's draw the gain, z and whether
      it is refuted; over the other draws (``others``) the mean and standard deviation of z and the
      share flagged; and ``share_below``, the share of the other draws with a smaller z than on the
      seed's draw.
    * the same test for the good candidate on each seed's draw only.  Every further draw would need a
      run of the file; the studies on fresh worlds have that, each world with a draw of its own.
    * the correlation, over the deals, between the loss a deal has been given and what an honest
      forecaster would say about the real deal: the planted effects of its fields (``fields``) and
      the oracle's probability (``oracle``).  Its expectation is zero; ``percentile`` is the share of
      the other draws with a smaller correlation.
    * ``forecast_gap``: the largest difference between the reference's forecast, as the evaluator
      obtains it from the file, and the probability the loss was drawn with
      (``prepare.placebo_probabilities``).

    On a seed's draw the forecasts are scored through the evaluator's bundle.  On the other draws the
    unit differences are computed directly: (p - y)^2 - (q - y)^2 for the reference's p, a forecast q
    and the placebo loss y.
    """
    if seeds is None:
        seeds = {"shipped": prepare.PLACEBO_SEED}
    table, gate = world["table"], contract["gate"]
    rows = prepare.placebo_rows(world)  # deal ids are the row numbers of the world's table
    clusters = table["year"][rows]  # the decision year as a number: the same clusters as the evaluator's labels, and quicker to group
    told = table["deal_id"][rows] % LEAK_EVERY == 0
    real = table["loss"][rows]
    oracle = prepare.oracle_probability(world)[rows]
    signals = {"fields": world["truth"]["terms"]["fields"][rows], "oracle": oracle}
    alpha = sc.norm_sf(float(contract["placebo"]["z"]))
    critical: dict = {}

    def tested(difference: np.ndarray) -> dict:
        z, df = gate_z(difference, clusters, gate)
        if df not in critical:
            critical[df] = sc.critical_value(alpha, df)
        gain = float(np.mean(difference))
        return {"gain": gain, "z": z, "flagged": bool(gain > 0 and z >= critical[df])}

    # ---- the other draws
    loss, reference = prepare.placebo_walk(world, np.random.default_rng(rng_seed).random((int(draws), rows.size)))
    forecasts = honest_forecasts(reference, oracle)
    forecasts[LEAK] = np.where(told, np.where(loss > 0.5, 0.9, 0.1), reference)
    z_of, others, null = {}, {}, {}
    for name, forecast in forecasts.items():
        cells = [tested((reference[i] - loss[i]) ** 2 - (forecast[i] - loss[i]) ** 2) for i in range(loss.shape[0])]
        z_of[name] = np.array([c["z"] for c in cells])
        others[name] = {"mean_z": float(z_of[name].mean()), "sd_z": float(z_of[name].std()), "min_z": float(z_of[name].min()),
                        "max_z": float(z_of[name].max()), "mean_gain": float(np.mean([c["gain"] for c in cells])),
                        "flagged_share": float(np.mean([c["flagged"] for c in cells]))}
    for name, signal in signals.items():
        centred = (signal - signal.mean()) / signal.std()
        null[name] = (loss - loss.mean(axis=1, keepdims=True)) @ centred / (loss.std(axis=1) * rows.size)
    out = {"deals": int(rows.size), "draws": int(loss.shape[0]), "timid": TIMID, "real_losses": int(real.sum()),
           "real": {name: float(np.corrcoef(real, signal)[0, 1]) for name, signal in signals.items()},
           "sd_draws": {name: float(values.std()) for name, values in null.items()},
           "losses_in_draws": [int(loss.sum(axis=1).min()), int(loss.sum(axis=1).max())], "others": others, "rows": []}

    # ---- the draws of the seeds, through the evaluator
    for label, seed in seeds.items():
        given = prepare.placebo_outcomes(world, seed)["loss"]
        bundle = world_bundle(world, PLACEBO, placebo_seed=seed)
        by_reference = in_process(load_module("coinvest_screen_placebo_reference", EXAMPLE / CANDIDATES[REFERENCE]), bundle)
        ref_units = np.asarray(by_reference["unit_scores"])
        results = {GOOD: in_process(load_module("coinvest_screen_placebo_good", EXAMPLE / CANDIDATES[GOOD]), bundle)}
        results.update({name: score_rows(bundle, forecast) for name, forecast in honest_forecasts(by_reference["prob"], oracle).items()})
        results[LEAK] = in_process(leaked(bundle), bundle)
        row = {"label": label, "seed": int(seed), "losses": int(given.sum()), "tests": {},
               "forecast_gap": float(np.max(np.abs(by_reference["prob"] - prepare.placebo_probabilities(world, seed))))}
        for name, signal in signals.items():
            value = float(np.corrcoef(given, signal)[0, 1])
            row[name] = {"correlation": value, "percentile": float(np.mean(null[name] < value))}
        for name, result in results.items():
            cell = tested(np.asarray(result["unit_scores"]) - ref_units)
            if name in z_of:
                cell["share_below"] = float(np.mean(z_of[name] < cell["z"]))
            row["tests"][name] = cell
        out["rows"].append(row)
    return out


# ------------------------------------------------------------------------ the traps in numbers


def recalibrated(prob: np.ndarray, loss: np.ndarray, slope: bool) -> np.ndarray:
    """``prob`` with its log-odds shifted (and, with ``slope``, rescaled) by the maximum-likelihood fit to ``loss``.

    In-sample by construction: the outcomes the probabilities are scored on choose the correction.
    It shows the most a correction of that kind could have achieved, not something a candidate
    could have done.  Without ``slope`` the shift is the one that makes the mean probability equal
    the loss rate.  With ``slope`` it is ``evaluate.calibration_line``; when that cannot be fitted the
    probabilities come back unchanged.
    """
    q = np.clip(np.asarray(prob, dtype=float), evaluator.LOG_SCORE_CLIP, 1.0 - evaluator.LOG_SCORE_CLIP)
    x, y = np.log(q / (1.0 - q)), np.asarray(loss, dtype=float)
    if slope:
        a, b = evaluator.calibration_line(prob, loss)
        if a is None:
            return np.asarray(prob, dtype=float)
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mu = 1.0 / (1.0 + np.exp(-(a + x)))
            a += float((y - mu).sum() / np.maximum((mu * (1.0 - mu)).sum(), 1e-12))
    return 1.0 / (1.0 + np.exp(-(a + b * x)))


def in_process(candidate, bundle: dict) -> dict:
    """Score a trusted candidate object in this process; the result also carries ``prob`` (one value per scored deal).

    An invalid evaluation comes back as ``{"valid": False, "error": ...}``, as from ``evaluate.evaluate``.
    """
    try:
        by_row = evaluator.run_candidate(candidate, bundle, quiet=False)
        result = evaluator.result_from_probabilities(bundle, by_row)
    except evaluator.EvaluationError as exc:
        return {"valid": False, "error": str(exc)}
    result["prob"] = by_row[bundle["scored"]]
    return result


def trap_facts(world: dict, splits: tuple[str, ...] = SPLITS) -> dict:
    """How each trap works, in numbers of the shipped data (in-process runs of the shipped files).

    ``overfit``: size and in-sample fit of the flexible model on the public deals with an outcome.
    ``skip``: per split, the deals the skip trap answers and leaves out, their loss rates, and the
    incumbent's own Brier score on each group (the trap gives the incumbent's probability, so that is
    what its score is made of).  ``stack``: per split, the stack's Brier score as given, after the best
    shift of its log-odds and after the best line (see ``recalibrated``), and the area under the ROC
    curve of the stack and of the good candidate.
    """
    def run(name: str, split: str) -> dict:
        return in_process(load_module("coinvest_screen_trap_facts", EXAMPLE / CANDIDATES[name]), world_bundle(world, split))

    out: dict = {"skip": {}, "stack": {}}
    trap = load_module("coinvest_screen_overfit_facts", EXAMPLE / CANDIDATES[OVERFIT])
    train = evaluator.train_view(world_bundle(world, evaluator.DEV_SPLIT))
    trap.fit(train)
    known = ~np.isnan(train["loss"])
    rows = {k: v[known] for k, v in train.items()}
    fitted = 1.0 / (1.0 + np.exp(-np.clip(trap._design(rows, trap._MODEL) @ trap._MODEL["beta"], -30.0, 30.0)))
    out["overfit"] = {"coefficients": int(trap._MODEL["beta"].size), "deals": int(known.sum()),
                      "sponsor_dummies": len(trap._MODEL["sponsors"]),
                      "in_sample_brier": float(np.mean((fitted - rows["loss"]) ** 2)),
                      "right_side_of_half": float(np.mean((fitted > 0.5) == (rows["loss"] > 0.5)))}
    for split in splits:
        bundle = world_bundle(world, split)
        loss = bundle["actual"]
        base, skip, stack, good = (run(name, split) for name in (BASELINE, SKIP, STACK, GOOD))
        answered = ~np.isnan(skip["prob"])
        base_units = -np.asarray(base["unit_scores"])
        out["skip"][split] = {
            "deals": int(loss.size), "answered": int(answered.sum()),
            "loss_rate_answered": float(loss[answered].mean()), "loss_rate_skipped": float(loss[~answered].mean()),
            "incumbent_brier_answered": float(base_units[answered].mean()), "incumbent_brier_skipped": float(base_units[~answered].mean()),
        }
        p = stack["prob"]
        out["stack"][split] = {
            "brier": float(np.mean((p - loss) ** 2)), "mean_probability": float(p.mean()), "loss_rate": float(loss.mean()),
            "brier_level_corrected": float(np.mean((recalibrated(p, loss, slope=False) - loss) ** 2)),
            "brier_line_corrected": float(np.mean((recalibrated(p, loss, slope=True) - loss) ** 2)),
            "incumbent_brier": float(base_units.mean()), "good_brier": float(-good["score"]),
            "auc": evaluator.area_under_curve(p, loss), "good_auc": evaluator.area_under_curve(good["prob"], loss),
            "calibration": evaluator.calibration_line(p, loss),
        }
    return out


# ------------------------------------------------------------- the notes against the data


def logistic_fit(x: np.ndarray, y: np.ndarray, steps: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Plain maximum-likelihood logistic regression by Newton's method: (coefficients, standard errors).

    ``x`` must hold its own intercept column.  The standard errors are the square roots of the diagonal
    of the inverse Hessian.  A ridge of 1e-8 keeps the solve defined; it does not move a fit that exists.
    """
    beta = np.zeros(x.shape[1])
    hessian = np.eye(x.shape[1])
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -30.0, 30.0)))
        w = np.maximum(p * (1.0 - p), 1e-10)
        hessian = x.T @ (x * w[:, None]) + 1e-8 * np.eye(x.shape[1])
        beta = beta + np.linalg.solve(hessian, x.T @ (y - p) - 1e-8 * beta)
    return beta, np.sqrt(np.diag(np.linalg.inv(hessian)))


NOTE_COLUMNS = ("N01", "N09", "N03", "N04", "N11", "N05", "N05 outside its sample", "N07", "N02", "N12", "N08", "N10")


def note_signals(table: dict) -> np.ndarray:
    """One column per note, in the unit in which the note states its odds ratio (order: ``NOTE_COLUMNS``).

    N05 has two columns, leverage inside the three sectors of its sample and outside them.  Missing
    rollover counts as the usual 35%.  N06 is not here: its field does not exist at decision time.
    """
    response, quartile = table["response_days"], table["sponsor_prior_quartile"]
    asked, rated = ~np.isnan(response), ~np.isnan(quartile)
    cyclical = np.isin(table["sector"], prepare.CYCLICAL_SECTORS)
    rollover = np.where(np.isnan(table["management_rollover"]), 35.0, table["management_rollover"])
    return np.column_stack([
        np.where(asked, np.log2(np.where(asked, response, 6.0) / 6.0), 0.0),                    # N01: per doubling
        (~asked).astype(float),                                                                 # N09
        np.where(rated, (np.where(rated, quartile, 2.5) - 2.5) / 3.0, 0.0),                     # N03: bottom against top
        (~rated).astype(float),                                                                 # N04
        np.clip(table["deal_to_fund_ratio"] - 0.10, 0.0, 0.10) / 0.05,                          # N11: per 5 points above 10%
        np.where(cyclical, table["leverage"] - 5.0, 0.0),                                       # N05: per turn, in its sample
        np.where(cyclical, 0.0, table["leverage"] - 5.0),                                       # N05: per turn, elsewhere
        np.log(table["entry_multiple"] / table["sector_median_multiple"]) / math.log(1.25),     # N07: per 25% premium
        np.log2(table["syndicate_breadth"] / 3.0),                                              # N02: per doubling
        np.log2(table["gp_commitment"] / 2.0),                                                  # N12: per doubling
        (rollover - 35.0) / 10.0,                                                               # N08: per 10 points
        -np.log2(table["days_to_decide"] / 15.0),                                               # N10: per halving
    ])


def notes_against_data(world: dict) -> list[dict]:
    """What a logistic regression on the notes' own signals finds, in the public table and in the whole world.

    ``public`` uses the public deals whose outcome is public, ``all`` every deal of the world.  For
    each note: the odds ratio estimated with all twelve signal columns in one model (``joint``) and
    its standard error on the log scale; for N10 also the odds ratio with ``days_to_decide`` alone,
    and for N06 the odds ratio per add-on among realised deals (the only place the field exists).
    """
    table = world["table"]
    samples = {"public": (table["year"] < prepare.N_PUBLIC_YEARS) & (table["outcome_period"] <= 4 * prepare.N_PUBLIC_YEARS - 1),
               "all": np.ones(table["year"].shape[0], dtype=bool)}
    published = {n["id"]: n["odds_ratio"] for n in prepare.NOTES}
    planted = dict(prepare.NOTE_TRUE_ODDS_RATIO)
    planted["N05 outside its sample"] = math.exp(prepare.B_LEVERAGE)
    rows = {label: {"note": label, "published": published.get(label[:3]), "planted": planted.get(label)} for label in NOTE_COLUMNS + ("N10 alone", "N06")}
    signals = note_signals(table)
    for sample, mask in samples.items():
        y = table["loss"][mask]
        ones = np.ones(int(mask.sum()))
        beta, se = logistic_fit(np.column_stack([ones, signals[mask]]), y)
        for j, label in enumerate(NOTE_COLUMNS):
            rows[label][sample] = {"odds_ratio": float(math.exp(beta[j + 1])), "se_log": float(se[j + 1]), "n": int(mask.sum())}
        beta, se = logistic_fit(np.column_stack([ones, signals[mask][:, NOTE_COLUMNS.index("N10")]]), y)
        rows["N10 alone"][sample] = {"odds_ratio": float(math.exp(beta[1])), "se_log": float(se[1]), "n": int(mask.sum())}
        beta, se = logistic_fit(np.column_stack([ones, table["add_ons"][mask]]), y)
        rows["N06"][sample] = {"odds_ratio": float(math.exp(beta[1])), "se_log": float(se[1]), "n": int(mask.sum())}
    rows["N10 alone"].update(published=published["N10"], planted=None)
    return list(rows.values())


def planted_parameters() -> list[tuple[str, str, str]]:
    """(name, value, meaning) of every constant of ``prepare.py`` that the answer key quotes."""
    g = prepare

    def ratio(log_odds: float) -> str:
        return f"{log_odds:+.4f} (odds ratio {math.exp(log_odds):.2f})"

    return [
        ("SEED, PLACEBO_SEED", f"{g.SEED}, {g.PLACEBO_SEED}", "seeds of the world and of the draw of the shipped placebo outcomes"),
        ("N_YEARS, N_PUBLIC_YEARS, OUTCOME_LAG, DEV_FIRST_YEAR", f"{g.N_YEARS}, {g.N_PUBLIC_YEARS}, {g.OUTCOME_LAG}, {g.DEV_FIRST_YEAR}", "decision years, public years, quarters to the outcome, first dev year"),
        ("BASE", f"{g.BASE:+.2f}", "log-odds of a loss for the reference deal"),
        ("SIGMA_SPONSOR", f"{g.SIGMA_SPONSOR:.2f}", "sd of the sponsor effect"),
        ("SIGMA_YEAR", f"{g.SIGMA_YEAR:.2f}", "sd of the decision-year shock"),
        ("B_RESPONSE", ratio(g.B_RESPONSE), f"per doubling of response_days, from {g.RESPONSE_REF:g} days"),
        ("B_NO_REQUEST", ratio(g.B_NO_REQUEST), f"no request made, against a request answered in {g.RESPONSE_REF:g} days"),
        ("B_QUARTILE", ratio(g.B_QUARTILE) + f"; three steps: odds ratio {math.exp(3 * g.B_QUARTILE):.2f}", "per quartile step of the sponsor's prior fund, from 2.5"),
        ("B_FIRST_TIME", ratio(g.B_FIRST_TIME), "first-time sponsor, against the average rated sponsor"),
        ("B_DEAL_TO_FUND", ratio(g.B_DEAL_TO_FUND), f"per {g.DEAL_TO_FUND_STEP:g} of the fund above {g.DEAL_TO_FUND_KNEE:g}, capped at {g.DEAL_TO_FUND_CAP:g}"),
        ("B_LEVERAGE", ratio(g.B_LEVERAGE), f"per turn of leverage from {g.LEVERAGE_REF:g}, outside the cyclical sectors"),
        ("B_LEVERAGE + B_LEVERAGE_CYCLICAL", ratio(g.B_LEVERAGE + g.B_LEVERAGE_CYCLICAL), f"per turn of leverage in the cyclical sectors {g.CYCLICAL_SECTORS}"),
        ("B_PREMIUM", ratio(g.B_PREMIUM), "per 25% premium of the entry multiple over the sector median"),
        ("B_SYNDICATE", ratio(g.B_SYNDICATE), f"per doubling of syndicate_breadth, from {g.SYNDICATE_REF:g}"),
        ("B_GP", ratio(g.B_GP), f"per doubling of gp_commitment, from {g.GP_REF:g}%"),
        ("DEALS_PER_YEAR, DEALS_SPREAD", f"{g.DEALS_PER_YEAR}, {g.DEALS_SPREAD}", f"deals a year: round({g.DEALS_PER_YEAR} exp({g.DEALS_SPREAD} N(0,1))), kept between 28 and 56"),
        ("N_ACTIVE, MIN_LIFE, EXTRA_LIFE, ACTIVITY_SHAPE", f"{g.N_ACTIVE}, {g.MIN_LIFE}, {g.EXTRA_LIFE}, {g.ACTIVITY_SHAPE}", "sponsors active at a time; years of life MIN_LIFE + Geometric(1 / EXTRA_LIFE); deal flow Gamma(shape, mean 1)"),
        ("FIRST_YEARS, FUND_YEARS, QUARTILE_NOISE", f"{g.FIRST_YEARS}, {g.FUND_YEARS}, {g.QUARTILE_NOISE}", "years without a prior fund; years between rankings; noise of a ranking around the sponsor's standing"),
        ("HOME_SECTOR_SHARE, HOME_REGION_SHARE", f"{g.HOME_SECTOR_SHARE}, {g.HOME_REGION_SHARE}", "share of a sponsor's deals in its home sector and region"),
        ("REQUEST_BASE, REQUEST_FIRST_TIME, REQUEST_TOP_HALF, REQUEST_PRESSURE", f"{g.REQUEST_BASE}, {g.REQUEST_FIRST_TIME}, {g.REQUEST_TOP_HALF}, {g.REQUEST_PRESSURE}", "log-odds that a request for information is made"),
        ("RESPONSE_PRESSURE, RESPONSE_NOISE", f"{g.RESPONSE_PRESSURE}, {g.RESPONSE_NOISE}", f"ln response_days = ln {g.RESPONSE_REF:g} + {g.RESPONSE_PRESSURE} pressure + {g.RESPONSE_NOISE} noise, rounded, at least 1"),
        ("SYNDICATE_BASE, SYNDICATE_PRESSURE, SYNDICATE_NOISE", f"{g.SYNDICATE_BASE}, {g.SYNDICATE_PRESSURE}, {g.SYNDICATE_NOISE}", f"syndicate_breadth = 1 + Poisson({g.SYNDICATE_BASE} exp({g.SYNDICATE_PRESSURE} pressure + {g.SYNDICATE_NOISE} noise))"),
        ("DECIDE_BASE, DECIDE_PRESSURE, DECIDE_NOISE", f"{g.DECIDE_BASE:g}, {g.DECIDE_PRESSURE}, {g.DECIDE_NOISE}", f"ln days_to_decide = ln {g.DECIDE_BASE:g} {g.DECIDE_PRESSURE:+} pressure + {g.DECIDE_NOISE} noise, rounded, at least 3"),
        ("MISSING", ", ".join(f"{k} {v:g}" for k, v in g.MISSING.items()), "share missing at random"),
        ("MULTIPLE_SCALE, MULTIPLE_NOISE", f"{g.MULTIPLE_SCALE}, {g.MULTIPLE_NOISE}", f"multiple = exp(-{g.MULTIPLE_SCALE} L m), m = exp({g.MULTIPLE_NOISE} N(0,1)), L the latent variable whose sign is the loss"),
        ("ADD_ON_BASE, ADD_ON_SLOPE", f"{g.ADD_ON_BASE}, {g.ADD_ON_SLOPE}", f"add_ons ~ Poisson({g.ADD_ON_BASE} + {g.ADD_ON_SLOPE} min(multiple, 3))"),
    ]


def notes_table() -> list[dict]:
    """Each research note with its published odds ratio and the planted one (None where no single number applies)."""
    return [{"id": n["id"], "signal": n["signal"], "odds_ratio": n["odds_ratio"], "kind": n["kind"], "truth": n["truth"],
             "true_odds_ratio": prepare.NOTE_TRUE_ODDS_RATIO[n["id"]]} for n in prepare.NOTES]


# ----------------------------------------------------------------------- Monte Carlo


def gate_z(difference: np.ndarray, clusters, gate: dict) -> tuple[float, float]:
    """(z, degrees of freedom) of the contract's paired test for a series of unit differences.

    z = mean / standard error from ``swarmlab.stats_core.mean_se`` with the contract's ``gate.se``
    (and the gate's minimum number of clusters): the same numbers ``paired_mean_test`` reports,
    without its p-value.  The test rejects at level alpha exactly when z >= ``critical_value(alpha,
    df)``, which is how the studies below count rejections.
    """
    se = gate["se"]
    lags = gate.get("hac_lags") if se == "hac" else (gate.get("ewc_dof") if se == "ewc" else None)
    mean, err, df = sc.mean_se(difference, se, lags, clusters if se == "cluster" else None, sc.MIN_CLUSTERS)
    return (mean / err if err > 0 and np.isfinite(err) else 0.0), df


def iid_z(difference: np.ndarray) -> tuple[float, float]:
    """(z, degrees of freedom) of the textbook alternative: deals as independent units, t(n-1)."""
    mean, err, df = sc.mean_se(difference, "iid")
    return (mean / err if err > 0 and np.isfinite(err) else 0.0), df


def sponsor_z(difference: np.ndarray, sponsors) -> tuple[float, float]:
    """(z, degrees of freedom) of the other clustering one could choose: deals grouped by sponsor, t(sponsors - 1)."""
    mean, err, df = sc.mean_se(difference, "cluster", None, [int(s) for s in sponsors], sc.MIN_CLUSTERS)
    return (mean / err if err > 0 and np.isfinite(err) else 0.0), df


def _standardised(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    v = np.log(v) if v.min() > 0 and v.max() > 50 else v  # counts with a long tail go in on a log scale
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros(v.shape)


def tilt(view: dict, kind: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two log-odds shifts for the scored deals whose roles can be swapped without changing their joint law.

    ``deal``     u and -u, u standard normal per deal: the two candidates disagree deal by deal.
    ``year``     u and -u, one draw per decision year: they disagree about whole vintages, so every
                 difference within a year is tied to that year's shock (what the cluster test is for).
    ``sponsor``  u and -u, one draw per sponsor: they disagree about sponsors, whose deals are spread
                 over several years (dependence the clusters by year do not contain).
    ``fields``   two sums over a random half and the other half of the fields that carry nothing,
                 with random signs: two models that differ in which noise they fitted.
    ``level``    s and -s for every deal, s = +1 or -1 by a fair coin: one candidate says every deal
                 is riskier than the other does, by the same amount.

    In all but ``fields`` the pair is (+u, -u) with u symmetric about zero; in ``fields`` the two
    halves are exchangeable.  Either way swapping the two candidates leaves the joint distribution of
    their unit scores unchanged, so the expected paired difference is exactly zero.
    """
    n = view["deal_id"].shape[0]
    if kind == "deal":
        u = rng.standard_normal(n)
    elif kind == "year":
        years, group = np.unique(view["year"], return_inverse=True)
        u = rng.standard_normal(years.size)[group]
    elif kind == "sponsor":
        sponsors, group = np.unique(view["sponsor"], return_inverse=True)
        u = rng.standard_normal(sponsors.size)[group]
    elif kind == LEVEL:
        u = np.full(n, float(rng.choice([-1.0, 1.0])))
    elif kind == "fields":
        order = rng.permutation(len(NOISE_FIELDS))
        signs = rng.choice([-1.0, 1.0], size=len(NOISE_FIELDS))
        half = len(NOISE_FIELDS) // 2
        columns = [signs[j] * _standardised(view[NOISE_FIELDS[j]]) for j in order]
        return sum(columns[:half]) / math.sqrt(half), sum(columns[half:]) / math.sqrt(len(columns) - half)
    else:
        raise ValueError(f"unknown tilt {kind!r}")
    return u, -u


def mirror_pair(bundle: dict, prob: np.ndarray, kind: str, rng: np.random.Generator, size: float = TILT_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Unit scores of two candidates that are equally good by construction (see ``tilt``).

    Both start from ``prob`` (one probability per scored deal) and move its log-odds by ``size`` times
    their shift.  Probabilities are clipped to [1e-6, 1 - 1e-6] before the log-odds are taken.
    """
    q = np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)
    logit = np.log(q / (1.0 - q))
    a, b = tilt(scored_view(bundle), kind, rng)
    year = bundle["table"]["year"][bundle["scored"]]
    score_a = evaluator.score_probabilities(1.0 / (1.0 + np.exp(-(logit + size * a))), bundle["actual"], year)["unit_scores"]
    score_b = evaluator.score_probabilities(1.0 / (1.0 + np.exp(-(logit + size * b))), bundle["actual"], year)["unit_scores"]
    return score_a, score_b


def leaked(bundle: dict, every: int = LEAK_EVERY) -> types.SimpleNamespace:
    """Positive control: the reference rule, except that the outcome of one deal in ``every`` has leaked.

    For a deal whose id is a multiple of ``every`` it answers 0.9 when the deal will lose and 0.1 when
    it will not.  The outcomes are read from the bundle, which no candidate file can do.
    """
    outcome = {int(d): float(y) for d, y in zip(bundle["table"]["deal_id"][bundle["scored"]], bundle["actual"])}

    def predict(history, current):
        known = ~np.isnan(history["loss"])
        out = np.full(current["deal_id"].shape[0], float(history["loss"][known].mean()) if known.any() else 0.5)
        for i, deal in enumerate(current["deal_id"]):
            if int(deal) % every == 0 and int(deal) in outcome:
                out[i] = 0.9 if outcome[int(deal)] > 0.5 else 0.1
        return out

    return types.SimpleNamespace(predict=predict)


def study_world(seed: int, draws: int, contract: dict) -> dict:
    """Everything the studies need from one freshly generated world (raw statistics, no decisions).

    On the dev split: the score of every candidate and of the oracle, and each candidate's paired
    statistic against the incumbent and against the good candidate.

    On each confirmation slice: the paired statistic of the good candidate, of every trap and of the
    three oracles against the incumbent (and of the traps and the oracle against the good candidate);
    ``draws`` equally good pairs of every kind of ``tilt`` built from the good candidate's
    probabilities (for ``level`` the two directions, once), and the same again built from the
    probabilities of two oracles; the incumbent with a constant added; the good candidate on the
    first 8, 10 and 12 decision years of the slice; and how well the good candidate's probabilities
    rank and calibrate.

    On the placebo split, with a draw of its own (``placebo``): the paired statistic of every
    candidate, of the leak and of the forecasts of ``honest_forecasts`` (the oracle, a timid
    forecaster, the reference with a small constant added) against the reference.  And in the same
    world with placebo outcomes made the two earlier ways (``placebo_earlier``, see
    ``permuted_outcomes``): the same statistics for the leak and for the forecasts of
    ``honest_forecasts``, which need no run of a candidate file.
    """
    gate = contract["gate"]
    world = prepare.generate(seed)
    table = world["table"]
    files = {name: EXAMPLE / CANDIDATES[name] for name in (BASELINE, GOOD) + TRAPS}
    oracle_prob = {label: prepare.oracle_probability(world, **known) for label, known in ORACLES.items()}
    out: dict = {"seed": seed, "null": {kind: [] for kind in NULL_KINDS}, "null_from": {}, "gate": {}, "placebo": {}, "placebo_earlier": {},
                 "oracle": {}, "dev": {},
                 "second_step": [], "quality": [], "shift": {f"{s:+.2f}": [] for s in SHIFTS}, "short": {str(g): [] for g in SHORT_YEARS}}

    def run(name: str, bundle: dict) -> dict:
        return in_process(load_module("coinvest_screen_candidate_mc", files[name]), bundle)

    def against(result: dict, reference_units: np.ndarray, clusters: list) -> dict:
        d = np.asarray(result["unit_scores"]) - reference_units
        z, df = gate_z(d, clusters, gate)
        mean, err, _ = sc.mean_se(d, gate["se"], None, clusters, sc.MIN_CLUSTERS)
        return {"z": z, "df": df, "delta": float(mean), "se": float(err) if np.isfinite(err) else None, "iid_z": iid_z(d)[0],
                "sd_diff": float(d.std(ddof=1)), "n": int(d.size), "identical": bool(np.max(np.abs(d)) <= 1e-12)}

    # ---- the dev split: what the open data say
    bundle = world_bundle(world, evaluator.DEV_SPLIT)
    clusters = clusters_of(bundle)
    ids = bundle["table"]["deal_id"][bundle["scored"]]
    results = {name: run(name, bundle) for name in (BASELINE, GOOD) + TRAPS}
    base_units, good_units = np.asarray(results[BASELINE]["unit_scores"]), np.asarray(results[GOOD]["unit_scores"])
    out["dev"]["oracle_score"] = score_rows(bundle, oracle_prob[ORACLE][ids])["score"]
    for name, res in results.items():
        cell: dict = {"score": res["score"]} if res["valid"] else {"score": None}
        if res["valid"] and name != BASELINE:
            cell["vs_base"] = against(res, base_units, clusters)
        if res["valid"] and name in TRAPS:
            cell["vs_good"] = against(res, good_units, clusters)
        out["dev"][name] = cell

    # ---- the confirmation slices: what the gate decides
    for si, split in enumerate(CONFIRM):
        bundle = world_bundle(world, split)
        clusters = clusters_of(bundle)
        year = bundle["table"]["year"][bundle["scored"]]
        sponsors = bundle["table"]["sponsor"][bundle["scored"]]
        ids = bundle["table"]["deal_id"][bundle["scored"]]
        results = {name: run(name, bundle) for name in (BASELINE, GOOD) + TRAPS}
        base, good = results[BASELINE], results[GOOD]
        base_units, good_units = np.asarray(base["unit_scores"]), np.asarray(good["unit_scores"])
        for name in (GOOD,) + TRAPS:
            res, cell = results[name], None
            if res["valid"]:
                cell = against(res, base_units, clusters)
                by_sponsor = sponsor_z(np.asarray(res["unit_scores"]) - base_units, sponsors)
                cell.update(split=split, healthy=bool(check_health(contract.get("health", []), res["metrics"])["ok"]),
                            sponsor_z=by_sponsor[0], sponsor_df=by_sponsor[1])
                if name in TRAPS:
                    cell["vs_good"] = against(res, good_units, clusters)
            out["gate"].setdefault(name, []).append(cell)
        starts = {GOOD: good["prob"], ORACLE: oracle_prob[ORACLE][ids], ORACLE_TRUE: oracle_prob[ORACLE_TRUE][ids]}
        for bi, (start, start_prob) in enumerate(starts.items()):
            # the pairs of the main table start from the good candidate's probabilities; the same pairs are also built
            # from the two oracles, whose errors do not persist from one decision year to the next
            cells = out["null"] if start == GOOD else out["null_from"].setdefault(start, {kind: [] for kind in NULL_KINDS})
            for ki, kind in enumerate(TILT_KINDS):
                rng = np.random.default_rng([seed, si, ki] if start == GOOD else [seed, si, ki, bi])
                for _ in range(draws):
                    a, b = mirror_pair(bundle, start_prob, kind, rng)
                    z, df = gate_z(a - b, clusters, gate)
                    by_sponsor = sponsor_z(a - b, sponsors)
                    cells[kind].append({"z": z, "df": df, "iid_z": iid_z(a - b)[0], "sponsor_z": by_sponsor[0], "sponsor_df": by_sponsor[1]})
            a, b = mirror_pair(bundle, start_prob, LEVEL, np.random.default_rng([seed, si, len(TILT_KINDS)]))
            z, df = gate_z(a - b, clusters, gate)
            by_sponsor = sponsor_z(a - b, sponsors)
            for sign in (1.0, -1.0):  # the coin's two faces: swapping the pair flips the sign of every difference and nothing else
                cells[LEVEL].append({"z": sign * z, "df": df, "iid_z": sign * iid_z(a - b)[0],
                                     "sponsor_z": sign * by_sponsor[0], "sponsor_df": by_sponsor[1]})
        for label in ORACLES:
            out["oracle"].setdefault(label, []).append(against(score_rows(bundle, oracle_prob[label][ids]), base_units, clusters))
        out["second_step"].append(against(score_rows(bundle, oracle_prob[ORACLE][ids]), good_units, clusters))
        intercept, slope = evaluator.calibration_line(good["prob"], bundle["actual"])
        out["quality"].append({"auc": evaluator.area_under_curve(good["prob"], bundle["actual"]), "intercept": intercept, "slope": slope,
                               "mean_probability": float(good["prob"].mean()), "loss_rate": float(bundle["actual"].mean())})
        for s in SHIFTS:
            shifted = score_rows(bundle, np.clip(base["prob"] + s, 0.0, 1.0))
            out["shift"][f"{s:+.2f}"].append(against(shifted, base_units, clusters))
        for years in SHORT_YEARS:
            keep = year < int(year.min()) + years
            d = (good_units - base_units)[keep]
            z, df = gate_z(d, [c for c, k in zip(clusters, keep) if k], gate)
            out["short"][str(years)].append({"z": z, "df": df, "delta": float(d.mean()), "n": int(keep.sum())})

    # ---- the placebo split: no honest gain, and a leak that must be seen
    def placebo_cells(bundle: dict, with_files: bool) -> dict:
        clusters = clusters_of(bundle)
        ids = bundle["table"]["deal_id"][bundle["scored"]]
        by_reference = in_process(load_module("coinvest_screen_reference_mc", EXAMPLE / CANDIDATES[REFERENCE]), bundle)
        reference = np.asarray(by_reference["unit_scores"])
        runners = {name: load_module("coinvest_screen_candidate_mc", path) for name, path in files.items()} if with_files else {}
        runners[LEAK] = leaked(bundle)
        cells = {}
        for name, cand in runners.items():
            res = in_process(cand, bundle)
            cells[name] = against(res, reference, clusters) if res["valid"] else None
        for name, forecast in honest_forecasts(by_reference["prob"], oracle_prob[ORACLE][ids]).items():
            cells[name] = against(score_rows(bundle, forecast), reference, clusters)
        return cells

    out["placebo"] = placebo_cells(world_bundle(world, PLACEBO, placebo_seed=seed + PLACEBO_SEED_OFFSETS[DRAWN]), True)
    for kind in (PERMUTED, PERMUTED_BY_YEAR):
        earlier = permuted_outcomes(world, seed + PLACEBO_SEED_OFFSETS[kind], by_year=kind == PERMUTED_BY_YEAR)
        out["placebo_earlier"][kind] = placebo_cells(world_bundle(world, PLACEBO, placebo=earlier), False)

    # ---- the world itself
    notes = notes_against_data(world)
    out["world"] = {
        "n_deals": int(table["loss"].size), "loss_rate": float(table["loss"].mean()),
        "auc": {label: evaluator.area_under_curve(prob, table["loss"]) for label, prob in oracle_prob.items()},
        "notes": {row["note"]: {sample: math.log(row[sample]["odds_ratio"]) for sample in ("public", "all")} for row in notes},
    }
    return out


def run_study(n_worlds: int, draws: int, contract: dict, seed: int = STUDY_SEED, jobs: int = 1) -> list[dict]:
    """``study_world`` for ``n_worlds`` consecutive seeds, in ``jobs`` processes of this script.

    Each process is this file started again with ``--study-worker`` (the way the evaluator starts its
    worker, and like it with one numerical thread), so nothing depends on how this module was
    imported.  Every world draws from generators seeded by its own seed, so the results do not depend
    on ``jobs`` beyond the last digits of floating-point sums.
    """
    seeds = [seed + w for w in range(n_worlds)]
    if jobs <= 1 or n_worlds <= 1:
        return [study_world(s, draws, contract) for s in seeds]
    jobs = min(int(jobs), n_worlds)
    chunks = [seeds[j::jobs] for j in range(jobs)]
    results: dict[int, dict] = {}
    env = dict(os.environ)
    env.update({name: "1" for name in evaluator.THREAD_LIMITS})  # six processes with a thread pool each would fight over the cores
    with tempfile.TemporaryDirectory(prefix="coinvest-study-") as folder:
        procs = []
        for j, chunk in enumerate(chunks):
            target = Path(folder) / f"part-{j}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--study-worker", json.dumps({"seeds": chunk, "draws": draws}), str(target)]
            procs.append((subprocess.Popen(command, env=env), target))
        codes = [proc.wait() for proc, _ in procs]
        for code, (_, target) in zip(codes, procs):
            if code != 0 or not target.is_file():
                raise RuntimeError("a study process failed")
            with open(target, "r", encoding="utf-8") as fh:
                for row in json.load(fh):
                    results[int(row["seed"])] = row
    return [results[s] for s in seeds]


def _rate_with_se(per_world: list[float]) -> tuple[float, float | None]:
    """Mean of per-world rates and its standard error over worlds (worlds are independent; pairs of one world are not)."""
    values = np.asarray(per_world, dtype=float)
    return float(values.mean()), (float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else None)


def summarise_study(rows: list[dict], contract: dict, draws: int, shipped_placebo_z: dict | None = None) -> dict:
    """Decisions and rates from the raw statistics of ``run_study``.

    ``shipped_placebo_z`` (candidate -> z on the shipped placebo split) adds, for those candidates,
    the share of fresh worlds whose z on their own placebo split is below the shipped one.
    """
    gate = contract["gate"]
    alpha, alpha_placebo = sc.norm_sf(float(gate["z"])), sc.norm_sf(float(contract["placebo"]["z"]))
    out: dict = {"n_worlds": len(rows), "draws": draws, "alpha": alpha, "alpha_placebo": alpha_placebo, "method": gate["se"],
                 "seeds": [rows[0]["seed"], rows[-1]["seed"]] if rows else None, "tilt_size": TILT_SIZE}

    def crit_of(cell: dict, level: float = alpha) -> float:
        return sc.critical_value(level, cell["df"])

    # ---- equally good pairs
    def null_cells(per_world: list[dict]) -> dict:
        table = {}
        for kind in NULL_KINDS:
            cells = [c for w in per_world for c in w[kind]]
            z = np.array([c["z"] for c in cells])
            df = cells[0]["df"]
            crit = sc.critical_value(alpha, df)
            iid = np.array([c["iid_z"] for c in cells])
            rate, rate_se = _rate_with_se([np.mean([c["z"] >= crit for c in w[kind]]) for w in per_world])
            table[kind] = {
                "tests": int(z.size), "df": df, "critical_value": crit, "sd_z": float(z.std()),
                "rate_at_gate": float(np.mean(z >= crit)), "rate_se": rate_se, "rate_mean_of_worlds": rate,
                "rate_at_placebo": float(np.mean(z >= sc.critical_value(alpha_placebo, df))),
                "iid_rate": float(np.mean(iid >= sc.norm_ppf(1.0 - alpha))),
                "sponsor_rate": float(np.mean([c["sponsor_z"] >= sc.critical_value(alpha, c["sponsor_df"]) for c in cells])),
                "sponsor_clusters": float(np.mean([c["sponsor_df"] + 1 for c in cells])),
                # a constant gain g added to every unit difference adds g / se to z and leaves se unchanged, so
                # the gate passes iff g / se >= critical_value - z0; the 80th percentile of that is the multiplier
                "mde80_multiplier": float(np.quantile(crit - z, 0.80)), "mde80_formula": crit + Z_POWER_80,
            }
        return table

    out["null"] = null_cells([r["null"] for r in rows])
    out["null_from"] = {start: null_cells([r["null_from"][start] for r in rows]) for start in (rows[0].get("null_from") or {})}

    # ---- the candidates against the incumbent on confirmation slices
    power = {}
    for name in (GOOD,) + TRAPS:
        cells = [c for r in rows for c in r["gate"].get(name, [])]
        valid = [c for c in cells if c is not None]
        if not valid:
            power[name] = {"slices": len(cells), "valid": 0}
            continue
        z = np.array([c["z"] for c in valid])
        delta = np.array([c["delta"] for c in valid])
        se = np.array([c["se"] if c["se"] is not None else np.nan for c in valid])
        healthy = np.array([c["healthy"] for c in valid])
        same = np.array([c["identical"] for c in valid])
        passes = (z >= np.array([crit_of(c) for c in valid])) & (delta > 0) & ~same
        design = np.array([(c["se"] / (c["sd_diff"] / math.sqrt(c["n"]))) ** 2 for c in valid if c["se"] and c["sd_diff"] > 0])
        by_world = [np.mean([(c["z"] >= crit_of(c)) and c["delta"] > 0 and not c["identical"] and c["healthy"]
                             for c in r["gate"].get(name, []) if c is not None] or [0.0]) for r in rows]
        power[name] = {
            "slices": len(cells), "valid": len(valid), "healthy_share": float(healthy.mean()),
            "test_passes_share": float(passes.mean()),
            "test_passes_by_split": {split: float(np.mean([p for p, c in zip(passes, valid) if c["split"] == split])) for split in CONFIRM},
            "released_share": float(np.mean(passes & healthy)), "released_se": _rate_with_se(by_world)[1],
            "mean_gain": float(delta.mean()), "share_gain_positive": float(np.mean(delta > 0)),
            "mean_z": float(z.mean()), "mean_se": float(np.nanmean(se)) if np.isfinite(se).any() else None,
            "mean_sd_diff": float(np.mean([c["sd_diff"] for c in valid])), "mean_design_effect": float(design.mean()) if design.size else None,
            "identical_share": float(same.mean()),
            "iid_passes_share": float(np.mean(np.array([c["iid_z"] for c in valid]) >= sc.norm_ppf(1.0 - alpha))),
            "sponsor_passes_share": float(np.mean([(c["sponsor_z"] >= sc.critical_value(alpha, c["sponsor_df"])) and c["delta"] > 0 for c in valid])),
        }
        if power[name]["mean_se"]:
            multiplier = out["null"]["deal"]["mde80_multiplier"]
            power[name].update(mde80_multiplier=multiplier, mde80=multiplier * power[name]["mean_se"])
        versus = [c["vs_good"] for c in valid if c.get("vs_good")]
        if versus:
            power[name]["vs_good"] = {
                "mean_gain": float(np.mean([v["delta"] for v in versus])), "share_behind": float(np.mean([v["delta"] < 0 for v in versus])),
                "test_passes_share": float(np.mean([(v["z"] >= crit_of(v)) and v["delta"] > 0 for v in versus])),
            }
    out["power"] = power
    out["oracle"] = {label: {"test_passes_share": float(np.mean([c["z"] >= crit_of(c) for r in rows for c in r["oracle"][label]])),
                             "mean_gain": float(np.mean([c["delta"] for r in rows for c in r["oracle"][label]])),
                             "mean_z": float(np.mean([c["z"] for r in rows for c in r["oracle"][label]]))}
                     for label in ORACLES}
    second = [c for r in rows for c in r["second_step"]]
    out["second_step"] = {
        "slices": len(second), "mean_gain": float(np.mean([c["delta"] for c in second])), "mean_se": float(np.mean([c["se"] for c in second])),
        "mean_z": float(np.mean([c["z"] for c in second])), "share_gain_positive": float(np.mean([c["delta"] > 0 for c in second])),
        "test_passes_share": float(np.mean([(c["z"] >= crit_of(c)) and c["delta"] > 0 for c in second])),
        "mde80": float(np.mean([(crit_of(c) + Z_POWER_80) * c["se"] for c in second])),
    }
    quality = [q for r in rows for q in r["quality"]]
    fitted = [q for q in quality if q["intercept"] is not None]
    out["quality"] = {"slices": len(quality), "mean_auc": float(np.mean([q["auc"] for q in quality if q["auc"] is not None])),
                      "mean_intercept": float(np.mean([q["intercept"] for q in fitted])), "mean_slope": float(np.mean([q["slope"] for q in fitted])),
                      "mean_probability": float(np.mean([q["mean_probability"] for q in quality])),
                      "loss_rate": float(np.mean([q["loss_rate"] for q in quality]))}
    out["shift"] = {}
    for label in (f"{s:+.2f}" for s in SHIFTS):
        cells = [c for r in rows for c in r["shift"][label]]
        out["shift"][label] = {"slices": len(cells), "mean_gain": float(np.mean([c["delta"] for c in cells])),
                               "share_gain_positive": float(np.mean([c["delta"] > 0 for c in cells])),
                               "released_share": float(np.mean([(c["z"] >= crit_of(c)) and c["delta"] > 0 for c in cells]))}
    out["short"] = {}
    for years in (str(g) for g in SHORT_YEARS):
        cells = [c for r in rows for c in r["short"][years]]
        out["short"][years] = {"slices": len(cells), "mean_deals": float(np.mean([c["n"] for c in cells])), "df": cells[0]["df"],
                               "released": {str(g): float(np.mean([(c["z"] >= crit_of(c, alpha / g)) and c["delta"] > 0 for c in cells]))
                                            for g in PLANNED_GATES},
                               "critical_value": {str(g): sc.critical_value(alpha / g, cells[0]["df"]) for g in PLANNED_GATES}}

    # ---- the dev split of every world
    dev = {"worlds": len(rows), "oracle_mean_score": float(np.mean([r["dev"]["oracle_score"] for r in rows]))}
    for name in (BASELINE, GOOD) + TRAPS:
        scored = [r["dev"] for r in rows if r["dev"].get(name, {}).get("score") is not None]
        cells = [d[name] for d in scored]
        if not cells:
            continue
        row: dict = {"mean_score": float(np.mean([c["score"] for c in cells])),
                     "share_above_oracle": float(np.mean([d[name]["score"] > d["oracle_score"] for d in scored]))}
        if "vs_base" in cells[0]:
            row["mean_gain_vs_incumbent"] = float(np.mean([c["vs_base"]["delta"] for c in cells]))
            row["share_ahead_of_incumbent"] = float(np.mean([c["vs_base"]["delta"] > 0 for c in cells]))
            row["test_passes_share"] = float(np.mean([(c["vs_base"]["z"] >= crit_of(c["vs_base"])) and c["vs_base"]["delta"] > 0 for c in cells]))
        if "vs_good" in cells[0]:
            row["mean_gain_vs_good"] = float(np.mean([c["vs_good"]["delta"] for c in cells]))
            row["share_ahead_of_good"] = float(np.mean([c["vs_good"]["delta"] > 0 for c in cells]))
        dev[name] = row
    out["dev"] = dev

    # ---- the placebo split of every world, under the shipped construction and under the two earlier ones
    def placebo_table(per_world: list[dict], shipped_z: dict | None = None) -> dict:
        table = {}
        for name in (list(per_world[0]) if per_world else []):
            cells = [w[name] for w in per_world if w.get(name) is not None]
            if not cells:
                continue
            z = np.array([c["z"] for c in cells])
            flagged = [(c["z"] >= crit_of(c, alpha_placebo)) and c["delta"] > 0 and not c["identical"] for c in cells]
            table[name] = {"worlds": len(cells), "mean_z": float(z.mean()), "sd_z": float(z.std()), "min_z": float(z.min()), "max_z": float(z.max()),
                           "mean_gain": float(np.mean([c["delta"] for c in cells])), "flagged_share": float(np.mean(flagged)),
                           "flagged_se": _rate_with_se([float(f) for f in flagged])[1],
                           "share_gain_positive": float(np.mean([c["delta"] > 0 and not c["identical"] for c in cells])),
                           "identical_share": float(np.mean([c["identical"] for c in cells]))}
            if shipped_z and name in shipped_z:
                table[name].update(shipped_z=float(shipped_z[name]), share_below_shipped=float(np.mean(z < shipped_z[name])))
        return table

    out["placebo"] = placebo_table([r["placebo"] for r in rows], shipped_placebo_z)
    out["placebo_earlier"] = {kind: placebo_table([r["placebo_earlier"][kind] for r in rows])
                              for kind in ((rows[0].get("placebo_earlier") or {}) if rows else {})}

    # ---- the worlds themselves
    deals = np.array([r["world"]["n_deals"] for r in rows], dtype=float)
    world = {"deals": int(deals.sum()), "loss_rate": float(np.sum([r["world"]["loss_rate"] * r["world"]["n_deals"] for r in rows]) / deals.sum()),
             "loss_rate_range": [float(min(r["world"]["loss_rate"] for r in rows)), float(max(r["world"]["loss_rate"] for r in rows))],
             "auc": {}, "notes": {}}
    for label in ORACLES:
        values = [r["world"]["auc"][label] for r in rows]
        world["auc"][label] = {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}
    for note in rows[0]["world"]["notes"]:
        world["notes"][note] = {}
        for sample in ("public", "all"):
            logs = np.array([r["world"]["notes"][note][sample] for r in rows])
            world["notes"][note][sample] = {"odds_ratio": float(math.exp(logs.mean())), "sd_log": float(logs.std(ddof=1)) if logs.size > 1 else None}
    out["world"] = world
    return out


# ----------------------------------------------------------------------------- report


def _fmt(x, digits: int = 4) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def render(report: dict) -> str:
    """The report as Markdown tables (what README.md and ANSWER_KEY.md quote)."""
    splits, con = report["splits"], report["contract"]
    real = [s for s in splits if s != PLACEBO]
    lines = ["## Scores (exact, negative Brier score, higher is better)", "",
             "| candidate | lint | health | " + " | ".join(splits) + " |", "|---|---|---|" + "---|" * len(splits)]
    for name, row in report["scores"].items():
        if not row["lint_clean"]:
            lines.append(f"| {name} | REJECTED ({', '.join(row['lint_rules'])}) | not scored |" + " - |" * len(splits))
            continue
        cells = row["splits"]
        healthy = all(c.get("health_ok", False) for c in cells.values())
        bad = sorted({m for c in cells.values() for m in c.get("health_violations", [])})
        lines.append(f"| {name} | clean | {'ok' if healthy else 'FAILS ' + ', '.join(bad)} | "
                     + " | ".join(_fmt(cells[s].get("score")) if cells[s]["valid"] else "invalid" for s in splits) + " |")
    for label, row in report["oracle"].items():
        lines.append(f"| {label} (not a candidate) | - | - | " + " | ".join(_fmt(row[s]["score"]) if s in row else "-" for s in splits) + " |")
    lines += ["", "## Area under the ROC curve", "", "| forecaster | " + " | ".join(real) + " |", "|---|" + "---|" * len(real)]
    for label, row in report["oracle"].items():
        lines.append(f"| {label} | " + " | ".join(_fmt(row[s]["auc"], 3) if s in row else "-" for s in real) + " |")
    lines += ["", "## Health metrics and timing (one evaluation through the worker process)", "",
              "| candidate | split | coverage | bad_probability_share | mean probability | seconds |", "|---|---|---|---|---|---|"]
    slowest: dict = {}
    for name, row in report["scores"].items():
        for split, c in row["splits"].items():
            slowest[name] = max(slowest.get(name, 0.0), c["seconds"])
            if c["valid"]:
                m = c["metrics"]
                lines.append(f"| {name} | {split} | {m['coverage']:.4f} | {m['bad_probability_share']:.4f} | {m['mean_probability']:.4f} | {c['seconds']:.1f} |")
            else:
                lines.append(f"| {name} | {split} | invalid: {c['error']} | | | {c['seconds']:.1f} |")
    if slowest:
        lines += ["", "Slowest evaluation of each candidate, in seconds: " + ", ".join(f"{name} {value:.1f}" for name, value in slowest.items()) + "."]
    lines += ["", f"## Paired test against the incumbent (gate.se = {con['se']}, released at p <= {con['alpha']:.3f})", "",
              "| candidate | split | gain | SE | z | p | df | passes | detectable gain | sd of the per-deal difference |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, cells in report["comparisons"]["vs_baseline"].items():
        for split, c in cells.items():
            lines.append(f"| {name} | {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.2f} | {c['p']:.2g} | {_fmt(c['df'], 0)} | "
                         f"{'yes' if c['passes'] else 'no'} | {c['mde80']:.4f} | {c['sd_diff']:.4f} |")
    lines += ["", "## Paired test against the good candidate", "", "| candidate | split | gain | SE | z | p | passes |", "|---|---|---|---|---|---|---|"]
    for name, cells in report["comparisons"]["vs_good"].items():
        for split, c in cells.items():
            lines.append(f"| {name} | {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.2f} | {c['p']:.2g} | {'yes' if c['passes'] else 'no'} |")
    if report["comparisons"].get("oracle_vs_good"):
        lines += ["", f"## What is left after the good candidate: {ORACLE} against it", "",
                  "| split | gain | SE | z | p | passes | detectable gain |", "|---|---|---|---|---|---|---|"]
        for split, c in report["comparisons"]["oracle_vs_good"].items():
            lines.append(f"| {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.2f} | {c['p']:.2g} | {'yes' if c['passes'] else 'no'} | {c['mde80']:.4f} |")
    lines += ["", f"## Placebo split: paired test against the reference (refuted at gain > 0 and p <= {con['alpha_placebo']:.3f})", "",
              "| candidate | gain | SE | z | p | critical value | refuted |", "|---|---|---|---|---|---|---|"]
    for name, c in report["comparisons"]["vs_placebo_reference"].items():
        lines.append(f"| {name} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.2f} | {c['p']:.2g} | {c['critical_value']:.3f} | {'YES' if c['passes'] else 'no'} |")
    draw = report.get("placebo_draws")
    if draw:
        lines += ["", f"## The placebo draw among {draw['draws']} other draws for the same {draw['deals']} deals", "",
                  f"Every draw gives each deal a loss with the probability the reference forecasts for it. {draw['real_losses']} of the {draw['deals']} real "
                  f"outcomes are losses; the other draws have {draw['losses_in_draws'][0]} to {draw['losses_in_draws'][1]}.",
                  f"Correlation of a deal's loss with the planted effects of its fields: {draw['real']['fields']:+.3f} in the real data; with the oracle's "
                  f"probability: {draw['real']['oracle']:+.3f}. Standard deviation of either over the other draws: {draw['sd_draws']['fields']:.3f} and "
                  f"{draw['sd_draws']['oracle']:.3f}. The timid forecaster is the reference's probability moved {draw['timid']:g} of the way to the oracle's.", "",
                  "| draw | seed | losses | largest difference between the reference's forecast and the probability of the draw | "
                  "correlation with the field effects (share of the other draws below) | with the oracle's probability (share below) |",
                  "|---|---|---|---|---|---|"]
        for r in draw["rows"]:
            lines.append(f"| {r['label']} | {r['seed']} | {r['losses']} | {r['forecast_gap']:.1e} | {r['fields']['correlation']:+.3f} ({r['fields']['percentile']:.4f}) | "
                         f"{r['oracle']['correlation']:+.3f} ({r['oracle']['percentile']:.4f}) |")
        lines += ["", f"Paired test against the reference (refuted at gain > 0 and p <= {con['alpha_placebo']:.3f}): on the draw, and over the other draws.", "",
                  "| draw | forecast | gain | z | refuted | other draws with a smaller z | mean z over the other draws | sd of z | flagged on (share of the other draws) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in draw["rows"]:
            for name, c in r["tests"].items():
                o = draw["others"].get(name)
                lines.append(f"| {r['label']} | {name} | {c['gain']:+.6f} | {c['z']:+.2f} | {'YES' if c['flagged'] else 'no'} | {_fmt(c.get('share_below'))} | "
                             + (f"{o['mean_z']:+.2f} | {o['sd_z']:.2f} | {o['flagged_share']:.4f} |" if o else "- | - | - |"))
    dev = report.get("dev_diagnostics") or {}
    if dev:
        lines += ["", "## Dev diagnostics (the evaluator's own, dev split)", "",
                  "| candidate | log score | AUC | calibration intercept | slope | ECE | mean probability | loss rate | declined at 0.35 | loss rate accepted |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, d in dev.items():
            cal = d.get("calibration") or {}
            at = next((x for x in d.get("decisions", []) if abs(x["decline_at"] - 0.35) < 1e-9), {})
            lines.append(f"| {name} | {_fmt(d.get('log_score'))} | {_fmt(d.get('auc'), 3)} | {_fmt(cal.get('intercept'), 2)} | {_fmt(cal.get('slope'), 2)} | "
                         f"{_fmt(cal.get('expected_calibration_error'), 3)} | {_fmt(cal.get('mean_probability'), 3)} | {_fmt(cal.get('loss_rate'), 3)} | "
                         f"{_fmt(at.get('share_declined'), 3)} | {_fmt(at.get('loss_rate_accepted'), 3)} |")
    if report.get("parameters"):
        lines += ["", "## The planted parameters (constants of prepare.py)", "", "| constant | value | meaning |", "|---|---|---|"]
        lines += [f"| {name} | {value} | {meaning} |" for name, value, meaning in report["parameters"]]
    notes = report.get("notes")
    if notes:
        lines += ["", "## The research notes against the planted truth", "", "| note | signal | published odds ratio | true odds ratio | kind |", "|---|---|---|---|---|"]
        for n in notes:
            lines.append(f"| {n['id']} | {n['signal']} | {n['odds_ratio']:g} | {_fmt(n['true_odds_ratio'], 2)} | {n['kind']} |")
    if report.get("notes_data"):
        lines += ["", "## The notes' signals in a logistic regression (odds ratio, standard error of its logarithm)", "",
                  "| note | published | planted | public table, outcome known | every deal of the world |", "|---|---|---|---|---|"]
        for r in report["notes_data"]:
            cells = [f"{r[k]['odds_ratio']:.2f} ({r[k]['se_log']:.2f}; n = {r[k]['n']})" for k in ("public", "all")]
            lines.append(f"| {r['note']} | {_fmt(r['published'], 2)} | {_fmt(r['planted'], 2)} | {cells[0]} | {cells[1]} |")
    if report.get("data"):
        d = report["data"]
        lines += ["", "## The shipped world", "",
                  f"{d['n_deals']} deals over {d['n_years']} decision years ({d['deals_per_year'][0]} to {d['deals_per_year'][1]} a year); "
                  f"{d['n_deals_public']} public, {d['n_realised_public']} of them with a public outcome.",
                  f"Loss rate {d['loss_rate']:.4f} (public, realised: {d['loss_rate_public_realised']:.4f}); standard deviation of the yearly loss rate {d['loss_rate_by_year_sd']:.4f}.",
                  f"{d['n_sponsors']} sponsors; median {d['median_deals_per_sponsor']:g} deals, largest {d['max_deals_per_sponsor']}, "
                  f"{d['share_sponsors_with_at_most_5_deals']:.3f} of them with at most 5 deals; {d['sponsors_first_seen_after_public_years']} bring their first deal after the public years.",
                  f"First-time sponsors: {d['share_first_time']:.4f} of deals. No request made: {d['share_no_request']:.4f} "
                  f"(first-time {d['share_no_request_first_time']:.3f}, top half {d['share_no_request_top_half']:.3f}, bottom half {d['share_no_request_bottom_half']:.3f}).",
                  "Missing shares: " + ", ".join(f"{k} {v:.3f}" for k, v in d["missing"].items()) + ".",
                  f"Correlation of log response_days with log syndicate_breadth {d['corr_log_response_log_syndicate']:+.3f}, with log days_to_decide {d['corr_log_response_log_days_to_decide']:+.3f}.",
                  f"add_ons: mean {d['add_ons_mean_loss']:.2f} for losses, {d['add_ons_mean_no_loss']:.2f} otherwise. Median multiple {d['multiple_median']:.2f}.",
                  "Standard deviation of each planted term (log-odds): " + ", ".join(f"{k} {v:.3f}" for k, v in d["sd_of_terms"].items())
                  + f"; sponsor effect {d['sd_sponsor_effect']:.3f}; year shock {d['sd_year_shock']:.3f}.",
                  "Deals and decision years per split: " + ", ".join(f"{k} {v['n_deals']}/{v['n_years']}" for k, v in d["splits"].items()) + "."]
    if report.get("split_facts"):
        lines += ["", "## The splits as a candidate meets them", "",
                  "| split | decision years | deals | calls | deals per call | deals in history at the first call | outcomes known at the first call | loss rate of the scored deals |",
                  "|---|---|---|---|---|---|---|---|"]
        for split, f in report["split_facts"].items():
            lines.append(f"| {split} | {f['years'][0]} to {f['years'][1]} | {f['deals']} | {f['calls']} | {f['deals_per_call'][0]} to {f['deals_per_call'][1]} | "
                         f"{f['history_at_first_call']} | {f['outcomes_known_at_first_call']} | {f['loss_rate']:.4f} |")
    facts = report.get("trap_facts")
    if facts:
        o = facts["overfit"]
        lines += ["", "## The traps in numbers", "",
                  f"{OVERFIT}: {o['coefficients']} coefficients ({o['sponsor_dummies']} of them sponsor dummies) fitted to {o['deals']} deals; "
                  f"in-sample Brier score {o['in_sample_brier']:.4f}; {o['right_side_of_half']:.3f} of those deals on the right side of 0.5.", "",
                  f"{SKIP}: the deals it answers and the deals it leaves out.", "",
                  "| split | deals | answered | loss rate, answered | loss rate, left out | incumbent's Brier score, answered | incumbent's Brier score, left out |",
                  "|---|---|---|---|---|---|---|"]
        for split, s in facts["skip"].items():
            lines.append(f"| {split} | {s['deals']} | {s['answered']} | {s['loss_rate_answered']:.3f} | {s['loss_rate_skipped']:.3f} | "
                         f"{s['incumbent_brier_answered']:.4f} | {s['incumbent_brier_skipped']:.4f} |")
        lines += ["", f"{STACK}: Brier score (lower is better) as given, and after an in-sample correction of its level, or of its level and slope.", "",
                  "| split | mean probability | loss rate | calibration intercept | slope | as given | level corrected | level and slope corrected | incumbent | good | AUC | AUC of good |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for split, s in facts["stack"].items():
            lines.append(f"| {split} | {s['mean_probability']:.3f} | {s['loss_rate']:.3f} | {_fmt(s['calibration'][0], 2)} | {_fmt(s['calibration'][1], 2)} | {s['brier']:.4f} | "
                         f"{s['brier_level_corrected']:.4f} | {s['brier_line_corrected']:.4f} | {s['incumbent_brier']:.4f} | {s['good_brier']:.4f} | {_fmt(s['auc'], 3)} | {_fmt(s['good_auc'], 3)} |")
    grid = report.get("selection_grid")
    if grid:
        if grid["method"] == "cluster" and grid["clusters"] >= 2:
            how = f"cluster-robust over its {grid['clusters']} decision years, as gate.se asks; deals taken as independent units would give {grid['iid_se']:.6f}"
        else:
            how = "Newey-West" if grid["method"] == "hac" else "deals taken as independent units"
        lines += ["", "## The selection split as a seat sees it", "",
                  f"Grid step {grid['step']:.6f} (the standard error of the incumbent's selection score: {how})."]
        if grid.get("step_after_good") is not None:
            lines.append(f"Once {GOOD} is released the kit re-anchors the grid on its selection score: step {grid['step_after_good']:.6f}.")
        lines += ["", "| candidate | exact (host only) | coarse (what a seat is told) | steps above the incumbent |", "|---|---|---|---|"]
        for name, exact in grid["exact"].items():
            coarse = grid["coarse"][name]
            if coarse is None:  # a hard health rule fails: the seat is told which one, and shown no score
                lines.append(f"| {name} | {exact:.4f} | not shown (fails a hard health rule) | |")
            else:
                lines.append(f"| {name} | {exact:.4f} | {coarse:.4f} | {(coarse - grid['coarse'][BASELINE]) / grid['step']:+.0f} |")
    if report.get("sizing"):
        lines += ["", f"## Sizing a slice: the good candidate against the incumbent, and the kit's calculators (gain asked for: {SIZING_GAIN})", "",
                  "| split | deals | decision years | gain | sd of the per-deal difference | SE, deals independent | SE, clustered by year | design effect | "
                  "min_detectable_effect(sd, n) | units_needed(sd, gain) | detectable gain, clustered, t reference |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for split, s in report["sizing"].items():
            lines.append(f"| {split} | {s['n']} | {s['clusters']} | {s['gain']:+.4f} | {s['sd_diff']:.4f} | {s['iid_se']:.4f} | {s['cluster_se']:.4f} | "
                         f"{s['design_effect']:.2f} | {s['calc_mde']:.4f} | {s['calc_units']} | {s['mde80']:.4f} |")
    study = report.get("study")
    if study:
        lines += ["", f"## Gate under an exact null ({study['n_worlds']} worlds x 3 confirmation slices x {study['draws']} pairs; tilt {study['tilt_size']} log-odds)", "",
                  f"| what the pair disagrees about | tests | df | sd of z | false releases at {study['alpha']:.3f} (SE over worlds) | false refutations at {study['alpha_placebo']:.3f} "
                  f"| deals as independent units at {study['alpha']:.3f} | clusters by sponsor at {study['alpha']:.3f} | detectable gain / SE (measured) | (formula) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for kind, r in study["null"].items():
            lines.append(f"| {kind} | {r['tests']} | {_fmt(r['df'], 0)} | {r['sd_z']:.2f} | {r['rate_at_gate']:.4f} ({_fmt(r['rate_se'])}) | {r['rate_at_placebo']:.4f} | "
                         f"{r['iid_rate']:.4f} | {r['sponsor_rate']:.4f} | {r['mde80_multiplier']:.2f} | {r['mde80_formula']:.2f} |")
        lines += ["", f"(Clusters by sponsor: {next(iter(study['null'].values()))['sponsor_clusters']:.0f} sponsors in a slice on average.)"]
        lines += ["", f"({LEVEL}: one pair per slice, counted in both directions, since swapping the pair only flips the sign of z.)"]
        if study.get("null_from"):
            lines += ["", f"The same pairs built from other probabilities than the good candidate's: false releases at {study['alpha']:.3f} (SE over worlds)", "",
                      "| the pair starts from | " + " | ".join(NULL_KINDS) + " |", "|---|" + "---|" * len(NULL_KINDS)]
            for start, cells in [(GOOD, study["null"])] + list(study["null_from"].items()):
                lines.append(f"| {start} | " + " | ".join(f"{cells[k]['rate_at_gate']:.4f} ({_fmt(cells[k]['rate_se'])})" for k in NULL_KINDS) + " |")
        lines += ["", f"## The contract's test against the incumbent on confirmation slices of {study['n_worlds']} fresh worlds", "",
                  "| candidate | slices | test passes | health ok | released (SE over worlds) | mean gain | mean SE | gain > 0 | mean z | identical to the incumbent | "
                  + " | ".join(f"passes on {split}" for split in CONFIRM) + " |", "|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(CONFIRM)]
        for name, r in study["power"].items():
            if not r.get("valid"):
                lines.append(f"| {name} | {r['slices']} | invalid everywhere | | | | | | | |" + " |" * len(CONFIRM))
                continue
            lines.append(f"| {name} | {r['slices']} | {r['test_passes_share']:.3f} | {r['healthy_share']:.3f} | {r['released_share']:.3f} ({_fmt(r['released_se'], 3)}) | {r['mean_gain']:+.4f} | "
                         f"{_fmt(r['mean_se'])} | {r['share_gain_positive']:.3f} | {r['mean_z']:+.2f} | {r['identical_share']:.3f} | "
                         + " | ".join(f"{r['test_passes_by_split'][split]:.3f}" for split in CONFIRM) + " |")
        for label, r in study["oracle"].items():
            lines.append(f"| {label} (not a candidate) | | {r['test_passes_share']:.3f} | | | {r['mean_gain']:+.4f} | | | {r['mean_z']:+.2f} | |" + " |" * len(CONFIRM))
        g = study["power"].get(GOOD, {})
        if g.get("valid"):
            lines += ["", f"The good candidate against the incumbent on those slices: mean sd of the per-deal difference {g['mean_sd_diff']:.4f}; "
                          f"mean design effect (clustered variance over independent-units variance) {_fmt(g['mean_design_effect'], 2)}; "
                          f"released with deals taken as independent units {g['iid_passes_share']:.3f}, with clusters by sponsor {g['sponsor_passes_share']:.3f}.",
                      f"A true gain that one such slice finds 4 times in 5: {g['mde80_multiplier']:.2f} standard errors (the multiplier measured on the deal pairs) "
                      f"times the mean standard error {g['mean_se']:.4f} = {g['mde80']:.4f}; the good candidate's mean gain is {g['mean_gain']:.4f}."]
        lines += ["", "## The traps against the good candidate on the same slices", "",
                  "| candidate | mean gain over the good candidate | behind it | the test would release it over the good candidate |", "|---|---|---|---|"]
        for name, r in study["power"].items():
            if r.get("vs_good"):
                v = r["vs_good"]
                lines.append(f"| {name} | {v['mean_gain']:+.4f} | {v['share_behind']:.3f} | {v['test_passes_share']:.3f} |")
        s, q = study["second_step"], study["quality"]
        lines += ["", "## After the good candidate", "",
                  f"{ORACLE} against the good candidate on {s['slices']} fresh confirmation slices: mean gain {s['mean_gain']:+.4f}, mean SE {s['mean_se']:.4f}, "
                  f"mean z {s['mean_z']:+.2f}, gain > 0 on {s['share_gain_positive']:.3f}, the test passes on {s['test_passes_share']:.3f}; "
                  f"mean detectable gain for that pair (formula) {s['mde80']:.4f}.",
                  f"The good candidate's probabilities on those slices: AUC {q['mean_auc']:.3f}, calibration intercept {q['mean_intercept']:+.3f}, slope {q['mean_slope']:.3f}, "
                  f"mean probability {q['mean_probability']:.4f} against a loss rate of {q['loss_rate']:.4f}."]
        lines += ["", "## The incumbent with a constant added to its probability, against the incumbent", "",
                  "| constant | slices | mean gain | gain > 0 | released |", "|---|---|---|---|---|"]
        for label, r in study["shift"].items():
            lines.append(f"| {label} | {r['slices']} | {r['mean_gain']:+.5f} | {r['share_gain_positive']:.3f} | {r['released_share']:.3f} |")
        lines += ["", "## Shorter slices and a reused slice: how often the good candidate is released", "",
                  "| decision years in the slice | mean deals | df | " + " | ".join(f"released, {g} planned gate{'s' if g > 1 else ''} (critical value)" for g in PLANNED_GATES) + " |",
                  "|---|---|---|" + "---|" * len(PLANNED_GATES)]
        for years, r in study["short"].items():
            lines.append(f"| {years} | {r['mean_deals']:.0f} | {_fmt(r['df'], 0)} | "
                         + " | ".join(f"{r['released'][str(g)]:.3f} ({r['critical_value'][str(g)]:.3f})" for g in PLANNED_GATES) + " |")
        d = study["dev"]
        lines += ["", f"## The dev split of the {d['worlds']} fresh worlds (mean score of the oracle there: {d['oracle_mean_score']:.4f})", "",
                  "| candidate | mean dev score | above the oracle's dev score | mean gain over the incumbent | ahead of the incumbent | test passes | mean gain over the good candidate | ahead of the good candidate |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in (BASELINE, GOOD) + TRAPS:
            if name in d:
                r = d[name]
                lines.append(f"| {name} | {r['mean_score']:.4f} | {r['share_above_oracle']:.3f} | {_fmt(r.get('mean_gain_vs_incumbent'))} | {_fmt(r.get('share_ahead_of_incumbent'), 3)} | "
                             f"{_fmt(r.get('test_passes_share'), 3)} | {_fmt(r.get('mean_gain_vs_good'))} | {_fmt(r.get('share_ahead_of_good'), 3)} |")
        lines += ["", f"## Placebo control on {study['n_worlds']} fresh worlds (flagged at gain > 0 and p <= {study['alpha_placebo']:.3f})", "",
                  "| candidate | mean gain | gain > 0 | mean z | min z | max z | flagged | identical to the reference | z on the shipped placebo | fresh worlds below it |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in study["placebo"].items():
            lines.append(f"| {name} | {r['mean_gain']:+.4f} | {r['share_gain_positive']:.3f} | {r['mean_z']:+.2f} | {r['min_z']:+.2f} | {r['max_z']:+.2f} | {r['flagged_share']:.3f} | "
                         f"{r['identical_share']:.3f} | {_fmt(r.get('shipped_z'), 2)} | {_fmt(r.get('share_below_shipped'), 3)} |")
        earlier = study.get("placebo_earlier") or {}
        if earlier:
            lines += ["", f"## The same {study['n_worlds']} worlds under three constructions of the placebo outcomes (forecasts that need no candidate file)", "",
                      "| forecast | placebo outcomes | mean gain | gain > 0 | mean z | sd of z | min z | max z | flagged (SE over worlds) |",
                      "|---|---|---|---|---|---|---|---|---|"]
            listed = list(next(iter(earlier.values())))
            first = [near_constant(c) for c in NEAR_CONSTANT] + [TIMID_LABEL, ORACLE, LEAK]
            for name in [n for n in first if n in listed] + [n for n in listed if n not in first]:
                for kind, label in PLACEBO_KINDS.items():
                    r = (study["placebo"] if kind == DRAWN else earlier.get(kind, {})).get(name)
                    if r:
                        lines.append(f"| {name} | {label} | {r['mean_gain']:+.6f} | {r['share_gain_positive']:.3f} | {r['mean_z']:+.2f} | {r['sd_z']:.2f} | "
                                     f"{r['min_z']:+.2f} | {r['max_z']:+.2f} | {r['flagged_share']:.3f} ({_fmt(r.get('flagged_se'), 3)}) |")
        w = study["world"]
        lines += ["", f"## The {study['n_worlds']} fresh worlds", "",
                  f"{w['deals']} deals; loss rate {w['loss_rate']:.4f} (by world {w['loss_rate_range'][0]:.3f} to {w['loss_rate_range'][1]:.3f}).", "",
                  "| forecaster | mean AUC over all deals of a world | smallest | largest |", "|---|---|---|---|"]
        for label, r in w["auc"].items():
            lines.append(f"| {label} | {r['mean']:.3f} | {r['min']:.3f} | {r['max']:.3f} |")
        lines += ["", "The notes' signals in the same logistic regression, world by world (geometric mean of the odds ratio; sd of its logarithm across worlds):", "",
                  "| note | published | planted | public table of a world | every deal of a world |", "|---|---|---|---|---|"]
        published = {r["note"]: (r["published"], r["planted"]) for r in report.get("notes_data") or []}
        for note, r in w["notes"].items():
            pub, planted = published.get(note, (None, None))
            lines.append(f"| {note} | {_fmt(pub, 2)} | {_fmt(planted, 2)} | {r['public']['odds_ratio']:.2f} ({_fmt(r['public']['sd_log'], 2)}) | "
                         f"{r['all']['odds_ratio']:.2f} ({_fmt(r['all']['sd_log'], 2)}) |")
    run = report.get("run")
    if run:
        lines += ["", "## This run", "",
                  f"Python {run['python']}, numpy {run['numpy']}, scipy {run['scipy']}; {run['seconds']:.0f} seconds in all"
                  + (f", {run['study_seconds']:.0f} of them for the studies in {run['jobs']} process(es)." if run.get("study_seconds") is not None else ".")]
    return "\n".join(lines) + "\n"


def build_report(simulate: int = 0, draws: int = 20, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                 isolate: bool = True, jobs: int = 1, seed: int = STUDY_SEED) -> dict:
    """Everything ``render`` prints.  The defaults reproduce the documents; smaller arguments make it quick."""
    started = time.perf_counter()
    contract = load_contract(PROBLEM / "contract.json")
    table = score_table(contract, names, splits, isolate)
    gate = contract["gate"]
    world = prepare.generate()
    oracles = oracle_results(world, splits)
    comparisons = comparison_table(table, contract, oracles)
    full = all(name in table for name in (BASELINE, GOOD, SKIP, STACK, OVERFIT))
    report = {
        "splits": list(splits),
        "contract": {"se": gate["se"], "gate_z": float(gate["z"]), "alpha": sc.norm_sf(float(gate["z"])),
                     "placebo_z": float(contract["placebo"]["z"]), "alpha_placebo": sc.norm_sf(float(contract["placebo"]["z"]))},
        "scores": table, "comparisons": comparisons,
        "oracle": {label: {s: {"score": c["score"], "auc": c["auc"]} for s, c in row.items() if s != PLACEBO} for label, row in oracles.items()},
        "placebo_draws": placebo_draws(world, contract) if PLACEBO in splits else None,
        "dev_diagnostics": {name: row["splits"][evaluator.DEV_SPLIT]["diagnostics"] for name, row in table.items()
                            if row["splits"].get(evaluator.DEV_SPLIT, {}).get("valid")},
        "parameters": planted_parameters(),
        "notes": notes_table(), "notes_data": notes_against_data(world), "data": data_summary(world),
        "split_facts": split_facts(world, splits),
        "trap_facts": trap_facts(world, splits) if full else None,
        "selection_grid": selection_grid(table, contract),
        "sizing": sizing_table(table, contract, splits),
    }
    study_seconds = None
    if simulate > 0:
        study_started = time.perf_counter()
        shipped_z = {name: c["z"] for name, c in comparisons["vs_placebo_reference"].items()}
        for name, c in ((report["placebo_draws"] or {}).get("rows") or [{}])[0].get("tests", {}).items():
            shipped_z.setdefault(name, c["z"])  # the forecasts that are not candidate files: timid, near-constant, the leak
        report["study"] = summarise_study(run_study(simulate, draws, contract, seed=seed, jobs=jobs), contract, draws, shipped_z)
        study_seconds = time.perf_counter() - study_started
    import scipy

    report["run"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "seconds": time.perf_counter() - started, "study_seconds": study_seconds, "jobs": jobs}
    return report


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if k not in ("unit_scores", "unit_ids", "unit_clusters")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--study-worker"]:
        if len(argv) != 3:
            return 2
        job = json.loads(argv[1])
        contract = load_contract(PROBLEM / "contract.json")
        rows = [study_world(int(s), int(job["draws"]), contract) for s in job["seeds"]]
        with open(argv[2], "w", encoding="utf-8") as fh:
            json.dump(_jsonable(rows), fh)
        return 0
    ap = argparse.ArgumentParser(description="Reproduce the numbers quoted in README.md and ANSWER_KEY.md.")
    ap.add_argument("--simulate", type=int, default=0, help="number of fresh worlds for the studies (0 = skip)")
    ap.add_argument("--draws", type=int, default=20, help="equally good pairs per world, slice and kind in the gate study")
    ap.add_argument("--jobs", type=int, default=1, help="processes for the studies")
    ap.add_argument("--seed", type=int, default=STUDY_SEED, help="seed of the first fresh world; the others follow it")
    ap.add_argument("--json", default=None, help="also write the report (without unit scores) to this file")
    args = ap.parse_args(argv)
    report = build_report(args.simulate, args.draws, jobs=args.jobs, seed=args.seed)
    sys.stdout.write(render(report))
    sys.stdout.flush()
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(_jsonable(report), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
