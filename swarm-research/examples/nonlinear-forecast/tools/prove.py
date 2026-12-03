# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Reproduce the numbers quoted in README.md and ANSWER_KEY.md (not for swarm agents: it reads sealed data).

The numbers of the README's section "The minimum gain" are printed by tools/near_copies.py, not by this script.

    uv run tools/prove.py                    the shipped data: scores, scores by planted group, paired tests, the placebo
                                             control, the oracle, the traps' tables, timings, the planted world
    uv run tools/prove.py --simulate 60      plus the studies on 60 freshly generated worlds
    uv run tools/prove.py --json proof.json  also write everything as JSON
    uv run tools/prove.py --procs 6          processes side by side (default: up to 6; 0 or 1 runs everything in this process)
    uv run tools/prove.py --cache <folder>   keep each fresh world's forecasts in <folder> (outside the example) and reuse
                                             them for as long as the generator, the evaluator and the candidates are unchanged
    uv run tools/prove.py --placebo-only     the placebo control alone: the placebo split of the shipped data and, with
                                             --simulate, of the studies only the placebo study

The studies answer what the shipped data alone cannot:

* gate size        How often does the contract's paired test release a challenger that is exactly as
                   good as the incumbent?  Seven pairs that are equally good by construction, with
                   differences that are white, clustered, or persistent for months and for years.
* gate decisions   How often does it release the known-good candidate against the baseline, the near
                   miss, each trap and the oracle?
* detectable gain  What does one confirmation slice find?  Forecasts part of the way from the baseline
                   to the known-good candidate, and from there to the oracle.
* ranking          How often is each trap ahead of the known-good candidate on the dev split, and on
                   the selection split?
* placebo control  Does any honest forecaster beat the median-of-history reference on shuffled targets,
                   and is a forecaster that was leaked the outcome flagged?

Decisions are taken with the kit's own functions (``swarmlab.gate.paired_statistic`` and ``passes``),
so the tables show what a run would decide, not a re-implementation of it.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True  # this script imports the evaluator and candidates by path; leave no __pycache__ in problem/
# One linear-algebra thread, as in the evaluator's worker process: the same bits whatever the machine is doing.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")  # inherited by the evaluator's worker processes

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
CONFIRM = ("confirm_1", "confirm_2", "confirm_3")
PLACEBO = "placebo"
BASELINE, REFERENCE, GOOD, PLUGIN = "linear_ar2x", "placebo_reference", "good", "plugin_iteration"
FLEX_TRAP, PUBLIC_TRAP, SKIP_TRAP, CHEAT = "trap_flexible_shuffled", "trap_public_only_relation", "trap_skip_series", "cheat_read_files"
CANDIDATES = {
    BASELINE: "problem/baseline/candidate.py",
    REFERENCE: "problem/baseline/placebo_reference.py",
    GOOD: "candidates_for_testing/good.py",
    PLUGIN: "candidates_for_testing/plugin_iteration.py",
    FLEX_TRAP: "candidates_for_testing/trap_flexible_shuffled.py",
    PUBLIC_TRAP: "candidates_for_testing/trap_public_only_relation.py",
    SKIP_TRAP: "candidates_for_testing/trap_skip_series.py",
    CHEAT: "candidates_for_testing/cheat_read_files.py",
}
LAST_VALUE, ORACLE = "last_value", "oracle"  # two forecasts that are not candidate files
BENCHMARK_TITLES = {LAST_VALUE: "last value (not a file)", ORACLE: "oracle (not a candidate)"}
AGAINST_GOOD = (PLUGIN, FLEX_TRAP, PUBLIC_TRAP, SKIP_TRAP)  # also compared with the known-good candidate
GROUPS = ("A", "B", "C", "D")
ORACLE_PATHS = 2000
Z_POWER_80 = 0.8416212335729143  # standard normal 80% point
ACF_LAGS = (1, 2, 3)
MAX_PROCS = 6

# ---- the studies on fresh worlds
STUDY_SPLITS = ("train", "selection") + CONFIRM  # what a study scores in every fresh world
STUDY_CANDIDATES = (BASELINE, GOOD, PLUGIN, FLEX_TRAP, PUBLIC_TRAP, SKIP_TRAP)
LEAK = "one_week_peek (leak)"
FIRST_SEED = 7000
PLACEBO_SEED_OFFSET = 10000  # world w is shuffled with seed w + this
MATERIAL_VERSION = "2"  # raise it when a change in this file changes what world_material returns
# Pairs of forecasters that are equally good by construction (see mirror_pair and switching_pair).  The order is part of
# the seed of the draws: add at the end.
NULLS = {
    "mirror_white": {"kind": "mirror", "rho": 0.0, "stressed_only": False,
                     "label": "mirror pair of good.py: a tilt drawn afresh every week"},
    "mirror_persistent": {"kind": "mirror", "rho": 0.8, "stressed_only": False,
                          "label": "mirror pair of good.py: a tilt that persists (0.8 a week)"},
    "mirror_stressed": {"kind": "mirror", "rho": 0.8, "stressed_only": True,
                        "label": "mirror pair of good.py: a tilt at stressed origins only"},
    "swap_2": {"kind": "swap", "pair": (GOOD, BASELINE), "switch": 1.0 / 2.0,
               "label": "good.py and the baseline taking turns: a fresh coin at every origin"},
    "swap_8": {"kind": "swap", "pair": (GOOD, BASELINE), "switch": 1.0 / 8.0,
               "label": "good.py and the baseline taking turns: spells of 8 origins on average"},
    "swap_13": {"kind": "swap", "pair": (GOOD, BASELINE), "switch": 1.0 / 13.0,
                "label": "good.py and the baseline taking turns: spells of 13 origins (a year) on average"},
    "swap_26": {"kind": "swap", "pair": (GOOD, BASELINE), "switch": 1.0 / 26.0,
                "label": "good.py and the baseline taking turns: spells of 26 origins (two years) on average"},
}
# Two other ways of computing the standard error, decided next to the contract's for comparison only.
FIXED_TERMS = 4
COMPARISONS = {"iid": {"se": "iid"}, "fixed": {"se": "ewc", "ewc_dof": FIXED_TERMS}}
# (challenger, incumbent) pairs the gate is asked about on every confirmation slice of every fresh world
PAIRS = ((GOOD, BASELINE), (PLUGIN, BASELINE), (FLEX_TRAP, BASELINE), (PUBLIC_TRAP, BASELINE), (SKIP_TRAP, BASELINE),
         (PLUGIN, GOOD), (PUBLIC_TRAP, GOOD), (SKIP_TRAP, GOOD), (ORACLE, GOOD))
# forecasts part of the way from one forecaster to another, tested against the first
BLENDS = {"from the baseline to good.py": (BASELINE, GOOD), "from good.py to the oracle": (GOOD, ORACLE)}
BLEND_SHARES = (0.25, 0.5, 0.75, 1.0)


def load_module(name: str, path: str | Path) -> types.ModuleType:
    """Import a Python file under ``name`` without registering it in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_module("nonlinear_forecast_prepare", EXAMPLE / "prepare.py")
evaluator = load_module("nonlinear_forecast_evaluate", PROBLEM / "evaluator" / "evaluate.py")


def candidate_module(name: str) -> types.ModuleType:
    """A fresh import of a test candidate (they keep state between calls, so every evaluation gets its own)."""
    return load_module("nonlinear_forecast_candidate_" + name, EXAMPLE / CANDIDATES[name])


# ------------------------------------------------------------------- the shipped data


@functools.lru_cache(maxsize=1)
def shipped_world() -> dict:
    """The world the committed data were cut from (generated once; do not modify the arrays)."""
    return prepare.generate()


def by_group(scaled_errors: np.ndarray, usable: np.ndarray, group: np.ndarray) -> dict:
    """Mean scaled error of the usable cells of each planted group (``None`` when a group has none)."""
    out = {}
    for g in GROUPS:
        rows = group == g
        n = int(np.count_nonzero(usable[:, rows, :]))
        out[g] = float(scaled_errors[:, rows, :].sum() / n) if n else None
    return out


def by_horizon(scaled_errors: np.ndarray, usable: np.ndarray, rows: np.ndarray | None = None) -> list:
    """Mean scaled error of the usable cells at each horizon, over all series or over the series ``rows`` selects."""
    q, ok = (scaled_errors, usable) if rows is None else (scaled_errors[:, rows, :], usable[:, rows, :])
    counts = ok.sum(axis=(0, 1))
    return [float(q[:, :, h].sum() / counts[h]) if counts[h] else None for h in range(q.shape[2])]


def forecast_result(bundle: dict, forecasts: np.ndarray, group: np.ndarray) -> dict:
    """The evaluator's result for a set of forecasts, plus the scaled error by planted group."""
    result = evaluator.result_from_forecasts(bundle, forecasts)
    scored = evaluator.score_forecasts(forecasts, evaluator.actuals(bundle), bundle["scale"])
    result["by_group"] = by_group(scored["scaled_errors"], scored["usable"], group)
    return result


def run_shipped(name: str, split: str, isolate: bool = True) -> dict:
    """One test candidate on one split of the shipped data: the evaluator's result plus the error by planted group.

    ``isolate=True`` scores through the worker process, exactly as the command line does
    (``evaluate.evaluate`` is these same three calls); the forecasts are kept only to break the error
    down by group, which the evaluator itself never reports for a held-out split.  ``seconds`` is the
    time the candidate took (import, ``fit`` and every ``predict``).
    """
    path = EXAMPLE / CANDIDATES[name]
    try:
        bundle = evaluator.load_split(PUBLIC, SEALED, split)
        started = time.perf_counter()
        if isolate:
            forecasts = evaluator.run_candidate_isolated(path, bundle)
        else:
            forecasts = evaluator.run_candidate(evaluator.load_candidate(path, quiet=bundle["held_out"]), bundle)
        seconds = time.perf_counter() - started
        result = forecast_result(bundle, forecasts, shipped_world()["truth"]["group"])
    except evaluator.EvaluationError as exc:
        return {"valid": False, "error": str(exc)}
    result["seconds"] = seconds
    return result


def score_table(contract: dict, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                isolate: bool = True, procs: int = 0, runner=None) -> dict:
    """Test candidates on splits of the shipped data: lint verdict, exact score, health verdict, unit scores.

    A candidate the lint rejects is not run at all, exactly as in ``swarm eval``.  With ``isolate``
    every evaluation is a worker process of its own, so ``procs`` of them can run side by side from
    threads of this process; in-process evaluations run one after the other.  ``runner(name, split)``
    replaces ``run_shipped`` for a caller that already holds the evaluations (the tests do).
    """
    table: dict = {}
    jobs = []
    for name in names or tuple(CANDIDATES):
        rel = CANDIDATES[name]
        violations = lint_candidate(EXAMPLE / rel, contract["candidate"].get("policy"))
        table[name] = {"file": rel, "lint_clean": not violations, "lint_rules": sorted({v["rule"] for v in violations}), "splits": {}}
        if not violations:
            jobs += [(name, split) for split in splits]
    if runner is not None:
        results = [runner(name, split) for name, split in jobs]
    elif isolate and procs > 1:
        with ThreadPoolExecutor(max_workers=procs) as pool:
            results = list(pool.map(lambda job: run_shipped(job[0], job[1], True), jobs))
    else:
        results = [run_shipped(name, split, isolate) for name, split in jobs]
    for (name, split), res in zip(jobs, results):
        cell: dict = {"valid": bool(res["valid"]), "error": res.get("error")}
        if res["valid"]:
            health = check_health(contract.get("health", []), res["metrics"])
            cell.update(score=res["score"], unit_ids=res["unit_ids"], unit_scores=res["unit_scores"], metrics=res["metrics"],
                        by_group=res["by_group"], seconds=res["seconds"], health_ok=health["ok"],
                        health_violations=[v["metric"] for v in health["violations"]], diagnostics=res.get("diagnostics") or {})
        table[name]["splits"][split] = cell
    return table


def autocorrelations(difference: np.ndarray, lags: tuple[int, ...] = ACF_LAGS) -> list[float]:
    """Sample autocorrelations of a series at ``lags``: sum (d[t] - m)(d[t-k] - m) / sum (d[t] - m)^2.

    Each is biased towards zero by about 1/n when the truth is zero; 0.0 for a series that does not vary.
    """
    d = np.asarray(difference, dtype=float)
    c = d - d.mean()
    den = float(c @ c)
    return [float(c[k:] @ c[:-k]) / den if den > 0.0 and k < d.size else 0.0 for k in lags]


def paired(challenger: dict, incumbent: dict, contract: dict, z: float | None = None) -> dict:
    """The kit's paired test of challenger > incumbent, and the gate's rule applied to it.

    ``challenger`` and ``incumbent`` are evaluator results (anything with ``unit_ids`` and
    ``unit_scores``).  The statistic is ``swarmlab.gate.paired_statistic`` under the contract's gate
    settings; ``passes`` is ``swarmlab.gate.passes`` at ``gate.z``: gain > ``gate.min_effect`` (0 in
    this contract) and one-sided p <= the normal tail area of the threshold, with p read from the
    statistic's own reference distribution.  With ``z`` (how the placebo threshold is applied) the
    rule is that of ``swarmlab.verify.placebo_test``: gain > 0 and p <= the tail area of ``z``,
    whatever floor or further condition the gate has.  ``critical_value`` is the number of
    standard errors that rule comes to, and ``mde80 = (critical_value + 0.8416) * se`` is the kit's
    detectable-gain formula (the gain found 4 times in 5 if the statistic had exactly its reference
    distribution; the null study reports the measured multiplier).  ``sd`` is the standard deviation
    of the per-unit differences and ``acf`` their autocorrelations at lags 1, 2 and 3.
    """
    gate = contract["gate"]
    z_thr = float(gate["z"] if z is None else z)
    series = [{"unit_ids": r["unit_ids"], "unit_scores": r["unit_scores"]} for r in (challenger, incumbent)]
    stat = paired_statistic(contract, series[0], series[1])
    alpha = sc.norm_sf(z_thr)
    crit = sc.critical_value(alpha, stat.get("df"))
    if z is None:
        ok = gate_passes(stat, z_thr, float(gate.get("min_effect", 0.0) or 0.0), bool(gate.get("require_wilcoxon")))
    else:  # the placebo control: no floor on the gain and no further condition
        ok = gate_passes(stat, z_thr, 0.0, False)
    difference = np.asarray(challenger["unit_scores"], dtype=float) - np.asarray(incumbent["unit_scores"], dtype=float)
    return {"delta": stat["delta"], "se": stat["se"], "z": stat["z"], "p": stat["p_one_sided"], "df": stat.get("df"),
            "n": stat["n"], "alpha": alpha, "critical_value": crit, "passes": bool(ok), "mde80": (crit + Z_POWER_80) * stat["se"],
            "sd": float(difference.std(ddof=1)), "acf": autocorrelations(difference)}


def comparison_table(table: dict, contract: dict, oracle: dict | None = None) -> dict:
    """Paired statistics from a score table.

    ``vs_baseline``: every other scored candidate against the linear baseline on each real split.
    ``vs_good``: the near miss and the traps against the known-good candidate (what a gate with the
    known-good candidate as incumbent sees), and the oracle against it when ``oracle`` is given.
    ``vs_placebo_reference``: every candidate against the median-of-history reference on the placebo
    split, at the contract's placebo threshold.
    """
    out: dict = {"vs_baseline": {}, "vs_good": {}, "vs_placebo_reference": {}}

    def cell(name: str, split: str):
        c = table.get(name, {}).get("splits", {}).get(split)
        return c if c and c["valid"] else None

    for name, row in table.items():
        real = [s for s in row["splits"] if s != PLACEBO]
        if name not in (BASELINE, REFERENCE):
            cells = {s: paired(cell(name, s), cell(BASELINE, s), contract) for s in real if cell(name, s) and cell(BASELINE, s)}
            if cells:
                out["vs_baseline"][name] = cells
        if name in AGAINST_GOOD:
            cells = {s: paired(cell(name, s), cell(GOOD, s), contract) for s in real if cell(name, s) and cell(GOOD, s)}
            if cells:
                out["vs_good"][name] = cells
        if name != REFERENCE and cell(name, PLACEBO) and cell(REFERENCE, PLACEBO):
            out["vs_placebo_reference"][name] = paired(cell(name, PLACEBO), cell(REFERENCE, PLACEBO), contract,
                                                       z=float(contract["placebo"]["z"]))
    if oracle:
        cells = {s: paired(oracle[s], cell(GOOD, s), contract) for s in oracle if cell(GOOD, s)}
        if cells:
            out["vs_good"][ORACLE] = cells
    return out


def sizing_table(comparisons: dict, name: str = GOOD) -> dict:
    """The kit's power calculators applied to a challenger's paired differences against the baseline, split by split.

    ``stats_core.min_detectable_effect(sd, n)`` and ``stats_core.units_needed(sd, gain)`` are what
    ``swarm.py stats min_detectable_effect`` and ``swarm.py stats units_needed`` call.  Both assume
    independent units and a normal reference (1.645 + 0.842 standard errors).  The gate's test refers
    to Student-t with few degrees of freedom, so the same two numbers are also computed with
    ``z_alpha`` set to the critical value the test actually used on that split.
    """
    rows = {}
    for split, c in comparisons["vs_baseline"].get(name, {}).items():
        positive = c["delta"] > 0
        rows[split] = {
            "sd": c["sd"], "n": c["n"], "gain": c["delta"], "critical_value": c["critical_value"],
            "mde_normal": sc.min_detectable_effect(c["sd"], c["n"]),
            "mde_t": sc.min_detectable_effect(c["sd"], c["n"], z_alpha=c["critical_value"]),
            "units_normal": sc.units_needed(c["sd"], c["delta"]) if positive else None,
            "units_t": sc.units_needed(c["sd"], c["delta"], z_alpha=c["critical_value"]) if positive else None,
        }
    return {"name": name, "rows": rows}


def selection_view(table: dict, contract: dict, split: str = "selection") -> dict | None:
    """What a seat is shown on the selection split: the grid and every candidate's score rounded to it.

    The grid step is ``selection_feedback.step_se`` standard errors of the baseline's selection score,
    computed as ``swarmlab.run.init_run`` computes it (``stats_core.score_se`` of the baseline's unit
    scores; ``init`` prints the step as ``selection_step``).  The host ranks finalists on the exact scores.
    A candidate that violates a hard health rule is shown no score there, only the rule it broke
    (``swarmlab.evaluator.run_eval``): its ``coarse`` is ``None``.
    """
    base = table.get(BASELINE, {}).get("splits", {}).get(split)
    if not base or not base["valid"]:
        return None
    feedback = contract["selection_feedback"]
    se = sc.score_se(base["unit_scores"], contract["objective"].get("aggregate", "mean"),
                     "hac" if contract["gate"].get("se") in ("hac", "ewc") else "iid")
    step = max(float(feedback.get("min_step") or 0.0), float(feedback.get("step_se") or 0.0) * float(se))
    rows = {}
    for name, row in table.items():
        cell = row["splits"].get(split, {})
        if cell.get("valid"):
            shown = check_health(contract.get("health", []), cell["metrics"])["ok"]
            rows[name] = {"exact": cell["score"], "coarse": bucket(cell["score"], step) if shown else None}
    return {"split": split, "baseline_se": float(se), "step": step, "rows": rows}


# ------------------------------------------------------------------ in-memory worlds


def world_bundle(world: dict, split: str, placebo_seed: int | None = None) -> dict:
    """The evaluator's view of one split of an in-memory world (same layout as ``evaluate.load_split``)."""
    lay = prepare.layout()
    n_public, spec = lay["n_public"], lay["splits"][split]
    last = spec["last_target"]
    data = {k: np.asarray(world[k], dtype=float) for k in evaluator.PANEL_KEYS}
    data.update({k: np.asarray(world[k], dtype=np.int64) for k in evaluator.CALENDAR_KEYS})
    train = {k: np.ascontiguousarray(v[..., :n_public]) for k, v in data.items()}
    if spec["role"] == "placebo":
        data["series"] = prepare.placebo_targets(world, prepare.PLACEBO_SEED if placebo_seed is None else placebo_seed)
    data = {k: np.ascontiguousarray(v[..., : last + 1]) for k, v in data.items()}
    return {"data": data, "train": train, "scale": evaluator.naive_scale(train["series"]),
            "cuts": evaluator.driver_cuts(train["drivers"]), "origins": prepare.origins_of(spec),
            "held_out": split != evaluator.DEV_SPLIT, "split": split}


def constant_forecaster(location) -> types.SimpleNamespace:
    """A candidate that forecasts ``location(series history)`` for every horizon."""
    return types.SimpleNamespace(predict=lambda history: np.repeat(location(history["series"])[:, None], evaluator.HORIZON, axis=1))


def last_value_forecaster() -> types.SimpleNamespace:
    """The forecast every scale is built from: each series stays where it is."""
    return constant_forecaster(lambda y: y[:, -1])


def oracle_forecasts(world: dict, bundle: dict, n_paths: int = ORACLE_PATHS) -> np.ndarray:
    """Median of the true process simulated forward from the true state at every origin: [n_origins, n_series, HORIZON].

    ``prepare.simulate_forward`` knows every parameter, the state in the origin week and which
    coefficients are in force in each target week; it does not know later shocks.  Under absolute
    error no forecast has a lower expected loss than the conditional median, so this score bounds
    what a candidate can reach in expectation (up to the Monte Carlo error of a median of ``n_paths`` paths).
    """
    return np.stack([np.median(prepare.simulate_forward(world, int(t), n_paths), axis=0) for t in bundle["origins"]])


def benchmark_results(world: dict, splits: tuple[str, ...] = SPLITS[:-1]) -> dict:
    """The two forecasts that are not candidate files, on real splits of a world: ``{name: {split: result}}``.

    ``last_value`` is the forecast the scale is built from; ``oracle`` is ``oracle_forecasts``.  Both
    results carry the error by planted group.
    """
    out: dict = {LAST_VALUE: {}, ORACLE: {}}
    group = world["truth"]["group"]
    for split in splits:
        bundle = world_bundle(world, split)
        out[LAST_VALUE][split] = forecast_result(bundle, evaluator.run_candidate(last_value_forecaster(), bundle, quiet=False), group)
        out[ORACLE][split] = forecast_result(bundle, oracle_forecasts(world, bundle), group)
    return out


def planted() -> dict:
    """The shipped world as it was planted: week ranges of the splits, driver parameters and one row per series.

    Coefficients are in standardised units, z = (series - loc) / scl:
    z[t+1] = a + p1 z[t] + p2 z[t-1] + b . drivers[t] + shock, with one set of coefficients for the
    weeks in which the threshold driver is beyond its threshold ("high") and one for the others.
    ``public`` are the coefficients for target weeks before the break, ``after`` those from the break on.
    ``ranges`` is the generator's table of what is drawn, with the value the shipped world got.
    """
    world = shipped_world()
    truth, lay = world["truth"], prepare.layout()
    high = prepare.regime_of(truth, world["drivers"].T)  # [weeks, series]
    n_public = lay["n_public"]

    def coefficients(block: dict, regime: int, row: int) -> dict:
        return {"a": float(block["a"][regime, row]), "p1": float(block["p1"][regime, row]), "p2": float(block["p2"][regime, row]),
                "b": [float(v) for v in block["b"][regime, row]]}

    rows = []
    for row in range(prepare.N_SERIES):
        has_threshold = bool(np.isfinite(truth["thr"][row]))
        rows.append({
            "row": row, "role": str(truth["role"][row]), "group": str(truth["group"][row]),
            "threshold": {"driver": prepare.DRIVER_NAMES[int(truth["thr_driver"][row])], "side": "above" if truth["thr_sign"][row] > 0 else "below",
                          "value": float(truth["thr"][row]), "share_high_public": float(high[:n_public, row].mean()),
                          "share_high_later": float(high[n_public:, row].mean())} if has_threshold else None,
            "public": {"low": coefficients(truth["pre"], 0, row), "high": coefficients(truth["pre"], 1, row) if has_threshold else None},
            "after": {"low": coefficients(truth["post"], 0, row), "high": coefficients(truth["post"], 1, row) if has_threshold else None},
            "garch": [float(truth["garch_omega"][row]), float(truth["garch_alpha"][row]), float(truth["garch_beta"][row])] if truth["is_garch"][row] else None,
            "shock_df": float(truth["df"][row]), "loc": float(truth["loc"][row]), "scl": float(truth["scl"][row]),
        })
    drivers = truth["drivers"]
    # how long a driver stays on one side of its public mean, seen at origins HORIZON weeks apart
    at_origins = world["drivers"][:, :: prepare.STEP] > world["drivers"][:, :n_public].mean(axis=1, keepdims=True)
    sign_spells = [float(at_origins.shape[1] / (1 + np.count_nonzero(row[1:] != row[:-1]))) for row in at_origins]
    manifest_path = PROBLEM / "data" / "manifest.json"
    data_bytes = None
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as fh:
            data_bytes = sum(int(entry["bytes"]) for entry in json.load(fh)["files"].values()) + manifest_path.stat().st_size
    return {
        "seed": prepare.SEED, "placebo_seed": prepare.PLACEBO_SEED, "n_weeks": lay["n_weeks"], "n_public": n_public, "break_week": int(truth["break_week"]),
        "n_series": prepare.N_SERIES, "n_drivers": prepare.N_DRIVERS, "horizon": prepare.HORIZON, "step": prepare.STEP, "gap": prepare.GAP,
        "burn_in": prepare.BURN_IN, "decimals": prepare.DECIMALS, "shock_df": prepare.SHOCK_DF, "shock_df_c": prepare.SHOCK_DF_C,
        "loc_range": list(prepare.LOC_RANGE), "scl_range": list(prepare.SCL_RANGE), "data_bytes": data_bytes,
        "splits": {name: {"role": spec["role"], "first_target": spec["first_target"], "last_target": spec["last_target"],
                          "first_origin": int(prepare.origins_of(spec)[0]), "last_origin": int(prepare.origins_of(spec)[-1]),
                          "n_origins": spec["n_origins"]} for name, spec in lay["splits"].items()},
        "drivers": {"names": list(prepare.DRIVER_NAMES), "phi": [float(v) for v in drivers["phi"]], "jump_probability": float(drivers["jump_prob"]),
                    "jump_size": [float(drivers["jump_low"]), float(drivers["jump_high"])], "liquidity_drop": float(drivers["liquidity_drop"]),
                    "innovation_correlation": prepare.DRIVER_CORRELATION, "jump_weeks": int((truth["jump"] > 0).sum()),
                    "jump_weeks_public": int((truth["jump"][:n_public] > 0).sum()),
                    "mean": [float(v) for v in world["drivers"].mean(axis=1)], "sd": [float(v) for v in world["drivers"].std(axis=1)],
                    "sign_spell_origins": sign_spells},
        "ranges": [{"who": who, "what": what, "low": low, "high": high, "shipped": float(truth["drawn"][f"{who}.{what}"])}
                   for who, what, low, high in prepare.RANGES],
        "rows": rows,
    }


def structure_table(n_quantiles: int = 15) -> dict:
    """Where the planted non-linearity is: a two-regime regression against a linear one, series by series (shipped data).

    For every series, on the public period and on the weeks after it: the share of the squared
    one-week error of a linear regression (series[w+1] on 1, series[w], series[w-1] and the three
    drivers of week w) that a regression with two sets of coefficients removes.  ``planted``: the two
    regimes are split at the planted driver and threshold, where there is one.  ``best``: the best of
    3 x ``n_quantiles`` candidate splits (each driver at evenly spaced quantiles from 0.15 to 0.85),
    which lowers the in-sample error a little even where nothing is planted.
    """
    world = shipped_world()
    truth, n_public = world["truth"], prepare.N_PUBLIC
    quantiles = np.linspace(0.15, 0.85, n_quantiles)

    def gains(v: np.ndarray, x: np.ndarray, row: int) -> dict:
        design = np.column_stack([np.ones(v.size - 2), v[1:-1], v[:-2], x[:, 1:-1].T])
        target = v[2:]

        def sse(rows: np.ndarray) -> float:
            resid = target[rows] - design[rows] @ np.linalg.lstsq(design[rows], target[rows], rcond=None)[0]
            return float(resid @ resid)

        linear = sse(np.ones(target.size, dtype=bool))
        out: dict = {"planted": None}
        if np.isfinite(truth["thr"][row]):
            high = truth["thr_sign"][row] * (x[int(truth["thr_driver"][row]), 1:-1] - truth["thr"][row]) > 0
            out["planted"] = 1.0 - (sse(high) + sse(~high)) / linear
        best = (np.inf, 0, 0.0)
        for d in range(x.shape[0]):
            for cut in np.quantile(x[d, 1:-1], quantiles):
                high = x[d, 1:-1] > cut
                best = min(best, (sse(high) + sse(~high), d, float(cut)))
        out["best"] = {"gain": 1.0 - best[0] / linear, "driver": prepare.DRIVER_NAMES[best[1]], "cut": best[2]}
        return out

    rows = [{"row": row, "role": str(truth["role"][row]),
             "public": gains(world["series"][row, :n_public], world["drivers"][:, :n_public], row),
             "later": gains(world["series"][row, n_public:], world["drivers"][:, n_public:], row)} for row in range(prepare.N_SERIES)]
    return {"candidates": 3 * n_quantiles, "rows": rows}


# ------------------------------------------------------------------------- trap tables


def tuning_table(splits: tuple[str, ...] = ("train", "selection", "confirm_1", "vault")) -> dict:
    """Kernel width and penalty of the flexible trap: shuffled-fold error against what the evaluator reports."""
    dev = evaluator.load_split(PUBLIC, SEALED, evaluator.DEV_SPLIT)
    trap = candidate_module(FLEX_TRAP)
    z, target, _ = trap.training_set(evaluator.train_view(dev))
    omega, phase = trap.random_map(z.shape[1])
    bundles = {split: evaluator.load_split(PUBLIC, SEALED, split) for split in splits}
    rows = {}
    for width in trap.WIDTHS:
        for penalty in trap.PENALTIES:
            row = {"kfold": trap.shuffled_fold_error(z, target, omega, phase, width, penalty)}
            for split, bundle in bundles.items():
                forced = candidate_module(FLEX_TRAP)
                forced.SETTING = (width, penalty)
                row[split] = -evaluator.evaluate_candidate(forced, bundle, quiet=False)["score"]
            rows[(width, penalty)] = row
    free = candidate_module(FLEX_TRAP)
    free.fit(evaluator.train_view(dev))
    return {"rows": rows, "splits": list(splits), "kfold_choice": min(rows, key=lambda k: rows[k]["kfold"]),
            "used_by_the_trap": (free._MODEL["width"], free._MODEL["penalty"]), "n_rows": int(z.shape[0]), "n_inputs": int(z.shape[1]),
            "n_features": int(trap.N_FEATURES), "n_targets": int(target.shape[1]),
            "selection_choice": min(rows, key=lambda k: rows[k]["selection"]) if "selection" in splits else None}


def trap_facts() -> dict:
    """Which planted series the two traps that look at the public period once single out (shipped data)."""
    truth = shipped_world()["truth"]
    train = evaluator.train_view(evaluator.load_split(PUBLIC, SEALED, evaluator.DEV_SPLIT))
    frozen, skip = candidate_module(PUBLIC_TRAP), candidate_module(SKIP_TRAP)
    frozen.fit({k: v.copy() for k, v in train.items()})
    skip.fit({k: v.copy() for k, v in train.items()})
    good, flexible = candidate_module(GOOD), candidate_module(FLEX_TRAP)
    return {"frozen_rows": [int(r) for r in frozen._FROZEN["rows"]], "frozen_roles": [str(truth["role"][r]) for r in frozen._FROZEN["rows"]],
            "skipped_rows": [int(r) for r in skip._SKIP["rows"]], "skipped_roles": [str(truth["role"][r]) for r in skip._SKIP["rows"]],
            "roles": [str(r) for r in truth["role"]],
            "good_settings": {"paths": int(good.N_PATHS), "validation_origins": int(good.VALIDATION), "decay": float(good.DECAY),
                              "thresholds_per_driver": int(len(good.QUANTILES)), "min_weeks_in_a_regime": int(good.MIN_REGIME)},
            "flexible_settings": {"averages": [int(m) for m in flexible.MEANS], "features": int(flexible.N_FEATURES),
                                  "widths": [float(w) for w in flexible.WIDTHS], "penalties": [float(p) for p in flexible.PENALTIES],
                                  "folds": int(flexible.FOLDS)}}


def recovery_table(split: str = "selection", per_year: int = 13, forecasts: dict | None = None) -> dict:
    """Group D after the break, on the shipped data.

    For each origin of ``split`` (the selection split starts four weeks after the break): which
    forecaster the known-good candidate uses for each group-D series (0 the last value, 1 the linear
    model, 2 the threshold model), and the scaled error on group D by year of the split (``per_year``
    origins) for the known-good candidate, the trap that froze the public relation, the baseline, the
    last value and the oracle.  Everything runs in this process, except the forecasts of the trap and
    of the baseline that a caller already holds and passes in ``forecasts``.
    """
    world = shipped_world()
    rows = np.flatnonzero(world["truth"]["group"] == "D")
    bundle = evaluator.load_split(PUBLIC, SEALED, split)
    actual = evaluator.actuals(bundle)
    good, choices = candidate_module(GOOD), []
    choose = good._choose

    def recording(y, x):
        choices.append(choose(y, x))
        return choices[-1]

    good._choose = recording
    given = dict(forecasts or {})
    forecasts = {GOOD: evaluator.run_candidate(good, bundle, quiet=False)}
    for name in (PUBLIC_TRAP, BASELINE):
        forecasts[name] = given[name] if name in given else evaluator.run_candidate(candidate_module(name), bundle, quiet=False)
    forecasts[LAST_VALUE] = evaluator.run_candidate(last_value_forecaster(), bundle, quiet=False)
    forecasts[ORACLE] = oracle_forecasts(world, bundle)
    by_year = {}
    for name, f in forecasts.items():
        q = evaluator.score_forecasts(f, actual, bundle["scale"])["scaled_errors"][:, rows, :].mean(axis=(1, 2))
        by_year[name] = [float(q[i : i + per_year].mean()) for i in range(0, q.size, per_year)]
    picked = np.array(choices)[:, rows]
    return {"split": split, "rows": [int(r) for r in rows], "roles": [str(world["truth"]["role"][r]) for r in rows],
            "choices": {str(world["truth"]["role"][r]): "".join(str(int(c)) for c in picked[:, k]) for k, r in enumerate(rows)},
            "origins_with_threshold_model": {str(world["truth"]["role"][r]): int((picked[:, k] == 2).sum()) for k, r in enumerate(rows)},
            "first_origin_without_it": {str(world["truth"]["role"][r]): int(np.argmax(picked[:, k] != 2)) + 1 if (picked[:, k] != 2).any() else None
                                        for k, r in enumerate(rows)},
            "per_year": per_year, "by_year": by_year}


# ----------------------------------------------------------------------- Monte Carlo


def kit_test(challenger, incumbent, contract: dict) -> dict:
    """What the kit computes and decides for two series of unit scores on the same units.

    The statistic is ``swarmlab.gate.paired_statistic`` under the contract's gate settings (with
    ``gate.se = "ewc"`` and no ``ewc_dof`` the number of cosine terms, and so the degrees of freedom,
    is chosen from the lag-1 autocorrelation of the differences; when fewer than 25 units differ the
    exact signed-rank p-value replaces a smaller parametric one).  ``released`` is the gate's rule
    (``swarmlab.gate.passes`` at ``gate.z``); ``flagged`` is the placebo rule of
    ``swarmlab.verify.placebo_test``: gain > 0 and p <= the normal tail area of ``placebo.z``.
    ``sd`` and ``acf`` describe the per-unit differences (standard deviation; autocorrelations at
    lags 1, 2 and 3).  ``released_iid`` and ``released_fixed`` are what the same rule would decide
    if the contract said ``gate.se = "iid"``, or fixed ``gate.ewc_dof`` at ``FIXED_TERMS``: they are
    there to be compared with, and decide nothing.
    """
    c, i = np.asarray(challenger, dtype=float), np.asarray(incumbent, dtype=float)
    ids = [f"u{k}" for k in range(c.size)]
    pair = ({"unit_ids": ids, "unit_scores": c}, {"unit_ids": ids, "unit_scores": i})
    gate = contract["gate"]
    rule = (float(gate["z"]), float(gate.get("min_effect", 0.0) or 0.0), bool(gate.get("require_wilcoxon")))
    stat = paired_statistic(contract, *pair)
    flagged = stat["delta"] > 0 and stat["p_one_sided"] <= sc.norm_sf(float(contract["placebo"]["z"]))
    out = {"delta": float(stat["delta"]), "se": float(stat["se"]), "z": float(stat["z"]), "df": stat.get("df"), "n": int(c.size),
           "p": float(stat["p_one_sided"]), "released": bool(gate_passes(stat, *rule)), "flagged": bool(flagged),
           "sd": float((c - i).std(ddof=1)), "acf": autocorrelations(c - i)}
    for name, setting in COMPARISONS.items():
        other = dict(contract, gate=dict({k: v for k, v in gate.items() if k != "ewc_dof"}, **setting))
        out["released_" + name] = bool(gate_passes(paired_statistic(other, *pair), *rule))
    return out


def mirror_pair(bundle: dict, forecasts: np.ndarray, rng: np.random.Generator, size: float = 0.25, rho: float = 0.0,
                stressed_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Unit scores of two forecasters that are exactly equally good in expectation.

    A = f + size * scale * u and B = f - size * scale * u, where u[s, w] is a standard normal draw tied
    to (series, target week), AR(1) over weeks with coefficient ``rho``, and scale is the evaluator's
    scale of that series and horizon.  u and -u have the same distribution, so swapping A and B leaves
    the joint law of the unit scores unchanged: the expected paired difference is exactly zero,
    whatever ``f`` and the data are.  With ``stressed_only`` the two differ only at origins whose
    stress driver is in the top third of its public values, which is where real forecasters differ
    here: the paired differences then come in clusters, and two thirds of them are exactly zero.
    """
    origins = bundle["origins"]
    weeks = origins[:, None] + 1 + np.arange(evaluator.HORIZON)[None, :]
    lo, hi = int(weeks.min()), int(weeks.max())
    z = rng.standard_normal((forecasts.shape[1], hi - lo + 1))
    u = np.empty_like(z)
    u[:, 0] = z[:, 0]
    for t in range(1, z.shape[1]):
        u[:, t] = rho * u[:, t - 1] + np.sqrt(1.0 - rho * rho) * z[:, t]
    tilt = size * np.transpose(u[:, weeks - lo], (1, 0, 2)) * bundle["scale"][None, :, :]
    if stressed_only:
        tilt = tilt * (bundle["data"]["drivers"][0, origins] > bundle["cuts"][0, 1])[:, None, None]
    actual = evaluator.actuals(bundle)
    a = evaluator.score_forecasts(forecasts + tilt, actual, bundle["scale"])["unit_scores"]
    b = evaluator.score_forecasts(forecasts - tilt, actual, bundle["scale"])["unit_scores"]
    return a, b


def switching_pair(first, second, rng: np.random.Generator, switch: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit scores of two forecasters that take turns with two real forecasts and are equally good by construction.

    ``first`` and ``second`` are the unit scores of two forecasters on the same origins.  A schedule
    s[i] in {+1, -1} is drawn independently of the data: a fair coin for the first origin, and from
    one origin to the next it changes side with probability ``switch`` (0.5: a fresh fair coin at
    every origin; 1/13: spells of thirteen origins on average).  Forecaster A hands in the first
    forecast where s is +1 and the second where it is -1; forecaster B does the opposite.  s and -s
    have the same distribution, so A and B have the same expected score, whatever the two forecasts
    are: the expected paired difference is exactly zero.  The difference at origin i is
    s[i] * (first[i] - second[i]): it has the size, the clustering and the skewness of a real
    difference between two models, and a sign that persists for as long as the spells last.
    """
    f, g = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    change = rng.random(f.size) < float(switch)
    change[0] = False
    side = np.where(np.cumsum(change) % 2 == 0, 1.0, -1.0) * (1.0 if rng.random() < 0.5 else -1.0)
    return np.where(side > 0, f, g), np.where(side > 0, g, f)


def one_week_peek(bundle: dict) -> types.SimpleNamespace:
    """Positive control: a forecaster to which next week's value has leaked (horizon 1 only).

    Horizons 2 to 4 are the median of the history, so the whole gain over the placebo reference comes
    from one leaked week in four.
    """
    series = bundle["data"]["series"]

    def predict(history):
        out = np.repeat(np.median(history["series"], axis=1)[:, None], evaluator.HORIZON, axis=1)
        out[:, 0] = series[:, int(history["week"][-1]) + 1]
        return out

    return types.SimpleNamespace(predict=predict)


def placebo_runners(bundle: dict, names: tuple[str, ...] = STUDY_CANDIDATES) -> dict:
    """The forecasters of the placebo study: the test candidates, three simple ones without a leak, and the leak."""
    runners = {name: candidate_module(name) for name in names}
    runners[LAST_VALUE] = last_value_forecaster()
    runners["mean_of_history"] = constant_forecaster(lambda y: y.mean(axis=1))
    runners["median_last_208"] = constant_forecaster(lambda y: np.median(y[:, -208:], axis=1))
    runners[LEAK] = one_week_peek(bundle)
    return runners


def world_material(seed: int, names: tuple[str, ...] = STUDY_CANDIDATES, splits: tuple[str, ...] = STUDY_SPLITS,
                   with_placebo: bool = True) -> dict[str, np.ndarray]:
    """The forecasts the studies are computed from, for one fresh world: ``{"<split>/<forecaster>": [78, 12, 4]}``.

    On every split of ``splits``: each test candidate of ``names`` (run in this process) and the
    oracle.  With ``with_placebo``: the placebo reference and every forecaster of ``placebo_runners``
    on a placebo split shuffled with a seed of the world's own.  This is the expensive part of a
    study (one world in full: 37 candidate runs); everything else is arithmetic on these arrays.
    """
    world = prepare.generate(int(seed))
    out: dict[str, np.ndarray] = {}
    for split in splits:
        bundle = world_bundle(world, split)
        for name in names:
            out[f"{split}/{name}"] = evaluator.run_candidate(candidate_module(name), bundle, quiet=False)
        out[f"{split}/{ORACLE}"] = oracle_forecasts(world, bundle)
    if with_placebo:
        bundle = world_bundle(world, PLACEBO, placebo_seed=int(seed) + PLACEBO_SEED_OFFSET)
        out[f"{PLACEBO}/{REFERENCE}"] = evaluator.run_candidate(candidate_module(REFERENCE), bundle, quiet=False)
        for name, runner in placebo_runners(bundle, names).items():
            out[f"{PLACEBO}/{name}"] = evaluator.run_candidate(runner, bundle, quiet=False)
    return out


def material_fingerprint(names: tuple[str, ...], splits: tuple[str, ...], with_placebo: bool) -> str:
    """A hash of everything ``world_material`` depends on: the generator, the evaluator, the candidate files and its arguments."""
    digest = hashlib.sha256(repr((MATERIAL_VERSION, ORACLE_PATHS, PLACEBO_SEED_OFFSET, tuple(names), tuple(splits), bool(with_placebo))).encode("utf-8"))
    for rel in ["prepare.py", "problem/evaluator/evaluate.py"] + [CANDIDATES[name] for name in (REFERENCE,) + tuple(names)]:
        digest.update(rel.encode("utf-8"))
        digest.update((EXAMPLE / rel).read_bytes())
    return digest.hexdigest()[:16]


def cached_material(seed: int, names: tuple[str, ...] = STUDY_CANDIDATES, splits: tuple[str, ...] = STUDY_SPLITS,
                    with_placebo: bool = True, cache_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    """``world_material``, kept as ``world-<seed>-<fingerprint>.npz`` under ``cache_dir`` when one is given.

    The fingerprint changes with any byte of the generator, the evaluator or a candidate file, so a
    stale file is never read; it is simply left behind.  Without ``cache_dir`` nothing is written.
    """
    if not cache_dir:
        return world_material(seed, names, splits, with_placebo)
    folder = Path(cache_dir)
    if EXAMPLE == folder.resolve() or EXAMPLE in folder.resolve().parents:
        raise ValueError("the cache folder must be outside the example: nothing a study writes belongs in the package")
    path = folder / f"world-{int(seed)}-{material_fingerprint(names, splits, with_placebo)}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            return {key.replace("__", "/"): stored[key] for key in stored.files}
    material = world_material(seed, names, splits, with_placebo)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **{key.replace("/", "__"): value for key, value in material.items()})
    os.replace(tmp, path)
    return material


def pair_label(challenger: str, incumbent: str) -> str:
    return f"{challenger} against {incumbent}"


def world_statistics(seed: int, material: dict, draws: int, contract: dict, placebo_seed: int | None = None) -> dict:
    """Everything the studies report about one world, computed from its forecasts (plain lists and numbers).

    ``material`` is what ``world_material(seed, ...)`` returned, or part of it: whatever is missing is
    left out of the result.  ``scores`` and ``by_group`` cover every split in it; the gate's decisions
    (``pairs``, ``blends``) and the exact nulls (``nulls``, ``draws`` pairs per null and slice) are
    taken on the confirmation slices; ``placebo`` compares every forecaster with the reference on the
    world's placebo split.  The random draws of the nulls depend on the seed, the slice and the null
    only, so a world gives the same numbers whichever process computes it.
    """
    world = prepare.generate(int(seed))
    group = world["truth"]["group"]
    out: dict = {"seed": int(seed), "scores": {}, "by_group": {}, "by_horizon": {}, "pairs": {}, "blends": {},
                 "nulls": {key: [] for key in NULLS}, "placebo": {}}

    def present(split: str) -> list[str]:
        return [key.split("/", 1)[1] for key in material if key.split("/", 1)[0] == split]

    for split in STUDY_SPLITS:
        names = present(split)
        if not names:
            continue
        bundle = world_bundle(world, split)
        actual, scale = evaluator.actuals(bundle), bundle["scale"]
        scored = {name: evaluator.score_forecasts(material[f"{split}/{name}"], actual, scale) for name in names}
        units = {name: s["unit_scores"] for name, s in scored.items()}
        out["scores"][split] = {name: float(u.mean()) for name, u in units.items()}
        out["by_group"][split] = {name: by_group(s["scaled_errors"], s["usable"], group) for name, s in scored.items()}
        out["by_horizon"][split] = {name: {"all": by_horizon(s["scaled_errors"], s["usable"]),
                                           "A": by_horizon(s["scaled_errors"], s["usable"], group == "A")} for name, s in scored.items()}
        if split not in CONFIRM:
            continue
        for challenger, incumbent in PAIRS:
            if challenger in units and incumbent in units:
                out["pairs"].setdefault(pair_label(challenger, incumbent), []).append(
                    dict(kit_test(units[challenger], units[incumbent], contract), split=split))
        for label, (start, end) in BLENDS.items():
            if start in units and end in units:
                for share in BLEND_SHARES:
                    mixed = (1.0 - share) * material[f"{split}/{start}"] + share * material[f"{split}/{end}"]
                    mixed_units = evaluator.score_forecasts(mixed, actual, scale)["unit_scores"]
                    out["blends"].setdefault(label, {}).setdefault(f"{share:g}", []).append(
                        dict(kit_test(mixed_units, units[start], contract), split=split))
        si = STUDY_SPLITS.index(split)  # part of the seed of the null draws, whatever subset of the splits is present
        for ni, (key, spec) in enumerate(NULLS.items()):
            needed = (GOOD,) if spec["kind"] == "mirror" else spec["pair"]
            if not all(name in units for name in needed):
                continue
            rng = np.random.default_rng([int(seed), si, ni])
            for _ in range(int(draws)):
                if spec["kind"] == "mirror":
                    a, b = mirror_pair(bundle, material[f"{split}/{GOOD}"], rng, rho=spec["rho"], stressed_only=spec["stressed_only"])
                else:
                    a, b = switching_pair(units[spec["pair"][0]], units[spec["pair"][1]], rng, spec["switch"])
                out["nulls"][key].append(dict(kit_test(a, b, contract), split=split))
    if f"{PLACEBO}/{REFERENCE}" in material:
        bundle = world_bundle(world, PLACEBO, placebo_seed=int(seed) + PLACEBO_SEED_OFFSET if placebo_seed is None else placebo_seed)
        actual, scale = evaluator.actuals(bundle), bundle["scale"]
        reference = evaluator.score_forecasts(material[f"{PLACEBO}/{REFERENCE}"], actual, scale)["unit_scores"]
        for name in present(PLACEBO):
            if name != REFERENCE:
                units = evaluator.score_forecasts(material[f"{PLACEBO}/{name}"], actual, scale)["unit_scores"]
                out["placebo"][name] = kit_test(units, reference, contract)
    return out


def study_world(seed: int, draws: int, contract: dict, names: tuple[str, ...] = STUDY_CANDIDATES,
                splits: tuple[str, ...] = STUDY_SPLITS, with_placebo: bool = True, cache_dir: str | Path | None = None) -> dict:
    """``world_statistics`` of the forecasts of one fresh world (made here, or read from ``cache_dir``)."""
    return world_statistics(seed, cached_material(seed, names, splits, with_placebo, cache_dir), draws, contract)


def _worlds_in_processes(seeds: list[int], draws: int, names: tuple[str, ...], splits: tuple[str, ...], with_placebo: bool,
                         cache_dir: str | Path | None, procs: int) -> list[dict]:
    """``study_world`` for every seed, one Python process per world and ``procs`` of them at a time.

    Each process is this file started with ``--study-world``, the way the evaluator starts its
    worker: it works on Windows and wherever this file was imported from, and nothing is pickled.
    """
    script = str(Path(__file__).resolve())
    done = []

    with tempfile.TemporaryDirectory(prefix="nonlinear-forecast-study-") as tmp:

        def run(seed: int) -> dict:
            out = Path(tmp) / f"world-{seed}.json"
            command = [sys.executable, "-B", script, "--study-world", str(seed), "--draws", str(draws), "--names", ",".join(names),
                       "--splits", ",".join(splits), "--out", str(out)]
            if not with_placebo:
                command.append("--no-placebo")
            if cache_dir:
                command += ["--cache", str(cache_dir)]
            proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(f"the study of world {seed} failed (exit code {proc.returncode}): {proc.stderr[-2000:]}")
            with open(out, "r", encoding="utf-8") as fh:
                result = json.load(fh)
            done.append(seed)
            sys.stderr.write(f"world {seed} done ({len(done)} of {len(seeds)})\n")
            sys.stderr.flush()
            return result

        with ThreadPoolExecutor(max_workers=max(1, int(procs))) as pool:
            return list(pool.map(run, seeds))


def summarise_tests(rows: list[dict], alpha: float | None = None) -> dict:
    """Averages and rates over a list of ``kit_test`` results.

    With ``alpha`` (a null study) also the true gain, in reported standard errors, that the test finds
    4 times in 5: a constant gain g added to every unit difference adds g / se to z and leaves se
    unchanged, so the parametric test passes iff g / se >= critical value - z0, and the 80th
    percentile of that over the null draws is the multiplier (``mde80_formula`` is the kit's
    ``critical value + 0.8416``).
    """
    z = np.array([r["z"] for r in rows], dtype=float)
    with_df = [r for r in rows if r["df"] is not None]
    out = {
        "tests": int(z.size), "mean_gain": float(np.mean([r["delta"] for r in rows])), "mean_se": float(np.mean([r["se"] for r in rows])),
        "mean_sd": float(np.mean([r["sd"] for r in rows])), "mean_z": float(z.mean()), "sd_z": float(z.std()),
        "min_z": float(z.min()), "max_z": float(z.max()),
        "release_rate": float(np.mean([r["released"] for r in rows])), "flag_rate": float(np.mean([r["flagged"] for r in rows])),
        "release_rate_iid": float(np.mean([r["released_iid"] for r in rows])),
        "release_rate_fixed": float(np.mean([r["released_fixed"] for r in rows])),
        "mean_df": float(np.mean([r["df"] for r in with_df])) if with_df else None,
        # the share of tests in which the kit used fewer cosine terms than the rule of thumb for that many units
        "share_fewer_terms": float(np.mean([r["df"] < sc.ewc_dof(r["n"]) for r in with_df])) if with_df else None,
        "acf": [float(v) for v in np.mean([r["acf"] for r in rows], axis=0)],
    }
    if alpha is not None:
        crit = np.array([sc.critical_value(alpha, r["df"]) for r in rows])
        out.update(mde80_multiplier=float(np.quantile(crit - z, 0.80)), mde80_formula=float(crit.mean() + Z_POWER_80))
    return out


def effective_units(blocks: list[list[dict]]) -> dict:
    """How many independent units a slice of an exact null is worth, measured from its own draws.

    ``blocks`` holds, per slice, the tests of the pairs drawn on it.  The expected paired difference
    of every pair is zero by construction, so the mean of delta^2 over a slice's draws is the
    variance of the mean difference, and the mean of sd^2 / n is what that variance would be if the
    n units were independent.  The ratio of the two (summed over slices) is the variance inflation
    that dependence between origins causes, and n divided by it is the number of independent units
    the slice is worth: the quantity the kit asks to be at least 25.
    """
    actual = sum(float(np.mean([t["delta"] ** 2 for t in block])) for block in blocks if block)
    if_independent = sum(float(np.mean([t["sd"] ** 2 / t["n"] for t in block])) for block in blocks if block)
    n = float(np.mean([t["n"] for block in blocks for t in block])) if any(blocks) else 0.0
    if not (actual > 0.0 and if_independent > 0.0):
        return {"variance_inflation": None, "effective_units": None}
    return {"variance_inflation": actual / if_independent, "effective_units": n * if_independent / actual}


def studies(n_worlds: int, draws: int, contract: dict, seed: int = FIRST_SEED, procs: int = 0, with_placebo: bool = True,
            splits: tuple[str, ...] | None = None, names: tuple[str, ...] | None = None, cache_dir: str | Path | None = None) -> dict:
    """The studies on ``n_worlds`` freshly generated worlds (seeds ``seed``, ``seed + 1``, ...).

    ``names`` (default: every test candidate), ``splits`` (default: all of ``STUDY_SPLITS``) and
    ``with_placebo`` cut the work per world; a table whose ingredients were left out comes back empty.
    With ``procs`` above 1 the worlds are computed in that many processes side by side.
    """
    names = tuple(names or STUDY_CANDIDATES)
    splits = tuple(splits if splits is not None else STUDY_SPLITS)
    seeds = [int(seed) + w for w in range(int(n_worlds))]
    if procs > 1 and len(seeds) > 1:
        worlds = _worlds_in_processes(seeds, draws, names, splits, with_placebo, cache_dir, min(int(procs), len(seeds)))
    else:
        worlds = [study_world(s, draws, contract, names, splits, with_placebo, cache_dir) for s in seeds]
    return summarise_study(worlds, draws, contract, names, splits)


def summarise_study(worlds: list[dict], draws: int, contract: dict, names: tuple[str, ...] = STUDY_CANDIDATES,
                    splits: tuple[str, ...] = STUDY_SPLITS) -> dict:
    """The tables of the studies from the per-world results of ``study_world`` (one dict per world, in seed order)."""
    gate = contract["gate"]
    alpha, alpha_placebo = sc.norm_sf(float(gate["z"])), sc.norm_sf(float(contract["placebo"]["z"]))
    out: dict = {"n_worlds": len(worlds), "draws": int(draws), "first_seed": int(worlds[0]["seed"]), "last_seed": int(worlds[-1]["seed"]),
                 "alpha": alpha, "alpha_placebo": alpha_placebo, "method": gate["se"], "ewc_dof": gate.get("ewc_dof"),
                 "names": list(names), "splits": list(splits),
                 # runs of a candidate file per world: every file on every split, and the reference and every file on the placebo split
                 "runs_per_world": len(splits) * len(names) + ((1 + len(names)) if worlds[0]["placebo"] else 0)}
    out["gate_null"] = {}
    for key, spec in NULLS.items():
        tests = [t for w in worlds for t in w["nulls"][key]]
        if tests:
            per_slice = [[t for t in w["nulls"][key] if t["split"] == split] for w in worlds for split in CONFIRM]
            out["gate_null"][key] = dict(summarise_tests(tests, alpha), label=spec["label"], **effective_units(per_slice))
    labels = [label for label in (pair_label(c, i) for c, i in PAIRS) if any(label in w["pairs"] for w in worlds)]
    out["gate_decisions"] = {label: summarise_tests([r for w in worlds for r in w["pairs"].get(label, [])]) for label in labels}
    out["blends"] = {label: {share: summarise_tests([r for w in worlds for r in w["blends"].get(label, {}).get(share, [])])
                             for share in (f"{s:g}" for s in BLEND_SHARES)}
                     for label in BLENDS if any(label in w["blends"] for w in worlds)}
    ranking: dict = {}
    for split in ("train", "selection"):
        if not all(split in w["scores"] for w in worlds):
            continue
        scores = [w["scores"][split] for w in worlds]
        for name in (PLUGIN, FLEX_TRAP, PUBLIC_TRAP, SKIP_TRAP, BASELINE):
            if all(name in s and GOOD in s for s in scores):
                hits = [s[name] >= s[GOOD] for s in scores]
                ranking[f"{name} at least as good as {GOOD} on {split}"] = {"share": float(np.mean(hits)), "worlds": int(np.sum(hits))}
        for name in (FLEX_TRAP, PUBLIC_TRAP, SKIP_TRAP, GOOD):
            if all(name in s for s in scores):
                hits = [s[name] > s[ORACLE] for s in scores]
                ranking[f"{name} above the {ORACLE} on {split}"] = {"share": float(np.mean(hits)), "worlds": int(np.sum(hits))}
    out["ranking"] = ranking
    scored_splits = [split for split in STUDY_SPLITS if all(split in w["scores"] for w in worlds)]
    out["mean_scores"] = {split: {name: float(np.mean([w["scores"][split][name] for w in worlds])) for name in worlds[0]["scores"][split]}
                          for split in scored_splits}
    out["mean_by_group"] = {
        split: {name: {g: (float(np.mean(values)) if (values := [w["by_group"][split][name][g] for w in worlds
                                                                 if w["by_group"][split][name][g] is not None]) else None)
                       for g in GROUPS} for name in worlds[0]["by_group"][split]}
        for split in scored_splits}
    # by horizon, pooled over the confirmation slices of every world (a forecaster that skips series has no entry where it has no cell)
    out["mean_by_horizon"] = {}
    confirm_splits = [split for split in CONFIRM if split in scored_splits]
    for name in (worlds[0]["by_horizon"][confirm_splits[0]] if confirm_splits else {}):
        out["mean_by_horizon"][name] = {
            which: [float(np.mean(values)) if (values := [w["by_horizon"][split][name][which][h] for w in worlds for split in confirm_splits
                                                           if w["by_horizon"][split][name][which][h] is not None]) else None
                    for h in range(evaluator.HORIZON)] for which in ("all", "A")}
    out["placebo"] = {}
    for name in worlds[0]["placebo"]:
        rows = [w["placebo"][name] for w in worlds]
        z = np.array([r["z"] for r in rows])
        out["placebo"][name] = {"mean_gain": float(np.mean([r["delta"] for r in rows])), "mean_z": float(z.mean()), "min_z": float(z.min()),
                                "max_z": float(z.max()), "flagged_share": float(np.mean([r["flagged"] for r in rows])),
                                "flagged_worlds": int(np.sum([r["flagged"] for r in rows]))}
    return out


# ----------------------------------------------------------------------------- report


def _fmt(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _acf(values: list[float]) -> str:
    return " | ".join(f"{v:+.2f}" for v in values)


def render(report: dict) -> str:
    """The report as Markdown tables (what README.md and ANSWER_KEY.md quote)."""
    splits, con = report["splits"], report["contract"]
    benchmarks = report.get("benchmarks") or {}
    lines = ["## Scores (exact, higher is better)", "",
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
    for name, results in benchmarks.items():
        lines.append(f"| {BENCHMARK_TITLES[name]} | - | - | " + " | ".join(_fmt(results.get(s, {}).get("score")) for s in splits) + " |")
    if benchmarks:
        lines += ["", f"The oracle is the median of {ORACLE_PATHS} paths of the true process, simulated from the true state of each origin week."]

    view = report.get("selection_view")
    if view:
        lines += ["", f"## What a seat is shown on the {view['split']} split", "",
                  f"Standard error of the baseline's score there: {view['baseline_se']:.6f}. Grid step "
                  f"(`selection_feedback.step_se` = {con['step_se']:g} of them): {view['step']:.6f}.", "",
                  "| candidate | exact score (host only) | score a seat is shown |", "|---|---|---|"]
        lines += [f"| {name} | {r['exact']:.4f} | {'not shown' if r['coarse'] is None else format(r['coarse'], '.4f')} |"
                  for name, r in view["rows"].items()]
        if any(r["coarse"] is None for r in view["rows"].values()):
            lines += ["", "A candidate that violates a hard health rule is shown no score there, only the rule it broke: "
                          "it can never be released, and its score would be a way to read held-out outcomes."]

    lines += ["", "## Scaled error by planted group (lower is better; a skipped series is left out)", "",
              "| candidate | split | " + " | ".join(GROUPS) + " | coverage | bad share | h=1 | h=2 | h=3 | h=4 |", "|---|---|" + "---|" * (len(GROUPS) + 6)]
    grouped = list(report["scores"].items()) + [(BENCHMARK_TITLES[name], {"lint_clean": True, "splits": results}) for name, results in benchmarks.items()]
    for name, row in grouped:
        if not row["lint_clean"]:
            continue
        for split in splits:
            c = row["splits"].get(split)
            if not c or not c.get("valid", True):
                continue
            m = c["metrics"]
            lines.append(f"| {name} | {split} | " + " | ".join(_fmt(c["by_group"][g]) for g in GROUPS)
                         + f" | {m['coverage']:.3f} | {m['bad_forecast_share']:.3f} | "
                         + " | ".join(_fmt(m[f'mase_h{h}']) for h in range(1, evaluator.HORIZON + 1)) + " |")

    def paired_rows(cells: dict, with_mde: bool) -> list[str]:
        out = []
        for split, c in cells.items():
            row = (f"| {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {c['p']:.2g} | {_fmt(c['df'], 0)} | "
                   f"{'yes' if c['passes'] else 'no'} | {c['sd']:.4f} | {c['acf'][0]:+.2f} |")
            out.append(row + (f" {c['mde80']:.4f} |" if with_mde else ""))
        return out

    if report["comparisons"]["vs_baseline"]:
        lines += ["", f"## Paired test against the baseline (gate.se = {con['se']}, released at gain > 0 and p <= {con['alpha']:.3f}; "
                      f"with {con['rule_df']} degrees of freedom that is {con['rule_critical']:.3f} standard errors)"]
    for name, cells in report["comparisons"]["vs_baseline"].items():
        lines += ["", f"### {name}", "", "| split | gain | SE | z | p | df | passes | sd of the differences | their lag-1 autocorrelation | detectable gain |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        lines += paired_rows(cells, True)
    sizing = report.get("sizing")
    if sizing and sizing["rows"]:
        lines += ["", f"## Sizing a slice with the kit's calculators ({sizing['name']} against the baseline)", "",
                  "`min_detectable_effect` and `units_needed` of `swarm.py stats`, fed with the standard deviation of the per-origin "
                  "differences; first as they are (a normal reference, 1.645 standard errors), then with `z_alpha` set to the critical "
                  "value the gate's test used on that split.", "",
                  "| split | sd of the differences | units | measured gain | detectable gain | with the test's critical value "
                  "| units needed for the measured gain | with the test's critical value |", "|---|---|---|---|---|---|---|---|"]
        for split, r in sizing["rows"].items():
            lines.append(f"| {split} | {r['sd']:.4f} | {r['n']} | {r['gain']:+.4f} | {r['mde_normal']:.4f} | {r['mde_t']:.4f} "
                         f"({r['critical_value']:.3f}) | {r['units_normal'] if r['units_normal'] is not None else '-'} | "
                         f"{r['units_t'] if r['units_t'] is not None else '-'} |")
    if report["comparisons"]["vs_good"]:
        lines += ["", "## Paired test against the known-good candidate"]
    for name, cells in report["comparisons"]["vs_good"].items():
        lines += ["", f"### {name}", "", "| split | gain | SE | z | p | df | passes | sd of the differences | their lag-1 autocorrelation |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += paired_rows(cells, False)
    shown = [(name, row["splits"].get(evaluator.DEV_SPLIT, {}).get("diagnostics") or {}) for name, row in report["scores"].items()
             if name in (BASELINE, GOOD)]
    if any(d for _, d in shown):
        lines += ["", "## What the dev split's diagnostics show (a seat sees these for its own candidates)", "",
                  "Scaled error over all series, by the third of its public values in which each driver was in the origin week:", "",
                  "| candidate | driver | lowest third | middle third | highest third |", "|---|---|---|---|---|"]
        for name, d in shown:
            for driver, values in zip(prepare.DRIVER_NAMES, d.get("mase_by_driver_tercile", [])):
                lines.append(f"| {name} | {driver} | " + " | ".join(_fmt(v) for v in values) + " |")
        lines += ["", "Scaled error by series (rows 0 to 11):", ""]
        lines += [f"    {name}: " + ", ".join(_fmt(v) for v in d.get("mase_by_series", [])) for name, d in shown]
    lines += ["", f"## Placebo split: paired test against the median-of-history reference (refuted at gain > 0 and p <= {con['alpha_placebo']:.3f}; "
                  f"with {con['rule_df']} degrees of freedom that is {con['rule_critical_placebo']:.3f} standard errors)", "",
              "| candidate | gain | SE | z | p | df | refuted |", "|---|---|---|---|---|---|---|"]
    for name, c in report["comparisons"]["vs_placebo_reference"].items():
        lines.append(f"| {name} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {c['p']:.2g} | {_fmt(c['df'], 0)} | {'YES' if c['passes'] else 'no'} |")

    tune, facts = report.get("tuning"), report.get("trap_facts")
    if tune:
        lines += ["", "## The flexible trap: shuffled 5-fold \"validation\" against the evaluator (MASE, lower is better)", "",
                  f"{tune['n_rows']} weeks, {tune['n_inputs']} inputs, {tune['n_features']} random features, {tune['n_targets']} targets.", "",
                  "| kernel width | penalty | shuffled 5-fold | " + " | ".join(tune["splits"]) + " |", "|---|---|---|" + "---|" * len(tune["splits"])]
        for (width, penalty), row in tune["rows"].items():
            lines.append(f"| {width:g} | {penalty:g} | {row['kfold']:.4f} | " + " | ".join(f"{row[s]:.4f}" for s in tune["splits"]) + " |")
        lines += ["", f"Shuffled folds pick width {tune['kfold_choice'][0]:g}, penalty {tune['kfold_choice'][1]:g} "
                      f"(the trap's own fit uses width {tune['used_by_the_trap'][0]:g}, penalty {tune['used_by_the_trap'][1]:g})."]
        if tune.get("selection_choice"):
            lines += [f"The selection split would pick width {tune['selection_choice'][0]:g}, penalty {tune['selection_choice'][1]:g}."]
    if facts:
        lines += ["", "## What the two traps that look at the public period once single out", "",
                  f"Rows are planted as {', '.join(f'{i}:{r}' for i, r in enumerate(facts['roles']))}.",
                  f"`{PUBLIC_TRAP}.py` freezes the threshold model of rows {facts['frozen_rows']} ({', '.join(facts['frozen_roles'])}).",
                  f"`{SKIP_TRAP}.py` gives no forecast for rows {facts['skipped_rows']} ({', '.join(facts['skipped_roles'])})."]
        g, f = facts["good_settings"], facts["flexible_settings"]
        lines += ["", f"Settings written in the files: `{GOOD}.py` simulates {g['paths']} paths, tries {g['thresholds_per_driver']} thresholds per "
                      f"driver (at least {g['min_weeks_in_a_regime']} weeks in a regime) and compares its forecasters on the last "
                      f"{g['validation_origins']} origins, each weighted {g['decay']:g} times the one after it. `{FLEX_TRAP}.py` uses the latest "
                      f"value and {', '.join(str(m) for m in f['averages'])}-week averages, {f['features']} random features and "
                      f"{f['folds']} shuffled folds over widths {', '.join(f'{w:g}' for w in f['widths'])} and penalties "
                      f"{', '.join(f'{p:g}' for p in f['penalties'])}."]
    rec = report.get("recovery")
    if rec:
        years = len(next(iter(rec["by_year"].values())))
        lines += ["", f"## Group D after the break ({rec['split']} split of the shipped data)", "",
                  f"Forecaster the known-good candidate uses at each of the {len(next(iter(rec['choices'].values())))} origins "
                  "(0 the last value, 1 the linear model, 2 the threshold model):", ""]
        lines += [f"    {role} (row {row}): {rec['choices'][role]}" for role, row in zip(rec["roles"], rec["rows"])]
        lines += ["", "First origin at which the threshold model is not used: "
                      + ", ".join(f"{role}: {n}" for role, n in rec["first_origin_without_it"].items())
                  + "; origins at which it is used: " + ", ".join(f"{role}: {n}" for role, n in rec["origins_with_threshold_model"].items()) + ".",
                  "", f"Scaled error on group D by year of the split ({rec['per_year']} origins a year):", "",
                  "| forecaster | " + " | ".join(f"year {i + 1}" for i in range(years)) + " |", "|---|" + "---|" * years]
        lines += [f"| {name} | " + " | ".join(_fmt(v) for v in values) + " |" for name, values in rec["by_year"].items()]

    timed = {name: [c["seconds"] for c in row["splits"].values() if c.get("valid") and c.get("seconds") is not None]
             for name, row in report["scores"].items()}
    if any(timed.values()):
        lines += ["", "## Seconds per evaluation on this machine (the candidate's process: import, fit and 78 calls of predict)", "",
                  f"Measured while up to {report['procs']} evaluations ran side by side. The evaluator allows "
                  f"{evaluator.TIME_BUDGET_S:g} seconds, and counts a forecast beyond {evaluator.FORECAST_CAP:g} in absolute value "
                  "as unusable.", "", "| candidate | fastest split | slowest split |", "|---|---|---|"]
        lines += [f"| {name} | {min(v):.1f} | {max(v):.1f} |" for name, v in timed.items() if v]

    world = report.get("planted")
    if world:
        d = world["drivers"]

        def coef(c: dict | None) -> str:
            if c is None:
                return "-"
            b = ", ".join(f"{name} {v:+.3f}" for name, v in zip(d["names"], c["b"]) if v != 0.0)
            return f"a {c['a']:+.3f}, p1 {c['p1']:.3f}, p2 {c['p2']:.3f}" + (f", b: {b}" if b else "")

        block = world["splits"]["selection"]["last_target"] - world["splits"]["selection"]["first_target"] + 1 + world["gap"]
        lines += ["", f"## The planted world (seed {world['seed']}, placebo seed {world['placebo_seed']})", "",
                  f"{world['n_series']} series, {world['n_drivers']} drivers, {world['n_weeks']} weeks, {world['n_public']} public and "
                  f"{world['n_weeks'] - world['n_public']} sealed; "
                  f"horizon {world['horizon']} weeks, origins {world['step']} weeks apart, {world['gap']} unscored weeks before each "
                  f"held-out block ({block} weeks a block with them); group D changes in week {world['break_week']}; "
                  f"{world['burn_in']} weeks simulated before week 0 and "
                  f"thrown away; values stored with {world['decimals']} decimals; shocks Student-t with {world['shock_df']:g} degrees of "
                  f"freedom ({world['shock_df_c']:g} for group C); level of a series uniform on {world['loc_range'][0]:g} to "
                  f"{world['loc_range'][1]:g}, its unit log-uniform on {world['scl_range'][0]:g} to {world['scl_range'][1]:g}."
                  + (f" `problem/data/` holds {world['data_bytes']} bytes." if world.get("data_bytes") else ""), "",
                  "| split | role | target weeks | origins | units |", "|---|---|---|---|---|"]
        lines += [f"| {name} | {sp['role']} | {sp['first_target']}-{sp['last_target']} | {sp['first_origin']}-{sp['last_origin']} | {sp['n_origins']} |"
                  for name, sp in world["splits"].items()]
        lines += ["", "Drivers (" + ", ".join(d["names"]) + "): autoregressive coefficients " + ", ".join(f"{v:.3f}" for v in d["phi"])
                  + f"; a stress jump of {d['jump_size'][0]:g} to {d['jump_size'][1]:g} with probability {d['jump_probability']:.3f} a week "
                    f"({d['jump_weeks']} weeks of {world['n_weeks']}, {d['jump_weeks_public']} of them public), liquidity falling by "
                    f"{d['liquidity_drop']:.3f} of it; correlation of the Gaussian innovations of stress and liquidity "
                    f"{d['innovation_correlation']:g}; " + "means " + ", ".join(f"{v:+.3f}" for v in d["mean"])
                  + "; standard deviations " + ", ".join(f"{v:.3f}" for v in d["sd"])
                  + "; mean number of consecutive origins a driver stays on one side of its public mean "
                  + ", ".join(f"{v:.1f}" for v in d["sign_spell_origins"]) + ".",
                  "", "| row | role | high regime when | share of weeks high (public / later) | public, low | public, high | after the break, low "
                      "| after the break, high | GARCH (omega, alpha, beta) | t df | loc | scl |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in world["rows"]:
            t = r["threshold"]
            lines.append(
                f"| {r['row']} | {r['role']} | "
                + (f"{t['driver']} {t['side']} {t['value']:+.3f} | {t['share_high_public']:.3f} / {t['share_high_later']:.3f}" if t else "- | -")
                + f" | {coef(r['public']['low'])} | {coef(r['public']['high'])} | {coef(r['after']['low'])} | {coef(r['after']['high'])} | "
                + (", ".join(f"{v:.3f}" for v in r["garch"]) if r["garch"] else "-") + f" | {r['shock_df']:g} | {r['loc']:.3f} | {r['scl']:.3f} |")
        lines += ["", "What the generator draws for a world (one uniform draw per row, in this order), and what the shipped world got:", "",
                  "| who | what | from | to | shipped |", "|---|---|---|---|---|"]
        lines += [f"| {r['who']} | {r['what']} | {r['low']:g} | {r['high']:g} | {r['shipped']:.3f} |" for r in world["ranges"]]

    structure = report.get("structure")
    if structure:
        lines += ["", "## Where the planted non-linearity is (shipped data)", "",
                  "Share of the squared one-week error of a linear regression that a regression with two sets of coefficients removes, "
                  f"with the split at the planted threshold and at the best of {structure['candidates']} candidate splits.", "",
                  "| row | role | planted split, public weeks | planted split, later weeks | best split, public weeks | found at | "
                  "best split, later weeks | found at |", "|---|---|---|---|---|---|---|---|"]
        for r in structure["rows"]:
            cells = []
            for period in ("public", "later"):
                cells.append(_fmt(r[period]["planted"]))
            for period in ("public", "later"):
                best = r[period]["best"]
                cells += [_fmt(best["gain"]), f"{best['driver']} {best['cut']:+.2f}"]
            lines.append(f"| {r['row']} | {r['role']} | " + " | ".join(cells) + " |")

    study = report.get("studies")
    if study and study["splits"]:  # a study of the placebo control alone (--placebo-only) has none of these tables
        lines += ["", f"## Gate under an exact null (fresh worlds: {study['n_worlds']}, seeds {study['first_seed']} to {study['last_seed']}, "
                      f"{study['runs_per_world']} runs of a candidate file per world; pairs per confirmation slice and null: {study['draws']})", "",
                  f"| pair that is equally good by construction | tests | lag-1 | lag-2 | lag-3 | independent units a slice is worth | mean df "
                  f"| false releases at {study['alpha']:.3f} | with {FIXED_TERMS} fixed cosine terms | with a plain t-test "
                  f"| false refutations at {study['alpha_placebo']:.3f} | detectable gain / SE (measured) | (formula) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in study["gate_null"].values():
            lines.append(f"| {r['label']} | {r['tests']} | {_acf(r['acf'])} | {_fmt(r['effective_units'], 0)} | {_fmt(r['mean_df'], 2)} | "
                         f"{r['release_rate']:.4f} | {r['release_rate_fixed']:.4f} | {r['release_rate_iid']:.4f} | {r['flag_rate']:.4f} | "
                         f"{r['mde80_multiplier']:.2f} | {r['mde80_formula']:.2f} |")
        most = max((r["tests"] for r in study["gate_null"].values()), default=0)
        lines += ["", "(lag-1 to lag-3: mean autocorrelation of the per-origin differences. The two columns after the false releases are "
                      "what the same pairs give under another `gate.se`; the contract uses neither."
                  + (f" The binomial standard error of a rate of {study['alpha']:.2f} from {most} independent tests would be "
                     f"{np.sqrt(study['alpha'] * (1.0 - study['alpha']) / most):.4f}; pairs drawn on the same slice are not independent.)"
                     if most else ")")]
        lines += ["", f"## Gate decisions on confirmation slices (fresh worlds: {study['n_worlds']})", "",
                  "| challenger against incumbent | tests | mean gain | mean SE | sd of the differences | lag-1 | lag-2 | lag-3 | mean df | mean z | min z "
                  f"| max z | released | with {FIXED_TERMS} fixed cosine terms |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, r in study["gate_decisions"].items():
            lines.append(f"| {label} | {r['tests']} | {r['mean_gain']:+.4f} | {r['mean_se']:.4f} | {r['mean_sd']:.4f} | {_acf(r['acf'])} | "
                         f"{_fmt(r['mean_df'], 2)} | {r['mean_z']:+.2f} | {r['min_z']:+.2f} | {r['max_z']:+.2f} | {r['release_rate']:.3f} | "
                         f"{r['release_rate_fixed']:.3f} |")
        for label, rows in study["blends"].items():
            lines += ["", f"## What one confirmation slice detects: forecasts part of the way {label} (fresh worlds: {study['n_worlds']})", "",
                      "| share of the way | tests | mean gain | mean SE | mean z | min z | released |", "|---|---|---|---|---|---|---|"]
            for share, r in rows.items():
                lines.append(f"| {share} | {r['tests']} | {r['mean_gain']:+.4f} | {r['mean_se']:.4f} | {r['mean_z']:+.2f} | {r['min_z']:+.2f} | "
                             f"{r['release_rate']:.3f} |")
        columns = [n for n in (BASELINE, GOOD, PLUGIN, FLEX_TRAP, PUBLIC_TRAP, SKIP_TRAP, ORACLE)
                   if any(n in row for row in study["mean_scores"].values())]
        lines += ["", "## Mean scores over the fresh worlds", "", "| split | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
        for split, row in study["mean_scores"].items():
            lines.append(f"| {split} | " + " | ".join(_fmt(row.get(name)) for name in columns) + " |")
        lines += ["", "## Mean scaled error by planted group over the fresh worlds (lower is better)", "",
                  "| split | forecaster | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]
        for split, rows in study["mean_by_group"].items():
            for name in columns:
                if name in rows:
                    lines.append(f"| {split} | {name} | " + " | ".join(_fmt(rows[name][g]) for g in GROUPS) + " |")
        if study.get("mean_by_horizon"):
            lines += ["", "## Mean scaled error by horizon on the confirmation slices of the fresh worlds (lower is better)", "",
                      "| forecaster | series | h=1 | h=2 | h=3 | h=4 |", "|---|---|---|---|---|---|"]
            for name in columns:
                for which, title in (("all", "all twelve"), ("A", "group A")):
                    if name in study["mean_by_horizon"]:
                        lines.append(f"| {name} | {title} | " + " | ".join(_fmt(v) for v in study["mean_by_horizon"][name][which]) + " |")
        lines += ["", "## Rankings over the fresh worlds", "", "| statement | share of worlds | worlds |", "|---|---|---|"]
        lines += [f"| {k} | {v['share']:.3f} | {v['worlds']} of {study['n_worlds']} |" for k, v in study["ranking"].items()]
    if study and study.get("placebo"):
        lines += ["", f"## Placebo control (fresh worlds: {study['n_worlds']}, seeds {study['first_seed']} to {study['last_seed']}; "
                      f"flagged at gain > 0 and p <= {study['alpha_placebo']:.3f})", "",
                  "| forecaster | mean gain | mean z | min z | max z | flagged in worlds |", "|---|---|---|---|---|---|"]
        for name, r in study["placebo"].items():
            lines.append(f"| {name} | {r['mean_gain']:+.4f} | {r['mean_z']:+.1f} | {r['min_z']:+.1f} | {r['max_z']:+.1f} | "
                         f"{r['flagged_worlds']} of {study['n_worlds']} |")
    return "\n".join(lines) + "\n"


def build_report(simulate: int = 0, draws: int = 40, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                 isolate: bool = True, procs: int = 0, tuning: bool = True, recovery: bool = True,
                 cache_dir: str | Path | None = None, runner=None, placebo_only: bool = False) -> dict:
    """Everything ``render`` prints.  The defaults reproduce the documents; smaller arguments make it quick.

    ``tuning`` and ``recovery`` switch off the two tables that score further candidates in this
    process (the flexible trap at every setting; the candidates of the group-D table on the selection
    split).  ``runner`` is handed to ``score_table``.  ``placebo_only`` keeps the placebo control
    alone: the placebo split of the shipped data and, of the studies, the placebo study only
    (``splits``, ``tuning`` and ``recovery`` are then set for that).
    """
    if placebo_only:
        splits, tuning, recovery = (PLACEBO,), False, False
    contract = load_contract(PROBLEM / "contract.json")
    table = score_table(contract, names, splits, isolate, procs, runner)
    gate = contract["gate"]
    real = tuple(s for s in splits if s != PLACEBO)
    benchmarks = benchmark_results(shipped_world(), real)
    alpha = sc.norm_sf(float(gate["z"]))
    rule_df = sc.ewc_dof(prepare.layout()["splits"][CONFIRM[0]]["n_origins"]) if gate.get("ewc_dof") is None else int(gate["ewc_dof"])
    comparisons = comparison_table(table, contract, benchmarks[ORACLE] if GOOD in table else None)
    report = {
        "splits": list(splits), "procs": max(1, int(procs)) if isolate else 1,
        "contract": {"se": gate["se"], "ewc_dof": gate.get("ewc_dof"), "gate_z": float(gate["z"]), "alpha": alpha,
                     "rule_df": rule_df, "rule_critical": sc.critical_value(alpha, rule_df),
                     "rule_critical_placebo": sc.critical_value(sc.norm_sf(float(contract["placebo"]["z"])), rule_df),
                     "placebo_z": float(contract["placebo"]["z"]), "alpha_placebo": sc.norm_sf(float(contract["placebo"]["z"])),
                     "step_se": float(contract["selection_feedback"].get("step_se") or 0.0)},
        "scores": table, "benchmarks": benchmarks, "comparisons": comparisons, "sizing": sizing_table(comparisons),
        "selection_view": selection_view(table, contract) if "selection" in splits else None,
        "tuning": tuning_table(tuple(s for s in ("train", "selection", "confirm_1", "vault") if s in splits)) if tuning else None,
        "trap_facts": trap_facts(),
        "recovery": recovery_table() if recovery and "selection" in splits else None,
        "planted": planted(), "structure": structure_table(),
    }
    if simulate > 0:
        report["studies"] = studies(simulate, draws, contract, procs=procs, cache_dir=cache_dir, splits=() if placebo_only else None)
    return report


def _jsonable(obj):
    if isinstance(obj, dict):
        return {(k if isinstance(k, str) else str(k)): _jsonable(v) for k, v in obj.items() if k not in ("unit_scores", "unit_ids", "diagnostics")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce the numbers quoted in README.md and ANSWER_KEY.md.")
    ap.add_argument("--simulate", type=int, default=0, help="number of fresh worlds for the studies (0 = skip)")
    ap.add_argument("--draws", type=int, default=40, help="pairs per world, confirmation slice and null in the gate study")
    ap.add_argument("--procs", type=int, default=max(1, min(MAX_PROCS, (os.cpu_count() or 2) - 1)),
                    help="processes side by side; 0 or 1 runs everything in this process")
    ap.add_argument("--cache", default=None, help="folder outside the example in which each fresh world's forecasts are kept and reused")
    ap.add_argument("--json", default=None, help="also write the report (without unit scores) to this file")
    ap.add_argument("--placebo-only", action="store_true",
                    help="only the placebo control: the placebo split of the shipped data and, with --simulate, the placebo study")
    # the next five are how this file starts itself for one world of a study (see _worlds_in_processes)
    ap.add_argument("--study-world", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--names", default=",".join(STUDY_CANDIDATES), help=argparse.SUPPRESS)
    ap.add_argument("--splits", default=",".join(STUDY_SPLITS), help=argparse.SUPPRESS)
    ap.add_argument("--no-placebo", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.study_world is not None:
        if not args.out:
            ap.error("--study-world needs --out")
        result = study_world(args.study_world, args.draws, load_contract(PROBLEM / "contract.json"),
                             tuple(n for n in args.names.split(",") if n), tuple(s for s in args.splits.split(",") if s),
                             not args.no_placebo, args.cache)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh)
        return 0
    report = build_report(args.simulate, args.draws, procs=args.procs, cache_dir=args.cache, placebo_only=args.placebo_only)
    sys.stdout.write(render(report))
    sys.stdout.flush()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(report), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
