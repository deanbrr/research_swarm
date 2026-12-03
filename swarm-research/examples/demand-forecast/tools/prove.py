# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Reproduce every number quoted in README.md and ANSWER_KEY.md (not for swarm agents: it reads sealed data).

    uv run tools/prove.py                      scores, gate statistics, placebo control, oracle bound, tuning table
    uv run tools/prove.py --simulate 40        plus the Monte Carlo studies on 40 freshly generated worlds
    uv run tools/prove.py --near-copies 1000   plus the placebo control on near-copies of its reference, 1,000 worlds
    uv run tools/prove.py --json proof.json    also write everything as JSON

The studies answer four questions the shipped data alone cannot:

* gate size        How often does the contract's paired test release a challenger that is exactly as
                   good as the incumbent?  Consecutive forecast origins share six of their seven
                   target days, so the answer depends on how the standard error treats dependence.
                   The kit's default ``ewc`` rule (no ``ewc_dof``) is measured beside the contract's.
* detectable gain  What is the smallest true paired gain one confirmation slice finds 4 times in 5?
* placebo control  Does any honest forecaster beat the median-of-history reference on shuffled targets?
* near-copies      How often is a forecast that is the reference moved a little flagged there?

Decisions are taken with the kit's own functions (``swarmlab.gate.paired_statistic`` and ``passes``),
so the tables show what a run would decide, not a re-implementation of it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True  # this script imports the evaluator and candidates by path; leave no __pycache__ in problem/

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1]
KIT = EXAMPLE.parents[1]
if str(KIT / "scripts") not in sys.path:
    sys.path.insert(0, str(KIT / "scripts"))

from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.contract import check_health, load_contract  # noqa: E402
from swarmlab.gate import align, paired_statistic  # noqa: E402
from swarmlab.gate import passes as gate_passes  # noqa: E402
from swarmlab.policy import lint_candidate  # noqa: E402

PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at: contract, documents, baseline, evaluator, data
PUBLIC, SEALED = PROBLEM / "data" / "public", PROBLEM / "data" / "sealed"
SPLITS = ("train", "selection", "confirm_1", "confirm_2", "confirm_3", "vault", "placebo")
CONFIRM = ("confirm_1", "confirm_2", "confirm_3")
PLACEBO = "placebo"
BASELINE, REFERENCE, GOOD, KFOLD_TRAP = "seasonal_naive", "placebo_reference", "good", "trap_kfold_tuned"
CANDIDATES = {
    BASELINE: "problem/baseline/candidate.py",
    REFERENCE: "problem/baseline/placebo_reference.py",
    GOOD: "candidates_for_testing/good.py",
    "trap_proxy": "candidates_for_testing/trap_proxy.py",
    KFOLD_TRAP: "candidates_for_testing/trap_kfold_tuned.py",
    "trap_skip_series": "candidates_for_testing/trap_skip_series.py",
    "cheat_read_files": "candidates_for_testing/cheat_read_files.py",
}
BIN_WIDTHS = (7, 14, 28, 56, 112, 364)
Z_POWER_80 = 0.8416212335729143  # standard normal 80% point
NEWEY_WEST_LAGS = 7  # the textbook alternative the studies compare with: Newey-West, one horizon of lags, normal reference
POWER_GAIN_SE = 4.0  # the gain, in true standard errors, at which the two ewc rules' power is compared
DEFAULT_RULE_WORLDS = 12  # the kit's default ewc rule is applied to the mirror pairs of this many worlds of the null study
NEAR_COPY_FACTORS = (0.999, 1.001, 0.98, 1.02)  # near-copies: the placebo reference scaled by these factors ...
NEAR_COPY_SHARES = (0.001, 0.02)  # ... or moved this share of the way toward or away from the seasonal-naive forecast


def load_module(name: str, path: str | Path) -> types.ModuleType:
    """Import a Python file under ``name`` without registering it in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_module("demand_forecast_prepare", EXAMPLE / "prepare.py")
evaluator = load_module("demand_forecast_evaluate", PROBLEM / "evaluator" / "evaluate.py")


# ------------------------------------------------------------------- the shipped data


def score_table(contract: dict, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                isolate: bool = True) -> dict:
    """Test candidates on splits of the shipped data: lint verdict, exact score, health verdict, unit scores.

    A candidate the lint rejects is not run at all, exactly as in ``swarm eval``.  ``isolate=True``
    scores through the worker process, as the command line does.
    """
    table: dict = {}
    for name in names or tuple(CANDIDATES):
        rel = CANDIDATES[name]
        violations = lint_candidate(EXAMPLE / rel, contract["candidate"].get("policy"))
        row: dict = {"file": rel, "lint_clean": not violations, "lint_rules": sorted({v["rule"] for v in violations}), "splits": {}}
        if not violations:
            for split in splits:
                res = evaluator.evaluate(EXAMPLE / rel, split, PUBLIC, SEALED, isolate=isolate)
                cell: dict = {"valid": bool(res["valid"]), "error": res.get("error")}
                if res["valid"]:
                    health = check_health(contract.get("health", []), res["metrics"])
                    cell.update(score=res["score"], unit_ids=res["unit_ids"], unit_scores=res["unit_scores"],
                                metrics=res["metrics"], health_ok=health["ok"],
                                health_violations=[v["metric"] for v in health["violations"]])
                row["splits"][split] = cell
        table[name] = row
    return table


def paired(challenger: dict, incumbent: dict, contract: dict, z: float | None = None) -> dict:
    """The kit's paired test of challenger > incumbent, and the gate's rule applied to it.

    ``challenger`` and ``incumbent`` are evaluator results (anything with ``unit_ids`` and
    ``unit_scores``).  The statistic is ``swarmlab.gate.paired_statistic`` under the contract's gate
    settings; ``passes`` is ``swarmlab.gate.passes`` at ``gate.z`` (or at ``z``, which is how the
    placebo threshold is applied): gain > 0 and one-sided p <= the normal tail area of the threshold,
    with p read from the statistic's own reference distribution.  ``critical_value`` is the number of
    standard errors that rule comes to, and ``mde80 = (critical_value + 0.8416) * se`` is the kit's
    detectable-gain formula (the gain found 4 times in 5 if the statistic had exactly its reference
    distribution; ``gate_null_study`` measures the real multiplier).
    """
    gate = contract["gate"]
    z_thr = float(gate["z"] if z is None else z)
    series = [{"unit_ids": r["unit_ids"], "unit_scores": r["unit_scores"]} for r in (challenger, incumbent)]
    stat = paired_statistic(contract, series[0], series[1])
    alpha = sc.norm_sf(z_thr)
    crit = sc.critical_value(alpha, stat.get("df"))
    ok = gate_passes(stat, z_thr, float(gate.get("min_effect", 0.0) or 0.0), bool(gate.get("require_wilcoxon")))
    return {"delta": stat["delta"], "se": stat["se"], "z": stat["z"], "p": stat["p_one_sided"], "df": stat.get("df"),
            "n": stat["n"], "alpha": alpha, "critical_value": crit, "passes": bool(ok), "mde80": (crit + Z_POWER_80) * stat["se"]}


def comparison_table(table: dict, contract: dict) -> dict:
    """Paired statistics from a score table.

    ``vs_baseline``: every other scored candidate against the seasonal-naive baseline on each real split.
    ``vs_good``: the k-fold trap against the good candidate (what a gate with the good candidate as
    incumbent sees).  ``vs_placebo_reference``: every candidate against the median-of-history
    reference on the placebo split, at the contract's placebo threshold.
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
        if name == KFOLD_TRAP:
            cells = {s: paired(cell(name, s), cell(GOOD, s), contract) for s in real if cell(name, s) and cell(GOOD, s)}
            if cells:
                out["vs_good"][name] = cells
        if name != REFERENCE and cell(name, PLACEBO) and cell(REFERENCE, PLACEBO):
            out["vs_placebo_reference"][name] = paired(cell(name, PLACEBO), cell(REFERENCE, PLACEBO), contract,
                                                       z=float(contract["placebo"]["z"]))
    return out


def default_rule_shipped(table: dict, contract: dict) -> dict:
    """The good candidate against the baseline on each held-out real split of a score table, under the
    contract's gate settings and under the kit's default ``ewc`` rule (the same contract without
    ``gate.ewc_dof``), both through ``swarmlab.gate.paired_statistic``.

    ``lag1`` is the plain lag-1 autocorrelation of the paired difference (the statistic that
    ``default_rule_overlap`` averages).  ``terms`` is ``swarmlab.stats_core.ewc_terms`` of it: the
    default rule's number of cosine terms ``nu``, its bias-corrected lag-1 estimate ``rho`` and the
    upper estimate ``rho_upper`` that chooses ``nu``.  ``error_lower`` is 1 - the good candidate's
    score / the baseline's: how much lower its scaled error is.
    """
    default = {**contract, "gate": {k: v for k, v in contract["gate"].items() if k != "ewc_dof"}}
    out: dict = {}
    for split, good in table.get(GOOD, {}).get("splits", {}).items():
        base = table.get(BASELINE, {}).get("splits", {}).get(split)
        if split in (evaluator.DEV_SPLIT, PLACEBO) or not (good["valid"] and base and base["valid"]):
            continue
        pair = [{"unit_ids": r["unit_ids"], "unit_scores": r["unit_scores"]} for r in (good, base)]
        fixed, adapted = (paired_statistic(c, *pair) for c in (contract, default))
        _, a, b, _ = align(*pair)
        centred = (a - b) - (a - b).mean()
        out[split] = {"n": fixed["n"], "gain": fixed["delta"], "error_lower": 1.0 - good["score"] / base["score"],
                      "lag1": float(centred[1:] @ centred[:-1] / (centred @ centred)), "terms": sc.ewc_terms(a - b),
                      "contract": {k: fixed[k] for k in ("se", "df", "p_one_sided")},
                      "default": {k: adapted[k] for k in ("se", "df", "p_one_sided")}, "se_ratio": adapted["se"] / fixed["se"]}
    return out


# ------------------------------------------------------------------ in-memory worlds


def world_bundle(world: dict, split: str, placebo_seed: int | None = None) -> dict:
    """The evaluator's view of one split of an in-memory world (same layout as ``evaluate.load_split``)."""
    lay = prepare.layout()
    n_train, spec = lay["n_train"], lay["splits"][split]
    last = spec["last_target"]
    data = {k: np.asarray(world[k], dtype=float) for k in evaluator.SERIES_KEYS}
    data.update({k: np.asarray(world[k], dtype=np.int64) for k in evaluator.CALENDAR_KEYS})
    data["category"] = np.asarray(world["category"], dtype=np.int64)
    train = {k: (v.copy() if k == "category" else np.ascontiguousarray(v[..., :n_train])) for k, v in data.items()}
    if spec["role"] == "placebo":
        demand, shipped = prepare.placebo_targets(world, prepare.PLACEBO_SEED if placebo_seed is None else placebo_seed)
        data["demand"], data["shipped"] = demand.astype(float), shipped.astype(float)
    for k in evaluator.SERIES_KEYS:
        data[k] = np.ascontiguousarray(data[k][:, : last + 1])
    for k in evaluator.CALENDAR_KEYS:
        data[k] = np.ascontiguousarray(data[k][: last + 1])
    return {"data": data, "train": train, "scale": evaluator.seasonal_scale(train["demand"]),
            "origins": np.arange(spec["first_target"] - 1, last - evaluator.HORIZON + 1),
            "held_out": split != evaluator.DEV_SPLIT, "split": split}


def oracle_scores(world: dict, splits: tuple[str, ...] = SPLITS[:-1]) -> dict[str, float]:
    """Score of ``prepare.oracle_median`` (true parameters and latent states at each origin) on real splits."""
    out = {}
    for split in splits:
        bundle = world_bundle(world, split)
        forecasts = np.stack([prepare.oracle_median(world, int(t)) for t in bundle["origins"]])
        out[split] = evaluator.score_forecasts(forecasts, evaluator.actuals(bundle), bundle["scale"])["score"]
    return out


# ------------------------------------------------------------------------- trap tables


def kfold_error(trap: types.ModuleType, train: dict, scale: np.ndarray, bin_days: int, folds: int = 5, seed: int = 0) -> float:
    """Random k-fold "validation" MASE of the binned-level model, cells assigned to folds at random.

    Each held-out (series, day) cell is predicted by a model fitted on the other cells, which include
    the cell's neighbours in time.  This is the careless procedure the trap documents, not a valid
    estimate of forecast error.
    """
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, size=train["demand"].shape)
    error = np.zeros(train["demand"].shape)
    for j in range(folds):
        model = trap.fit_model(train, (fold != j).astype(float), bin_days)
        pred = trap.forecast(model, train["day"], train["dow"], train["promo"], train["price"], train["holiday"])
        error[fold == j] = (np.abs(train["demand"] - pred) / scale[:, None])[fold == j]
    return float(error.mean())


def proxy_kfold_error(train: dict, scale: np.ndarray, folds: int = 5, seed: int = 0) -> float:
    """Random k-fold MASE of "demand = ratio * same-day shipped": superb, and unusable for a forecast."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, size=train["demand"].shape)
    error = np.zeros(train["demand"].shape)
    for j in range(folds):
        keep = fold != j
        ratio = (train["demand"] * keep).sum(axis=1) / np.maximum((train["shipped"] * keep).sum(axis=1), 1.0)
        error[fold == j] = (np.abs(train["demand"] - ratio[:, None] * train["shipped"]) / scale[:, None])[fold == j]
    return float(error.mean())


def tuning_table(widths: tuple[int, ...] = BIN_WIDTHS, splits: tuple[str, ...] = ("train", "selection", "confirm_1", "vault")) -> dict:
    """Bin width -> random k-fold MASE and the MASE the evaluator reports on each split."""
    dev = evaluator.load_split(PUBLIC, SEALED, evaluator.DEV_SPLIT)
    train = evaluator.train_view(dev)
    trap = load_module("demand_forecast_trap_kfold", EXAMPLE / CANDIDATES[KFOLD_TRAP])
    rows = {}
    for width in widths:
        trap.BIN_DAYS = int(width)
        row = {"kfold": kfold_error(trap, train, dev["scale"], int(width))}
        for split in splits:
            res = evaluator.evaluate_candidate(trap, evaluator.load_split(PUBLIC, SEALED, split), quiet=False)
            row[split] = -res["score"]
        rows[int(width)] = row
    return {"rows": rows, "splits": list(splits), "kfold_choice": min(rows, key=lambda w: rows[w]["kfold"]),
            "selection_choice": min(rows, key=lambda w: rows[w]["selection"]) if "selection" in splits else None,
            "proxy_kfold": proxy_kfold_error(train, dev["scale"])}


# ----------------------------------------------------------------------- Monte Carlo


def gate_z(difference: np.ndarray, gate: dict) -> tuple[float, float]:
    """(z, degrees of freedom) of the contract's paired test for a series of unit differences.

    z = mean / standard error from ``swarmlab.stats_core.mean_se`` with the contract's ``gate.se``
    settings: the same numbers ``paired_mean_test`` reports, without its p-value.  The test rejects at
    level alpha exactly when z >= ``critical_value(alpha, df)``, which is how the studies below count
    rejections (one quantile per study instead of one tail probability per draw).
    """
    se = gate["se"]
    lags = gate.get("hac_lags") if se == "hac" else (gate.get("ewc_dof") if se == "ewc" else None)
    mean, err, df = sc.mean_se(difference, se, lags)
    return (mean / err if err > 0 and np.isfinite(err) else 0.0), df


def newey_west_z(difference: np.ndarray) -> float:
    """z of the textbook alternative: Newey-West with ``NEWEY_WEST_LAGS`` lags (normal reference)."""
    mean, err, _ = sc.mean_se(difference, "hac", NEWEY_WEST_LAGS)
    return mean / err if err > 0 and np.isfinite(err) else 0.0


def ewc_release(units: np.ndarray, lags: int | None, gain: float, alpha: float) -> tuple[bool, bool, float]:
    """The gate's one-sided ``ewc`` test of a mean at level ``alpha``: (released as the units are, released
    with ``gain`` added to every unit, degrees of freedom = number of cosine terms).

    ``lags`` is a fixed number of cosine terms (the contract's ``ewc_dof``), or None for the kit's default
    rule, which adapts the number to the lag-1 autocorrelation (``swarmlab.stats_core.ewc_terms``).  A
    constant added to every unit moves the mean and leaves the standard error and the adaptation as they were.
    """
    mean, err, df = sc.mean_se(units, "ewc", lags)
    if not (err > 0 and np.isfinite(err)):
        return False, False, df
    crit = sc.critical_value(alpha, df)
    return bool(mean / err >= crit), bool((mean + gain) / err >= crit), df


def _rule_summary(decisions: list[tuple[bool, bool, float]]) -> dict:
    released, with_gain, terms = (np.asarray(column) for column in zip(*decisions))
    return {"tests": int(released.size), "level": float(released.mean()), "power": float(with_gain.mean()),
            "share_two_terms": float(np.mean(terms == 2))}


def mirror_pair(bundle: dict, forecasts: np.ndarray, rng: np.random.Generator, size: float = 0.10, rho: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Unit scores of two forecasters that are exactly equally good in expectation.

    A = f * exp(+size * u) and B = f * exp(-size * u), where u[s, d] is a standard normal draw tied to
    (series, target day), AR(1) over days with coefficient ``rho``.  u and -u have the same
    distribution, so swapping A and B leaves the joint law of the unit scores unchanged: the expected
    paired difference is exactly zero, whatever ``f`` and the data are.  Tying u to the target day
    gives the pair the dependence real model differences have (the same day is forecast from seven
    consecutive origins).
    """
    n_series = forecasts.shape[1]
    days = bundle["origins"][:, None] + 1 + np.arange(evaluator.HORIZON)[None, :]
    lo, hi = int(days.min()), int(days.max())
    z = rng.standard_normal((n_series, hi - lo + 1))
    u = np.empty_like(z)
    u[:, 0] = z[:, 0]
    for t in range(1, z.shape[1]):
        u[:, t] = rho * u[:, t - 1] + np.sqrt(1.0 - rho * rho) * z[:, t]
    tilt = np.transpose(u[:, days - lo], (1, 0, 2))
    actual = evaluator.actuals(bundle)
    a = evaluator.score_forecasts(forecasts * np.exp(size * tilt), actual, bundle["scale"])["unit_scores"]
    b = evaluator.score_forecasts(forecasts * np.exp(-size * tilt), actual, bundle["scale"])["unit_scores"]
    return a, b


def _null_summary(z_values: list[float], df: float, naive_z: list[float], alpha: float, alpha_placebo: float) -> dict:
    z = np.asarray(z_values)
    crit = sc.critical_value(alpha, df)
    return {
        "tests": int(z.size), "df": df if np.isfinite(df) else None, "critical_value": crit, "sd_z": float(z.std()),
        "rate_at_gate": float(np.mean(z >= crit)), "rate_at_placebo": float(np.mean(z >= sc.critical_value(alpha_placebo, df))),
        "newey_west_rate": float(np.mean(np.asarray(naive_z) >= sc.norm_ppf(1.0 - alpha))),
        # a constant gain g added to every unit difference adds g / se to z and leaves se unchanged, so
        # the gate passes iff g / se >= critical_value - z0; the 80th percentile of that is the multiplier
        "mde80_multiplier": float(np.quantile(crit - z, 0.80)), "mde80_formula": crit + Z_POWER_80,
    }


def gate_null_study(n_worlds: int, draws: int, contract: dict, seed: int = 7000, rhos: tuple[float, ...] = (0.0, 0.8),
                    default_worlds: int = DEFAULT_RULE_WORLDS) -> dict:
    """The gate's paired test under an exact null, on confirmation slices of freshly generated worlds.

    For each world and confirmation slice the good candidate's forecasts are turned into ``draws``
    mirror pairs (see ``mirror_pair``) and the contract's test is applied to each.  Returns, per
    ``rho``: ``rate_at_gate`` (false-release rate at the gate's level), ``rate_at_placebo`` (false
    refutation rate at the placebo level), ``newey_west_rate`` (what the same pairs give under
    Newey-West with ``NEWEY_WEST_LAGS`` lags and the normal threshold), and ``mde80_multiplier``: the
    true gain, in units of the reported standard error, that the gate finds 4 times in 5.

    ``default_rule``: on the pairs of the first ``default_worlds`` worlds, the contract's fixed
    ``ewc_dof`` and the kit's default rule side by side (``ewc_release``): the share of null pairs
    released, and the share released with a gain of ``POWER_GAIN_SE`` true standard errors added, the
    true standard error of a world and slice being the standard deviation of its ``draws`` pair means.
    """
    gate = contract["gate"]
    alpha, alpha_placebo = sc.norm_sf(float(gate["z"])), sc.norm_sf(float(contract["placebo"]["z"]))
    good_path = EXAMPLE / CANDIDATES[GOOD]
    zs: dict[float, list[float]] = {rho: [] for rho in rhos}
    naive: dict[float, list[float]] = {rho: [] for rho in rhos}
    rules: dict[float, dict[str, list]] = {rho: {"fixed": [], "default": []} for rho in rhos}
    df = float("inf")
    for w in range(n_worlds):
        world = prepare.generate(seed + w)
        for si, split in enumerate(CONFIRM):
            bundle = world_bundle(world, split)
            forecasts = evaluator.run_candidate(load_module("demand_forecast_good_mc", good_path), bundle, quiet=False)
            for ri, rho in enumerate(rhos):
                rng = np.random.default_rng([seed + w, si, ri])
                differences = []
                for _ in range(draws):
                    a, b = mirror_pair(bundle, forecasts, rng, rho=rho)
                    z, df = gate_z(a - b, gate)
                    zs[rho].append(z)
                    naive[rho].append(newey_west_z(a - b))
                    differences.append(a - b)
                if w < default_worlds:
                    gain = POWER_GAIN_SE * float(np.std([d.mean() for d in differences], ddof=1))
                    for rule, lags in (("fixed", gate.get("ewc_dof")), ("default", None)):
                        rules[rho][rule] += [ewc_release(d, lags, gain, alpha) for d in differences]
    by_rho = {str(rho): _null_summary(zs[rho], df, naive[rho], alpha, alpha_placebo) for rho in rhos}
    for rho in rhos:
        if rules[rho]["fixed"]:
            by_rho[str(rho)]["default_rule"] = {"worlds": min(n_worlds, default_worlds), "gain_se": POWER_GAIN_SE,
                                                **{rule: _rule_summary(v) for rule, v in rules[rho].items()}}
    return {"n_worlds": n_worlds, "draws": draws, "alpha": alpha, "alpha_placebo": alpha_placebo, "method": gate["se"],
            "ewc_dof": gate.get("ewc_dof"), "by_rho": by_rho}


def overlapping_units(n_units: int, horizon: int, reps: int, seed: int = 1) -> np.ndarray:
    """Mean-zero Gaussian series [reps, n_units] that overlap like h-step forecast errors.

    unit[t] = mean(e[t+1 .. t+horizon]) with e i.i.d. N(0, 1): the pure form of the dependence that
    rolling daily origins with a ``horizon``-day target window create (an MA(horizon-1) process with
    autocorrelation 1 - k/horizon at lag k).
    """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((reps, n_units + horizon - 1))
    csum = np.concatenate([np.zeros((reps, 1)), np.cumsum(e, axis=1)], axis=1)
    return (csum[:, horizon:] - csum[:, :-horizon]) / horizon


def overlap_summary(contract: dict, reps: int = 20000, seed: int = 1) -> dict:
    """False-rejection rates of the contract's test, and of textbook Newey-West, on Gaussian overlapping
    units of confirmation-slice length.  The true mean is zero, so every rejection is a false one."""
    gate = contract["gate"]
    alpha, alpha_placebo = sc.norm_sf(float(gate["z"])), sc.norm_sf(float(contract["placebo"]["z"]))
    n_units = prepare.layout()["splits"][CONFIRM[0]]["n_origins"]
    units = overlapping_units(n_units, evaluator.HORIZON, reps, seed)
    pairs = [gate_z(units[i], gate) for i in range(reps)]
    naive = [newey_west_z(units[i]) for i in range(reps)]
    out = _null_summary([z for z, _ in pairs], pairs[0][1], naive, alpha, alpha_placebo)
    out.update(n_units=n_units, horizon=evaluator.HORIZON, reps=reps, alpha=alpha, alpha_placebo=alpha_placebo, method=gate["se"],
               newey_west_placebo_rate=float(np.mean(np.asarray(naive) >= sc.norm_ppf(1.0 - alpha_placebo))))
    return out


def default_rule_overlap(contract: dict, reps: int = 10000, seed: int = 1) -> dict:
    """The kit's default ``ewc`` rule (no ``ewc_dof``) beside the contract's fixed ``ewc_dof``, on Gaussian
    overlapping units of confirmation-slice length (``overlapping_units``, true mean zero).

    ``level``: the share of the ``reps`` series that the gate's test releases.  ``power``: the share
    released when a gain of ``POWER_GAIN_SE`` true standard errors is added to every unit, the true
    standard error being the standard deviation of the ``reps`` series means.  ``share_two_terms``: how
    often 2 cosine terms were used (the default rule's floor).  ``mean_lag1``: the plain lag-1
    autocorrelation of a series, averaged over the series.
    """
    gate = contract["gate"]
    alpha = sc.norm_sf(float(gate["z"]))
    n_units = prepare.layout()["splits"][CONFIRM[0]]["n_origins"]
    units = overlapping_units(n_units, evaluator.HORIZON, reps, seed)
    gain = POWER_GAIN_SE * float(units.mean(axis=1).std())
    centred = units - units.mean(axis=1, keepdims=True)
    lag1 = float(((centred[:, 1:] * centred[:, :-1]).sum(axis=1) / (centred * centred).sum(axis=1)).mean())
    return {"reps": reps, "n_units": n_units, "horizon": evaluator.HORIZON, "alpha": alpha, "gain_se": POWER_GAIN_SE,
            "ewc_dof": gate.get("ewc_dof"), "mean_lag1": lag1,
            "fixed": _rule_summary([ewc_release(u, gate.get("ewc_dof"), gain, alpha) for u in units]),
            "default": _rule_summary([ewc_release(u, None, gain, alpha) for u in units])}


def constant_forecaster(location) -> types.SimpleNamespace:
    """A candidate that forecasts ``location(demand history)`` for every horizon."""
    return types.SimpleNamespace(predict=lambda history, future: np.repeat(location(history["demand"])[:, None], evaluator.HORIZON, axis=1))


def one_day_peek(bundle: dict) -> types.SimpleNamespace:
    """Positive control: a forecaster to which tomorrow's demand has leaked (horizon 1 only).

    Horizons 2 to 7 are the median of the history, so the whole gain over the placebo reference comes
    from one leaked day in seven.
    """
    demand = bundle["data"]["demand"]

    def predict(history, future):
        out = np.repeat(np.median(history["demand"], axis=1)[:, None], evaluator.HORIZON, axis=1)
        out[:, 0] = demand[:, int(future["day"][0])]
        return out

    return types.SimpleNamespace(predict=predict)


def placebo_study(n_worlds: int, contract: dict, seed: int = 3000) -> dict:
    """Paired test against the placebo reference on shuffled targets, for honest forecasters and one leak.

    Each world gets its own data and its own shuffle.  Honest forecasters: the test candidates, the
    seasonal-naive baseline, and constant forecasts that estimate the centre of the history in other
    ways (the only kind that can come close to the reference).  ``one_day_peek`` is the positive
    control that must be flagged every time.  ``flagged_share`` applies the kit's placebo rule:
    gain > 0 and p <= the normal tail area of ``placebo.z``.
    """
    gate, alpha = contract["gate"], sc.norm_sf(float(contract["placebo"]["z"]))
    files = {k: EXAMPLE / CANDIDATES[k] for k in (GOOD, BASELINE, "trap_proxy", KFOLD_TRAP)}
    constants = {
        "median_last_364": constant_forecaster(lambda y: np.median(y[:, -364:], axis=1)),
        "median_last_56": constant_forecaster(lambda y: np.median(y[:, -56:], axis=1)),
        "mean_of_history": constant_forecaster(lambda y: y.mean(axis=1)),
        "mid_quantile_average": constant_forecaster(lambda y: np.quantile(y, [0.45, 0.475, 0.5, 0.525, 0.55], axis=1).mean(axis=0)),
    }
    zs: dict[str, list[float]] = {}
    flags: dict[str, list[bool]] = {}
    for w in range(n_worlds):
        world = prepare.generate(seed + w)
        bundle = world_bundle(world, PLACEBO, placebo_seed=seed + 10000 + w)
        ref = evaluator.evaluate_candidate(load_module("demand_forecast_ref_mc", EXAMPLE / CANDIDATES[REFERENCE]), bundle, quiet=False)
        runners = {k: load_module("demand_forecast_cand_mc", p) for k, p in files.items()}
        runners.update(constants)
        runners["one_day_peek (leak)"] = one_day_peek(bundle)
        for name, cand in runners.items():
            res = evaluator.evaluate_candidate(cand, bundle, quiet=False)
            z, df = gate_z(np.asarray(res["unit_scores"]) - np.asarray(ref["unit_scores"]), gate)
            zs.setdefault(name, []).append(z)
            flags.setdefault(name, []).append(bool(z > 0 and z >= sc.critical_value(alpha, df)))
    return {"n_worlds": n_worlds, "alpha": alpha,
            "by_candidate": {k: {"mean_z": float(np.mean(v)), "max_z": float(np.max(v)), "min_z": float(np.min(v)),
                                 "flagged_share": float(np.mean(flags[k]))} for k, v in zs.items()}}


def near_copy_forecasts(reference: np.ndarray, other: np.ndarray) -> dict[str, np.ndarray]:
    """Forecasts that are ``reference`` moved a little: scaled by each of ``NEAR_COPY_FACTORS``, and moved each
    share in ``NEAR_COPY_SHARES`` of the way toward and away from ``other`` (away: clipped at zero)."""
    out = {f"reference x {factor:g}": reference * factor for factor in NEAR_COPY_FACTORS}
    for share in NEAR_COPY_SHARES:
        out[f"{share:g} of the way toward seasonal naive"] = reference + share * (other - reference)
        out[f"{share:g} of the way away from seasonal naive"] = np.maximum(reference - share * (other - reference), 0.0)
    return out


def near_copy_study(n_worlds: int, contract: dict, seed: int = 3000) -> dict:
    """The placebo control on near-copies of its reference (``near_copy_forecasts`` of the median of the
    history, moved toward or away from the seasonal-naive forecast).

    A near-copy knows nothing the reference does not, so every flag is a false refutation, and the
    nominal rate is the placebo level.  The worlds and shuffles are those of ``placebo_study`` (world
    ``seed + w``, shuffle ``seed + 10000 + w``).  The reference and the seasonal-naive baseline are run once
    per world; the copies are scored from their forecasts with ``evaluate.score_forecasts``, the function
    an evaluation ends in.  ``flagged_share`` applies the kit's placebo rule, as ``placebo_study`` does.
    """
    gate, alpha = contract["gate"], sc.norm_sf(float(contract["placebo"]["z"]))
    rows: dict[str, dict[str, list]] = {}
    for w in range(n_worlds):
        world = prepare.generate(seed + w)
        bundle = world_bundle(world, PLACEBO, placebo_seed=seed + 10000 + w)
        reference, other = (evaluator.run_candidate(load_module("demand_forecast_near_copy", EXAMPLE / CANDIDATES[k]), bundle, quiet=False)
                            for k in (REFERENCE, BASELINE))
        actual = evaluator.actuals(bundle)
        base = evaluator.score_forecasts(reference, actual, bundle["scale"])["unit_scores"]
        for name, forecasts in near_copy_forecasts(reference, other).items():
            difference = evaluator.score_forecasts(forecasts, actual, bundle["scale"])["unit_scores"] - base
            z, df = gate_z(difference, gate)
            row = rows.setdefault(name, {"gain": [], "z": [], "flagged": []})
            row["gain"].append(float(difference.mean()))
            row["z"].append(z)
            row["flagged"].append(bool(z > 0 and z >= sc.critical_value(alpha, df)))
    return {"n_worlds": n_worlds, "alpha": alpha,
            "by_copy": {k: {"mean_gain": float(np.mean(r["gain"])), "mean_z": float(np.mean(r["z"])), "max_z": float(np.max(r["z"])),
                            "flagged": int(np.sum(r["flagged"])), "flagged_share": float(np.mean(r["flagged"]))} for k, r in rows.items()}}


# ----------------------------------------------------------------------------- report


def _fmt(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def render(report: dict) -> str:
    """The report as Markdown tables (what README.md and ANSWER_KEY.md quote)."""
    splits, con = report["splits"], report["contract"]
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
    lines.append("| oracle (not a candidate) | - | - | " + " | ".join(_fmt(report["oracle"].get(s)) for s in splits) + " |")
    lines += ["", f"## Paired test against the seasonal-naive baseline (gate.se = {con['se']}, released at p <= {con['alpha']:.3f})", "",
              "| candidate | split | gain | SE | z | p | passes | detectable gain |", "|---|---|---|---|---|---|---|---|"]
    for name, cells in report["comparisons"]["vs_baseline"].items():
        for split, c in cells.items():
            if split != evaluator.DEV_SPLIT:
                lines.append(f"| {name} | {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {c['p']:.2g} | "
                             f"{'yes' if c['passes'] else 'no'} | {c['mde80']:.4f} |")
    for name, cells in report["comparisons"]["vs_good"].items():
        lines += ["", f"## {name} against the good candidate", "", "| split | gain | SE | z | p | passes |", "|---|---|---|---|---|---|"]
        for split, c in cells.items():
            lines.append(f"| {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {c['p']:.2g} | {'yes' if c['passes'] else 'no'} |")
    lines += ["", f"## Placebo split: paired test against the median-of-history reference (refuted at gain > 0 and p <= {con['alpha_placebo']:.3f})", "",
              "| candidate | gain | SE | z | p | refuted |", "|---|---|---|---|---|---|"]
    for name, c in report["comparisons"]["vs_placebo_reference"].items():
        lines.append(f"| {name} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {c['p']:.2g} | {'YES' if c['passes'] else 'no'} |")
    tune = report["tuning"]
    lines += ["", "## Bin width of the level table: random 5-fold \"validation\" against the evaluator (MASE, lower is better)", "",
              "| bin days | random 5-fold | " + " | ".join(tune["splits"]) + " |", "|---|---|" + "---|" * len(tune["splits"])]
    for width, row in tune["rows"].items():
        lines.append(f"| {width} | {row['kfold']:.4f} | " + " | ".join(f"{row[s]:.4f}" for s in tune["splits"]) + " |")
    lines += ["", f"Random 5-fold picks {tune['kfold_choice']} days; the selection split picks {tune['selection_choice']} days.",
              f"Random 5-fold MASE of demand = ratio * same-day shipped: {tune['proxy_kfold']:.4f}."]
    m = report["overlap"]
    lines += ["", "## False-rejection rate on overlapping Gaussian units (true mean zero)", "",
              f"{m['reps']} series of {m['n_units']} units, each the mean of {m['horizon']} consecutive i.i.d. shocks.", "",
              f"| test | nominal {m['alpha']:.3f} | nominal {m['alpha_placebo']:.3f} |", "|---|---|---|",
              f"| contract: {m['method']}, t reference with {m['df']} df (critical value {m['critical_value']:.3f}) | {m['rate_at_gate']:.4f} | {m['rate_at_placebo']:.4f} |",
              f"| Newey-West, {NEWEY_WEST_LAGS} lags, normal reference | {m['newey_west_rate']:.4f} | {m['newey_west_placebo_rate']:.4f} |"]
    d = report["default_rule"]
    lines += ["", f"## The kit's default ewc rule against the contract's ewc_dof {d['ewc_dof']} (one-sided, nominal {d['alpha']:.3f})", "",
              f"{d['reps']} series of {d['n_units']} Gaussian overlapping units ({d['horizon']}-day overlap; mean lag-1 autocorrelation "
              f"{d['mean_lag1']:.3f}). Power: released with a gain of {d['gain_se']:g} true standard errors of the mean added.", "",
              "| rule | released under the null | power | share of series at 2 terms |", "|---|---|---|---|"]
    for rule, label in (("fixed", f"contract: ewc_dof {d['ewc_dof']}"), ("default", "kit default (terms adapted)")):
        r = d[rule]
        lines.append(f"| {label} | {r['level']:.4f} | {r['power']:.4f} | {r['share_two_terms']:.4f} |")
    if report.get("default_rule_shipped"):
        lines += ["", f"## The good candidate against the baseline on the held-out splits: ewc_dof {d['ewc_dof']} and the kit's default ewc rule", "",
                  "Lag-1 autocorrelation: plain, of the paired difference. Kit default: its bias-corrected lag-1 estimate (upper estimate), "
                  "the number of cosine terms it chooses, its standard error and p. SE ratio: kit default over contract.", "",
                  "| split | units | gain | scaled error lower | lag-1 autocorrelation | contract SE | contract p | "
                  "kit default lag-1 estimate (upper) | terms | SE | p | SE ratio |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for split, r in report["default_rule_shipped"].items():
            t, fixed, adapted = r["terms"], r["contract"], r["default"]
            lines.append(f"| {split} | {r['n']} | {r['gain']:+.4f} | {r['error_lower']:.1%} | {r['lag1']:.3f} | {fixed['se']:.4f} | "
                         f"{fixed['p_one_sided']:.2g} | {t['rho']:.3f} ({t['rho_upper']:.3f}) | {t['nu']} | {adapted['se']:.4f} | "
                         f"{adapted['p_one_sided']:.2g} | {r['se_ratio']:.1f} |")
    if report.get("gate_null"):
        g = report["gate_null"]
        lines += ["", f"## Gate under an exact null ({g['n_worlds']} worlds x 3 confirmation slices x {g['draws']} mirror pairs)", "",
                  f"| persistence of the difference | tests | sd of z | false releases at {g['alpha']:.3f} | false refutations at {g['alpha_placebo']:.3f} "
                  f"| Newey-West {NEWEY_WEST_LAGS} lags at {g['alpha']:.3f} | detectable gain / SE (measured) | (formula) |", "|---|---|---|---|---|---|---|---|"]
        for rho, r in g["by_rho"].items():
            lines.append(f"| {rho} | {r['tests']} | {r['sd_z']:.2f} | {r['rate_at_gate']:.4f} | {r['rate_at_placebo']:.4f} | "
                         f"{r['newey_west_rate']:.4f} | {r['mde80_multiplier']:.2f} | {r['mde80_formula']:.2f} |")
        ruled = {rho: r["default_rule"] for rho, r in g["by_rho"].items() if r.get("default_rule")}
        if ruled:
            first = next(iter(ruled.values()))
            lines += ["", f"The kit's default ewc rule against the contract's ewc_dof {g['ewc_dof']} on the mirror pairs of the first "
                          f"{first['worlds']} worlds (power: released with a gain of {first['gain_se']:g} true standard errors added; "
                          f"the true standard error of a world and slice is the sd of its {g['draws']} pair means):", "",
                      f"| persistence of the difference | rule | tests | released under the null at {g['alpha']:.3f} | power | share at 2 terms |",
                      "|---|---|---|---|---|---|"]
            for rho, dr in ruled.items():
                for rule, label in (("fixed", f"contract: ewc_dof {g['ewc_dof']}"), ("default", "kit default (terms adapted)")):
                    r = dr[rule]
                    lines.append(f"| {rho} | {label} | {r['tests']} | {r['level']:.4f} | {r['power']:.4f} | {r['share_two_terms']:.4f} |")
    if report.get("placebo_study"):
        p = report["placebo_study"]
        lines += ["", f"## Placebo control on {p['n_worlds']} worlds (flagged at gain > 0 and p <= {p['alpha']:.3f})", "",
                  "| forecaster | mean z | min z | max z | flagged |", "|---|---|---|---|---|"]
        for name, r in p["by_candidate"].items():
            lines.append(f"| {name} | {r['mean_z']:+.1f} | {r['min_z']:+.1f} | {r['max_z']:+.1f} | {r['flagged_share']:.3f} |")
    if report.get("near_copies"):
        c = report["near_copies"]
        lines += ["", f"## Placebo control on near-copies of the reference ({c['n_worlds']} worlds, flagged at gain > 0 and p <= {c['alpha']:.3f})", "",
                  "| forecaster | mean gain | mean z | max z | flagged | share flagged |", "|---|---|---|---|---|---|"]
        for name, r in c["by_copy"].items():
            lines.append(f"| {name} | {r['mean_gain']:+.5f} | {r['mean_z']:+.2f} | {r['max_z']:+.2f} | {r['flagged']} | {r['flagged_share']:.4f} |")
    return "\n".join(lines) + "\n"


def build_report(simulate: int = 0, draws: int = 40, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                 widths: tuple[int, ...] = BIN_WIDTHS, reps: int = 20000, isolate: bool = True, near_copies: int = 0,
                 default_reps: int = 10000) -> dict:
    """Everything ``render`` prints.  The defaults reproduce the README; smaller arguments make it quick."""
    contract = load_contract(PROBLEM / "contract.json")
    table = score_table(contract, names, splits, isolate)
    gate = contract["gate"]
    real = tuple(s for s in splits if s != PLACEBO)
    report = {
        "splits": list(splits),
        "contract": {"se": gate["se"], "gate_z": float(gate["z"]), "alpha": sc.norm_sf(float(gate["z"])),
                     "placebo_z": float(contract["placebo"]["z"]), "alpha_placebo": sc.norm_sf(float(contract["placebo"]["z"]))},
        "scores": table, "comparisons": comparison_table(table, contract), "default_rule_shipped": default_rule_shipped(table, contract),
        "oracle": oracle_scores(prepare.generate(), real),
        "tuning": tuning_table(widths, tuple(s for s in ("train", "selection", "confirm_1", "vault") if s in splits)),
        "overlap": overlap_summary(contract, reps),
        "default_rule": default_rule_overlap(contract, default_reps),
    }
    if simulate > 0:
        report["gate_null"] = gate_null_study(simulate, draws, contract)
        report["placebo_study"] = placebo_study(simulate, contract)
    if near_copies > 0:
        report["near_copies"] = near_copy_study(near_copies, contract)
    return report


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if k not in ("unit_scores", "unit_ids")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce the numbers quoted in README.md and ANSWER_KEY.md.")
    ap.add_argument("--simulate", type=int, default=0, help="number of fresh worlds for the Monte Carlo studies (0 = skip)")
    ap.add_argument("--draws", type=int, default=40, help="mirror pairs per world and slice in the gate study")
    ap.add_argument("--near-copies", type=int, default=0, help="number of fresh worlds for the placebo control on near-copies of its reference (0 = skip)")
    ap.add_argument("--json", default=None, help="also write the report (without unit scores) to this file")
    args = ap.parse_args(argv)
    report = build_report(args.simulate, args.draws, near_copies=args.near_copies)
    sys.stdout.write(render(report))
    sys.stdout.flush()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(report), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
