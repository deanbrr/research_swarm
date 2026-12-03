# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Reproduce the numbers of the README section "The minimum gain" (not for swarm agents: it generates worlds with their truth).

    uv run tools/min_gain.py --jobs 6           the three studies at the size README.md quotes, in 6 processes
    uv run tools/min_gain.py --worlds 30        a quick look: a tenth of the worlds (the same tables with wider error bars)
    uv run tools/min_gain.py --json out.json    also write the numbers of every copy and every floor as JSON

Three studies on confirmation slices of freshly generated worlds.  Each has worlds of its own and
fixed seeds, so a run of a given size prints the same tables every time.

* over-trusting copy  Does the contract's paired test release a challenger that is worse on average?
                      The challenger is a copy of its incumbent that calls the safest deals safer than
                      the evidence warrants: every deal the incumbent puts below 0.08 gets a tenth of
                      that probability.  The incumbent is the oracle (all that can be known at the
                      decision), and then the good candidate.  300 worlds.
* built copies        How high must ``gate.min_effect`` be, so that a copy built to clear it is released
                      no more often than the level of the test allows?  The copy sets to zero the K
                      deals of a slice whose probability is nearest to q; the incumbent is the oracle.
                      63 copies (q from 0.15 to 0.6, K from 5 to 24), 600 worlds.
* cost of the floor   What does a minimum gain take from a challenger that is really better?  The good
                      candidate against the incumbent, the oracle against the good candidate, and the
                      forecast halfway between those two against the good candidate.  300 worlds.

The true gain of a copy, as the tables give it, is its gain over the incumbent averaged over every
slice of its study: a measured mean.  The report also gives the expected gain: what the copy gains
on average over the outcomes its deals can have, given the oracle's probabilities.  For a copy of
the oracle that is minus the mean squared change, so it is below zero on every slice.

Decisions are taken with the kit's own functions (``swarmlab.gate.paired_statistic`` and ``passes``,
``swarmlab.contract.check_health``) under the gate settings of the contract, with ``gate.min_effect``
set to each floor in turn: the tables show what a run would decide, not a re-implementation.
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
from pathlib import Path

sys.dont_write_bytecode = True  # prove.py, the evaluator and the candidates are imported by path; leave no __pycache__ in the example
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_LIMITS:
    os.environ.setdefault(_name, "1")  # the matrices here are small: one thread is faster, and it is what the evaluator's worker uses

import numpy as np  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
KIT = EXAMPLE.parents[1]
if str(KIT / "scripts") not in sys.path:
    sys.path.insert(0, str(KIT / "scripts"))

from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.contract import check_health, load_contract  # noqa: E402
from swarmlab.gate import paired_statistic  # noqa: E402
from swarmlab.gate import passes as gate_passes  # noqa: E402

PROBLEM = EXAMPLE / "problem"  # what a swarm is pointed at: contract, documents, baseline, evaluator, data


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prove = _load("coinvest_screen_prove_for_min_gain", EXAMPLE / "tools" / "prove.py")  # the generator, the oracle and the scoring come from there

ORACLE, GOOD = prove.ORACLE, prove.GOOD
CONFIRM = tuple(prove.CONFIRM)
WORLDS = 300  # fresh worlds of the first and of the third study; the second takes twice as many (the sizes README.md quotes)
MAX_WORLDS = 400  # with more, the worlds of the first study would run into the seeds of the second
OVER_TRUST, BUILT, COST = "over_trust", "built", "cost"
STUDIES = (OVER_TRUST, BUILT, COST)
FIRST_SEED = {OVER_TRUST: 9100, BUILT: 9500, COST: 12000}  # every study has worlds of its own: this seed and the ones after it
WORLD_FACTOR = {OVER_TRUST: 1, BUILT: 2, COST: 1}
FLOORS = (0.0, 0.0005, 0.001, 0.002, 0.003, 0.004)  # values of gate.min_effect; 0 is the test alone
OVER_TRUST_DESIGNS = tuple((cut, factor) for cut in (0.08, 0.12, 0.16) for factor in (0.1, 0.5))  # README.md quotes the first; the report has all
MIN_GROUP = 3  # a slice on which the incumbent puts fewer deals below the cut is left out of that copy's row
BUILT_DESIGNS = tuple((q, k) for q in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6) for k in (5, 6, 8, 10, 12, 16, 24))
GOOD_VS_INCUMBENT, ORACLE_VS_GOOD, HALFWAY_VS_GOOD = "good vs incumbent", "oracle vs good", "halfway vs good"
COST_PAIRS = {
    GOOD_VS_INCUMBENT: "`good.py`, against the incumbent",
    ORACLE_VS_GOOD: "the oracle, against `good.py`",
    HALFWAY_VS_GOOD: "the forecast halfway between `good.py` and the oracle, against `good.py`",
}
COST_FLOORS = (0.0, 0.002, 0.003, 0.004)  # the columns of the third table
INCUMBENT_LABELS = {ORACLE: "the oracle (all that can be known at the decision)", GOOD: "`good.py`"}  # the rows of the first table
INCUMBENT_SHORT = {ORACLE: "the oracle", GOOD: "`good.py`"}


# ------------------------------------------------------------------------- the copies


def over_trusting_copy(prob: np.ndarray, cut: float, factor: float) -> tuple[np.ndarray, np.ndarray]:
    """``prob`` with every value below ``cut`` multiplied by ``factor``, and the positions that were changed."""
    p = np.asarray(prob, dtype=float)
    group = np.flatnonzero(p < cut)
    copy = p.copy()
    copy[group] *= factor
    return copy, group


def built_copy(prob: np.ndarray, q: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``prob`` with the ``k`` values nearest to ``q`` set to zero, and their positions (of equally near values the earlier deals)."""
    p = np.asarray(prob, dtype=float)
    group = np.argsort(np.abs(p - q), kind="stable")[:k]
    copy = p.copy()
    copy[group] = 0.0
    return copy, group


def expected_gain(copy: np.ndarray, incumbent: np.ndarray, truth: np.ndarray) -> float:
    """What ``copy`` gains over ``incumbent`` on average over the outcomes, when a deal loses with probability ``truth``.

    The expected Brier score of a probability p for an outcome that is 1 with probability t is
    (p - t)^2 + t (1 - t), so the expected gain per deal is (incumbent - t)^2 - (copy - t)^2.  With
    the incumbent equal to ``truth`` that is -(copy - t)^2: no change of a true probability gains.
    """
    c, i, t = (np.asarray(x, dtype=float) for x in (copy, incumbent, truth))
    return float(np.mean((i - t) ** 2 - (c - t) ** 2))


def decide(challenger: dict, incumbent: dict, contract: dict) -> dict:
    """The contract's paired test of challenger > incumbent, and the gate's decision at every floor.

    Both arguments are evaluator results (``unit_ids``, ``unit_scores``, ``unit_clusters``; the
    challenger also ``metrics``).  The statistic is ``swarmlab.gate.paired_statistic`` under the
    contract's gate settings.  ``released[i]`` is ``swarmlab.gate.passes`` at ``gate.z`` with a
    minimum gain of ``FLOORS[i]``, for a challenger inside the health gates: a gain above the floor
    and a one-sided p-value at most the tail area of ``gate.z``.  ``released_wilcoxon`` is the same
    decision without a floor and with ``gate.require_wilcoxon`` set.
    """
    gate = contract["gate"]
    series = [{k: r[k] for k in ("unit_ids", "unit_scores", "unit_clusters")} for r in (challenger, incumbent)]
    stat = paired_statistic(contract, series[0], series[1])
    healthy = bool(check_health(contract.get("health", []), challenger["metrics"])["ok"])
    z, wilcoxon = float(gate["z"]), bool(gate.get("require_wilcoxon"))
    return {"gain": float(stat["delta"]), "se": float(stat["se"]),
            "released": [bool(healthy and gate_passes(stat, z, floor, wilcoxon)) for floor in FLOORS],
            "released_wilcoxon": bool(healthy and gate_passes(stat, z, 0.0, True))}


# ------------------------------------------------------------------- one world of a study


def fresh_slices(seed: int, splits: tuple[str, ...] = CONFIRM):
    """(split, the evaluator's bundle, the oracle's probability of every scored deal) for the slices of one fresh world."""
    world = prove.prepare.generate(seed)
    oracle = prove.prepare.oracle_probability(world, **prove.ORACLES[ORACLE])
    for split in splits:
        bundle = prove.world_bundle(world, split)
        yield split, bundle, oracle[bundle["table"]["deal_id"][bundle["scored"]]]  # deal ids are the row numbers of the world's table


def run_file(path: Path, bundle: dict) -> dict:
    """Score a shipped candidate file on a bundle in this process, from a module loaded afresh; the result carries ``prob``."""
    result = prove.in_process(prove.load_module("coinvest_screen_min_gain_candidate", path), bundle)
    if not result["valid"]:
        raise RuntimeError(f"{Path(path).name} could not be scored: {result['error']}")
    return result


def over_trust_world(seed: int, contract: dict, splits: tuple[str, ...] = CONFIRM) -> list[dict]:
    """The over-trusting copies of the oracle and of the good candidate on the slices of one world: one row per slice.

    ``copies[incumbent][i]`` belongs to ``OVER_TRUST_DESIGNS[i]``: the number of deals in the group,
    how many of them lost and how many the incumbent expected to lose, the copy's gain and expected
    gain, and the decisions of ``decide``.  It is None when the group has fewer than ``MIN_GROUP`` deals.
    """
    good_file = EXAMPLE / prove.CANDIDATES[GOOD]
    rows = []
    for split, bundle, oracle in fresh_slices(seed, splits):
        loss = np.asarray(bundle["actual"], dtype=float)
        starts = {ORACLE: oracle, GOOD: np.asarray(run_file(good_file, bundle)["prob"], dtype=float)}
        row: dict = {"seed": int(seed), "split": split, "deals": int(loss.size), "copies": {}}
        for incumbent, prob in starts.items():
            base = prove.score_rows(bundle, prob)
            cells: list = []
            for cut, factor in OVER_TRUST_DESIGNS:
                copy, group = over_trusting_copy(prob, cut, factor)
                if group.size < MIN_GROUP:
                    cells.append(None)
                    continue
                cell = decide(prove.score_rows(bundle, copy), base, contract)
                cell.update(group=int(group.size), losses=int(loss[group].sum()), expected_losses=float(prob[group].sum()),
                            expected_gain=expected_gain(copy, prob, oracle))
                cells.append(cell)
            row["copies"][incumbent] = cells
        rows.append(row)
    return rows


def built_world(seed: int, contract: dict, splits: tuple[str, ...] = CONFIRM) -> list[dict]:
    """Every copy of ``BUILT_DESIGNS`` against the oracle on the slices of one world: one row per slice, ``copies[i]`` per design."""
    rows = []
    for split, bundle, oracle in fresh_slices(seed, splits):
        loss = np.asarray(bundle["actual"], dtype=float)
        base = prove.score_rows(bundle, oracle)
        cells = []
        for q, k in BUILT_DESIGNS:
            copy, group = built_copy(oracle, q, k)
            cell = decide(prove.score_rows(bundle, copy), base, contract)
            cells.append({"losses": int(loss[group].sum()), "gain": cell["gain"], "expected_gain": expected_gain(copy, oracle, oracle),
                          "released": cell["released"]})
        rows.append({"seed": int(seed), "split": split, "deals": int(loss.size), "copies": cells})
    return rows


def cost_world(seed: int, contract: dict, splits: tuple[str, ...] = CONFIRM) -> list[dict]:
    """Three challengers that are really better, each against its incumbent, on the slices of one world: one row per slice."""
    good_file, incumbent_file = EXAMPLE / prove.CANDIDATES[GOOD], Path(contract["baseline"]["path"])
    rows = []
    for split, bundle, oracle in fresh_slices(seed, splits):
        good, incumbent = run_file(good_file, bundle), run_file(incumbent_file, bundle)
        best = prove.score_rows(bundle, oracle)
        halfway = prove.score_rows(bundle, 0.5 * (oracle + np.asarray(good["prob"], dtype=float)))
        pairs = {GOOD_VS_INCUMBENT: (good, incumbent), ORACLE_VS_GOOD: (best, good), HALFWAY_VS_GOOD: (halfway, good)}
        rows.append({"seed": int(seed), "split": split, "deals": int(len(good["unit_scores"])),
                     "pairs": {name: decide(a, b, contract) for name, (a, b) in pairs.items()}})
    return rows


WORLD_OF = {OVER_TRUST: over_trust_world, BUILT: built_world, COST: cost_world}


def study_tasks(worlds: int) -> list[tuple[str, int]]:
    """(study, seed) of every world of a run in which the first study has ``worlds`` worlds."""
    return [(study, FIRST_SEED[study] + w) for study in STUDIES for w in range(WORLD_FACTOR[study] * int(worlds))]


def run_studies(worlds: int, contract: dict, jobs: int = 1, splits: tuple[str, ...] = CONFIRM) -> tuple[dict, float]:
    """The rows of every study, by study, and the processor seconds they took.

    With ``jobs`` above 1 the worlds are dealt out to that many processes of this script, started
    with ``--worker`` (the way prove.py runs its studies, and like them with one numerical thread
    each).  A world depends on its seed alone and the rows come back in the order of the seeds, so
    the result does not depend on ``jobs``.
    """
    tasks = study_tasks(worlds)
    done: dict = {}
    if jobs <= 1 or len(tasks) <= 1:
        started = time.process_time()
        for study, seed in tasks:
            done[(study, seed)] = WORLD_OF[study](seed, contract, tuple(splits))
        cpu = time.process_time() - started
    else:
        jobs = min(int(jobs), len(tasks))
        env = dict(os.environ)
        env.update({name: "1" for name in THREAD_LIMITS})  # several processes with a thread pool each would fight over the cores
        cpu = 0.0
        with tempfile.TemporaryDirectory(prefix="coinvest-min-gain-") as folder:
            procs = []
            for part in range(jobs):
                target = Path(folder) / f"part-{part}.json"
                job = {"worlds": int(worlds), "jobs": jobs, "part": part, "splits": list(splits)}
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(job), str(target)]
                procs.append((subprocess.Popen(command, env=env), target))
            codes = [proc.wait() for proc, _ in procs]
            for code, (_, target) in zip(codes, procs):
                if code != 0 or not target.is_file():
                    raise RuntimeError("a study process failed")
                with open(target, "r", encoding="utf-8") as fh:
                    part_done = json.load(fh)
                cpu += float(part_done["cpu_seconds"])
                for study, seed, rows in part_done["worlds"]:
                    done[(study, int(seed))] = rows
    return {study: [row for s, seed in tasks if s == study for row in done[(s, seed)]] for study in STUDIES}, cpu


# ---------------------------------------------------------------------------- summaries


def _sample(rows: list[dict]) -> dict:
    seeds = sorted({r["seed"] for r in rows})
    return {"worlds": len(seeds), "slices": len(rows), "seeds": [seeds[0], seeds[-1]] if seeds else None}


def _share(flags) -> float | None:
    values = np.asarray(flags, dtype=float)
    return float(values.mean()) if values.size else None


def _se_over_worlds(flags, seeds) -> float | None:
    """Standard error of a share of slices, from the shares of the worlds (the slices of one world share its sponsors)."""
    worlds, index = np.unique(np.asarray(seeds), return_inverse=True)
    if worlds.size < 2:
        return None
    per_world = np.bincount(index, weights=np.asarray(flags, dtype=float)) / np.bincount(index)
    return float(per_world.std(ddof=1) / math.sqrt(worlds.size))


def summarise_over_trust(rows: list[dict]) -> dict:
    """Per incumbent and design of the over-trusting copy: the group, the true gain, and how often the copy is released.

    ``released`` and ``released_count`` have one entry per floor of ``FLOORS``, over the slices on
    which the group has at least ``MIN_GROUP`` deals (``slices``; ``left_out`` counts the others).
    ``released_when_none_loses`` and ``released_otherwise`` split the releases by the test alone
    into the slices on which no deal of the group lost and the rest.
    """
    out = dict(_sample(rows), min_group=MIN_GROUP, copies={})
    for incumbent in (ORACLE, GOOD):
        table = []
        for i, (cut, factor) in enumerate(OVER_TRUST_DESIGNS):
            cells = [r["copies"][incumbent][i] for r in rows]
            used = [c for c in cells if c is not None]
            row: dict = {"cut": cut, "factor": factor, "slices": len(used), "left_out": len(cells) - len(used)}
            if used:
                gain = np.array([c["gain"] for c in used])
                none_loses = np.array([c["losses"] == 0 for c in used])
                released = np.array([c["released"] for c in used], dtype=bool)
                row.update(
                    median_group=float(np.median([c["group"] for c in used])),
                    mean_losses=float(np.mean([c["losses"] for c in used])),
                    mean_expected_losses=float(np.mean([c["expected_losses"] for c in used])),
                    no_loss_share=float(none_loses.mean()),
                    true_gain=float(gain.mean()), true_gain_se=float(gain.std(ddof=1) / math.sqrt(gain.size)) if gain.size > 1 else None,
                    expected_gain=float(np.mean([c["expected_gain"] for c in used])),
                    released=[float(v) for v in released.mean(axis=0)], released_count=[int(v) for v in released.sum(axis=0)],
                    released_when_none_loses=_share(released[none_loses, 0]), released_otherwise=_share(released[~none_loses, 0]),
                    released_wilcoxon=float(np.mean([c["released_wilcoxon"] for c in used])),
                )
            table.append(row)
        out["copies"][incumbent] = table
    return out


def summarise_built(rows: list[dict]) -> dict:
    """Per built copy: its true gain and how often it is released at each floor; per floor: the copy released most often.

    ``most_successful[i]`` belongs to ``FLOORS[i]``: the first copy of ``BUILT_DESIGNS`` with the
    largest share of slices released (``q`` and ``k`` are None when no copy is released at all), that
    share, and its standard error over worlds.
    """
    out = dict(_sample(rows), copies=[], most_successful=[])
    seeds = [r["seed"] for r in rows]
    flags = np.array([[c["released"] for c in r["copies"]] for r in rows], dtype=bool)  # slice x copy x floor
    for i, (q, k) in enumerate(BUILT_DESIGNS):
        cells = [r["copies"][i] for r in rows]
        out["copies"].append({"q": q, "k": k, "no_loss_share": float(np.mean([c["losses"] == 0 for c in cells])),
                              "true_gain": float(np.mean([c["gain"] for c in cells])),
                              "expected_gain": float(np.mean([c["expected_gain"] for c in cells])),
                              "released": [float(v) for v in flags[:, i, :].mean(axis=0)]})
    for f, floor in enumerate(FLOORS):
        shares = [c["released"][f] for c in out["copies"]]
        best = int(np.argmax(shares))  # the first of equals
        q, k = BUILT_DESIGNS[best] if shares[best] > 0 else (None, None)
        out["most_successful"].append({"floor": floor, "q": q, "k": k, "released": shares[best], "released_se": _se_over_worlds(flags[:, best, f], seeds)})
    return out


def summarise_cost(rows: list[dict]) -> dict:
    """Per pair of ``COST_PAIRS``: mean gain, mean standard error, and the share of slices released at each floor of ``FLOORS``."""
    out = dict(_sample(rows), pairs={})
    for name in COST_PAIRS:
        cells = [r["pairs"][name] for r in rows]
        out["pairs"][name] = {"mean_gain": float(np.mean([c["gain"] for c in cells])), "mean_se": float(np.mean([c["se"] for c in cells])),
                              "released": [float(v) for v in np.array([c["released"] for c in cells], dtype=bool).mean(axis=0)]}
    return out


# ----------------------------------------------------------------------------- report


def _fmt(x, spec: str = ".3f") -> str:
    return "-" if x is None else format(x, spec)


def _where(sample: dict) -> str:
    return (f"{sample['slices']:,} confirmation slices of {sample['worlds']:,} fresh world{'' if sample['worlds'] == 1 else 's'} "
            f"(seeds {sample['seeds'][0]} to {sample['seeds'][1]})")


def render(report: dict) -> str:
    """The report as Markdown: the three tables in the form README.md shows them, and the sentences that quote the studies."""
    con, floors = report["contract"], report["floors"]
    at_contract = floors.index(con["min_effect"]) if con["min_effect"] in floors else None
    lines = [f"The contract's paired test: gate.se = {con['se']}, released at a one-sided p <= {con['alpha']:.3f} and a gain above gate.min_effect "
             f"(in the contract: {con['min_effect']:g}). In the studies below the minimum gain is set to each floor in turn; 0 is the test alone."]

    study = report[OVER_TRUST]
    cut, factor = OVER_TRUST_DESIGNS[0]
    quoted = {incumbent: table[0] for incumbent, table in study["copies"].items()}
    lines += ["", "## A copy that calls its safest deals safer than they are", "",
              f"Every deal the incumbent puts below {cut:g} gets {factor:g} of that probability. Measured on {_where(study)}.", "",
              "| incumbent | deals in the group (median) | true gain of the copy | slices on which none of them loses | released by the test alone | "
              f"of those slices | of the others | released with a minimum gain of {floors[1]:g} or more |", "|---|---|---|---|---|---|---|---|"]
    for incumbent, r in quoted.items():
        if not r["slices"]:
            lines.append(f"| {INCUMBENT_LABELS[incumbent]} | - | - | - | - | - | - | 0 of 0 |")
            continue
        lines.append(f"| {INCUMBENT_LABELS[incumbent]} | {r['median_group']:g} | {r['true_gain']:+.6f} | {r['no_loss_share']:.3f} | {r['released'][0]:.3f} | "
                     f"{_fmt(r['released_when_none_loses'])} | {_fmt(r['released_otherwise'])} | {r['released_count'][1]} of {r['slices']:,} |")
    lines.append("")
    for incumbent, r in quoted.items():
        if r["left_out"]:
            lines.append(f"On {r['left_out']} of the {study['slices']:,} slices {INCUMBENT_SHORT[incumbent]} puts fewer than {study['min_group']} deals "
                         f"below {cut:g}; those slices are not in its row.")
    shown = [(INCUMBENT_SHORT[incumbent], r) for incumbent, r in quoted.items() if r["slices"]]
    if shown:
        lines += ["With gate.require_wilcoxon set and no minimum gain the copy is released on "
                  + " and ".join(f"{r['released_wilcoxon']:.3f} ({label})" for label, r in shown) + " of the slices.",
                  "The true gain is the mean of the gains on those slices (standard error over slices: "
                  + " and ".join(_fmt(r["true_gain_se"], ".6f") for _, r in shown) + "). The expected gain, given the oracle's probabilities, is "
                  + " and ".join(f"{r['expected_gain']:+.6f}" for _, r in shown) + " on average."]

    study = report[BUILT]
    qs, ks = sorted({q for q, _ in BUILT_DESIGNS}), sorted({k for _, k in BUILT_DESIGNS})
    gains = [c["true_gain"] for c in study["copies"]]
    lines += ["", "## Copies built to clear a minimum gain", "",
              f"The K deals of a slice whose probability is nearest to q are set to zero; the incumbent is the oracle. {len(BUILT_DESIGNS)} copies "
              f"(q from {qs[0]:g} to {qs[-1]:g}, K from {ks[0]} to {ks[-1]}) on {_where(study)}.", "",
              "| minimum gain | " + " | ".join(f"{m['floor']:g}" for m in study["most_successful"]) + " |", "|---|" + "---|" * len(floors),
              "| share of slices on which the most successful copy is released | " + " | ".join(f"{m['released']:.3f}" for m in study["most_successful"]) + " |",
              "| that copy (q, K) | " + " | ".join("none" if m["q"] is None else f"{m['q']:g}, {m['k']}" for m in study["most_successful"]) + " |", "",
              f"True gain of the copies: {min(gains):+.6f} to {max(gains):+.6f}; {sum(g < 0 for g in gains)} of {len(gains)} are worse on average. "
              f"Expected gain, given the oracle's probabilities: {min(c['expected_gain'] for c in study['copies']):+.6f} to "
              f"{max(c['expected_gain'] for c in study['copies']):+.6f}."]
    if at_contract is not None:
        m = study["most_successful"][at_contract]
        lines.append(f"At the contract's minimum gain of {m['floor']:g} the most successful copy is released on {m['released']:.3f} of the slices "
                     f"(standard error over worlds {_fmt(m['released_se'])}).")

    study = report[COST]
    columns = [floors.index(f) for f in COST_FLOORS]
    lines += ["", "## What the floor costs a challenger that is really better", "", f"Share of slices released, on {_where(study)}.", "",
              "| challenger, against its incumbent | mean gain | mean SE | " + " | ".join("no floor" if f == 0 else f"{f:g}" for f in COST_FLOORS) + " |",
              "|---|---|---|" + "---|" * len(columns)]
    for name, label in COST_PAIRS.items():
        r = study["pairs"][name]
        lines.append(f"| {label} | {r['mean_gain']:+.4f} | {r['mean_se']:.4f} | " + " | ".join(f"{r['released'][c]:.3f}" for c in columns) + " |")
    r = study["pairs"][HALFWAY_VS_GOOD]
    lines += ["", f"A second release: the forecast halfway between `good.py` and the oracle gains {r['mean_gain']:.4f} over `good.py` on average, with a "
                  f"standard error of {r['mean_se']:.4f} on average, and the test alone releases it on {100 * r['released'][0]:.1f}% of the {study['slices']:,} slices"
                  + (f" ({100 * r['released'][at_contract]:.1f}% with the contract's minimum gain of {floors[at_contract]:g})." if at_contract is not None else ".")]

    run = report.get("run")
    if run:
        lines += ["", "## This run", "",
                  f"Python {run['python']}, numpy {run['numpy']}, scipy {run['scipy']}; {run['seconds']:.0f} seconds in {run['jobs']} process(es), "
                  f"{run['cpu_seconds']:.0f} seconds of processor time."]
    return "\n".join(lines) + "\n"


def build_report(worlds: int = WORLDS, jobs: int = 1, splits: tuple[str, ...] = CONFIRM) -> dict:
    """Everything ``render`` prints.  The defaults reproduce README.md; fewer worlds (or one slice a world) make it quick."""
    started = time.perf_counter()
    contract = load_contract(PROBLEM / "contract.json")
    gate = contract["gate"]
    rows, cpu = run_studies(worlds, contract, jobs, splits)
    report = {
        "contract": {"se": gate["se"], "gate_z": float(gate["z"]), "alpha": sc.norm_sf(float(gate["z"])),
                     "min_effect": float(gate.get("min_effect", 0.0) or 0.0)},
        "floors": list(FLOORS), "splits": list(splits),
        OVER_TRUST: summarise_over_trust(rows[OVER_TRUST]), BUILT: summarise_built(rows[BUILT]), COST: summarise_cost(rows[COST]),
    }
    import scipy

    report["run"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "seconds": time.perf_counter() - started, "cpu_seconds": cpu, "jobs": max(1, min(int(jobs), len(study_tasks(worlds))))}
    return report


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--worker"]:
        if len(argv) != 3:
            return 2
        job = json.loads(argv[1])
        contract = load_contract(PROBLEM / "contract.json")
        tasks = study_tasks(int(job["worlds"]))[int(job["part"])::int(job["jobs"])]
        done = [[study, seed, WORLD_OF[study](seed, contract, tuple(job["splits"]))] for study, seed in tasks]
        with open(argv[2], "w", encoding="utf-8") as fh:
            json.dump({"cpu_seconds": time.process_time(), "worlds": _jsonable(done)}, fh)
        return 0
    ap = argparse.ArgumentParser(description="Reproduce the numbers of the README section on the minimum gain.")
    ap.add_argument("--worlds", type=int, default=WORLDS,
                    help=f"fresh worlds of the first and of the third study; the second takes twice as many (default {WORLDS}, what README.md quotes; "
                         f"at most {MAX_WORLDS})")
    ap.add_argument("--jobs", type=int, default=1, help="processes")
    ap.add_argument("--json", default=None, help="also write the report, with every copy and every floor, to this file")
    args = ap.parse_args(argv)
    if not 1 <= args.worlds <= MAX_WORLDS:
        ap.error(f"--worlds must be between 1 and {MAX_WORLDS}")
    report = build_report(args.worlds, args.jobs)
    sys.stdout.write(render(report))
    sys.stdout.flush()
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(_jsonable(report), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
