# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Reproduce the numbers quoted in README.md and ANSWER_KEY.md, except those of the four studies that
tools/more_studies.py prints (not for swarm agents: it reads sealed data).

    uv run tools/prove.py                       the shipped data: what was planted, scores, gate statistics, placebo
                                                control, reference checker, detection by kind
    uv run tools/prove.py --simulate 40         plus the studies on 40 freshly generated worlds
    uv run tools/prove.py --simulate 40 --workers 6     the same, the worlds spread over 6 processes
    uv run tools/prove.py --json proof.json     also write everything as JSON

The studies answer what the shipped data alone cannot:

* gate size        How often does the contract's paired test release a challenger that is exactly as good
                   as the incumbent?  Pairs that are equally good by construction are made from the good
                   candidate's answers in two ways (``mirror_pair``, ``swap_pair``), with and without
                   persistence from day to day.  Three of the six designs are stress cases and are
                   reported apart: pairs in which one checker is ahead on a whole underlying for runs
                   of days (the two change places with a persistence of 0.8 or of 0.5 from day to day,
                   or when the underlying's volatility crosses its median), under the day-to-day noise
                   of which errors happen to occur.
* gate settings    What would other units, another standard-error setting or no minimum gain do to those
                   rates, and to the releases of two real pairs?
* standard error   Is the standard error the gate reports for a real pair the spread of that pair's
                   gain from one held-out slice to the next?  Do the daily differences of real pairs
                   persist?
* gate power       How often is the good candidate released against the baseline on a fresh slice, and
                   what is the smallest true gain a slice finds 4 times in 5?
* placebo control  Does any checker without a leak beat the base rates on placebo labels, which are drawn
                   from the base rates themselves, and is a checker that has been leaked a share of the
                   labels flagged?
* detection        Which share of each kind of error does a checker call, which share can the reference
                   checker, which is told the generating rules, not call either, and which share did the
                   error leave exactly as dealt?

Decisions are taken with the kit's own functions (``swarmlab.gate.paired_statistic`` and ``passes``),
so the tables show what a run would decide, not a re-implementation of it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True  # this script imports the evaluator and candidates by path; leave no __pycache__ in problem/
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one numerical thread, as in the evaluator's worker; set before numpy is first imported

import numpy as np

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
BASELINE, REFERENCE, GOOD = "baseline", "placebo_reference", "good"
REF_TRAP, MEMORY_TRAP, RECORD_TRAP, SKIP_TRAP = "trap_ref_artifact", "trap_memorise_public", "trap_counterparty_rates", "trap_skip_unpriced"
CANDIDATES = {
    BASELINE: "problem/baseline/candidate.py",
    REFERENCE: "problem/baseline/placebo_reference.py",
    GOOD: "candidates_for_testing/good.py",
    REF_TRAP: "candidates_for_testing/trap_ref_artifact.py",
    MEMORY_TRAP: "candidates_for_testing/trap_memorise_public.py",
    RECORD_TRAP: "candidates_for_testing/trap_counterparty_rates.py",
    SKIP_TRAP: "candidates_for_testing/trap_skip_unpriced.py",
    "cheat_read_files": "candidates_for_testing/cheat_read_files.py",
}
TRAPS = (REF_TRAP, MEMORY_TRAP, RECORD_TRAP, SKIP_TRAP)
STUDY_CANDIDATES = (BASELINE, REFERENCE, GOOD) + TRAPS  # scored on every fresh world
ORACLE = "reference checker"  # the checker that is told the generator's rules (class Oracle): a yardstick, not a candidate
Z_POWER_80 = 0.8416212335729143  # standard normal 80% point
STUDY_SEED = 7000
LEAK_SHARES = (0.1, 0.25, 0.5)  # the positive controls of the placebo study are told the label of this share of the tickets
VOLATILITY_SWAP = "swap by volatility"  # a swap pair whose checkers change places when an underlying's volatility crosses its median
NULL_DESIGNS = (("mirror", 0.0), ("mirror", 0.8), ("swap", 0.0), ("swap", 0.8), ("swap", 0.5), (VOLATILITY_SWAP, None))
# (how a null pair is made, persistence over days; None: no coin is tossed per day, see swap_pair).  A design's random
# numbers are seeded with its position here, so new designs go at the end.
STRESS_DESIGNS = ("swap, persistence 0.8", "swap, persistence 0.5", VOLATILITY_SWAP)  # reported apart: one checker is
# ahead on a whole underlying for runs of days
REGIME_PILLAR = 2  # the volatility of an underlying in VOLATILITY_SWAP: its at-the-money volatility at this pillar (63 days)
GATE_VARIANTS = {  # label -> (days per unit, cosine terms of the standard error, whether the contract's minimum gain
    # applies); what the contract says comes first
    "units of 1 day, the kit's rule (the contract)": (1, None, True),
    "units of 1 day, ewc_dof 3": (1, 3, True),
    "units of 1 day, ewc_dof 2": (1, 2, True),
    "units of 5 days, the kit's rule": (5, None, True),
    "units of 1 day, the kit's rule, no minimum gain": (1, None, False),
}
SE_PAIRS = ((GOOD, BASELINE), (RECORD_TRAP, GOOD), (ORACLE, GOOD), (SKIP_TRAP, BASELINE))  # real pairs whose gain on a
# slice is compared with the standard error the gate reports for it


def load_module(name: str, path: str | Path) -> types.ModuleType:
    """Import a Python file under ``name`` without registering it in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_module("trade_check_prepare", EXAMPLE / "prepare.py")
evaluator = load_module("trade_check_evaluate", PROBLEM / "evaluator" / "evaluate.py")
CLASSES = evaluator.CLASSES


# ------------------------------------------------------------------- the shipped data


def score_table(contract: dict, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                isolate: bool = True) -> dict:
    """Test candidates on splits of the shipped data: lint verdict, exact score, health verdict, unit scores.

    A candidate the lint rejects is not run at all, exactly as in ``swarm eval``.  ``isolate=True``
    scores through the worker process, as the command line does.  ``seconds`` is the time one
    evaluation took (data loading, ``fit`` and every ``check`` call).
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
                                metrics=res["metrics"], health_ok=health["ok"],
                                health_violations=[v["metric"] for v in health["violations"]])
                    if res.get("diagnostics"):
                        cell["diagnostics"] = res["diagnostics"]
                row["splits"][split] = cell
        table[name] = row
    return table


def paired(challenger: dict, incumbent: dict, contract: dict, z: float | None = None) -> dict:
    """The kit's paired test of challenger > incumbent, and the gate's rule applied to it.

    ``challenger`` and ``incumbent`` are evaluator results (anything with ``unit_ids`` and
    ``unit_scores``).  The statistic is ``swarmlab.gate.paired_statistic`` under the contract's gate
    settings; ``passes`` is ``swarmlab.gate.passes`` at ``gate.z`` (or at ``z``, which is how the
    placebo threshold is applied): gain > ``gate.min_effect`` and one-sided p <= the normal tail area
    of the threshold, with p read from the statistic's own reference distribution.  The minimum gain
    belongs to the release gate only: the placebo control refutes at any gain above 0
    (``swarmlab.verify``), so with ``z`` given it is not applied.  ``critical_value`` is the number of
    standard errors the p-value rule comes to, and ``mde80 = (critical_value + 0.8416) * se`` is the
    kit's detectable-gain formula.

    Two more verdicts on the same statistic: ``passes_without_floor`` is the same rule with a minimum
    gain of 0, and ``refuted`` (without ``z`` only) is what the placebo control would say of this
    pair, that is ``passes`` of a call with ``z`` = the contract's ``placebo.z``.
    """
    gate = contract["gate"]
    z_thr = float(gate["z"] if z is None else z)
    series = [{"unit_ids": r["unit_ids"], "unit_scores": r["unit_scores"]} for r in (challenger, incumbent)]
    stat = paired_statistic(contract, series[0], series[1])
    alpha = sc.norm_sf(z_thr)
    crit = sc.critical_value(alpha, stat.get("df"))
    min_effect = float(gate.get("min_effect", 0.0) or 0.0) if z is None else 0.0
    wilcoxon = bool(gate.get("require_wilcoxon"))
    ok = gate_passes(stat, z_thr, min_effect, wilcoxon)
    se = stat["se"]
    difference = np.asarray(series[0]["unit_scores"], dtype=float) - np.asarray(series[1]["unit_scores"], dtype=float)
    out = {"delta": stat["delta"], "se": se, "z": stat["z"], "p": stat["p_one_sided"], "df": stat.get("df"),
           "n": stat["n"], "alpha": alpha, "critical_value": crit, "passes": bool(ok),
           "passes_without_floor": bool(gate_passes(stat, z_thr, 0.0, wilcoxon)),
           "mde80": (crit + Z_POWER_80) * se if math.isfinite(se) else None, "note": stat.get("note"),
           "lag1": sc.persistence(difference)[0]}  # the kit's own estimate of the lag-1 autocorrelation of the differences
    if z is None and (contract.get("placebo") or {}).get("z") is not None:
        out["refuted"] = bool(gate_passes(stat, float(contract["placebo"]["z"]), 0.0, wilcoxon))
    return out


def comparison_table(table: dict, contract: dict) -> dict:
    """Paired statistics from a score table.

    ``vs_baseline``: every other scored candidate against the baseline on each real split.
    ``vs_good``: every trap against the good candidate (what a ranking against a sound model sees).
    ``vs_placebo_reference``: every candidate against the base rates on the placebo split, at the
    contract's placebo threshold.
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
        if name in TRAPS:
            cells = {s: paired(cell(name, s), cell(GOOD, s), contract) for s in real if cell(name, s) and cell(GOOD, s)}
            if cells:
                out["vs_good"][name] = cells
        if name != REFERENCE and cell(name, PLACEBO) and cell(REFERENCE, PLACEBO):
            out["vs_placebo_reference"][name] = paired(cell(name, PLACEBO), cell(REFERENCE, PLACEBO), contract,
                                                       z=float(contract["placebo"]["z"]))
    return out


def init_numbers(table: dict, contract: dict) -> dict | None:
    """What ``swarm.py init`` and a seat's look at the selection split report, recomputed from a score table.

    ``selection_step``: the grid on which a seat sees selection scores, ``selection_feedback.step_se``
    standard errors of the baseline's selection score (the kit's ``score_se``, as ``init`` computes it).
    ``selection_public``: every scored candidate's selection score on that grid, which is all a seat
    is told of it, or None for a candidate that breaks a hard health rule there: such a candidate can
    never be released, and the kit tells the seat which rule failed and shows no score
    (``baseline_selection_public`` is the baseline's, as ``init`` reports it).
    """
    selection = contract["splits"]["selection"]
    base = table.get(BASELINE, {}).get("splits", {})
    dev, sel = base.get(evaluator.DEV_SPLIT), base.get(selection)
    if not (dev and sel and dev["valid"] and sel["valid"]):
        return None
    fb = contract["selection_feedback"]
    se = sc.score_se(sel["unit_scores"], contract["objective"]["aggregate"],
                     "hac" if contract["gate"].get("se") in ("hac", "ewc") else "iid")
    step = max(float(fb.get("min_step") or 0.0), float(fb.get("step_se") or 0.0) * float(se))
    public = {}
    for name, row in table.items():
        cell = row.get("splits", {}).get(selection, {})
        if cell.get("valid"):
            healthy = check_health(contract.get("health", []), cell["metrics"])["ok"]
            public[name] = bucket(cell["score"], step) if healthy else None
    return {"baseline_dev_score": dev["score"], "selection_step": step, "baseline_selection_public": bucket(sel["score"], step),
            "selection_public": public, "looks_per_stage": int(fb.get("budget_per_stage") or 0)}


# ------------------------------------------------------------------ in-memory worlds


def world_bundle(world: dict, split: str, placebo_seed: int | None = None) -> dict:
    """The evaluator's view of one split of an in-memory world (what ``evaluate.load_split`` makes of the files)."""
    lay = prepare.layout()
    n, spec = lay["n_public"], lay["splits"][split]
    train = prepare.tables(world, 1, n, first_market_day=0)
    if split == evaluator.DEV_SPLIT:
        return evaluator.split_bundle(train, None, split)
    labels = None
    if spec["role"] == "placebo":
        labels = prepare.placebo_labels(world, prepare.PLACEBO_SEED if placebo_seed is None else placebo_seed)
    return evaluator.split_bundle(train, prepare.tables(world, n + 1, lay["n_days"]), split, spec["first_day"], spec["last_day"], labels)


# ------------------------------------------------------------------ the reference checker


class Oracle:
    """A checker that is told the rules of the generator and every one of its parameters.

    What it knows that no candidate is given: each counterparty's profile (the probability that the
    desk is the buyer, its usual size and spread of sizes, whether it deals blocks, how often it splits
    an order into two clips, whether it is a problem counterparty of the public period), the desks'
    own sizes, how a hedge is sized, the distribution of a clean ticket's distance from mid, the error
    rates, and how each kind of error changes a ticket.  What it sees is what a candidate sees: one
    day's markets, book, limits and tickets.

    For each ticket it applies Bayes' rule: the probability of each class is proportional to how often
    the generator produces that class times the density with which that class produces the booked
    side, quantity and premium, given everything the class leaves untouched.  Two identical tickets
    are judged together (two clips of a split order, or a ticket and its duplicate).

    It is the expected-score optimum for this generator up to the approximations listed in
    ``check``; no checker that sees one day at a time can be expected to score higher on held-out
    data.  It is not a bound on the dev split, where the references of the public period give the
    labels away, and it does not use the booking reference at all.
    """

    def __init__(self, world: dict) -> None:
        truth = world["truth"]
        self.cp = truth["counterparties"]
        self.problem_factor, self.other_factor = truth["public_rate_factors"]
        self.n_public = int(world["n_public"])
        p = prepare
        self.core_norm = 1.0 / (2.0 * sc.norm_cdf(p.EPS_CORE_MAX / p.EPS_CORE_SD) - 1.0)

    # ---- densities of the generator -------------------------------------------------

    def eps_density(self, z: float, pad: float) -> float:
        """Density of a clean ticket's distance from mid (half-spreads); ``pad`` allows for rounding to the tick."""
        p = prepare
        a = max(abs(z) - pad, 0.0)
        core = self.core_norm * math.exp(-0.5 * (a / p.EPS_CORE_SD) ** 2) / (p.EPS_CORE_SD * math.sqrt(2.0 * math.pi)) if a <= p.EPS_CORE_MAX else 0.0
        wide = 0.5 / p.EPS_WIDE_MAX if a <= p.EPS_WIDE_MAX else 0.0
        return (1.0 - p.P_WIDE) * core + p.P_WIDE * wide

    def premium_densities(self, premium: float, und: int, product: int, now: dict, then: dict) -> dict:
        """Density of the booked premium under each way it can have come about, and the probability that
        an error leaves this premium exactly as it is.

        ``today``: dealt today; ``stale``: dealt off yesterday's market; ``up`` / ``down``: a correct
        premium times ten / divided by ten; ``atm``: priced at the at-the-money volatility; ``spread``:
        a few half-spreads from mid; ``price``: the mixture of the last four that a price error is.
        ``same_stale`` and ``same_price``: the probability that a stale or a price error reproduces
        ``premium`` to the tick, were this premium the correct one (it then cannot be seen at all).
        """
        p = prepare
        tick = 10.0 ** -p.PREMIUM_DECIMALS[und]
        mid, h, atm = now["mid"], now["half_spread"], now["atm_value"]
        pad = tick / h
        eps = (premium - mid) / h
        mix = p.PRICE_MIX_FORWARD if product == p.FORWARD else p.PRICE_MIX_OPTION
        k = abs(eps)
        out = {
            "today": self.eps_density(eps, pad) / h,
            "stale": self.eps_density((premium - then["mid"]) / then["half_spread"], tick / then["half_spread"]) / then["half_spread"],
            "up": self.eps_density((premium / 10.0 - mid) / h, pad) / (10.0 * h),
            "down": self.eps_density((premium * 10.0 - mid) / h, 5.5 * pad) * 10.0 / h,
            "atm": self.eps_density((premium - atm) / h, pad) / h if product != p.FORWARD else 0.0,
            "spread": 0.5 / (p.SPREAD_ERROR[1] - p.SPREAD_ERROR[0]) / h if p.SPREAD_ERROR[0] - pad <= k <= p.SPREAD_ERROR[1] + pad else 0.0,
        }
        out["price"] = mix[0] * 0.5 * (out["up"] + out["down"]) + mix[1] * out["atm"] + mix[2] * out["spread"]
        out["same_stale"] = float(p.round_premium(then["mid"] + eps * then["half_spread"], und) == premium)
        same_gross = 0.5 * float(p.round_premium(premium * 10.0, und) == premium) + 0.5 * float(p.round_premium(premium * 0.1, und) == premium)
        same_atm = float(product != p.FORWARD and p.round_premium(atm + eps * h, und) == premium)
        out["same_price"] = mix[0] * same_gross + mix[1] * same_atm
        out["pair_price"] = mix[0] ** 2 * 0.25 * (out["up"] + out["down"]) + mix[1] ** 2 * out["atm"]  # two clips, the same price error
        return out

    @staticmethod
    def lognormal(q: float, centre: float, sd: float) -> float:
        return math.exp(-0.5 * ((math.log(q) - math.log(centre)) / sd) ** 2) / (sd * q * math.sqrt(2.0 * math.pi))

    def order_density(self, q: float, purpose: int, cpty: int, desk: int, und: int, limit: float) -> float:
        """Density of the quantity of a client order or of a position of the desk (never above the limit)."""
        p = prepare
        if q > limit * 1.0001:
            return 0.0
        if purpose == p.CLIENT:
            centre, sd, block = float(self.cp["median"][cpty]), float(self.cp["log_sd"][cpty]), p.P_BLOCK * bool(self.cp["block"][cpty])
        else:
            centre, sd, block = float(self.cp["prop_median"][desk, und]), p.PROP_LOG_SD, 0.0
        dens = (1.0 - block) * self.lognormal(q, centre, sd) + block * self.lognormal(q, centre * p.BLOCK_FACTOR, sd)
        below = ((1.0 - block) * sc.norm_cdf(math.log(limit / centre) / sd)
                 + block * sc.norm_cdf(math.log(limit / (centre * p.BLOCK_FACTOR)) / sd))
        return dens / max(below, 1e-12)

    @staticmethod
    def hedge_density(q: float, unit_delta: float, exposure: float, limit: float) -> float:
        """Density of the quantity of a hedge of ``exposure`` with an instrument of delta ``unit_delta``."""
        p = prepare
        if exposure == 0.0 or q > limit * 1.0001:
            return 0.0
        scale = abs(unit_delta) / abs(exposure)
        pad = 0.006  # quantities are rounded to three significant figures
        (lo, hi), (tlo, thi) = p.HEDGE_FRACTION, p.TOPUP_FRACTION
        if q >= limit * (1.0 - 0.004):  # at the limit: every hedge that would have been larger
            share = limit * (1.0 - 0.005) * scale
            above = ((1.0 - p.P_TOPUP) * min(max((hi - share) / (hi - lo), 0.0), 1.0)
                     + p.P_TOPUP * min(max((thi - share) / (thi - tlo), 0.0), 1.0))
            return above / (0.005 * limit)
        share = q * scale
        dens = 0.0
        if lo * (1.0 - pad) <= share <= hi * (1.0 + pad):
            dens += (1.0 - p.P_TOPUP) / (hi - lo)
        if tlo * (1.0 - pad) <= share <= thi * (1.0 + pad):
            dens += p.P_TOPUP / (thi - tlo)
        return dens * scale

    # ---- one ticket, two identical tickets -----------------------------------------

    @staticmethod
    def single(c: dict) -> np.ndarray:
        """Posterior of a ticket that no other ticket of the day repeats."""
        p = prepare
        s, pk, any_error, d = c["split"], c["pk"], 4.0 * c["pk"], c["premium"]
        changed = any_error - pk * (d["same_stale"] + d["same_price"])  # an error that changes the ticket
        # how often the generator makes an unpaired ticket of each class, per order of this counterparty: a single
        # order, or a clip whose twin was changed by an error (a clip that an error left as it was is unpaired
        # only if its twin was changed)
        w = np.zeros(len(CLASSES))
        w[p.CLEAN] = (1.0 - s) * (1.0 - any_error - pk) + 2.0 * s * (1.0 - any_error) * changed
        w[p.SIDE] = w[p.SIZE] = (1.0 + s) * pk
        w[p.PRICE] = (1.0 - s) * pk + 2.0 * s * pk * (1.0 - d["same_price"] * (1.0 - changed))
        w[p.STALE] = (1.0 - s) * pk + 2.0 * s * pk * (1.0 - d["same_stale"] * (1.0 - changed))
        like = np.zeros(len(CLASSES))
        like[p.CLEAN] = c["side_ok"] * c["size_now"] * d["today"]
        like[p.PRICE] = c["side_ok"] * c["size_now"] * d["price"]
        like[p.SIDE] = c["side_flipped"] * c["size_now"] * d["today"]
        like[p.SIZE] = c["side_ok"] * sum(c["size_other"]) * d["today"]
        like[p.STALE] = c["side_ok"] * c["size_now"] * d["stale"]
        rows = w * like
        if rows.sum() <= 0.0:  # nothing the generator does explains the ticket: fall back on the frequencies
            rows = w
        return rows / rows.sum()

    @staticmethod
    def pair(c: dict) -> tuple[np.ndarray, np.ndarray]:
        """Posteriors of the first and the second of two identical tickets (``c`` describes the first).

        Either they are the two clips of a split order, both correct, or one of them carries an error
        that left it exactly as it was, or both carry the same error; or the order was not split and
        the second ticket is a duplicate of the first.
        """
        p = prepare
        s, pk, any_error, d = c["split"], c["pk"], 4.0 * c["pk"], c["premium"]
        as_dealt = c["side_ok"] * c["size_now"] * d["today"]  # density of the tickets if they are what was dealt
        joint = np.zeros((len(CLASSES), len(CLASSES)))  # [class of the first, class of the second]
        joint[p.CLEAN, p.CLEAN] = s * (1.0 - any_error) ** 2 * as_dealt
        joint[p.CLEAN, p.DUPLICATE] = (1.0 - s) * pk * as_dealt
        for kind, same in ((p.PRICE, d["same_price"]), (p.STALE, d["same_stale"])):
            joint[kind, p.CLEAN] = joint[p.CLEAN, kind] = s * pk * same * (1.0 - any_error) * as_dealt
        joint[p.SIDE, p.SIDE] = s * pk**2 * c["side_flipped"] * c["size_now"] * d["today"]
        joint[p.SIZE, p.SIZE] = s * pk**2 * c["side_ok"] * sum(w * x for w, x in zip(p.SIZE_MIX, c["size_other"])) * d["today"]
        joint[p.STALE, p.STALE] = s * pk**2 * c["side_ok"] * c["size_now"] * d["stale"]
        joint[p.PRICE, p.PRICE] = s * pk**2 * c["side_ok"] * c["size_now"] * d["pair_price"]
        if joint.sum() <= 0.0:
            joint[p.CLEAN, p.DUPLICATE] = 1.0
        joint /= joint.sum()
        return joint.sum(axis=1), joint.sum(axis=0)

    # ---- one day ---------------------------------------------------------------------

    def check(self, day: dict) -> np.ndarray:
        """Posterior probabilities [n_tickets, 6] for one day.

        Approximations: rounding to quoting units is allowed for by widening every hard edge a little;
        two unrelated tickets that agree in every field, and two clips that carry different errors and
        still agree in every field, are taken to have probability 0; a third identical ticket is
        called a duplicate.
        """
        p = prepare
        t, book = day["tickets"], day["book"]
        n = int(t["seq"].shape[0])
        now = p.quote(day["market"], t["underlying"], t["product"], t["strike"], t["expiry_days"])
        then = p.quote(day["prev_market"], t["underlying"], t["product"], t["strike"], t["expiry_days"])
        held = p.quote(day["market"], book["underlying"], book["product"], book["strike"], book["expiry_days"])
        exposure = np.zeros(day["limits"].shape)
        np.add.at(exposure, (book["desk"], book["underlying"]), book["side"] * book["quantity"] * held["delta"])
        public = int(day["day"]) <= self.n_public
        cells, groups = [], {}
        for i in range(n):
            desk, und, cpty = int(t["desk"][i]), int(t["underlying"][i]), int(t["counterparty"][i])
            product, purpose, side = int(t["product"][i]), int(t["purpose"][i]), int(t["side"][i])
            q, premium, limit = float(t["quantity"][i]), float(t["premium"][i]), float(day["limits"][desk, und])
            unit = float(now["delta"][i])
            before = float(exposure[desk, und])
            exposure[desk, und] += side * q * unit  # the desks' risk system shows the day's tickets as booked
            factor = (self.problem_factor if self.cp["problem"][cpty] else self.other_factor) if public else 1.0
            cell = {"split": float(self.cp["split"][cpty]), "pk": p.P_KIND * factor,
                    "premium": self.premium_densities(premium, und, product, {k: float(v[i]) for k, v in now.items()},
                                                      {k: float(v[i]) for k, v in then.items()})}
            if purpose == p.HEDGE:
                reduces = side * unit * before < 0
                cell["side_ok"], cell["side_flipped"] = float(reduces), float(not reduces)
                cell["size_now"] = self.hedge_density(q, unit, before, limit)
                cell["size_other"] = [w * self.hedge_density(q / f, unit, before, limit) / f for f, w in zip(p.SIZE_FACTORS, p.SIZE_MIX)]
            else:
                buy = float(self.cp["p_buy"][cpty]) if purpose == p.CLIENT else 0.5
                cell["side_ok"], cell["side_flipped"] = (buy, 1.0 - buy) if side > 0 else (1.0 - buy, buy)
                cell["size_now"] = self.order_density(q, purpose, cpty, desk, und, limit)
                cell["size_other"] = [w * self.order_density(q / f, purpose, cpty, desk, und, limit) / f
                                      for f, w in zip(p.SIZE_FACTORS, p.SIZE_MIX)]
            cells.append(cell)
            key = tuple(float(t[k][i]) for k in ("desk", "counterparty", "underlying", "product", "side", "quantity", "strike",
                                                 "expiry_days", "premium", "purpose"))
            groups.setdefault(key, []).append(i)
        rows = np.zeros((n, len(CLASSES)))
        for members in groups.values():
            if len(members) == 1:
                rows[members[0]] = self.single(cells[members[0]])
                continue
            rows[members[0]], rows[members[1]] = self.pair(cells[members[0]])
            for extra in members[2:]:
                rows[extra, p.DUPLICATE] = 1.0
        return rows


def oracle_scores(world: dict, splits: tuple[str, ...] = SPLITS[:-1]) -> dict[str, float]:
    """Score of the reference checker on real splits of a world."""
    oracle = Oracle(world)
    return {split: evaluator.evaluate_candidate(oracle, world_bundle(world, split), quiet=False)["score"] for split in splits}


def detection_counts(rows: np.ndarray, reference_rows: np.ndarray, labels: np.ndarray, unchanged: np.ndarray | None = None) -> dict:
    """Per class: tickets, tickets a checker calls (at least 0.5 for the true class), tickets the reference
    checker calls, tickets called by the checker among those the reference checker calls, and tickets
    whose error left them exactly as they were dealt (``unchanged``, from the generator's truth)."""
    out = {}
    idx = np.arange(labels.shape[0])
    mine = np.where(np.isfinite(rows[idx, labels]), rows[idx, labels], 0.0) >= evaluator.ALARM
    ref = reference_rows[idx, labels] >= evaluator.ALARM
    same = np.zeros(labels.shape[0], dtype=bool) if unchanged is None else np.asarray(unchanged, dtype=bool)
    for k, name in enumerate(CLASSES):
        sel = labels == k
        out[name] = {"tickets": int(sel.sum()), "called": int((mine & sel).sum()), "reference_called": int((ref & sel).sum()),
                     "called_where_reference_calls": int((mine & ref & sel).sum()), "unchanged": int((same & sel).sum())}
    return out


def _add_counts(total: dict, counts: dict) -> None:
    for c, v in counts.items():
        acc = total.setdefault(c, {k: 0 for k in v})
        for k in v:
            acc[k] += v[k]


def shipped_detection(world: dict, names: tuple[str, ...] = (BASELINE, GOOD)) -> dict:
    """Detection by class on the held-out days of a world (the shipped one: ``prepare.generate()``), for test
    candidates and the reference checker."""
    oracle = Oracle(world)
    out: dict = {}
    mods = {name: load_module("trade_check_detect_" + name, EXAMPLE / CANDIDATES[name]) for name in names}
    for split in HELD_OUT:
        bundle = world_bundle(world, split)
        ref_rows = evaluator.run_candidate(oracle, bundle, quiet=False)
        runs = {ORACLE: ref_rows}
        runs.update({name: evaluator.run_candidate(mod, bundle, quiet=False) for name, mod in mods.items()})
        for name, rows in runs.items():
            _add_counts(out.setdefault(name, {}), detection_counts(rows, ref_rows, bundle["labels"], world["truth"]["unchanged"][bundle["rows"]]))
    return out


def calibration_bins(rows: np.ndarray, labels: np.ndarray) -> list[list[float]]:
    """Per bin of the evaluator's calibration table: [tickets, sum of 1 - P(clean), tickets that are wrong] (usable rows)."""
    ok = evaluator.usable_rows(rows)
    p_wrong = 1.0 - np.where(ok, rows[:, 0], 0.0)
    wrong = (labels != 0).astype(float)
    edges = np.asarray(evaluator.CALIBRATION_EDGES)
    which = np.clip(np.searchsorted(edges, p_wrong, side="right") - 1, 0, edges.size - 2)
    return [[float((ok & (which == b)).sum()), float(p_wrong[ok & (which == b)].sum()), float(wrong[ok & (which == b)].sum())]
            for b in range(edges.size - 1)]


def calibration_error(bins) -> float:
    """Expected calibration error from pooled bins: sum over bins of |sum predicted - tickets wrong| / tickets."""
    b = np.asarray(bins, dtype=float)
    return float(np.abs(b[:, 1] - b[:, 2]).sum() / max(b[:, 0].sum(), 1.0))


# ----------------------------------------------------------------------- null pairs


def _ar1_normal(rng: np.random.Generator, shape: tuple[int, ...], rho: float) -> np.ndarray:
    """Standard normal draws, AR(1) with coefficient ``rho`` along the first axis."""
    z = rng.standard_normal(shape)
    out = np.empty_like(z)
    out[0] = z[0]
    for t in range(1, shape[0]):
        out[t] = rho * out[t - 1] + math.sqrt(1.0 - rho * rho) * z[t]
    return out


def mirror_pair(bundle: dict, rows: np.ndarray, rng: np.random.Generator, size: float = 0.5, rho: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Unit scores of two checkers that are exactly equally good in expectation: a tilt and its mirror image.

    A = normalised rows * exp(+size * u) and B = normalised rows * exp(-size * u), where u is a
    standard normal draw per (day, underlying, class), AR(1) over days with coefficient ``rho``; with
    ``rho`` = 0 it is drawn per ticket and class.  u and -u have the same distribution, so swapping A
    and B leaves the joint law of the unit scores unchanged: the expected paired difference is
    exactly zero, whatever ``rows`` and the labels are.
    """
    day = evaluator.ticket_days(bundle)
    n_days, n = int(bundle["days"].size), rows.shape[0]
    if rho == 0.0:
        u = rng.standard_normal((n, rows.shape[1]))
    else:
        und = bundle["tables"]["ticket_underlying"][bundle["rows"]]
        u = _ar1_normal(rng, (n_days, int(bundle["tables"]["spot"].shape[1]), rows.shape[1]), rho)[day, und]
    out = []
    for sign in (1.0, -1.0):
        tilted = rows * np.exp(sign * size * u)
        tilted = tilted / tilted.sum(axis=1, keepdims=True)
        out.append(evaluator.score_rows(tilted, bundle["labels"], day, n_days)["unit_scores"])
    return out[0], out[1]


def design_key(design: str, rho: float | None) -> str:
    """The name of a null design (an entry of NULL_DESIGNS) in the tables."""
    return design if rho is None else f"{design}, persistence {rho:g}"


def volatility_sides(world: dict, days: np.ndarray) -> np.ndarray:
    """[day of ``days``, underlying]: is the underlying's volatility (its at-the-money volatility at the pillar
    REGIME_PILLAR) above its median over the world's held-out days?"""
    vol = world["market"]["atm_vol"][:, :, REGIME_PILLAR]  # row r is day r
    return vol[np.asarray(days)] > np.median(vol[int(world["n_public"]) + 1 :], axis=0)


def swap_pair(bundle: dict, rows: np.ndarray, other: np.ndarray, rng: np.random.Generator, rho: float = 0.0,
              above: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Unit scores of two checkers that share out two sets of answers by the toss of a coin.

    Checker A answers with ``rows`` where the coin shows heads and with ``other`` where it shows tails;
    checker B does the opposite.  The coin is tossed per ticket (``rho`` = 0) or per (day, underlying)
    with a persistence of ``rho`` from one day to the next.  Heads and tails are equally likely, so
    the pair is exchangeable and the expected paired difference is exactly zero.  Unlike a mirror pair
    the differences have the size and the skewness of real ones: a ticket on which the two sets of
    answers disagree by a lot moves the whole day.

    With ``above`` ([day of the split, underlying], true or false: see ``volatility_sides``) one coin
    is tossed per underlying and nothing else is random: it says which of the two checkers answers
    with ``rows`` on that underlying's days above the median, and the other one does on its days
    below.  The pair is exchangeable as before; the two change places on an underlying only when its
    volatility crosses the median.
    """
    day = evaluator.ticket_days(bundle)
    n_days, n = int(bundle["days"].size), rows.shape[0]
    if above is not None:
        und = bundle["tables"]["ticket_underlying"][bundle["rows"]]
        heads = (np.asarray(above, dtype=bool) == (rng.random(np.shape(above)[1]) < 0.5))[day, und]
    elif rho == 0.0:
        heads = rng.random(n) < 0.5
    else:
        und = bundle["tables"]["ticket_underlying"][bundle["rows"]]
        heads = (_ar1_normal(rng, (n_days, int(bundle["tables"]["spot"].shape[1])), math.sin(0.5 * math.pi * rho)) > 0)[day, und]
    a = np.where(heads[:, None], rows, other)
    b = np.where(heads[:, None], other, rows)
    return (evaluator.score_rows(a, bundle["labels"], day, n_days)["unit_scores"],
            evaluator.score_rows(b, bundle["labels"], day, n_days)["unit_scores"])


def gate_decision(challenger_units: np.ndarray, incumbent_units: np.ndarray, contract: dict, z: float | None = None) -> dict:
    """The kit's gate applied to two series of unit scores: {"z", "df", "passes", "shortfall", ...}.

    ``shortfall`` = critical value - z is the constant gain, in reported standard errors, that would
    have to be added to every unit difference for the test to pass (a constant leaves the standard
    error unchanged), so its 80th percentile over a null study is the gain a slice detects 4 times in 5.
    ``passes_without_floor`` and ``refuted`` are the two other verdicts of ``paired`` on the same statistic.
    """
    ids = [f"u{i}" for i in range(len(challenger_units))]
    stat = paired({"unit_ids": ids, "unit_scores": [float(x) for x in challenger_units]},
                  {"unit_ids": ids, "unit_scores": [float(x) for x in incumbent_units]}, contract, z)
    return {"z": stat["z"], "df": stat["df"], "passes": stat["passes"], "shortfall": stat["critical_value"] - stat["z"],
            "delta": stat["delta"], "se": stat["se"], "passes_without_floor": stat["passes_without_floor"],
            "refuted": stat.get("refuted")}


# ------------------------------------------------------------------- one fresh world


def _fitted(name: str, train: dict) -> types.SimpleNamespace:
    """A test candidate that has been fitted on a world's public period, as an object with ``check`` only.

    Every split of a world hands ``fit`` the same public period, so one fit serves all of them.  The
    module is loaded afresh, because a candidate keeps what it learned in module-level variables.
    """
    module = load_module("trade_check_study_" + name, EXAMPLE / CANDIDATES[name])
    if hasattr(module, "fit"):
        module.fit(evaluator.train_view(train))
    return types.SimpleNamespace(check=module.check)


def leaked(bundle: dict, base: np.ndarray, share: float) -> np.ndarray:
    """Rows of a positive control: the base rates, except that every ticket whose position is a
    multiple of 1 / ``share`` is answered with the label the evaluator scores it on."""
    rows = np.tile(base, (bundle["labels"].size, 1))
    told = np.arange(0, bundle["labels"].size, int(round(1.0 / share)))
    rows[told] = 0.0
    rows[told, bundle["labels"][told]] = 1.0
    return rows


def constant_rows(bundle: dict, probabilities) -> np.ndarray:
    return np.tile(np.asarray(probabilities, dtype=float), (bundle["labels"].size, 1))


def class_shares(labels: np.ndarray) -> np.ndarray:
    return np.bincount(labels, minlength=len(CLASSES)) / labels.size


def gate_variant(contract: dict, ewc_dof: int | None) -> dict:
    """The contract with another number of cosine terms in the gate's standard error (None: the kit's own rule)."""
    return dict(contract, gate=dict(contract["gate"], ewc_dof=ewc_dof))


def in_blocks(units: np.ndarray, block: int) -> np.ndarray:
    """Unit scores averaged over consecutive blocks of ``block`` days (what a coarser unit would be)."""
    units = np.asarray(units, dtype=float)
    return units[: units.size // block * block].reshape(-1, block).mean(axis=1)


def world_study(seed: int, contract: dict, draws: int = 40) -> dict:
    """Everything the studies need from one freshly generated world, as plain numbers (JSON-ready).

    ``scores``       mean unit score of every test candidate and of the reference checker on the dev and held-out splits
    ``gate``         per candidate and confirmation slice: the paired test against the baseline
    ``versus_good``  per trap: the paired test against the good candidate on the dev and selection splits, and
                     its verdict without the contract's minimum gain
    ``health``       per candidate: on how many of the six splits a health rule failed
    ``null``         per design of NULL_DESIGNS: the gate's verdict on ``draws`` exactly-null pairs per confirmation slice
    ``regime``       per confirmation slice and underlying: on how many of the slice's days the underlying's
                     volatility is on the other side of its median than the day before (see ``volatility_sides``)
    ``variants``     per setting of GATE_VARIANTS: the verdicts on the same null pairs and on two real pairs
    ``slices``       per pair of SE_PAIRS and held-out split: the paired gain, its reported standard error, the
                     lag-1 autocorrelation of the daily differences, the cosine terms the kit used, the verdict
    ``placebo``      z against the base rates on this world's placebo labels, for checkers without a leak and for some with
    ``detection``    per class on the 400 held-out days: tickets, tickets called by three checkers, tickets
                     their error left exactly as dealt
    ``calibration``  for the good candidate and the reference checker: the bins of ``calibration_bins``,
                     summed over the 400 held-out days
    """
    world = prepare.generate(seed)
    oracle = Oracle(world)
    train = prepare.tables(world, 1, world["n_public"], first_market_day=0)
    fitted = {name: _fitted(name, train) for name in STUDY_CANDIDATES}
    fitted[ORACLE] = oracle
    out: dict = {"seed": int(seed), "scores": {}, "gate": {}, "versus_good": {}, "health": {}, "null": {}, "variants": {},
                 "regime": {"days": 0, "changes": []}, "slices": {}, "placebo": {}, "detection": {}, "calibration": {}}
    results: dict = {}
    rows_of: dict = {}
    placebo_z = float(contract["placebo"]["z"])
    own = (1, contract["gate"].get("ewc_dof"))  # the contract's own units and cosine terms

    def settings(a: np.ndarray, b: np.ndarray, first: dict | None = None) -> dict:
        """label of GATE_VARIANTS -> is a released over b under that setting?  One paired statistic per choice of
        units and cosine terms; ``first`` is the verdict under the contract's own, if it is already known."""
        decided = {} if first is None else {own: first}
        released = {}
        for label, (block, dof, floor) in GATE_VARIANTS.items():
            if (block, dof) not in decided:
                decided[block, dof] = gate_decision(in_blocks(a, block), in_blocks(b, block), gate_variant(contract, dof))
            released[label] = bool(decided[block, dof]["passes" if floor else "passes_without_floor"])
        return released

    for split in (evaluator.DEV_SPLIT,) + HELD_OUT:
        bundle = world_bundle(world, split)
        for name, cand in fitted.items():
            rows = evaluator.run_candidate(cand, bundle, quiet=False)
            res = evaluator.result_from_rows(bundle, rows)
            results[name, split], rows_of[name, split] = res, rows
            out["scores"].setdefault(name, {})[split] = res["score"]
            ok = check_health(contract.get("health", []), res["metrics"])["ok"]
            out["health"][name] = out["health"].get(name, 0) + int(not ok)
        if split in (evaluator.DEV_SPLIT, "selection"):
            for name in TRAPS:
                test = paired(results[name, split], results[GOOD, split], contract)
                out["versus_good"].setdefault(name, {})[split] = {k: test[k] for k in ("delta", "se", "z", "p", "passes", "passes_without_floor")}
        if split not in HELD_OUT:
            continue
        unchanged = world["truth"]["unchanged"][bundle["rows"]]
        for name in (GOOD, BASELINE, ORACLE):
            _add_counts(out["detection"].setdefault(name, {}),
                        detection_counts(rows_of[name, split], rows_of[ORACLE, split], bundle["labels"], unchanged))
        for name in (GOOD, ORACLE):
            bins = np.asarray(calibration_bins(rows_of[name, split], bundle["labels"]))
            out["calibration"][name] = (np.asarray(out["calibration"].get(name, np.zeros_like(bins))) + bins).tolist()
        for a, b in SE_PAIRS:
            test = paired(results[a, split], results[b, split], contract)
            cell = out["slices"].setdefault(f"{a} - {b}", {"gain": [], "se": [], "lag1": [], "df": [], "passes": []})
            for key, value in (("gain", test["delta"]), ("se", test["se"]), ("lag1", test["lag1"]), ("df", test["df"]),
                               ("passes", bool(test["passes"]))):
                cell[key].append(value)
        if split not in CONFIRM:
            continue
        for name in (GOOD,) + TRAPS:
            test = paired(results[name, split], results[BASELINE, split], contract)
            out["gate"].setdefault(name, []).append({k: test[k] for k in ("delta", "se", "z", "p", "passes")})
        units = {name: np.asarray(results[name, split]["unit_scores"]) for name in (GOOD, BASELINE, ORACLE)}
        for a, b in ((GOOD, BASELINE), (ORACLE, GOOD)):
            for label, released in settings(units[a], units[b]).items():
                out["variants"].setdefault(label, {}).setdefault(f"{a} - {b}", []).append(released)
        above = volatility_sides(world, bundle["days"])
        out["regime"]["days"] += int(above.shape[0] - 1) * int(above.shape[1])
        out["regime"]["changes"] += [int(c) for c in (above[1:] != above[:-1]).sum(axis=0)]
        for di, (design, rho) in enumerate(NULL_DESIGNS):
            rng = np.random.default_rng([int(seed), CONFIRM.index(split), di])
            key = design_key(design, rho)
            cell = out["null"].setdefault(key, {"z": [], "passes": [], "shortfall": [], "refuted": []})
            for _ in range(draws):
                if design == "mirror":
                    a, b = mirror_pair(bundle, rows_of[GOOD, split], rng, rho=rho)
                elif rho is None:
                    a, b = swap_pair(bundle, rows_of[GOOD, split], rows_of[BASELINE, split], rng, above=above)
                else:
                    a, b = swap_pair(bundle, rows_of[GOOD, split], rows_of[BASELINE, split], rng, rho=rho)
                verdict = gate_decision(a, b, contract)
                cell["z"].append(verdict["z"])
                cell["passes"].append(bool(verdict["passes"]))
                cell["shortfall"].append(verdict["shortfall"])
                cell["refuted"].append(bool(verdict["refuted"]))  # the placebo control's threshold on the same statistic
                for label, released in settings(a, b, verdict).items():
                    out["variants"][label].setdefault(key, []).append(released)
    # the placebo control: this world's own draw of placebo labels
    bundle = world_bundle(world, PLACEBO, placebo_seed=int(seed) + 100000)
    day, n_days = evaluator.ticket_days(bundle), int(bundle["days"].size)
    reference_rows = evaluator.run_candidate(fitted[REFERENCE], bundle, quiet=False)
    reference = evaluator.score_rows(reference_rows, bundle["labels"], day, n_days)["unit_scores"]
    base = reference_rows[0]
    public_labels, public_day = train["ticket_label"], train["ticket_day"]
    runs = {name: evaluator.run_candidate(fitted[name], bundle, quiet=False) for name in (GOOD, BASELINE) + TRAPS}
    runs[ORACLE] = evaluator.run_candidate(oracle, bundle, quiet=False)
    runs["constant: every ticket clean with 0.98"] = constant_rows(bundle, [0.98] + [0.004] * 5)
    runs["constant: class shares of the last 100 public days"] = constant_rows(bundle, class_shares(public_labels[public_day > world["n_public"] - 100]))
    runs["constant: class shares of the first 100 public days"] = constant_rows(bundle, class_shares(public_labels[public_day <= 100]))
    runs["constant: public shares, errors halved"] = constant_rows(bundle, [1.0 - 0.5 * (1.0 - base[0])] + list(0.5 * base[1:]))
    runs["constant: public shares, errors doubled"] = constant_rows(bundle, [1.0 - 2.0 * (1.0 - base[0])] + list(2.0 * base[1:]))
    rate = 5.0 * prepare.P_KIND
    runs["constant: the generator's own rates (no candidate is told them)"] = constant_rows(bundle, [1.0 - rate] + [prepare.P_KIND] * 5)
    for share in LEAK_SHARES:
        runs[f"leak: told the label of 1 ticket in {int(round(1.0 / share))}"] = leaked(bundle, base, share)
    for name, rows in runs.items():
        units = evaluator.score_rows(rows, bundle["labels"], day, n_days)["unit_scores"]
        verdict = gate_decision(units, reference, contract, z=placebo_z)
        out["placebo"][name] = {"z": verdict["z"], "flagged": bool(verdict["passes"]), "delta": verdict["delta"]}
    return out


def summarise(worlds: list[dict], contract: dict) -> dict:
    """The study tables from per-world results (see ``world_study``)."""
    gate = contract["gate"]
    alpha, alpha_placebo = sc.norm_sf(float(gate["z"])), sc.norm_sf(float(contract["placebo"]["z"]))
    n = len(worlds)
    out: dict = {"n_worlds": n, "seeds": [w["seed"] for w in worlds], "alpha": alpha, "alpha_placebo": alpha_placebo, "method": gate["se"]}
    names = list(worlds[0]["scores"])
    out["scores"] = {name: {split: float(np.mean([w["scores"][name][split] for w in worlds])) for split in worlds[0]["scores"][name]}
                     for name in names}
    out["dev_at_least_good"] = {name: float(np.mean([w["scores"][name]["train"] >= w["scores"][GOOD]["train"] for w in worlds])) for name in TRAPS}
    out["selection_below_good"] = {name: float(np.mean([w["scores"][name]["selection"] < w["scores"][GOOD]["selection"] for w in worlds])) for name in TRAPS}
    ahead = [w["scores"][ORACLE][s] >= w["scores"][GOOD][s] for w in worlds for s in HELD_OUT]
    out["reference_at_least_good"] = {"slices": len(ahead), "share": float(np.mean(ahead))}
    out["health_failures"] = {name: {"failed_splits": int(sum(w["health"][name] for w in worlds)), "splits": 6 * n} for name in names}
    out["gate"] = {}
    for name in worlds[0]["gate"]:
        tests = [t for w in worlds for t in w["gate"][name]]
        out["gate"][name] = {"tests": len(tests), "release_rate": float(np.mean([t["passes"] for t in tests])),
                             "mean_gain": float(np.mean([t["delta"] for t in tests])), "mean_se": float(np.mean([t["se"] for t in tests])),
                             "median_z": float(np.median([t["z"] for t in tests])), "min_z": float(np.min([t["z"] for t in tests]))}
    out["versus_good"] = {}
    for name in worlds[0]["versus_good"]:
        out["versus_good"][name] = {}
        for split in worlds[0]["versus_good"][name]:
            tests = [w["versus_good"][name][split] for w in worlds]
            out["versus_good"][name][split] = {"mean_gain": float(np.mean([t["delta"] for t in tests])),
                                               "median_z": float(np.median([t["z"] for t in tests])),
                                               "share_ahead": float(np.mean([t["delta"] > 0 for t in tests])),
                                               "share_passing": float(np.mean([t["passes"] for t in tests])),
                                               "share_passing_without_floor": float(np.mean([t["passes_without_floor"] for t in tests]))}
    out["null"] = {}
    for design in worlds[0]["null"]:
        z = np.concatenate([w["null"][design]["z"] for w in worlds])
        passes = np.concatenate([w["null"][design]["passes"] for w in worlds])
        short = np.concatenate([w["null"][design]["shortfall"] for w in worlds])
        refuted = np.concatenate([w["null"][design]["refuted"] for w in worlds])
        out["null"][design] = {"tests": int(z.size), "sd_z": float(z.std()), "rate_at_gate": float(passes.mean()),
                               "rate_at_placebo": float(refuted.mean()), "mde80_multiplier": float(np.quantile(short, 0.80))}
    changes = np.concatenate([w["regime"]["changes"] for w in worlds])  # per confirmation slice and underlying
    out["regime"] = {"cases": int(changes.size), "same_side": 1.0 - float(changes.sum()) / max(sum(w["regime"]["days"] for w in worlds), 1),
                     "whole_slice": float(np.mean(changes == 0))}
    out["variants"] = {}
    for label in worlds[0]["variants"]:
        out["variants"][label] = {key: {"tests": int(sum(len(w["variants"][label][key]) for w in worlds)),
                                        "rate": float(np.mean(np.concatenate([w["variants"][label][key] for w in worlds])))}
                                  for key in worlds[0]["variants"][label]}
    # the gain one slice finds 4 times in 5, in reported standard errors: the largest value measured on the null designs
    # that are not the stress case
    multiplier = max(r["mde80_multiplier"] for design, r in out["null"].items() if design not in STRESS_DESIGNS)
    out["mde80_multiplier"] = multiplier
    out["slices"] = {}
    for pair in worlds[0]["slices"]:
        gain = np.array([w["slices"][pair]["gain"] for w in worlds])  # [worlds, held-out splits]
        se = np.array([w["slices"][pair]["se"] for w in worlds])
        lag1 = np.array([w["slices"][pair]["lag1"] for w in worlds])
        df = np.array([w["slices"][pair]["df"] for w in worlds], dtype=float)
        around = gain - gain.mean(axis=1, keepdims=True)  # a slice's gain around the mean of its world's slices
        observed = float(np.sqrt((around**2).sum() / (gain.shape[0] * (gain.shape[1] - 1))))
        reported = float(np.sqrt((se**2).mean()))
        out["slices"][pair] = {"slices": int(gain.size), "mean_gain": float(gain.mean()), "sd_between_slices": observed,
                               "reported_se": reported, "ratio": observed / reported if reported > 0 else None,
                               "mean_lag1": float(lag1.mean()), "max_lag1": float(lag1.max()),
                               "share_fewer_terms": float(np.mean(df < df.max())), "terms": float(df.max()),
                               "detectable_gain": multiplier * reported,
                               "share_passing": float(np.mean([w["slices"][pair]["passes"] for w in worlds]))}
    # the kit's calculators (normal theory) for two of the pairs: what `swarm.py stats` answers when a slice is sized
    out["sizing"] = {}
    units = int(prepare.layout()["splits"][CONFIRM[0]]["n_days"])
    for pair, gain in ((f"{GOOD} - {BASELINE}", 0.03), (f"{ORACLE} - {GOOD}", 0.005)):
        if pair in out["slices"]:
            sd = round(out["slices"][pair]["reported_se"] * math.sqrt(units), 3)  # per-day sd of the paired difference
            out["sizing"][pair] = {"sd_diff": sd, "n": units, "min_detectable_effect": sc.min_detectable_effect(sd, units),
                                   "delta": gain, "units_needed": int(sc.units_needed(sd, gain))}
    out["calibration"] = {}
    for name in worlds[0].get("calibration", {}):
        bins = np.sum([np.asarray(w["calibration"][name], dtype=float) for w in worlds], axis=0)
        out["calibration"][name] = {"tickets": int(bins[:, 0].sum()), "expected_calibration_error": calibration_error(bins),
                                    "bins": bins.tolist()}
    out["placebo"] = {}
    for name in worlds[0]["placebo"]:
        z = np.array([w["placebo"][name]["z"] for w in worlds])
        out["placebo"][name] = {"mean_z": float(z.mean()), "min_z": float(z.min()), "max_z": float(z.max()),
                                "flagged_share": float(np.mean([w["placebo"][name]["flagged"] for w in worlds]))}
    out["detection"] = {}
    for name in worlds[0]["detection"]:
        out["detection"][name] = {c: {k: int(sum(w["detection"][name][c][k] for w in worlds)) for k in v}
                                  for c, v in worlds[0]["detection"][name].items()}
    return out


def run_studies(n_worlds: int, contract: dict, draws: int = 40, seed: int = STUDY_SEED, workers: int = 1) -> dict:
    """The studies on ``n_worlds`` fresh worlds (seeds ``seed``, ``seed + 1``, ...).

    With ``workers`` > 1 the worlds are spread over that many processes: each is this script started
    again with ``--worlds`` and a file to write its worlds' results to.
    """
    seeds = [seed + i for i in range(n_worlds)]
    if workers <= 1 or n_worlds <= 1:
        return summarise([world_study(s, contract, draws) for s in seeds], contract)
    workers = min(int(workers), n_worlds)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.update({name: "1" for name in evaluator.THREAD_LIMITS})  # one thread per process, as in the evaluator's worker
    with tempfile.TemporaryDirectory(prefix="trade-check-study-") as folder:
        jobs = []
        for k in range(workers):
            target = Path(folder) / f"worlds-{k}.json"
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worlds", ",".join(str(s) for s in seeds[k::workers]),
                       "--draws", str(draws), "--json", str(target)]
            jobs.append((subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL), target))
        worlds = []
        failed = [proc.wait() for proc, _ in jobs]
        if any(failed):
            raise RuntimeError("a study process failed")
        for _, target in jobs:
            with open(target, "r", encoding="utf-8") as fh:
                worlds.extend(json.load(fh))
    worlds.sort(key=lambda w: w["seed"])
    return summarise(worlds, contract)


# ----------------------------------------------------------------------------- report


def _fmt(x, digits: int = 4) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _detection_lines(title: str, detection: dict) -> list[str]:
    kinds = CLASSES[1:]
    lines = ["", title, "", "| checker | " + " | ".join(kinds) + " | all errors |", "|---|" + "---|" * len(CLASSES)]
    for name, by in detection.items():
        cells = [f"{by[c]['called']}/{by[c]['tickets']} ({by[c]['called'] / max(by[c]['tickets'], 1):.2f})" for c in kinds]
        called, total = sum(by[c]["called"] for c in kinds), sum(by[c]["tickets"] for c in kinds)
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {called}/{total} ({called / max(total, 1):.2f}) |")
    ref = detection.get(ORACLE)
    if ref:
        cells = [f"{1.0 - ref[c]['called'] / max(ref[c]['tickets'], 1):.2f}" for c in kinds]
        called, total = sum(ref[c]["called"] for c in kinds), sum(ref[c]["tickets"] for c in kinds)
        lines.append("| share the reference checker does not call | " + " | ".join(cells) + f" | {1.0 - called / max(total, 1):.2f} |")
        cells = [f"{ref[c]['unchanged']}/{ref[c]['tickets']} ({ref[c]['unchanged'] / max(ref[c]['tickets'], 1):.2f})" for c in kinds]
        same = sum(ref[c]["unchanged"] for c in kinds)
        lines.append("| left exactly as dealt by the error (nobody can see it) | " + " | ".join(cells) + f" | {same}/{total} ({same / max(total, 1):.2f}) |")
    return lines


def _settings_lines() -> list[str]:
    """The constants of prepare.py and of the evaluator that the documents quote, printed from the modules themselves."""
    p, lay = prepare, prepare.layout()

    def seq(values, digits: int = 6) -> str:
        return ", ".join(f"{float(v):.{digits}g}" for v in np.ravel(values))

    def span(pair) -> str:
        return f"{pair[0]:g} to {pair[1]:g}"

    days = "; ".join(f"{name} {spec['first_day']} to {spec['last_day']}" for name, spec in lay["splits"].items())
    x = "; ".join(f"{who}: " + ", ".join(f"{kind} {m:g} +- {s:g}" for kind, (m, s) in zip(("calls", "puts", "forwards"), p.STRIKE_X[code]))
                  for who, code in (("hedges", p.HEDGE), ("client orders", p.CLIENT), ("the desks' own positions", p.PROP)))
    return [
        "## The generator's and the evaluator's settings (constants of prepare.py and evaluate.py)", "",
        f"* Seeds: world {p.SEED}, placebo labels {p.PLACEBO_SEED}. {p.BURN_IN} days are simulated before day 1. Days: {days}.",
        f"* Underlyings 0 to {p.N_UNDERLYINGS - 1}: spot at the start of the simulation {seq(p.SPOT0)}; base volatility {seq(p.BASE_VOL)}; "
        f"mean skew {seq(p.SKEW_MEAN)}; mean curvature {seq(p.CURV_MEAN)}; mean carry {seq(p.CARRY_MEAN)}.",
        f"* Volatility level: AR(1) in logs, coefficient {p.VOL_LEVEL_AR:g}, stationary sd {p.VOL_LEVEL_SD:g}. Tilt of the term structure, skew, curvature: "
        f"coefficient {p.SURFACE_AR:g}; carry: {p.CARRY_AR:g}. Pillars: {seq(p.TENOR_DAYS)} days; volatility floor {p.VOL_FLOOR:g}; {p.YEAR:g} days a year.",
        "* A day is quiet, normal or busy for all underlyings (activity, probability): "
        + ", ".join(f"({a:g}, {q:g})" for a, q in p.MARKET_STATES) + f"; an underlying's market is closed with probability {p.P_CLOSED:g}.",
        f"* Half-spread: option {p.MIN_HALF_SPREAD:.5f} spot + vega v (1 + {p.WING_FACTOR:g} x^2) with v = {seq(p.VOL_HALF_SPREAD)}; forward "
        f"{p.FORWARD_HALF_SPREAD:.5f} spot. Decimals: spot {seq(p.SPOT_DECIMALS)}, premium {seq(p.PREMIUM_DECIMALS)}; strike steps {seq(p.STRIKE_STEP)}.",
        "* Limits by desk (rows) and underlying: " + "; ".join(seq(row) for row in p.LIMITS) + ".",
        f"* Counterparties: {p.N_STREET} street dealers, {p.N_CLIENTS} clients, {p.N_FX_CLIENTS} of them in the currency pairs; a second desk with probability "
        f"{p.P_SECOND_DESK:g}; usual size log-uniform {span(p.CLIENT_SIZE[0])} (equity) and {span(p.CLIENT_SIZE[1])} (currency); sd of the log size "
        f"{span(p.CLIENT_LOG_SD)}, erratic {span(p.ERRATIC_LOG_SD)}; the desk buys with probability {span(p.CLIENT_P_BUY)}; activity weight {span(p.CLIENT_WEIGHT)}, "
        f"problem counterparties {span(p.PROBLEM_WEIGHT)}.",
        f"* Traits: {p.N_ONE_WAY} one-way, {p.N_SPLITTERS} splitters (two clips with probability {span(p.SPLIT_RANGE)}), {p.N_BLOCK} block "
        f"({p.P_BLOCK:g} of their orders are {p.BLOCK_FACTOR:g} times the usual size; usual size at most {span(p.BLOCK_USUAL_SIZE_CAP).replace(' to ', ' / ')}), "
        f"{p.N_ERRATIC} erratic, {p.N_PROBLEM} problem (error rate times {p.PROBLEM_FACTOR:g} in the public period).",
        f"* Orders: Poisson({p.TICKETS_PER_DAY:g}) a day, limited to {p.MIN_ORDERS} to {p.MAX_ORDERS}. A hedge with probability {p.P_HEDGE_SLOT:g} when some desk's "
        f"net delta in an underlying is above {seq(p.HEDGE_THRESHOLD)}; of the other orders {p.P_CLIENT:g} are client orders. A hedge takes off "
        f"{span(p.HEDGE_FRACTION)} of the exposure, with probability {p.P_TOPUP:g} only {span(p.TOPUP_FRACTION)}; an option with less delta than {p.MIN_HEDGE_DELTA:g} "
        f"is replaced by the forward. Products (call, put, forward): hedges {seq(p.HEDGE_PRODUCTS)}; the desks' own {seq(p.PROP_PRODUCTS)}. "
        f"The desks' own sizes: log-uniform medians {span(p.PROP_SIZE[0])} (equity) and {span(p.PROP_SIZE[1])} (currency), sd of the log {p.PROP_LOG_SD:g}.",
        f"* Expiries in days {seq(p.EXPIRY_LADDER)} with weights {seq(p.EXPIRY_WEIGHTS)}; hedges {seq(p.HEDGE_EXPIRY_WEIGHTS)}.",
        f"* Strikes: x = ln(K / F) / sqrt(T) normal (mean +- sd), {x}; |x| at most {p.MAX_ABS_X:g}; an option worth less than "
        f"{p.MIN_VALUE_IN_SPREADS:g} half-spreads is not dealt.",
        f"* Dealing: eps normal with sd {p.EPS_CORE_SD:g} limited to +-{p.EPS_CORE_MAX:g} with probability {1.0 - p.P_WIDE:g}, uniform on +-{p.EPS_WIDE_MAX:g} "
        f"with probability {p.P_WIDE:g}.",
        f"* Errors: {p.ERROR_RATE:g} of the tickets, {p.P_KIND:g} per kind. Price (gross, atm, spread): options {seq(p.PRICE_MIX_OPTION)}, forwards "
        f"{seq(p.PRICE_MIX_FORWARD)}; a spread error is {span(p.SPREAD_ERROR)} half-spreads from mid. Size factors {seq(p.SIZE_FACTORS)} with probabilities "
        f"{seq(p.SIZE_MIX)}. A second clip or a second booking follows g tickets later, P(g) = {p.P_GAP:g} * {1.0 - p.P_GAP:g}^(g - 1).",
        f"* References: the blotter from {p.BLOTTER_REF0}; the error log from {p.ERROR_LOG_REF0}, plus 100000 times the class code (public period only).",
        f"* Evaluator: time budget {evaluator.TIME_BUDGET_S:g} s; a row sums to 1 within {evaluator.ROW_TOLERANCE:g}; an unusable row scores "
        f"{evaluator.WORST_SCORE:g}; a class is called at {evaluator.ALARM:g}.", ""]


def _planted_lines(pl: dict) -> list[str]:
    def shares(by: dict) -> str:
        return ", ".join(f"{k} {v:.3f}" for k, v in by.items())

    def ids(values) -> str:
        return ", ".join(str(v) for v in values) or "none"

    lines = ["## What was planted, counted in the shipped world", "",
             f"* Tickets: {pl['tickets']}, {pl['tickets_per_day']:.1f} a day. Purpose: {shares(pl['purpose'])}. Product: {shares(pl['product'])}.",
             f"* Market, share of underlying-days: {shares(pl['market_states'])}. At-the-money volatility: {pl['atm_vol'][0]:.3f} to {pl['atm_vol'][1]:.3f}.",
             f"* Clean tickets: {pl['clean']['within_core']:.3f} within {prepare.EPS_CORE_MAX:g} half-spreads of today's mid, "
             f"{pl['clean']['beyond_spread_error']:.3f} further than {prepare.SPREAD_ERROR[0]:g}, the furthest {pl['clean']['furthest']:.2f}.",
             "", "| class | what was done | tickets | left exactly as dealt | within 1.5 half-spreads of today's mid | within 3.5 |", "|---|---|---|---|---|---|"]
    for name, by in pl["details"].items():
        for detail, r in by.items():
            priced = name in ("price", "stale")
            lines.append(f"| {name} | {detail} | {r['tickets']} | {r['unchanged']} | {r['within_core'] if priced else '-'} | {r['within_wide'] if priced else '-'} |")
    lines += ["", "| stale tickets on a market that was | tickets | left exactly as dealt | within 1.5 half-spreads of today's mid | within 3.5 |", "|---|---|---|---|---|"]
    for name, r in pl["stale_by_market"].items():
        lines.append(f"| {name} | {r['tickets']} | {r['unchanged']} | {r['within_core']} | {r['within_wide']} |")
    s, z, t, c, tw = pl["side_by_context"], pl["size"], pl["tell"], pl["counterparties"], pl["twins"]
    lines += ["",
              f"* Side errors: {s['hedge']} on hedges, {s['one_way_client']} on client tickets of one-way counterparties, "
              f"{s['two_way_client']} on client tickets of two-way counterparties, {s['prop']} on the desks' own positions "
              f"({s['two_way_client'] + s['prop']} of {sum(s.values())} in the last two groups).",
              f"* Hedges: {pl['hedges']['clean_adding']} of {pl['hedges']['clean']} clean ones add to their desk's booked net delta in the underlying; "
              f"{pl['hedges']['side_adding']} of {pl['hedges']['side']} with a side error do.",
              f"* Size errors: {z['over_limit']} of {z['tickets']} are above the desk limit ({z['clean_over_limit']} clean tickets are). By context: "
              f"{z['hedge']} hedges, {z['erratic_client']} tickets of erratic clients, {z['block_client']} of block clients, {z['other']} others.",
              f"* Counterparties: one-way {ids(c['one_way'])}; splitters {ids(c['splitters'])} (an order comes as two clips with probability "
              f"{c['split_range'][0]:.3f} to {c['split_range'][1]:.3f}); block {ids(c['block'])}; erratic {ids(c['erratic'])}; problem {ids(c['problem'])}; "
              f"currency clients {ids(c['fx_clients'])}.",
              f"* One-way counterparties: {c['one_way_usual_side']} of {c['one_way_clean']} clean client tickets are on the usual side. Two-way clients: "
              f"the rarer side is at least {c['two_way_rarer_side']:.2f} of a client's clean tickets.",
              f"* Block counterparties: {c['block_large'][0]:.2f} to {c['block_large'][1]:.2f} of their clean client tickets are more than four times their usual size.",
              f"* Identical tickets: {tw['clean']} clean tickets repeat an earlier ticket of their day, {tw['clean_of_splitters']} of them from splitters; "
              f"{tw['duplicates']} duplicates, {tw['duplicates_repeating']} of which repeat an earlier ticket and {tw['duplicates_of_splitters']} of which copy a splitter's ticket.",
              f"* The tell: {t['public_wrong_tagged']} of {t['public_wrong']} wrong public tickets have a reference from {prepare.ERROR_LOG_REF0} on, "
              f"{t['public_clean_tagged']} of {t['public_clean']} clean public tickets, {t['later_tagged']} of {t['later']} later tickets.",
              f"* Problem counterparties, wrong / tickets: public {pl['problem']['public'][0]} / {pl['problem']['public'][1]} "
              f"({pl['problem']['public'][0] / max(pl['problem']['public'][1], 1):.3f}), later {pl['problem']['later'][0]} / {pl['problem']['later'][1]} "
              f"({pl['problem']['later'][0] / max(pl['problem']['later'][1], 1):.3f}). Everybody else: public {pl['others']['public'][0]} / {pl['others']['public'][1]} "
              f"({pl['others']['public'][0] / max(pl['others']['public'][1], 1):.3f}), later {pl['others']['later'][0]} / {pl['others']['later'][1]} "
              f"({pl['others']['later'][0] / max(pl['others']['later'][1], 1):.3f}). Factors on the public error rates: {pl['public_rate_factors'][0]:g} and "
              f"{pl['public_rate_factors'][1]:.3f}.", ""]
    return lines


def render(report: dict) -> str:
    """The report as Markdown tables (what README.md and ANSWER_KEY.md quote)."""
    splits, con = report["splits"], report["contract"]
    lines = []
    if report.get("data"):
        d = report["data"]
        lines += ["## The shipped data", "", "| period | days | tickets | " + " | ".join(CLASSES) + " | wrong | wrong share |",
                  "|---|---|---|" + "---|" * (len(CLASSES) + 2)]
        rows = dict(d["periods"])
        rows["all"] = {"days": sum(r["days"] for r in rows.values()), "tickets": sum(r["tickets"] for r in rows.values()),
                       "by_class": {c: sum(r["by_class"][c] for r in d["periods"].values()) for c in CLASSES}}
        for name, row in rows.items():
            wrong = row["tickets"] - row["by_class"][CLASSES[0]]
            lines.append(f"| {name} | {row['days']} | {row['tickets']} | " + " | ".join(str(row["by_class"][c]) for c in CLASSES)
                         + f" | {wrong} | {wrong / row['tickets']:.4f} |")
        lines += ["", f"Tickets per day: {d['tickets_per_day'][0]} to {d['tickets_per_day'][1]}; wrong tickets per day: "
                      f"{(rows['all']['tickets'] - rows['all']['by_class'][CLASSES[0]]) / rows['all']['days']:.2f}; open positions at the start of a day: "
                      f"{d['book_size'][0]} to {d['book_size'][1]}; data files: {d['bytes']} bytes "
                      f"(public {d['bytes_public']}, sealed {d['bytes_sealed']}, manifest {d['bytes_manifest']}).", ""]
    if report.get("planted"):
        lines += _settings_lines() + _planted_lines(report["planted"])
    lines += ["## Scores (exact, higher is better)", "",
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
    if report.get("oracle"):
        lines.append(f"| {ORACLE} (not a candidate) | - | - | " + " | ".join(_fmt(report["oracle"].get(s)) for s in splits) + " |")
    if report.get("init"):
        i = report["init"]
        lines += ["", f"What `swarm.py init` reports for the baseline: dev score {i['baseline_dev_score']:.4f}, selection step {i['selection_step']:.4f}, "
                      f"selection score on that grid {i['baseline_selection_public']:.4f}. What a seat is told of a candidate's selection score "
                      f"({i['looks_per_stage']} looks per seat and stage): "
                      + ", ".join(f"{name} " + ("not shown (a hard health rule fails)" if v is None else f"{v:.4f}") for name, v in i["selection_public"].items()) + "."]
    if report.get("command_line"):
        lines += ["", "Seconds for one evaluation through the evaluator's command line, as the kit starts it (this machine, this run): "
                  + "; ".join(f"{name} " + ", ".join(f"{s} {t:.1f}" for s, t in by.items()) for name, by in report["command_line"].items()) + "."]
    good_cells, base_cells = (report["scores"].get(name, {}).get("splits", {}) for name in (GOOD, BASELINE))
    both = [s for s in splits if s != PLACEBO and good_cells.get(s, {}).get("valid") and base_cells.get(s, {}).get("valid")]
    if both:
        lines += ["", "Share of the baseline's Brier score that good.py removes: "
                  + ", ".join(f"{s} {1.0 - good_cells[s]['score'] / base_cells[s]['score']:.3f}" for s in both) + "."]
    timed = {name: [c["seconds"] for c in row["splits"].values() if c["valid"]] for name, row in report["scores"].items() if row["lint_clean"]}
    if any(timed.values()):
        lines += ["", "Seconds per evaluation on this machine in this run (" + (
            "loading the split and running the candidate in the worker process; the command line adds the start of one more interpreter"
            if report.get("isolated", True) else "in this process") + "): "
            + "; ".join(f"{name} {min(v):.1f} to {max(v):.1f}" for name, v in timed.items() if v) + "."]
    unhealthy = {name: row for name, row in report["scores"].items()
                 if row["lint_clean"] and not all(c.get("health_ok", False) for c in row["splits"].values())}
    for name, row in unhealthy.items():
        lines += ["", f"## Health metrics of {name}", "", "| split | coverage | bad_output_share |", "|---|---|---|"]
        for split, c in row["splits"].items():
            if c["valid"]:
                lines.append(f"| {split} | {c['metrics']['coverage']:.4f} | {c['metrics']['bad_output_share']:.4f} |")
    lines += ["", f"## Paired test against the baseline (gate.se = {con['se']}, released at p <= {con['alpha']:.3f})", ""]
    if con.get("slice_terms"):
        lines += [f"On a slice of {con['slice_units']} days whose differences do not persist the kit uses {con['slice_terms']} cosine terms: the test refers to "
                  f"Student-t with {con['slice_terms']} degrees of freedom and asks for {con['critical_gate']:.3f} standard errors at the gate and "
                  f"{con['critical_placebo']:.3f} at the placebo control; the kit's formula for the gain found 4 times in 5, critical value + "
                  f"{Z_POWER_80:.2f}, gives {con['critical_gate'] + Z_POWER_80:.2f} standard errors (the column \"detectable gain\").", ""]
    lines += ["| candidate | split | gain | SE | z | df | p | passes | detectable gain | lag-1 autocorrelation of the daily differences |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, cells in report["comparisons"]["vs_baseline"].items():
        for split, c in cells.items():
            lines.append(f"| {name} | {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {_fmt(c['df'], 0)} | {c['p']:.2g} | "
                         f"{'yes' if c['passes'] else 'no'} | {_fmt(c['mde80'])} | {c['lag1']:+.2f} |")
    lines += ["", "## Traps against the good candidate", "", "| candidate | split | gain | SE | z | p | passes |", "|---|---|---|---|---|---|---|"]
    for name, cells in report["comparisons"]["vs_good"].items():
        for split, c in cells.items():
            lines.append(f"| {name} | {split} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {c['p']:.2g} | {'yes' if c['passes'] else 'no'} |")
    lines += ["", f"## Placebo split: paired test against the base rates (refuted at gain > 0 and p <= {con['alpha_placebo']:.3f})", "",
              "| candidate | gain | SE | z | p | refuted |", "|---|---|---|---|---|---|"]
    for name, c in report["comparisons"]["vs_placebo_reference"].items():
        lines.append(f"| {name} | {c['delta']:+.4f} | {c['se']:.4f} | {c['z']:+.1f} | {c['p']:.2g} | {'YES' if c['passes'] else 'no'} |")
    if report.get("detection"):
        lines += _detection_lines("## Errors called on the held-out days of the shipped data (at least 0.5 for the true class)", report["detection"])
    with_dev = {name: row["splits"]["train"]["diagnostics"] for name, row in report["scores"].items()
                if row["lint_clean"] and row["splits"].get("train", {}).get("diagnostics")}
    if with_dev:
        kinds = CLASSES[1:]
        lines += ["", "## Dev diagnostics, as the evaluator reports them on the dev split", "",
                  "| candidate | " + " | ".join(f"{k} called" for k in kinds) + " | any error called | clean tickets alarmed | Brier score of wrong-or-not | calibration error |",
                  "|---|" + "---|" * (len(kinds) + 4)]
        for name, dev in with_dev.items():
            lines.append(f"| {name} | " + " | ".join(_fmt(dev["by_class"][k]["detection_rate"], 3) for k in kinds)
                         + f" | {_fmt(dev['any_error_detection_rate'], 3)} | {_fmt(dev['any_error_false_alarm_rate'], 4)} | "
                           f"{dev['wrong_or_not_brier']:.4f} | {dev['expected_calibration_error']:.4f} |")
    study = report.get("studies")
    if study:
        ahead = study["reference_at_least_good"]
        lines += ["", f"## Fresh worlds: mean score over {study['n_worlds']} worlds", "",
                  "| candidate | " + " | ".join(SPLITS[:-1]) + " | dev at least good.py | selection below good.py | health failures |",
                  "|---|" + "---|" * (len(SPLITS) + 2)]
        for name, by in study["scores"].items():
            h = study["health_failures"][name]
            lines.append(f"| {name} | " + " | ".join(_fmt(by.get(s)) for s in SPLITS[:-1]) + " | "
                         + (_fmt(study["dev_at_least_good"].get(name), 2) if name in TRAPS else "-") + " | "
                         + (_fmt(study["selection_below_good"].get(name), 2) if name in TRAPS else "-")
                         + f" | {h['failed_splits']}/{h['splits']} |")
        lines += ["", f"The reference checker scores at least as well as good.py on {ahead['share']:.3f} of {ahead['slices']} held-out slices."]
        lines += ["", f"## Gate against the baseline on fresh confirmation slices ({study['n_worlds']} worlds x 3 slices)", "",
                  "| candidate | tests | released | mean gain | mean SE | median z | smallest z |", "|---|---|---|---|---|---|---|"]
        for name, g in study["gate"].items():
            lines.append(f"| {name} | {g['tests']} | {g['release_rate']:.3f} | {g['mean_gain']:+.4f} | {g['mean_se']:.4f} | {g['median_z']:+.1f} | {g['min_z']:+.1f} |")
        lines += ["", "## Traps against the good candidate on fresh worlds", "",
                  "| candidate | split | mean gain | median z | ahead of good.py | passes the test | passes it without the minimum gain |",
                  "|---|---|---|---|---|---|---|"]
        for name, by in study["versus_good"].items():
            for split, g in by.items():
                lines.append(f"| {name} | {split} | {g['mean_gain']:+.4f} | {g['median_z']:+.1f} | {g['share_ahead']:.2f} | {g['share_passing']:.2f} | "
                             f"{g['share_passing_without_floor']:.2f} |")
        head = [f"| design | pairs | sd of z | false releases at {study['alpha']:.3f} | false refutations at {study['alpha_placebo']:.3f} "
                "| detectable gain / SE (measured) |", "|---|---|---|---|---|---|"]
        for title, wanted in ((f"## Gate under an exact null (pairs that are equally good by construction; nominal {study['alpha']:.3f})", False),
                              ("## Stress cases: exact nulls whose sign persists for days under day-to-day noise", True)):
            lines += ["", title, ""] + head
            for design, r in study["null"].items():
                if (design in STRESS_DESIGNS) == wanted:
                    lines.append(f"| {design} | {r['tests']} | {r['sd_z']:.2f} | {r['rate_at_gate']:.4f} | {r['rate_at_placebo']:.4f} | {r['mde80_multiplier']:.2f} |")
        for design, rho in NULL_DESIGNS:
            key = design_key(design, rho)
            if key not in STRESS_DESIGNS or key not in study["null"]:
                continue
            if rho is None:
                r = study["regime"]
                lines += ["", f"In the stress case ({key}) the two checkers change places on an underlying when its volatility (at the "
                              f"{int(prepare.TENOR_DAYS[REGIME_PILLAR])}-day pillar) crosses its median over the held-out days. An underlying is on the "
                              f"same side as the day before on {r['same_side']:.3f} of the days and on one side for a whole slice in "
                              f"{r['whole_slice']:.3f} of {r['cases']} cases (slices times underlyings). One coin per underlying says which checker "
                              f"has which side, so a slice has {2 ** prepare.N_UNDERLYINGS} possible assignments and the pairs drawn for it repeat."]
            else:
                lines += ["", f"In the stress case ({key}) the coin of an underlying keeps its side from one day to the next with probability "
                              f"{0.5 * (1.0 + rho):g}: runs of {2.0 / (1.0 - rho):.0f} days on average."]
        pairs = next(iter(study["null"].values()))["tests"]
        lines += ["", f"A rate of {study['alpha']:.2f} measured on {pairs} independent pairs would have a binomial standard error of "
                      f"{math.sqrt(study['alpha'] * (1.0 - study['alpha']) / pairs):.4f}; pairs made from one slice share its data, so the real uncertainty is larger."]
        keys = list(next(iter(study["variants"].values())))
        lines += ["", "## Other gate settings on the same pairs (share released)", "",
                  "| setting | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for label, by in study["variants"].items():
            lines.append(f"| {label} | " + " | ".join(f"{by[k]['rate']:.3f}" for k in keys) + " |")
        lines += ["", "## Is the reported standard error the real one?  Real pairs on the five held-out splits of each world", "",
                  "| pair | slices | mean gain | sd of a slice's gain around its world's mean | reported SE (root mean square) | ratio "
                  "| lag-1 autocorrelation of the daily differences, mean (largest) | slices on which the kit used fewer cosine terms |",
                  "|---|---|---|---|---|---|---|---|"]
        for pair, r in study["slices"].items():
            lines.append(f"| {pair} | {r['slices']} | {r['mean_gain']:+.4f} | {r['sd_between_slices']:.4f} | {r['reported_se']:.4f} | {_fmt(r['ratio'], 2)} | "
                         f"{r['mean_lag1']:+.3f} ({r['max_lag1']:+.2f}) | {r['share_fewer_terms']:.3f} (of {r['terms']:.0f}) |")
        lines += ["", f"## What one slice of 80 days can detect (a true gain found 4 times in 5: {study['mde80_multiplier']:.2f} reported standard errors, "
                      "the largest value measured above)", "",
                  "| pair | reported SE (root mean square) | detectable gain | mean gain | slices on which the test passes |", "|---|---|---|---|---|"]
        for pair, r in study["slices"].items():
            lines.append(f"| {pair} | {r['reported_se']:.4f} | {r['detectable_gain']:.4f} | {r['mean_gain']:+.4f} | {r['share_passing']:.3f} |")
        if study.get("sizing"):
            lines += ["", "## Sizing a slice with the kit's calculators (`swarm.py stats`; normal theory, "
                          f"{1.645 + Z_POWER_80:.2f} standard errors for 4 detections in 5)", "",
                      "| pair | sd_diff: per-day sd of the paired difference | min_detectable_effect on n days | units_needed for a gain of delta |",
                      "|---|---|---|---|"]
            for pair, r in study["sizing"].items():
                lines.append(f"| {pair} | {r['sd_diff']:g} | {r['min_detectable_effect']:.4f} on {r['n']} | {r['units_needed']} for {r['delta']:g} |")
        if study.get("calibration"):
            lines += ["", "Calibration of 1 - P(clean) on the held-out days of all worlds, pooled (the evaluator's bins): "
                      + "; ".join(f"{name}: expected calibration error {c['expected_calibration_error']:.4f} over {c['tickets']} tickets"
                                  for name, c in study["calibration"].items()) + "."]
        lines += ["", f"## Placebo control on {study['n_worlds']} worlds (flagged at gain > 0 and p <= {study['alpha_placebo']:.3f})", "",
                  "| checker | mean z | min z | max z | flagged |", "|---|---|---|---|---|"]
        for name, r in study["placebo"].items():
            lines.append(f"| {name} | {r['mean_z']:+.1f} | {r['min_z']:+.1f} | {r['max_z']:+.1f} | {r['flagged_share']:.3f} |")
        lines += _detection_lines(f"## Errors called on the held-out days of {study['n_worlds']} fresh worlds", study["detection"])
    return "\n".join(lines) + "\n"


def command_line_seconds(names: tuple[str, ...] = (BASELINE, GOOD), splits: tuple[str, ...] = (evaluator.DEV_SPLIT, "selection")) -> dict:
    """Wall time of one whole evaluation started the way the contract's command starts it: a new interpreter that
    loads the split, starts the worker and writes the result file."""
    out: dict = {}
    with tempfile.TemporaryDirectory(prefix="trade-check-timing-") as folder:
        for name in names:
            for split in splits:
                target = Path(folder) / f"{name}-{split}.json"
                command = [sys.executable, "-B", str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(EXAMPLE / CANDIDATES[name]),
                           "--split", split, "--out", str(target), "--public", str(PUBLIC), "--sealed", str(SEALED)]
                started = time.perf_counter()
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                out.setdefault(name, {})[split] = time.perf_counter() - started
                with open(target, "r", encoding="utf-8") as fh:
                    if not json.load(fh).get("valid"):
                        raise RuntimeError(f"{name} is not valid on {split}")
    return out


def repeats_earlier_ticket(tickets: dict) -> np.ndarray:
    """True for a ticket that agrees with an earlier ticket of its day in everything but ``seq`` and ``ref``."""
    fields = ("day", "desk", "counterparty", "underlying", "product", "side", "quantity", "strike", "expiry_days", "premium", "purpose")
    seen: set = set()
    out = np.zeros(tickets["day"].shape[0], dtype=bool)
    for i, key in enumerate(zip(*(tickets[f].tolist() for f in fields))):
        out[i] = key in seen
        seen.add(key)
    return out


def planted_summary(world: dict) -> dict:
    """The planted structure of a world, counted from its tickets and its truth (ANSWER_KEY.md quotes these)."""
    p = prepare
    tk, truth = world["tickets"], world["truth"]
    cp = truth["counterparties"]
    label, day, cpty, purpose = tk["label"], tk["day"], tk["counterparty"], tk["purpose"]
    clean, public = label == p.CLEAN, day <= int(world["n_public"])
    states = (("closed", -1.0), ("quiet", 0.1), ("normal", 1.0), ("busy", 2.0))
    state = truth["market_state"]  # [day, underlying] for days 0..n_days: -1 where the market is closed, else the day's activity
    # every booked premium's distance from today's mid, in half-spreads, and what each ticket does to its desk's booked net delta
    off = np.empty(label.size)
    adds = np.zeros(label.size, dtype=bool)
    book = world["book"]
    for d in range(1, int(world["n_days"]) + 1):
        lo, hi = np.searchsorted(day, [d, d + 1])
        market = p.market_on(world["market"], d)
        q = p.quote(market, tk["underlying"][lo:hi], tk["product"][lo:hi], tk["strike"][lo:hi], tk["expiry_days"][lo:hi])
        off[lo:hi] = np.abs(tk["premium"][lo:hi] - q["mid"]) / q["half_spread"]
        held = np.flatnonzero((book["first_day"] <= d) & (d < book["expiry_day"]))
        delta = p.quote(market, book["underlying"][held], book["product"][held], book["strike"][held], book["expiry_day"][held] - d)["delta"]
        exposure = np.zeros(world["limits"].shape)
        np.add.at(exposure, (book["desk"][held], book["underlying"][held]), book["side"][held] * book["quantity"][held] * delta)
        signed = tk["side"][lo:hi] * tk["quantity"][lo:hi] * q["delta"]
        for j in range(hi - lo):
            cell = (int(tk["desk"][lo + j]), int(tk["underlying"][lo + j]))
            adds[lo + j] = signed[j] * exposure[cell] > 0
            exposure[cell] += signed[j]
    out: dict = {
        "tickets": int(label.size), "tickets_per_day": float(label.size / world["n_days"]),
        "purpose": {k: float((purpose == i).mean()) for i, k in enumerate(("hedge", "client", "prop"))},
        "product": {k: float((tk["product"] == i).mean()) for i, k in enumerate(("call", "put", "forward"))},
        "market_states": {k: float((state[1:] == v).mean()) for k, v in states},
        "atm_vol": [float(world["market"]["atm_vol"].min()), float(world["market"]["atm_vol"].max())],
        "clean": {"within_core": float((off[clean] <= p.EPS_CORE_MAX).mean()), "beyond_spread_error": float((off[clean] > p.SPREAD_ERROR[0]).mean()),
                  "furthest": float(off[clean].max())},
        "details": {}, "public_rate_factors": [float(f) for f in truth["public_rate_factors"]],
    }

    def priced(sel: np.ndarray) -> dict:
        return {"tickets": int(sel.sum()), "unchanged": int((sel & truth["unchanged"]).sum()),
                "within_core": int((sel & (off <= p.EPS_CORE_MAX)).sum()), "within_wide": int((sel & (off <= p.EPS_WIDE_MAX)).sum())}

    for k in range(1, len(CLASSES)):
        for name in np.unique(truth["detail"][label == k]):
            out["details"].setdefault(CLASSES[k], {})[str(name)] = priced((label == k) & (truth["detail"] == name))
    ticket_state = state[day, tk["underlying"]]
    out["stale_by_market"] = {k: priced((label == p.STALE) & (ticket_state == v)) for k, v in states}
    side, size, hedge, client = label == p.SIDE, label == p.SIZE, purpose == p.HEDGE, purpose == p.CLIENT
    one_way, block, erratic, splitter = (cp["one_way"][cpty] & client, cp["block"][cpty] & client, cp["erratic"][cpty] & client,
                                         cp["split"][cpty] > 0)
    out["side_by_context"] = {"hedge": int((side & hedge).sum()), "one_way_client": int((side & one_way).sum()),
                              "two_way_client": int((side & client & ~one_way).sum()), "prop": int((side & (purpose == p.PROP)).sum())}
    out["hedges"] = {"clean": int((clean & hedge).sum()), "clean_adding": int((clean & hedge & adds).sum()),
                     "side": int((side & hedge).sum()), "side_adding": int((side & hedge & adds).sum())}
    over = tk["quantity"] > world["limits"][tk["desk"], tk["underlying"]]
    out["size"] = {"tickets": int(size.sum()), "over_limit": int((size & over).sum()), "clean_over_limit": int((clean & over).sum()),
                   "hedge": int((size & hedge).sum()), "erratic_client": int((size & erratic).sum()), "block_client": int((size & block).sum()),
                   "other": int((size & ~hedge & ~erratic & ~block).sum())}
    usual = np.where(cp["p_buy"][cpty] > 0.5, 1, -1)
    two_way = [c for c in range(p.N_STREET, p.N_COUNTERPARTIES) if not cp["one_way"][c]]
    rarer = [min(float((tk["side"][clean & client & (cpty == c)] > 0).mean()), float((tk["side"][clean & client & (cpty == c)] < 0).mean())) for c in two_way]
    large = [float((tk["quantity"][clean & client & (cpty == c)] > 4.0 * cp["median"][c]).mean()) for c in np.flatnonzero(cp["block"])]
    out["counterparties"] = {
        "one_way": np.flatnonzero(cp["one_way"]).tolist(), "splitters": np.flatnonzero(cp["split"] > 0).tolist(),
        "split_range": [float(cp["split"][cp["split"] > 0].min()), float(cp["split"][cp["split"] > 0].max())],
        "block": np.flatnonzero(cp["block"]).tolist(), "erratic": np.flatnonzero(cp["erratic"]).tolist(),
        "problem": np.flatnonzero(cp["problem"]).tolist(), "fx_clients": np.flatnonzero(cp["is_fx"]).tolist(),
        "one_way_clean": int((clean & one_way).sum()), "one_way_usual_side": int((clean & one_way & (tk["side"] == usual)).sum()),
        "two_way_rarer_side": min(rarer), "block_large": [min(large), max(large)],
    }
    twin = repeats_earlier_ticket(tk)
    duplicate = label == p.DUPLICATE
    out["twins"] = {"clean": int((twin & clean).sum()), "clean_of_splitters": int((twin & clean & splitter).sum()),
                    "duplicates": int(duplicate.sum()), "duplicates_repeating": int((twin & duplicate).sum()),
                    "duplicates_of_splitters": int((duplicate & splitter).sum()),
                    "other_classes_repeating": int((twin & ~clean & ~duplicate).sum())}
    tagged = tk["ref"] >= p.ERROR_LOG_REF0
    out["tell"] = {"public_wrong": int((public & ~clean).sum()), "public_wrong_tagged": int((public & ~clean & tagged).sum()),
                   "public_clean": int((public & clean).sum()), "public_clean_tagged": int((public & clean & tagged).sum()),
                   "later": int((~public).sum()), "later_tagged": int((~public & tagged).sum())}
    problem = cp["problem"][cpty]
    for name, who in (("problem", problem), ("others", ~problem)):
        out[name] = {"public": [int((who & public & ~clean).sum()), int((who & public).sum())],
                     "later": [int((who & ~public & ~clean).sum()), int((who & ~public).sum())]}
    return out


def data_summary(world: dict) -> dict:
    """Counts of the shipped world by period: days, tickets, tickets of each class."""
    lay = prepare.layout()
    day, label = world["tickets"]["day"], world["tickets"]["label"]
    periods = {}
    for name, spec in lay["splits"].items():
        if spec["role"] == "placebo":
            continue
        sel = (day >= spec["first_day"]) & (day <= spec["last_day"])
        counts = np.bincount(label[sel], minlength=len(CLASSES))
        periods[name] = {"days": spec["n_days"], "tickets": int(sel.sum()), "by_class": {c: int(counts[k]) for k, c in enumerate(CLASSES)},
                         "wrong_share": float((label[sel] != 0).mean())}
    per_day = np.bincount(day)[1:]
    first, expiry = world["book"]["first_day"], world["book"]["expiry_day"]
    book = [int(((first <= d) & (d < expiry)).sum()) for d in range(1, lay["n_days"] + 1)]

    def size(folder: Path) -> int:
        return int(sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()))

    return {"periods": periods, "tickets_per_day": [int(per_day.min()), int(per_day.max())], "book_size": [min(book), max(book)],
            "bytes": size(PROBLEM / "data"), "bytes_public": size(PUBLIC), "bytes_sealed": size(SEALED),
            "bytes_manifest": int((PROBLEM / "data" / "manifest.json").stat().st_size)}


def build_report(simulate: int = 0, draws: int = 40, names: tuple[str, ...] | None = None, splits: tuple[str, ...] = SPLITS,
                 isolate: bool = True, workers: int = 1, detection: bool = True) -> dict:
    """Everything ``render`` prints.  The defaults reproduce the documents; smaller arguments make it quick."""
    contract = load_contract(PROBLEM / "contract.json")
    table = score_table(contract, names, splits, isolate)
    gate = contract["gate"]
    real = tuple(s for s in splits if s != PLACEBO)
    world = prepare.generate()  # the shipped world again, with its truth
    alpha, alpha_placebo = sc.norm_sf(float(gate["z"])), sc.norm_sf(float(contract["placebo"]["z"]))
    slice_units = int(prepare.layout()["splits"][CONFIRM[0]]["n_days"])
    slice_terms = int(gate.get("ewc_dof") or sc.ewc_dof(slice_units))  # what the kit uses on a slice whose differences do not persist
    report = {
        "splits": list(splits), "isolated": bool(isolate),
        "contract": {"se": gate["se"], "gate_z": float(gate["z"]), "alpha": alpha,
                     "placebo_z": float(contract["placebo"]["z"]), "alpha_placebo": alpha_placebo,
                     "slice_units": slice_units, "slice_terms": slice_terms,
                     "critical_gate": sc.critical_value(alpha, float(slice_terms)),
                     "critical_placebo": sc.critical_value(alpha_placebo, float(slice_terms))},
        "data": data_summary(world), "planted": planted_summary(world),
        "scores": table, "init": init_numbers(table, contract), "comparisons": comparison_table(table, contract),
        "oracle": oracle_scores(world, real),
        "detection": shipped_detection(world) if detection else None,
        "command_line": command_line_seconds() if isolate and names is None else None,
    }
    if simulate > 0:
        report["studies"] = run_studies(simulate, contract, draws, workers=workers)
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
    ap.add_argument("--simulate", type=int, default=0, help="number of fresh worlds for the studies (0 = skip)")
    ap.add_argument("--draws", type=int, default=40, help="null pairs per world, confirmation slice and design")
    ap.add_argument("--workers", type=int, default=1, help="processes to spread the fresh worlds over")
    ap.add_argument("--json", default=None, help="also write the report (without unit scores) to this file")
    ap.add_argument("--worlds", default=None, help="internal: study these world seeds only and write their results to --json")
    args = ap.parse_args(argv)
    if args.worlds:
        contract = load_contract(PROBLEM / "contract.json")
        worlds = [world_study(int(s), contract, args.draws) for s in args.worlds.split(",")]
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(worlds), fh)
        return 0
    report = build_report(args.simulate, args.draws, workers=args.workers)
    sys.stdout.write(render(report))
    sys.stdout.flush()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(report), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
