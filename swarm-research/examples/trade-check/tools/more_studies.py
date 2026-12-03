# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Four studies behind numbers of README.md and ANSWER_KEY.md that tools/prove.py does not print (not for swarm
agents: it reads sealed data and the generator's truth).

    uv run tools/more_studies.py                        every section, at the sizes the documents quote
    uv run tools/more_studies.py --workers 6            the same, the worlds spread over 6 processes
    uv run tools/more_studies.py --section clips        one section; --section may be given more than once
    uv run tools/more_studies.py --section placebo --worlds 50     a section on fewer fresh worlds
    uv run tools/more_studies.py --json studies.json    also write everything as JSON

What each section asks:

* overtrust   Does the contract's paired test release a copy of a sound checker that is worse on average, when
              what it gains is small and frequent and what it loses is large and rare?  The copy trusts one
              counterparty more than the evidence warrants: for that client's tickets which the incumbent
              already believes clean, the five error probabilities are multiplied by 0.1.  Incumbents: the
              reference checker (so the copy is worse in expectation by construction: the Brier score is
              strictly proper) and good.py.  Measured on the confirmation slices of fresh worlds, with the test
              alone, with ``gate.require_wilcoxon`` and with several values of ``gate.min_effect``.
* tailored    How large must ``gate.min_effect`` be?  Copies of the reference checker built to clear a floor:
              "clean" with certainty for the K tickets of a slice whose probability of being wrong is nearest
              to q.  For each floor, the copy that is released most often, on the same slices.
* clips       Is the reference checker's row an upper bound?  It is not: when an error hits one of the two
              clips of a split order, the other clip shows what was dealt.  The section counts such tickets in
              the shipped world, adds the evidence to the reference checker and to good.py, and measures what
              each gains on the shipped held-out splits and on fresh ones, and how the contract's test judges
              good.py with the evidence against good.py.
* placebo     Does the placebo control flag an honest candidate that knows nothing about any ticket?  The
              candidates are the placebo reference with its probability of "clean" moved up or down a little.
              Measured in the same worlds with the placebo labels drawn as prepare.py draws them (each from the
              reference's own answer) and permuted as it made them before (the period's real labels among its
              tickets): a permutation keeps the level of the labels, and the reference estimates it from the
              public period with an error that all days of the placebo period share.  For the drawn labels
              also each world's chance of a flag, from more draws of them.

``overtrust`` and ``tailored`` use the same fresh worlds; each world is generated once when both are run.
Decisions are taken with the kit's own functions (``swarmlab.gate.paired_statistic`` and ``passes``), reached
through ``tools/prove.py``, which this script loads; every seed is fixed, so a run prints the same numbers again.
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
import types
from pathlib import Path

sys.dont_write_bytecode = True  # this script imports prove.py, which imports the evaluator and candidates by path
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one numerical thread per process; set before numpy is first imported

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prove = _load("trade_check_prove_for_more_studies", EXAMPLE / "tools" / "prove.py")
prepare, evaluator, sc = prove.prepare, prove.evaluator, prove.sc
CLASSES = evaluator.CLASSES
ORACLE, GOOD = prove.ORACLE, prove.GOOD

SECTIONS = ("overtrust", "tailored", "clips", "placebo")
COPIES_SEED, COPIES_WORLDS = 8500, 120  # overtrust and tailored: fresh worlds 8500, 8501, ...; their confirmation slices
CLIPS_SEED, CLIPS_WORLDS = 9100, 20  # clips: the shipped world, and the held-out splits of these fresh worlds
PLACEBO_SEED, PLACEBO_WORLDS = 12000, 600  # placebo: the placebo split of each of these fresh worlds
SHIPPED = "shipped"
FLOORS = (0.0, 0.0005, 0.001, 0.0015, 0.002)  # values of gate.min_effect; the first is the test alone
TRUST_FACTOR = 0.1  # overtrust: the five error probabilities of the trusted tickets are multiplied by this
TRUST_FROM = 0.9  # ... for tickets to which the incumbent gives at least this for "clean"
TRUST_MIN_TICKETS = 5  # ... and only if a slice has at least this many of them for the counterparty
TAILORED_Q = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)  # tailored: the probability of being wrong that the chosen tickets are nearest to
TAILORED_K = (5, 6, 8, 10, 12, 16, 24, 40)  # ... and how many tickets are chosen
SAME_ORDER = ("desk", "counterparty", "underlying", "product", "strike", "expiry_days", "purpose")  # what no error changes
TOUCHED = ("side", "quantity", "premium")  # the fields an error on one clip can change
ORACLE_CLIPS, GOOD_CLIPS = ORACLE + " with the clips", GOOD + " with the clips"
CLIP_PAIRS = ((ORACLE_CLIPS, ORACLE), (GOOD_CLIPS, GOOD))
SURE = 0.94  # GoodWithClips: the weight of the verdict that two clips give, against what good.py said of the ticket
PLACEBO_SHIFTS = (0.001, -0.001, 0.02, -0.02)  # placebo: what is added to the reference's probability of "clean"
CONSTRUCTIONS = ("drawn", "permuted")  # placebo: the labels as prepare.py draws them, and as it permuted them before
MORE_DRAWS = 100  # placebo: more draws of the drawn labels per world (seeds 1000 * world seed + k), for the chance of a flag


# ----------------------------------------------------------------------- the paired test


def statistic(challenger_units, incumbent_units, contract: dict) -> dict:
    """The kit's paired statistic of challenger > incumbent for two series of unit scores."""
    ids = [f"u{i}" for i in range(len(challenger_units))]
    return prove.paired_statistic(contract, {"unit_ids": ids, "unit_scores": [float(x) for x in challenger_units]},
                                  {"unit_ids": ids, "unit_scores": [float(x) for x in incumbent_units]})


def released(stat: dict, contract: dict, min_effect: float, require_wilcoxon: bool | None = None) -> bool:
    """The gate's rule at the contract's threshold with a minimum gain of ``min_effect`` (``require_wilcoxon``: None
    for what the contract says)."""
    gate = contract["gate"]
    wilcoxon = bool(gate.get("require_wilcoxon")) if require_wilcoxon is None else bool(require_wilcoxon)
    return bool(prove.gate_passes(stat, float(gate["z"]), float(min_effect), wilcoxon))


def one_sign_verdicts(contract: dict, n_units: int = 80, most: int = 6) -> list[dict]:
    """The contract's test without a minimum gain, for a challenger that is ahead by the same amount on k evenly
    spaced days of ``n_units`` and level on all others.

    With fewer than 25 days that differ the kit takes the exact signed-rank p-value when it is the
    larger one, and for k differences of one sign that is 0.5 ** k whatever their size: no p-value
    of such a pair can be smaller.
    """
    out = []
    for k in range(1, most + 1):
        ahead = np.zeros(n_units)
        ahead[np.linspace(0, n_units, k, endpoint=False).astype(int) + n_units // (2 * k)] = 1e-4
        stat = statistic(ahead, np.zeros(n_units), contract)
        out.append({"days": k, "p": float(stat["p_one_sided"]), "released": released(stat, contract, 0.0)})
    return out


# ------------------------------------------------------- overtrust and tailored: copies


def _slice(bundle: dict) -> tuple[np.ndarray, int, np.ndarray]:
    return evaluator.ticket_days(bundle), int(bundle["days"].size), bundle["labels"]


def overtrusting_copies(base: np.ndarray, bundle: dict, contract: dict) -> list[dict]:
    """One over-trusting copy of the checker with rows ``base`` per client, on one slice.

    The copy answers with ``base``, except for the client tickets of one counterparty to which
    ``base`` gives at least TRUST_FROM for "clean": there the five error probabilities are multiplied
    by TRUST_FACTOR and the rest goes to "clean".  A record per counterparty with at least
    TRUST_MIN_TICKETS such tickets: how many there are, how many of them are wrong, how many the
    incumbent expects to be wrong, the copy's gain on the slice, and whether the gate would release
    it at each minimum gain of FLOORS and with ``require_wilcoxon`` (no minimum gain).
    """
    day, n_days, labels = _slice(bundle)
    tables, at = bundle["tables"], bundle["rows"]
    counterparty, purpose = tables["ticket_counterparty"][at], tables["ticket_purpose"][at]
    own = evaluator.score_rows(base, labels, day, n_days)["unit_scores"]
    out = []
    for c in range(prepare.N_STREET, prepare.N_COUNTERPARTIES):
        group = (counterparty == c) & (purpose == prepare.CLIENT) & (base[:, 0] >= TRUST_FROM)
        if group.sum() < TRUST_MIN_TICKETS:
            continue
        rows = base.copy()
        rows[group, 1:] *= TRUST_FACTOR
        rows[group, 0] = 1.0 - rows[group, 1:].sum(axis=1)
        units = evaluator.score_rows(rows, labels, day, n_days)["unit_scores"]
        stat = statistic(units, own, contract)
        out.append({"counterparty": int(c), "tickets": int(group.sum()), "wrong": int((labels[group] != 0).sum()),
                    "expected_wrong": float((1.0 - base[group, 0]).sum()), "gain": float((units - own).mean()),
                    "released": [released(stat, contract, floor) for floor in FLOORS],
                    "released_wilcoxon": released(stat, contract, 0.0, require_wilcoxon=True)})
    return out


def tailored_copies(base: np.ndarray, bundle: dict, contract: dict) -> dict:
    """The copies built to clear a floor, on one slice: per design (q of TAILORED_Q, then K of TAILORED_K) the
    number of wrong tickets among the K chosen ones, their mean probability of being wrong under ``base``, the
    copy's gain on the slice, and whether the gate would release it at each minimum gain of FLOORS.

    A copy answers with ``base``, except that the K tickets of the slice whose probability of being
    wrong (1 - P(clean)) is nearest to q are answered "clean" with certainty.
    """
    day, n_days, labels = _slice(bundle)
    own = evaluator.score_rows(base, labels, day, n_days)["unit_scores"]
    doubt = 1.0 - base[:, 0]
    out: dict = {"wrong": [], "doubt": [], "gain": [], "released": []}
    for q in TAILORED_Q:
        order = np.argsort(np.abs(doubt - q), kind="stable")
        for k in TAILORED_K:
            group = order[:k]
            rows = base.copy()
            rows[group] = 0.0
            rows[group, 0] = 1.0
            units = evaluator.score_rows(rows, labels, day, n_days)["unit_scores"]
            stat = statistic(units, own, contract)
            out["wrong"].append(int((labels[group] != 0).sum()))
            out["doubt"].append(float(doubt[group].mean()))
            out["gain"].append(float((units - own).mean()))
            out["released"].append([released(stat, contract, floor) for floor in FLOORS])
    return out


def copies_world(seed: int, contract: dict, sections: tuple[str, ...] = ("overtrust", "tailored"),
                 splits: tuple[str, ...] = prove.CONFIRM) -> dict:
    """What ``overtrust`` and ``tailored`` need from one fresh world, as plain numbers (JSON-ready).

    ``overtrust``: per incumbent (the reference checker, good.py) the records of ``overtrusting_copies``
    for every slice of ``splits``; ``tailored``: per slice the lists of ``tailored_copies`` with the
    reference checker as incumbent.
    """
    world = prepare.generate(seed)
    train = prepare.tables(world, 1, world["n_public"], first_market_day=0)
    checkers = {ORACLE: prove.Oracle(world)}
    if "overtrust" in sections:
        checkers[GOOD] = prove._fitted(GOOD, train)
    out: dict = {"seed": int(seed), "slices": len(splits), "overtrust": {name: [] for name in checkers}, "tailored": []}
    for split in splits:
        bundle = prove.world_bundle(world, split)
        for name, checker in checkers.items():
            rows = evaluator.run_candidate(checker, bundle, quiet=False)
            if "overtrust" in sections:
                out["overtrust"][name] += overtrusting_copies(rows, bundle, contract)
            if "tailored" in sections and name == ORACLE:
                out["tailored"].append(tailored_copies(rows, bundle, contract))
    return out


def _share(values) -> float | None:
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size else None


def _median(values) -> float | None:
    values = np.asarray(values, dtype=float)
    return float(np.median(values)) if values.size else None


def overtrust_summary(worlds: list[dict]) -> dict:
    """The table of the over-trusting copies from per-world results (see ``copies_world``)."""
    out: dict = {"worlds": len(worlds), "seeds": [w["seed"] for w in worlds], "slices": int(sum(w["slices"] for w in worlds)), "incumbents": {}}
    for name in worlds[0]["overtrust"]:
        records = [r for w in worlds for r in w["overtrust"][name]]
        gain = np.array([r["gain"] for r in records], dtype=float)
        wrong = np.array([r["wrong"] for r in records])
        by_floor = np.array([r["released"] for r in records], dtype=bool).reshape(len(records), len(FLOORS))
        lucky, alone = wrong == 0, by_floor[:, 0]
        out["incumbents"][name] = {
            "pairs": len(records), "tickets_median": _median([r["tickets"] for r in records]),
            "wrong_mean": _share(wrong), "expected_wrong_mean": _share([r["expected_wrong"] for r in records]),
            "none_wrong": _share(lucky), "true_gain": _share(gain),
            "true_gain_se": float(gain.std(ddof=1) / math.sqrt(gain.size)) if gain.size > 1 else None,
            "ahead": _share(gain > 0), "gain_when_none_wrong": _median(gain[lucky]), "gain_when_ahead": _median(gain[gain > 0]),
            "released": _share(alone), "released_none_wrong": _share(alone[lucky]), "released_some_wrong": _share(alone[~lucky]),
            "released_wilcoxon": _share([r["released_wilcoxon"] for r in records]),
            "released_by_floor": {f"{floor:g}": int(by_floor[:, i].sum()) for i, floor in enumerate(FLOORS)},
        }
    return out


def tailored_summary(worlds: list[dict], contract: dict) -> dict:
    """The tables of the copies built to clear a floor from per-world results (see ``copies_world``).

    ``designs``: one row per (q, K); ``worst``: per minimum gain the first design with the highest
    share of slices on which it is released, and the binomial standard error of that share.
    """
    slices = [s for w in worlds for s in w["tailored"]]
    designs = [(q, k) for q in TAILORED_Q for k in TAILORED_K]
    wrong = np.array([s["wrong"] for s in slices]).reshape(len(slices), len(designs))
    doubt = np.array([s["doubt"] for s in slices], dtype=float).reshape(len(slices), len(designs))
    gain = np.array([s["gain"] for s in slices], dtype=float).reshape(len(slices), len(designs))
    by_floor = np.array([s["released"] for s in slices], dtype=bool).reshape(len(slices), len(designs), len(FLOORS))
    rows = []
    for d, (q, k) in enumerate(designs):
        lucky = wrong[:, d] == 0
        rows.append({"q": q, "k": k, "doubt": float(doubt[:, d].mean()), "none_wrong": float(lucky.mean()),
                     "true_gain": float(gain[:, d].mean()), "gain_when_none_wrong": _median(gain[lucky, d]),
                     "released": [float(x) for x in by_floor[:, d].mean(axis=0)]})
    worst = []
    for i, floor in enumerate(FLOORS):
        d = max(range(len(designs)), key=lambda j: (rows[j]["released"][i], -j))
        rate = rows[d]["released"][i]
        worst.append({"floor": floor, "rate": rate, "q": rows[d]["q"] if rate > 0 else None, "k": rows[d]["k"] if rate > 0 else None,
                      "binomial_se": math.sqrt(rate * (1.0 - rate) / len(slices))})
    return {"worlds": len(worlds), "seeds": [w["seed"] for w in worlds], "slices": len(slices), "designs": rows, "worst": worst,
            "worse_on_average": int(sum(r["true_gain"] < 0 for r in rows)), "one_sign": one_sign_verdicts(contract)}


# ------------------------------------------------------------- clips: split orders


def unrepeated(tickets: dict) -> np.ndarray:
    """True for a ticket that no other ticket of the same table agrees with in SAME_ORDER and TOUCHED."""
    fields = SAME_ORDER + TOUCHED
    keys = list(zip(*(np.asarray(tickets[f]).tolist() for f in fields)))
    count: dict = {}
    for key in keys:
        count[key] = count.get(key, 0) + 1
    return np.array([count[key] == 1 for key in keys], dtype=bool)


def clip_pairs(tickets: dict, candidates, same: tuple[str, ...] = SAME_ORDER) -> list[tuple[int, int, str]]:
    """Pairs ``(i, j, field)`` of ``candidates`` (positions in ``tickets``) that agree in every field of ``same`` and
    differ in exactly one of side, quantity and premium, ``field``.  Three or more tickets that agree in
    ``same`` are left alone."""
    groups: dict = {}
    for i in candidates:
        groups.setdefault(tuple(float(tickets[f][i]) for f in same), []).append(int(i))
    out = []
    for members in groups.values():
        if len(members) != 2:
            continue
        i, j = members
        differ = [f for f in TOUCHED if float(tickets[f][i]) != float(tickets[f][j])]
        if len(differ) == 1:
            out.append((i, j, differ[0]))
    return out


class OracleWithClips(prove.Oracle):
    """The reference checker with one more piece of evidence: the other clip of a split order.

    Two client tickets of a splitting counterparty on one day that agree in everything but one of
    side, quantity and premium are read as the two clips of one order, one of which was hit by an
    error.  The pair says that one of the two is wrong and in which field; which of the two, and for
    a premium whether it is a price or a stale error, is decided by Bayes' rule from what the
    generator does: the weight of "ticket i is the wrong one" is the probability that an error turns
    ticket j, taken as dealt, into ticket i.
    """

    def check(self, day: dict) -> np.ndarray:
        rows = super().check(day)
        p = prepare
        t = day["tickets"]
        candidates = [i for i in np.flatnonzero(unrepeated(t))
                      if int(t["purpose"][i]) == p.CLIENT and float(self.cp["split"][int(t["counterparty"][i])]) > 0]
        pairs = clip_pairs(t, candidates)
        if not pairs:
            return rows
        now = p.quote(day["market"], t["underlying"], t["product"], t["strike"], t["expiry_days"])
        then = p.quote(day["prev_market"], t["underlying"], t["product"], t["strike"], t["expiry_days"])
        for i, j, field in pairs:
            first, second = self.clip_weights(day, now, then, i, j, field), self.clip_weights(day, now, then, j, i, field)
            total = first.sum() + second.sum()
            if total <= 0.0:
                continue
            first, second = first / total, second / total
            rows[i] = first
            rows[i, p.CLEAN] = second.sum()
            rows[j] = second
            rows[j, p.CLEAN] = first.sum()
        return rows

    def clip_weights(self, day: dict, now: dict, then: dict, wrong: int, right: int, field: str) -> np.ndarray:
        """By class: the probability (or, for a quantity, its density) with which an error turns ticket ``right``,
        taken as dealt, into ticket ``wrong``."""
        p = prepare
        t = day["tickets"]
        c, und, product, desk = (int(t[k][right]) for k in ("counterparty", "underlying", "product", "desk"))
        out = np.zeros(len(CLASSES))
        if field == "side":
            buy = float(self.cp["p_buy"][c])
            out[p.SIDE] = buy if int(t["side"][right]) > 0 else 1.0 - buy
        elif field == "quantity":
            dealt, booked = float(t["quantity"][right]), float(t["quantity"][wrong])
            for factor, weight in zip(p.SIZE_FACTORS, p.SIZE_MIX):
                if p.round_quantity(dealt * factor) == booked:
                    out[p.SIZE] += weight * self.order_density(dealt, p.CLIENT, c, desk, und, float(day["limits"][desk, und]))
        else:
            mix = p.PRICE_MIX_FORWARD if product == p.FORWARD else p.PRICE_MIX_OPTION
            tick = 10.0 ** -p.PREMIUM_DECIMALS[und]
            mid, h, atm = float(now["mid"][right]), float(now["half_spread"][right]), float(now["atm_value"][right])
            dealt, booked = float(t["premium"][right]), float(t["premium"][wrong])
            eps = (dealt - mid) / h
            density = self.eps_density(eps, tick / h) / h  # of the premium that was dealt
            if p.round_premium(float(then["mid"][right]) + eps * float(then["half_spread"][right]), und) == booked:
                out[p.STALE] = density
            gross = 0.5 * float(p.round_premium(dealt * 10.0, und) == booked) + 0.5 * float(p.round_premium(dealt * 0.1, und) == booked)
            at_atm = float(product != p.FORWARD and p.round_premium(atm + eps * h, und) == booked)
            off = abs(booked - mid) / h
            lo, hi = p.SPREAD_ERROR
            spread = 0.5 / (hi - lo) / h * tick if lo - tick / h <= off <= hi + tick / h else 0.0
            out[p.PRICE] = density * (mix[0] * gross + mix[1] * at_atm + mix[2] * spread)
        return out


class GoodWithClips:
    """good.py with the same evidence, as a candidate could add it from what it is handed.

    Two client tickets of a day that agree in everything but one of side, quantity and premium are
    read as two clips, one of them wrong in that field.  Which one: for a side, the ticket against
    the habit of a counterparty that has only ever dealt one way in the public period, else either;
    for a quantity, a factor of a hundred decides, else what good.py thought of the two sizes; for a
    premium, the one that fits yesterday's market with the other's distance from mid is stale, else
    the one further from today's mid is a price error.  The verdict gets the weight SURE against what
    good.py said of the ticket.  ``module`` is good.py, loaded and fitted; its pricing function and
    its record of the sides each client has dealt are used as they are (``_quote``, ``_M``,
    ``MIN_HISTORY``).
    """

    def __init__(self, module: types.ModuleType) -> None:
        self.module = module

    @staticmethod
    def verdict(rows: np.ndarray, i: int, klass: int, weight: float) -> None:
        """Put ``weight`` of ticket i's verdict on ``klass`` and the rest on clean."""
        rows[i] = (1.0 - SURE) * rows[i]
        rows[i, klass] += SURE * weight
        rows[i, prepare.CLEAN] += SURE * (1.0 - weight)

    def check(self, day: dict) -> np.ndarray:
        m, p = self.module, prepare
        rows = np.array(m.check(day), dtype=float)
        t, tenors = day["tickets"], day["tenor_days"]
        candidates = [i for i in np.flatnonzero(unrepeated(t)) if int(t["purpose"][i]) == p.CLIENT]
        pairs = clip_pairs(t, candidates)
        if not pairs:
            return rows
        mid, half, _, _ = m._quote(day["market"], tenors, t["underlying"], t["product"], t["strike"], t["expiry_days"])
        mid_y, half_y, _, _ = m._quote(day["prev_market"], tenors, t["underlying"], t["product"], t["strike"], t["expiry_days"])
        changed = []
        for i, j, field in pairs:
            if field == "side":
                sells, buys = m._M["sides"].get(int(t["counterparty"][i]), (0, 0))
                wi = 0.5
                if sells + buys >= m.MIN_HISTORY and min(sells, buys) == 0:  # a one-way counterparty
                    usual = 1 if buys > 0 else -1
                    wi = 0.02 if int(t["side"][i]) == usual else 0.98
                klass = p.SIDE
            elif field == "quantity":
                ratio = float(t["quantity"][i]) / float(t["quantity"][j])
                if not any(abs(ratio / f - 1.0) < 0.006 for f in (0.01, 0.1, 10.0, 100.0)):
                    continue
                if ratio > 50.0 or ratio < 0.02:
                    wi = 1.0 if ratio > 50.0 else 0.0
                else:
                    a, b = rows[i, p.SIZE] + 1e-4, rows[j, p.SIZE] + 1e-4
                    wi = a / (a + b)
                klass = p.SIZE
            else:
                tick = 10.0 ** -p.PREMIUM_DECIMALS[int(t["underlying"][i])]
                eps_i = (t["premium"][i] - mid[i]) / half[i]
                eps_j = (t["premium"][j] - mid[j]) / half[j]
                i_stale = abs(t["premium"][i] - (mid_y[i] + eps_j * half_y[i])) <= 0.6 * tick
                j_stale = abs(t["premium"][j] - (mid_y[j] + eps_i * half_y[j])) <= 0.6 * tick
                if i_stale != j_stale:
                    wi, klass = (1.0 if i_stale else 0.0), p.STALE
                else:  # the premium that is further from today's mid
                    wi, klass = (0.95 if abs(eps_i) > abs(eps_j) else 0.05), (p.STALE if i_stale else p.PRICE)
            self.verdict(rows, i, klass, wi)
            self.verdict(rows, j, klass, 1.0 - wi)
            changed += [i, j]
        rows[changed] = rows[changed] / rows[changed].sum(axis=1, keepdims=True)
        return rows


def sibling_counts(world: dict) -> dict:
    """Tickets of a world that have a sibling on their day agreeing with them in everything but one of side,
    quantity and premium: how many, how many of them are clips of a split order (the generator's truth), their
    classes; and the side errors that nothing else shows, with and without such a sibling."""
    p = prepare
    tk, truth = world["tickets"], world["truth"]
    label, purpose, counterparty = tk["label"], tk["purpose"], tk["counterparty"]
    field_of: dict = {}
    for i, j, field in clip_pairs(tk, range(label.size), same=("day",) + SAME_ORDER):
        field_of[i] = field_of[j] = field
    has = np.zeros(label.size, dtype=bool)
    has[list(field_of)] = True
    side = label == p.SIDE
    client = purpose == p.CLIENT
    unseen = side & ((client & ~truth["counterparties"]["one_way"][counterparty]) | (purpose == p.PROP))
    return {"tickets": int(has.sum()), "clips": int((has & (truth["clip"] > 0)).sum()),
            "by_class": {name: int((has & (label == k)).sum()) for k, name in enumerate(CLASSES)},
            "side_errors": int(side.sum()), "side_unseen": int(unseen.sum()),
            "side_unseen_with_sibling": int(sum(1 for i in np.flatnonzero(unseen) if field_of.get(int(i)) == "side"))}


def clips_world(seed: int | None, contract: dict, splits: tuple[str, ...] = prove.HELD_OUT) -> dict:
    """The two checkers with and without the evidence of the clips on the splits of one world (None: the shipped one).

    Per pair of CLIP_PAIRS and split: both scores, the gain, and the contract's paired test of the
    checker with the evidence against the one without (its standard error, the number of days on
    which the two differ, the verdict with and without the contract's minimum gain).  For the
    shipped world also ``sibling_counts``.
    """
    world = prepare.generate() if seed is None else prepare.generate(int(seed))
    train = prepare.tables(world, 1, world["n_public"], first_market_day=0)
    module = prove.load_module("trade_check_more_studies_good", EXAMPLE / prove.CANDIDATES[GOOD])
    module.fit(evaluator.train_view(train))
    checkers = {ORACLE: prove.Oracle(world), ORACLE_CLIPS: OracleWithClips(world),
                GOOD: types.SimpleNamespace(check=module.check), GOOD_CLIPS: GoodWithClips(module)}
    out: dict = {"seed": SHIPPED if seed is None else int(seed), "pairs": {}}
    for split in splits:
        bundle = prove.world_bundle(world, split)
        results = {name: evaluator.result_from_rows(bundle, evaluator.run_candidate(checker, bundle, quiet=False))
                   for name, checker in checkers.items()}
        for plus, base in CLIP_PAIRS:
            test = prove.paired(results[plus], results[base], contract)
            differ = np.asarray(results[plus]["unit_scores"]) != np.asarray(results[base]["unit_scores"])
            out["pairs"].setdefault(f"{plus} - {base}", []).append({
                "split": split, "base": results[base]["score"], "plus": results[plus]["score"], "gain": test["delta"],
                "se": test["se"], "critical_value": test["critical_value"], "p": test["p"], "days_that_differ": int(differ.sum()),
                "passes": bool(test["passes"]), "passes_without_floor": bool(test["passes_without_floor"])})
    if seed is None:
        out["siblings"] = sibling_counts(world)
    return out


def clips_summary(worlds: list[dict]) -> dict:
    """The tables of the split-order evidence from per-world results (see ``clips_world``): the shipped world as it
    is, and per pair the fresh slices pooled."""
    shipped = next((w for w in worlds if w["seed"] == SHIPPED), None)
    fresh = [w for w in worlds if w["seed"] != SHIPPED]
    out: dict = {"shipped": shipped, "fresh": {}, "fresh_worlds": len(fresh), "seeds": [w["seed"] for w in fresh]}
    if shipped:
        out["shipped_gain"] = {pair: {"mean": float(np.mean([c["gain"] for c in cells])), "min": float(min(c["gain"] for c in cells)),
                                      "max": float(max(c["gain"] for c in cells)), "ahead": int(sum(c["gain"] > 0 for c in cells)),
                                      "splits": len(cells)}
                               for pair, cells in shipped["pairs"].items()}
    for pair in (fresh[0]["pairs"] if fresh else {}):
        cells = [c for w in fresh for c in w["pairs"][pair]]
        gain = np.array([c["gain"] for c in cells], dtype=float)
        se = math.sqrt(float(np.mean([c["se"] ** 2 for c in cells])))
        critical = float(np.median([c["critical_value"] for c in cells]))
        out["fresh"][pair] = {"slices": len(cells), "mean_gain": float(gain.mean()),
                              "sd_gain": float(gain.std(ddof=1)) if gain.size > 1 else None,
                              "ahead": int((gain > 0).sum()), "reported_se": se, "critical_value": critical, "gain_asked": critical * se,
                              "days_that_differ": _median([c["days_that_differ"] for c in cells]),
                              "released": int(sum(c["passes"] for c in cells)),
                              "released_without_floor": int(sum(c["passes_without_floor"] for c in cells))}
    return out


# ------------------------------------------------------- placebo: the level of the labels


def shifted(base, delta: float) -> np.ndarray:
    """Six probabilities ``base`` with the first (clean) moved by ``delta`` and the five others rescaled so that the
    six sum to 1."""
    base = np.asarray(base, dtype=float)
    clean = base[0] + float(delta)
    return np.concatenate([[clean], base[1:] * (1.0 - clean) / (1.0 - base[0])])


def permuted_labels(world: dict, seed: int) -> np.ndarray:
    """The placebo labels as ``prepare.placebo_labels`` made them before it drew them: the mirrored period's real
    labels permuted among its tickets (``numpy.random.RandomState(seed).permutation``).  For this study only."""
    labels = world["tickets"]["label"][prepare.placebo_rows(world)]
    return labels[np.random.RandomState(seed).permutation(labels.size)]


def placebo_world(seed: int, contract: dict, shifts: tuple[float, ...] = PLACEBO_SHIFTS, more_draws: int = MORE_DRAWS) -> dict:
    """The placebo control applied to the reference with its level moved, in one fresh world, with two sets of labels.

    The world's placebo split is its selection period with the labels of ``prepare.placebo_labels`` (seed
    ``seed`` + 100000, as in ``tools/prove.py``), "drawn"; and the same period with the labels of
    ``permuted_labels`` (the same seed), "permuted", as the placebo split was made before.  The reference is the
    contract's placebo reference, fitted on the world's public period; a candidate answers every ticket with
    ``shifted(reference, shift)``.  Per set of labels and shift: the gain, the reported standard error, z, and
    whether the control flags the candidate (gain above 0 and one-sided p at most the tail area of
    ``placebo.z``).  Also the reference's six probabilities and, per set of labels, the share of clean ones.
    For the drawn labels also ``chance``: per shift, the share of ``more_draws`` more draws of them
    (``prepare.placebo_labels`` with seeds 1000 * ``seed`` + k) on which the control flags the candidate, which
    estimates this world's chance of a flag better than its one draw does.
    """
    world = prepare.generate(int(seed))
    train = prepare.tables(world, 1, world["n_public"], first_market_day=0)
    bundle = prove.world_bundle(world, prove.PLACEBO, placebo_seed=int(seed) + 100000)
    day, n_days, drawn = _slice(bundle)
    reference_rows = evaluator.run_candidate(prove._fitted(prove.REFERENCE, train), bundle, quiet=False)
    base = reference_rows[0]
    moved = {f"{shift:+g}": prove.constant_rows(bundle, shifted(base, shift)) for shift in shifts}

    def verdicts(labels: np.ndarray) -> dict:
        reference = evaluator.score_rows(reference_rows, labels, day, n_days)["unit_scores"]
        return {key: prove.gate_decision(evaluator.score_rows(rows, labels, day, n_days)["unit_scores"], reference, contract,
                                         z=float(contract["placebo"]["z"])) for key, rows in moved.items()}

    out: dict = {"seed": int(seed), "reference": [float(x) for x in base], "more_draws": int(more_draws), "constructions": {}}
    for name, labels in zip(CONSTRUCTIONS, (drawn, permuted_labels(world, int(seed) + 100000))):
        out["constructions"][name] = {"period_clean": float((labels == prepare.CLEAN).mean()), "shifts": {
            key: {"gain": v["delta"], "se": v["se"], "z": v["z"], "flagged": bool(v["passes"])} for key, v in verdicts(labels).items()}}
    if more_draws > 0:
        flags = {key: 0 for key in moved}
        for k in range(more_draws):
            for key, v in verdicts(prepare.placebo_labels(world, 1000 * int(seed) + k)).items():
                flags[key] += int(bool(v["passes"]))
        out["constructions"][CONSTRUCTIONS[0]]["chance"] = {key: count / more_draws for key, count in flags.items()}
    return out


def placebo_summary(worlds: list[dict], contract: dict) -> dict:
    """The table of the placebo check from per-world results (see ``placebo_world``).

    Per set of labels and shift: worlds flagged, the binomial standard error of that share, and the spread of
    the gain from world to world against the standard error the test reports for it (root mean square).  A
    ratio above 1 says that the gain varies more than the test allows for.  Per set of labels also the share of
    clean labels minus the reference's probability of "clean" (the level): its mean and sd over the worlds; and
    where the worlds have ``chance`` (the drawn labels), per shift its mean over the worlds and the standard
    error of that mean (sd over the worlds / sqrt(worlds)).
    """
    n = len(worlds)
    out: dict = {"worlds": n, "seeds": [w["seed"] for w in worlds], "alpha": sc.norm_sf(float(contract["placebo"]["z"])),
                 "more_draws": int(worlds[0].get("more_draws", 0)), "constructions": {}}
    for name in worlds[0]["constructions"]:
        level = np.array([w["constructions"][name]["period_clean"] - w["reference"][0] for w in worlds], dtype=float)
        entry: dict = {"level_mean": float(level.mean()), "level_sd": float(level.std(ddof=1)) if n > 1 else None, "shifts": {}}
        for key in worlds[0]["constructions"][name]["shifts"]:
            cells = [w["constructions"][name]["shifts"][key] for w in worlds]
            gain = np.array([c["gain"] for c in cells], dtype=float)
            z = np.array([c["z"] for c in cells], dtype=float)
            flagged = int(sum(c["flagged"] for c in cells))
            share = flagged / n
            reported = math.sqrt(float(np.mean([c["se"] ** 2 for c in cells])))
            spread = float(gain.std(ddof=1)) if n > 1 else None
            entry["shifts"][key] = {"flagged": flagged, "share": share, "binomial_se": math.sqrt(share * (1.0 - share) / n),
                                    "mean_gain": float(gain.mean()), "ahead": float((gain > 0).mean()), "sd_gain": spread, "reported_se": reported,
                                    "ratio": spread / reported if (spread is not None and reported > 0) else None,
                                    "sd_z": float(z.std(ddof=1)) if n > 1 else None, "max_z": float(z.max())}
        if all("chance" in w["constructions"][name] for w in worlds):
            entry["chance"] = {}
            for key in worlds[0]["constructions"][name]["chance"]:
                chance = np.array([w["constructions"][name]["chance"][key] for w in worlds], dtype=float)
                entry["chance"][key] = {"mean": float(chance.mean()), "se": float(chance.std(ddof=1) / math.sqrt(n)) if n > 1 else None}
        out["constructions"][name] = entry
    return out


# ------------------------------------------------------------------------------ running


def one_world(job: str, seed, contract: dict, sections: tuple[str, ...]) -> dict:
    if job == "copies":
        return copies_world(int(seed), contract, sections)
    if job == "clips":
        return clips_world(None if seed == SHIPPED else int(seed), contract)
    if job == "placebo":
        return placebo_world(int(seed), contract)
    raise ValueError(f"unknown job {job!r}")


def run_job(job: str, seeds: list, contract: dict, workers: int = 1, sections: tuple[str, ...] = ()) -> list[dict]:
    """``one_world`` for every seed, in the order of ``seeds``.

    With ``workers`` > 1 the seeds are spread over that many processes: each is this script started
    again with ``--job`` and a file to write its worlds' results to.
    """
    if workers <= 1 or len(seeds) <= 1:
        return [one_world(job, seed, contract, sections) for seed in seeds]
    workers = min(int(workers), len(seeds))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.update({name: "1" for name in evaluator.THREAD_LIMITS})
    with tempfile.TemporaryDirectory(prefix="trade-check-more-studies-") as folder:
        started = []
        for k in range(workers):
            target = Path(folder) / f"worlds-{k}.json"
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--job", job, "--seeds", ",".join(str(s) for s in seeds[k::workers]),
                       "--json", str(target)] + [arg for section in sections for arg in ("--section", section)]
            started.append((subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL), target))
        if any([process.wait() for process, _ in started]):
            raise RuntimeError("a study process failed")
        by_seed = {}
        for _, target in started:
            with open(target, "r", encoding="utf-8") as fh:
                by_seed.update({str(w["seed"]): w for w in json.load(fh)})
    return [by_seed[str(seed)] for seed in seeds]


def build_report(sections: tuple[str, ...] = SECTIONS, worlds: int | None = None, workers: int = 1, show=None) -> dict:
    """The summaries of the chosen sections.  ``worlds`` replaces each section's number of fresh worlds (the
    defaults reproduce the documents); ``show`` is called with the text of each section as soon as it is ready."""
    contract = prove.load_contract(prove.PROBLEM / "contract.json")
    report: dict = {"sections": [s for s in SECTIONS if s in sections]}

    def done(name: str, summary: dict) -> None:
        report[name] = summary
        if show:
            show(render({"sections": [name], name: summary}))

    copies = tuple(s for s in ("overtrust", "tailored") if s in sections)
    if copies:
        results = run_job("copies", [COPIES_SEED + i for i in range(COPIES_WORLDS if worlds is None else worlds)], contract, workers, copies)
        if "overtrust" in copies:
            done("overtrust", overtrust_summary(results))
        if "tailored" in copies:
            done("tailored", tailored_summary(results, contract))
    if "clips" in sections:
        seeds = [SHIPPED] + [CLIPS_SEED + i for i in range(CLIPS_WORLDS if worlds is None else worlds)]
        done("clips", clips_summary(run_job("clips", seeds, contract, workers)))
    if "placebo" in sections:
        seeds = [PLACEBO_SEED + i for i in range(PLACEBO_WORLDS if worlds is None else worlds)]
        done("placebo", placebo_summary(run_job("placebo", seeds, contract, workers), contract))
    return report


# ------------------------------------------------------------------------------- report


def _f(x, digits: int = 3, sign: bool = False) -> str:
    return "-" if x is None else (f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}")


def _worlds(seeds: list) -> str:
    """"120 fresh worlds, seeds 8500 to 8619" (the seeds of a section are consecutive)."""
    return f"{len(seeds)} fresh worlds, seed" + (f" {seeds[0]}" if len(seeds) == 1 else f"s {seeds[0]} to {seeds[-1]}")


def _overtrust_lines(s: dict) -> list[str]:
    floors = [f"{floor:g}" for floor in FLOORS[1:]]
    lines = [f"## overtrust: copies that trust one client more than the evidence warrants ({_worlds(s['seeds'])}; {s['slices']} confirmation slices)", "",
             f"A copy multiplies the five error probabilities by {TRUST_FACTOR:g} for the client tickets of one counterparty to which the incumbent gives "
             f"at least {TRUST_FROM:g} for \"clean\"; one copy per client and slice with at least {TRUST_MIN_TICKETS} such tickets. "
             "\"The test alone\" is the contract's paired test with a minimum gain of 0.", "",
             "| incumbent | pairs | true gain of the copy | slices on which no ticket of the group is wrong | released by the test alone | of those slices "
             "| of the others | released with require_wilcoxon | " + " | ".join(f"released with a minimum gain of {f}" for f in floors) + " |",
             "|---|" + "---|" * (7 + len(floors))]
    for name, r in s["incumbents"].items():
        lines.append(f"| {name} | {r['pairs']} | {_f(r['true_gain'], 6, True)} | {_f(r['none_wrong'])} | {_f(r['released'])} | {_f(r['released_none_wrong'])} | "
                     f"{_f(r['released_some_wrong'])} | {_f(r['released_wilcoxon'])} | "
                     + " | ".join(f"{r['released_by_floor'][f]} of {r['pairs']}" for f in floors) + " |")
    lines += ["", "| incumbent | tickets in the group (median) | wrong tickets in the group (mean) | the incumbent expects | standard error of the true gain "
                  "| slices on which the copy is ahead | median gain where no ticket of the group is wrong | median gain where the copy is ahead |",
              "|---|---|---|---|---|---|---|---|"]
    for name, r in s["incumbents"].items():
        lines.append(f"| {name} | {_f(r['tickets_median'], 1)} | {_f(r['wrong_mean'], 2)} | {_f(r['expected_wrong_mean'], 2)} | {_f(r['true_gain_se'], 6)} | "
                     f"{_f(r['ahead'])} | {_f(r['gain_when_none_wrong'], 6, True)} | {_f(r['gain_when_ahead'], 6, True)} |")
    return lines


def _tailored_lines(s: dict) -> list[str]:
    floors = [f"{floor:g}" for floor in FLOORS]
    lines = [f"## tailored: copies built to clear a minimum gain ({_worlds(s['seeds'])}; {s['slices']} confirmation slices; incumbent: the reference checker)", "",
             "A copy answers \"clean\" with certainty for the K tickets of a slice whose probability of being wrong is nearest to q.", "",
             "| q | K | mean probability of being wrong of the K tickets | slices on which none of them is wrong | true gain "
             "| median gain on such a slice | " + " | ".join(f"released at a minimum gain of {f}" for f in floors) + " |",
             "|---|" + "---|" * (5 + len(floors))]
    for r in s["designs"]:
        lines.append(f"| {r['q']:g} | {r['k']} | {_f(r['doubt'])} | {_f(r['none_wrong'])} | {_f(r['true_gain'], 6, True)} | {_f(r['gain_when_none_wrong'], 6, True)} | "
                     + " | ".join(_f(x) for x in r["released"]) + " |")
    lines += ["", f"Copies that are worse on average (true gain below 0): {s['worse_on_average']} of {len(s['designs'])}.", "",
              "| minimum gain | " + " | ".join(floors) + " |", "|---|" + "---|" * len(floors),
              "| share of slices on which the most successful copy is released | " + " | ".join(_f(w["rate"]) for w in s["worst"]) + " |",
              "| that copy (q, K) | " + " | ".join("none" if w["q"] is None else f"{w['q']:g}, {w['k']}" for w in s["worst"]) + " |",
              f"| binomial standard error of that share on {s['slices']} slices | " + " | ".join(_f(w["binomial_se"]) for w in s["worst"]) + " |",
              "", "A copy that changes few tickets differs from the incumbent on few days. The contract's test without a minimum gain, for a challenger "
                  "that is ahead by the same amount on k evenly spaced days of 80 and level on all others (fewer than 25 days differ, so the kit takes "
                  "the exact signed-rank p-value when it is the larger one; with k differences of one sign it cannot be below 0.5^k):", "",
              "| days on which the challenger is ahead | " + " | ".join(str(v["days"]) for v in s["one_sign"]) + " |", "|---|" + "---|" * len(s["one_sign"]),
              "| one-sided p | " + " | ".join(f"{v['p']:.5g}" for v in s["one_sign"]) + " |",
              "| released | " + " | ".join("yes" if v["released"] else "no" for v in s["one_sign"]) + " |"]
    return lines


def _clips_lines(s: dict) -> list[str]:
    lines = ["## clips: the evidence of split orders"]
    shipped = s.get("shipped")
    if shipped:
        c = shipped["siblings"]
        wrong = c["tickets"] - c["by_class"][CLASSES[0]]
        lines += ["", f"Shipped world: {c['tickets']} tickets have a sibling on their day that agrees with them in everything but one of side, quantity and "
                      f"premium; {c['clips']} of them are clips of a split order. {c['by_class'][CLASSES[0]]} are clean and {wrong} wrong ("
                      + ", ".join(f"{c['by_class'][name]} {name}" for name in CLASSES[1:]) + f"). Side errors: {c['side_errors']}; on client tickets of two-way "
                      f"counterparties or on the desks' own positions: {c['side_unseen']}; of those, with a sibling that differs in the side only: "
                      f"{c['side_unseen_with_sibling']}."]
        for pair, cells in shipped["pairs"].items():
            g = s["shipped_gain"][pair]
            lines += ["", f"Shipped held-out splits, {pair}:", "",
                      "| split | without the clips | with them | gain | SE | days on which the two differ | p | passes the contract's test "
                      "| passes it without the minimum gain |", "|---|---|---|---|---|---|---|---|---|"]
            for cell in cells:
                lines.append(f"| {cell['split']} | {cell['base']:.4f} | {cell['plus']:.4f} | {cell['gain']:+.4f} | {cell['se']:.4f} | {cell['days_that_differ']} | "
                             f"{cell['p']:.2g} | {'yes' if cell['passes'] else 'no'} | {'yes' if cell['passes_without_floor'] else 'no'} |")
            lines += ["", f"Mean gain over the {g['splits']} splits: {g['mean']:+.4f} (smallest {g['min']:+.4f}, largest {g['max']:+.4f}); ahead on {g['ahead']} of {g['splits']}."]
    if s["fresh"]:
        lines += ["", f"Held-out slices of {_worlds(s['seeds'])}:", "",
                  "| pair | slices | mean gain | sd of a slice's gain | slices with a gain above 0 | days on which the two differ (median) "
                  "| reported SE (root mean square) | gain the test asks for at that SE | released by the contract's test | released without the minimum gain |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for pair, r in s["fresh"].items():
            lines.append(f"| {pair} | {r['slices']} | {r['mean_gain']:+.4f} | {_f(r['sd_gain'], 4)} | {r['ahead']} of {r['slices']} | {_f(r['days_that_differ'], 0)} | "
                         f"{r['reported_se']:.4f} | {r['gain_asked']:.4f} ({r['critical_value']:.3f} SE) | {r['released']} of {r['slices']} | "
                         f"{r['released_without_floor']} of {r['slices']} |")
    return lines


def _placebo_lines(s: dict) -> list[str]:
    lines = [f"## placebo: the reference with its level moved ({_worlds(s['seeds'])}; two sets of placebo labels each; flagged at gain > 0 and "
             f"p <= {s['alpha']:.3f})", "",
             "A candidate answers every ticket with the placebo reference, its probability of \"clean\" moved by the amount shown and the five error "
             "probabilities rescaled so that the six sum to 1. Labels \"drawn\": each ticket's label drawn from the reference's answer, as prepare.py "
             "makes the placebo split; \"permuted\": the period's real labels permuted among its tickets, as it was made before.", "",
             "| labels | moved by | worlds flagged | share | binomial standard error | worlds in which the candidate is ahead | mean gain "
             "| sd of the gain from world to world | reported SE (root mean square) | ratio | sd of z | largest z |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in s["constructions"].items():
        for key, r in c["shifts"].items():
            lines.append(f"| {name} | {key} | {r['flagged']} of {s['worlds']} | {_f(r['share'])} | {_f(r['binomial_se'])} | {_f(r['ahead'])} | "
                         f"{_f(r['mean_gain'], 6, True)} | {_f(r['sd_gain'], 6)} | {_f(r['reported_se'], 6)} | {_f(r['ratio'], 2)} | {_f(r['sd_z'], 2)} | "
                         f"{r['max_z']:+.1f} |")
    lines += ["", "Share of clean labels in the placebo period minus the reference's probability of \"clean\", mean and sd from world to world: "
                  + "; ".join(f"{name} {_f(c['level_mean'], 4, True)}, {_f(c['level_sd'], 4)}" for name, c in s["constructions"].items()) + "."]
    for name, c in s["constructions"].items():
        if c.get("chance"):
            lines += ["", f"Chance of a flag with {name} labels, from {s['more_draws']} more draws of them in each world (mean over the worlds, and its "
                          "standard error): " + "; ".join(f"{key} {r['mean']:.4f} ({_f(r['se'], 4)})" for key, r in c["chance"].items()) + "."]
    return lines


def render(report: dict) -> str:
    """The report as Markdown (what README.md and ANSWER_KEY.md quote)."""
    writers = {"overtrust": _overtrust_lines, "tailored": _tailored_lines, "clips": _clips_lines, "placebo": _placebo_lines}
    lines: list[str] = []
    for name in report["sections"]:
        lines += writers[name](report[name]) + [""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Studies behind numbers of README.md and ANSWER_KEY.md that tools/prove.py does not print.")
    ap.add_argument("--section", action="append", choices=SECTIONS, help="a section to run (default: all); may be given more than once")
    ap.add_argument("--worlds", type=int, default=None, help="fresh worlds per section, instead of the numbers the documents quote")
    ap.add_argument("--workers", type=int, default=1, help="processes to spread the worlds over")
    ap.add_argument("--json", default=None, help="also write the report to this file")
    ap.add_argument("--job", default=None, help="internal: run this job for --seeds only and write the results to --json")
    ap.add_argument("--seeds", default=None, help="internal: comma-separated seeds of --job")
    args = ap.parse_args(argv)
    if args.worlds is not None and args.worlds < 1:
        ap.error("--worlds must be at least 1")
    sections = tuple(args.section or SECTIONS)
    if args.job:
        contract = prove.load_contract(prove.PROBLEM / "contract.json")
        results = [one_world(args.job, seed, contract, sections) for seed in args.seeds.split(",")]
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh)
        return 0

    def show(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    report = build_report(sections, args.worlds, args.workers, show)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
