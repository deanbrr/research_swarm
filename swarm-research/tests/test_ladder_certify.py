"""Tests for the equal-budget ladder, the certificate, the report and the statistics calculator.

These build on the fixture problem of conftest.py (y = 2x + e; candidates predict beta * x).
Expected values come from brute-force enumeration or from the construction of the fixture, never
from the code under test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from swarmlab import ladder as L  # noqa: E402
from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.certify import certify  # noqa: E402
from swarmlab.gate import run_gate_auto  # noqa: E402
from swarmlab.ledger import Ledger  # noqa: E402
from swarmlab.paths import RunPaths  # noqa: E402
from swarmlab.report import build_report  # noqa: E402
from swarmlab.run import read_token  # noqa: E402
from swarmlab.util import SwarmError  # noqa: E402
from swarmlab.verify import verify_round  # noqa: E402


# --------------------------------------------------------------------- ladder mathematics


@pytest.mark.parametrize("K,n", [(5, 1), (5, 2), (7, 3), (8, 8), (6, 4)])
def test_best_of_n_weights_match_enumeration(K, n):
    vals = np.array([3.0, 9.0, 1.0, 7.0, 5.0, 8.0, 2.0, 6.0][:K])
    w = L.best_of_n_weights(K, n)
    assert math.isclose(w.sum(), 1.0, abs_tol=1e-12)
    brute = np.mean([max(vals[list(c)]) for c in itertools.combinations(range(K), n)])
    assert math.isclose(float(w @ np.sort(vals)[::-1]), float(brute), rel_tol=1e-12)


def test_reference_curves_match_enumeration():
    vals = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 8.0, 2.0])
    sel = np.array([0.5, 0.2, 0.9, 0.1, 0.3, 0.8, 0.7])  # a noisy proxy that ranks the agents differently
    ref = L.references(vals, sel)
    K = len(vals)
    for n in range(1, K + 1):
        subsets = list(itertools.combinations(range(K), n))
        oracle = np.mean([max(vals[list(c)]) for c in subsets])
        selected = np.mean([vals[max(c, key=lambda k: sel[k])] for c in subsets])
        assert math.isclose(ref["oracle"][n - 1], oracle, rel_tol=1e-12)
        assert math.isclose(ref["selected"][n - 1], selected, rel_tol=1e-12)
        assert math.isclose(ref["single"][n - 1], vals.mean(), rel_tol=1e-12)
    # more agents can only help an oracle, and an oracle is never worse than a selector
    assert all(a <= b + 1e-12 for a, b in zip(ref["oracle"], ref["oracle"][1:]))
    assert all(s <= o + 1e-12 for s, o in zip(ref["selected"], ref["oracle"]))


def test_grade_levels_on_constructed_data():
    rng = np.random.default_rng(3)
    T, K = 300, 6
    skill = np.array([0.00, 0.02, 0.05, -0.03, 0.01, 0.04])
    pool = skill[:, None] + rng.normal(0, 1.0, size=(K, T))
    metric = lambda x: float(np.mean(x))  # noqa: E731
    strong = 0.6 + rng.normal(0, 1.0, size=T)
    g = L.grade(strong, pool, skill, metric, n_budget=K, B=400, seed=1)
    assert g["level"] == 3 and all(r["confirmed"] for r in g["rungs"])
    weak = pool[3].copy()  # the worst agent itself
    g0 = L.grade(weak, pool, skill, metric, n_budget=K, B=400, seed=1)
    assert g0["level"] == 0
    # a budget above the pool size is graded at the pool size and flagged
    g_cap = L.grade(strong, pool, skill, metric, n_budget=20, B=200, seed=1)
    assert g_cap["capped_at_pool_size"] and g_cap["graded_at_n"] == K


@pytest.mark.slow
def test_grade_does_not_reward_an_ordinary_agent():
    """A 'champion' drawn from the same population as the pool should rarely climb the ladder."""
    rng = np.random.default_rng(11)
    T, K, reps = 200, 6, 150
    climbed = 0
    for r in range(reps):
        skill = rng.normal(0.0, 0.02, size=K + 1)
        X = skill[:, None] + rng.normal(0, 1.0, size=(K + 1, T))
        sel = skill[1:] + rng.normal(0, 0.06, size=K)
        climbed += L.grade(X[0], X[1:], sel, lambda x: float(x.mean()), n_budget=K, B=200, seed=r)["level"] >= 1
    assert climbed / reps <= 0.10  # nominal 0.025 per rung; generous allowance for 150 runs


def test_grade_exact_counts_matching_subsets():
    pool = [100, 101, 99, 104, 98, 97, 103, 102]
    g = L.grade_exact(105.0, pool, 4)
    assert g["level"] == 3 and g["probability_best_of_n_matches"] == 0.0
    # champion equal to the pool's best: any 4-subset containing that agent matches it
    g2 = L.grade_exact(104.0, pool, 4)
    expected = sum(1 for c in itertools.combinations(pool, 4) if max(c) >= 104) / math.comb(8, 4)
    assert math.isclose(g2["probability_best_of_n_matches"], expected, rel_tol=1e-12)
    assert g2["level"] < 3
    assert L.grade_exact(90.0, pool, 4)["level"] == 0


# ------------------------------------------------- how far apart the agents of a pool ended


def _series(x):
    """A per-unit series as the host stores it."""
    return {"unit_ids": [str(i) for i in range(len(x))], "unit_scores": [float(v) for v in x]}


def _mean_contract(se="iid", **gate):
    """The parts of a contract that the paired test reads, for a score that is a mean over units."""
    return {"objective": {"aggregate": "mean"}, "gate": dict({"aggregate": "mean", "se": se, "z": 1.645}, **gate)}


def _spread(rows, se="iid", **gate):
    return L.pool_spread(_mean_contract(se, **gate), [_series(x) for x in rows])


def test_pool_spread_separates_agents_that_differ_from_agents_that_do_not():
    rng = np.random.default_rng(5)
    T, K = 300, 6
    same = rng.normal(0, 1.0, size=(K, T))                               # six agents of equal skill
    s0 = _spread(same)
    means = same.mean(axis=1)
    assert s0["measured"] and s0["agents"] == K and s0["units"] == T and s0["distinct_candidates"] == K and s0["pairs"] == 15
    assert math.isclose(s0["sd"], float(np.std(means, ddof=1)), rel_tol=1e-12)
    assert math.isclose(s0["range"], float(means.max() - means.min()), rel_tol=1e-12)
    assert s0["pairs_told_apart"] == 0 and s0["smallest_p"] > L.SPREAD_P and not s0["agents_differ"]
    assert s0["verdict"] == ("level" if s0["smallest_p"] > L.LEVEL_P else "unclear")
    # with 15 pairs, a pair is told apart at a two-sided 0.05 / 15
    assert math.isclose(s0["z_needed"], sc.norm_ppf(1.0 - 0.05 / 30.0), rel_tol=1e-12) and 2.9 < s0["z_needed"] < 3.0
    # the widest gap is the best agent against the worst, with the paired standard error of that difference
    d = same[int(np.argmax(means))] - same[int(np.argmin(means))]
    assert math.isclose(s0["widest_gap"]["gain"], float(d.mean()), rel_tol=1e-9)
    assert math.isclose(s0["widest_gap"]["se"], float(d.std(ddof=1) / math.sqrt(T)), rel_tol=1e-9)
    better = same + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5])[:, None]    # one agent clearly better
    s1 = _spread(better)
    assert s1["verdict"] == "apart" and s1["agents_differ"] and s1["pairs_told_apart"] == 5 and s1["smallest_p"] < 1e-4
    # what the agents share cancels: a shock common to all of them changes no paired comparison
    s2 = _spread(same + 5.0 * rng.normal(size=T)[None, :])
    assert s2["pairs_told_apart"] == 0 and math.isclose(s2["smallest_p"], s0["smallest_p"], rel_tol=1e-6)
    assert math.isclose(s2["sd"], s0["sd"], rel_tol=1e-9)
    # nor does the unit the score is written in: the same pool a hundred thousand million times smaller or larger
    for factor in (1e-10, 1e10):
        scaled = _spread(better * factor)
        assert scaled["verdict"] == "apart" and scaled["distinct_candidates"] == K and scaled["pairs_told_apart"] == 5


def test_pool_spread_uses_the_pairing_between_agents():
    """Two agents that move together unit by unit and differ by a steady amount are told apart; unpaired they would not be."""
    rng = np.random.default_rng(8)
    T = 200
    common = rng.normal(0, 1.0, size=T)
    pool = np.vstack([common + rng.normal(0, 0.05, size=T), common + 0.03 + rng.normal(0, 0.05, size=T)])
    s = _spread(pool)
    assert s["pairs"] == 1 and s["verdict"] == "apart" and s["smallest_p"] < 0.01 and s["widest_gap"]["se"] < 0.01
    # the gap of 0.03 is under half of one agent's own standard error, which is all an unpaired comparison could use
    assert 0.03 < 0.5 * float(np.std(pool[0], ddof=1)) / math.sqrt(T)


def test_pool_spread_is_two_sided_and_corrects_for_the_number_of_pairs():
    rng = np.random.default_rng(21)
    T = 400
    base = rng.normal(0, 1.0, size=T)

    def noise():   # unit-by-unit noise with mean exactly 0 and standard deviation exactly 1
        e = rng.normal(0, 1.0, size=T)
        return (e - e.mean()) / e.std(ddof=1)

    # 1.8 paired standard errors: the release gate would pass it (one-sided 0.036), but nobody said beforehand which
    # of the two would be ahead, so the comparison is two-sided (0.073) and the pair is not told apart
    close = _spread([base, base + 0.09 + noise()])
    assert math.isclose(close["widest_gap"]["gain"] / close["widest_gap"]["se"], 1.8, rel_tol=1e-9)
    assert close["verdict"] == "unclear" and 0.070 < close["smallest_p"] < 0.076
    # 2.6 standard errors is apart for one pair (two-sided 0.0097) ...
    ahead = base + 0.13 + noise()
    two = _spread([base, ahead])
    assert two["verdict"] == "apart" and 0.0090 < two["smallest_p"] < 0.0105
    # ... but not among the six pairs of four candidates (0.0097 x 6 = 0.058), nor among 28
    four = _spread([base, ahead, base + noise(), base + noise()])
    assert four["pairs"] == 6 and four["verdict"] == "unclear" and 0.054 < four["smallest_p"] < 0.063
    eight = _spread([base, ahead] + [base + noise() for _ in range(6)])
    assert eight["pairs"] == 28 and eight["pairs_told_apart"] == 0 and eight["verdict"] == "unclear"
    assert 0.25 < eight["smallest_p"] < 0.30 and 3.1 < eight["z_needed"] < 3.2
    # eight agents with exactly the same mean: no pair stands out at all
    flat = _spread([base + noise() for _ in range(8)])
    assert flat["pairs"] == 28 and flat["verdict"] == "level" and flat["smallest_p"] > L.LEVEL_P


def test_pool_spread_respects_the_minimum_effect_and_the_direction_of_the_gate():
    rng = np.random.default_rng(22)
    T = 400
    base = rng.normal(0, 1.0, size=T)
    e = rng.normal(0, 1.0, size=T)
    ahead = base + 0.13 + (e - e.mean()) / e.std(ddof=1)
    # a gap the contract would not release, because it asks for more, is a real difference that counts for nothing here
    floor = L.pool_spread(_mean_contract(min_effect=1.0), [_series(base), _series(ahead)])
    assert floor["pairs_told_apart"] == 0 and floor["pairs_apart_by_less_than_min_effect"] == 1 and floor["verdict"] == "level"
    assert "gate.min_effect = 1" in floor["test"]
    # the pair is tested in the direction the gate's own statistic gives it, whatever order the agents come in
    assert L.pool_spread(_mean_contract(), [_series(ahead), _series(base)])["verdict"] == "apart"
    contract = {"objective": {"aggregate": "median"}, "gate": {"aggregate": "mean", "se": "iid", "z": 1.645}}
    skewed = np.where(np.arange(T) % 10 == 0, 30.0, -1.0) + rng.normal(0, 0.1, size=T)   # the higher mean, the lower median
    plain = rng.normal(0, 0.1, size=T)
    assert float(np.median(plain)) > float(np.median(skewed)) and skewed.mean() > plain.mean()
    crossed = L.pool_spread(contract, [_series(skewed), _series(plain)])
    assert crossed["verdict"] == "apart" and crossed["widest_gap"]["gain"] > 0
    # where the contract releases only when the signed ranks agree, a gap carried by one unit in ten is not told apart either
    ranked = L.pool_spread(_mean_contract(require_wilcoxon=True), [_series(skewed), _series(plain)])
    assert ranked["pairs_told_apart"] == 0 and ranked["verdict"] != "apart" and "signed ranks agree" in ranked["test"]
    assert L.pool_spread(_mean_contract(require_wilcoxon=True), [_series(ahead), _series(base)])["verdict"] == "apart"


def test_pool_spread_edge_cases():
    one = np.random.default_rng(2).normal(size=120)
    alike = _spread([one, one, one])                                     # three copies of one candidate
    assert alike["measured"] and alike["sd"] == 0.0 and alike["distinct_candidates"] == 1 and alike["pairs"] == 0
    assert alike["verdict"] == "level" and not alike["agents_differ"] and alike["z_needed"] is None
    # agents that put forward the same candidate count once: two copies and one that is clearly different make one pair
    mixed = _spread([one, one, one + 1.0])
    assert mixed["agents"] == 3 and mixed["distinct_candidates"] == 2 and mixed["pairs"] == 1 and mixed["verdict"] == "apart"
    # two writings of one model differ by rounding and are still one candidate; a real difference, however small, is not
    assert _spread([one, one + 1e-13, one * (1 + 1e-14)])["distinct_candidates"] == 1
    assert _spread([one, one + 1e-6])["distinct_candidates"] == 2
    # one wild unit in one agent does not blur the others into each other
    wild = one.copy()
    wild[0] = -1e10
    assert _spread([one, one + 0.5, one + 1.0, wild])["distinct_candidates"] == 4
    assert L.pool_spread(_mean_contract(), [_series(one)])["measured"] is False
    assert _spread([one[:5], one[:5] + 1.0])["measured"] is False
    broken = _series(one)
    broken["unit_scores"][3] = float("nan")
    assert L.pool_spread(_mean_contract(), [_series(one), broken])["measured"] is False
    # a paired test that cannot be run says so and stops nothing: a clustered gate, and series without cluster labels
    unlabelled = _spread([one, one + 1.0], se="cluster")
    assert unlabelled["measured"] is False and "unit_clusters" in unlabelled["why"]
    assert "told apart" not in L._reading(_graded(0, unlabelled))
    # whatever comes back can be written as strict JSON
    for result in (alike, mixed, unlabelled, _spread([one, one + 1e-6])):
        json.dumps(result, allow_nan=False)


def test_pool_spread_does_not_call_agents_level_when_the_test_declined():
    """A slice too short for its persistence: the bootstrap test runs nothing, and that is not a finding of 'level'."""
    T = 60
    rng = np.random.default_rng(4)
    base = rng.normal(0, 1.0, size=T)
    drift = np.linspace(-3.0, 3.0, T)                                    # a difference that is one slow swing
    declined = _spread([base, base + 5.0 + drift], se="bootstrap", bootstrap_B=200)
    assert declined["measured"] is False and "declined every pair" in declined["why"]
    # one pair that can be tested and is not told apart, one that cannot be tested: unclear, never level
    third = base + (lambda e: (e - e.mean()) / e.std(ddof=1))(rng.normal(size=T))
    part = _spread([base + 5.0 + drift, base, third], se="bootstrap", bootstrap_B=200)
    assert part["measured"] and part["pairs_untested"] >= 1 and part["verdict"] in ("unclear", "apart")
    if part["verdict"] == "unclear":
        assert "could not be tested" in L._spread_words(part)


def test_pool_spread_under_a_resampling_test_is_not_stopped_by_the_floor_of_its_p_value():
    """A resampled p-value cannot go below 1 / (B + 1); times 28 pairs, that floor alone would keep every pair from being told apart."""
    rng = np.random.default_rng(6)
    T = 250
    rows = [rng.normal(0, 1.0, size=T) + k for k in range(8)]            # eight agents, each a whole unit apart
    s = _spread(rows, se="bootstrap", bootstrap_B=300)
    assert 2.0 * 28 / 301 > L.SPREAD_P                                   # what the floor would have been
    assert s["verdict"] == "apart" and s["pairs_told_apart"] == 28


@pytest.mark.slow
def test_pool_spread_rarely_calls_equally_good_agents_different():
    """Unequal noise per agent, a shock they share and dependence between units, under the default release test."""
    rng = np.random.default_rng(17)
    T, K, reps, rho = 200, 6, 150, 0.3
    size = np.linspace(0.6, 1.6, K)
    verdicts = []
    for _ in range(reps):
        e, c = rng.normal(size=(K, T)), rng.normal(size=T)
        for t in range(1, T):
            e[:, t] = rho * e[:, t - 1] + math.sqrt(1 - rho ** 2) * e[:, t]
            c[t] = rho * c[t - 1] + math.sqrt(1 - rho ** 2) * c[t]
        verdicts.append(_spread(c[None, :] + size[:, None] * e, se="ewc")["verdict"])
    # each pair is tested at 0.05 divided by the 15 pairs, so the whole is at most about 0.05; measured 6 of 150
    assert verdicts.count("apart") / reps <= 0.06
    # and equally good agents are called level more often than not, whatever the size of the pool
    assert verdicts.count("level") / reps >= 0.5


def test_spread_exact():
    s = L.spread_exact([100, 101, 99, 104, 98, 97, 103, 104])
    assert s["measured"] and s["verdict"] == "apart" and s["agents_differ"] and s["distinct_scores"] == 7 and s["agents_at_best"] == 2
    assert s["best"] == 104.0 and s["worst"] == 97.0 and s["range"] == 7.0
    flat = L.spread_exact([12.5, 12.5, 12.5 + 1e-12])
    assert flat["measured"] and flat["verdict"] == "level" and not flat["agents_differ"]
    assert flat["distinct_scores"] == 1 and flat["agents_at_best"] == 3
    assert L.spread_exact([3.0])["measured"] is False and L.spread_exact([3.0, float("nan")])["measured"] is False
    # two scores differ when the exact gate would release one over the other: by more than gate.exact_tolerance
    assert L.spread_exact([100.0, 100.0000005], 1e-6)["verdict"] == "level"
    assert L.spread_exact([100.0, 100.0000005])["verdict"] == "apart"
    assert L.spread_exact([1e6, 1e6 + 5e-4])["distinct_scores"] == 2
    chain = L.spread_exact([0.0, 0.9e-9, 1.8e-9, 2.7e-9])               # neighbours within the tolerance, the ends not
    assert chain["distinct_scores"] == 2 and chain["agents_at_best"] == 2 and chain["verdict"] == "apart"
    json.dumps(L.spread_exact([1e300, -1e300]), allow_nan=False)


def _graded(level, spread, **extra):
    """A ladder result reduced to what the reading uses."""
    return dict({"level": level, "graded_at_n": 6.0, "independent_agents": 6, "independent_agents_without_a_finalist": 0,
                 "spread": spread, "budget": {"basis": "measured cost"}}, **extra)


_APART = {"measured": True, "agents": 6, "distinct_candidates": 6, "pairs": 15, "pairs_told_apart": 4, "pairs_untested": 0,
          "pairs_apart_by_less_than_min_effect": 0, "smallest_p": 1e-6, "z_needed": 2.935, "verdict": "apart",
          "agents_differ": True, "widest_gap": {"gain": 0.12, "se": 0.02, "p": 1e-6}}
_UNCLEAR = {"measured": True, "agents": 8, "distinct_candidates": 7, "pairs": 21, "pairs_told_apart": 0, "pairs_untested": 0,
            "pairs_apart_by_less_than_min_effect": 0, "smallest_p": 0.425, "z_needed": 3.038, "verdict": "unclear",
            "agents_differ": False, "widest_gap": {"gain": 0.0128, "se": 0.0055, "p": 0.425}}
_LEVEL = {"measured": True, "agents": 6, "distinct_candidates": 6, "pairs": 15, "pairs_told_apart": 0, "pairs_untested": 0,
          "pairs_apart_by_less_than_min_effect": 0, "smallest_p": 1.0, "z_needed": 2.935, "verdict": "level",
          "agents_differ": False, "widest_gap": {"gain": 0.02, "se": 0.015, "p": 1.0}}


def test_the_reading_says_whether_there_was_anything_to_gain():
    lost = L._reading(_graded(0, _APART))
    assert ("The independent agents differed from each other by more than noise (the contract's paired test tells apart 4 of "
            "the 15 pairs of agents; the best and the worst are 0.12 apart, with a standard error of 0.02), so there was "
            "something to gain on this problem and the swarm did not gain it.") in lost
    open_ = L._reading(_graded(0, _UNCLEAR))
    assert ("The independent agents were neither clearly apart nor clearly level (the contract's paired test tells apart none "
            "of the 21 pairs among their 7 distinct candidates once the number of pairs is allowed for, though the most "
            "distinct pair stands out more than the most distinct pair of equally good agents usually does; the best and the "
            "worst are 0.0128 apart, with a standard error of 0.0055; two agents have to be about 3.0 standard errors apart "
            "to be told apart here). This split cannot say whether there was anything to gain here, so read this level as "
            "weak evidence about swarms.") in open_
    assert "nothing to work with" not in open_ and "did not gain it" not in open_
    flat = L._reading(_graded(0, _LEVEL))
    assert ("The independent agents could not be told apart from each other either (the contract's paired test tells apart "
            "none of the 15 pairs of agents once the number of pairs is allowed for; the best and the worst are 0.02 apart, "
            "with a standard error of 0.015; two agents have to be about 2.9 standard errors apart to be told apart here). "
            "Selection among attempts that are level has nothing to work with, so read this level as weak evidence about "
            "swarms.") in flat
    assert "did not gain it" not in flat and "stands out more" not in flat
    # no reading forecasts what a larger run would show or says why the agents ended where they did
    for text in (lost, open_, flat):
        assert "unlikely" not in text and "within easy reach" not in text and "end in the same place" not in text
    # a swarm that climbed is told neither that its result means little nor that it failed to gain something
    for spread in (_APART, _UNCLEAR, _LEVEL):
        won = L._reading(_graded(3, spread))
        assert "weak evidence" not in won and "cannot say" not in won and "did not gain it" not in won
        assert "needs no exchange" in won        # level 3 does not show that exchange produced the gain
    assert "could not be told apart from each other (the contract's" in L._reading(_graded(3, _LEVEL))
    assert "rather than from anything the seats did together" in L._reading(_graded(2, _APART))
    assert "from exchange" not in L._reading(_graded(2, _APART))


def test_the_reading_keeps_to_what_was_tested():
    # one pair: nothing is allowed for except that nobody named the better agent beforehand
    pair = dict(_UNCLEAR, agents=2, distinct_candidates=2, pairs=1, smallest_p=0.073, z_needed=1.96)
    assert "tells apart none of the one pair of agents at the two-sided level" in L._spread_words(pair)
    assert "number of pairs" not in L._spread_words(pair)
    # agents that differ by less than the contract releases are not said to be indistinguishable
    small = dict(_LEVEL, pairs_apart_by_less_than_min_effect=2)
    assert "2 differ by more than noise, but by less than gate.min_effect, the smallest gain the contract releases" in L._spread_words(small)
    untested = dict(_UNCLEAR, smallest_p=1.0, pairs_untested=3)
    words = L._spread_words(untested)
    assert "3 could not be tested" in words and "stands out more" not in words
    same = dict(_LEVEL, agents=3, distinct_candidates=1, pairs=0, widest_gap=None, z_needed=None)
    assert "could not be told apart from each other either (all 3 put forward the same candidate)" in L._reading(_graded(0, same))
    # what is written where agents can read it carries no score, gap or standard error
    for spread in (_APART, _UNCLEAR, _LEVEL):
        public = L._spread_words(L._without_scores(spread), exact_numbers=False)
        assert "standard error of" not in public and "0.0" not in public and "0.12" not in public
        assert set(L._without_scores(spread)) & {"best", "worst", "sd", "range", "smallest_p", "widest_gap"} == set()
    # exact scores have no noise to speak of
    one_score = {"measured": True, "agents": 4, "distinct_scores": 1, "best": 7.0, "worst": 7.0, "verdict": "level", "agents_differ": False}
    exact = L._reading(_graded(0, one_score))
    assert "all reached the same score (1 distinct score among 4 agents, from 7 to 7)" in exact and "either" not in exact
    several = dict(one_score, distinct_scores=3, worst=5.0, verdict="apart", agents_differ=True)
    assert "reached different scores (3 distinct scores among 4 agents, from 5 to 7)" in L._reading(_graded(1, several))
    # nothing is said about a spread that was not measured, or about a pool in which nobody produced anything usable
    assert "told apart" not in L._reading(_graded(0, {"measured": False, "why": "fewer than 8 scored units"}))
    idle = L._reading(_graded(1, _LEVEL, independent_agents_without_a_finalist=6))
    assert "NOT INFORMATIVE: none of the independent agents produced a finalist, so" in idle and "told apart" not in idle
    unscorable = L._reading(_graded(1, _LEVEL, pool=[{"fell_back_to_baseline": True}] * 6))
    assert "NOT INFORMATIVE: none of the independent agents produced a finalist that could be scored" in unscorable
    assert "told apart" not in unscorable
    partly = L._reading(_graded(0, dict(_LEVEL, agents=4), pool=[{"fell_back_to_baseline": True}] * 2 + [{}] * 4))
    assert "2 of the 6 independent agents produced no finalist that could be scored" in partly
    assert "The 4 independent agents with a finalist of their own could not be told apart" in partly


def _pool_result(spread, compared=8, total=8, idle=0, looked=0):
    return {"independent_agents": total, "independent_agents_without_a_finalist": idle, "agents_compared": compared,
            "split": "confirm_3", "split_is": "a confirmation slice that the kit has shown to no agent of the pool",
            "runs_with_held_out_looks_before": looked, "spread": L._without_scores(spread)}


def test_the_reading_of_a_pool_alone():
    apart = L._pool_reading(_pool_result(dict(_APART, agents=8)))
    assert apart.startswith("On confirm_3, a confirmation slice that the kit has shown to no agent of the pool, the 8 independent "
                            "agents differed from each other by more than noise (the contract's paired test tells apart 4 of ")
    assert "selection among them has something to work with, and a larger run may." in apart
    unclear = L._pool_reading(_pool_result(_UNCLEAR))
    assert "were neither clearly apart nor clearly level" in unclear and "Treat the question as open." in unclear
    assert "A longer slice could; more agents alone would not." in unclear and "nothing to work with" not in unclear
    level = L._pool_reading(_pool_result(dict(_LEVEL, agents=8)))
    assert "Selection among attempts like these has nothing to work with" in level and "Treat the question" not in level
    for text in (apart, unclear, level):
        assert text.endswith("It is not a result, and it says nothing about what a swarm would find.")
        assert "all given one brief" in text and "standard error of" not in text and "unlikely" not in text
    some = L._pool_reading(_pool_result(dict(_LEVEL, agents=5), compared=5, idle=3))
    assert "the 5 of 8 independent agents that brought a finalist could not be told apart" in some
    noted = L._pool_reading(_pool_result(_UNCLEAR, looked=2))
    assert "NOTE: held-out data had been evaluated in 2 of the pool's runs before this check" in noted
    nobody = L._pool_reading(_pool_result({"measured": False, "why": "x"}, compared=0, idle=7))
    assert nobody.startswith("NOT INFORMATIVE: 1 of the 8 independent agents brought a finalist, and it takes two to compare.")
    unscored = L._pool_reading(_pool_result({"measured": False, "why": "x"}, compared=1, idle=2))
    assert unscored.startswith("NOT INFORMATIVE: only 1 of the 6 finalists could be scored on confirm_3")


# ---------------------------------------------------------------------- end-to-end helpers


def _release(lab, candidate="good", round_no=1):
    res = lab.post_result(candidate, split="selection", seat="A.1", round_no=round_no)
    verify_round(lab.paths, lab.token, round_no)
    gate = run_gate_auto(lab.paths, round_no, lab.token)
    return res, gate


def _verdict(lab, target, author, lens, verdict="verified"):
    return lab.post({
        "kind": "verdict", "author": author, "round": 1, "target": target, "verdict": verdict, "lens": lens,
        "subtask": f"Does {target} hold up under the {lens} lens?",
        "result": f"Checked {target} within the {lens} lens; the claim is {verdict} on the stated grounds with the evidence cited.",
        "rationale": f"Review of {target}.", "refs": [target],
    })


# ----------------------------------------------------------------------------- certificate


def test_certify_without_a_release_leaves_the_vault_sealed(lab):
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "no_improvement" and out["vault_opened"] is False
    assert Ledger(lab.paths).vault_opens() == []


def test_certify_supported_then_certified(new_lab, kit):
    lab = new_lab()
    res, gate = _release(lab)
    assert gate["decision"] == "released"
    # the vault opens once, so a champion nobody replicated or reviewed does not get it by default
    with pytest.raises(SwarmError, match="has not been through certification review"):
        certify(lab.paths, lab.token)
    assert Ledger(lab.paths).vault_opens() == []
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "supported", out
    assert out["beats_baseline"] is True and out["paired_z"] > 1.645
    assert any("replication" in r for r in out["reasons"])
    # the vault was opened exactly once and a second certify reuses that look
    again = certify(lab.paths, lab.token)
    assert len(Ledger(lab.paths).vault_opens()) == 1
    assert math.isclose(again["paired_gain"], out["paired_gain"], rel_tol=1e-12)

    lab2 = new_lab()
    res2, _ = _release(lab2)
    _verdict(lab2, res2.msg_id, "skeptic.leakage", "leakage")
    # a replication counts only when the host can recompute it: the replicator's own evaluation of a rebuilt candidate
    rebuilt = lab2.cand("rebuilt", kit.linear_candidate(2.0) + "\n# rebuilt from the method card\n")
    eid = lab2.eval(rebuilt, "train", seat="replicator", stage="replicate")["id"]
    lab2.post({"kind": "verdict", "author": "replicator", "round": 1, "target": res2.msg_id, "verdict": "verified", "lens": "replication",
               "subtask": f"Does a rebuild from the method card reproduce {res2.msg_id}?",
               "result": f"Rebuilt and scored as {eid}; the per-unit dev scores track the champion's.",
               "rationale": f"Rebuild of {res2.msg_id}, scored as {eid}.", "refs": [res2.msg_id, eid], "evidence": {"eval_id": eid}})
    out2 = certify(lab2.paths, lab2.token)
    assert out2["tier"] == "certified", out2
    cert = json.loads((lab2.paths.reports / "certificate.json").read_text(encoding="utf-8"))
    assert cert["unchecked"] and cert["lineage"]["releases"] == 1
    assert cert["search"]["selection_trials"] >= 2


def test_certify_is_supported_at_best_when_the_placebo_control_cannot_run(tmp_path, kit):
    """A placebo control that could not run has not cleared the champion.  It used to be a warning only, and a
    champion whose other checks were all in order was certified."""
    from swarmlab.run import init_run

    problem = kit.make_problem(tmp_path / "problem", placebo=True, overrides={"placebo": {"reference": "placebo_ref.py"}})
    (problem / "placebo_ref.py").write_text("def predict(rows):\n    raise ValueError('the reference cannot score this')\n",
                                            encoding="utf-8")

    class _Lab(kit.Lab):
        def __init__(self):  # the problem above, with its extra file, in place of a fresh one
            self.root, self.options, self.problem = tmp_path, {}, problem
            self.workdir = tmp_path / "work"
            self.workdir.mkdir()
            kit.reset_contract_defaults()
            self.state = init_run(str(problem / "contract.json"), str(tmp_path / "run"), kit_root=str(kit.root))
            self.token = self.state["host_token"]
            self.paths = RunPaths(tmp_path / "run")
            self.baseline_id = self.state["baseline"]["cand_id"]

    lab = _Lab()
    res, gate = _release(lab)
    assert gate["decision"] == "released"
    _verdict(lab, res.msg_id, "skeptic.leakage", "leakage")
    rebuilt = lab.cand("rebuilt", kit.linear_candidate(2.0) + "\n# rebuilt from the method card\n")
    eid = lab.eval(rebuilt, "train", seat="replicator", stage="replicate")["id"]
    lab.post({"kind": "verdict", "author": "replicator", "round": 1, "target": res.msg_id, "verdict": "verified", "lens": "replication",
              "subtask": f"Does a rebuild from the method card reproduce {res.msg_id}?",
              "result": f"Rebuilt and scored as {eid}; the per-unit dev scores track the champion's.",
              "rationale": f"Rebuild of {res.msg_id}, scored as {eid}.", "refs": [res.msg_id, eid], "evidence": {"eval_id": eid}})
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "supported", out
    assert any("placebo control on placebo could not be run" in r for r in out["reasons"])


def test_certify_reports_the_independent_paired_gain(new_lab, kit):
    lab = new_lab()
    _release(lab)
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    expected = kit.paired_iid(lab.units("vault", 2.0), lab.units("vault", 0.0))
    assert math.isclose(out["paired_gain"], expected["delta"], rel_tol=1e-9)
    assert math.isclose(out["paired_se"], expected["se"], rel_tol=1e-9)


def test_certify_refutes_a_tampered_champion(new_lab):
    lab = new_lab()
    res, _ = _release(lab)
    snapshot = next((lab.paths.candidates / res.cand_id).iterdir())
    snapshot.write_text(snapshot.read_text(encoding="utf-8") + "\n# edited after scoring\n", encoding="utf-8")
    out = certify(lab.paths, lab.token)
    assert out["tier"] == "refuted"
    assert Ledger(lab.paths).vault_opens() == []  # a refuted champion does not get to spend the vault


def test_certify_unconfirmed_when_the_vault_disagrees(new_lab, kit):
    """A champion that passed a gate by luck and is no better than the baseline out of sample ends 'unconfirmed'."""
    # Data seed 11: the null candidate (predicts 4x, the baseline's expected loss) happens to beat the baseline on the
    # selection split and on confirm_1 (z 2.79), and not on the vault (z -0.52).  A false release, as 1 gate in 20 is.
    lab = new_lab(seed=11)
    assert kit.paired_iid(lab.units("confirm_1", 4.0), lab.units("confirm_1", 0.0))["z"] > 2.0
    res, gate = _release(lab, "null")
    assert gate["decision"] == "released" and gate["champion_after"] == res.cand_id
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "unconfirmed" and out["beats_baseline"] is False


def test_a_champion_no_gate_released_is_not_certified(new_lab):
    """Editing the champion pointer does not make a candidate the champion."""
    lab = new_lab()
    res = lab.post_result("good", split="selection", seat="A.1")
    verify_round(lab.paths, lab.token, 1)
    # the public pointer is a copy for agents: rewriting it changes nothing
    public = json.loads(lab.paths.champion.read_text(encoding="utf-8"))
    lab.paths.champion.write_text(json.dumps(dict(public, cand_id=res.cand_id)), encoding="utf-8")
    assert Ledger(lab.paths).champion()["cand_id"] == lab.baseline_id
    assert certify(lab.paths, lab.token)["tier"] == "no_improvement"
    # forcing the host's own pointer without a gate is caught when the lineage is re-derived
    Ledger(lab.paths).set_champion(res.cand_id, 1, None, note="forced for the test")
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    assert out["tier"] == "refuted" and any("gate records" in r for r in out["reasons"])
    assert Ledger(lab.paths).vault_opens() == []


def test_certify_needs_the_capability(lab):
    with pytest.raises(SwarmError):
        certify(lab.paths, "not-the-token")


# -------------------------------------------------------------------------------- ladder


def _independent_arm(lab, root, betas):
    made = L.init_many(str(lab.problem / "contract.json"), str(root), len(betas))
    for i, (run, beta) in enumerate(zip(made["runs"], betas), start=1):
        paths = RunPaths(run)
        from swarmlab.blackboard import Blackboard
        from swarmlab.evaluator import run_eval

        cand = lab.workdir / f"ind_{i}.py"
        cand.write_text(f"def predict(rows):\n    return [{beta!r} * r['x'] for r in rows]\n", encoding="utf-8")
        view = run_eval(paths, str(cand), "selection", f"I.{i}", round_no=1, stage="ind")
        Blackboard(paths).post({
            "kind": "result", "author": f"I.{i}", "round": 1,
            "subtask": f"Independent finalist {i}: a linear predictor with slope {beta} on the selection split",
            "result": f"Slope {beta} scored on the selection split as {view['id']}.",
            "rationale": f"Scored as {view['id']}.", "refs": [view["id"]], "evidence": {"eval_id": view["id"]},
        }, ledger_lookup=Ledger(paths).get)
    return made


def test_ladder_requires_certification_first(new_lab, tmp_path):
    lab = new_lab()
    _release(lab)
    _independent_arm(lab, tmp_path / "arm", [1.0, 1.5])
    with pytest.raises(SwarmError, match="certify"):
        L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token)


def test_ladder_end_to_end(new_lab, tmp_path, kit):
    lab = new_lab()
    _release(lab)                     # the swarm's champion predicts 2x: the planted truth
    certify(lab.paths, lab.token, allow_unreviewed=True)
    made = _independent_arm(lab, tmp_path / "arm", [0.5, 1.0, 1.2])   # all clearly worse than the truth
    assert len(made["runs"]) == 3
    out = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, B=400)
    assert out["independent_agents"] == 3 and out["independent_agents_without_a_finalist"] == 0
    assert out["independent_blackboard_reads"] == 0
    assert out["level"] == 3, out["rungs"]
    # pool scores are the independent arithmetic of each slope on the vault
    for beta, got in zip([0.5, 1.0, 1.2], out["pool_scores"]):
        assert math.isclose(got, float(np.mean(lab.units("vault", beta))), rel_tol=1e-9)
    assert math.isclose(out["champion_score"], float(np.mean(lab.units("vault", 2.0))), rel_tol=1e-9)
    assert "ASSUMED" in out["budget"]["basis"]
    assert (lab.paths.reports / "ladder.json").exists()
    # with measured costs the budget is the swarm's cost in independent-agent equivalents
    out2 = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, swarm_cost=6000, independent_cost=3000, B=200)
    assert math.isclose(out2["budget"]["n_budget"], 6.0) and out2["capped_at_pool_size"] is True


def test_ladder_level_one_when_an_independent_agent_is_as_good(new_lab, tmp_path):
    lab = new_lab()
    _release(lab)
    certify(lab.paths, lab.token, allow_unreviewed=True)
    _independent_arm(lab, tmp_path / "arm", [0.2, 2.0, 0.4])          # one independent agent found the truth too
    out = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, B=400)
    assert out["level"] <= 1 and not out["rungs"][2]["confirmed"]


def test_ladder_counts_an_idle_agent_as_the_baseline(new_lab, tmp_path):
    lab = new_lab()
    _release(lab)
    certify(lab.paths, lab.token, allow_unreviewed=True)
    made = L.init_many(str(lab.problem / "contract.json"), str(tmp_path / "arm"), 2)   # two agents that did nothing
    out = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, B=200)
    assert out["independent_agents"] == 2 and out["independent_agents_without_a_finalist"] == 2
    assert all(row["fell_back_to_baseline"] for row in out["pool"])
    assert len(made["created"]) == 2


def test_ladder_says_how_far_apart_the_independent_agents_ended(new_lab, tmp_path):
    lab = new_lab()
    _release(lab)
    certify(lab.paths, lab.token, allow_unreviewed=True)
    betas = [0.5, 1.0, 1.2]
    _independent_arm(lab, tmp_path / "arm", betas)
    out = L.run_ladder(lab.paths, str(tmp_path / "arm"), lab.token, B=400)
    scores = [float(np.mean(lab.units("vault", b))) for b in betas]
    assert out["spread"]["measured"] and out["spread"]["agents_differ"]
    assert math.isclose(out["spread"]["sd"], float(np.std(scores, ddof=1)), rel_tol=1e-9)
    assert "differed from each other by more than noise" in out["reading"]
    assert json.loads((lab.paths.reports / "ladder.json").read_text(encoding="utf-8"))["spread"] == out["spread"]
    assert "differed from each other by more than noise" in build_report(lab.paths)


# ------------------------------------------------------- a pool alone, before any swarm


def _check(pool_dir, which=0):
    """Run the pool check under the capability of one of the pool's own runs."""
    member = L.independent_runs(str(pool_dir))[which]
    return L.pool_check(member, str(pool_dir), read_token(member))


def _scoring(pool_dir) -> RunPaths:
    return RunPaths(Path(pool_dir) / L.POOL_DIR / "scoring")


def _tree(run: RunPaths) -> list[str]:
    return sorted(p.relative_to(run.root).as_posix() for p in run.root.rglob("*") if p.is_file())


def test_pool_check_compares_finalists_on_a_slice_none_of_them_saw(new_lab, tmp_path):
    lab = new_lab()
    betas = [0.5, 2.0, 1.2]
    pool = tmp_path / "apart"
    made = _independent_arm(lab, pool, betas)
    before = {r: _tree(RunPaths(r)) for r in made["runs"]}
    out = _check(pool)
    assert out["regime"] == "statistical" and out["split"] == "confirm_2"     # the last slice: a gate takes them in order
    assert out["independent_agents"] == 3 and out["independent_agents_without_a_finalist"] == 0 and out["agents_compared"] == 3
    assert out["verdict"] == "apart" and out["agents_differ"] is True
    assert "differed from each other by more than noise" in out["reading"] and "not a result" in out["reading"]
    assert "that the kit has shown to no agent of the pool" in out["reading"] and out["runs_with_held_out_looks_before"] == 0
    # no agent's run was touched: the scoring happened in a run of the check's own, which can never be certified
    assert {r: _tree(RunPaths(r)) for r in made["runs"]} == before
    scoring = _scoring(pool)
    manifest = scoring.load_manifest()
    assert manifest["acceptance_run"] is True and manifest["pool_check"] is True and not manifest.get("seat_keys")
    with pytest.raises(SwarmError):
        certify(scoring, read_token(scoring), allow_unreviewed=True)
    # only the three finalists were scored there, once each, and the baseline was not: no gate statistic was computed
    looks = [s for s in Ledger(scoring).sealed_events() if s.get("event") == "eval_request"]
    assert len(looks) == 3 and all(s["granted"] and s["purpose"] == "ladder" and s["split"] == "confirm_2" for s in looks)
    assert (Ledger(scoring).champion() or {}).get("baseline_cand_id") not in {s.get("candidate") for s in looks}
    # the scoring run is not one of the pool's agents
    assert [r.root.name for r in L.independent_runs(str(pool))] == ["agent-01", "agent-02", "agent-03"]
    # what is printed and written beside the pool has the verdict and counts, and no statistic of the slice
    saved = json.loads((pool / "pool.json").read_text(encoding="utf-8"))
    assert saved["reading"] == out["reading"] and out["saved_to"].endswith("apart/pool.json")
    scores = [float(np.mean(lab.units("confirm_2", b))) for b in betas]         # independent arithmetic on that slice
    for hidden in ("best", "worst", "sd", "range", "smallest_p", "widest_gap"):
        assert hidden not in saved["spread"] and hidden not in out["spread"]
    text = json.dumps(saved)
    assert all(f"{x:.4f}" not in text for x in scores) and "standard error of" not in saved["reading"]
    assert saved["spread"]["pairs"] == 3 and saved["spread"]["pairs_told_apart"] == 3 and saved["spread"]["distinct_candidates"] == 3
    assert all(set(row) == {"seat", "run", "cand_id", "compared"} for row in saved["pool"])
    # the numbers themselves stay with the host, under the scoring run
    private = json.loads((scoring.host / "pool_spread.json").read_text(encoding="utf-8"))
    assert out["details_for_the_host"].endswith(".pool/scoring/.host/pool_spread.json")
    assert math.isclose(private["spread"]["sd"], float(np.std(scores, ddof=1)), rel_tol=1e-9)
    assert math.isclose(private["spread"]["best"], max(scores), rel_tol=1e-9)
    # running it again scores nothing new and says the same
    again = _check(pool, which=2)
    assert again["verdict"] == "apart" and again["spread"] == out["spread"]


def test_a_checked_pool_still_serves_as_the_independent_arm_of_a_ladder(new_lab, tmp_path):
    lab = new_lab()
    pool = tmp_path / "arm"
    _independent_arm(lab, pool, [0.5, 1.0, 1.2])
    assert _check(pool)["verdict"] == "apart"
    _release(lab)
    certify(lab.paths, lab.token, allow_unreviewed=True)
    out = L.run_ladder(lab.paths, str(pool), lab.token, B=200)
    assert out["independent_agents"] == 3 and out["level"] == 3                 # the scoring run was not taken for an agent
    assert out["spread"]["verdict"] == "apart" and out["spread"]["agents"] == 3


def test_pool_check_when_the_agents_bring_the_same_candidate(new_lab, tmp_path):
    lab = new_lab()
    _independent_arm(lab, tmp_path / "same", [1.4, 1.4, 1.4])
    out = _check(tmp_path / "same", which=1)                                    # any run of the pool can authorise it
    assert out["verdict"] == "level" and out["agents_differ"] is False and out["spread"]["distinct_candidates"] == 1
    assert "could not be told apart from each other (all 3 put forward the same candidate)" in out["reading"]
    assert "Selection among attempts like these has nothing to work with" in out["reading"]


def test_pool_check_compares_only_agents_that_brought_something(new_lab, tmp_path):
    lab = new_lab()
    contract = str(lab.problem / "contract.json")
    idle = tmp_path / "idle"
    L.init_many(contract, str(idle), 2)                                         # two agents that did nothing
    out = _check(idle)
    assert out["independent_agents_without_a_finalist"] == 2 and out["agents_compared"] == 0 and out["verdict"] is None
    assert out["reading"].startswith("NOT INFORMATIVE: 0 of the 2 independent agents brought a finalist")
    assert not (idle / L.POOL_DIR).exists()                                     # nothing was scored, not even the baseline
    # one finalist and one idle agent: that pair would be the release gate's own test of the finalist, so it is not made
    one = tmp_path / "one"
    _independent_arm(lab, one, [2.0])
    L.init_many(contract, str(one), 2)
    out1 = _check(one)
    assert out1["independent_agents"] == 2 and out1["verdict"] is None and not (one / L.POOL_DIR).exists()
    assert out1["reading"].startswith("NOT INFORMATIVE: 1 of the 2 independent agents brought a finalist, and it takes two")
    # two finalists and an idle agent: the two are compared with each other, and the idle one with nobody
    two = tmp_path / "two"
    _independent_arm(lab, two, [2.0, 0.5])
    L.init_many(contract, str(two), 3)
    out2 = _check(two)
    assert out2["agents_compared"] == 2 and out2["verdict"] == "apart" and out2["spread"]["pairs"] == 1
    assert "the 2 of 3 independent agents that brought a finalist differed" in out2["reading"]
    assert [row["compared"] for row in out2["pool"]] == [True, True, False]
    assert len([s for s in Ledger(_scoring(two)).sealed_events() if s.get("event") == "eval_request"]) == 2


def test_pool_check_leaves_out_a_finalist_that_cannot_be_scored_on_the_slice(new_lab, tmp_path):
    lab = new_lab()
    pool = tmp_path / "pool"
    made = _independent_arm(lab, pool, [2.0, 0.5, 1.2])
    # agent 3 goes on to a finalist that is better on the selection split and fails on the first row of confirm_2
    x0 = lab.rows("confirm_2")[0]["x"]
    source = "\n".join(["def predict(rows):", f"    if abs(rows[0]['x'] - {x0!r}) < 1e-12:", "        raise RuntimeError('not here')",
                        "    return [2.0 * r['x'] for r in rows]", ""])
    third = RunPaths(made["runs"][2])
    cand = lab.workdir / "fragile.py"
    cand.write_text(source, encoding="utf-8")
    from swarmlab.blackboard import Blackboard
    from swarmlab.evaluator import run_eval

    view = run_eval(third, str(cand), "selection", "I.3", round_no=1, stage="ind2")
    assert view["valid"]
    Blackboard(third).post({
        "kind": "result", "author": "I.3", "round": 1, "subtask": "Does a guarded predictor with the true slope do better on selection?",
        "result": f"A guarded predictor with slope 2.0 scored on the selection split as {view['id']}.",
        "rationale": f"Scored as {view['id']}.", "refs": [view["id"]], "evidence": {"eval_id": view["id"]}},
        ledger_lookup=Ledger(third).get)
    assert L._finalists(third)[0]["cand_id"] == view["cand_id"]                 # it is what agent 3 now stands on
    out = _check(pool)
    assert out["agents_compared"] == 2 and [row["compared"] for row in out["pool"]] == [True, True, False]
    assert "the 2 of 3 independent agents that brought a finalist" in out["reading"] and out["verdict"] == "apart"
    # the failed attempt is on record in the scoring run like any other look at the slice
    assert len([s for s in Ledger(_scoring(pool)).sealed_events() if s.get("event") == "eval_request"]) == 3


def test_pool_check_needs_the_capability_of_one_of_its_own_runs(new_lab, tmp_path):
    lab = new_lab()
    pool = tmp_path / "arm"
    made = _independent_arm(lab, pool, [0.5, 2.0])
    member = RunPaths(made["runs"][0])
    with pytest.raises(SwarmError, match="host capability"):
        L.pool_check(member, str(pool), "not-the-token")
    with pytest.raises(SwarmError, match="one of the pool's own runs"):
        L.pool_check(lab.paths, str(pool), lab.token)                           # a run outside the pool cannot stand in
    with pytest.raises(SwarmError, match="at least two"):
        L.pool_check(member, made["runs"][0], read_token(member))               # one run is not a pool
    assert not (pool / "pool.json").exists() and not (pool / L.POOL_DIR).exists()


def test_pool_check_refuses_a_directory_that_holds_any_other_kind_of_run(new_lab, tmp_path):
    """A run that a swarm works in keeps its confirmation slices for its gate: such a directory must have nothing scored."""
    import shutil

    from swarmlab.run import init_run

    lab = new_lab()
    contract = str(lab.problem / "contract.json")

    def refused(pool, why):
        member = L.independent_runs(str(pool))[0]
        with pytest.raises(SwarmError, match=why):
            L.pool_check(member, str(pool), read_token(member))
        assert not (pool / "pool.json").exists() and not (pool / L.POOL_DIR).exists()
        assert all(not Ledger(r).sealed_events() or r.root.name == "gated" for r in L.independent_runs(str(pool)))

    # a run made by hand without seat keys and not yet gated: the case that seat keys and gate records alone do not catch
    plain = tmp_path / "plain"
    _independent_arm(lab, plain, [0.5, 2.0])
    init_run(contract, str(plain / "swarm"), kit_root=str(lab.paths.load_manifest()["kit_root"]), label="my swarm run")
    refused(plain, "not created by init-many")
    # creating a pool says so at once, which is how the workflow stops before any agent is paid for
    assert L.init_many(contract, str(plain), 2)["not_independent_runs"] == ["swarm"]
    assert L.init_many(contract, str(tmp_path / "clean"), 2)["not_independent_runs"] == []
    # a run with seat keys
    keyed = tmp_path / "keyed"
    _independent_arm(lab, keyed, [0.5, 2.0])
    init_run(contract, str(keyed / "swarm"), kit_root=str(lab.paths.load_manifest()["kit_root"]), seat_keys=True)
    refused(keyed, "it has seat keys")
    # one of the pool's own runs in which a round was closed, or a gate run, afterwards
    closed = tmp_path / "closed"
    made = _independent_arm(lab, closed, [0.5, 2.0])
    (RunPaths(made["runs"][1]).state / "round-001.json").write_text("{}", encoding="utf-8")
    refused(closed, "a round has been closed in it")
    gated = tmp_path / "gated"
    _independent_arm(lab, gated, [0.5, 2.0])
    _release(lab)                                                               # the lab's own run has been gated
    shutil.copytree(lab.paths.root, gated / "gated")
    manifest = json.loads((gated / "gated" / "run.json").read_text(encoding="utf-8"))
    manifest["label"], manifest["seat_keys"] = "independent arm 9", False       # even dressed up as one of the arm's runs
    (gated / "gated" / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    refused(gated, "a gate has been run in it")


def test_pool_check_refuses_a_contract_whose_gate_has_one_slice_to_test_on(new_lab, tmp_path):
    single = new_lab(confirm=1)
    pool = tmp_path / "single"
    _independent_arm(single, pool, [0.5, 2.0])
    with pytest.raises(SwarmError, match="one slice for every gate"):
        _check(pool)
    assert not (pool / "pool.json").exists() and not (pool / L.POOL_DIR).exists()
    reused = new_lab(confirm=2, overrides={"gate": {"reuse": "alpha_spending", "max_gates": 3}})
    pool2 = tmp_path / "reused"
    _independent_arm(reused, pool2, [0.5, 2.0])
    with pytest.raises(SwarmError, match="one slice for every gate"):
        _check(pool2)
    assert not (pool2 / L.POOL_DIR).exists()


def test_pool_check_says_when_held_out_data_was_looked_at_in_a_run_of_the_pool(new_lab, tmp_path):
    from swarmlab.evaluator import run_eval

    lab = new_lab()
    pool = tmp_path / "pool"
    made = _independent_arm(lab, pool, [0.5, 2.0])
    second = RunPaths(made["runs"][1])
    run_eval(second, lab.cand("good"), "confirm_2", "host.probe", 0, "acceptance", purpose="probe", token=read_token(second))
    out = _check(pool)
    assert out["runs_with_held_out_looks_before"] == 1 and out["split_is"] == "a confirmation slice"
    assert "NOTE: held-out data had been evaluated in 1 of the pool's runs before this check" in out["reading"]
    assert "has shown to no agent" not in out["reading"]


def test_pool_check_with_an_exact_score(new_lab, tmp_path):
    lab = new_lab(regime="exact")
    out = _check(_pool(lab, tmp_path / "exact", [1.0, 2.0, 2.0]))
    assert out["regime"] == "exact" and out["split"] == "selection" and out["details_for_the_host"] is None
    assert out["spread"]["distinct_scores"] == 2 and out["spread"]["agents_at_best"] == 2 and out["verdict"] == "apart"
    assert "reached different scores" in out["reading"] and not (tmp_path / "exact" / L.POOL_DIR).exists()
    flat = _check(_pool(lab, tmp_path / "exact-same", [1.5, 1.5]))
    assert flat["verdict"] == "level" and "all reached the same score" in flat["reading"]
    # an agent that brought nothing is left out; the baseline's score does not stand in for it
    part = _pool(lab, tmp_path / "exact-part", [2.0, 2.0])
    L.init_many(str(lab.problem / "contract.json"), str(part), 3)
    left_out = _check(part)
    assert left_out["agents_compared"] == 2 and left_out["verdict"] == "level" and left_out["spread"]["agents"] == 2


def test_pool_check_from_the_command_line(new_lab, tmp_path, cli):
    lab = new_lab()
    pool = tmp_path / "arm"
    made = _independent_arm(lab, pool, [0.5, 2.0, 1.2])
    first = made["runs"][0]
    ok = cli("--run", first, "ladder", "--pool-only", "--independent", str(pool), "--token", read_token(RunPaths(first)))
    assert ok.code == 0 and ok.json["verdict"] == "apart" and ok.json["split"] == "confirm_2", ok.stdout + ok.stderr
    assert "widest_gap" not in ok.stdout and "smallest_p" not in ok.stdout
    # the audit log of the run that authorised it names the command
    record = [s for s in Ledger(RunPaths(first)).sealed_events() if s.get("event") == "host_command"][-1]
    assert record["command"] == "ladder" and record["pool_only"] is True and record["granted"] is True
    refused = cli("--run", first, "ladder", "--pool-only", "--independent", str(pool))
    assert refused.code != 0


def _pool(lab, root, betas):
    _independent_arm(lab, root, betas)
    return root


# -------------------------------------------------------------------------------- report


def test_report_is_built_from_the_records(new_lab):
    lab = new_lab()
    res, gate = _release(lab)
    out = certify(lab.paths, lab.token, allow_unreviewed=True)
    text = build_report(lab.paths)
    assert "## Verdict" in text and out["tier"].upper() in text.upper()
    assert res.cand_id in text and "What was not checked" in text
    assert "Was the swarm worth it?" in text and "Not measured" in text     # no ladder was run
    assert f"{out['paired_gain']:.4g}" in text


def test_report_before_certification_says_so(lab):
    assert "No certificate has been produced" in build_report(lab.paths)


# ------------------------------------------------------------------- calculator and selftest


def test_stats_cli(cli, tmp_path):
    listing = cli("stats", "list")
    assert listing.code == 0 and "wilcoxon_signed_rank" in listing.json["functions"]
    payload = tmp_path / "d.json"
    payload.write_text(json.dumps({"differences": [1.2, -0.4, 0.9, 1.5, 0.3, -0.2, 0.8, 1.1, 0.6, 0.7]}), encoding="utf-8")
    res = cli("stats", "wilcoxon_signed_rank", "--file", str(payload))
    assert res.code == 0 and res.json["result"]["w_plus"] == 51.0
    assert math.isclose(res.json["result"]["p_one_sided"], 7 / 1024)
    series = tmp_path / "series.json"
    series.write_text(json.dumps([0.1, -0.2, 0.3, 0.05, 0.0, 0.2, -0.1, 0.15, 0.3, -0.05]), encoding="utf-8")
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"x": {"@file": str(series)}, "method": "iid"}), encoding="utf-8")
    res2 = cli("stats", "mean_se", "--file", str(ref))
    assert res2.code == 0 and math.isclose(res2.json["result"][0], 0.075, rel_tol=1e-9)
    assert cli("stats", "no_such_function", "--json", "{}").code == 2
    bad = cli("stats", "units_needed", "--json", json.dumps({"sd_diff": 1.0, "delta": 0.1, "nonsense": 3}))
    assert bad.code == 2 and "does not take" in bad.json["error"]
    doc = cli("stats", "help", "--json", json.dumps({"name": "median_unbiased_gain"}))
    assert doc.code == 0 and "threshold" in doc.json["signature"]


def test_selftest_passes(cli):
    res = cli("selftest")
    assert res.code == 0 and res.json["ok"] is True and res.json["failed"] == 0, res.json


def test_ewc_is_the_default_and_documented():
    from swarmlab.contract import DEFAULTS

    assert DEFAULTS["gate"]["se"] == "ewc"
    x = np.random.default_rng(5).normal(size=300)
    lrv, nu = sc.ewc_lrv(x)
    assert nu == sc.ewc_dof(300) == int(math.floor(0.4 * 300 ** (2 / 3)))
    assert 0.5 < lrv < 2.0  # white noise with unit variance


@pytest.mark.slow
def test_ewc_gate_holds_its_level_under_autocorrelation():
    """The reason the default changed: under AR(1) differences the iid test releases far too often."""
    rng = np.random.default_rng(2026)
    n, phi, reps = 250, 0.5, 1500
    alpha = sc.norm_sf(1.645)
    e = rng.normal(size=(reps, n + 50))
    d = np.zeros_like(e)
    for t in range(1, e.shape[1]):
        d[:, t] = phi * d[:, t - 1] + e[:, t]
    d = d[:, 50:]
    rate = {m: float(np.mean([sc.paired_mean_test(d[i], np.zeros(n), method=m)["p_one_sided"] <= alpha for i in range(reps)]))
            for m in ("iid", "ewc")}
    assert rate["iid"] > 0.12            # about 0.17: three times the nominal level
    assert rate["ewc"] < 0.08            # about 0.055
