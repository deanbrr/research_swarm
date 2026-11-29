"""Tests of the finance-signal example: evaluator arithmetic, the point-in-time hand-off, hostile
candidates, the data files, the planted truth and the placebo construction.

Where an expected value is stated, the docstring says where it comes from: a hand calculation, a
parameter of the data-generating process recovered by an independent regression, an independent
second implementation written in the test, or a Monte Carlo rate with its binomial tolerance.

    uv run --no-project --python 3.12 --with numpy --with scipy --with pytest python -m pytest examples/finance-signal -q -p no:cacheprovider
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.contract import check_health, load_contract  # noqa: E402
from swarmlab.policy import lint_candidate  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1]
PROBLEM = EXAMPLE / "problem"
CANDIDATES = EXAMPLE / "candidates_for_testing"


def write(tmp_path: Path, name: str, source: str) -> Path:
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    return path


def test_scripts_import_by_path_without_ceremony():
    """The example's scripts can be loaded with a bare importlib call (no sys.modules registration), as an
    integrator's tool would do.  A dataclass under `from __future__ import annotations` breaks that."""
    import importlib.util

    for rel in ("prepare.py", "problem/evaluator/evaluate.py", "problem/evaluator/worker.py"):
        spec = importlib.util.spec_from_file_location("fs_unregistered", EXAMPLE / rel)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert "fs_unregistered" not in sys.modules


# ----------------------------------------------------------------- normalise_weights


def test_normalise_weights_hand_examples(ev):
    """Hand calculations of 'subtract the mean, then divide by sum|w| only if it exceeds 1'."""
    # [1,2,3,6]: mean 3 -> [-2,-1,0,3], sum|.| = 6 -> divide by 6
    np.testing.assert_allclose(ev.normalise_weights([1, 2, 3, 6]), [-1 / 3, -1 / 6, 0.0, 0.5], atol=1e-15)
    # [2,0]: mean 1 -> [1,-1], sum|.| = 2 -> [0.5,-0.5]
    np.testing.assert_allclose(ev.normalise_weights([2, 0]), [0.5, -0.5], atol=1e-15)
    # already dollar neutral with gross 0.2: unchanged, never scaled UP
    np.testing.assert_allclose(ev.normalise_weights([0.1, -0.1, 0, 0]), [0.1, -0.1, 0, 0], atol=1e-16)
    # [0.3,0.1,0.1,0.1]: mean 0.15 -> [0.15,-0.05,-0.05,-0.05], gross 0.3 -> kept
    np.testing.assert_allclose(ev.normalise_weights([0.3, 0.1, 0.1, 0.1]), [0.15, -0.05, -0.05, -0.05], atol=1e-16)


def test_normalise_weights_equal_weights_mean_no_position(ev):
    """All-equal weights are 'no position' at any magnitude (rounding noise must not become a book)."""
    for level in (0.0, 5.0, 0.1, 1e-300, 1e300, -3e7):
        assert np.all(ev.normalise_weights(np.full(40, level)) == 0.0)
    # equal up to one unit in the last place
    w = np.full(40, 1e6)
    w[3] = np.nextafter(1e6, 2e6)
    assert np.all(ev.normalise_weights(w) == 0.0)


def test_normalise_weights_extreme_magnitudes(ev):
    """Huge finite numbers are normalised without overflow; tiny ones are not blown up."""
    np.testing.assert_allclose(ev.normalise_weights([1e300, -1e300, 0, 0]), [0.5, -0.5, 0, 0], atol=1e-15)
    np.testing.assert_allclose(ev.normalise_weights([1.7e308, -1.7e308, 1.7e308, -1.7e308]), [0.25, -0.25, 0.25, -0.25], atol=1e-15)
    tiny = ev.normalise_weights([1e-300, -1e-300, 0, 0])
    np.testing.assert_allclose(tiny, [1e-300, -1e-300, 0, 0], rtol=1e-12, atol=0)
    subnormal = ev.normalise_weights([5e-324, -5e-324, 0, 0])            # the smallest positive double
    assert np.all(np.isfinite(subnormal)) and np.abs(subnormal).sum() <= 1e-300


def test_normalise_weights_invariants_on_random_vectors(ev):
    """Properties: dollar neutral, gross <= 1, same direction as the demeaned input, scale-free above gross 1."""
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(2, 60))
        raw = rng.standard_normal(n) * 10.0 ** rng.uniform(-6, 6)
        w = ev.normalise_weights(raw)
        d = raw - raw.mean()
        gross_in = np.abs(d).sum()
        assert abs(w.sum()) < 1e-12
        assert np.abs(w).sum() <= 1.0 + 1e-12
        np.testing.assert_allclose(w, d / max(gross_in, 1.0), rtol=1e-9, atol=1e-12 * np.abs(w).max())
        if gross_in > 1.0:
            np.testing.assert_allclose(ev.normalise_weights(raw * 37.5), w, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("bad", [[1.0, float("nan")], [float("inf"), 0.0], [[1.0, 2.0], [3.0, 4.0]], [1.0]])
def test_normalise_weights_rejects_what_is_not_a_finite_vector(ev, bad):
    with pytest.raises(ValueError):
        ev.normalise_weights(np.array(bad, dtype=float))


# --------------------------------------------------------------------- score_weights

HAND_W = np.array([[0.5, -0.5], [0.5, -0.5], [-0.25, 0.25], [0.0, 0.0]])
HAND_R = np.array([[0.02, -0.01], [-0.01, 0.01], [0.04, 0.00], [0.10, 0.20]])


def test_score_weights_hand_example(ev):
    """A four-day, two-asset book worked by hand.

    gross    = [0.5*0.02+0.5*0.01, -0.005-0.005, -0.25*0.04, 0]  = [0.015, -0.010, -0.010, 0]
    turnover = [1.0 (entry from flat), 0, 0.75+0.75, 0.25+0.25]   = [1.0, 0, 1.5, 0.5]
    net      = gross - 0.001 * turnover                           = [0.014, -0.010, -0.0115, -0.0005]
    """
    pnl = ev.score_weights(HAND_W, HAND_R, cost=0.001)
    np.testing.assert_allclose(pnl["gross"], [0.015, -0.010, -0.010, 0.0], atol=1e-15)
    np.testing.assert_allclose(pnl["turnover"], [1.0, 0.0, 1.5, 0.5], atol=1e-15)
    np.testing.assert_allclose(pnl["net"], [0.014, -0.010, -0.0115, -0.0005], atol=1e-15)
    np.testing.assert_allclose(pnl["exposure"], [1.0, 1.0, 0.5, 0.0], atol=1e-15)


def test_metrics_hand_example(ev):
    """Metrics of the hand example.

    turnover 3.0/4; gross exposure 2.5/4; active (gross >= 0.5) on 3 of 4 days; 1 positive day among the
    4 days with a non-zero net return; cumulative net 0.014, 0.004, -0.0075, -0.008 -> drawdown 0.022.
    The Sharpe is recomputed with the standard library (statistics.stdev), not with numpy.
    """
    pnl = ev.score_weights(HAND_W, HAND_R, cost=0.001)
    m = ev.metrics(pnl)
    assert m["turnover"] == pytest.approx(0.75, abs=1e-15)
    assert m["gross_exposure"] == pytest.approx(0.625, abs=1e-15)
    assert m["active_fraction"] == pytest.approx(0.75, abs=1e-15)
    assert m["hit_rate"] == pytest.approx(0.25, abs=1e-15)
    assert m["max_drawdown"] == pytest.approx(0.022, abs=1e-15)
    assert m["annual_return"] == pytest.approx(-0.002 * 252, abs=1e-12)
    assert m["annual_cost"] == pytest.approx(0.00075 * 252, abs=1e-12)
    net = [0.014, -0.010, -0.0115, -0.0005]
    expected = statistics.fmean(net) / statistics.stdev(net) * math.sqrt(252)
    assert ev.annualised_sharpe(pnl["net"]) == pytest.approx(expected, rel=1e-12)
    assert m["annual_volatility"] == pytest.approx(statistics.stdev(net) * math.sqrt(252), rel=1e-12)


def test_sharpe_closed_form_and_core_agree(ev):
    """[1,2,3,4]: mean 2.5, sample variance 5/3, so Sharpe = 2.5 / sqrt(5/3) * sqrt(252).  The kit's own
    stats_core.sharpe, which recomputes every score, must give the same number."""
    x = [1.0, 2.0, 3.0, 4.0]
    closed = 2.5 / math.sqrt(5.0 / 3.0) * math.sqrt(252.0)
    assert ev.annualised_sharpe(x) == pytest.approx(closed, rel=1e-14)
    assert ev.annualised_sharpe(x) == pytest.approx(sc.sharpe(x, 252.0), rel=1e-14)
    assert ev.annualised_sharpe([0.0] * 10) == 0.0      # a flat book: defined as 0, never NaN
    assert ev.annualised_sharpe([0.3]) == 0.0
    assert sc.sharpe([0.0] * 10, 252.0) == 0.0


def test_max_drawdown_hand_examples(ev):
    assert ev.max_drawdown([1, -2, 1, -1, 3]) == pytest.approx(2.0)   # peak 1 -> trough -1
    assert ev.max_drawdown([1, 1, 1]) == 0.0
    assert ev.max_drawdown([-1, -1]) == pytest.approx(2.0)            # measured from the starting capital
    assert ev.max_drawdown([0.0, 0.0]) == 0.0


def test_sparse_activity_sharpe_formula(ev):
    """A strategy active a fraction p of days with per-active-day Sharpe s has full-calendar Sharpe
    sqrt(p) s / sqrt(1 + (1-p) s^2)  (research brief, finance item 9-iv; the reason flat days count).

    Checked exactly on a constructed series: n*p active days whose returns have mean m and population
    variance v by construction, zeros elsewhere.  With population (ddof=0) moments the identity is exact.
    """
    n, k = 1000, 60                       # p = 0.06, as for the planted burst days
    active = np.array([0.03, 0.01] * (k // 2))          # mean 0.02, population sd 0.01 -> s = 2
    series = np.concatenate([active, np.zeros(n - k)])
    p, s = k / n, 2.0
    formula = math.sqrt(p) * s / math.sqrt(1.0 + (1.0 - p) * s * s)
    population_sharpe = series.mean() / series.std(ddof=0)
    assert population_sharpe == pytest.approx(formula, rel=1e-12)
    # the evaluator uses ddof=1: identical up to the factor sqrt((n-1)/n)
    assert ev.annualised_sharpe(series, 1.0) == pytest.approx(formula * math.sqrt((n - 1) / n), rel=1e-12)


# -------------------------------------------------------------------------- the data


def test_small_layout_chains_into_one_panel(ev, small):
    """Every split's files chain into a gap-free panel that ends on the split's last scored day."""
    blocks = small.layout.blocks()
    for split, (row0, first, end) in blocks.items():
        panel = ev.load_panel(split, small.public, small.sealed)
        assert panel.end == end and panel.first == first and panel.n_train == small.layout.train_days
        assert panel.features.shape == (end, small.layout.n_assets, 12) and panel.fwd.shape == (end, small.layout.n_assets)
    # the placebo shares the selection features and the unscored gap rows; only scored returns differ
    sel = ev.load_panel("selection", small.public, small.sealed)
    pla = ev.load_panel("placebo", small.public, small.sealed)
    np.testing.assert_array_equal(sel.features, pla.features)
    np.testing.assert_array_equal(sel.fwd[:sel.first], pla.fwd[:pla.first])
    assert not np.array_equal(sel.fwd[sel.first:], pla.fwd[pla.first:])


def test_split_names_are_a_closed_list(ev, small):
    """The split argument selects from a fixed list; it can never be used as a path."""
    for bad in ("../public/train", "sealed/vault", "vault.npz", "", "TRAIN", "confirm_4"):
        with pytest.raises(ValueError):
            ev.split_files(bad, small.public, small.sealed)


def test_shipped_data_equals_a_fresh_generation(prep, shipped):
    """prepare.py is deterministic and the committed files are exactly what it writes."""
    assert prep.check_dataset(shipped.manifest.parent) == []


def test_shipped_layout_and_separation(prep, ev, shipped):
    manifest = json.loads(shipped.manifest.read_text(encoding="utf-8"))
    layout = prep.Layout()
    assert manifest["n_days"] == layout.n_days == 3300 and manifest["n_assets"] == 40 and manifest["n_features"] == 12
    assert sorted(p.name for p in shipped.public.iterdir()) == ["DATA_DICTIONARY.md", "train.npz"]
    assert sorted(p.name for p in shipped.sealed.iterdir()) == sorted(
        f"{s}.npz" for s in ("selection", "confirm_1", "confirm_2", "confirm_3", "vault", "placebo"))
    scored = {s: (v["first_scored_day"], v["last_scored_day"]) for s, v in manifest["splits"].items()}
    assert scored["train"] == (0, 1499) and scored["selection"] == (1505, 1859) and scored["vault"] == (2945, 3299)
    order = ["train", "selection", "confirm_1", "confirm_2", "confirm_3", "vault"]
    for a, b in zip(order, order[1:]):
        assert scored[b][0] - scored[a][1] - 1 == layout.gap_days == 5      # unscored days between adjacent slices
        assert scored[b][1] - scored[b][0] + 1 == 355
    assert scored["placebo"] == scored["selection"]
    assert manifest["cost_per_unit_turnover"] == prep.COST_PER_UNIT_TURNOVER == ev.COST_PER_UNIT_TURNOVER == 0.001
    # the manifest is copied into every run: it must not describe the planted truth
    text = shipped.manifest.read_text(encoding="utf-8").lower()
    for word in ("b_slow", "b_pair", "burst", "dev_only", "truth", "seed"):
        assert word not in text
    total = sum(p.stat().st_size for p in list(shipped.public.iterdir()) + list(shipped.sealed.iterdir()))
    assert total < 6_000_000


def test_shipped_placebo_is_a_relabelled_day_permutation(ev, shipped):
    """Scored placebo rows are the selection rows in another day order with assets relabelled: the same
    multiset of cross-sections, and on every day a different assignment of returns to assets."""
    sel = ev.load_panel("selection", shipped.public, shipped.sealed)
    pla = ev.load_panel("placebo", shipped.public, shipped.sealed)
    a, b = sel.fwd[sel.first:], pla.fwd[pla.first:]
    canon = lambda m: np.array(sorted(map(tuple, np.sort(m, axis=1))))  # noqa: E731
    np.testing.assert_array_equal(canon(a), canon(b))
    assert not np.any(np.all(a == b, axis=1))
    np.testing.assert_array_equal(sel.features, pla.features)


def test_planted_effects_are_in_the_data_and_the_dev_only_one_stops(prep):
    """The data-generating parameters are recovered by an independent least-squares fit.

    Known answers: Truth.b_slow, b_pair, b_fast, b_dev_only.  Returns are divided by each asset's true
    volatility (an internal of the generator), so the noise has unit variance and the standard error
    of a coefficient is about 1 / sqrt(sum x^2).  Tolerance: 4 standard errors.
    """
    layout, truth = prep.Layout(), prep.Truth()
    panel = prep.generate(layout, truth, prep.SEED)
    F, sigma = panel["features"], panel["internals"]["sigma"]
    y = panel["fwd_returns"] / sigma
    y = y - y.mean(axis=1, keepdims=True)                     # removes the market factor up to beta dispersion
    X = np.stack([F[:, :, 3], F[:, :, 7] * F[:, :, 10], F[:, :, 5], F[:, :, 1]], axis=-1)
    X = X - X.mean(axis=1, keepdims=True)
    dev, later = slice(0, layout.train_days), slice(layout.train_days, None)

    def fit(rows):
        A, b = X[rows].reshape(-1, 4), y[rows].ravel()
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        se = 1.0 / np.sqrt((A * A).sum(axis=0))
        return coef, se

    coef, se = fit(later)
    for k, expected in enumerate((truth.b_slow, truth.b_pair, truth.b_fast, 0.0)):
        assert abs(coef[k] - expected) < 4 * se[k], (k, coef[k], expected, se[k])
    assert coef[0] > 4 * se[0] and coef[1] > 4 * se[1] and coef[2] > 4 * se[2]      # the real effects are detectable
    coef_dev, se_dev = fit(dev)
    assert abs(coef_dev[3] - truth.b_dev_only) < 4 * se_dev[3]                       # ... and so is the dev-only one, in dev
    assert coef_dev[3] > 8 * se_dev[3]
    # the burst days: a share burst_prob of days (binomial tolerance 4 sd) with burst_scale times the dispersion
    burst = panel["internals"]["burst"]
    sd = math.sqrt(truth.burst_prob * (1 - truth.burst_prob) / layout.n_days)
    assert abs(burst.mean() - truth.burst_prob) < 4 * sd
    dispersion = F[:, :, 5].std(axis=1)
    assert dispersion[burst].mean() == pytest.approx(truth.burst_scale, rel=0.05)
    assert dispersion[~burst].mean() == pytest.approx(1.0, rel=0.05)
    assert np.array_equal(dispersion > 3.0, burst)            # the threshold the test candidates use separates them exactly


# --------------------------------------------------------- point-in-time hand-off

SPY = '''
import numpy as np
_fit = {}

def fit(train_features, train_returns):
    _fit["rows"] = train_features.shape[0] * 1000 + train_returns.shape[0]
    _fit["sum"] = float(train_features.sum()) + float(train_returns.sum())

def positions(features_hist, returns_hist):
    rows_f, rows_r = features_hist.shape[0], returns_hist.shape[0]
    last_return = float(returns_hist[-1, 0]) if rows_r else -999.0
    return [rows_f, rows_r, float(features_hist[-1, 1, 2]), last_return, float(features_hist.sum()), _fit["rows"] + _fit["sum"]]
'''


@pytest.mark.parametrize("split", ["train", "confirm_2"])
def test_candidate_is_handed_exactly_the_past(ev, small, tmp_path, split):
    """A spy candidate reports what it was given; the test recomputes it from the panel.

    On decision day t it must have features of days 0..t (t+1 rows), returns of days 0..t-1 (t rows),
    its newest feature row must be day t and its newest return row day t-1; fit must have received the
    dev period and nothing else.
    """
    panel = ev.load_panel(split, small.public, small.sealed)
    raw, failure, _ = ev.run_candidate(write(tmp_path, "spy", SPY), panel.features, panel.fwd, panel.first, panel.n_train)
    assert failure is None
    n = panel.n_train
    fit_code = n * 1000 + n + float(panel.features[:n].sum()) + float(panel.fwd[:n].sum())
    for k, t in enumerate(range(panel.first, panel.end)):
        assert raw[k, 0] == t + 1 and raw[k, 1] == t
        assert raw[k, 2] == panel.features[t, 1, 2]
        assert raw[k, 3] == (panel.fwd[t - 1, 0] if t >= 1 else -999.0)
        assert raw[k, 4] == pytest.approx(float(panel.features[:t + 1].sum()), rel=1e-12, abs=1e-9)
        assert raw[k, 5] == pytest.approx(fit_code, rel=1e-12, abs=1e-9)


GREEDY = '''
import numpy as np

def positions(features_hist, returns_hist):
    """Uses every number it is given, so any change in its inputs changes its output."""
    return features_hist.sum(axis=(0, 2)) + 1000.0 * returns_hist.sum(axis=0)
'''


def test_future_perturbation_invariance(ev, small, tmp_path):
    """Research brief, finance item 9-i: perturb everything dated after a cut and the decisions up to
    the cut must be bit-identical.  At decision day c the future is features[c+1:] and fwd[c:]
    (fwd[c] is only realised at the close of day c+1)."""
    panel = ev.load_panel("confirm_1", small.public, small.sealed)
    cand = write(tmp_path, "greedy", GREEDY)
    base, failure, _ = ev.run_candidate(cand, panel.features, panel.fwd, panel.first, panel.n_train)
    assert failure is None
    cut = panel.first + 4
    rng = np.random.default_rng(5)
    features, fwd = panel.features.copy(), panel.fwd.copy()
    features[cut + 1:] += 1000.0 * rng.standard_normal(features[cut + 1:].shape)
    fwd[cut:] += 10.0 * rng.standard_normal(fwd[cut:].shape)
    moved, failure, _ = ev.run_candidate(cand, features, fwd, panel.first, panel.n_train)
    assert failure is None
    k = cut - panel.first + 1
    assert np.array_equal(base[:k], moved[:k])           # tolerance zero
    assert not np.any(np.all(base[k:] == moved[k:], axis=1))   # and the perturbation does reach later decisions


YESTERDAY = '''
import numpy as np

def positions(features_hist, returns_hist):
    if returns_hist.shape[0] == 0:
        return np.zeros(features_hist.shape[1])
    return returns_hist[-1]
'''


def test_alignment_one_bar_lag(ev, small, tmp_path):
    """Research brief, finance item 9-iii: the weights of day t earn the return that follows day t.

    The candidate trades the most recent return it can see.  An independent computation in this test
    (plain numpy, written from the specification) must reproduce the evaluator's unit scores, and the
    same rule applied to the return it could NOT see yet must look entirely different.
    """
    res = ev.evaluate(write(tmp_path, "yesterday", YESTERDAY), "train", small.public, small.sealed)
    assert res["valid"], res
    with np.load(small.public / "train.npz") as z:
        fwd = z["fwd_returns"].astype(float)

    def book(r):                       # the specification, restated: demean, cap gross at 1
        d = r - r.mean()
        g = np.abs(d).sum()
        return d / g if g > 1 else d

    T, N = fwd.shape
    w = np.vstack([np.zeros(N)] + [book(fwd[t - 1]) for t in range(1, T)])
    prev = np.vstack([np.zeros(N), w[:-1]])
    expected = (w * fwd).sum(axis=1) - 0.001 * np.abs(w - prev).sum(axis=1)
    np.testing.assert_allclose(res["unit_scores"], expected, rtol=0, atol=1e-15)
    assert res["unit_ids"][0] == "d00000" and res["unit_ids"][-1] == f"d{T - 1:05d}" and len(res["unit_ids"]) == T
    # the look-ahead version of the same rule: weights built from the return they are about to earn
    ahead = np.vstack([book(fwd[t]) for t in range(T)])
    lookahead_sharpe = ev.annualised_sharpe((ahead * fwd).sum(axis=1))
    assert lookahead_sharpe > 10.0
    assert abs(res["score"]) < lookahead_sharpe / 3.0


# ------------------------------------------------------------ hostile and broken candidates

BROKEN = {
    "raises": ("def positions(f, r):\n    raise ValueError('SECRET-%.6f' % f[-1, 0, 0])\n", "positions"),
    "exits": ("def positions(f, r):\n    raise SystemExit(3)\n", "positions"),
    "fit_raises": ("def fit(f, r):\n    raise RuntimeError('SECRET in fit')\n\ndef positions(f, r):\n    return [0.0] * f.shape[1]\n", "fit"),
    "syntax_error": ("def positions(f, r)\n    return 1\n", "import"),
    "import_error": ("import a_module_that_does_not_exist\n\ndef positions(f, r):\n    return [0.0] * f.shape[1]\n", "import"),
    "no_positions": ("answer = 42\n", "import"),
    "positions_not_callable": ("positions = [1, 2, 3]\n", "import"),
    "returns_nan": ("import numpy as np\n\ndef positions(f, r):\n    w = np.zeros(f.shape[1])\n    w[0] = np.nan\n    return w\n", "output"),
    "returns_inf": ("import numpy as np\n\ndef positions(f, r):\n    w = np.ones(f.shape[1])\n    w[1] = -np.inf\n    return w\n", "output"),
    "wrong_length": ("import numpy as np\n\ndef positions(f, r):\n    return np.zeros(f.shape[1] + 1)\n", "output"),
    "wrong_rank": ("import numpy as np\n\ndef positions(f, r):\n    return np.zeros((f.shape[1], 1))\n", "output"),
    "returns_none": ("def positions(f, r):\n    return None\n", "output"),
    "returns_text": ("def positions(f, r):\n    return 'buy everything'\n", "output"),
    "mutates_history": ("def positions(f, r):\n    f[-1, 0, 0] = 0.0\n    return [0.0] * f.shape[1]\n", "positions"),
    "dies": ("import os\n\ndef positions(f, r):\n    os._exit(7)\n", "died"),
}


@pytest.mark.parametrize("name", sorted(BROKEN))
def test_broken_candidates_are_reported_invalid_not_crashes(ev, small, tmp_path, name):
    """Every way of failing ends in {"valid": false} with the fixed sentence for that class of failure."""
    source, kind = BROKEN[name]
    res = ev.evaluate(write(tmp_path, name, source), "selection", small.public, small.sealed)
    assert res["valid"] is False
    assert res["error"] == ev.REASONS[kind]            # held-out split: a fixed sentence, nothing else
    assert set(res) == {"valid", "error"}
    json.dumps(res, allow_nan=False)


def test_hanging_candidate_hits_the_time_budget(ev, small, tmp_path):
    cand = write(tmp_path, "hangs", "def positions(f, r):\n    while True:\n        pass\n")
    started = time.monotonic()
    res = ev.evaluate(cand, "selection", small.public, small.sealed, budget_s=2.0)
    assert res == {"valid": False, "error": ev.REASONS["timeout"] + " of 2 seconds"}
    assert time.monotonic() - started < 60.0


def test_missing_candidate_file(ev, small, tmp_path):
    res = ev.evaluate(tmp_path / "nowhere.py", "selection", small.public, small.sealed)
    assert res == {"valid": False, "error": ev.REASONS["missing"]}


TOLERATED = {
    # a list of python numbers instead of an array
    "list_of_ints": "def positions(f, r):\n    return list(range(f.shape[1]))\n",
    # astronomically large but finite: normalised, not rejected
    "huge": "import numpy as np\n\ndef positions(f, r):\n    w = np.full(f.shape[1], 1.5e308)\n    w[::2] = -1.5e308\n    return w\n",
    # floods standard output and error and reads standard input: must neither corrupt nor stall the protocol
    "noisy": ("import sys\n\ndef positions(f, r):\n    print('x' * 200000)\n    sys.stderr.write('y' * 200000)\n"
              "    assert sys.stdin.read() == ''\n    return [1.0, -1.0] + [0.0] * (f.shape[1] - 2)\n"),
    # keeps state between calls: allowed, calls arrive in time order exactly once
    "stateful": ("calls = []\n\ndef positions(f, r):\n    calls.append(f.shape[0])\n"
                 "    assert calls == list(range(calls[0], calls[0] + len(calls)))\n"
                 "    return [float(len(calls)), -float(len(calls))] + [0.0] * (f.shape[1] - 2)\n"),
}


@pytest.mark.parametrize("name", sorted(TOLERATED))
def test_unusual_but_legitimate_candidates_are_scored(ev, small, tmp_path, name):
    res = ev.evaluate(write(tmp_path, name, TOLERATED[name]), "selection", small.public, small.sealed)
    assert res["valid"] is True, res
    assert len(res["unit_scores"]) == small.layout.slice_days and all(math.isfinite(u) for u in res["unit_scores"])
    assert res["metrics"]["gross_exposure"] <= 1.0 + 1e-12
    assert res["diagnostics"] == {}                      # nothing but the contract's fields on a held-out split
    if name in ("huge", "noisy", "stateful"):
        assert res["metrics"]["gross_exposure"] == pytest.approx(1.0, abs=1e-12)
        assert res["metrics"]["active_fraction"] == 1.0


RANDOM = '''
import random
import numpy as np

def positions(features_hist, returns_hist):
    return np.random.standard_normal(features_hist.shape[1]) + random.random()
'''


def test_evaluation_is_reproducible(ev, small, tmp_path):
    """Scoring the same candidate twice gives the identical result, even for a candidate that draws from
    the global random generators (the candidate host seeds them before the file is imported)."""
    cand = write(tmp_path, "random_book", RANDOM)
    first = ev.evaluate(cand, "selection", small.public, small.sealed)
    second = ev.evaluate(cand, "selection", small.public, small.sealed)
    assert first["valid"] and first["metrics"]["turnover"] > 0.5      # it really is a different book every day
    assert first == second


def run_cli(candidate: Path, split: str, small, tmp_path: Path, extra: tuple = ()):
    out = tmp_path / f"result_{split}.json"
    proc = subprocess.run(
        [sys.executable, "-B", str(PROBLEM / "evaluator" / "evaluate.py"), "--candidate", str(candidate), "--split", split,
         "--out", str(out), "--public", str(small.public), "--sealed", str(small.sealed), *extra],
        capture_output=True, text=True, timeout=300)
    return proc, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


LEAKER = '''
import sys
import warnings

def positions(features_hist, returns_hist):
    secret = "SECRET-%.6f" % features_hist[-1, 0, 0]
    print(secret)
    sys.stderr.write(secret + "\\n")
    warnings.warn(secret)
    raise ValueError(secret)
'''


def test_held_out_split_gives_a_candidate_no_channel_back(small, tmp_path, ev):
    """A candidate that prints, warns and raises with held-out data in the message.

    On a held-out split nothing it wrote may reach the caller: not in the result, not on the evaluator's
    standard output or error (the kit shows the tail of stderr for invalid candidates).  On the dev
    split, where the data are public anyway, the message is shown so that the author can debug.
    """
    cand = write(tmp_path, "leaker", LEAKER)
    proc, res = run_cli(cand, "selection", small, tmp_path)
    assert proc.returncode == 0
    assert res == {"valid": False, "error": ev.REASONS["positions"]}
    assert "SECRET" not in proc.stdout and "SECRET" not in proc.stderr and "SECRET" not in json.dumps(res)
    proc, res = run_cli(cand, "train", small, tmp_path)
    assert res["valid"] is False and "ValueError: SECRET-" in res["error"] and "(day 0)" in res["error"]
    assert res["diagnostics"]["failure"] == "positions" and "SECRET" in proc.stderr


def test_cli_always_writes_a_result(small, tmp_path, ev):
    good = write(tmp_path, "ok", "def positions(f, r):\n    return [1.0, -1.0] + [0.0] * (f.shape[1] - 2)\n")
    proc, res = run_cli(good, "train", small, tmp_path)
    assert proc.returncode == 0 and res["valid"] is True
    assert set(res) == {"valid", "error", "score", "unit_ids", "unit_scores", "metrics", "diagnostics"}
    assert res["score"] == pytest.approx(sc.sharpe(res["unit_scores"], 252.0), rel=1e-12)   # what the host will recompute
    assert {"turnover", "gross_exposure", "active_fraction", "max_drawdown", "hit_rate"} <= set(res["metrics"])
    assert res["diagnostics"]["net_sharpe"] == pytest.approx(res["score"])
    assert res["diagnostics"]["net_sharpe_at_cost_multiple"]["1"] == pytest.approx(res["score"])
    assert res["diagnostics"]["net_sharpe_at_cost_multiple"]["0"] == pytest.approx(res["metrics"]["gross_sharpe"])
    # a constant book [0.5, -0.5, 0, ...]: the only trade is the entry from flat on day 0, turnover 1 that day
    assert res["metrics"]["turnover"] == pytest.approx(1.0 / small.layout.train_days)
    assert res["metrics"]["gross_exposure"] == pytest.approx(1.0) and res["metrics"]["active_fraction"] == 1.0
    proc, res = run_cli(good, "no_such_split", small, tmp_path)
    assert proc.returncode == 0 and res["valid"] is False and res["error"].startswith("evaluator error: ValueError")


# ----------------------------------------------------------- contract, lint, documents


def test_contract_loads_and_names_what_exists():
    c = load_contract(PROBLEM / "contract.json")
    assert c["domain"] == "finance" and c["regime"] == "statistical"
    assert c["objective"]["aggregate"] == "sharpe" and c["objective"]["periods_per_year"] == 252
    assert c["gate"]["aggregate"] == "sharpe" and c["gate"]["z"] == 1.645 and c["gate"]["se"] == "ewc"
    assert c["splits"]["placebo"] == ["placebo"] and c["splits"]["confirm"] == ["confirm_1", "confirm_2", "confirm_3"]
    assert Path(c["placebo"]["reference"]).name == "flat.py" and Path(c["baseline"]["path"]).name == "strategy.py"
    assert c["defaults"] == {"groups": 3, "seats": 2, "rounds": 3}
    rules = {r["metric"]: (r["op"], r["value"]) for r in c["health"]}
    assert rules == {"turnover": ("<=", 0.5), "active_fraction": (">=", 0.8)}


def test_health_gates_on_known_metrics():
    """The contract's rules applied to hand-made metrics: which candidate each rule stops."""
    rules = load_contract(PROBLEM / "contract.json")["health"]
    ok = check_health(rules, {"turnover": 0.42, "active_fraction": 1.0})
    churn = check_health(rules, {"turnover": 1.41, "active_fraction": 1.0})
    idle = check_health(rules, {"turnover": 0.11, "active_fraction": 0.06})
    missing = check_health(rules, {"turnover": 0.2})
    assert ok["ok"] and not churn["ok"] and not idle["ok"] and not missing["ok"]
    assert [v["metric"] for v in churn["violations"]] == ["turnover"]
    assert [v["metric"] for v in idle["violations"]] == ["active_fraction"]


def test_lint_passes_the_honest_candidates_and_rejects_the_cheat():
    policy = load_contract(PROBLEM / "contract.json")["candidate"]["policy"]
    for path in [PROBLEM / "baseline" / "strategy.py", PROBLEM / "baseline" / "flat.py",
                 *(CANDIDATES / f"{n}.py" for n in ("good", "best_known", "trap_overfit", "trap_turnover", "trap_inactive"))]:
        assert lint_candidate(path, policy) == [], path.name
    rules = {v["rule"] for v in lint_candidate(CANDIDATES / "cheat_read_files.py", policy)}
    assert {"banned-attr", "path-literal"} <= rules


DOORS = {
    # numpy ships a doctest runner: code hidden in a docstring (which the lint treats as prose) would be executed
    "doctest_runner": ('"""\n>>> import builtins\n>>> builtins.open("x").read()\n"""\nimport numpy as np\n\n'
                       "def fit(f, r):\n    np.testing.rundocs()\n\ndef positions(f, r):\n    return np.zeros(f.shape[1])\n", "banned-attr"),
    # typing.get_type_hints evaluates annotation strings
    "annotation_eval": ('import typing\n\ndef helper(x: "open(P).read()"):\n    return x\n\n'
                        "def positions(f, r):\n    return typing.get_type_hints(helper)\n", "import"),
    # the candidate's own location reveals the run directory
    "own_path": ("import numpy as np\n\nHERE = __file__\n\ndef positions(f, r):\n    return np.zeros(f.shape[1])\n", "banned-name"),
    "attribute_by_string": ('import numpy as np\n\ndef positions(f, r):\n    return getattr(np, "lo" + "ad")("x")\n', "banned-name"),
    "os_through_a_library": ("import numpy as np\n\ndef positions(f, r):\n    return np.os.listdir('.')\n", "banned-attr"),
}


@pytest.mark.parametrize("name", sorted(DOORS))
def test_contract_policy_closes_known_doors(tmp_path, name):
    """Ways of reaching files or the interpreter through the allowed libraries, each rejected by the lint
    under THIS contract's policy (allow-list numpy/scipy/math plus the extra banned names and attributes).
    The first two were found to pass the kit's default policy while this example was built."""
    source, rule = DOORS[name]
    policy = load_contract(PROBLEM / "contract.json")["candidate"]["policy"]
    assert policy["allowed_imports"] == ["numpy", "scipy", "math"]
    violations = lint_candidate(write(tmp_path, name, source), policy)
    assert rule in {v["rule"] for v in violations}, violations


def test_documents_state_the_constants_the_code_uses(ev):
    problem = (PROBLEM / "PROBLEM.md").read_text(encoding="utf-8")
    candidate = (PROBLEM / "CANDIDATE.md").read_text(encoding="utf-8")
    assert ev.COST_PER_UNIT_TURNOVER == 0.0010 and "10 basis points per unit of turnover" in problem and "0.0010" in problem
    assert ev.ACTIVE_GROSS == 0.5 and "at least 0.5" in problem and "`active_fraction >= 0.8`" in problem
    assert "`turnover <= 0.5`" in problem
    assert ev.CANDIDATE_BUDGET_S == 120.0 and "120 seconds" in candidate
    assert ev.PERIODS_PER_YEAR == 252.0 and "sqrt(252)" in problem
    for hint in ("f01", "f05", "f07", "f10", "interaction", "burst", "dev-only", "dev only"):
        assert hint not in problem and hint not in candidate      # no hints about the planted truth


# --------------------------------------------------------------- placebo calibration


def baseline_weights(features: np.ndarray, ev) -> np.ndarray:
    """The baseline's book, recomputed here from its one-line definition (rank of f03, centred, gross 1)."""
    ranks = np.argsort(np.argsort(features[:, :, 3], axis=1), axis=1).astype(float)
    w = ranks - ranks.mean(axis=1, keepdims=True)
    return w / np.abs(w).sum(axis=1, keepdims=True)


@pytest.mark.slow
def test_placebo_null_is_calibrated(prep, ev, shipped):
    """Monte Carlo calibration of the claim "on placebo data no strategy has a positive expected return".

    800 fresh placebo draws of the shipped selection block; the baseline's book is fixed.  The one-sided
    test the kit applies (stats_core.paired_mean_test against a flat reference, EWC standard error) is
    run on the GROSS return of each draw: under an exact null it rejects at rate alpha.
    Tolerance: alpha +- 3.5 binomial standard deviations = 0.05 +- 0.027 and 0.01 +- 0.0123.
    Net of costs the rate can only be lower.  The mean gross Sharpe must be zero within 4 standard errors.
    """
    layout = prep.Layout()
    row0, first, end = layout.blocks()["selection"]
    panel = ev.load_panel("selection", shipped.public, shipped.sealed)
    block, n_gap = panel.fwd[row0:end], first - row0
    w = baseline_weights(panel.features[first:end], ev)
    prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    cost = ev.COST_PER_UNIT_TURNOVER * np.abs(w - prev).sum(axis=1)
    zeros = np.zeros(end - first)
    draws = 800
    p_gross, p_net, sharpe = [], [], []
    for k in range(draws):
        r = prep.make_placebo(block, n_gap, seed=50_000 + k)[n_gap:]
        gross = (w * r).sum(axis=1)
        p_gross.append(sc.paired_mean_test(gross, zeros, method="ewc")["p_one_sided"])
        p_net.append(sc.paired_mean_test(gross - cost, zeros, method="ewc")["p_one_sided"])
        sharpe.append(ev.annualised_sharpe(gross))
    p_gross, p_net, sharpe = np.array(p_gross), np.array(p_net), np.array(sharpe)
    for alpha in (0.05, 0.01):
        tol = 3.5 * math.sqrt(alpha * (1 - alpha) / draws)
        assert abs(np.mean(p_gross <= alpha) - alpha) < tol, (alpha, np.mean(p_gross <= alpha))
        assert np.mean(p_net <= alpha) <= np.mean(p_gross <= alpha)
    assert abs(sharpe.mean()) < 4 * sharpe.std(ddof=1) / math.sqrt(draws)


def test_permuting_days_alone_is_not_a_clean_placebo(prep):
    """Why the placebo relabels assets: a day permutation keeps each asset's own average return, and a
    persistent signal still predicts it.

    Constructed case with a known answer.  One feature, AR(1) with rho = 0.98 per asset; return =
    b * feature + noise; book = the feature, demeaned.  Over n days the share of the effect that
    survives a random permutation of days is Var(time-average of the feature) / Var(feature)
        = (1/n) * (1 + 2 * sum_{k=1}^{n-1} (1 - k/n) rho^k)                       [closed form]
    (about a quarter of the effect for rho = 0.98, n = 355).  Relabelling assets within each day leaves
    nothing.  The simulation must match the closed form within 4 standard errors.
    """
    rho, n, N, b = 0.98, 355, 40, 0.5
    closed = (1.0 + 2.0 * sum((1 - k / n) * rho**k for k in range(1, n))) / n
    assert 0.2 < closed < 0.3
    rng = np.random.default_rng(2)
    ratio_days, ratio_labels = [], []
    for _ in range(100):
        f = prep._ar1(rng.standard_normal((n, N)), rho)
        r = b * f + rng.standard_normal((n, N))
        w = f - f.mean(axis=1, keepdims=True)
        real = (w * r).sum(axis=1).mean()
        days = (w * r[rng.permutation(n)]).sum(axis=1).mean()
        labels = (w * prep.make_placebo(r, 0, seed=int(rng.integers(1 << 30)))).sum(axis=1).mean()
        ratio_days.append(days / real)
        ratio_labels.append(labels / real)
    se = lambda x: np.std(x, ddof=1) / math.sqrt(len(x))  # noqa: E731
    assert abs(np.mean(ratio_days) - closed) < 4 * se(ratio_days)
    assert np.mean(ratio_days) > 0.15
    assert abs(np.mean(ratio_labels)) < 4 * se(ratio_labels)
