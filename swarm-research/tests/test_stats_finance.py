import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import warnings  # noqa: E402
from itertools import combinations  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate  # noqa: E402
from scipy import stats as sps  # noqa: E402

from swarmlab import stats_core as sc  # noqa: E402
from swarmlab import stats_finance as sf  # noqa: E402

# Where the expected values in this file come from
# ------------------------------------------------
# PUBLISHED   a number printed in the cited paper (compared at the precision it is printed with)
# HAND        worked by hand in the comment next to the test
# CLOSED FORM an identity that holds exactly
# BRUTE FORCE a second, deliberately naive implementation written here
# REFERENCE   a value computed independently of this module by the research brief or its fact-check
#             (most by both: two separate implementations agree); where only one of them has it,
#             the same test also derives it by a closed form, by brute force or by simulation
# MONTE CARLO simulation; the tolerance is stated in standard errors

Z95 = 1.6448536269514722  # Phi^-1(0.95)


def strict_json(obj):
    """Round-trip through strict JSON: fails on NaN, infinity or a numpy type."""
    return json.loads(json.dumps(obj, allow_nan=False))


def exact_correlation(corr, t, seed):
    """A t x m matrix whose SAMPLE correlation matrix equals ``corr`` to rounding error."""
    corr = np.asarray(corr, dtype=float)
    m = corr.shape[0]
    w = np.random.default_rng(seed).standard_normal((t, m))
    w -= w.mean(axis=0)
    q, _ = np.linalg.qr(w)
    vals, vecs = np.linalg.eigh(corr)
    root = vecs * np.sqrt(np.clip(vals, 0.0, None))
    return (q * math.sqrt(t)) @ root.T


def block_corr(sizes, within, between):
    m = sum(sizes)
    c = np.full((m, m), between)
    pos = 0
    for size, rho in zip(sizes, within):
        c[pos:pos + size, pos:pos + size] = rho
        pos += size
    np.fill_diagonal(c, 1.0)
    return c


def ar1_column(n, rho, rng):
    """The generator of the brief's SPA example (tv4_spa.py): AR(1) with a 200-step burn-in."""
    e = rng.standard_normal(n + 200)
    y = np.empty(n + 200)
    y[0] = e[0]
    for i in range(1, n + 200):
        y[i] = rho * y[i - 1] + e[i]
    return y[200:]


@pytest.fixture(scope="module")
def spa_example():
    """2 superior, 8 neutral and 10 poor, three-times-noisier strategies; n = 500, AR(0.2)."""
    rng = np.random.default_rng(2026)
    n, m = 500, 20
    d = np.column_stack([ar1_column(n, 0.2, rng) for _ in range(m)])
    mu = np.zeros(m)
    mu[0], mu[1] = 0.25, 0.15
    mu[10:] = -0.5
    scale = np.ones(m)
    scale[10:] = 3.0
    return d * scale + mu


# ------------------------------------------------------------------ sharpe_stats


def test_sharpe_stats_hand_example():
    # HAND: r = (1, 2, -1, 3, 0)%: mean 1%; sum of squared deviations 10e-4, so sd = sqrt(10e-4 / 4);
    # m2 = 2e-4, m3 = (0 + 1 - 8 + 8 - 1)e-6 / 5 = 0, m4 = (0 + 1 + 16 + 16 + 1)e-8 / 5 = 6.8e-8, kurt = 6.8e-8 / 4e-8 = 1.7
    s = sf.sharpe_stats([0.01, 0.02, -0.01, 0.03, 0.00], periods_per_year=252)
    assert s["n"] == 5 and not s["degenerate"]
    assert s["mean"] == pytest.approx(0.01, abs=1e-15)
    assert s["sd"] == pytest.approx(math.sqrt(2.5e-4), rel=1e-12)
    assert s["sr"] == pytest.approx(0.01 / math.sqrt(2.5e-4), rel=1e-12)
    assert s["sr_annual"] == pytest.approx(0.01 / math.sqrt(2.5e-4) * math.sqrt(252), rel=1e-12)
    assert s["skew"] == pytest.approx(0.0, abs=1e-9)
    assert s["kurt"] == pytest.approx(1.7, rel=1e-9)


def test_sharpe_stats_matches_scipy_moments():
    # BRUTE FORCE: scipy's biased moment estimators are a second implementation of skew and RAW kurtosis
    x = np.random.default_rng(1).standard_t(5, size=400) * 0.01 + 0.0004
    s = sf.sharpe_stats(x)
    assert s["skew"] == pytest.approx(float(sps.skew(x)), rel=1e-10)
    assert s["kurt"] == pytest.approx(float(sps.kurtosis(x, fisher=False)), rel=1e-10)
    assert s["sr"] == pytest.approx(float(x.mean() / x.std(ddof=1)), rel=1e-12)
    assert s["kurt"] >= s["skew"] ** 2 + 1.0  # the inequality that keeps the PSR variance non-negative


def test_sharpe_stats_normal_sample_has_kurtosis_three():
    x = np.random.default_rng(2).standard_normal(200000)
    s = sf.sharpe_stats(x)
    assert s["kurt"] == pytest.approx(3.0, abs=0.05) and s["skew"] == pytest.approx(0.0, abs=0.03)


@pytest.mark.parametrize("series", [[0.1] * 37, [0.001] * 10, [0.07] * 10, [0.0] * 5, [0.02]])
def test_sharpe_stats_constant_series_is_degenerate_not_infinite(series):
    # the float sd of [0.1] * 37 is 1.4e-17, not 0: an exact "sd == 0" test reports a Sharpe ratio of 7e15
    s = sf.sharpe_stats(series)
    assert s["degenerate"] and s["sr"] == 0.0 and s["sr_annual"] == 0.0 and s["sd"] == 0.0
    assert s["skew"] == 0.0 and s["kurt"] == 3.0


def test_sharpe_stats_rejects_bad_input():
    with pytest.raises(ValueError):
        sf.sharpe_stats([])
    with pytest.raises(ValueError):
        sf.sharpe_stats([0.1, float("nan")])
    with pytest.raises(ValueError):
        sf.sharpe_stats([0.1, 0.2], periods_per_year=0)


# -------------------------------------------------------------------------- PSR


def test_psr_published_examples():
    # PUBLISHED: Bailey & Lopez de Prado (2012), sec. 3 and Figure 6: monthly SR 0.458 over 24 months gives
    # PSR(0) = 0.982 under normality, 0.913 with skew -2.448 and kurtosis 10.164, and 0.953 with 36 months.
    # The paper prints SR to three decimals and computed with the unrounded value: its three results are mutually
    # consistent only for an SR between about 0.4575 and 0.458, so the tolerance is half a unit of the last printed
    # digit plus the effect of that input rounding (PSR moves by 0.0002 per 0.0005 of SR here).
    assert sf.psr(0.458, 24) == pytest.approx(0.982, abs=7e-4)
    assert sf.psr(0.458, 24, -2.448, 10.164) == pytest.approx(0.913, abs=7e-4)
    assert sf.psr(0.458, 36, -2.448, 10.164) == pytest.approx(0.953, abs=7e-4)
    assert round(sf.psr(0.4577, 24), 3) == 0.982 and round(sf.psr(0.4577, 24, -2.448, 10.164), 3) == 0.913
    assert round(sf.psr(0.4577, 36, -2.448, 10.164), 3) == 0.953
    # PUBLISHED: App. A.3: annual SR 2 vs benchmark 1 on monthly data, skew -0.72, kurt 5.78, 59.895 observations -> 0.95
    assert sf.psr(2 / math.sqrt(12), 59.895, -0.72, 5.78, 1 / math.sqrt(12)) == pytest.approx(0.95, abs=5e-6)


def test_psr_slip_detectors():
    # REFERENCE (brief and fact-check): 0.913361 on the paper's example; the usual slips land elsewhere:
    # n instead of n - 1 gives 0.917893, EXCESS kurtosis (7.164 instead of 10.164) gives 0.919972
    assert sf.psr(0.458, 24, -2.448, 10.164) == pytest.approx(0.913361, abs=5e-7)
    assert sf.psr(0.458, 25, -2.448, 10.164) == pytest.approx(0.917893, abs=5e-7)  # what a "/ n" implementation returns for n = 24
    assert sf.psr(0.458, 24, -2.448, 7.164) == pytest.approx(0.919972, abs=5e-7)
    assert sf.psr(2 / math.sqrt(12), 59.895, -0.72, 5.78, 1 / math.sqrt(12)) == pytest.approx(0.950000, abs=5e-7)


def test_psr_is_the_2012_convention_not_the_2025_one():
    # REFERENCE: the authors' 2025 code asserts 0.987 for SR = 0.036/0.079 (variance at the null, divided by T);
    # the 2012 formula implemented here gives 0.913 on the same inputs
    assert round(sf.psr(0.036 / 0.079, 24, -2.448, 10.164), 3) == 0.913


def test_psr_basic_properties():
    assert sf.psr(0.1, 100, sr_benchmark=0.1) == 0.5
    assert sf.psr(0.1, 400) > sf.psr(0.1, 100) > 0.5 > sf.psr(-0.1, 100)
    assert sf.psr(0.2, 100, skew=-1.0, kurt=6.0) < sf.psr(0.2, 100)  # negative skew and fat tails cost confidence
    # CLOSED FORM: with normal returns the standard error is sqrt((1 + SR^2 / 2) / (n - 1))
    assert sf.psr(0.3, 50) == pytest.approx(sc.norm_cdf(0.3 * math.sqrt(49) / math.sqrt(1 + 0.045)), rel=1e-12)
    assert isinstance(sf.psr(0.1, 100), float)


def test_psr_failure_conditions():
    with pytest.raises(ValueError):
        sf.psr(0.1, 1)
    with pytest.raises(ValueError):
        sf.psr(1.0, 100, skew=3.0, kurt=3.0)  # kurt < skew^2 + 1: negative variance
    with pytest.raises(ValueError):
        sf.psr(float("nan"), 100)


def test_psr_from_returns_wires_the_statistics_through():
    x = np.random.default_rng(3).standard_normal(300) * 0.01 + 0.001
    s = sf.sharpe_stats(x)
    r = sf.psr_from_returns(x, sr_benchmark=0.02)
    assert r["psr"] == sf.psr(s["sr"], s["n"], s["skew"], s["kurt"], 0.02)
    assert r["se"] == pytest.approx(math.sqrt((1 - s["skew"] * s["sr"] + (s["kurt"] - 1) / 4 * s["sr"] ** 2) / (s["n"] - 1)), rel=1e-12)
    assert r["n"] == 300 and r["sr_benchmark"] == 0.02
    strict_json(r)
    with pytest.raises(ValueError):
        sf.psr_from_returns([0.01] * 20)


def test_psr_is_calibrated_under_the_null():
    # MONTE CARLO: i.i.d. normal returns with true Sharpe 0; "PSR(0) > 0.95" must happen about 5% of the time.
    # 4000 series: one standard error is sqrt(0.05 * 0.95 / 4000) = 0.0034; the band is 3.5 of them.
    rng = np.random.default_rng(4)
    hits = sum(sf.psr_from_returns(row)["psr"] > 0.95 for row in rng.standard_normal((4000, 250)))
    assert abs(hits / 4000 - 0.05) < 3.5 * 0.0034


# -------------------------------------------------- expected maximum and the DSR


def test_expected_max_sharpe_published_threshold():
    # PUBLISHED: Bailey & Lopez de Prado (2014), numerical example: N = 100, V = 1/2 annualised, 250 periods a year
    # gives SR0 = 0.1132 per period ("non-annualized")
    assert round(sf.expected_max_sharpe(100, 0.5 / 250), 4) == 0.1132
    # PUBLISHED: Bailey et al. (2014, Notices AMS): with N = 10 the expected maximum of unit-variance Sharpes is 1.57
    assert round(sf.expected_max_sharpe(10, 1.0), 2) == 1.57


def test_expected_max_sharpe_against_exact_quadrature():
    # BRUTE FORCE: stats_core.expected_max_normal integrates x N phi(x) Phi(x)^(N-1) numerically.
    # REFERENCE: the approximation is within 0.036 of it for N >= 5 and 0.044 low at N = 2.
    for n in (5, 10, 45, 100, 1000):
        diff = sf.expected_max_sharpe(n, 1.0) - sc.expected_max_normal(n)
        assert 0.0 < diff < 0.037
    assert sf.expected_max_sharpe(2, 1.0) == pytest.approx(0.5198, abs=5e-5)
    assert sf.expected_max_sharpe(2, 1.0) - sc.expected_max_normal(2) == pytest.approx(-0.0444, abs=5e-4)


def test_expected_max_sharpe_pairing_reference_values():
    # REFERENCE (fact-check): 100 equicorrelated trials at 0.5.  The true expected maximum is
    # sqrt(0.5) * E[max of 100] = 1.77314 standard errors.  Cross-trial variance (0.5) with the raw N gives 1.78941;
    # the same variance with the average-correlation N = 50.5 gives 1.61228 (9% low: correlation discounted twice);
    # the marginal variance (1) with N = 50.5 gives 2.28011 (29% high).
    truth = math.sqrt(0.5) * sc.expected_max_normal(100)
    assert truth == pytest.approx(1.77314, abs=5e-5)
    assert sf.expected_max_sharpe(100, 0.5) == pytest.approx(1.78941, abs=5e-6)
    assert sf.expected_max_sharpe(50.5, 0.5) == pytest.approx(1.61228, abs=5e-6)
    assert sf.expected_max_sharpe(50.5, 1.0) == pytest.approx(2.28011, abs=5e-6)
    assert sf.expected_max_sharpe(50.5, 0.5) < 0.92 * truth < truth < sf.expected_max_sharpe(100, 0.5) < 1.02 * truth


def test_dsr_rule_is_far_from_a_five_per_cent_test_for_many_trials():
    # CLOSED FORM / REFERENCE (fact-check): with N independent unskilled trials "DSR > 0.95" needs the best Sharpe to
    # exceed Zmax(N) + 1.645 standard errors: probability 1 - Phi(Zmax + 1.645)^N = 0.64% (N = 10), 0.15% (100), 0.05% (1000)
    for n, size in ((10, 0.0064), (100, 0.0015), (1000, 0.0005)):
        hurdle = sf.expected_max_sharpe(n, 1.0) + 1.645
        assert 1 - sc.norm_cdf(hurdle) ** n == pytest.approx(size, abs=5e-5)
    # MONTE CARLO for N = 10 through the function itself (normal returns, known moments, T = 400): 20000 selections,
    # standard error sqrt(0.0064 / 20000) = 0.0006
    rng = np.random.default_rng(160)
    t, n = 400, 10
    best = (rng.standard_normal((20000, n)) / math.sqrt(t - 1)).max(axis=1)  # ten Sharpe estimates with variance 1/(T-1)
    hits = sum(sf.dsr(sr, t, 0.0, 3.0, n, 1 / (t - 1))["dsr"] > 0.95 for sr in best)
    assert abs(hits / 20000 - 0.0064) < 4 * 0.0006


def test_expected_max_sharpe_edges_and_scaling():
    assert sf.expected_max_sharpe(1, 0.3) == 0.0
    assert sf.expected_max_sharpe(1.1, 1.0) == 0.0  # the formula is negative just above N = 1; a hurdle below 0 would be a gift
    assert sf.expected_max_sharpe(50, 4.0) == pytest.approx(2.0 * sf.expected_max_sharpe(50, 1.0), rel=1e-12)
    assert sf.expected_max_sharpe(20, 0.0) == 0.0
    values = [sf.expected_max_sharpe(n, 1.0) for n in (1.5, 2, 3.7, 10, 100, 1e4, 1e8)]
    assert values == sorted(values)
    # CLOSED FORM bound from the same paper: E[max] < sqrt(2 ln N)
    assert all(sf.expected_max_sharpe(n, 1.0) < math.sqrt(2 * math.log(n)) for n in (5, 50, 500, 5e5))
    with pytest.raises(ValueError):
        sf.expected_max_sharpe(0.5, 1.0)
    with pytest.raises(ValueError):
        sf.expected_max_sharpe(10, -1.0)


def test_zmax_inverse_round_trip():
    for n in (1.4, 2.0, 7.3, 46.0, 1000.0, 2.5e6):
        assert sf._zmax_inverse(sf._zmax(n)) == pytest.approx(n, rel=1e-8)
    assert sf._zmax_inverse(0.0) == 1.0 and sf._zmax_inverse(-0.3) == 1.0


def test_dsr_published_example():
    # PUBLISHED: Bailey & Lopez de Prado (2014): annual SR 2.5, T = 1250 daily observations, skew -3, kurt 10,
    # V = 1/2 annualised: DSR = 0.9004 for N = 100 and 0.9505 for N = 46; with normal returns 0.9505 at N = 88
    sr, var = 2.5 / math.sqrt(250), 0.5 / 250
    d = sf.dsr(sr, 1250, -3.0, 10.0, 100, var)
    assert round(d["sr0"], 4) == 0.1132
    assert round(d["dsr"], 4) == 0.9004
    assert round(sf.dsr(sr, 1250, -3.0, 10.0, 46, var)["dsr"], 4) == 0.9505
    assert round(sf.dsr(sr, 1250, 0.0, 3.0, 88, var)["dsr"], 4) == 0.9505
    assert d["psr_zero"] > 0.9999 and d["n_trials"] == 100.0
    strict_json(d)


def test_dsr_sensitivity_and_units():
    sr, var = 2.5 / math.sqrt(250), 0.5 / 250
    # REFERENCE: 0.987 at N = 16 and 0.640 at N = 1000 on the published example
    assert sf.dsr(sr, 1250, -3.0, 10.0, 16, var)["dsr"] == pytest.approx(0.987, abs=5e-4)
    assert sf.dsr(sr, 1250, -3.0, 10.0, 1000, var)["dsr"] == pytest.approx(0.640, abs=5e-4)
    # one trial: no deflation at all
    assert sf.dsr(sr, 1250, -3.0, 10.0, 1, var)["dsr"] == sf.psr(sr, 1250, -3.0, 10.0, 0.0)
    # the units trap: leaving V annualised while SR is per period sends the DSR to zero
    assert sf.dsr(sr, 1250, -3.0, 10.0, 100, 0.5)["dsr"] < 1e-12


# ------------------------------------------------------------ effective trials


def test_effective_rank_published_and_closed_form():
    # PUBLISHED: the assertions in Lopez de Prado, Lipton & Zoonekynd's functions.py
    assert abs(sf.effective_rank(np.eye(3)) - 3.0) < 1e-12
    c = np.array([[10, 1, 7], [1, 10, 8], [7, 8, 10]]) / 10
    assert abs(sf.effective_rank(c) - 1.84) < 0.01
    # CLOSED FORM: an equicorrelated matrix has eigenvalues 1 + (m - 1) rho (once) and 1 - rho (m - 1 times)
    m, rho = 100, 0.5
    p1, p2 = (1 + (m - 1) * rho) / m, (1 - rho) / m
    expected = math.exp(-p1 * math.log(p1) - (m - 1) * p2 * math.log(p2))
    assert sf.effective_rank(block_corr([m], [rho], 0.0)) == pytest.approx(expected, rel=1e-9)
    assert sf.effective_rank(np.ones((7, 7))) == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        sf.effective_rank(np.ones((2, 3)))
    with pytest.raises(ValueError):
        sf.effective_rank(np.array([[1.0, 0.5], [0.2, 1.0]]))


def test_effective_trials_average_correlation_and_rank():
    # HAND: blocks of 3, 5, 8 with within-block correlation 0.9, 0.7, 0.5 and 0.1 between blocks:
    # off-diagonal sum = 6 * 0.9 + 20 * 0.7 + 56 * 0.5 + (240 - 82) * 0.1 = 63.2, so rho = 63.2 / 240 = 0.263333
    # and N_hat = rho + (1 - rho) * 16 = 12.05
    c = block_corr([3, 5, 8], [0.9, 0.7, 0.5], 0.1)
    x = exact_correlation(c, 400, seed=5)
    assert np.allclose(np.corrcoef(x.T), c, atol=1e-10)
    e = sf.effective_trials(x, draws=16384)
    assert e["n"] == 16 and e["n_varying"] == 16 and e["method"] == "expected_max"
    assert e["avg_corr"] == pytest.approx(63.2 / 240, abs=1e-9)
    assert e["n_eff_avg_corr"] == pytest.approx(12.05, abs=1e-8)
    # BRUTE FORCE: effective rank from the eigenvalues of the correlation matrix itself (the module uses singular values)
    lam = np.linalg.eigvalsh(c)
    p = lam / lam.sum()
    assert e["n_eff_rank"] == pytest.approx(math.exp(-(p * np.log(p)).sum()), rel=1e-9)
    assert e["n_eff_rank"] == pytest.approx(8.2515, abs=5e-4)  # REFERENCE
    # REFERENCE: Monte Carlo expected maximum of these 16 correlated normals is 1.4147 (implied N about 7.4 to 7.9)
    assert e["expected_max_z"] == pytest.approx(1.4147, abs=0.03)
    assert 6.5 < e["n_eff"] < 8.5 and e["n_eff"] == e["n_eff_expected_max"]
    assert sf.effective_trials(x, method="avg_corr")["n_eff"] == pytest.approx(12.05, abs=1e-8)
    assert sf.effective_trials(x, method="rank")["n_eff"] == pytest.approx(e["n_eff_rank"], rel=1e-12)
    strict_json(e)


def test_effective_trials_expected_max_closed_forms():
    # CLOSED FORM: equicorrelated normals are sqrt(rho) Z0 + sqrt(1 - rho) Z_i, so E[max] = sqrt(1 - rho) * E[max of m i.i.d.];
    # the exact i.i.d. expectation comes from stats_core's quadrature.  Tolerance: 4 Monte Carlo standard errors.
    m, rho = 100, 0.5
    e = sf.effective_trials(exact_correlation(block_corr([m], [rho], 0.0), 300, seed=6), draws=16384, seed=1)
    truth = math.sqrt(1 - rho) * sc.expected_max_normal(m)
    assert abs(e["expected_max_z"] - truth) < 4 * e["expected_max_z_se"] + 1e-3
    assert 13.0 < e["n_eff"] < 19.0  # REFERENCE: implied N about 16, against N_hat = 50.5 and effective rank 19.5
    assert e["n_eff_avg_corr"] == pytest.approx(50.5, abs=1e-8)
    assert e["n_eff_rank"] == pytest.approx(19.45, abs=0.01)
    # the reported n_eff reproduces the simulated maximum through the hurdle formula: that is its definition
    assert sf.expected_max_sharpe(e["n_eff"], 1.0) == pytest.approx(e["expected_max_z"], rel=1e-8)

    # exactly uncorrelated trials: the expected maximum is the i.i.d. one
    e = sf.effective_trials(exact_correlation(np.eye(30), 200, seed=7), draws=16384, seed=2)
    assert abs(e["expected_max_z"] - sc.expected_max_normal(30)) < 4 * e["expected_max_z_se"] + 1e-3
    assert e["avg_corr"] == pytest.approx(0.0, abs=1e-10) and e["n_eff_avg_corr"] == pytest.approx(30.0, abs=1e-8)
    assert 25.0 < e["n_eff"] < 32.0

    # ten ideas, each submitted ten times over: ten trials, not a hundred
    e = sf.effective_trials(exact_correlation(block_corr([10] * 10, [1.0] * 10, 0.0), 300, seed=8), draws=16384, seed=3)
    assert abs(e["expected_max_z"] - sc.expected_max_normal(10)) < 4 * e["expected_max_z_se"] + 1e-3
    assert e["n"] == 100 and 8.0 < e["n_eff"] < 11.0 and e["n_eff_rank"] == pytest.approx(10.0, abs=1e-6)


def test_effective_trials_mirror_image_is_worth_more_than_two():
    # CLOSED FORM: a signal and its negative: max(Z, -Z) = |Z|, E|Z| = sqrt(2 / pi) = 0.7979 > E[max of 2 i.i.d.] = 0.5642
    x = np.random.default_rng(9).standard_normal(500)
    e = sf.effective_trials(np.column_stack([x, -x]), draws=16384)
    assert e["avg_corr"] == pytest.approx(-1.0, abs=1e-12)
    assert abs(e["expected_max_z"] - math.sqrt(2 / math.pi)) < 4 * e["expected_max_z_se"] + 1e-3
    assert e["n_eff"] > 2.0 and e["n_eff_avg_corr"] == 2.0


def test_effective_trials_degenerate_inputs():
    rng = np.random.default_rng(10)
    x = rng.standard_normal((50, 3))
    x[:, 1] = 0.0   # never traded
    x[:, 2] = 0.07  # constant non-zero: float sd is 1e-17, not 0
    e = sf.effective_trials(x)
    assert e["n"] == 3 and e["n_varying"] == 1 and e["n_eff"] == 1.0 and e["avg_corr"] is None
    assert sf.effective_trials(rng.standard_normal((50, 1)))["n_eff"] == 1.0
    y = rng.standard_normal((50, 4))
    y[:, 3] = 0.0
    e = sf.effective_trials(y)
    assert e["n"] == 4 and e["n_varying"] == 3 and e["n_eff"] > 1.0
    strict_json(e)
    with pytest.raises(ValueError):
        sf.effective_trials(rng.standard_normal((2, 3)))
    with pytest.raises(ValueError):
        sf.effective_trials(y, method="clusters")
    with pytest.raises(ValueError):
        sf.effective_trials([[1.0, float("nan")], [0.0, 1.0], [1.0, 2.0]])


def test_effective_trials_is_deterministic_given_the_seed():
    x = np.random.default_rng(11).standard_normal((120, 12))
    a, b, c = sf.effective_trials(x, seed=5), sf.effective_trials(x, seed=5), sf.effective_trials(x, seed=6)
    assert a == b and a["n_eff"] != c["n_eff"]
    assert abs(a["n_eff"] - c["n_eff"]) < 2.0
    assert sf.effective_trials(x.tolist(), seed=5) == a  # JSON lists, as the CLI passes them


def test_effective_trials_more_trials_than_rows():
    # 200 independent trials on 120 rows: the sample correlation matrix has rank 119, the estimate runs a little low
    x = np.random.default_rng(12).standard_normal((120, 200))
    e = sf.effective_trials(x)
    assert 140.0 < e["n_eff"] < 215.0


# ------------------------------------------------------------- dsr_from_trials


def test_dsr_from_trials_wiring():
    rng = np.random.default_rng(13)
    x = rng.standard_normal((300, 25)) * 0.01
    x[:, 4] += 0.002
    r = sf.dsr_from_trials(x[:, 4], x, seed=3)
    s = sf.sharpe_stats(x[:, 4])
    eff = sf.effective_trials(x, seed=3)
    srs = x.mean(axis=0) / x.std(axis=0, ddof=1)
    var_sample = float(np.var(srs, ddof=1))
    assert r["var_trials_sample"] == pytest.approx(var_sample, rel=1e-12)
    assert r["var_trials_null"] == pytest.approx(1 / 299, rel=1e-12)
    assert r["var_trials"] == pytest.approx(max(var_sample, 1 / 299), rel=1e-12)
    assert r["n_trials"] == eff["n_eff"] and r["n_trials_raw"] == 25
    direct = sf.dsr(s["sr"], s["n"], s["skew"], s["kurt"], eff["n_eff"], r["var_trials"])
    assert r["dsr"] == direct["dsr"] and r["sr0"] == direct["sr0"]
    strict_json(r)


def test_dsr_from_trials_does_not_discount_correlation_twice():
    # 60 trials at exact correlation 0.6: their Sharpe ratios are dispersed (1 - 0.6) as much as independent ones, so
    # the sample variance sits far below the null sampling variance 1/(T - 1).  The hurdle must use the larger one.
    x = exact_correlation(block_corr([60], [0.6], 0.0), 400, seed=14)
    r = sf.dsr_from_trials(x[:, 0], x)
    assert r["var_trials_sample"] < 0.7 * r["var_trials_null"]
    assert r["var_trials"] == r["var_trials_null"] == pytest.approx(1 / 399, rel=1e-12)
    # CLOSED FORM: the hurdle is then sqrt(1 / (T - 1)) * sqrt(1 - rho) * E[max of 60 i.i.d.]
    truth = math.sqrt(1 / 399) * math.sqrt(0.4) * sc.expected_max_normal(60)
    assert r["sr0"] == pytest.approx(truth, rel=0.04)
    # the paper's recipe on the same matrix (average-correlation N with the sample variance) is clearly lower
    paper = sf.expected_max_sharpe(r["effective_trials"]["n_eff_avg_corr"], r["var_trials_sample"])
    assert paper < 0.95 * truth


def test_dsr_from_trials_failure_conditions():
    x = np.random.default_rng(15).standard_normal((40, 5))
    with pytest.raises(ValueError):
        sf.dsr_from_trials([0.01] * 40, x)
    with pytest.raises(ValueError):
        sf.dsr_from_trials(x[:, 0], x[:2])
    one = sf.dsr_from_trials(x[:, 0], x[:, :1])  # a single trial: plain PSR against zero
    assert one["n_trials"] == 1.0 and one["sr0"] == 0.0 and one["dsr"] == one["psr_zero"] and one["var_trials_sample"] is None


def test_dsr_from_trials_null_calibration_and_power():
    # MONTE CARLO, global null: 20 independent unskilled trials on 250 periods, champion = best in-sample Sharpe.
    # (a) the hurdle tracks the true expected maximum Sharpe ratio; (b) "DSR > 0.95" is a false certificate and must
    # not happen more than 5% of the time.  DSR is conservative here by construction (it adds 1.645 single-trial
    # standard errors to the MEAN of the maximum), so the test is one-sided.
    rng = np.random.default_rng(16)
    sims, t, m = 300, 250, 20
    best, hurdle, false_pos = [], [], 0
    for s in range(sims):
        x = rng.standard_normal((t, m))
        srs = x.mean(axis=0) / x.std(axis=0, ddof=1)
        r = sf.dsr_from_trials(x[:, int(np.argmax(srs))], x, draws=512, seed=s)
        best.append(srs.max())
        hurdle.append(r["sr0"])
        false_pos += r["dsr"] > 0.95
    assert 0.97 < np.mean(hurdle) / np.mean(best) < 1.12
    assert false_pos / sims <= 0.05
    # power: one trial with a true per-period Sharpe of 0.45 (t-statistic about 7) among the same noise.  The
    # champion's own Sharpe ratio enters the cross-trial variance and lifts the hurdle from about 0.12 to about 0.22,
    # so the expected z is (0.45 - 0.22) * sqrt(249) / sqrt(1.1) = 3.4 and the power about 96%.
    wins, inflation = 0, []
    for s in range(100):
        x = rng.standard_normal((t, m))
        x[:, 0] += 0.45
        r = sf.dsr_from_trials(x[:, 0], x, draws=512, seed=s)
        assert r["var_trials"] == max(r["var_trials_sample"], r["var_trials_null"])
        inflation.append(r["var_trials"] / r["var_trials_null"])
        wins += r["dsr"] > 0.95
    assert np.mean(inflation) > 2.5  # HAND: (1/250 + 0.45^2 / 20) / (1/249) = 3.5
    assert wins >= 88


# --------------------------------------------------- track record and backtest length


@pytest.mark.parametrize("ppy, observed, benchmark, skew, kurt, years", [
    # PUBLISHED: Bailey & Lopez de Prado (2012), Figures 8-11: minimum track record in YEARS at 95% confidence,
    # rows = observed annual Sharpe, columns = benchmark annual Sharpe
    (250, 2.0, 1.0, 0.0, 3.0, 2.73), (250, 1.0, 0.0, 0.0, 3.0, 2.71), (250, 0.5, 0.0, 0.0, 3.0, 10.83),
    (250, 3.0, 2.0, 0.0, 3.0, 2.76), (250, 5.0, 0.0, 0.0, 3.0, 0.12),
    (52, 2.0, 1.0, 0.0, 3.0, 2.83), (52, 1.0, 0.0, 0.0, 3.0, 2.75), (52, 5.0, 4.5, 0.0, 3.0, 13.44),
    (12, 2.0, 1.0, 0.0, 3.0, 3.24), (12, 1.0, 0.0, 0.0, 3.0, 2.90), (12, 5.0, 4.5, 0.0, 3.0, 22.18),
    (12, 2.0, 1.0, -0.72, 5.78, 4.99), (12, 1.0, 0.0, -0.72, 5.78, 3.62), (12, 0.5, 0.0, -0.72, 5.78, 12.30),
    (12, 5.0, 4.5, -0.72, 5.78, 49.09),
])
def test_min_track_record_length_published_tables(ppy, observed, benchmark, skew, kurt, years):
    r = sf.min_track_record_length(observed / math.sqrt(ppy), benchmark / math.sqrt(ppy), skew, kurt, alpha=0.05)
    assert r["min_trl"] / ppy == pytest.approx(years, abs=0.0051)
    assert r["periods"] == math.ceil(r["min_trl"])


def test_min_track_record_length_is_where_psr_reaches_the_confidence():
    # PUBLISHED: App. A.3: 59.895 months; and the paper's own corroboration that PSR at that length is 0.95
    sr, bench = 2 / math.sqrt(12), 1 / math.sqrt(12)
    r = sf.min_track_record_length(sr, bench, -0.72, 5.78)
    assert r["min_trl"] == pytest.approx(59.895, abs=5e-4)
    # CLOSED FORM: the definition, for other confidence levels and moments
    for alpha, skew, kurt in ((0.05, -0.72, 5.78), (0.01, 0.3, 4.0), (0.2, 0.0, 3.0)):
        trl = sf.min_track_record_length(sr, bench, skew, kurt, alpha)["min_trl"]
        assert sf.psr(sr, trl, skew, kurt, bench) == pytest.approx(1 - alpha, abs=1e-12)


def test_min_track_record_length_failure_conditions():
    r = sf.min_track_record_length(0.1, 0.1)
    assert r["min_trl"] is None and r["periods"] is None and "benchmark" in r["reason"]
    assert sf.min_track_record_length(-0.2)["min_trl"] is None
    strict_json(r)
    strict_json(sf.min_track_record_length(0.1))
    for alpha in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            sf.min_track_record_length(0.1, alpha=alpha)
    with pytest.raises(ValueError):
        sf.min_track_record_length(1.0, 0.0, skew=3.0, kurt=3.0)


def test_min_backtest_length_published_examples():
    # PUBLISHED: Bailey, Borwein, Lopez de Prado & Zhu (2014): with five years of data no more than 45 independent
    # configurations should be tried (expected maximum annual Sharpe of 1); 7 trials suffice for a two-year backtest
    r = sf.min_backtest_length(45, 1.0)
    assert r["min_btl_years"] == pytest.approx(5.0, abs=0.01)
    assert sf.min_backtest_length(46, 1.0)["min_btl_years"] > 5.0
    assert 1.9 < sf.min_backtest_length(7, 1.0)["min_btl_years"] < 2.0 < sf.min_backtest_length(8, 1.0)["min_btl_years"]
    assert r["expected_max_z"] == pytest.approx(math.sqrt(r["min_btl_years"]), rel=1e-12)
    # PUBLISHED bound: MinBTL < 2 ln(N) / SR^2
    assert r["upper_bound_years"] == pytest.approx(2 * math.log(45), rel=1e-12) and r["min_btl_years"] < r["upper_bound_years"]
    # BRUTE FORCE: exact expected maximum of 45 standard normals, squared (the approximation is 2.5% above it)
    assert r["min_btl_years"] == pytest.approx(sc.expected_max_normal(45) ** 2, rel=0.03)
    # CLOSED FORM: years scale with 1 / target^2
    assert sf.min_backtest_length(45, 2.0)["min_btl_years"] == pytest.approx(r["min_btl_years"] / 4, rel=1e-12)
    assert sf.min_backtest_length(1)["min_btl_years"] == 0.0
    strict_json(r)
    with pytest.raises(ValueError):
        sf.min_backtest_length(0)
    with pytest.raises(ValueError):
        sf.min_backtest_length(10, 0.0)


# ------------------------------------------------------------------- PBO / CSCV


def brute_force_pbo(x, n_blocks, metric):
    """CSCV written the slow way: explicit row sets, numpy moments, scipy average ranks."""
    x = np.asarray(x, dtype=float)
    t, n = x.shape
    rows = t // n_blocks
    xu = x[t - rows * n_blocks:]
    block_rows = [np.arange(b * rows, (b + 1) * rows) for b in range(n_blocks)]

    def score(a):
        if metric == "mean":
            return a.mean(axis=0)
        flat = np.ptp(a, axis=0) == 0.0
        sd = a.std(axis=0, ddof=1)
        return np.where(flat, 0.0, a.mean(axis=0) / np.where(flat, 1.0, sd))

    logits, sel_is, sel_oos = [], [], []
    for combo in combinations(range(n_blocks), n_blocks // 2):
        ins = np.concatenate([block_rows[b] for b in combo])
        oos = np.concatenate([block_rows[b] for b in range(n_blocks) if b not in combo])
        r_is, r_oos = score(xu[ins]), score(xu[oos])
        star = int(np.argmax(r_is))
        w = sps.rankdata(r_oos, method="average")[star] / (n + 1)
        logits.append(math.log(w / (1 - w)))
        sel_is.append(r_is[star])
        sel_oos.append(r_oos[star])
    logits, sel_is, sel_oos = np.array(logits), np.array(sel_is), np.array(sel_oos)
    slope, intercept = (float(v) for v in np.polyfit(sel_is, sel_oos, 1)) if np.ptp(sel_is) > 0 else (None, None)
    return {"pbo": float(np.mean(logits <= 1e-12)), "pbo_strict": float(np.mean(logits < -1e-12)),
            "prob_oos_loss": float(np.mean(sel_oos < 0)), "logit_median": float(np.median(logits)),
            "slope": slope, "intercept": intercept, "n": len(logits)}


def test_pbo_hand_worked_example():
    # HAND (metric = mean, 4 blocks of one row, 3 trials).  IS pairs in order {1,2} {1,3} {1,4} {2,3} {2,4} {3,4}:
    #   IS means (.02,.005,-.005) -> trial 1; OOS (-.01,.015,.015): rank 1            -> w = 1/4
    #   IS (-.005,.015,.005)     -> trial 2; OOS (.015,.005,.005): tied, rank 1.5     -> w = 3/8
    #   IS (.005,.02,0)          -> trial 2; OOS (.005,0,.01): rank 1                 -> w = 1/4
    #   IS (.005,0,.01)          -> trial 3; OOS (.005,.02,0): rank 1                 -> w = 1/4
    #   IS (.015,.005,.005)      -> trial 1; OOS (-.005,.015,.005): rank 1            -> w = 1/4
    #   IS (-.01,.015,.015)      -> tie, first = trial 2; OOS (.02,.005,-.005): rank 2 -> w = 1/2, logit 0
    # so PBO(<= 0) = 1, PBO(< 0) = 5/6, the selected trial loses OOS in 2 of 6, and the least-squares line through
    # (IS, OOS) = (.02,-.01) (.015,.005) (.02,0) (.01,0) (.015,-.005) (.015,.005) has slope -11/17 and intercept 0.16/17
    m = [[.01, .02, -.01], [.03, -.01, 0], [-.02, .01, .02], [0, .02, .01]]
    r = sf.pbo_cscv(m, n_blocks=4, metric="mean")
    assert r["n_combinations"] == 6 and r["exhaustive"] and r["n_trials"] == 3 and r["rows_per_block"] == 1
    assert r["pbo"] == 1.0
    assert r["pbo_strict"] == pytest.approx(5 / 6, abs=1e-12)
    assert r["prob_oos_loss"] == pytest.approx(1 / 3, abs=1e-12)
    assert r["degradation_slope"] == pytest.approx(-11 / 17, abs=1e-9)
    assert r["degradation_intercept"] == pytest.approx(0.16 / 17, abs=1e-9)
    assert r["logit_median"] == pytest.approx(math.log(1 / 3), abs=1e-12)
    assert r["logits_quantiles"]["q50"] == r["logit_median"]
    assert r["logits_quantiles"]["q05"] <= r["logits_quantiles"]["q25"] <= r["logits_quantiles"]["q75"] <= r["logits_quantiles"]["q95"] <= 0.0
    strict_json(r)


def test_pbo_portable_reference_vector():
    # REFERENCE: M[t, n] = sin(0.37 t n) + 0.5 cos(0.11 t (n + 1)), t = 1..160, n = 1..8, 8 blocks, Sharpe with ddof = 1
    t = np.arange(1, 161)[:, None]
    n = np.arange(1, 9)[None, :]
    r = sf.pbo_cscv(np.sin(0.37 * t * n) + 0.5 * np.cos(0.11 * t * (n + 1)), n_blocks=8)
    assert r["n_combinations"] == 70
    assert r["pbo"] == pytest.approx(66 / 70, abs=1e-12)
    assert r["degradation_slope"] == pytest.approx(-0.628096, abs=5e-7)
    assert r["prob_oos_loss"] == pytest.approx(0.9, abs=1e-12)


@pytest.mark.parametrize("metric", ["sharpe", "mean"])
def test_pbo_matches_brute_force(metric):
    # BRUTE FORCE on a matrix built to hit the awkward cases: rows that do not divide into the blocks, an exact duplicate
    # of another trial (ties in rank and in the argmax), a trial that never trades, a constant non-zero trial, and a
    # trial that is flat for the first half of the sample (zero variance on some subsets only)
    rng = np.random.default_rng(17)
    x = rng.standard_normal((203, 9)) * 0.01
    x[:, 3] = x[:, 1]
    x[:, 5] = 0.0
    x[:, 6] = 0.0004
    x[:100, 7] = 0.0
    for blocks in (4, 6, 8):
        mine, ref = sf.pbo_cscv(x, n_blocks=blocks, metric=metric), brute_force_pbo(x, blocks, metric)
        assert mine["n_combinations"] == ref["n"] == math.comb(blocks, blocks // 2)
        assert mine["rows_used"] == (203 // blocks) * blocks
        assert mine["pbo"] == pytest.approx(ref["pbo"], abs=1e-12)
        assert mine["pbo_strict"] == pytest.approx(ref["pbo_strict"], abs=1e-12)
        assert mine["prob_oos_loss"] == pytest.approx(ref["prob_oos_loss"], abs=1e-12)
        assert mine["logit_median"] == pytest.approx(ref["logit_median"], abs=1e-12)
        assert ref["slope"] is not None
        assert mine["degradation_slope"] == pytest.approx(ref["slope"], rel=1e-7, abs=1e-9)
        assert mine["degradation_intercept"] == pytest.approx(ref["intercept"], rel=1e-7, abs=1e-9)


def test_pbo_constant_winner_has_no_degradation_slope():
    # a constant, clearly positive trial wins every in-sample half under the mean metric: its IS value never varies,
    # so there is no line to fit, it is always the best OOS too, and PBO is 0
    x = np.random.default_rng(170).standard_normal((120, 6)) * 0.01
    x[:, 2] = 0.02
    r = sf.pbo_cscv(x, n_blocks=6, metric="mean")
    assert r["degradation_slope"] is None and r["degradation_intercept"] is None
    assert r["pbo"] == 0.0 and r["prob_oos_loss"] == 0.0
    ref = brute_force_pbo(x, 6, "mean")
    assert ref["slope"] is None and ref["pbo"] == 0.0
    # under the Sharpe metric the same trial has no variation, scores 0 by convention and is not automatically the winner
    assert sf.pbo_cscv(x, n_blocks=6)["pbo"] == pytest.approx(brute_force_pbo(x, 6, "sharpe")["pbo"], abs=1e-12)
    strict_json(r)


def test_pbo_odd_trial_count_puts_logits_exactly_on_zero():
    # with an odd number of trials the OOS median has rank (N + 1) / 2 and logit exactly 0: the tie convention matters
    x = np.random.default_rng(18).standard_normal((96, 5))
    r, ref = sf.pbo_cscv(x, n_blocks=8), brute_force_pbo(x, 8, "sharpe")
    assert r["pbo"] > r["pbo_strict"]
    assert r["pbo"] == pytest.approx(ref["pbo"], abs=1e-12) and r["pbo_strict"] == pytest.approx(ref["pbo_strict"], abs=1e-12)


def test_pbo_combination_counts_and_sampling():
    x = np.random.default_rng(19).standard_normal((320, 12))
    full = sf.pbo_cscv(x, n_blocks=16)
    assert full["n_combinations"] == 12870 and full["exhaustive"]  # C(16, 8); the paper misprints it as 12,780
    a = sf.pbo_cscv(x, n_blocks=16, max_combinations=3000, seed=1)
    b = sf.pbo_cscv(x, n_blocks=16, max_combinations=3000, seed=1)
    c = sf.pbo_cscv(x, n_blocks=16, max_combinations=3000, seed=2)
    assert a == b and a["n_combinations"] == 3000 and not a["exhaustive"]
    assert a["pbo"] != c["pbo"] or a["logit_median"] != c["logit_median"] or a["degradation_slope"] != c["degradation_slope"]
    # MONTE CARLO: 3000 of 12870 combinations without replacement: standard error below sqrt(0.25 / 3000) = 0.009
    assert abs(a["pbo"] - full["pbo"]) < 0.04 and abs(c["pbo"] - full["pbo"]) < 0.04
    assert len(sf._sample_combinations(10, 5, 252, np.random.default_rng(0))) == 252  # every one of C(10, 5), each once
    assert len({tuple(r) for r in sf._sample_combinations(10, 5, 252, np.random.default_rng(0))}) == 252


def test_pbo_failure_conditions():
    x = np.random.default_rng(20).standard_normal((40, 4))
    for bad in (5, 0, 1, 2.5):
        with pytest.raises(ValueError):
            sf.pbo_cscv(x, n_blocks=bad)
    with pytest.raises(ValueError):
        sf.pbo_cscv(x[:, :1])
    with pytest.raises(ValueError):
        sf.pbo_cscv(x, n_blocks=42)
    with pytest.raises(ValueError):
        sf.pbo_cscv(x[:2], n_blocks=2)  # one row per half: no Sharpe ratio
    with pytest.raises(ValueError):
        sf.pbo_cscv(x, metric="sortino")
    with pytest.raises(ValueError):
        sf.pbo_cscv(x, max_combinations=0)
    assert sf.pbo_cscv(x[:2], n_blocks=2, metric="mean")["n_combinations"] == 2
    assert sf.pbo_cscv(x.tolist(), n_blocks=4.0)["n_combinations"] == 6  # JSON input from the CLI


def test_pbo_noise_is_centred_on_one_half_and_skill_is_not():
    # MONTE CARLO.  Pure noise (20 trials, 320 rows, 8 blocks): the IS winner's OOS rank is uniform, so PBO averages 0.5.
    # Its standard deviation ACROSS data sets is about 0.22 (measured here), so the mean of 200 has a standard error of
    # 0.016 and the band is 4 of them.  One trial with a true per-period Sharpe of 0.25 (t about 4.5): PBO near zero.
    rng = np.random.default_rng(21)
    noise = np.array([sf.pbo_cscv(rng.standard_normal((320, 20)), n_blocks=8)["pbo"] for _ in range(200)])
    assert abs(noise.mean() - 0.5) < 4 * 0.016
    assert 0.15 < noise.std(ddof=1) < 0.30  # a single PBO near 0.3 or 0.7 says nothing: this is why it is read in bands
    skill, loss = [], []
    for _ in range(60):
        x = rng.standard_normal((320, 20))
        x[:, 0] += 0.25
        r = sf.pbo_cscv(x, n_blocks=8)
        skill.append(r["pbo"])
        loss.append(r["prob_oos_loss"])
    assert np.mean(skill) < 0.15 and np.mean(loss) < 0.15
    assert np.mean(skill) < noise.mean() - 0.3


# ------------------------------------------------------------ stationary bootstrap


def direct_sb_variance(x, block):
    """The Politis-Romano formula as printed: ordinary autocovariances with the kappa weights."""
    x = np.asarray(x, dtype=float)
    n, q = x.size, 1.0 / block
    d = x - x.mean()
    total = float(d @ d) / n
    for i in range(1, n):
        kappa = (n - i) / n * (1 - q) ** i + i / n * (1 - q) ** (n - i)
        total += 2 * kappa * float(d[:-i] @ d[i:]) / n
    return total


def test_stationary_bootstrap_variance_reference_vector():
    # HAND: x = (1,2,4,3,5,7,6,8) has mean 4.5 and sum of squared deviations 42, so g_0 = 5.25.
    # REFERENCE: 5.495117 at q = 0.5 and 3.531037 at q = 0.2 (kernel formula, an exact Markov-chain computation and
    # 2,000,000 brute-force resamples agree)
    x = [1, 2, 4, 3, 5, 7, 6, 8]
    assert sf.stationary_bootstrap_variance(x, block=1)["variance"] == pytest.approx(5.25, abs=1e-12)
    assert sf.stationary_bootstrap_variance(x, block=2)["variance"] == pytest.approx(5.495117, abs=5e-7)
    r = sf.stationary_bootstrap_variance(x, block=5)
    assert r["variance"] == pytest.approx(3.531037, abs=5e-7)
    assert r["se_mean"] == pytest.approx(math.sqrt(r["variance"] / 8), rel=1e-12) and r["n"] == 8 and r["block"] == 5.0
    strict_json(r)


@pytest.mark.parametrize("n", [7, 8, 31, 64, 101])
def test_stationary_bootstrap_variance_matches_the_printed_formula(n):
    # BRUTE FORCE: the module evaluates the kernel through the periodogram; this is the time-domain sum
    rng = np.random.default_rng(n)
    x = np.cumsum(rng.standard_normal(n)) * 0.3 + rng.standard_normal(n)
    for block in (1, 1.5, 3, 10 if n > 10 else 4):
        assert sf.stationary_bootstrap_variance(x, block)["variance"] == pytest.approx(direct_sb_variance(x, block), rel=1e-9)
    stacked = np.stack([np.column_stack([x, x[::-1] * 2.0]), np.column_stack([x**2, -x])])  # (2, n, 2): batches and columns
    out = sf._sb_variance(stacked, 1 / 3)
    assert out.shape == (2, 2)
    assert out[0, 1] == pytest.approx(direct_sb_variance(x[::-1] * 2.0, 3), rel=1e-9)
    assert out[1, 0] == pytest.approx(direct_sb_variance(x**2, 3), rel=1e-9)


def test_stationary_bootstrap_variance_defaults_and_errors():
    x = np.random.default_rng(22).standard_normal(125)
    assert sf.stationary_bootstrap_variance(x)["block"] == 5.0  # ceil(125^(1/3))
    for block in (0.5, 126):
        with pytest.raises(ValueError):
            sf.stationary_bootstrap_variance(x, block)
    with pytest.raises(ValueError):
        sf.stationary_bootstrap_variance([1.0])


def test_stationary_indices_follow_the_politis_romano_law():
    n, block, reps = 50, 4.0, 4000
    idx = sf._stationary_indices(n, block, reps, np.random.default_rng(23))
    assert idx.shape == (reps, n) and idx.min() == 0 and idx.max() == n - 1
    # a step continues the block (previous index + 1, wrapping n - 1 -> 0) with probability (1 - q) + q / n
    cont = np.mean(idx[:, 1:] == (idx[:, :-1] + 1) % n)
    expected = (1 - 1 / block) + (1 / block) / n
    assert abs(cont - expected) < 4 * math.sqrt(expected * (1 - expected) / (reps * (n - 1)))
    assert np.any((idx[:, :-1] == n - 1) & (idx[:, 1:] == 0))  # the wrap happens
    # every position is uniform over the n rows: chi-square on the first, a middle and the last position
    for pos in (0, n // 2, n - 1):
        counts = np.bincount(idx[:, pos], minlength=n)
        assert sps.chisquare(counts).pvalue > 1e-4
    iid = sf._stationary_indices(n, 1.0, reps, np.random.default_rng(24))
    assert abs(np.mean(iid[:, 1:] == (iid[:, :-1] + 1) % n) - 1 / n) < 4 * math.sqrt((1 / n) * (1 - 1 / n) / (reps * (n - 1)))
    counts = sf._resample_counts(idx[:3], n)
    assert counts.shape == (3, n) and np.all(counts.sum(axis=1) == n)
    assert np.array_equal(counts[1], np.bincount(idx[1], minlength=n))


def test_stationary_bootstrap_resamples_have_the_closed_form_variance():
    # MONTE CARLO: the index generator and the variance formula are independent pieces of code describing the same
    # distribution.  200,000 resamples: the standard error of a variance estimate is about sqrt(2 / 200000) = 0.3%.
    x = np.array([1, 2, 4, 3, 5, 7, 6, 8], dtype=float)
    for block, expected in ((2.0, 5.495117), (5.0, 3.531037)):
        idx = sf._stationary_indices(8, block, 200000, np.random.default_rng(int(block)))
        means = x[idx].mean(axis=1)
        assert 8 * means.var() == pytest.approx(expected, rel=0.02)
        assert means.mean() == pytest.approx(4.5, abs=0.01)


# --------------------------------------------------------------- Reality Check


def test_reality_check_reference_example(spa_example):
    # REFERENCE: statistic 6.0019; p-value 0.374 / 0.383 / 0.3905 on three independent code paths and 0.368 in the
    # arch package: the Reality Check misses two genuinely superior strategies because ten poor, noisy ones are in the set
    r = sf.reality_check(spa_example, B=2000, block=10, seed=1)
    assert r["statistic"] == pytest.approx(6.0019, abs=5e-5)
    assert r["best"] == 0 and r["n"] == 500 and r["n_models"] == 20 and r["dropped_constant"] == 0 and r["block"] == 10.0
    assert r["best_mean"] == pytest.approx(float(spa_example[:, 0].mean()), rel=1e-12)
    assert abs(r["p_value"] - 0.38) < 0.05
    assert sf.reality_check(spa_example, B=500, block=10, seed=1) == sf.reality_check(spa_example, B=500, block=10, seed=1)
    strict_json(r)


def test_reality_check_extremes_and_constant_columns():
    rng = np.random.default_rng(25)
    d = rng.standard_normal((150, 6))
    lost = sf.reality_check(d - 1.0, B=199)  # every strategy clearly worse than the benchmark
    assert lost["p_value"] > 0.99
    won = sf.reality_check(np.column_stack([d, d[:, 0] + 3.0]), B=199)  # one strategy with a t-statistic near 37
    assert won["p_value"] == pytest.approx(1 / 200, abs=1e-12) and won["best"] == 6  # never zero
    padded = np.column_stack([np.zeros(150), d, np.full(150, 0.02)])  # a never-trading column and a constant one
    r = sf.reality_check(padded, B=199, seed=3)
    assert r["dropped_constant"] == 2 and r["n_models"] == 6
    assert r["best"] == sf.reality_check(d, B=199, seed=3)["best"] + 1  # reported in the caller's column numbering
    assert r["p_value"] == sf.reality_check(d, B=199, seed=3)["p_value"]
    one = sf.reality_check(d[:, 0], B=199)  # a single series
    assert one["n_models"] == 1 and 0.0 < one["p_value"] <= 1.0


def test_reality_check_failure_conditions():
    d = np.random.default_rng(26).standard_normal((30, 3))
    with pytest.raises(ValueError):
        sf.reality_check(np.zeros((30, 3)))
    with pytest.raises(ValueError):
        sf.reality_check(d[:3])
    for block in (0, 31):
        with pytest.raises(ValueError):
            sf.reality_check(d, block=block)
    with pytest.raises(ValueError):
        sf.reality_check(d, B=0)
    with pytest.raises(ValueError):
        sf.reality_check([[0.1, float("inf")]] * 10)


def test_reality_check_is_calibrated_under_the_null():
    # MONTE CARLO, all-noise matrix (8 strategies, 120 periods, i.i.d.), default block ceil(120^(1/3)) = 5.
    # 600 data sets: one standard error is 0.0089 at 5% and 0.0122 at 10%; the band is 3.5 of them.
    # (Measured with 3000 data sets at T = 200, N = 10: 5.6% and 11.2%; the default block costs a little size on
    # i.i.d. data because block bootstraps understate the variance of a mean by about (2 block - 1) / T.)
    rng = np.random.default_rng(27)
    # B = 99 keeps (B + 1) alpha an integer, so the Monte Carlo p-value has exactly the size of the bootstrap test.
    p = np.array([sf.reality_check(rng.standard_normal((120, 8)), B=99, seed=s)["p_value"] for s in range(600)])
    assert abs(np.mean(p <= 0.05) - 0.05) < 3.5 * 0.0089
    assert abs(np.mean(p <= 0.10) - 0.10) < 3.5 * 0.0122


def test_reality_check_p_values_are_uniform_under_the_null_with_iid_resampling():
    # MONTE CARLO: with block = 1 on i.i.d. data the bootstrap has no variance bias, so the p-values should be
    # uniform on (0, 1]: Kolmogorov-Smirnov against the uniform, and the mean within 3.5 standard errors of 1/2
    rng = np.random.default_rng(28)
    p = np.array([sf.reality_check(rng.standard_normal((120, 8)), B=99, block=1, seed=s)["p_value"] for s in range(600)])
    assert sps.kstest(p, "uniform").pvalue > 0.001
    assert abs(p.mean() - 0.5) < 3.5 * math.sqrt(1 / 12 / 600)
    assert abs(np.mean(p <= 0.05) - 0.05) < 3.5 * 0.0089


def test_reality_check_detects_one_good_strategy():
    # MONTE CARLO power: one strategy with mean 0.3 standard deviations per period (t about 4.2) among nine at zero
    rng = np.random.default_rng(29)
    hits = 0
    for s in range(60):
        d = rng.standard_normal((200, 10))
        d[:, 0] += 0.3
        r = sf.reality_check(d, B=199, seed=s)
        hits += r["p_value"] <= 0.05 and r["best"] == 0
    assert hits >= 51


# ------------------------------------------------------------------------- SPA


def test_spa_reference_example(spa_example):
    # REFERENCE: T_SPA = 4.71803 and 10 of 20 strategies recentred under the consistent rule (deterministic); the three
    # p-values are at most 0.0004 in every implementation, against about 0.38 for the Reality Check on the same data
    r = sf.spa_test(spa_example, B=999, block=10, seed=1)
    assert r["statistic"] == pytest.approx(4.71803, abs=5e-6)
    assert r["best"] == 0 and r["best_t"] == pytest.approx(4.71803, abs=5e-6) and r["n_recentred"] == 10
    assert r["p_lower"] <= r["p_consistent"] <= r["p_upper"] <= 0.006
    assert r["p_value"] == r["p_consistent"] and r["studentize"] == "resample"
    full = sf.spa_test(spa_example, B=999, block=10, seed=1, studentize="full")
    assert full["statistic"] == r["statistic"] and full["n_recentred"] == 10 and full["p_upper"] <= 0.006
    assert sf.reality_check(spa_example, B=999, block=10, seed=1)["p_value"] > 0.3
    strict_json(r)


def test_spa_statistic_is_the_studentised_maximum():
    # BRUTE FORCE: recompute the statistic and the recentring count from the printed formulas
    d = np.random.default_rng(30).standard_normal((90, 5)) * np.array([1, 2, 3, 4, 5.0]) + np.array([0.2, 0.0, -0.4, -2.0, 0.1])
    block = 4
    omega = np.array([math.sqrt(direct_sb_variance(d[:, k], block)) for k in range(5)])
    t_k = math.sqrt(90) * d.mean(axis=0) / omega
    r = sf.spa_test(d, B=99, block=block)
    assert r["statistic"] == pytest.approx(max(t_k.max(), 0.0), rel=1e-9)
    assert r["best"] == int(np.argmax(t_k))
    assert r["n_recentred"] == int(np.sum(t_k >= -math.sqrt(2 * math.log(math.log(90)))))
    assert r["n_recentred"] < 5  # the strategy with mean -2 keeps its negative mean


def test_spa_orderings_and_extremes():
    rng = np.random.default_rng(31)
    for s in range(20):
        d = rng.standard_normal((80, 6)) + rng.normal(0, 0.3, 6)
        for mode in ("resample", "full"):
            r = sf.spa_test(d, B=99, seed=s, studentize=mode)
            assert 0.0 < r["p_lower"] <= r["p_consistent"] <= r["p_upper"] <= 1.0
    lost = sf.spa_test(rng.standard_normal((80, 4)) - 2.0, B=99)  # the benchmark is the best in sample
    assert lost["statistic"] == 0.0 and lost["p_lower"] == lost["p_consistent"] == lost["p_upper"] == 1.0
    d = rng.standard_normal((80, 4))
    padded = np.column_stack([d[:, :2], np.zeros(80), d[:, 2:]])
    r = sf.spa_test(padded, B=99, seed=2)
    assert r["dropped_constant"] == 1 and r["n_models"] == 4
    assert r["p_consistent"] == sf.spa_test(d, B=99, seed=2)["p_consistent"]
    assert sf.spa_test(padded, B=99, seed=2) == r


def test_spa_when_the_benchmark_beats_everything():
    # REFERENCE (fact-check, seed-independent): one strategy, d_t = -1 - 0.5 sin(0.7 t), t = 1..100, mean block 10:
    # dbar = -1.004446, omega = 0.250060, t-statistic about -40.  The lower and consistent p-values must be 1; a
    # strict "greater than" with no recentring returns 0 here and reports a superior model.
    d = -1 - 0.5 * np.sin(0.7 * np.arange(1, 101))
    assert d.mean() == pytest.approx(-1.004446, abs=5e-7)
    assert math.sqrt(sf.stationary_bootstrap_variance(d, block=10)["variance"]) == pytest.approx(0.250060, abs=5e-7)
    assert math.sqrt(direct_sb_variance(d, 10)) == pytest.approx(0.250060, abs=5e-7)  # BRUTE FORCE, the printed formula
    for mode in ("resample", "full"):
        r = sf.spa_test(d, B=199, block=10, studentize=mode)
        assert r["statistic"] == 0.0 and r["best_t"] < -30 and r["n_recentred"] == 0
        assert r["p_lower"] == r["p_consistent"] == r["p_upper"] == 1.0
    assert sf.reality_check(d, B=199, block=10)["p_value"] == 1.0


def test_spa_failure_conditions():
    d = np.random.default_rng(32).standard_normal((30, 3))
    with pytest.raises(ValueError):
        sf.spa_test(d, studentize="nested")
    with pytest.raises(ValueError):
        sf.spa_test(np.ones((30, 2)))
    with pytest.raises(ValueError):
        sf.spa_test(d[:3])
    with pytest.raises(ValueError):
        sf.spa_test(d, block=40)


@pytest.mark.slow
def test_spa_consistent_p_value_is_calibrated_under_the_null():
    # MONTE CARLO, all-noise matrix (8 strategies, 120 periods): the consistent p-value with in-resample studentisation.
    # 300 data sets: standard errors 0.0126 (5%) and 0.0173 (10%), band 3.5 of them.  B = 59 keeps (B + 1) alpha an
    # integer, so the Monte Carlo p-value has exactly the size of the bootstrap test.
    # (Measured with 3000 data sets at T = 200, N = 10, B = 199: 5.4% and 10.9%; the lower p-value rejects 8.0% and 16.1%.)
    rng = np.random.default_rng(33)
    res = [sf.spa_test(rng.standard_normal((120, 8)), B=59, seed=s) for s in range(300)]
    pc = np.array([r["p_consistent"] for r in res])
    assert abs(np.mean(pc <= 0.05) - 0.05) < 3.5 * 0.0126
    assert abs(np.mean(pc <= 0.10) - 0.10) < 3.5 * 0.0173
    pl = np.array([r["p_lower"] for r in res])
    assert np.mean(pl <= 0.10) > np.mean(pc <= 0.10)  # the lower p-value is the liberal one


@pytest.mark.slow
def test_spa_literal_recipe_over_rejects_and_the_default_does_not():
    # MONTE CARLO, why 'resample' is the default: 20 unskilled strategies on 60 periods.  With the full-sample omega in
    # every resample (the paper's literal recipe) the statistic's noisy denominators are not mirrored by the bootstrap
    # and the test rejects about 16% at a nominal 5%; with omega re-estimated in each resample about 6%
    # (measured with 1000 data sets and B = 399: 16.0% and 6.4%).  300 data sets here: standard errors 0.021 and
    # 0.014, and about 29 +- 5 data sets rejected by the literal recipe only; every threshold is 3.5 standard errors
    # away from those measured rates.
    rng = np.random.default_rng(34)
    full = resample = 0
    for s in range(300):
        d = rng.standard_normal((60, 20))
        full += sf.spa_test(d, B=59, seed=s, studentize="full")["p_consistent"] <= 0.05
        resample += sf.spa_test(d, B=59, seed=s)["p_consistent"] <= 0.05
    assert full / 300 > 0.085
    assert resample / 300 < 0.115
    assert full - resample > 10


def test_spa_detects_one_good_strategy_among_poor_noisy_ones():
    # MONTE CARLO power, and the reason to prefer SPA to the Reality Check: one good strategy (mean 0.3) hidden among
    # nine poor ones that are four times as volatile
    rng = np.random.default_rng(35)
    spa_hits = rc_hits = 0
    for s in range(40):
        d = rng.standard_normal((200, 10)) * 4.0 - 0.4
        d[:, 0] = rng.standard_normal(200) + 0.3
        spa_hits += sf.spa_test(d, B=99, seed=s)["p_consistent"] <= 0.05
        rc_hits += sf.reality_check(d, B=99, seed=s)["p_value"] <= 0.05
    assert spa_hits >= 34 and spa_hits > rc_hits + 10


# -------------------------------------------------------------------- BHY and haircut


def step_up_adjusted(pvalues):
    """Benjamini-Yekutieli adjusted p-values from the REJECTION RULE: the smallest alpha at which each is rejected."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    c = sum(1 / j for j in range(1, m + 1))
    srt = np.sort(p)

    def rejected(alpha):
        ok = [k for k in range(1, m + 1) if srt[k - 1] <= k * alpha / (m * c)]
        return p <= srt[max(ok) - 1] if ok else np.zeros(m, dtype=bool)

    out = []
    for i in range(m):
        lo, hi = 0.0, float(m * c) + 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if rejected(mid)[i]:
                hi = mid
            else:
                lo = mid
        out.append(min(hi, 1.0))
    return out


def test_bhy_adjusted_published_example():
    # PUBLISHED: Harvey & Liu (2015), p. 16: p = (.005, .009, .0128, .0135, .045, .06), c(6) = 2.45, adjusted
    # p-values 0.0496 for the first four.  REFERENCE (statsmodels fdr_by): 0.049612 x 4, 0.1323, 0.147; the paper
    # prints 0.06 for the last two because its formula leaves the largest p-value unscaled.
    adj = sf.bhy_adjusted([.005, .009, .0128, .0135, .045, .06])
    assert [round(v, 4) for v in adj[:4]] == [0.0496] * 4
    assert adj == pytest.approx([0.0496125] * 4 + [0.1323, 0.147], abs=1e-12)
    # input order is preserved
    assert sf.bhy_adjusted([.06, .005, .045, .009]) == pytest.approx(
        [sf.bhy_adjusted([.005, .009, .045, .06])[i] for i in (3, 0, 2, 1)], abs=1e-15)


def test_multiple_testing_discovery_counts_published_table():
    # PUBLISHED: Harvey, Liu & Zhu (2016), Table 4: ten p-values; at 5% Bonferroni makes 3 discoveries, Holm 4, BHY 6
    p = [0.0466, 0.0085, 0.0271, 0.0005, 0.0300, 0.0084, 0.0000, 0.0000, 0.0060, 0.0128]
    assert sum(min(1.0, 10 * v) <= 0.05 for v in p) == 3
    assert sum(v <= 0.05 for v in sc.holm_adjusted(p)) == 4
    assert sum(v <= 0.05 for v in sf.bhy_adjusted(p)) == 6


def test_bhy_adjusted_equals_the_step_up_rule():
    # BRUTE FORCE: bisection on alpha in the rejection rule, for random p-values with ties
    rng = np.random.default_rng(36)
    for _ in range(25):
        m = int(rng.integers(1, 12))
        p = np.round(rng.beta(0.4, 2.0, size=m), 3)
        assert sf.bhy_adjusted(p) == pytest.approx(step_up_adjusted(p), abs=1e-9)
    assert sf.bhy_adjusted([]) == []
    assert sf.bhy_adjusted([0.3]) == [0.3]
    assert sf.bhy_adjusted([0.9, 0.95]) == [1.0, 1.0]  # c(2) * 0.95 = 1.425: capped at 1
    with pytest.raises(ValueError):
        sf.bhy_adjusted([0.2, 1.2])


def test_haircut_sharpe_published_example():
    # PUBLISHED: Harvey & Liu (2015), p. 14: twenty years of monthly returns (T = 240), annual Sharpe 0.75: single-test
    # p-value 0.0008; with N = 200 independent tests p_M = 0.15 and the haircut Sharpe ratio is 0.32, "approximately 60%"
    r = sf.haircut_sharpe(0.75, 240, 200, periods_per_year=12, method="sidak")
    assert round(r["p_single"], 4) == 0.0008
    assert round(r["p_adjusted"], 2) == 0.15
    assert round(r["haircut_sr_annual"], 2) == 0.32
    assert r["haircut"] == pytest.approx((0.75 - r["haircut_sr_annual"]) / 0.75, rel=1e-12) and 0.55 < r["haircut"] < 0.60
    assert r["t_stat"] == pytest.approx(0.75 * math.sqrt(20), rel=1e-12) and r["years"] == 20.0 and r["exact"]
    strict_json(r)
    # PUBLISHED: same page: a single-test p-value of 0.05 with N = 10 gives p_M = 0.401
    sr_at_5pct = sc.norm_ppf(0.975) / math.sqrt(20)
    assert round(sf.haircut_sharpe(sr_at_5pct, 240, 10, 12, "sidak")["p_adjusted"], 3) == 0.401
    assert sf.haircut_sharpe(sr_at_5pct, 240, 1, 12, "sidak")["haircut"] == pytest.approx(0.0, abs=1e-9)  # N = 1: no adjustment


def test_haircut_sharpe_bonferroni_by_hand():
    # HAND: t = 0.75 * sqrt(20) = 3.3541; p = 2 (1 - Phi(3.3541)) = 0.00079623; Bonferroni 200 p = 0.159246;
    # HSR = Phi^-1(1 - 0.159246 / 2) / sqrt(20).  REFERENCE: 0.314752
    r = sf.haircut_sharpe(0.75, 240, 200, 12, "bonferroni")
    assert r["p_adjusted"] == pytest.approx(200 * r["p_single"], rel=1e-12)
    assert r["haircut_sr_annual"] == pytest.approx(sc.norm_ppf(1 - r["p_adjusted"] / 2) / math.sqrt(20), rel=1e-9)
    assert r["haircut_sr_annual"] == pytest.approx(0.314752, abs=5e-7)
    assert sf.haircut_sharpe(0.75, 240, 200, 12)["method"] == "bonferroni"  # the default
    # the same strategy on daily data with the same number of years has the same t-statistic and haircut
    assert sf.haircut_sharpe(0.75, 5040, 200, 252, "bonferroni")["haircut_sr_annual"] == pytest.approx(r["haircut_sr_annual"], rel=1e-12)


def sr_with_p_value(p, years):
    return sc.norm_ppf(1 - p / 2) / math.sqrt(years)


def test_haircut_sharpe_holm_and_bhy_with_the_other_p_values():
    # PUBLISHED: Harvey & Liu (2015), pp. 15-16: among p = (.005, .009, .0128, .0135, .045, .06) the Holm-adjusted
    # p-values of the first two are 0.03 and 0.045, of the fourth 0.0512, and their BHY-adjusted p-value is 0.0496
    ps = [.005, .009, .0128, .0135, .045, .06]
    for i, holm_p in ((0, 0.03), (1, 0.045), (3, 0.0512)):
        others = ps[:i] + ps[i + 1:]
        h = sf.haircut_sharpe(sr_with_p_value(ps[i], 10), 120, 6, 12, "holm", other_p_values=others)
        assert h["p_single"] == pytest.approx(ps[i], rel=1e-9) and h["exact"]
        assert h["p_adjusted"] == pytest.approx(holm_p, abs=1e-9)
        b = sf.haircut_sharpe(sr_with_p_value(ps[i], 10), 120, 6, 12, "bhy", other_p_values=others)
        assert round(b["p_adjusted"], 4) == 0.0496 and b["exact"]
        assert b["haircut_sr_annual"] == pytest.approx(sr_with_p_value(b["p_adjusted"], 10), rel=1e-9)
    with pytest.raises(ValueError):
        sf.haircut_sharpe(1.0, 120, 6, 12, "holm", other_p_values=[0.1, 0.2])  # 5 others expected
    with pytest.raises(ValueError):
        sf.haircut_sharpe(1.0, 120, 3, 12, "bhy", other_p_values=[0.1, 1.2])


def test_haircut_sharpe_without_the_other_p_values_returns_bounds():
    rng = np.random.default_rng(37)
    base = sf.haircut_sharpe(1.0, 120, 30, 12, "bonferroni")
    holm = sf.haircut_sharpe(1.0, 120, 30, 12, "holm")
    bhy = sf.haircut_sharpe(1.0, 120, 30, 12, "bhy")
    assert holm["p_adjusted"] == base["p_adjusted"] and not holm["exact"] and holm["note"]
    c30 = sum(1 / j for j in range(1, 31))
    assert bhy["p_adjusted"] == pytest.approx(min(1.0, 30 * c30 * base["p_single"]), rel=1e-12) and not bhy["exact"]
    assert bhy["haircut_sr_annual"] < base["haircut_sr_annual"] < 1.0
    for _ in range(40):
        others = list(rng.uniform(0, 1, 29) ** 3)
        # whatever the other tests are, the exact adjustment is never above the bound
        assert sf.haircut_sharpe(1.0, 120, 30, 12, "holm", other_p_values=others)["p_adjusted"] <= holm["p_adjusted"] + 1e-15
        assert sf.haircut_sharpe(1.0, 120, 30, 12, "bhy", other_p_values=others)["p_adjusted"] <= bhy["p_adjusted"] + 1e-15
    # CLOSED FORM: the Holm bound is attained when this is the most significant test, the BHY bound when no other
    # test is significant at all
    weak = [1.0] * 29
    assert sf.haircut_sharpe(1.0, 120, 30, 12, "holm", other_p_values=weak)["p_adjusted"] == pytest.approx(holm["p_adjusted"], rel=1e-12)
    assert sf.haircut_sharpe(1.0, 120, 30, 12, "bhy", other_p_values=weak)["p_adjusted"] == pytest.approx(bhy["p_adjusted"], rel=1e-12)


def test_haircut_sharpe_t_distribution():
    # BRUTE FORCE: integrate the Student-t density (written out here) from t to infinity; REFERENCE: 0.000926
    df, t = 239.0, 0.75 * math.sqrt(20)
    const = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    tail, _ = integrate.quad(lambda u: const * (1 + u * u / df) ** (-(df + 1) / 2), t, math.inf)
    r = sf.haircut_sharpe(0.75, 240, 200, 12, "sidak", dist="t")
    assert r["p_single"] == pytest.approx(2 * tail, rel=1e-7)
    assert r["p_single"] == pytest.approx(0.000926, abs=5e-7)
    assert r["haircut_sr_annual"] == pytest.approx(0.308414, abs=5e-6)  # REFERENCE (fact-check)
    # BRUTE FORCE for the same number: bisect the integrated density for the t whose two-sided tail is 1 - (1 - p)^200
    target = (1 - (1 - 2 * tail) ** 200) / 2
    lo, hi = 0.0, t
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if integrate.quad(lambda u: const * (1 + u * u / df) ** (-(df + 1) / 2), mid, math.inf)[0] > target:
            lo = mid
        else:
            hi = mid
    assert r["haircut_sr_annual"] == pytest.approx(0.5 * (lo + hi) / math.sqrt(20), rel=1e-6)
    assert r["haircut_sr_annual"] < sf.haircut_sharpe(0.75, 240, 200, 12, "sidak")["haircut_sr_annual"]
    assert sf.haircut_sharpe(0.75, 240, 1, 12, "bonferroni", dist="t")["haircut"] == pytest.approx(0.0, abs=1e-9)


def test_haircut_sharpe_edges():
    neg = sf.haircut_sharpe(-0.75, 240, 200, 12, "sidak")
    pos = sf.haircut_sharpe(0.75, 240, 200, 12, "sidak")
    assert neg["haircut_sr_annual"] == -pos["haircut_sr_annual"] and neg["haircut"] == pytest.approx(pos["haircut"], rel=1e-12)
    zero = sf.haircut_sharpe(0.0, 240, 200, 12)
    assert zero["haircut_sr_annual"] == 0.0 and zero["haircut"] is None and zero["p_adjusted"] == 1.0
    wiped = sf.haircut_sharpe(0.3, 240, 100000, 12)  # nothing survives 100,000 tests at t = 1.3
    assert wiped["p_adjusted"] == 1.0 and wiped["haircut_sr_annual"] == 0.0 and wiped["haircut"] == 1.0
    huge = sf.haircut_sharpe(12.0, 2400, 50, 12)  # t = 170: p underflows to 0, nothing to take off
    assert huge["haircut"] == pytest.approx(0.0, abs=1e-12)
    strong = sf.haircut_sharpe(3.0, 240, 1000, 12)  # t = 13.4: p = 5e-41 must not round to a haircut of 100% or 0%
    assert 0.0 < strong["haircut"] < 0.12
    for bad in ({"n_obs": 1}, {"n_tests": 0}, {"method": "fdr"}, {"dist": "cauchy"}, {"periods_per_year": 0}, {"n_tests": 2.5}):
        kwargs = {"sr_annual": 1.0, "n_obs": 240, "n_tests": 10, "periods_per_year": 12}
        kwargs.update(bad)
        with pytest.raises(ValueError):
            sf.haircut_sharpe(**kwargs)


def test_sharpe_t_stat_and_the_hlz_hurdle():
    assert sf.HLZ_T_HURDLE == 3.0
    r = sf.sharpe_t_stat(2.5 / math.sqrt(250), 1250)  # annual Sharpe 2.5 over 5 years: t = 2.5 * sqrt(5)
    assert r["t"] == pytest.approx(2.5 * math.sqrt(5), rel=1e-12) and r["passes_hurdle"] and r["hurdle"] == 3.0
    # PUBLISHED: Harvey, Liu & Zhu (2016): a t-statistic of 3.0 corresponds to a p-value of 0.27%
    at_hurdle = sf.sharpe_t_stat(3.0 / 10, 100)
    assert round(100 * at_hurdle["p_two_sided"], 2) == 0.27 and not at_hurdle["passes_hurdle"]  # strictly greater
    assert at_hurdle["p_one_sided"] == pytest.approx(at_hurdle["p_two_sided"] / 2, rel=1e-12)
    # PUBLISHED: same paper: the Bonferroni hurdle for 316 tested factors at 5% is t = 3.78
    assert 316 * sf.sharpe_t_stat(3.78, 1)["p_two_sided"] == pytest.approx(0.05, rel=0.02)
    assert sf.sharpe_t_stat(-0.2, 100)["p_one_sided"] > 0.97 and not sf.sharpe_t_stat(-0.5, 100)["passes_hurdle"]
    strict_json(r)
    with pytest.raises(ValueError):
        sf.sharpe_t_stat(0.1, 0)


# ------------------------------------------------------------------------ splitters


def brute_force_train(n, test, label_horizon, embargo):
    """Train rows by definition: no label-window overlap with a test row, and not inside an embargo after a test run."""
    test = set(test)
    keep = []
    for i in range(n):
        if i in test:
            continue
        overlap = any(i <= j + label_horizon - 1 and j <= i + label_horizon - 1 for j in test)
        run_ends = [j for j in test if j + 1 not in test]
        embargoed = any(j + label_horizon - 1 < i <= j + label_horizon - 1 + embargo for j in run_ends)
        if not overlap and not embargoed:
            keep.append(i)
    return keep


def test_purged_kfold_reference_example():
    # REFERENCE: n = 100, labels spanning [i, i + 5] (label_horizon = 6), 5 folds; test block [40, 59]:
    # purged {35..39} and {60..64}, an embargo of 1 adds {65}; train sizes 70 and 69
    train, test = sf.purged_kfold(100, 5, label_horizon=6)[2]
    assert test == list(range(40, 60))
    assert sorted(set(range(100)) - set(train) - set(test)) == list(range(35, 40)) + list(range(60, 65))
    assert len(train) == 70
    train, test = sf.purged_kfold(100, 5, label_horizon=6, embargo=1)[2]
    assert sorted(set(range(100)) - set(train) - set(test)) == list(range(35, 40)) + list(range(60, 66))
    assert len(train) == 69
    first_train, first_test = sf.purged_kfold(100, 5, label_horizon=6, embargo=1)[0]
    assert first_test == list(range(20)) and first_train == list(range(26, 100))  # nothing to purge before the first fold
    last_train, last_test = sf.purged_kfold(100, 5, label_horizon=6, embargo=1)[4]
    assert last_test == list(range(80, 100)) and last_train == list(range(75))


@pytest.mark.parametrize("n, k, horizon, embargo", [
    (30, 3, 1, 0), (30, 3, 4, 0), (31, 4, 3, 2), (50, 5, 2, 5), (17, 17, 1, 0), (40, 2, 5, 3), (23, 5, 2, 1), (60, 6, 1, 4),
])
def test_purged_kfold_matches_brute_force(n, k, horizon, embargo):
    folds = sf.purged_kfold(n, k, horizon, embargo)
    assert len(folds) == k
    assert sorted(i for _, test in folds for i in test) == list(range(n))  # the test folds partition the rows
    expected_blocks = [list(b) for b in np.array_split(np.arange(n), k)]
    for (train, test), block in zip(folds, expected_blocks):
        assert test == block and train == sorted(train)
        assert all(isinstance(i, int) for i in train + test)
        assert train == brute_force_train(n, test, horizon, embargo)
        # no training label window touches a test label window
        assert all(abs(i - j) >= horizon for i in train for j in test)
    if horizon == 1 and embargo == 0:
        assert all(sorted(train + test) == list(range(n)) for train, test in folds)  # plain K-fold
    strict_json(folds)


def test_purged_kfold_failure_conditions():
    for args in ((10, 1), (10, 11), (1, 2), (10, 2, 0), (10, 2, 1, -1), (10.5, 2)):
        with pytest.raises(ValueError):
            sf.purged_kfold(*args)
    with pytest.raises(ValueError, match="no training rows"):
        sf.purged_kfold(10, 2, label_horizon=6)


def test_cpcv_counts_and_path_table():
    # REFERENCE: (N, k) -> splits / paths: (6,2) 15/5, (10,2) 45/9, (10,8) 45/36, (16,8) 12870/6435
    for (g, k), (n_splits, n_paths) in {(6, 2): (15, 5), (10, 2): (45, 9), (10, 8): (45, 36), (16, 8): (12870, 6435)}.items():
        c = sf.cpcv_splits(g, k)
        assert c["n_splits"] == len(c["splits"]) == n_splits == math.comb(g, k)
        assert c["n_paths"] == len(c["paths"]) == n_paths
        assert c["n_paths"] * g == k * n_splits  # CLOSED FORM: phi = (k / N) C(N, k)
        assert c["train_fraction"] == pytest.approx(1 - k / g, rel=1e-12)
    # REFERENCE: CPCV(6, 2): split ids testing each group, in path order
    c = sf.cpcv_splits(6, 2)
    by_group = [[path[g] for path in c["paths"]] for g in range(6)]
    assert by_group == [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [1, 5, 9, 10, 11], [2, 6, 9, 12, 13], [3, 7, 10, 12, 14], [4, 8, 11, 13, 14]]
    assert c["splits"][0] == {"id": 0, "test_groups": [0, 1], "train_groups": [2, 3, 4, 5]}
    strict_json(c)


@pytest.mark.parametrize("g, k", [(4, 1), (5, 2), (6, 3), (7, 5), (8, 4)])
def test_cpcv_paths_use_every_tested_group_exactly_once(g, k):
    # BRUTE FORCE: enumerate the (split, tested group) pairs and check the path table is a perfect assignment of them
    c = sf.cpcv_splits(g, k)
    pairs = {(s["id"], grp) for s in c["splits"] for grp in s["test_groups"]}
    used = [(sid, grp) for path in c["paths"] for grp, sid in enumerate(path)]
    assert len(used) == len(set(used)) == len(pairs) and set(used) == pairs
    for s in c["splits"]:
        assert sorted(s["test_groups"] + s["train_groups"]) == list(range(g)) and len(s["test_groups"]) == k
    assert [tuple(s["test_groups"]) for s in c["splits"]] == list(combinations(range(g), k))


@pytest.mark.parametrize("n, g, k, horizon, embargo", [(60, 6, 2, 1, 0), (61, 6, 2, 4, 2), (50, 5, 3, 3, 1), (40, 8, 4, 2, 0)])
def test_cpcv_row_ranges_are_purged_around_every_test_block(n, g, k, horizon, embargo):
    c = sf.cpcv_splits(g, k, n=n, label_horizon=horizon, embargo=embargo)
    groups = [list(b) for b in np.array_split(np.arange(n), g)]
    for s in c["splits"]:
        test = sorted(i for grp in s["test_groups"] for i in groups[grp])
        assert [i for a, b in s["test_ranges"] for i in range(a, b)] == test
        train = [i for a, b in s["train_ranges"] for i in range(a, b)]
        assert train == brute_force_train(n, test, horizon, embargo)
        assert all(a < b for a, b in s["train_ranges"] + s["test_ranges"])
    strict_json(c)


def test_cpcv_failure_conditions():
    for args in ((1, 1), (5, 0), (5, 5), (5, 6), (5.5, 2)):
        with pytest.raises(ValueError):
            sf.cpcv_splits(*args)
    with pytest.raises(ValueError):
        sf.cpcv_splits(6, 2, n=5)
    with pytest.raises(ValueError):
        sf.cpcv_splits(6, 2, n=60, label_horizon=0)
    assert "train_ranges" not in sf.cpcv_splits(6, 2)["splits"][0]


def check_partition(parts, n, sizes, gap):
    """BRUTE FORCE: order, sizes, bounds, and exactly ``gap`` unused rows between adjacent slices."""
    assert [p["name"] for p in parts] == [name for name, size in sizes if size > 0]
    assert [p["end"] - p["start"] for p in parts] == [size for _, size in sizes if size > 0]
    assert parts[0]["start"] >= 0 and parts[-1]["end"] == n
    for a, b in zip(parts, parts[1:]):
        assert b["start"] - a["end"] == gap
    rows = [i for p in parts for i in range(p["start"], p["end"])]
    assert len(rows) == len(set(rows)) and rows == sorted(rows)


def test_chronological_partition_layout():
    # HAND: 2520 days, selection 314, four confirmation slices of 252, vault 252, gap 41 (label horizon 21 -> 20, plus an
    # embargo of 21): 6 boundaries cost 246 rows, leaving 2520 - 314 - 1008 - 252 - 246 = 700 for training
    parts = sf.chronological_partition(2520, None, 314, 4, 252, 252, 41)
    assert parts[0] == {"name": "train", "start": 0, "end": 700}
    assert parts[1] == {"name": "selection", "start": 741, "end": 1055}
    assert parts[-1] == {"name": "vault", "start": 2268, "end": 2520}
    check_partition(parts, 2520, [("train", 700), ("selection", 314)] + [(f"confirm_{i}", 252) for i in (1, 2, 3, 4)] + [("vault", 252)], 41)
    assert sf.chronological_partition(2520, 700, 314, 4, 252, 252, 41) == parts
    strict_json(parts)
    # fewer rows needed than available: right-aligned, the oldest rows stay unused and the vault is the latest data
    parts = sf.chronological_partition(2520, 500, 314, 4, 252, 252, 41)
    assert parts[0] == {"name": "train", "start": 200, "end": 700} and parts[-1]["end"] == 2520


def test_chronological_partition_random_layouts():
    rng = np.random.default_rng(38)
    for _ in range(200):
        train, sel, k, conf, vault, gap = (int(v) for v in rng.integers(0, 40, 6))
        k = k % 5
        sizes = [("train", train), ("selection", sel)] + [(f"confirm_{i + 1}", conf) for i in range(k)] + [("vault", vault)]
        live = [s for s in sizes if s[1] > 0]
        if not live:
            continue
        needed = sum(s for _, s in live) + gap * (len(live) - 1)
        n = needed + int(rng.integers(0, 30))
        check_partition(sf.chronological_partition(n, train, sel, k, conf, vault, gap), n, sizes, gap)
        if needed > 1:
            with pytest.raises(ValueError, match="short"):
                sf.chronological_partition(needed - 1, train, sel, k, conf, vault, gap)
        tail = [s for s in sizes[1:] if s[1] > 0]
        room = n - sum(s for _, s in tail) - gap * len(tail)  # what n_train = None hands to the training slice
        if room >= 1:
            filled = sf.chronological_partition(n, None, sel, k, conf, vault, gap)
            assert filled[0] == {"name": "train", "start": 0, "end": room}
            check_partition(filled, n, [("train", room)] + sizes[1:], gap)
        else:
            with pytest.raises(ValueError, match="training row"):
                sf.chronological_partition(n, None, sel, k, conf, vault, gap)


def test_chronological_partition_failure_conditions():
    with pytest.raises(ValueError, match="4 short"):
        sf.chronological_partition(100, 50, 20, 2, 10, 10, 1)  # HAND: 50 + 20 + 2 * 10 + 10 = 100 rows plus 4 gaps of 1
    with pytest.raises(ValueError):
        sf.chronological_partition(100, None, 40, 3, 20, 10, 0)  # nothing left for training
    with pytest.raises(ValueError):
        sf.chronological_partition(100, 10, -1, 1, 10, 10, 0)
    with pytest.raises(ValueError):
        sf.chronological_partition(100, 0, 0, 0, 10, 0, 0)
    with pytest.raises(ValueError):
        sf.chronological_partition(100.5, 10, 10, 1, 10, 10, 0)
    assert sf.chronological_partition(30, 10, 0, 2, 5, 0, 5) == [
        {"name": "train", "start": 0, "end": 10}, {"name": "confirm_1", "start": 15, "end": 20}, {"name": "confirm_2", "start": 25, "end": 30}]


# -------------------------------------------------------------------- slice lengths


def test_sharpe_slice_length_reference_values():
    # REFERENCE (with z = Phi^-1(0.95), 80% power, daily data): annual Sharpe 1.0 needs 1561 observations (6.19 years),
    # 0.5 needs 6235 (24.7 years), 2.0 needs 393 (1.56 years)
    for sr, periods, years in ((1.0, 1561, 6.19), (0.5, 6235, 24.7), (2.0, 393, 1.56)):
        r = sf.sharpe_slice_length(sr, 252, z=Z95, power=0.8)
        assert abs(r["periods_exact"] - periods) <= 0.5
        assert r["years"] == pytest.approx(years, abs=0.05)
        assert r["periods"] == math.ceil(r["periods_exact"])
    # HAND: (1.645 + 0.841621)^2 * 252 * (1 + 1 / 504) = 6.183285 * 252 * 1.001984 = 1561.28
    assert sf.sharpe_slice_length(1.0)["periods_exact"] == pytest.approx(1561.28, abs=0.01)
    assert sf.sharpe_slice_length(1.0)["periods"] == 1562
    strict_json(sf.sharpe_slice_length(1.0))


def test_sharpe_slice_length_inverts_the_power_formula():
    # CLOSED FORM: power = Phi(s sqrt(T) / sqrt(1 + s^2 / 2) - z)
    for sr, ppy, z, power in ((1.0, 252, 1.645, 0.8), (0.7, 12, 1.96, 0.9), (3.0, 52, 1.0, 0.5)):
        t = sf.sharpe_slice_length(sr, ppy, z, power)["periods_exact"]
        s = sr / math.sqrt(ppy)
        assert sc.norm_cdf(s * math.sqrt(t) / math.sqrt(1 + s * s / 2) - z) == pytest.approx(power, abs=1e-9)
    for bad in ((0.0,), (-1.0,), (1.0, 0), (1.0, 252, 1.645, 1.0), (1.0, 252, 1.645, 0.0)):
        with pytest.raises(ValueError):
            sf.sharpe_slice_length(*bad)


def test_sharpe_slice_length_delivers_the_power_it_promises():
    # MONTE CARLO: annual Sharpe 3 on daily data; the gate "SR_hat / SE >= 1.645" with SE = sqrt((1 + SR_hat^2/2) / T)
    # must pass about 80% of the time at the computed length.  4000 runs: standard error 0.0063, band 3.5 of them.
    t = sf.sharpe_slice_length(3.0, 252)["periods"]
    s = 3.0 / math.sqrt(252)
    x = np.random.default_rng(39).standard_normal((4000, t)) + s
    sr = x.mean(axis=1) / x.std(axis=1, ddof=1)
    passed = np.mean(sr / np.sqrt((1 + sr * sr / 2) / t) >= 1.645)
    assert abs(passed - 0.8) < 3.5 * 0.0063 + 0.005  # + 0.005: the ceiling adds a fraction of a period


def test_paired_sharpe_slice_length_reference_values():
    # REFERENCE (z = Phi^-1(0.95), 80% power, daily data): a gain of 0.5 in annual Sharpe needs 12464 days at
    # correlation 0, 2493 at 0.8 and 623 at 0.95
    for rho, periods in ((0.0, 12464), (0.8, 2493), (0.95, 623)):
        r = sf.paired_sharpe_slice_length(0.5, rho, 252, z=Z95, power=0.8)
        assert abs(r["periods_exact"] - periods) <= 0.5
        assert r["periods"] == math.ceil(r["periods_exact"]) and r["years"] == pytest.approx(r["periods_exact"] / 252, rel=1e-12)
    # CLOSED FORM: proportional to (1 - rho) and to 1 / gain^2
    base = sf.paired_sharpe_slice_length(0.5, 0.0)["periods_exact"]
    assert sf.paired_sharpe_slice_length(0.5, 0.9)["periods_exact"] == pytest.approx(0.1 * base, rel=1e-12)
    assert sf.paired_sharpe_slice_length(1.0, 0.0)["periods_exact"] == pytest.approx(base / 4, rel=1e-12)
    assert sf.paired_sharpe_slice_length(0.5, -1.0)["periods_exact"] == pytest.approx(2 * base, rel=1e-12)
    for bad in ((0.0, 0.5), (0.5, 1.0), (0.5, 1.2), (0.5, -1.1), (0.5, 0.5, 0)):
        with pytest.raises(ValueError):
            sf.paired_sharpe_slice_length(*bad)


def paired_gate_pass_rate(sr_a, sr_b, rho, t, sims, seed):
    """Share of simulated slices on which (SRa_hat - SRb_hat) / SE >= 1.645, SE from the Memmel formula with sample values."""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((sims, t))
    a = common + sr_a
    b = rho * common + math.sqrt(1 - rho * rho) * rng.standard_normal((sims, t)) + sr_b
    sra, srb = a.mean(axis=1) / a.std(axis=1, ddof=1), b.mean(axis=1) / b.std(axis=1, ddof=1)
    ac, bc = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    r = (ac * bc).sum(axis=1) / np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    se = np.sqrt((2 - 2 * r + 0.5 * (sra**2 + srb**2 - 2 * sra * srb * r * r)) / t)
    return float(np.mean((sra - srb) / se >= 1.645)), float((sra - srb).std(ddof=1))


def test_paired_sharpe_slice_length_delivers_the_power_it_promises():
    # MONTE CARLO: challenger with annual Sharpe 1, incumbent 0, correlation 0.9, daily data.
    # 4000 runs: standard error 0.0063, band 3.5 of them plus 0.005 for the ceiling.
    t = sf.paired_sharpe_slice_length(1.0, 0.9, 252)["periods"]
    passed, _ = paired_gate_pass_rate(1.0 / math.sqrt(252), 0.0, 0.9, t, 4000, seed=40)
    assert abs(passed - 0.8) < 3.5 * 0.0063 + 0.005


def test_paired_sharpe_slice_length_with_the_incumbent_level():
    # REFERENCE: sd(SRa_hat - SRb_hat) at T = 1000 for per-period Sharpe ratios 0.5 and 0.3 is 0.03365 at
    # correlation 0.5 and 0.01576 at 0.9 (Jobson-Korkie / Memmel formula; simulated 0.03387 and 0.01582)
    for rho, sd in ((0.5, 0.03365), (0.9, 0.01576)):
        r = sf.paired_sharpe_slice_length(0.2, rho, 1, incumbent_sr_annual=0.3)
        assert math.sqrt(r["variance_factor"] / 1000) == pytest.approx(sd, abs=5e-6)
        # MONTE CARLO at T = 400 (the formula scales as 1 / sqrt(T)): 3000 simulated pairs; the standard error of a
        # standard deviation is sd / sqrt(6000) = 1.3%
        _, sim_sd = paired_gate_pass_rate(0.5, 0.3, rho, 400, 3000, seed=int(100 * rho))
        assert sim_sd == pytest.approx(math.sqrt(r["variance_factor"] / 400), rel=0.045)
    # HAND: monthly data, incumbent annual Sharpe 1.0, challenger 1.5, correlation 0.9: per period b = 0.288675,
    # a = 0.433013, so v = 0.2 + (0.1875 + 0.083333 - 2 * 0.125 * 0.81) / 2 = 0.234167 against 0.2 without the level
    full = sf.paired_sharpe_slice_length(0.5, 0.9, 12, incumbent_sr_annual=1.0)
    short = sf.paired_sharpe_slice_length(0.5, 0.9, 12)
    assert full["variance_factor"] == pytest.approx(0.234167, abs=5e-7) and short["variance_factor"] == pytest.approx(0.2, abs=1e-12)
    assert full["periods_exact"] / short["periods_exact"] == pytest.approx(1.1708, abs=5e-5)
    assert full["periods"] == 70 and short["periods"] == 60
    # MONTE CARLO: the short form is under-powered here and the full form is not (10000 runs: standard error 0.004;
    # with 60-70 monthly observations the normal approximation itself costs a point or two of power)
    power_full, _ = paired_gate_pass_rate(1.5 / math.sqrt(12), 1.0 / math.sqrt(12), 0.9, full["periods"], 10000, seed=41)
    power_short, _ = paired_gate_pass_rate(1.5 / math.sqrt(12), 1.0 / math.sqrt(12), 0.9, short["periods"], 10000, seed=42)
    assert abs(power_full - 0.8) < 0.03
    assert power_short < power_full - 0.02
    # the level of the incumbent matters, not only the gap; with a zero incumbent only d^2 / 2 is added
    zero = sf.paired_sharpe_slice_length(0.5, 0.9, 12, incumbent_sr_annual=0.0)
    assert zero["variance_factor"] == pytest.approx(0.2 + 0.5 * (0.5 / math.sqrt(12)) ** 2, rel=1e-12)
    strict_json(full)


# ----------------------------------------------------------------------- look-ahead


def trailing_mean(x):
    """Causal: the mean of the last five bars, NaN while warming up."""
    c = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0.0))
    out = np.full(len(x), np.nan)
    out[4:] = (c[5:] - c[:-5]) / 5.0
    return out


def full_sample_zscore(x):
    return (x - x.mean()) / x.std()


def centred_mean(x):
    out = np.full(len(x), np.nan)
    out[2:-2] = (x[:-4] + x[1:-3] + x[2:-2] + x[3:-1] + x[4:]) / 5.0
    return out


def next_bar(x):
    out = np.full(len(x), np.nan)
    out[:-1] = x[1:]
    return out


@pytest.fixture(scope="module")
def noise_returns():
    return np.random.default_rng(3).standard_normal(600) * 0.01


CUTS = [50, 123, 300, 598]


def test_lookahead_check_passes_a_causal_function(noise_returns):
    r = sf.lookahead_check(trailing_mean, noise_returns, CUTS, truncation=True)
    assert r == {"ok": True, "violations": [], "cuts_checked": 4, "n": 600, "seed": 0, "scale": 1.0, "tol": 0.0, "rtol": 0.0,
                 "truncation": True}
    assert sf.lookahead_check(lambda x: np.cumsum(x), noise_returns, CUTS, scale=10.0)["ok"]
    strict_json(r)


def test_lookahead_check_catches_full_sample_and_centred_statistics(noise_returns):
    r = sf.lookahead_check(full_sample_zscore, noise_returns, CUTS)
    assert not r["ok"] and [v["cut"] for v in r["violations"]] == CUTS
    assert all(v["kind"] == "perturbation" and v["first_index"] == 0 and v["n_rows_changed"] == v["cut"] + 1 for v in r["violations"])
    assert all(v["max_abs_diff"] > 0 for v in r["violations"])
    # HAND: a centred 5-bar window at row s uses rows s-2 .. s+2, so for a cut at t exactly rows t-1 and t change
    r = sf.lookahead_check(centred_mean, noise_returns, [50, 123, 300])
    assert [(v["cut"], v["first_index"], v["n_rows_changed"]) for v in r["violations"]] == [(50, 49, 2), (123, 122, 2), (300, 299, 2)]
    # HAND: the last possible cut perturbs row 599 only; the last defined centred value is at row 597 (rows 595 .. 599)
    r = sf.lookahead_check(centred_mean, noise_returns, [598])
    assert [(v["cut"], v["first_index"], v["n_rows_changed"]) for v in r["violations"]] == [(598, 597, 1)]
    # HAND: a signal that is simply the next bar's return leaks exactly one row
    r = sf.lookahead_check(next_bar, noise_returns, [10, 400])
    assert [(v["cut"], v["first_index"], v["n_rows_changed"]) for v in r["violations"]] == [(10, 10, 1), (400, 400, 1)]
    strict_json(r)


def test_lookahead_check_truncation_catches_what_noise_cannot(noise_returns):
    def uses_length(x):  # depends on how much future data exists, not on its values
        return np.full(len(x), float(len(x)))

    assert sf.lookahead_check(uses_length, noise_returns, CUTS)["ok"]
    r = sf.lookahead_check(uses_length, noise_returns, CUTS, truncation=True)
    assert not r["ok"] and {v["kind"] for v in r["violations"]} == {"truncation"} and len(r["violations"]) == 4
    r = sf.lookahead_check(full_sample_zscore, noise_returns, [100], truncation=True)
    assert [v["kind"] for v in r["violations"]] == ["perturbation", "truncation"]


def test_lookahead_check_tolerance_and_multidimensional_data():
    rng = np.random.default_rng(41)
    x = rng.standard_normal((80, 3, 2))
    x[:, 1, 0] = 5.0  # a column without variation still gets perturbed (sd falls back to 1)

    def causal(a):
        return np.cumsum(a, axis=0)[:, :, 0]

    def leaky(a):
        return a[:, 1, 0] - a[:, 1, 0].mean()

    assert sf.lookahead_check(causal, x, [10, 40, 78])["ok"]
    assert not sf.lookahead_check(leaky, x, [40])["ok"]
    # a constant 0.1 has a float standard deviation of 1.4e-17, not 0: noise of that size would hide the leak
    flat = np.full(37, 0.1)
    assert 0.0 < flat.std() < 1e-15
    assert not sf.lookahead_check(lambda a: a - a.mean(), flat, [5, 20])["ok"]
    assert not sf.lookahead_check(lambda a: a - a.mean(), np.zeros(30), [5, 20])["ok"]
    gappy = rng.standard_normal((60, 2))
    gappy[:7, 0] = np.nan  # a warm-up of missing values; the second column is entirely missing
    gappy[:, 1] = np.nan
    assert sf.lookahead_check(lambda a: np.nancumsum(a, axis=0), gappy, [20, 40])["ok"]
    assert not sf.lookahead_check(lambda a: a - np.nanmean(a[:, :1], axis=0), gappy, [20, 40])["ok"]

    def tiny_leak(a):
        return np.cumsum(a) + 1e-9 * a.sum()

    y = rng.standard_normal(100)
    assert not sf.lookahead_check(tiny_leak, y, [50])["ok"]
    assert sf.lookahead_check(tiny_leak, y, [50], tol=1e-6)["ok"]
    assert sf.lookahead_check(tiny_leak, y, [50])["violations"][0]["max_abs_diff"] < 1e-6

    def level_with_tiny_leak(a):  # values near 100 with a leak of about 1e-8: a relative tolerance is the natural unit
        return 100.0 + 0.01 * np.cumsum(a) + 1e-9 * a.sum()

    assert not sf.lookahead_check(level_with_tiny_leak, y, [50])["ok"]
    assert not sf.lookahead_check(level_with_tiny_leak, y, [50], rtol=1e-13)["ok"]
    assert sf.lookahead_check(level_with_tiny_leak, y, [50], rtol=1e-9)["ok"]
    with pytest.raises(ValueError):
        sf.lookahead_check(level_with_tiny_leak, y, [50], rtol=-1e-9)

    def with_infinities(a):  # equal infinities are equal (their difference is NaN), a flipped one is not
        out = np.cumsum(a)
        out[3] = np.inf
        out[7] = -np.inf if a[-1] == y[-1] else np.inf
        return out

    r = sf.lookahead_check(with_infinities, y, [50])
    assert [(v["first_index"], v["n_rows_changed"], v["max_abs_diff"]) for v in r["violations"]] == [(7, 1, None)]
    strict_json(r)
    assert sf.lookahead_check(lambda a: np.cumsum(a), y.tolist(), [5, 5, 7.0])["cuts_checked"] == 2  # lists, repeated and float cuts


def test_lookahead_check_reports_nondeterministic_functions(noise_returns):
    state = np.random.default_rng(42)

    def unstable(x):
        return np.cumsum(x) + state.standard_normal()

    r = sf.lookahead_check(unstable, noise_returns, CUTS)
    assert not r["ok"] and r["cuts_checked"] == 0 and len(r["violations"]) == 1
    assert r["violations"][0]["kind"] == "nondeterministic" and r["violations"][0]["cut"] is None
    strict_json(r)


def test_lookahead_check_failure_conditions(noise_returns):
    for cuts in ([599], [-1], [], [10.5]):
        with pytest.raises(ValueError):
            sf.lookahead_check(trailing_mean, noise_returns, cuts)
    with pytest.raises(ValueError):
        sf.lookahead_check(lambda x: x[:-1], noise_returns, [10])  # one output row per input row
    with pytest.raises(ValueError):
        sf.lookahead_check(lambda x: "signal", noise_returns, [10])
    with pytest.raises(ValueError):
        sf.lookahead_check(trailing_mean, [1.0], [0])
    with pytest.raises(ValueError):
        sf.lookahead_check(trailing_mean, noise_returns, [10], scale=0.0)
    with pytest.raises(ZeroDivisionError):
        sf.lookahead_check(lambda x: 1 / 0, noise_returns, [10])  # the function's own errors are not swallowed
    data = noise_returns.copy()
    sf.lookahead_check(lambda x: x.__imul__(0.0), data, [10])  # a function that scribbles on its input
    assert np.array_equal(data, noise_returns)


# --------------------------------------------------------------- certificate profile

PROFILE_KEYS = {"selection", "selection_sharpe", "selection_sharpe_annual", "t_stat", "passes_t3_hurdle", "psr", "trials",
                "effective_trials", "avg_trial_correlation", "effective_trials_detail", "expected_max_sharpe",
                "expected_max_sharpe_annual", "dsr", "dsr_detail", "pbo", "pbo_detail", "reality_check_p", "reality_check_detail",
                "spa_p", "spa_detail", "bootstrap_null", "min_track_record_length", "vault_n", "vault_long_enough", "vault",
                "periods_per_year", "reasons", "warnings"}


def check_profile_shape(profile):
    assert set(profile) == PROFILE_KEYS
    assert "profile" not in profile and "error" not in profile  # certify.py merges this dict next to those keys
    strict_json(profile)
    for key in PROFILE_KEYS - {"reasons", "warnings", "periods_per_year"}:
        if profile[key] is None:
            assert profile["reasons"].get(key), f"{key} is None without a reason"
        else:
            assert key not in profile["reasons"]
    assert all(isinstance(w, str) and w for w in profile["warnings"])
    assert profile["dsr"] is None or isinstance(profile["dsr"], float)  # certify.py reads profile["dsr"] as a number


@pytest.fixture(scope="module")
def skilled_run():
    rng = np.random.default_rng(43)
    x = rng.standard_normal((400, 12)) * 0.01
    x[:, 3] += 0.0035  # per-period Sharpe 0.35: t about 7
    vault = rng.standard_normal(250) * 0.01 + 0.0035
    return x, vault


def test_certificate_profile_for_a_skilled_champion(skilled_run):
    x, vault = skilled_run
    p = sf.certificate_profile(x[:, 3].tolist(), x, vault.tolist(), 252.0, B=499)
    check_profile_shape(p)
    s = sf.sharpe_stats(x[:, 3], 252.0)
    assert p["selection"]["sr"] == pytest.approx(s["sr"], rel=1e-12) and p["selection_sharpe_annual"] == pytest.approx(s["sr_annual"], rel=1e-12)
    assert p["t_stat"] == pytest.approx(s["sr"] * 20.0, rel=1e-12) and p["passes_t3_hurdle"] is True
    assert p["psr"] == pytest.approx(sf.psr_from_returns(x[:, 3])["psr"], rel=1e-12)
    assert p["trials"] == 12 and 8.0 < p["effective_trials"] < 14.0 and abs(p["avg_trial_correlation"]) < 0.1
    direct = sf.dsr_from_trials(x[:, 3], x, seed=0)
    assert p["dsr"] == direct["dsr"] and p["dsr"] > 0.99
    assert p["expected_max_sharpe"] == direct["sr0"]
    assert p["expected_max_sharpe_annual"] == pytest.approx(direct["sr0"] * math.sqrt(252), rel=1e-12)
    assert p["pbo"] == sf.pbo_cscv(x, n_blocks=16)["pbo"] and p["pbo"] <= 0.1 and p["pbo_detail"]["n_blocks"] == 16
    assert p["reality_check_p"] == sf.reality_check(x, B=499, seed=0)["p_value"] and p["reality_check_p"] < 0.01
    assert p["spa_p"] == sf.spa_test(x, B=499, seed=0)["p_consistent"] and p["spa_p"] < 0.01 and p["spa_detail"]["best"] == 3
    trl = sf.min_track_record_length(s["sr"], 0.0, s["skew"], s["kurt"])["min_trl"]
    assert p["min_track_record_length"] == pytest.approx(trl, rel=1e-12)
    assert p["vault_n"] == 250 and p["vault_long_enough"] is True and p["vault"]["n"] == 250
    assert p["vault"]["psr"] == pytest.approx(sf.psr_from_returns(vault)["psr"], rel=1e-12)
    assert p["warnings"] == []
    assert p["reality_check_detail"]["B"] == 499 and p["spa_detail"]["B"] == 499
    assert sf.certificate_profile(x[:, 3], x, vault, 252.0, B=499) == p  # deterministic, arrays or lists


def test_certificate_profile_for_the_best_of_many_noise_trials():
    rng = np.random.default_rng(44)
    x = rng.standard_normal((300, 40)) * 0.01
    best = int(np.argmax(x.mean(axis=0) / x.std(axis=0, ddof=1)))
    vault = rng.standard_normal(40) * 0.01
    p = sf.certificate_profile(x[:, best], x, vault, 252.0, B=299)
    check_profile_shape(p)
    assert p["psr"] > 0.95  # the undeflated statistic is fooled by the search ...
    assert p["dsr"] < 0.95  # ... the deflated one is not
    assert p["reality_check_p"] > 0.05 and p["spa_p"] > 0.05
    assert p["selection_sharpe"] < p["expected_max_sharpe"] * 1.5
    assert p["vault_long_enough"] is False
    text = " ".join(p["warnings"])
    assert "Deflated Sharpe ratio" in text and "Reality Check" in text and "vault has 40 rows" in text
    assert p["pbo"] >= 0.5 and p["pbo_detail"]["prob_oos_loss"] > 0.1 and "as often as chance" in text


def test_certificate_profile_adds_a_champion_missing_from_the_matrix(skilled_run):
    x, _ = skilled_run
    others = np.delete(x, 3, axis=1)
    p = sf.certificate_profile(x[:, 3], others, None, 252.0, B=199)
    check_profile_shape(p)
    assert p["trials"] == 12 and any("added as one more trial" in w for w in p["warnings"])
    assert p["vault"] is None and p["vault_n"] is None and p["vault_long_enough"] is None
    assert p["min_track_record_length"] is not None
    short = sf.certificate_profile(x[:350, 3], others, None, 252.0, B=199)  # different length: cannot be matched or added
    check_profile_shape(short)
    assert short["trials"] == 11 and any("350 selection rows" in w for w in short["warnings"])


THIN_INPUTS = [
    (None, None, None),
    ([], None, None),
    ([0.01], None, None),
    ([0.01] * 30, None, None),
    ([0.01, float("nan"), 0.02], None, None),
    ("not returns", None, None),
    ([0.01, -0.02, 0.03], None, [0.01]),
    ([0.01, -0.02, 0.03], [[0.01], [-0.02], [0.03]], [0.0, 0.0, 0.0]),
    ([0.01, -0.02, 0.03], [[0.01, 0.0], [-0.02, 0.0], [0.03, 0.0]], None),
    (None, [[0.01, 0.02], [0.0, -0.01], [0.02, 0.01], [0.0, 0.03]], None),
    ([0.01, -0.02, 0.03], [], None),
    ([0.01, -0.02, 0.03], [[float("nan"), 1.0]], None),
    ([0.01, -0.02, 0.03], "matrix", "vault"),
    ([0.01, -0.02, 0.03, 0.0, 0.01], np.zeros((5, 6)), [float("inf"), 0.0]),
    ([-0.01, -0.02, -0.03, -0.015], None, [0.01, 0.02, -0.01]),
]


@pytest.mark.parametrize("champion, matrix, vault", THIN_INPUTS)
def test_certificate_profile_never_raises_on_thin_input(champion, matrix, vault):
    p = sf.certificate_profile(champion, matrix, vault, 252.0)
    check_profile_shape(p)
    assert p["dsr"] is None and p["pbo"] is None


def test_certificate_profile_thin_matrix_and_bad_settings():
    rng = np.random.default_rng(45)
    x = rng.standard_normal((25, 3)) * 0.01  # 3 trials, 25 rows: no PBO, but the bootstrap tests run
    p = sf.certificate_profile(x[:, 0], x, None, 12.0)
    check_profile_shape(p)
    assert p["pbo"] is None and "4 trials" in p["reasons"]["pbo"]
    assert p["dsr"] is not None and p["reality_check_p"] is not None and p["spa_p"] is not None
    assert any("Only 25 selection observations" in w for w in p["warnings"])
    x = rng.standard_normal((40, 5)) * 0.01  # 40 rows: PBO falls back to 8 blocks
    p = sf.certificate_profile(x[:, 0], x, None, 12.0)
    assert p["pbo_detail"]["n_blocks"] == 8
    x = rng.standard_normal((15, 5)) * 0.01  # 15 rows: too few for PBO and for the bootstrap tests
    p = sf.certificate_profile(x[:, 0], x, None, 12.0)
    check_profile_shape(p)
    assert p["pbo"] is None and "32 rows" in p["reasons"]["pbo"] and "20 rows" in p["reasons"]["reality_check_p"]
    for ppy in (0, -5, None, "daily", float("nan")):
        p = sf.certificate_profile(x[:, 0], x, None, ppy)
        check_profile_shape(p)
        assert p["periods_per_year"] == 1.0 and any("periods_per_year" in w for w in p["warnings"])
    p = sf.certificate_profile(x[:, 0], x, None, 12.0, B="many")
    check_profile_shape(p)
    assert p["reality_check_p"] is None and p["dsr"] is not None


def test_certificate_profile_with_a_single_recorded_trial():
    # one trial on record: nothing to deflate, and the certificate says so instead of presenting DSR = PSR as a pass
    x = np.random.default_rng(49).standard_normal((120, 1)) * 0.01 + 0.004
    p = sf.certificate_profile(x[:, 0], x, None, 252.0)
    check_profile_shape(p)
    assert p["trials"] == 1 and p["effective_trials"] == 1.0 and p["avg_trial_correlation"] is None
    assert p["dsr"] == p["psr"] and p["expected_max_sharpe"] == 0.0
    assert p["pbo"] is None and "4 trials" in p["reasons"]["pbo"]
    assert any("Only one trial" in w for w in p["warnings"])
    with_cash = np.column_stack([x[:, 0], np.zeros(120)])  # the champion and a never-trading baseline
    p = sf.certificate_profile(x[:, 0], with_cash, None, 252.0)
    assert p["trials"] == 2 and p["effective_trials"] == 1.0 and p["dsr"] == p["psr"]
    assert any("never traded" in w for w in p["warnings"]) and any("Only one trial" in w for w in p["warnings"])


def test_certificate_profile_reports_no_significance_below_ten_observations():
    # nine observations with a huge Sharpe ratio: descriptive statistics only, no PSR / DSR / t-statistic to mislead
    rng = np.random.default_rng(48)
    x = rng.standard_normal((9, 4)) * 0.001 + 0.01
    p = sf.certificate_profile(x[:, 0], x, None, 252.0)
    check_profile_shape(p)
    assert p["selection"]["n"] == 9 and p["selection_sharpe"] > 3.0
    for field in ("t_stat", "passes_t3_hurdle", "psr", "dsr", "min_track_record_length"):
        assert p[field] is None and "at least 10" in p["reasons"][field]
    assert p["trials"] == 4 and p["effective_trials"] is not None  # the trial statistics do not need the champion
    assert any("Only 9 selection observations" in w for w in p["warnings"])
    x = rng.standard_normal((10, 4)) * 0.01 + 0.002
    p = sf.certificate_profile(x[:, 0], x, list(x[:5, 0]), 252.0)
    check_profile_shape(p)
    assert p["psr"] is not None and p["dsr"] is not None and p["t_stat"] is not None
    assert any("Only 10 selection observations" in w and "unreliable" in w for w in p["warnings"])
    assert p["vault"]["n"] == 5 and p["vault"]["psr"] is None and "vault.psr" in p["reasons"]


def test_certificate_profile_matches_the_certify_call_shape():
    # certify.py: sf.certificate_profile(champ_unit_scores_or_None, matrix_or_None, vault_unit_scores_or_None, ppy)
    out = {"profile": "finance"}
    out.update(sf.certificate_profile(None, None, None, 1.0))
    assert out["profile"] == "finance" and out["dsr"] is None
    rng = np.random.default_rng(46)
    x = rng.standard_normal((120, 6)) * 0.01
    profile = sf.certificate_profile(list(x[:, 2]), x, list(x[:60, 2]), 252.0)
    assert isinstance(profile["dsr"], float) and 0.0 <= profile["dsr"] <= 1.0


def test_certificate_profile_remaining_warnings_and_reasons(spa_example):
    # a real effect hidden among poor, noisy trials: the Reality Check misses it, the SPA test does not, and the
    # certificate says why
    p = sf.certificate_profile(spa_example[:, 0], spa_example, None, 252.0, B=299)
    check_profile_shape(p)
    assert p["reality_check_p"] > 0.05 and p["spa_p"] < 0.05
    assert any("masking the best one" in w for w in p["warnings"])

    # a champion that loses money: no track record length exists, and the warning says so in words
    rng = np.random.default_rng(50)
    x = rng.standard_normal((80, 5)) * 0.01
    x[:, 0] -= 0.004
    p = sf.certificate_profile(x[:, 0], x, list(x[:30, 0]), 252.0, B=99)
    check_profile_shape(p)
    assert p["selection_sharpe"] < 0 and p["min_track_record_length"] is None
    assert "does not exceed the benchmark" in p["reasons"]["min_track_record_length"]
    assert p["vault_long_enough"] is None and "does not exceed" in p["reasons"]["vault_long_enough"]
    assert any("not positive" in w for w in p["warnings"]) and p["dsr"] < 0.5

    # the champion is usable but the matrix has two rows: every trial statistic fails with its own reason
    p = sf.certificate_profile(x[:, 0], x[:2], None, 252.0)
    check_profile_shape(p)
    assert p["trials"] == 5 and p["psr"] is not None
    for field in ("effective_trials", "avg_trial_correlation", "dsr", "expected_max_sharpe", "pbo", "reality_check_p", "spa_p"):
        assert p[field] is None and p["reasons"][field]
    assert "3 are needed" in p["reasons"]["effective_trials"] and "3 are needed" in p["reasons"]["dsr"]


def test_certificate_profile_spa_budget_and_disagreement(monkeypatch):
    rng = np.random.default_rng(55)
    noise = rng.standard_normal((100, 6)) * 0.01
    # large matrices: fewer SPA resamples, never under 199 ...
    monkeypatch.setattr(sf, "_SPA_WORK", 600 * 250)
    p = sf.certificate_profile(noise[:, 0], noise, None, 252.0, B=499)
    assert p["reality_check_detail"]["B"] == 499 and p["spa_detail"]["B"] == 250
    monkeypatch.setattr(sf, "_SPA_WORK", 1)
    assert sf.certificate_profile(noise[:, 0], noise, None, 252.0, B=499)["spa_detail"]["B"] == 199
    # ... and above the cell limit the SPA test is left out, with a reason, instead of a cheaper liberal variant
    monkeypatch.setattr(sf, "_SPA_MAX_CELLS", 599)
    p = sf.certificate_profile(noise[:, 0], noise, None, 252.0, B=199)
    check_profile_shape(p)
    assert p["spa_p"] is None and "600 cells" in p["reasons"]["spa_p"] and p["reality_check_p"] > 0.05
    assert any("the SPA test was not run" in w for w in p["warnings"])
    monkeypatch.undo()

    # the two tests can disagree the other way round; find a data set where only the Reality Check rejects
    for seed in range(400):
        x = np.random.default_rng(1000 + seed).standard_normal((100, 5)) * 0.01
        x[:, 0] += 0.0022
        if sf.reality_check(x, B=199, seed=0)["p_value"] <= 0.05 < sf.spa_test(x, B=199, seed=0)["p_consistent"]:
            break
    else:
        pytest.fail("no data set on which the Reality Check rejects and the SPA test does not")
    p = sf.certificate_profile(x[:, 0], x, None, 252.0, B=199)
    assert p["reality_check_p"] <= 0.05 < p["spa_p"]
    assert any("the two disagree" in w for w in p["warnings"])


def test_certificate_profile_tests_trials_against_a_benchmark():
    # eight long-only variants of a rising market with a slightly NEGATIVE edge over it, and the market itself as the
    # baseline trial.  Against zero the bootstrap tests reject (the market went up); against the benchmark they do not.
    rng = np.random.default_rng(56)
    market = rng.standard_normal(300) * 0.01 + 0.002
    variants = market[:, None] + rng.standard_normal((300, 8)) * 0.004 - 0.0004
    x = np.column_stack([market, variants])
    zero = sf.certificate_profile(variants[:, 0], x, None, 252.0, B=199)
    bench = sf.certificate_profile(variants[:, 0], x, None, 252.0, B=199, benchmark_returns=market.tolist())
    check_profile_shape(zero)
    check_profile_shape(bench)
    assert zero["bootstrap_null"] == "no trial beats zero" and zero["reality_check_p"] < 0.05 and zero["spa_p"] < 0.05
    assert bench["bootstrap_null"] == "no trial beats the benchmark"
    assert bench["reality_check_p"] > 0.2 and bench["spa_p"] > 0.2
    assert bench["reality_check_detail"]["dropped_constant"] == 1  # the benchmark minus itself
    assert any("'no trial beats the benchmark'" in w for w in bench["warnings"])
    assert bench["dsr"] == zero["dsr"] and bench["pbo"] == zero["pbo"] and bench["psr"] == zero["psr"]
    assert bench["reality_check_p"] == sf.reality_check(x - market[:, None], B=199, seed=0)["p_value"]
    for unusable in (market[:100], "the index", [float("nan")] * 300):
        p = sf.certificate_profile(variants[:, 0], x, None, 252.0, B=199, benchmark_returns=unusable)
        check_profile_shape(p)
        assert p["bootstrap_null"] == "no trial beats zero" and p["reality_check_p"] == zero["reality_check_p"]
        assert any("benchmark returns are unusable" in w for w in p["warnings"])


def test_certificate_profile_reads_near_duplicate_trials_as_such():
    # thirty noisy copies of one profitable strategy: PBO is near one half (the copies outrank each other at random)
    # while the selected copy never loses out of sample.  Find such a data set and check that the certificate says
    # "near-duplicates", not "overfit".
    for seed in range(40):
        rng = np.random.default_rng(2000 + seed)
        base = rng.standard_normal(480) * 0.01 + 0.002
        x = base[:, None] + 0.0005 * rng.standard_normal((480, 30))
        pbo = sf.pbo_cscv(x, n_blocks=16)
        if pbo["pbo"] >= sf.PBO_HIGH and pbo["prob_oos_loss"] <= 0.1:
            break
    else:
        pytest.fail("no near-duplicate data set with PBO >= 0.5 in 40 draws")
    p = sf.certificate_profile(x[:, 0], x, None, 252.0, B=99)
    assert p["pbo"] == pbo["pbo"] and p["avg_trial_correlation"] > 0.99 and p["effective_trials"] < 3.0
    text = " ".join(p["warnings"])
    assert "near-duplicates" in text and "as often as chance" not in text


def test_certificate_profile_inconclusive_pbo_band():
    # MONTE CARLO sanity for the three-band reading: one modestly good trial (per-period Sharpe 0.12, t about 2.1) among
    # 19 noise trials lands between the bands often; find such a data set and check the wording
    rng = np.random.default_rng(51)
    for _ in range(40):
        x = rng.standard_normal((320, 20)) * 0.01
        x[:, 0] += 0.0012
        pbo = sf.pbo_cscv(x, n_blocks=16)["pbo"]
        if sf.PBO_LOW < pbo < sf.PBO_HIGH:
            break
    else:
        pytest.fail("no data set with an inconclusive PBO in 40 draws")
    p = sf.certificate_profile(x[:, 0], x, None, 252.0, B=99)
    assert p["pbo"] == pbo
    assert any("inconclusive" in w for w in p["warnings"]) and not any("as often as chance" in w for w in p["warnings"])


# ------------------------------------------------------ small branches and plumbing


def test_input_validation_helpers():
    with pytest.raises(ValueError):
        sf.reality_check("abc")
    with pytest.raises(ValueError):
        sf.pbo_cscv(np.zeros((4, 3, 2)))  # not a T x N matrix
    with pytest.raises(ValueError):
        sf.pbo_cscv(np.random.default_rng(0).standard_normal((40, 4)), n_blocks=True)  # a bool is not a block count
    with pytest.raises(ValueError):
        sf.psr("high", 10)
    with pytest.raises(ValueError):
        sf.effective_rank(np.zeros((2, 2)))  # no positive eigenvalue
    with pytest.raises(ValueError):
        sf.effective_trials(np.random.default_rng(0).standard_normal((20, 3)), draws=8)
    with pytest.raises(ValueError):
        sf.lookahead_check(trailing_mean, np.arange(10.0), [3], tol=-1.0)
    with pytest.raises(ValueError):
        sf.chronological_partition(0, 1, 1, 1, 1, 1, 0)
    with pytest.raises(ValueError):
        sf.chronological_partition(100, -5, 10, 1, 10, 10, 0)


def test_psr_with_a_zero_standard_error():
    # CLOSED FORM: skew 2, kurt 5 = skew^2 + 1 and SR = 1 make the variance 1 - 2 + 1 = 0: the probability is then
    # 1, 1/2 or 0 according to the side of the benchmark, never a division by zero
    assert sf.psr(1.0, 10, 2.0, 5.0, 0.0) == 1.0
    assert sf.psr(1.0, 10, 2.0, 5.0, 1.0) == 0.5
    assert sf.psr(1.0, 10, 2.0, 5.0, 2.0) == 0.0


def test_json_safe_conversion():
    raw = {"a": np.float64(1.5), "b": np.int64(3), "c": np.bool_(True), "d": float("nan"), "e": (1, np.inf), 5: np.arange(3),
           "f": None, "g": "text", "h": [np.float32(0.5), -np.inf, True]}
    assert sf._json_safe(raw) == {"a": 1.5, "b": 3, "c": True, "d": None, "e": [1, None], "5": [0, 1, 2], "f": None,
                                  "g": "text", "h": [0.5, None, True]}
    out = sf._json_safe(raw)
    assert type(out["a"]) is float and type(out["b"]) is int and type(out["c"]) is bool and type(out["h"][2]) is bool
    strict_json(out)


def test_zmax_inverse_saturates():
    assert sf._zmax_inverse(50.0) == pytest.approx(math.exp(80.0), rel=1e-12)


def test_haircut_sharpe_sidak_at_p_equal_one():
    r = sf.haircut_sharpe(0.0, 240, 50, 12, "sidak")
    assert r["p_single"] == 1.0 and r["p_adjusted"] == 1.0 and r["haircut_sr_annual"] == 0.0 and r["haircut"] is None


def test_batching_does_not_change_the_answers(monkeypatch, spa_example):
    # the chunked loops must give the same statistics whatever the batch size; force many small batches
    rng = np.random.default_rng(52)
    x = rng.standard_normal((96, 7)) * 0.01
    x[:, 4] = x[:, 2]
    one_batch = {"pbo": sf.pbo_cscv(x, n_blocks=8), "pbo_mean": sf.pbo_cscv(x, n_blocks=8, metric="mean"),
                 "eff": sf.effective_trials(x, draws=2048), "rc": sf.reality_check(spa_example, B=999, block=10, seed=1),
                 "spa": sf.spa_test(spa_example, B=299, block=10, seed=1), "spa_full": sf.spa_test(spa_example, B=299, block=10, seed=1, studentize="full")}
    monkeypatch.setattr(sf, "_BATCH", 300)  # 7 batches of combinations, 49 of draws, one resample per batch
    assert sf.pbo_cscv(x, n_blocks=8) == one_batch["pbo"]  # no randomness: identical
    assert sf.pbo_cscv(x, n_blocks=8, metric="mean") == one_batch["pbo_mean"]
    eff = sf.effective_trials(x, draws=2048)
    assert eff["draws"] == 2048 and eff["n_eff_rank"] == one_batch["eff"]["n_eff_rank"]
    assert abs(eff["expected_max_z"] - one_batch["eff"]["expected_max_z"]) < 5 * eff["expected_max_z_se"]
    rc = sf.reality_check(spa_example, B=999, block=10, seed=1)
    assert rc["statistic"] == one_batch["rc"]["statistic"] and rc["B"] == 999
    assert abs(rc["p_value"] - one_batch["rc"]["p_value"]) < 0.08  # two Monte Carlo estimates with standard error 0.015
    for mode, key in (("resample", "spa"), ("full", "spa_full")):
        spa = sf.spa_test(spa_example, B=299, block=10, seed=1, studentize=mode)
        assert spa["statistic"] == one_batch[key]["statistic"] and spa["B"] == 299
        assert spa["p_lower"] <= spa["p_consistent"] <= spa["p_upper"] <= 0.02
    monkeypatch.setattr(sf, "_DRAW_WORK", 49 * 300)  # 7 trials of rank 7: the cap leaves max(256, 300) = 300 draws
    assert sf.effective_trials(x, draws=2048)["draws"] == 300
    monkeypatch.setattr(sf, "_DRAW_WORK", 49)
    assert sf.effective_trials(x, draws=2048)["draws"] == 256  # never fewer than 256


def test_spa_handles_resamples_in_which_a_strategy_never_trades():
    # a strategy with three non-zero returns in 40 rows: many resamples contain none of them, so its resampled
    # standard error is 0 and the full-sample one must be used instead of dividing by zero
    rng = np.random.default_rng(53)
    d = rng.standard_normal((40, 4)) * 0.01
    d[:, 1] = 0.0
    d[[5, 17, 30], 1] = [0.02, -0.01, 0.03]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = sf.spa_test(d, B=199, block=1, seed=0)
        rc = sf.reality_check(d, B=199, block=1, seed=0)
    assert r["n_models"] == 4 and 0.0 < r["p_lower"] <= r["p_consistent"] <= r["p_upper"] <= 1.0
    assert 0.0 < rc["p_value"] <= 1.0
    strict_json(r)


def test_spa_refuses_a_zero_long_run_variance(monkeypatch):
    d = np.random.default_rng(54).standard_normal((30, 3))
    monkeypatch.setattr(sf, "_sb_variance", lambda series, q: np.zeros(series.shape[:-2] + series.shape[-1:]))
    with pytest.raises(ValueError, match="zero long-run variance"):
        sf.spa_test(d, B=19)


# ------------------------------------------------------------------------ interface


def test_public_functions_are_documented_and_do_not_shadow_the_core():
    # `swarm stats <name>` resolves a bare name to the FIRST module that defines it, stats_core first
    mine = {name: fn for name, fn in inspect.getmembers(sf, inspect.isfunction)
            if not name.startswith("_") and fn.__module__ == sf.__name__}
    core = {name for name, fn in inspect.getmembers(sc, inspect.isfunction)
            if not name.startswith("_") and fn.__module__ == sc.__name__}
    assert not set(mine) & core
    required = {"sharpe_stats", "psr", "psr_from_returns", "expected_max_sharpe", "dsr", "dsr_from_trials", "effective_trials",
                "min_track_record_length", "min_backtest_length", "pbo_cscv", "reality_check", "spa_test", "haircut_sharpe",
                "sharpe_t_stat", "purged_kfold", "cpcv_splits", "chronological_partition", "sharpe_slice_length",
                "paired_sharpe_slice_length", "lookahead_check", "certificate_profile"}
    assert required <= set(mine)
    for name, fn in mine.items():
        doc = inspect.getdoc(fn) or ""
        assert len(doc.splitlines()[0]) > 20, f"{name} needs a one-line summary for `swarm stats list`"


def test_selftest_call_shape_for_the_dsr():
    # swarmlab/selftest.py calls sf.dsr(sr, 1250, -3.0, 10.0, n_trials, var_trials) positionally and reads ["dsr"]
    res = sf.dsr(2.5 / math.sqrt(250.0), 1250, -3.0, 10.0, 100, 0.5 / 250.0)
    assert abs(res["dsr"] - 0.9004) <= 2e-3


def test_results_survive_strict_json():
    rng = np.random.default_rng(47)
    x = rng.standard_normal((64, 6)) * 0.01
    for result in (
        sf.sharpe_stats(x[:, 0], 252), sf.sharpe_stats([0.1] * 5), sf.psr(0.1, 50), sf.expected_max_sharpe(10, 0.01),
        sf.effective_trials(x), sf.dsr_from_trials(x[:, 0], x), sf.pbo_cscv(x, n_blocks=8), sf.reality_check(x, B=49),
        sf.spa_test(x, B=49), sf.spa_test(x, B=49, studentize="full"), sf.haircut_sharpe(1.0, 500, 20), sf.haircut_sharpe(1.0, 500, 20, method="bhy"),
        sf.paired_sharpe_slice_length(0.5, 0.8), sf.cpcv_splits(5, 2, n=50, label_horizon=3, embargo=1),
        sf.lookahead_check(trailing_mean, x[:, 0], [10, 30]), sf.bhy_adjusted([0.01, 0.5]),
    ):
        strict_json(result)
