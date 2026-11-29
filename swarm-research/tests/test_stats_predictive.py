import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import itertools
import json
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, special, stats

from swarmlab import stats_predictive as sp

# Known-answer vectors below marked "research vector" come from the research brief
# research__predictive-verification.json (computed there with independent code and cross-checked
# against the R forecast package source, PyPI dieboldmariano, arch, statsmodels and scoringrules).
# Monte Carlo tolerances are stated next to each test as multiples of the binomial standard error
# sqrt(p (1 - p) / reps) of the rejection rate being estimated.

E1 = np.array([1.2, 1.5, 1.1, 0.4, -0.3, -0.9, -1.4, -1.0, -0.2, 0.6, 1.3, 1.6, 0.9, 0.1, -0.7, -1.2, -1.5, -0.8, 0.2, 0.9])
E2 = np.array([0.9, 1.0, 1.0, 0.6, 0.1, -0.5, -0.8, -0.9, -0.5, 0.2, 0.8, 1.1, 0.9, 0.4, -0.2, -0.8, -1.0, -0.8, -0.1, 0.5])
# second pair of the brief: its rectangular long-run variance at h = 3 is negative
N1 = np.array([0.5, -1.2, 0.8, 1.5, -0.3, 0.9, -1.1, 0.4, 1.3, -0.7, 0.2, -1.6, 1.0, 0.6, -0.9, 1.4, -0.2, 0.7, -1.3, 0.1])
N2 = np.array([0.3, -0.8, 1.0, 0.9, -0.5, 0.4, -0.6, 0.7, 0.8, -0.2, 0.5, -1.0, 0.6, 0.9, -0.4, 0.8, -0.6, 0.3, -0.9, 0.4])
X12 = np.array([2.1, 1.4, 3.3, 2.8, 0.9, 1.7, 2.5, 3.9, 3.1, 1.2, 0.8, 2.6])
GATE_D = np.array([0.30, 0.10, 0.20, -0.10, 0.00, 0.10, 0.40, 0.30, 0.50, 0.00, -0.20, 0.10])
GATE_CLUSTERS = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def ma_errors(rng, n, theta):
    """n draws of an MA(len(theta)) process: the error structure of optimal (len(theta)+1)-step forecasts."""
    q = len(theta)
    u = rng.standard_normal(n + q)
    x = u[q:].copy()
    for j, th in enumerate(theta, start=1):
        x += th * u[q - j : n + q - j]
    return x


def within(rate, target, reps, se_multiple=3.0, slack=0.0):
    """Is an estimated rejection rate within se_multiple binomial standard errors (plus slack) of its target?"""
    se = math.sqrt(target * (1.0 - target) / reps)
    return abs(rate - target) <= se_multiple * se + slack


# ============================================================ Diebold-Mariano


def test_dm_hln_research_vector_squared_loss():
    # research vector (spec 1), agreeing with PyPI dieboldmariano to 10 digits
    r1 = sp.dm_test(E1**2, E2**2, h=1, alternative="two-sided")
    assert r1["valid"] and r1["n"] == 20 and r1["df"] == 19
    assert r1["mean_diff"] == pytest.approx(0.4745, abs=1e-12)
    assert r1["lrv"] == pytest.approx(0.272625, abs=1e-6)
    assert r1["dm"] == pytest.approx(4.064139, abs=1e-6)
    assert r1["hln_factor"] == pytest.approx(0.974679, abs=1e-6)
    assert r1["statistic"] == pytest.approx(3.961233, abs=1e-6)
    assert r1["p_value"] == pytest.approx(0.00083713789, rel=1e-6)

    r2 = sp.dm_test(E1**2, E2**2, h=2, alternative="two-sided")
    assert r2["lrv"] == pytest.approx(0.35452472, abs=1e-8)
    assert r2["dm"] == pytest.approx(3.563920, abs=1e-6)
    assert r2["hln_factor"] == pytest.approx(0.924662, abs=1e-6)
    assert r2["statistic"] == pytest.approx(3.295422, abs=1e-6)
    assert r2["p_value"] == pytest.approx(0.0038043809, rel=1e-6)
    assert not r2["lrv_fragile"] and r2["warnings"] == []


def test_dm_hln_research_vector_absolute_loss():
    r = sp.dm_test(np.abs(E1), np.abs(E2), h=2, alternative="two-sided")
    assert r["mean_diff"] == pytest.approx(0.235, abs=1e-12)
    assert r["lrv"] == pytest.approx(0.0877525, abs=1e-7)
    assert r["statistic"] == pytest.approx(3.28047, abs=1e-5)
    assert r["p_value"] == pytest.approx(0.00393462, rel=1e-5)


def test_dm_h1_is_the_one_sample_t_test():
    # independent computation: scipy's t-test on the loss differential
    rng = np.random.default_rng(5)
    a, b = rng.gamma(2.0, size=37), rng.gamma(2.2, size=37)
    for alt in ("two-sided", "less", "greater"):
        ref = stats.ttest_1samp(a - b, 0.0, alternative=alt)
        got = sp.dm_test(a, b, h=1, alternative=alt)
        assert got["statistic"] == pytest.approx(ref.statistic, rel=1e-10)
        assert got["p_value"] == pytest.approx(ref.pvalue, rel=1e-9)
        assert got["se"] == pytest.approx((a - b).std(ddof=1) / math.sqrt(37), rel=1e-10)


def test_dm_less_means_model_a_has_the_smaller_loss():
    rng = np.random.default_rng(6)
    base = rng.standard_normal(200) ** 2
    good, bad = base, base + 0.3 + 0.2 * rng.standard_normal(200)
    less = sp.dm_test(good, bad, alternative="less")
    greater = sp.dm_test(good, bad, alternative="greater")
    two = sp.dm_test(good, bad, alternative="two-sided")
    assert less["statistic"] < 0 and less["p_value"] < 1e-6
    assert greater["p_value"] > 1 - 1e-6
    assert less["p_value"] + greater["p_value"] == pytest.approx(1.0, abs=1e-12)
    assert two["p_value"] == pytest.approx(2 * less["p_value"], rel=1e-9)
    assert sp.dm_test(bad, good, alternative="less")["p_value"] > 1 - 1e-6
    assert sp.dm_test(good, bad, alternative="two_sided")["p_value"] == two["p_value"]


def test_dm_without_hln_uses_the_normal_reference():
    r = sp.dm_test(E1**2, E2**2, h=2, alternative="two-sided", hln=False)
    assert r["statistic"] == pytest.approx(3.563920, abs=1e-6) and r["statistic"] == r["dm"]
    assert r["reference"] == "normal" and r["df"] is None
    assert r["p_value"] == pytest.approx(2 * stats.norm.sf(r["dm"]), rel=1e-9)


def test_dm_tiny_long_run_variance_is_flagged():
    # research vector: omega2 = 0.00356568 is 1.3% of gamma_0; DM* = 31.08 is "formula-correct but unusable, must be flagged"
    r = sp.dm_test(E1**2, E2**2, h=3, alternative="two-sided")
    assert r["lrv"] == pytest.approx(0.00356568, abs=1e-8)
    assert r["lrv_ratio"] == pytest.approx(0.01308, abs=1e-5)
    assert r["dm"] == pytest.approx(35.536965, abs=1e-5)
    assert r["hln_factor"] == pytest.approx(0.874643, abs=1e-6)
    assert r["statistic"] == pytest.approx(31.082150, abs=1e-5)
    assert r["valid"] and r["lrv_fragile"]
    assert any("near-cancellation" in w for w in r["warnings"])


def test_dm_nonpositive_long_run_variance_is_reported_not_returned():
    # research vector: gammas = [0.391673, -0.210875, -0.0825357], omega2 = -0.195149
    r = sp.dm_test(N1**2, N2**2, h=3)
    assert r["lrv"] == pytest.approx(-0.195149, abs=1e-6)
    assert r["gamma0"] == pytest.approx(0.391673, abs=1e-6)
    assert r["valid"] is False and r["lrv_nonpositive"] is True
    assert r["statistic"] is None and r["p_value"] is None and r["dm"] is None and r["se"] is None
    assert "not positive" in r["reason"] and r["warnings"]
    assert r["ewc"]["valid"] and math.isfinite(r["ewc"]["statistic"])  # the usable fallback
    json.dumps(r, allow_nan=False)
    # the same data at h = 1 is fine: 3.088934832219 is the research script's value (HLN = paired t = PyPI dieboldmariano)
    assert sp.dm_test(N1**2, N2**2, h=1, alternative="two-sided")["statistic"] == pytest.approx(3.088934832219, rel=1e-9)


def test_dm_degenerate_and_malformed_input():
    same = sp.dm_test([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert same["valid"] is False and same["statistic"] is None and same["lrv_nonpositive"]
    constant = sp.dm_test([0.1] * 20, [0.0] * 20)  # floating-point noise must not become a huge statistic
    assert constant["valid"] is False and constant["statistic"] is None
    assert sp.dm_test([1.0], [0.5])["valid"] is False
    assert sp.dm_test([1.0, 2.0, 0.5], [0.5, 1.0, 1.5], h=3)["valid"] is False  # h must be smaller than n
    for bad in (lambda: sp.dm_test([1.0, 2.0], [1.0]), lambda: sp.dm_test([], []), lambda: sp.dm_test([1.0, np.nan], [0.0, 1.0]),
                lambda: sp.dm_test([1.0, 2.0], [0.0, 1.0], h=0), lambda: sp.dm_test([1.0, 2.0], [0.0, 1.0], h=1.5),
                lambda: sp.dm_test([1.0, 2.0], [0.0, 1.0], alternative="better")):
        with pytest.raises(ValueError):
            bad()


def test_dm_and_ewc_refuse_values_too_large_for_floating_point():
    huge = sp.dm_test([1e200, 0.0, 2e200, 1.0, 5.0], [0.0, 1e200, 0.0, 0.0, 1.0])
    assert huge["valid"] is False and huge["statistic"] is None and "too large" in huge["reason"]
    assert huge["ewc"]["valid"] is False and "too large" in huge["ewc"]["reason"]
    overflow = sp.dm_test([1e308, -1e308, 0.0], [-1e308, 1e308, 1.0])  # the differences themselves overflow
    assert overflow["valid"] is False and overflow["ewc"] is None
    assert sp.ewc_t_test([1e200, -1e200, 3e200, 0.0])["valid"] is False
    cw = sp.clark_west([1e160, -1e160, 2e160, 0.0], [0.0] * 4, [1.0, 2.0, 3.0, 4.0])
    assert cw["valid"] is False and cw["statistic"] is None


def test_dm_size_h1_iid():
    # equal accuracy, squared-error loss of independent errors; 800 samples.
    # two-sided 5%: SE 0.0077, 3 SE = 0.023.  one-sided 10%: SE 0.0106, 3 SE = 0.032.
    rng = np.random.default_rng(101)
    reps, n = 800, 40
    two = less = 0
    for _ in range(reps):
        a, b = rng.standard_normal(n) ** 2, rng.standard_normal(n) ** 2
        two += sp.dm_test(a, b, alternative="two-sided")["p_value"] < 0.05
        less += sp.dm_test(a, b, alternative="less")["p_value"] < 0.10
    assert within(two / reps, 0.05, reps), two / reps
    assert within(less / reps, 0.10, reps), less / reps


@pytest.mark.slow
def test_dm_size_autocorrelated_differentials_h3():
    # 3-step-ahead forecast errors are MA(2), so the loss differential is autocorrelated up to lag 2.
    # 800 samples of n = 300: SE 0.0077 at 5%, 0.0106 at 10%.  The HLN test is slightly liberal in small
    # samples (the brief's 40000-replication figure is 5.4% at n = 256), hence the extra 0.01 of slack.
    rng = np.random.default_rng(102)
    reps, n = 800, 300
    two = less = invalid = 0
    for _ in range(reps):
        a, b = ma_errors(rng, n, (0.8, 0.5)) ** 2, ma_errors(rng, n, (0.8, 0.5)) ** 2
        r = sp.dm_test(a, b, h=3, alternative="two-sided")
        invalid += not r["valid"]
        two += bool(r["valid"] and r["p_value"] < 0.05)
        r1 = sp.dm_test(a, b, h=3, alternative="less")
        less += bool(r1["valid"] and r1["p_value"] < 0.10)
    assert invalid == 0
    assert within(two / reps, 0.05, reps, slack=0.01), two / reps
    assert within(less / reps, 0.10, reps, slack=0.01), less / reps


@pytest.mark.slow
def test_dm_with_the_wrong_horizon_over_rejects():
    # the reason h is an argument: the same MA(2) data tested with h = 1 rejects about 17% at the 5% level
    rng = np.random.default_rng(103)
    reps = 500
    rej = sum(sp.dm_test(ma_errors(rng, 300, (0.8, 0.5)) ** 2, ma_errors(rng, 300, (0.8, 0.5)) ** 2, h=1,
                         alternative="two-sided")["p_value"] < 0.05 for _ in range(reps))
    assert rej / reps > 0.10, rej / reps  # 0.10 is 4 standard errors (0.017) below the true rate


# ======================================================================== EWC


def test_ewc_research_vector():
    # research vector (spec 6): x, mu0 = 2.0
    r2 = sp.ewc_t_test(X12, 2.0, nu=2)
    assert r2["lrv"] == pytest.approx(0.252907, abs=1e-6)
    assert r2["statistic"] == pytest.approx(1.32025, abs=1e-5)
    assert r2["p_value"] == pytest.approx(0.317594, abs=1e-6)
    assert r2["df"] == 2
    r3 = sp.ewc_t_test(X12, 2.0, nu=3)
    assert r3["lrv"] == pytest.approx(0.467365, abs=1e-6)
    assert r3["statistic"] == pytest.approx(0.971201, abs=1e-6)
    assert r3["p_value"] == pytest.approx(0.403083, abs=1e-6)
    # the loss differential of the DM vector: nu = 2, lrv = 0.001880, t = 48.945168, p = 0.000417
    d = sp.ewc_t_test(E1**2 - E2**2)
    assert d["df"] == 2 and d["lrv"] == pytest.approx(0.001880, abs=1e-6)
    assert d["statistic"] == pytest.approx(48.945168, abs=1e-5) and d["p_value"] == pytest.approx(0.000417, abs=1e-6)


def test_ewc_matches_the_written_formula_on_both_code_paths(monkeypatch):
    rng = np.random.default_rng(7)
    x = rng.standard_normal(57) + 0.3
    n, nu = x.size, 6
    t = np.arange(1, n + 1)
    lam = np.array([math.sqrt(2 / n) * np.sum(x * np.cos(math.pi * j * (t - 0.5) / n)) for j in range(1, nu + 1)])
    lrv = float(np.mean(lam**2))
    stat = math.sqrt(n) * (x.mean() - 0.1) / math.sqrt(lrv)
    explicit = sp.ewc_t_test(x, 0.1, nu=nu)
    monkeypatch.setattr(sp, "_EWC_EXPLICIT_MAX", 0)  # force the DCT path used for long series
    via_dct = sp.ewc_t_test(x, 0.1, nu=nu)
    for got in (explicit, via_dct):
        assert got["lrv"] == pytest.approx(lrv, rel=1e-10)
        assert got["statistic"] == pytest.approx(stat, rel=1e-10)
        assert got["p_value"] == pytest.approx(2 * stats.t.sf(abs(stat), nu), rel=1e-9)
    # the release gate's own estimator (stats_core.ewc_lrv, written separately) gives the same long-run variance
    from swarmlab import stats_core

    assert via_dct["lrv"] == pytest.approx(stats_core.ewc_lrv(x, nu)[0], rel=1e-10)
    long = rng.standard_normal(3000)
    assert sp.ewc_t_test(long)["lrv"] == pytest.approx(stats_core.ewc_lrv(long, sp.ewc_nu(3000))[0], rel=1e-9)


def test_ewc_nu_rule_is_exact():
    assert [sp.ewc_nu(n) for n in (12, 50, 100, 200, 500, 1000)] == [2, 5, 8, 13, 25, 40]  # research vector
    assert math.floor(0.4 * 1000 ** (2 / 3)) == 39  # the float trap the integer rule avoids
    for n in range(1, 1500):
        nu = sp.ewc_nu(n)
        if n >= 4:  # below n = 4 the rule's floor is 0 and the minimum of 1 applies
            assert 125 * nu**3 <= 8 * n * n < 125 * (nu + 1) ** 3
        else:
            assert nu == 1


def test_ewc_properties_and_degenerate_input():
    rng = np.random.default_rng(8)
    x = rng.standard_normal(80)
    base = sp.ewc_t_test(x)
    assert sp.ewc_t_test(x + 5.0, 5.0)["lrv"] == pytest.approx(base["lrv"], rel=1e-9)  # the weights sum to zero
    assert sp.ewc_t_test(3.0 * x)["statistic"] == pytest.approx(base["statistic"], rel=1e-9)
    assert sp.ewc_t_test(x, alternative="less")["p_value"] + sp.ewc_t_test(x, alternative="greater")["p_value"] == pytest.approx(1.0)
    assert sp.ewc_t_test([2.0] * 30)["valid"] is False
    assert sp.ewc_t_test([1.0])["valid"] is False
    assert sp.ewc_t_test([1.0, 2.0, 4.0], nu=10)["df"] == 2  # capped at n - 1
    with pytest.raises(ValueError):
        sp.ewc_t_test(x, nu=0)


def test_ewc_is_exactly_t_for_iid_gaussian_data():
    # exact result (not asymptotic): 2000 samples of n = 20 with nu = 3; SE 0.0049, 3 SE = 0.015
    rng = np.random.default_rng(104)
    reps = 2000
    rej = sum(sp.ewc_t_test(rng.standard_normal(20), nu=3)["p_value"] < 0.05 for _ in range(reps))
    assert within(rej / reps, 0.05, reps), rej / reps


# ================================================================= Clark-West

CW_Y = np.array([0.4, -0.3, 0.9, 0.1, -0.6, 0.7, 0.2, -0.1, 0.5, -0.4])
CW_BIG = np.array([0.2, -0.1, 0.3, 0.2, -0.2, 0.1, 0.3, -0.3, 0.2, 0.1])


def nested_null_forecasts(rng, R, P, h, rho_z):
    """Target Y_s = r_{s+1} + ... + r_{s+h} (iid r, so nothing predicts it).  Small model: rolling mean of the last R
    observable targets.  Big model: rolling least squares on an irrelevant AR(1) regressor z.  Returns (y, f_small, f_big)."""
    T = R + P + 2 * h + 5
    c = np.cumsum(rng.standard_normal(T + h))
    Y = c[h : T + h] - c[:T]
    e = rng.standard_normal(T)
    z = np.empty(T)
    z[0] = e[0]
    for t in range(1, T):
        z[t] = rho_z * z[t - 1] + e[t]
    cz, cy, czz, czy = (np.concatenate([[0.0], np.cumsum(a)]) for a in (z, Y, z * z, z * Y))
    origins = np.arange(R + h - 1, R + h - 1 + P)
    lo, hi = origins - h - R + 1, origins - h + 1  # only targets already observed at the origin are used
    sz, sy, szz, szy = cz[hi] - cz[lo], cy[hi] - cy[lo], czz[hi] - czz[lo], czy[hi] - czy[lo]
    zbar, ybar = sz / R, sy / R
    beta = (szy - R * zbar * ybar) / (szz - R * zbar**2)
    return Y[origins], ybar, (ybar - beta * zbar) + beta * z[origins]


def test_clark_west_research_vector():
    # research vector (spec 2); the definition of f (eq. 2.1) and the 1.282 / 1.645 critical values were also checked
    # against the text of the paper's Section 2
    r = sp.clark_west(CW_Y, np.zeros(10), CW_BIG)
    assert r["mspe_small"] == pytest.approx(0.238, abs=1e-12)
    assert r["mspe_big"] == pytest.approx(0.136, abs=1e-12)
    assert r["adjustment"] == pytest.approx(0.046, abs=1e-12)
    assert r["mean_adjusted_diff"] == pytest.approx(0.148, abs=1e-12)
    assert r["se"] == pytest.approx(0.0521707, abs=1e-7)
    assert r["statistic"] == pytest.approx(2.83684, abs=1e-5)
    assert r["p_value"] == pytest.approx(0.0022781, abs=1e-7)
    assert r["reject_10"] and r["reject_05"] and r["valid"]
    assert r["p_value_t"] == pytest.approx(stats.t.sf(r["statistic"], 9), rel=1e-9) and r["p_value_t"] > r["p_value"]


def test_clark_west_is_the_t_statistic_of_the_adjusted_differential():
    rng = np.random.default_rng(9)
    y, f1, f2 = rng.standard_normal(60), 0.1 * rng.standard_normal(60), 0.3 * rng.standard_normal(60)
    e1, e2 = y - f1, y - f2
    f = 2 * e1 * (e1 - e2)  # the brief's identity for (y-f1)^2 - [(y-f2)^2 - (f1-f2)^2]
    r = sp.clark_west(y, f1, f2)
    assert r["mean_adjusted_diff"] == pytest.approx(f.mean(), rel=1e-10)
    assert r["statistic"] == pytest.approx(stats.ttest_1samp(f, 0.0).statistic, rel=1e-10)
    assert r["p_value"] == pytest.approx(stats.norm.sf(r["statistic"]), rel=1e-9)
    assert r["reject_10"] == (r["statistic"] > 1.282) and r["reject_05"] == (r["statistic"] > 1.645)
    # h > 1 uses the same rectangular estimator as dm_test with the HLN factor
    multi = sp.clark_west(y, f1, f2, h=3)
    ref = sp.dm_test(f, np.zeros(60), h=3, alternative="greater")
    assert multi["statistic"] == pytest.approx(ref["statistic"], rel=1e-12)
    assert multi["p_value_t"] == pytest.approx(ref["p_value"], rel=1e-9)


def test_clark_west_flags_an_unusable_long_run_variance():
    # the DM research vectors again, now as the adjusted differential f = 2 e1 (e1 - e2) with f_small = 0:
    # choose y and f_big so that f equals the loss differentials whose h = 3 variance is tiny / negative
    for e1, e2, expect_valid in ((E1, E2, True), (N1, N2, False)):
        d = e1**2 - e2**2
        y = np.sqrt(np.abs(d) + 1.0)  # y^2 - (y - f2)^2 + f2^2 = 2 y f2 = d  ->  f2 = d / (2 y)
        r = sp.clark_west(y, np.zeros(20), d / (2.0 * y), h=3)
        assert r["mean_adjusted_diff"] == pytest.approx(d.mean(), rel=1e-12)
        assert r["lrv"] == pytest.approx(sp.dm_test(e1**2, e2**2, h=3)["lrv"], rel=1e-9, abs=1e-12)
        assert r["valid"] is expect_valid
        if expect_valid:
            assert r["lrv_fragile"] and any("near-cancellation" in w for w in r["warnings"])
        else:
            assert r["lrv_nonpositive"] and r["statistic"] is None and r["ewc"]["valid"]


def test_clark_west_degenerate_and_malformed_input():
    y = np.array([0.4, -0.3, 0.9, 0.1])
    same = sp.clark_west(y, np.zeros(4), np.zeros(4))
    assert same["valid"] is False and same["statistic"] is None and "reason" in same
    with pytest.raises(ValueError):
        sp.clark_west(y, np.zeros(4), np.zeros(3))
    with pytest.raises(ValueError):
        sp.clark_west(y, np.zeros(4), np.zeros(4), h=0)


@pytest.mark.slow
def test_clark_west_size_under_the_nested_null():
    # The paper's claim: with the 1.282 critical value the actual size is between 0.05 and 0.10 (median 0.08); the
    # brief's 20000-replication figure for this design (R = P = 120) is 0.059.  700 samples: SE about 0.009.
    # The raw DM test on the same forecasts almost never rejects, which is why the adjustment exists.
    rng = np.random.default_rng(105)
    reps = 700
    cw10 = cw05 = raw10 = 0
    for _ in range(reps):
        y, f1, f2 = nested_null_forecasts(rng, 120, 120, 1, 0.0)
        r = sp.clark_west(y, f1, f2)
        cw10 += r["reject_10"]
        cw05 += r["reject_05"]
        raw10 += sp.dm_test((y - f2) ** 2, (y - f1) ** 2, alternative="less")["p_value"] < 0.10
    assert 0.03 <= cw10 / reps <= 0.10, cw10 / reps
    assert 0.008 <= cw05 / reps <= 0.055, cw05 / reps
    assert raw10 / reps < 0.035, raw10 / reps


@pytest.mark.slow
def test_clark_west_size_multistep_with_a_persistent_regressor():
    # h = 4 with overlapping targets and an AR(0.9) irrelevant regressor: the adjusted differential is autocorrelated.
    # Simulated size of this implementation is about 0.08 at the nominal 10% level (SE 0.0096 with 800 samples);
    # it must stay at or below nominal up to noise and must not collapse to zero.
    rng = np.random.default_rng(106)
    reps = 800
    cw10 = invalid = 0
    for _ in range(reps):
        y, f1, f2 = nested_null_forecasts(rng, 120, 120, 4, 0.9)
        r = sp.clark_west(y, f1, f2, h=4)
        invalid += not r["valid"]
        cw10 += bool(r["valid"] and r["reject_10"])
    assert invalid <= 2
    assert 0.04 <= cw10 / reps <= 0.13, cw10 / reps


# ======================================================== Model Confidence Set

MCS_LOSS = np.array([[1.03, 1.12, 1.41], [0.81, 0.74, 0.93], [1.22, 1.05, 1.14], [0.94, 1.21, 1.52],
                     [1.13, 0.92, 0.85], [0.72, 1.01, 1.23], [1.31, 1.13, 1.64], [1.02, 1.33, 1.17]])
MCS_IDX = [[int(ch) for ch in row] for row in
           ("00123567", "01201256", "45677012", "34345612", "67067023", "12341234", "56703456", "70170145", "23236767", "45014523")]


def test_mcs_research_vector_tmax():
    # research vector (spec 4): ten explicit bootstrap index rows.  The brief reports that the algorithm behind this
    # vector, fed arch 9.0.0's own index draws, reproduces arch's p-values exactly.
    r = sp.model_confidence_set(MCS_LOSS, alpha=0.1, statistic="Tmax", indices=MCS_IDX)
    assert r["mean_losses"] == pytest.approx([1.0225, 1.06375, 1.23625])
    assert r["ranking"] == [2, 1, 0]
    assert r["statistics"][0] == pytest.approx(3.66607, abs=1e-5)
    assert r["statistics"][1] == pytest.approx(0.912522, abs=1e-6)
    assert r["test_pvalues"] == [0.0, 0.5, 1.0]
    assert r["pvalues"] == [1.0, 0.5, 0.0]
    assert r["included"] == [0, 1] and r["eliminated_order"] == [2]
    assert r["B"] == 10 and r["n"] == 8 and r["m"] == 3
    json.dumps(r, allow_nan=False)


def test_mcs_research_vector_range_statistic():
    r = sp.model_confidence_set(MCS_LOSS, alpha=0.1, statistic="TR", indices=MCS_IDX)
    assert r["statistics"][0] == pytest.approx(3.670810, abs=1e-6)
    assert r["statistics"][1] == pytest.approx(0.912522, abs=1e-6)
    assert r["pvalues"] == [1.0, 0.5, 0.0] and r["included"] == [0, 1] and r["eliminated_order"] == [2]


def test_mcs_first_step_against_a_loop_implementation():
    rng = np.random.default_rng(10)
    n, m, B = 15, 4, 40
    L = rng.gamma(2.0, size=(n, m)) + np.array([0.0, 0.1, 0.5, 0.2])
    idx = rng.integers(0, n, size=(B, n))
    Lbar = [sum(L[t][i] for t in range(n)) / n for i in range(m)]
    boot = [[sum(L[t][i] for t in row) / n for i in range(m)] for row in idx.tolist()]
    zeta = [[(boot[b][i] - Lbar[i]) - sum(boot[b][j] - Lbar[j] for j in range(m)) / m for i in range(m)] for b in range(B)]
    sd = [math.sqrt(sum(zeta[b][i] ** 2 for b in range(B)) / B) for i in range(m)]
    t = [(Lbar[i] - sum(Lbar) / m) / sd[i] for i in range(m)]
    t_max = max(t)
    p = sum(max(zeta[b][i] / sd[i] for i in range(m)) > t_max for b in range(B)) / B
    r = sp.model_confidence_set(L, alpha=0.1, indices=idx)
    assert r["statistics"][0] == pytest.approx(t_max, rel=1e-10)
    assert r["test_pvalues"][0] == pytest.approx(p, abs=1e-12)
    assert r["ranking"][0] == t.index(t_max)
    # p-values are running maxima and the set is {p >= alpha}
    assert r["pvalues"][r["ranking"][-1]] == 1.0
    running = np.maximum.accumulate(r["test_pvalues"])
    assert [r["pvalues"][i] for i in r["ranking"]] == pytest.approx(list(running))
    assert r["included"] == sorted(i for i in range(m) if r["pvalues"][i] >= 0.1)
    assert sorted(r["included"] + r["eliminated_order"]) == list(range(m))


def test_mcs_identical_dominated_and_single_models():
    rng = np.random.default_rng(11)
    base = rng.gamma(2.0, size=120)
    twins = np.column_stack([base, base, base + 0.5])  # column 2 is worse by a constant on every unit
    r = sp.model_confidence_set(twins, alpha=0.1, B=200, seed=1)
    assert r["included"] == [0, 1] and r["pvalues"][0] == 1.0 and r["pvalues"][1] == 1.0
    assert r["pvalues"][2] == 0.0 and r["eliminated_order"] == [2]
    for stat in ("Tmax", "TR"):
        all_same = sp.model_confidence_set(np.column_stack([base, base, base]), B=50, statistic=stat)
        assert all_same["included"] == [0, 1, 2] and all_same["pvalues"] == [1.0, 1.0, 1.0]
    single = sp.model_confidence_set(base.reshape(-1, 1))
    assert single["included"] == [0] and single["pvalues"] == [1.0] and single["eliminated_order"] == []


def test_mcs_is_deterministic_and_validates_input():
    rng = np.random.default_rng(12)
    L = rng.gamma(2.0, size=(90, 5)) + np.array([0, 0, 0.1, 0.3, 1.0])
    a, b = sp.model_confidence_set(L, seed=3, B=300), sp.model_confidence_set(L, seed=3, B=300)
    assert a == b and a["block"] == 9 and 4 not in a["included"]  # default block floor(sqrt(90)); the worst model goes
    for bad in (lambda: sp.model_confidence_set(L[:, 0]), lambda: sp.model_confidence_set(L, alpha=0.0),
                lambda: sp.model_confidence_set(L, statistic="best"), lambda: sp.model_confidence_set(L[:1]),
                lambda: sp.model_confidence_set(np.where(L > 5, np.nan, L)), lambda: sp.model_confidence_set(L, B=0),
                lambda: sp.model_confidence_set(L, indices=[[0, 1, 2]]), lambda: sp.model_confidence_set(L, block=0)):
        with pytest.raises(ValueError):
            bad()


def test_mcs_chunked_paths_agree_with_the_unchunked_ones(monkeypatch):
    rng = np.random.default_rng(34)
    L = rng.gamma(2.0, size=(60, 6)) + np.array([0.0, 0.05, 0.1, 0.3, 0.6, 1.0])
    whole = sp.model_confidence_set(L, B=150, statistic="TR", seed=4)
    monkeypatch.setattr(sp, "_PAIR_CHUNK_ELEMENTS", 6 * 6 * 7)  # 7 resamples per slice instead of all 150 at once
    assert len(list(sp._pair_chunks(150, 6))) == 22
    sliced = sp.model_confidence_set(L, B=150, statistic="TR", seed=4)
    assert sliced["ranking"] == whole["ranking"] and sliced["pvalues"] == whole["pvalues"]
    assert sliced["statistics"][:-1] == pytest.approx(whole["statistics"][:-1], rel=1e-10)
    # many units: the resamples are drawn in several batches (2,000,000 // n rows at a time, here 44 then 16)
    big = rng.gamma(2.0, size=(45_000, 2)) + np.array([0.0, 0.06])
    r = sp.model_confidence_set(big, B=60, seed=1)
    assert r["block"] == 212 and r["B"] == 60 and r["included"] == [0] and r["pvalues"][1] < 0.1


def test_stationary_bootstrap_variance_matches_its_closed_form():
    # research vector (spec 7): for the 12-point series and restart probability p = 1/3 the stationary-bootstrap variance
    # of sqrt(n) * mean* is exactly 0.5960701230 = R(0) + 2 sum_i [(1-i/n)(1-p)^i + (i/n)(1-p)^(n-i)] R(i).
    n, p = X12.size, 1.0 / 3.0
    c = X12 - X12.mean()
    R = [float(c[k:] @ c[: n - k]) / n for k in range(n)]
    exact = R[0] + 2 * sum(((1 - i / n) * (1 - p) ** i + (i / n) * (1 - p) ** (n - i)) * R[i] for i in range(1, n))
    assert exact == pytest.approx(0.5960701230, abs=1e-9)
    rng = np.random.default_rng(13)
    idx = sp._stationary_indices(n, 3, 200_000, rng)
    assert idx.shape == (200_000, n) and idx.min() == 0 and idx.max() == n - 1
    means = sp._resample_means(X12.reshape(-1, 1), idx)[:, 0]
    assert means[:50] == pytest.approx(X12[idx[:50]].mean(axis=1))
    # Monte Carlo SE of a variance from 200000 draws is about 0.596 * sqrt(2 / 200000) = 0.0019; 4 SE = 0.008
    assert n * means.var() == pytest.approx(exact, abs=0.008)
    steps = (idx[:, 1:] - idx[:, :-1]) % n
    assert np.mean(steps != 1) == pytest.approx((1 / 3) * (1 - 1 / n), abs=0.003)  # a restart lands on "next" 1 time in n
    assert sp._stationary_indices(7, 1, 5, rng).shape == (5, 7)


@pytest.mark.slow
def test_mcs_coverage_under_equal_accuracy_and_power():
    # Four models of equal expected loss, independent units, block = 1: the set must keep all of them with
    # probability at least 1 - alpha.  250 samples; SE of a 10% rate is 0.019.  Simulated elimination rate is about 5.5%.
    rng = np.random.default_rng(107)
    reps, eliminated = 250, 0
    for i in range(reps):
        L = (0.6 * rng.standard_normal((200, 1)) + rng.standard_normal((200, 4))) ** 2
        eliminated += len(sp.model_confidence_set(L, alpha=0.10, B=200, block=1, seed=i)["included"]) < 4
    assert 0.008 <= eliminated / reps <= 0.10 + 3 * 0.019, eliminated / reps
    # power: a model whose loss is higher by 0.6 is dropped, the two best are kept (simulated: 99% and 93%)
    dropped = kept = 0
    for i in range(60):
        L = (0.6 * rng.standard_normal((250, 1)) + rng.standard_normal((250, 4))) ** 2 + np.array([0.0, 0.0, 0.15, 0.6])
        inc = sp.model_confidence_set(L, alpha=0.10, B=200, block=1, seed=i)["included"]
        dropped += 3 not in inc
        kept += 0 in inc and 1 in inc
    assert dropped >= 54 and kept >= 46, (dropped, kept)


# ============================================================== scoring rules


def test_point_losses_and_pinball():
    y, f = np.array([1.0, 2.0, -1.0]), np.array([1.5, 2.0, 1.0])
    assert sp.squared_error(y, f).tolist() == [0.25, 0.0, 4.0]
    assert sp.absolute_error(y, f).tolist() == [0.5, 0.0, 2.0]
    assert sp.squared_error(3.0, 1.0).shape == (1,)
    # research vector (spec 9)
    assert sp.pinball_loss(10, 8, 0.9)[0] == pytest.approx(1.8)
    assert sp.pinball_loss(10, 12, 0.9)[0] == pytest.approx(0.2)
    assert sp.pinball_loss(y, f, 0.5) == pytest.approx(0.5 * np.abs(y - f))
    assert sp.pinball_loss(y, f, [0.1, 0.5, 0.9]) == pytest.approx([0.45, 0.0, 0.2])
    for tau in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            sp.pinball_loss(y, f, tau)
    with pytest.raises(ValueError):
        sp.squared_error([1.0, 2.0], [1.0, 2.0, 3.0])


def test_each_loss_elicits_its_functional():
    # Y ~ LogNormal(0, 1): mean 1.6487, median 1, 0.9-quantile 3.6022, and the APE minimiser exp(-1) = 0.3679 (research
    # vector, spec 8).  Grid search over 100000 draws; the grid step is 3% and spans a factor of 3.3 around each start.
    y = np.exp(np.random.default_rng(14).standard_normal(100_000))

    def argmin(loss, centre):
        grid = centre * np.exp(np.arange(-0.6, 0.6, 0.03))
        best = int(np.argmin([loss(y, g).mean() for g in grid]))
        assert 0 < best < grid.size - 1  # an interior minimum, not the edge of the search window
        return grid[best]

    assert argmin(sp.squared_error, 1.4) == pytest.approx(math.exp(0.5), rel=0.05)
    assert argmin(sp.absolute_error, 1.2) == pytest.approx(1.0, rel=0.05)
    assert argmin(lambda a, g: sp.pinball_loss(a, g, 0.9), 3.0) == pytest.approx(3.602224, rel=0.05)
    assert argmin(lambda a, g: np.abs(a - g) / a, 0.5) == pytest.approx(math.exp(-1.0), rel=0.07)  # far below mean AND median
    # expected APE at the mean, the median and exp(-1): 1.972155 / 1.125565 / 0.682689 (Monte Carlo SE about 0.6%)
    assert sp.mape(y, np.full(y.size, math.exp(0.5))) == pytest.approx(1.972155, rel=0.03)
    assert sp.mape(y, np.ones(y.size)) == pytest.approx(1.125565, rel=0.03)
    assert sp.mape(y, np.full(y.size, math.exp(-1.0))) == pytest.approx(0.682689, rel=0.03)


def test_crps_gaussian_closed_forms():
    # research vector (spec 9), each agreeing with quadrature and with the scoringrules package
    got = sp.crps_gaussian([0.0, 3.0, 9.2], [0.0, 1.0, 10.0], [1.0, 2.0, 0.5])
    assert got == pytest.approx([0.2336949773, 1.2048827153, 0.5411471762], abs=1e-10)
    # closed form at the mean: sigma (sqrt(2) - 1) / sqrt(pi)
    assert sp.crps_gaussian(4.0, 4.0, 3.0)[0] == pytest.approx(3.0 * (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi), rel=1e-12)
    # the definition, integral of (F(x) - 1{x >= y})^2 dx, by quadrature
    for mu, sigma, y in ((0.3, 1.7, -2.0), (5.0, 0.4, 5.9)):
        left = integrate.quad(lambda x: stats.norm.cdf(x, mu, sigma) ** 2, mu - 14 * sigma, y, limit=200)[0]
        right = integrate.quad(lambda x: (stats.norm.cdf(x, mu, sigma) - 1.0) ** 2, y, mu + 14 * sigma, limit=200)[0]
        assert sp.crps_gaussian(y, mu, sigma)[0] == pytest.approx(left + right, rel=1e-7)
    # a point forecast: sigma = 0 gives the absolute error, the limit of the formula
    assert sp.crps_gaussian([1.0, 5.0], 2.0, 0.0).tolist() == [1.0, 3.0]
    assert sp.crps_gaussian(1.0, 2.0, 1e-9)[0] == pytest.approx(1.0, abs=1e-8)
    assert sp.crps_gaussian(np.zeros(4), 0.0, [1.0, 2.0, 3.0, 4.0]).shape == (4,)
    assert np.isnan(sp.crps_gaussian(1.0, 2.0, np.nan)[0])
    with pytest.raises(ValueError):
        sp.crps_gaussian(1.0, 2.0, -1.0)


def test_crps_is_twice_the_integrated_pinball_loss():
    # CRPS = 2 * integral over tau of pinball_tau(y, F^-1(tau)): ties the two implementations together
    mu, sigma, y = 1.0, 2.0, 3.0
    val = 2.0 * integrate.quad(lambda tau: float(sp.pinball_loss(y, stats.norm.ppf(tau, mu, sigma), tau)[0]), 0.0, 1.0, limit=400)[0]
    assert val == pytest.approx(sp.crps_gaussian(y, mu, sigma)[0], rel=1e-6)


def test_crps_sample_vectors_and_brute_force():
    # research vector (spec 9), agreeing with scoringrules' "nrg" and "fair" estimators
    assert sp.crps_sample(3.0, [1.0, 2.0, 4.0])[0] == pytest.approx(0.6666666667, abs=1e-10)
    assert sp.crps_sample(3.0, [1.0, 2.0, 4.0], fair=True)[0] == pytest.approx(0.3333333333, abs=1e-10)
    ens = [0.2, -0.5, 1.3, 0.9, 2.1, -1.1, 0.4]
    assert sp.crps_sample(0.7, ens)[0] == pytest.approx(0.2897959184, abs=1e-10)
    assert sp.crps_sample(0.7, ens, fair=True)[0] == pytest.approx(0.1952380952, abs=1e-10)
    # the O(m log m) form against the double sum, one ensemble per observation
    rng = np.random.default_rng(15)
    y, xs = rng.standard_normal(6), rng.standard_normal((6, 9))
    m = xs.shape[1]
    for fair, denom in ((False, 2 * m * m), (True, 2 * m * (m - 1))):
        brute = [np.mean(np.abs(xs[i] - y[i])) - np.abs(xs[i][:, None] - xs[i][None, :]).sum() / denom for i in range(6)]
        assert sp.crps_sample(y, xs, fair=fair) == pytest.approx(brute, rel=1e-12)
    assert sp.crps_sample(2.0, [5.0])[0] == 3.0  # a one-member ensemble is a point forecast
    # a large sample from N(mu, sigma^2) approaches the Gaussian closed form (sampling error about 0.012; 5 SE allowed)
    big = 1.0 + 2.0 * rng.standard_normal(20000)
    assert sp.crps_sample(3.0, big)[0] == pytest.approx(1.2048827153, abs=0.06)
    assert sp.crps_sample([0.0, 1.0, 2.0], big).shape == (3,)
    with pytest.raises(ValueError):
        sp.crps_sample(2.0, [5.0], fair=True)
    with pytest.raises(ValueError):
        sp.crps_sample([1.0, 2.0], np.zeros((3, 4)))


def test_log_score_gaussian():
    got = sp.log_score_gaussian([0.0, 3.0, 9.2], [0.0, 1.0, 10.0], [1.0, 2.0, 0.5])
    assert got == pytest.approx([0.9189385332, 2.1120857138, 1.5057913526], abs=1e-10)  # research vector
    rng = np.random.default_rng(16)
    y, mu, sigma = rng.standard_normal(20), rng.standard_normal(20), rng.uniform(0.2, 3.0, 20)
    assert sp.log_score_gaussian(y, mu, sigma) == pytest.approx(-stats.norm.logpdf(y, mu, sigma), rel=1e-12)
    assert sp.log_score_gaussian(0.0, 0.0, 0.01)[0] < 0  # it can be negative, unlike the other losses
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            sp.log_score_gaussian(0.0, 0.0, bad)


BRIER_P = np.array([0.1] * 4 + [0.5] * 4 + [0.9] * 2)
BRIER_O = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 1])


def test_brier_score_and_murphy_decomposition():
    # research vector (spec 9): BS = 0.186, REL = 0.011, RES = 0.075, UNC = 0.25, BSS = 0.256
    per_obs = sp.brier_score(BRIER_P, BRIER_O)
    assert per_obs.shape == (10,) and per_obs.mean() == pytest.approx(0.186)
    d = sp.brier_decomposition(BRIER_P, BRIER_O)
    assert d["brier"] == pytest.approx(0.186) and d["reliability"] == pytest.approx(0.011)
    assert d["resolution"] == pytest.approx(0.075) and d["uncertainty"] == pytest.approx(0.25)
    assert d["skill"] == pytest.approx(0.256) and d["n_distinct"] == 3
    assert d["reliability"] - d["resolution"] + d["uncertainty"] == pytest.approx(d["brier"], abs=1e-12)
    rng = np.random.default_rng(17)
    p = rng.integers(0, 11, 300) / 10.0
    o = (rng.random(300) < p).astype(float)
    e = sp.brier_decomposition(p, o)
    assert e["reliability"] - e["resolution"] + e["uncertainty"] == pytest.approx(e["brier"], abs=1e-12)  # exact identity
    assert sp.brier_decomposition([0.2, 0.3], [1, 1])["skill"] is None
    assert sp.brier_score([0.9, 0.8, 0.3, 0.6], [1, 1, 0, 0]).mean() == pytest.approx(0.125)
    for bad in (lambda: sp.brier_score([1.2], [1]), lambda: sp.brier_score([0.5], [2]), lambda: sp.brier_score([0.5], [np.nan])):
        with pytest.raises(ValueError):
            bad()


def test_interval_score():
    assert sp.interval_score([10.0, 13.0], 8.0, 12.0, 0.2).tolist() == [4.0, 14.0]  # research vector
    assert sp.interval_score(5.0, 8.0, 12.0, 0.2)[0] == pytest.approx(4.0 + 10.0 * 3.0)
    rng = np.random.default_rng(18)
    y, lo = rng.standard_normal(50), rng.standard_normal(50) - 1.5
    hi = lo + rng.uniform(0.5, 3.0, 50)
    for alpha in (0.05, 0.2, 0.5):
        via_pinball = (2 / alpha) * (sp.pinball_loss(y, lo, alpha / 2) + sp.pinball_loss(y, hi, 1 - alpha / 2))
        assert sp.interval_score(y, lo, hi, alpha) == pytest.approx(via_pinball, rel=1e-12)
    with pytest.raises(ValueError):
        sp.interval_score(1.0, 2.0, 1.0, 0.1)
    with pytest.raises(ValueError):
        sp.interval_score(1.0, 0.0, 1.0, 1.0)


def test_skill_and_scaled_errors():
    train, test, fc = [10, 12, 11, 13, 14, 13, 15], [16, 15, 17], [15, 15, 16]
    # research vector (spec 8): scale 1.5, MAE 0.666667, MASE 0.444444, MAPE 4.044118%
    assert sp.mase(test, fc, train) == pytest.approx(0.444444, abs=1e-6)
    assert sp.scaled_absolute_error(test, fc, train) == pytest.approx([1 / 1.5, 0.0, 1 / 1.5])
    assert sp.mase([9, 13], [9.5, 12], [5, 9, 6, 10, 7, 11, 8, 12], m=2) == pytest.approx(0.75)
    assert sp.mape(test, fc) == pytest.approx(0.04044118, abs=1e-8)
    assert sp.wape(test, fc) == pytest.approx(2.0 / 48.0)
    assert sp.smape(test, fc) == pytest.approx((2 / 31 + 0 + 2 / 33) / 3)
    assert sp.skill_score([1.0, 2.0], [2.0, 4.0]) == pytest.approx(0.5)
    assert sp.skill_score([2.0, 4.0], [2.0, 4.0]) == 0.0 and sp.skill_score([3.0, 6.0], [2.0, 4.0]) == pytest.approx(-0.5)
    for bad in (lambda: sp.skill_score([1.0], [0.0]), lambda: sp.skill_score([1.0], [-2.0]), lambda: sp.skill_score([1.0, 2.0], [1.0]),
                lambda: sp.mase(test, fc, [3.0, 3.0, 3.0]), lambda: sp.mase(test, fc, [3.0], m=1), lambda: sp.mase(test, fc, train, m=0),
                lambda: sp.mase(test, fc, train, m=1.5), lambda: sp.mase(test, fc, [5, 9, 6, 10], m=4),
                lambda: sp.wape([0.0, 0.0], [1.0, 2.0]), lambda: sp.mape([1.0, 0.0], [1.0, 1.0])):
        with pytest.raises(ValueError):
            bad()


def test_percentage_error_hazards_are_real():
    # asymmetry stated in the mape docstring (research vector: APE(y=100, f=150) = 0.5, APE(y=150, f=100) = 0.333333)
    assert sp.mape([100.0], [150.0]) == pytest.approx(0.5) and sp.mape([150.0], [100.0]) == pytest.approx(1 / 3)
    assert sp.mape([100.0], [0.0]) == 1.0  # a forecast of zero never costs more than 100%
    assert sp.mape([100.0], [1000.0]) == 9.0  # over-forecasting is unbounded
    # sMAPE is not symmetric either, saturates at 2, and treats 0/0 as a perfect forecast
    assert sp.smape([100.0], [50.0]) == pytest.approx(2 / 3) and sp.smape([100.0], [150.0]) == pytest.approx(0.4)
    assert sp.smape([0.0], [5.0]) == 2.0 and sp.smape([0.0], [5000.0]) == 2.0
    assert sp.smape([0.0, 4.0], [0.0, 4.0]) == 0.0
    assert sp.wape([0.0, 10.0], [1.0, 9.0]) == pytest.approx(0.2)  # defined although one actual is zero


def test_per_observation_losses_feed_the_paired_test():
    rng = np.random.default_rng(19)
    y = rng.standard_normal(150)
    sharp, vague = sp.crps_gaussian(y, 0.0, 1.0), sp.crps_gaussian(y, 0.0, 3.0)
    assert sharp.shape == vague.shape == (150,)
    r = sp.dm_test(sharp, vague, alternative="less")
    assert r["valid"] and r["p_value"] < 1e-6  # the calibrated forecast has the smaller CRPS
    assert sp.skill_score(sharp, vague) > 0


# ================================================================ calibration


def test_pit_research_vector_and_ks_against_scipy():
    y = np.array([-1.5, -0.8, -0.3, 0.1, 0.2, 0.6, 0.9, 1.3, 1.8, 2.4])
    r = sp.pit_values(y, stats.norm.cdf)
    # research vector (spec 10): PIT mean 0.618060, KS D = 0.239828, p = 0.536399
    assert r["mean"] == pytest.approx(0.618060, abs=1e-6)
    assert r["variance"] == pytest.approx(0.102628, abs=1e-6)
    assert r["ks_statistic"] == pytest.approx(0.239828, abs=1e-6)
    assert r["ks_pvalue"] == pytest.approx(0.536399, abs=1e-6)
    assert r["p_value"] == r["ks_pvalue"] and r["valid"] and r["n"] == 10 and sum(r["histogram"]) == 10
    assert r["pit"] == pytest.approx(stats.norm.cdf(y))
    assert sp.pit_values(y, stats.norm.cdf(y))["ks_pvalue"] == r["ks_pvalue"]  # array form of cdf_values
    rng = np.random.default_rng(20)
    for n in (5, 60, 400, 10_500):
        u = rng.beta(1.02, 1.0, n)
        ref = stats.kstest(u, "uniform")
        got = sp.pit_values(u, u)
        assert got["ks_statistic"] == pytest.approx(ref.statistic, rel=1e-12)
        assert got["ks_pvalue"] == pytest.approx(ref.pvalue, rel=1e-7)
    # the statistic from its definition, sup over x of |F_n(x) - x|, on a fine grid plus the jump points
    u = np.sort(rng.random(25))
    grid = np.concatenate([np.linspace(0.0, 1.0, 2001), u, u - 1e-12])
    brute = max(abs(np.mean(u <= x) - x) for x in grid)
    assert sp.pit_values(u, u)["ks_statistic"] == pytest.approx(brute, abs=1e-4)
    json.dumps(r, allow_nan=False)


def test_pit_diagnoses_and_input_handling():
    rng = np.random.default_rng(21)
    y = rng.standard_normal(400)
    narrow = sp.pit_values(y, lambda v: stats.norm.cdf(v, 0.0, 0.6))
    assert narrow["p_value"] < 0.01 and narrow["variance"] > 1 / 12 and any("too narrow" in d for d in narrow["diagnosis"])
    wide = sp.pit_values(y, lambda v: stats.norm.cdf(v, 0.0, 1.8))
    assert wide["p_value"] < 0.01 and any("too wide" in d for d in wide["diagnosis"])
    low = sp.pit_values(y, lambda v: stats.norm.cdf(v, -0.5, 1.0))
    assert low["mean"] > 0.5 and any("located too low" in d for d in low["diagnosis"])
    multi = sp.pit_values(y, stats.norm.cdf, h=3)
    assert multi["method"].startswith("EWC") and multi["p_value"] == multi["moments_pvalue"]
    assert sp.pit_values(y, lambda v: float(stats.norm.cdf(v)) if np.ndim(v) == 0 else 0.5)["n"] == 400  # scalar-only callable
    assert sp.pit_values([0.3], [0.4])["valid"] is False
    for bad in (lambda: sp.pit_values([0.1, 0.2], [0.5, 1.2]), lambda: sp.pit_values([0.1, 0.2], [0.5]),
                lambda: sp.pit_values([0.1, 0.2], [0.5, 0.6], cdf_lower=[0.7, 0.1]), lambda: sp.pit_values([0.1, 0.2], [0.5, 0.6], bins=1)):
        with pytest.raises(ValueError):
            bad()


def test_pit_randomisation_makes_discrete_forecasts_uniform():
    rng = np.random.default_rng(22)
    y = rng.poisson(3.0, 600).astype(float)
    dist = stats.poisson(3.0)
    plain = sp.pit_values(y, dist.cdf)
    randomised = sp.pit_values(y, dist.cdf, cdf_lower=lambda v: dist.cdf(v - 1), seed=4)
    assert plain["p_value"] < 1e-6  # F(y) of a correct discrete forecast is not uniform
    assert randomised["p_value"] > 0.01 and randomised["mean"] == pytest.approx(0.5, abs=0.05)
    assert randomised == sp.pit_values(y, dist.cdf, cdf_lower=lambda v: dist.cdf(v - 1), seed=4)


@pytest.mark.slow
def test_pit_uniformity_tests_are_calibrated():
    # independent PITs: KS at 5%, 300 samples, SE 0.0126
    rng = np.random.default_rng(108)
    reps = 300
    ks = mom = 0
    for _ in range(reps):
        r = sp.pit_values(rng.standard_normal(100), special.ndtr)
        ks += r["p_value"] < 0.05
        mom += r["moments_pvalue"] < 0.05
    assert within(ks / reps, 0.05, reps), ks / reps
    assert within(mom / reps, 0.05, reps, slack=0.01), mom / reps  # Bonferroni of two approximate tests
    # serially dependent PITs (as for h = 2): marginally uniform, MA(1) dependence.  The KS test rejects about 14%
    # (0.08 is 3 of its standard errors below that); the EWC moment tests, which the function reports for h > 1,
    # hold their level.
    ks = main = 0
    for _ in range(reps):
        e = rng.standard_normal(201)
        z = (e[1:] + 0.8 * e[:-1]) / math.sqrt(1.64)
        r = sp.pit_values(z, special.ndtr, h=2)
        ks += r["ks_pvalue"] < 0.05
        main += r["p_value"] < 0.05
    assert ks / reps > 0.08, ks / reps
    assert main / reps <= 0.05 + 3 * 0.0126 + 0.01 and main / reps >= 0.008, main / reps


def test_ece_and_reliability_table_research_vectors():
    conf = [0.95, 0.90, 0.85, 0.60, 0.55, 0.30, 0.25, 0.10]
    out = [1, 1, 0, 1, 0, 0, 1, 0]
    assert sp.expected_calibration_error(conf, out, n_bins=5) == pytest.approx(0.175)  # research vector (spec 10)
    assert sp.expected_calibration_error(BRIER_P, BRIER_O) == pytest.approx(0.08)  # research vector
    table = sp.reliability_table(conf, out, n_bins=5)
    rows = [(r["lo"], r["hi"], r["n"], round(r["mean_p"], 4), round(r["freq"], 4)) for r in table["bins"]]
    # the brief's printed table: bins (lo, hi], count, mean forecast, observed frequency
    assert rows == [(0.0, 0.2, 1, 0.1, 0.0), (0.2, 0.4, 2, 0.275, 0.5), (0.4, 0.6, 2, 0.575, 0.5), (0.8, 1.0, 3, 0.9, 0.6667)]
    assert table["ece"] == pytest.approx(0.175) and table["mce"] == pytest.approx(0.9 - 2 / 3) and table["n"] == 8
    assert table["brier"] == pytest.approx(np.mean((np.array(conf) - np.array(out)) ** 2))


def test_ece_binning_convention_and_limits():
    # bins are (lo, hi]: every value k/10 belongs to the bin it closes, despite 0.3 * 10 not being exactly 3
    p = np.arange(0, 11) / 10.0
    table = sp.reliability_table(p, np.zeros(11), n_bins=10)
    assert [r["n"] for r in table["bins"]] == [2, 1, 1, 1, 1, 1, 1, 1, 1, 1]  # p = 0 joins the first bin
    assert [r["hi"] for r in table["bins"]] == pytest.approx(p[1:])
    # ECE is not a proper score: the base-rate forecast is perfectly "calibrated" and useless
    o = np.array([1, 0, 0, 0] * 25)
    assert sp.expected_calibration_error(np.full(100, 0.25), o) == pytest.approx(0.0, abs=1e-12)
    assert sp.expected_calibration_error(o.astype(float), o) == 0.0
    assert sp.expected_calibration_error(1.0 - o, o) == 1.0
    assert sp.expected_calibration_error(BRIER_P, BRIER_O, n_bins=1) == pytest.approx(abs(BRIER_P.mean() - BRIER_O.mean()))
    for bad in (lambda: sp.expected_calibration_error([0.5, 1.5], [0, 1]), lambda: sp.expected_calibration_error([0.5], [0.5]),
                lambda: sp.expected_calibration_error([0.5, 0.2], [1]), lambda: sp.reliability_table([0.5], [1], n_bins=0)):
        with pytest.raises(ValueError):
            bad()


def coverage_from_hits(hits, nominal=0.9, **kw):
    hits = np.asarray(hits, dtype=float)
    return sp.interval_coverage(2.0 * hits, -np.ones(hits.size), np.ones(hits.size), nominal, **kw)


def test_kupiec_research_vector_and_exact_binomial():
    hits = np.zeros(200)
    hits[np.arange(32) * 6] = 1  # 32 violations in 200
    assert hits.sum() == 32
    r = coverage_from_hits(hits, n_perm=0)
    assert r["violations"] == 32 and r["covered"] == 168 and r["coverage"] == pytest.approx(0.84)
    assert r["above"] == 32 and r["below"] == 0 and r["mean_width"] == 2.0
    # research vector (spec 10): LR = 6.898627, p = 0.008626; exact binomial p = 0.008882
    assert r["kupiec"]["lr"] == pytest.approx(6.898627, abs=1e-6)
    assert r["kupiec"]["p_value"] == pytest.approx(0.008626, abs=1e-6)
    assert r["kupiec"]["exact_p_value"] == pytest.approx(0.008882, abs=1e-6)
    for x, n, p in ((32, 200, 0.1), (0, 50, 0.1), (50, 50, 0.9), (3, 40, 0.05), (17, 60, 0.3), (9, 1000, 0.01)):
        assert sp._binomial_two_sided(x, n, p) == pytest.approx(stats.binomtest(x, n, p).pvalue, rel=1e-9)


def test_christoffersen_research_vector():
    hits = [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    r = coverage_from_hits(hits, n_perm=0)
    c = r["christoffersen"]
    # research vector (spec 10): (n00, n01, n10, n11) = (10, 3, 3, 3), pi01 = 0.230769, pi11 = 0.5, LR = 1.335810, p = 0.247774
    assert (c["n00"], c["n01"], c["n10"], c["n11"]) == (10, 3, 3, 3)
    assert c["pi01"] == pytest.approx(0.230769, abs=1e-6) and c["pi11"] == 0.5
    assert c["lr_ind"] == pytest.approx(1.335810, abs=1e-6)
    assert c["p_value"] == pytest.approx(0.247774, abs=1e-6)
    assert c["testable"] and c["mc_p_value"] is None
    # conditional coverage on the 19 transitions: LR_cc = LR_uc(transitions) + LR_ind, chi-square(2)
    x, n, p = 6, 19, 0.1
    lr_uc = -2 * (x * math.log(p) + (n - x) * math.log(1 - p) - x * math.log(x / n) - (n - x) * math.log(1 - x / n))
    assert c["lr_cc"] == pytest.approx(lr_uc + c["lr_ind"], rel=1e-10)
    assert c["p_value_cc"] == pytest.approx(stats.chi2.sf(c["lr_cc"], 2), rel=1e-9)
    assert any("expected" in w for w in r["warnings"])


def test_christoffersen_monte_carlo_p_value_matches_exact_enumeration():
    hits = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])  # three consecutive violations out of twelve periods

    def lr_ind(arr):
        prev, cur = arr[:-1], arr[1:]
        n00, n01 = np.sum((prev == 0) & (cur == 0)), np.sum((prev == 0) & (cur == 1))
        n10, n11 = np.sum((prev == 1) & (cur == 0)), np.sum((prev == 1) & (cur == 1))
        if n00 + n01 == 0 or n10 + n11 == 0:
            return 0.0

        def ll(zeros, ones, pr):
            return (zeros * math.log(1 - pr) if zeros else 0.0) + (ones * math.log(pr) if ones else 0.0)

        pi01, pi11, pi = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (arr.size - 1)
        return max(0.0, -2 * (ll(n00 + n10, n01 + n11, pi) - ll(n00, n01, pi01) - ll(n10, n11, pi11)))

    observed = lr_ind(hits)
    count = total = 0
    for pos in itertools.combinations(range(12), 3):
        arr = np.zeros(12, dtype=int)
        arr[list(pos)] = 1
        total += 1
        count += lr_ind(arr) >= observed - 1e-9
    assert (count, total) == (10, 220)
    c = coverage_from_hits(hits, n_perm=20000, seed=3)["christoffersen"]
    assert c["lr_ind"] == pytest.approx(observed, rel=1e-10)
    # Monte Carlo SE of a 4.5% proportion from 20000 placements is 0.0015; 4 SE = 0.006
    assert c["mc_p_value"] == pytest.approx(count / total, abs=0.006)
    assert c["p_value"] == pytest.approx(0.08106, abs=1e-5)  # the chi-square approximation is far off at this size
    assert c == coverage_from_hits(hits, n_perm=20000, seed=3)["christoffersen"]


def test_christoffersen_monte_carlo_on_long_series():
    # n = 6000 with 600 violations expected: 60 consecutive ones are expected, so the chi-square p-value is accurate and the
    # Monte Carlo p-value (drawn in several batches at this length) must agree with it up to Monte Carlo error
    # (SE at most 0.016 with 999 placements; 4 SE allowed).
    rng = np.random.default_rng(35)
    hits = (rng.random(6000) < 0.1).astype(int)
    c = coverage_from_hits(hits, n_perm=999, seed=2)["christoffersen"]
    assert c["testable"] and c["mc_p_value"] == pytest.approx(c["p_value"], abs=0.065)
    # the statistic and its placement distribution do not care which state is called a violation
    flipped = coverage_from_hits(1 - hits, n_perm=999, seed=2)["christoffersen"]
    assert flipped["lr_ind"] == pytest.approx(c["lr_ind"], rel=1e-9) and flipped["mc_p_value"] == c["mc_p_value"]
    short = (rng.random(300) < 0.7).astype(int)  # violations in the majority, on the all-at-once path
    a, b = coverage_from_hits(short, seed=5)["christoffersen"], coverage_from_hits(1 - short, seed=5)["christoffersen"]
    assert a["lr_ind"] == pytest.approx(b["lr_ind"], rel=1e-9) and a["mc_p_value"] == b["mc_p_value"]
    assert (a["n00"], a["n01"], a["n10"], a["n11"]) == (b["n11"], b["n10"], b["n01"], b["n00"])
    # beyond 50,000 periods the placements are skipped and only the chi-square p-value is given
    long = coverage_from_hits((rng.random(50_001) < 0.1).astype(int))
    assert long["christoffersen"]["testable"] and long["christoffersen"]["mc_p_value"] is None
    assert long["christoffersen"]["p_value"] is not None and long["warnings"] == []


def test_interval_coverage_edge_cases():
    none = coverage_from_hits(np.zeros(30))
    assert none["coverage"] == 1.0 and none["christoffersen"]["testable"] is False and none["christoffersen"]["p_value"] is None
    assert none["kupiec"]["lr"] == pytest.approx(-2 * 30 * math.log(0.9))
    every = coverage_from_hits(np.ones(30))
    assert every["coverage"] == 0.0 and every["christoffersen"]["testable"] is False
    last_only = coverage_from_hits([0] * 29 + [1])
    assert last_only["christoffersen"]["testable"] is False and "reason" in last_only["christoffersen"]
    two_sided = sp.interval_coverage([0.0, 5.0, -5.0, 1.0], [-1.0] * 4, [1.0] * 4, 0.5)
    assert (two_sided["below"], two_sided["above"], two_sided["covered"]) == (1, 1, 2)  # the closed interval covers its ends
    json.dumps(two_sided, allow_nan=False)
    for bad in (lambda: sp.interval_coverage([0.0], [1.0], [0.0], 0.9), lambda: sp.interval_coverage([0.0], [0.0], [1.0], 1.0),
                lambda: sp.interval_coverage([0.0, 1.0], [0.0], [1.0], 0.9), lambda: sp.interval_coverage([0.0], [0.0], [1.0], 0.9, n_perm=-1)):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.slow
def test_coverage_backtests_are_calibrated():
    # correct 90% intervals, independent outcomes, n = 500 (50 violations expected); 600 samples, SE 0.0089.
    # The likelihood-ratio statistics are discrete, hence 0.01 of slack; the exact binomial test may only be conservative.
    rng = np.random.default_rng(109)
    reps, n = 600, 500
    q = stats.norm.ppf(0.95)
    lo, hi = np.full(n, -q), np.full(n, q)
    kupiec = exact = ind = 0
    for _ in range(reps):
        r = sp.interval_coverage(rng.standard_normal(n), lo, hi, 0.9, n_perm=0)
        kupiec += r["kupiec"]["p_value"] < 0.05
        exact += r["kupiec"]["exact_p_value"] < 0.05
        ind += bool(r["christoffersen"]["testable"] and r["christoffersen"]["p_value"] < 0.05)
    assert within(kupiec / reps, 0.05, reps, slack=0.01), kupiec / reps
    assert exact / reps <= 0.05 + 3 * 0.0089, exact / reps
    assert within(ind / reps, 0.05, reps, slack=0.01), ind / reps
    # few expected consecutive violations (n p^2 = 2.5): the chi-square independence test rejects about 8%,
    # the Monte Carlo p-value stays at or below 5% (simulated 3.3%; 300 samples, SE 0.0126)
    reps, n = 300, 250
    chi = mc = 0
    for i in range(reps):
        c = sp.interval_coverage(rng.standard_normal(n), lo[:n], hi[:n], 0.9, n_perm=199, seed=i)["christoffersen"]
        chi += bool(c["testable"] and c["p_value"] < 0.05)
        mc += bool(c["testable"] and c["mc_p_value"] <= 0.05)
    assert mc / reps <= 0.05 + 3 * 0.0126 and mc / reps >= 0.003, mc / reps
    assert chi / reps > mc / reps
    # power: violations that cluster (a two-state chain with P(violation | violation) = 0.5, long-run rate 0.1)
    found = 0
    for i in range(30):
        hits, draws = np.zeros(500, dtype=int), rng.random(500)
        for t in range(1, 500):
            hits[t] = draws[t] < (0.5 if hits[t - 1] else 0.1 * 0.5 / 0.9)
        c = coverage_from_hits(hits, n_perm=199, seed=i)["christoffersen"]
        found += bool(c["testable"] and c["p_value"] < 0.05 and c["mc_p_value"] <= 0.05)
    assert found >= 28


# ================================================================== conformal


def test_split_conformal_radius_research_vectors():
    scores = np.round(np.arange(1, 11) * 0.1, 1)
    # research vector (spec 11): n = 10; alpha = 0.2 -> k = 9; 0.1 -> k = 10; 0.05 -> k = 11 > n
    assert sp.split_conformal_radius(scores, 0.2) == 0.9
    assert sp.split_conformal_radius(scores, 0.1) == 1.0
    assert sp.split_conformal_radius(scores, 0.05) == math.inf
    assert np.quantile(scores, 9 / 10, method="higher") == 1.0  # the off-by-one trap the brief names
    assert sp.split_conformal_radius(-scores[::-1], 0.2) == 0.9  # signed residuals in any order
    # the float trap: ceil((24 + 1) * (1 - 0.44)) is 15 in floating point, 14 exactly
    assert math.ceil(25 * (1 - 0.44)) == 15
    assert sp.split_conformal_radius(np.arange(1, 25), 0.44) == 14.0
    assert sp.split_conformal_radius(scores, 0.0) == math.inf and sp.split_conformal_radius(scores, -0.02) == math.inf
    assert sp.split_conformal_radius(scores, 1.0) == -math.inf and sp.split_conformal_radius(scores, 1.3) == -math.inf
    assert sp.split_conformal_radius(scores, Fraction(1, 5)) == 0.9
    with pytest.raises(ValueError):
        sp.split_conformal_radius([], 0.1)


def test_split_conformal_rank_is_exact_for_every_small_case():
    # independent rational arithmetic: k = ceil((n + 1)(1 - a/100)); with scores 1..n the k-th smallest is k
    mismatches = 0
    for n in range(1, 121):
        scores = np.arange(1, n + 1)
        for a100 in range(1, 51):
            k = math.ceil(Fraction(n + 1) * (1 - Fraction(a100, 100)))
            expected = math.inf if k > n else float(k)
            assert sp.split_conformal_radius(scores, a100 / 100) == expected
            mismatches += math.ceil((n + 1) * (1 - a100 / 100)) != k
    assert mismatches > 0  # floating point really does get some of these wrong


def test_conformal_coverage_band_research_vectors():
    rng = np.random.default_rng(23)
    # research vector (spec 11): 99% band of the covered count, and scipy's beta-binomial as a second computation
    for n_cal, n_test, band in ((500, 1000, [854, 939]), (1000, 1000, [863, 932]), (100, 500, [401, 484])):
        r = sp.conformal_coverage_check(rng.standard_normal(n_cal), rng.standard_normal(n_test), 0.1)
        k = math.ceil(Fraction(n_cal + 1) * Fraction(9, 10))
        assert r["k"] == k and r["band_count"] == band
        ref = stats.betabinom(n_test, k, n_cal + 1 - k)
        assert r["band_count"] == [int(ref.ppf(0.005)), int(ref.ppf(0.995))]
        assert r["p_value"] == pytest.approx(min(1.0, 2 * min(ref.cdf(r["covered"]), ref.sf(r["covered"] - 1))), rel=1e-6)
        assert r["expected_coverage"] == pytest.approx(k / (n_cal + 1))
        assert r["guarantee_lower"] == 0.9 and r["guarantee_upper"] == pytest.approx(0.9 + 1 / (n_cal + 1))
        assert r["coverage"] == r["covered"] / n_test and r["status"] in ("PASS", "FAIL")
    # the Beta(451, 50) law of coverage given the calibration set: 95% range [0.8725, 0.9249]
    assert stats.beta.ppf([0.025, 0.975], 451, 50) == pytest.approx([0.8725, 0.9249], abs=5e-5)
    tiny = sp.conformal_coverage_check([0.1, 0.2, 0.3], [5.0, 6.0], 0.1)
    assert tiny["infinite_radius"] and tiny["coverage"] == 1.0 and tiny["status"] == "PASS"
    json.dumps(tiny)
    with pytest.raises(ValueError):
        sp.conformal_coverage_check([0.1, 0.2], [0.1], 1.0)


def test_conformal_marginal_coverage_is_k_over_n_plus_1():
    # exact finite-sample result for continuous exchangeable scores: n = 19 -> 18/20, n = 20 -> 19/21.
    # 4000 draws: SE 0.0047, 3.4 SE = 0.016
    rng = np.random.default_rng(110)
    reps = 4000
    for n, expected in ((19, 18 / 20), (20, 19 / 21)):
        cal = np.abs(rng.standard_normal((reps, n)))
        test = np.abs(rng.standard_normal(reps))
        covered = np.mean([t <= sp.split_conformal_radius(c, 0.1) for c, t in zip(cal, test)])
        assert covered == pytest.approx(expected, abs=0.016)
        assert covered >= 0.9 - 0.016  # the guarantee itself


def test_conformal_coverage_check_accepts_exchangeable_data_and_catches_shift():
    rng = np.random.default_rng(111)
    reps = 400
    inside = sum(sp.conformal_coverage_check(rng.standard_normal(200), rng.standard_normal(400), 0.1)["within_band"]
                 for _ in range(reps))
    assert inside / reps >= 0.99 - 3 * 0.005  # a 99% band: SE of the miss rate over 400 runs is 0.005
    wider = sp.conformal_coverage_check(rng.standard_normal(500), 1.5 * rng.standard_normal(1000), 0.1)
    assert wider["status"] == "FAIL" and wider["coverage"] < wider["band_coverage"][0] and "below" in wider["detail"]
    narrower = sp.conformal_coverage_check(rng.standard_normal(500), 0.6 * rng.standard_normal(1000), 0.1)
    assert narrower["status"] == "FAIL" and narrower["coverage"] > narrower["band_coverage"][1]


def test_aci_research_vector_and_identity():
    alpha, gamma, a_t = 0.1, 0.05, 0.1
    errs = [0, 0, 1, 0, 1, 1, 0, 0, 0, 1]
    path = []
    for e in errs:
        a_t = sp.aci_step(a_t, alpha, covered=not e, gamma=gamma)
        path.append(a_t)
    # research vector (spec 12)
    assert path == pytest.approx([0.105, 0.11, 0.065, 0.07, 0.025, -0.02, -0.015, -0.01, -0.005, -0.05], abs=1e-12)
    assert np.mean(errs) - alpha == pytest.approx(0.3)
    assert (0.1 - path[-1]) / (len(errs) * gamma) == pytest.approx(0.3)  # the exact identity
    assert abs(np.mean(errs) - alpha) <= (max(0.1, 0.9) + gamma) / (len(errs) * gamma) == pytest.approx(1.9)
    for bad in (lambda: sp.aci_step(0.1, 0.1, True, 0.0), lambda: sp.aci_step(0.1, 1.0, True, 0.05)):
        with pytest.raises(ValueError):
            bad()


def test_aci_keeps_its_long_run_guarantee_through_a_shift():
    # scores double in scale half way; the theorem holds for ANY sequence (Gibbs & Candes, Proposition 4.1)
    rng = np.random.default_rng(112)
    T, window, gamma, target = 3000, 500, 0.01, 0.1
    scores = np.abs(rng.standard_normal(T)) * np.where(np.arange(T) < 1500, 1.0, 2.0)
    static_radius = sp.split_conformal_radius(scores[:window], target)
    a_t, errs = target, []
    for t in range(window, T):
        covered = bool(scores[t] <= sp.split_conformal_radius(scores[t - window : t], a_t))
        errs.append(0.0 if covered else 1.0)
        a_t = sp.aci_step(a_t, target, covered, gamma)
    errs = np.array(errs)
    steps = errs.size
    assert abs(errs.mean() - target) <= (max(target, 1 - target) + gamma) / (steps * gamma)
    assert errs.mean() - target == pytest.approx((target - a_t) / (steps * gamma), abs=1e-9)  # the exact identity
    after = np.arange(window, T) >= 1500
    assert 1 - errs[after].mean() > 0.87  # adaptive coverage recovers
    assert np.mean(scores[1500:] <= static_radius) < 0.70  # the static interval does not


# ================================================================== splitters


def as_lists(folds):
    return [(train.tolist(), test.tolist()) for train, test in folds]


def test_rolling_origin_research_vectors():
    # research vector (spec 13): n = 12, initial = 6, horizon = 2, step = 2
    assert as_lists(sp.rolling_origin_splits(12, 6, 2, step=2)) == [
        (list(range(0, 6)), [6, 7]), (list(range(0, 8)), [8, 9]), (list(range(0, 10)), [10, 11])]
    assert as_lists(sp.rolling_origin_splits(12, 6, 2, step=2, gap=1)) == [(list(range(0, 6)), [7, 8]), (list(range(0, 8)), [9, 10])]
    assert as_lists(sp.rolling_origin_splits(12, 6, 2, step=2, gap=1, max_train=4)) == [([2, 3, 4, 5], [7, 8]), ([4, 5, 6, 7], [9, 10])]


def test_rolling_origin_never_looks_ahead():
    for n, initial, horizon, step, gap, max_train in ((50, 10, 3, 1, 0, None), (50, 10, 3, 4, 2, 7), (23, 5, 1, 1, 5, None)):
        folds = sp.rolling_origin_splits(n, initial, horizon, step=step, gap=gap, max_train=max_train)
        assert len(folds) == (n - initial - gap - horizon) // step + 1
        for k, (train, test) in enumerate(folds):
            assert train.max() + gap < test.min() and test.max() < n and test.size == horizon
            assert train.max() + 1 == initial + k * step and test.min() == initial + k * step + gap
            assert np.all(np.diff(train) == 1) and np.all(np.diff(test) == 1)
            assert train.min() == (0 if max_train is None else max(0, train.max() + 1 - max_train))
    assert len(sp.rolling_origin_splits(10, 9, 1)) == 1
    for bad in (lambda: sp.rolling_origin_splits(10, 9, 2), lambda: sp.rolling_origin_splits(10, 0, 1),
                lambda: sp.rolling_origin_splits(10, 5, 1, step=0), lambda: sp.rolling_origin_splits(10, 5, 1, gap=-1),
                lambda: sp.rolling_origin_splits(10, 5, 1, max_train=0), lambda: sp.rolling_origin_splits(10.5, 5, 1)):
        with pytest.raises(ValueError):
            bad()


def test_blocked_kfold_purge_and_embargo_vector():
    # research vector (spec 13): purged K-fold, n = 20, K = 4, label horizon 2 (gap = 2), embargo = 1
    folds = as_lists(sp.blocked_kfold(20, 4, gap=2, embargo=1))
    assert folds[1] == ([0, 1, 2, 13, 14, 15, 16, 17, 18, 19], [5, 6, 7, 8, 9])
    assert folds[0] == (list(range(8, 20)), [0, 1, 2, 3, 4])
    assert folds[2] == ([0, 1, 2, 3, 4, 5, 6, 7, 18, 19], [10, 11, 12, 13, 14])
    assert folds[3] == (list(range(0, 13)), [15, 16, 17, 18, 19])


def test_blocked_kfold_properties():
    # fold sizes follow scikit-learn's documented KFold rule: the first n mod k folds get one extra observation
    assert [test.tolist() for _, test in sp.blocked_kfold(10, 3)] == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    for n, k, gap, embargo in ((37, 5, 0, 0), (37, 5, 3, 0), (40, 4, 2, 3)):
        folds = sp.blocked_kfold(n, k, gap=gap, embargo=embargo)
        assert np.concatenate([test for _, test in folds]).tolist() == list(range(n))
        for train, test in folds:
            before, after = train[train < test.min()], train[train > test.max()]
            assert before.size == max(0, test.min() - gap) and (before.size == 0 or before.max() == test.min() - gap - 1)
            assert after.size == max(0, n - test.max() - 1 - gap - embargo)
            assert after.size == 0 or after.min() == test.max() + 1 + gap + embargo
            assert not set(train.tolist()) & set(test.tolist())
    for bad in (lambda: sp.blocked_kfold(10, 1), lambda: sp.blocked_kfold(3, 4), lambda: sp.blocked_kfold(10, 2, gap=5),
                lambda: sp.blocked_kfold(10, 2, gap=-1)):
        with pytest.raises(ValueError):
            bad()


def test_group_kfold_keeps_groups_together():
    rng = np.random.default_rng(24)
    groups = rng.integers(0, 17, 200)
    folds = sp.group_kfold(groups, 4, seed=5)
    assert np.sort(np.concatenate([test for _, test in folds])).tolist() == list(range(200))
    for train, test in folds:
        assert not set(groups[train].tolist()) & set(groups[test].tolist())
        assert train.size + test.size == 200
    sizes = [test.size for _, test in folds]
    assert max(sizes) - min(sizes) <= np.bincount(groups).max()  # greedy balancing
    assert as_lists(sp.group_kfold(groups, 4, seed=5)) == as_lists(folds)
    even = np.repeat(np.arange(12), 5)  # equal-sized groups: the seed alone decides which groups share a fold
    assert [test.size for _, test in sp.group_kfold(even, 4, seed=5)] == [15, 15, 15, 15]
    assert as_lists(sp.group_kfold(even, 4, seed=5)) != as_lists(sp.group_kfold(even, 4, seed=6))
    names = ["a", "a", "b", "c", "c", "c", "d", "e"]
    for train, test in sp.group_kfold(names, 3):
        assert not {names[i] for i in train} & {names[i] for i in test}
    for bad in (lambda: sp.group_kfold(["a", "a", "b"], 3), lambda: sp.group_kfold([], 2), lambda: sp.group_kfold(["a", "b"], 1),
                lambda: sp.group_kfold([["a", "b"], ["c", "d"]], 2)):
        with pytest.raises(ValueError):
            bad()


# ============================================================= leakage checks


def test_duplicate_rows_research_vector():
    train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.001, 8.0]])
    test = np.array([[3.0, 4.0], [7.0, 8.0], [9.0, 1.0]])
    r = sp.duplicate_rows(train, test, decimals=2)
    # research vector (spec 14): exact overlap 1/3, 2/3 after rounding to 2 decimals
    assert r["exact"] == 1 and r["exact_share"] == pytest.approx(1 / 3) and r["exact_rows_b"] == [0]
    assert r["rounded"] == 2 and r["rounded_share"] == pytest.approx(2 / 3) and r["rounded_rows_b"] == [0, 1]
    assert r["status"] == "FAIL" and r["within_a"] == 0 and r["within_b"] == 0
    plain = sp.duplicate_rows(train, test)
    assert plain["exact"] == 1 and plain["rounded"] is None
    assert sp.duplicate_rows(train, test[1:], decimals=2)["status"] == "WARN"
    assert sp.duplicate_rows(train, test[2:], decimals=2)["status"] == "PASS"
    json.dumps(r, allow_nan=False)


def test_duplicate_rows_value_semantics():
    assert sp.duplicate_rows([[1.0, np.nan]], [[1.0, np.nan]])["exact"] == 1  # a missing value matches a missing value
    assert sp.duplicate_rows([[0.0, 1.0]], [[-0.0, 1.0]])["exact"] == 1
    assert sp.duplicate_rows(np.array([[1, 2]]), np.array([[1.0, 2.0]]))["exact"] == 1  # integers and floats compare by value
    assert sp.duplicate_rows([1.0, 2.0, 2.0], [2.0, 3.0])["exact"] == 1  # 1-D input is one column
    assert sp.duplicate_rows([1.0, 2.0, 2.0], [2.0, 3.0, 3.0])["within_a"] == 1
    assert sp.duplicate_rows([-0.004], [0.004], decimals=2)["rounded"] == 1  # both round to zero
    mixed = sp.duplicate_rows([["a", 1.0], ["b", 2.004]], [["b", 2.0], ["a", 1.0], ["c", 1.0]], decimals=2)
    assert mixed["exact"] == 1 and mixed["rounded"] == 2
    assert sp.duplicate_rows(np.empty((0, 2)), [[1.0, 2.0]])["exact"] == 0
    assert sp.duplicate_rows([["a", 3]], [["a", 3.0]])["exact"] == 1  # an integer and a float cell compare by value
    assert sp.duplicate_rows([["a", float("nan")]], [["a", float("nan")]])["exact"] == 1
    for bad in (lambda: sp.duplicate_rows([[1.0, 2.0]], [[1.0]]), lambda: sp.duplicate_rows([[1.0]], np.empty((0, 1))),
                lambda: sp.duplicate_rows([[1.0]], [[1.0]], decimals=-1), lambda: sp.duplicate_rows([[1.0, 2.0], [3.0]], [[1.0, 2.0]]),
                lambda: sp.duplicate_rows(np.zeros((2, 2, 2)), [[1.0, 2.0]])):
        with pytest.raises(ValueError):
            bad()


def test_temporal_order_check():
    ok = sp.temporal_order_check([1, 2, 3], [4, 5])
    assert ok["ok"] and ok["status"] == "PASS" and ok["gap"] == 1.0 and ok["train_max"] == 3.0 and ok["test_min"] == 4.0
    touching = sp.temporal_order_check([1, 2, 3], [3, 4])  # equal times are not "before"
    assert touching["status"] == "FAIL" and touching["train_at_or_after_test_start"] == 1 and touching["test_at_or_before_train_end"] == 1
    shuffled = sp.temporal_order_check([1, 5, 9, 2], [3, 4, 10])
    assert shuffled["status"] == "FAIL" and shuffled["train_at_or_after_test_start"] == 2 and shuffled["test_at_or_before_train_end"] == 2
    assert sp.temporal_order_check([1, 2, 3], [5, 6], min_gap=2)["ok"] and not sp.temporal_order_check([1, 2, 3], [4, 6], min_gap=2)["ok"]
    dates = sp.temporal_order_check(["2020-01-01", "2020-03-01"], ["2020-03-02", "2020-04-01"], min_gap=86400)
    assert dates["ok"] and dates["gap"] == 86400.0 and dates["train_max"] == "2020-03-01T00:00:00"
    late = sp.temporal_order_check(np.array(["2020-01-01", "2020-03-01"], dtype="datetime64[D]"), ["2020-02-01", "2020-04-01"])
    assert late["status"] == "FAIL" and late["train_at_or_after_test_start"] == 1
    json.dumps(late, allow_nan=False)
    for bad in (lambda: sp.temporal_order_check([], [1]), lambda: sp.temporal_order_check([1, 2], ["2020-01-01"]),
                lambda: sp.temporal_order_check(["yesterday"], ["today"]), lambda: sp.temporal_order_check([1.0, np.nan], [2.0])):
        with pytest.raises(ValueError):
            bad()


def test_feature_target_scan_flags_label_proxies():
    rng = np.random.default_rng(25)
    n = 400
    y = rng.standard_normal(n)
    X = np.column_stack([rng.standard_normal(n), y + 0.05 * rng.standard_normal(n), np.exp(2 * y), 0.5 * y + rng.standard_normal(n),
                         np.full(n, 3.0)])
    r = sp.feature_target_scan(X, y, names=["noise", "noisy_copy", "monotone", "honest", "constant"])
    assert sorted(r["flagged"]) == ["monotone", "noisy_copy"]
    assert r["status"] == "WARN" and not r["binary_target"]
    by_name = {f["name"]: f for f in r["features"]}
    assert by_name["monotone"]["spearman"] == pytest.approx(1.0) and abs(by_name["monotone"]["pearson"]) < 0.95  # only ranks see it
    assert by_name["noisy_copy"]["pearson"] == pytest.approx(np.corrcoef(X[:, 1], y)[0, 1])
    assert by_name["honest"]["spearman"] == pytest.approx(stats.spearmanr(X[:, 3], y)[0], rel=1e-9)
    assert by_name["constant"]["pearson"] is None and not by_name["constant"]["flag"]
    assert [f["strength"] for f in r["features"]] == sorted((f["strength"] for f in r["features"]), reverse=True)
    exact = sp.feature_target_scan(y.reshape(-1, 1), y)
    assert exact["flagged"] == ["x0"] and any("identical" in reason for reason in exact["features"][0]["reasons"])
    assert sp.feature_target_scan(X[:, [0, 3]], y)["status"] == "PASS"
    json.dumps(r, allow_nan=False)


def test_feature_target_scan_binary_target_uses_auc():
    # research vector (spec 14): scores [0.10, 0.35, 0.40, 0.62, 0.20] against [0.45, 0.70, 0.80, 0.30] give AUC 0.8
    x = np.array([0.10, 0.35, 0.40, 0.62, 0.20, 0.45, 0.70, 0.80, 0.30])
    y = np.array([0] * 5 + [1] * 4)
    rec = sp.feature_target_scan(x, y)["features"][0]
    assert rec["auc"] == pytest.approx(0.8) and rec["separation"] == pytest.approx(0.8) and not rec["flag"]
    assert sp.feature_target_scan(-x, y)["features"][0]["auc"] == pytest.approx(0.2)
    rng = np.random.default_rng(26)
    labels = (rng.random(300) < 0.1).astype(float)  # rare class: correlation stays modest while separation is perfect
    leak = np.where(labels == 1, 5.0, 0.0) + rng.standard_normal(300)
    X = np.column_stack([leak, rng.standard_normal(300)])
    X[::17, 1] = np.nan  # missing values are skipped pairwise
    r = sp.feature_target_scan(X, labels, names=["id_like", "noise"])
    assert r["binary_target"] and r["flagged"] == ["id_like"]
    top = r["features"][0]
    assert top["separation"] > 0.99 and abs(top["pearson"]) < 0.95
    pos, neg = leak[labels == 1], leak[labels == 0]
    assert top["auc"] == pytest.approx(np.mean(pos[:, None] > neg[None, :]), rel=1e-12)
    for bad in (lambda: sp.feature_target_scan(X, labels[:10]), lambda: sp.feature_target_scan(X, labels, names=["a"])):
        with pytest.raises(ValueError):
            bad()


def kfold_ols(X, y, k=5):
    n = len(y)
    pred = np.empty(n)
    for test in np.array_split(np.arange(n), k):
        train = np.setdiff1d(np.arange(n), test)
        beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(train.size), X[train]]), y[train], rcond=None)
        pred[test] = np.column_stack([np.ones(test.size), X[test]]) @ beta
    return pred


def leaky_screening(X, y, top=5):
    """The classic leak: pick the features most correlated with y on ALL rows, then cross-validate honestly."""
    xc, yc = X - X.mean(axis=0), y - y.mean()
    corr = np.abs(xc.T @ yc) / (np.sqrt((xc**2).sum(axis=0)) * np.sqrt((yc**2).sum()))
    return kfold_ols(X[:, np.argsort(corr)[-top:]], y)


def neg_mse(y, pred):
    return -float(np.mean((y - pred) ** 2))


def test_target_shuffle_test_separates_honest_from_leaky_pipelines():
    rng = np.random.default_rng(27)
    n = 80
    X_small = rng.standard_normal((n, 3))
    y_signal = 0.9 * X_small[:, 0] + rng.standard_normal(n)
    honest = sp.target_shuffle_test(kfold_ols, X_small, y_signal, neg_mse, n_perm=19, seed=1)
    assert honest["status"] == "PASS" and honest["signal_detected"] and not honest["leak_suspected"]
    # research vector (spec 14): p = (C + 1) / (B + 1); here no shuffled run beats the real one, so C = 0, B = 19
    assert honest["p_value"] == pytest.approx(1 / 20)
    assert honest["p_value"] == (sum(s >= honest["real_score"] for s in honest["shuffled_scores"]) + 1) / 20
    assert honest["real_minus_chance"] > 0 and len(honest["shuffled_scores"]) == 19

    noise = sp.target_shuffle_test(kfold_ols, X_small, rng.standard_normal(n), neg_mse, n_perm=19, seed=2)
    assert noise["status"] == "WARN" and not noise["leak_suspected"]

    X_wide, y_noise = rng.standard_normal((n, 200)), rng.standard_normal(n)
    leaky = sp.target_shuffle_test(leaky_screening, X_wide, y_noise, neg_mse, n_perm=19, seed=3)
    assert leaky["status"] == "FAIL" and leaky["leak_suspected"] and leaky["shuffled_minus_chance"] > 0.2
    assert leaky["leak_p_value"] < 1e-6
    assert leaky == sp.target_shuffle_test(leaky_screening, X_wide, y_noise, neg_mse, n_perm=19, seed=3)  # seeded
    json.dumps(leaky, allow_nan=False)


def test_target_shuffle_test_handles_partial_predictions_and_labels():
    rng = np.random.default_rng(28)
    n = 120
    X = rng.standard_normal((n, 2))
    labels = np.where(X[:, 0] + 0.5 * rng.standard_normal(n) > 0, "up", "down")
    first = np.arange(n) < n // 2

    def crossfit_classifier(X_, y_):
        # two-fold cross-fitting with string labels: every row is predicted by a model that never saw its label
        out = np.empty(n, dtype=object)
        for train, test in ((first, ~first), (~first, first)):
            up = X_[train][y_[train] == "up", 0].mean()
            down = X_[train][y_[train] == "down", 0].mean()
            out[test] = np.where(np.abs(X_[test, 0] - up) < np.abs(X_[test, 0] - down), "up", "down")
        return out

    def accuracy(truth, guess):
        return float(np.mean(truth == guess))

    r = sp.target_shuffle_test(crossfit_classifier, X, labels, accuracy, n_perm=19, seed=5)
    assert r["real_score"] > 0.75 and r["status"] == "PASS" and r["p_value"] == pytest.approx(0.05)
    assert r["chance_mean"] == pytest.approx(0.5, abs=0.06)  # chance for a balanced two-class accuracy

    def holdout_regressor(X_, y_):
        pred = np.full(n, np.nan)  # rows the pipeline never predicts are NaN and are left out of the score
        beta, *_ = np.linalg.lstsq(X_[:60], y_[:60], rcond=None)
        pred[60:] = X_[60:] @ beta
        return pred

    y = X @ np.array([1.0, -0.5]) + 0.5 * rng.standard_normal(n)
    part = sp.target_shuffle_test(holdout_regressor, X, y, neg_mse, n_perm=19, seed=6)
    assert part["status"] == "PASS" and math.isfinite(part["real_score"])
    # a score that does not depend on the pairing at all: nothing to detect, nothing to accuse
    flat = sp.target_shuffle_test(lambda X_, y_: np.zeros(n), X, y, lambda truth, guess: 1.0, n_perm=5)
    assert flat["status"] == "WARN" and flat["p_value"] == 1.0 and flat["leak_p_value"] == 1.0 and flat["leak_t"] == 0.0
    assert flat["shuffled_minus_chance"] == 0.0 and not flat["leak_suspected"]
    with pytest.raises(ValueError):
        sp.target_shuffle_test(lambda X_, y_: np.zeros(n), X, y, lambda truth, guess: float("nan"))
    for bad in (lambda: sp.target_shuffle_test(lambda X_, y_: np.zeros(5), X, y, neg_mse),
                lambda: sp.target_shuffle_test(lambda X_, y_: np.full(n, np.nan), X, y, neg_mse),
                lambda: sp.target_shuffle_test(holdout_regressor, X, y, neg_mse, n_perm=1),
                lambda: sp.target_shuffle_test(holdout_regressor, X[:3], y[:3], neg_mse)):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.slow
def test_target_shuffle_test_does_not_accuse_honest_pipelines():
    # the leak flag uses a 1% one-sided test and an honest pipeline sits slightly below chance on shuffled targets,
    # so false accusations must be rare: at most 2 in 80 runs (P(more than 2 | rate 1%) is about 5%; the simulated
    # rate is zero in 600 runs).  Its permutation p-value is exact: an honest pipeline on pure noise "detects
    # signal" 1 time in 20 (SE 0.024 over 80 runs).
    rng = np.random.default_rng(113)
    half = np.arange(60) < 30

    def crossfit_ols(X, y):
        pred = np.empty(60)
        for train, test in ((half, ~half), (~half, half)):
            A = np.column_stack([np.ones(30), X[train]])
            pred[test] = np.column_stack([np.ones(30), X[test]]) @ np.linalg.solve(A.T @ A, A.T @ y[train])
        return pred

    reps = 80
    fails = signals = 0
    for i in range(reps):
        r = sp.target_shuffle_test(crossfit_ols, rng.standard_normal((60, 3)), rng.standard_normal(60), neg_mse, n_perm=19, seed=i)
        fails += r["status"] == "FAIL"
        signals += r["signal_detected"]
    assert fails <= 2, fails
    assert signals / reps <= 0.05 + 3 * 0.024, signals / reps


def test_population_stability_index_research_vector():
    expected = np.repeat([0.5, 1.5, 2.5, 3.5], 25)
    actual = np.repeat([0.5, 1.5, 2.5, 3.5], [10, 20, 30, 40])
    r = sp.population_stability_index(expected, actual, bins=4, n_perm=199, seed=0)
    # research vector (spec 14): shares [0.25] * 4 against [0.1, 0.2, 0.3, 0.4] give PSI 0.228217
    assert r["psi"] == pytest.approx(0.228217, abs=1e-6)
    assert [b["expected"] for b in r["bins"]] == [0.25] * 4 and [b["actual"] for b in r["bins"]] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert sum(b["term"] for b in r["bins"]) == pytest.approx(r["psi"])
    assert r["bins_used"] == 4 and r["band"] == "moderate" and r["p_value_method"] == "permutation" and r["p_value"] < 0.05
    assert r["expected_under_no_shift"] == pytest.approx(3 * (1 / 100 + 1 / 100))
    json.dumps(r, allow_nan=False)


def test_population_stability_index_against_the_direct_formula():
    rng = np.random.default_rng(29)
    e, a = rng.standard_normal(500), 0.2 + 1.2 * rng.standard_normal(700)
    r = sp.population_stability_index(e, a, bins=10)
    edges = np.quantile(e, np.arange(1, 10) / 10)
    share_e = np.bincount(np.searchsorted(edges, e, side="right"), minlength=10) / 500
    share_a = np.bincount(np.searchsorted(edges, a, side="right"), minlength=10) / 700
    assert r["psi"] == pytest.approx(float(np.sum((share_a - share_e) * np.log(share_a / share_e))), rel=1e-10)
    assert [b["actual"] for b in r["bins"]] == pytest.approx(share_a) and r["p_value_method"] == "chi-square"
    assert r["p_value"] == pytest.approx(stats.chi2.sf(r["psi"] / (1 / 500 + 1 / 700), 9), rel=1e-9) and r["p_value"] < 0.05
    same = sp.population_stability_index(e, e)
    assert same["psi"] == pytest.approx(0.0, abs=1e-12) and same["p_value"] == pytest.approx(1.0)
    binary = sp.population_stability_index([0] * 60 + [1] * 40, [0] * 30 + [1] * 70, bins=10)  # ties merge the bins
    assert binary["bins_used"] == 2 and binary["psi"] == pytest.approx((0.7 - 0.4) * math.log(0.7 / 0.4) + (0.3 - 0.6) * math.log(0.3 / 0.6))
    assert sp.population_stability_index([1.0] * 5, [1.0, 2.0])["p_value"] is None
    empty_bin = sp.population_stability_index(np.arange(100.0), np.arange(50.0), bins=4, n_perm=0)
    assert math.isfinite(empty_bin["psi"]) and empty_bin["p_value_reliable"] is False  # floored shares, never infinity
    with pytest.raises(ValueError):
        sp.population_stability_index(e, a, bins=1)


def test_population_stability_index_permutation_against_a_plain_loop(monkeypatch):
    # 10 observations per bin in the new sample, so the p-value comes from relabelling; the vectorised relabelling
    # (several batches at this size) is compared with an explicit loop over the direct numpy formula.
    rng = np.random.default_rng(36)
    e, a = rng.standard_normal(2000), 0.12 + rng.standard_normal(200)
    r = sp.population_stability_index(e, a, bins=20, n_perm=999, seed=7)
    assert r["p_value_method"] == "permutation" and r["p_value_reliable"] is True

    def direct(first, second):
        edges = np.quantile(first, np.arange(1, 20) / 20)
        se = np.maximum(np.bincount(np.searchsorted(edges, first, side="right"), minlength=20) / first.size, 1e-4)
        sa = np.maximum(np.bincount(np.searchsorted(edges, second, side="right"), minlength=20) / second.size, 1e-4)
        return float(np.sum((sa - se) * np.log(sa / se)))

    assert r["psi"] == pytest.approx(direct(e, a), rel=1e-10)
    pooled, loops = np.concatenate([e, a]), 300
    count = 0
    for _ in range(loops):
        mixed = rng.permutation(pooled)
        count += direct(mixed[:2000], mixed[2000:]) >= r["psi"]
    brute = (count + 1) / (loops + 1)
    # two independent Monte Carlo estimates of the same p-value: SE of the difference is at most 0.5 * sqrt(1/999 + 1/300) = 0.033
    assert r["p_value"] == pytest.approx(brute, abs=0.12)
    assert r == sp.population_stability_index(e, a, bins=20, n_perm=999, seed=7)
    # pooled samples above the size limit fall back to the chi-square reference and say that it is rough here
    monkeypatch.setattr(sp, "_PSI_PERMUTATION_MAX_N", 1000)
    rough = sp.population_stability_index(e, a, bins=20)
    assert rough["p_value_method"] == "chi-square" and rough["p_value_reliable"] is False and rough["psi"] == r["psi"]


@pytest.mark.slow
def test_population_stability_index_null_behaviour():
    # no shift, N = M = 1000, 10 bins: PSI / (1/N + 1/M) is close to chi-square(9), so the mean PSI is 0.018
    # (400 samples; SE of the 5% rate is 0.0109, SE of the mean about 0.0004, i.e. 2.4%)
    rng = np.random.default_rng(114)
    reps = 400
    vals, rej = [], 0
    for _ in range(reps):
        r = sp.population_stability_index(rng.standard_normal(1000), rng.standard_normal(1000))
        vals.append(r["psi"])
        rej += r["p_value"] < 0.05
    assert within(rej / reps, 0.05, reps), rej / reps
    assert np.mean(vals) == pytest.approx(0.018, rel=0.09)
    # small samples (N = M = 50): the folklore "major shift" band fires about 3 times in 4 with no shift at all,
    # while the permutation p-value keeps its level (200 samples, SE 0.0154)
    reps = 200
    major = rej = 0
    for i in range(reps):
        r = sp.population_stability_index(rng.standard_normal(50), rng.standard_normal(50), n_perm=99, seed=i)
        assert r["p_value_method"] == "permutation"
        major += r["band"] == "major"
        rej += r["p_value"] <= 0.05
    assert major / reps > 0.5, major / reps
    assert rej / reps <= 0.05 + 3 * 0.0154, rej / reps
    shifted = sp.population_stability_index(rng.standard_normal(60), 1.0 + rng.standard_normal(60), n_perm=199)
    assert shifted["p_value"] <= 0.01


def test_ks_shift_research_vector_and_exact_enumeration():
    a, b = [0.10, 0.35, 0.40, 0.62, 0.20], [0.45, 0.70, 0.80, 0.30]
    r = sp.ks_shift(a, b)
    assert r["statistic"] == pytest.approx(0.55) and r["p_value"] == pytest.approx(0.428571, abs=1e-6)  # research vector
    # exact permutation distribution of D over all 126 ways to split the nine values 5 / 4
    pooled = np.array(a + b)

    def d_stat(first, second):
        return max(abs(np.mean(first <= v) - np.mean(second <= v)) for v in pooled)

    count = 0
    for chosen in itertools.combinations(range(9), 5):
        mask = np.zeros(9, dtype=bool)
        mask[list(chosen)] = True
        count += d_stat(pooled[mask], pooled[~mask]) >= 0.55 - 1e-12
    assert r["p_value"] == pytest.approx(count / 126, abs=1e-12)
    rng = np.random.default_rng(30)
    assert sp.ks_shift(rng.standard_normal(400), 0.5 + rng.standard_normal(400))["p_value"] < 1e-6
    assert (r["n_a"], r["n_b"]) == (5, 4)


# ======================================================== certificate profile


def test_certificate_profile_research_gate_vector():
    # research vector (spec 15): d, four clusters of three.  iid SE 0.059618, t 2.3762; CR1 SE 0.100347,
    # t 1.411773, one-sided p (3 df) 0.126431; EWC (nu = 2) t 3.809557, one-sided p 0.031257.
    champion, baseline = -1.0 + GATE_D, -np.ones(12)
    p = sp.certificate_profile(champion, baseline, clusters=GATE_CLUSTERS)
    assert p["profile"] == "predictive" and p["ok"] and p["n_units"] == 12 and p["h"] == 1
    assert p["mean_gain"] == pytest.approx(0.141667, abs=1e-6)
    assert p["gain_se"] == pytest.approx(0.059618, abs=1e-6)
    assert p["gain_t"] == pytest.approx(2.3762, abs=5e-5)
    assert p["gain_df"] == 11 and p["gain_p_one_sided"] == pytest.approx(stats.t.sf(p["gain_t"], 11), rel=1e-9)
    crit = stats.t.ppf(0.975, 11)
    assert p["gain_ci95"] == pytest.approx([p["mean_gain"] - crit * p["gain_se"], p["mean_gain"] + crit * p["gain_se"]])
    assert p["dm"]["statistic"] == pytest.approx(-p["gain_t"]) and p["dm"]["alternative"] == "less"  # loss orientation
    assert p["dm"]["ewc"]["statistic"] == pytest.approx(-3.809557, abs=1e-6)
    assert p["dm"]["ewc"]["p_value"] == pytest.approx(0.031257, abs=1e-6)
    assert (p["wins"], p["losses"], p["ties"]) == (8, 2, 2) and p["win_rate"] == pytest.approx(0.8)
    assert p["sign_test_p"] == pytest.approx(stats.binomtest(8, 10, 0.5, alternative="greater").pvalue)
    assert p["relative_skill"] == pytest.approx(1 - (1 - 0.141667) / 1.0, abs=1e-6)  # losses are 1 - d against 1
    c = p["clusters"]
    assert c["n_clusters"] == 4 and c["se"] == pytest.approx(0.100347, abs=1e-6)
    assert c["t"] == pytest.approx(1.411773, abs=1e-6) and c["df"] == 3
    assert c["p_one_sided"] == pytest.approx(0.126431, abs=1e-6)
    assert c["cluster_gains"]["2"] == pytest.approx(0.4) and c["positive"] == 2 and c["largest_cluster_share"] == 0.25
    assert c["leave_one_out_worst"] == "2" and c["leave_one_out_min_gain"] == pytest.approx(np.delete(GATE_D, [6, 7, 8]).mean())
    assert p["halves"]["first"]["mean_gain"] == pytest.approx(GATE_D[:6].mean()) and p["halves"]["same_sign"]
    assert p["trimmed_gain"] == {"dropped_each_tail": 1, "mean_gain": pytest.approx(np.sort(GATE_D)[1:11].mean())}
    text = " ".join(p["warnings"])
    assert "Only 12 paired units" in text and "Only 4 clusters" in text and "within clusters" in text
    assert "mean gain 0.141667" in p["summary"]
    json.dumps(p, allow_nan=False)


def test_certificate_profile_orientation_and_plain_warnings():
    rng = np.random.default_rng(31)
    n = 300
    base_loss = rng.gamma(2.0, size=n)
    better = sp.certificate_profile(-(base_loss - 0.2 + 0.3 * rng.standard_normal(n)), -base_loss)
    assert better["mean_gain"] > 0 and better["gain_p_one_sided"] < 1e-6 and better["dm"]["statistic"] < 0
    assert better["gain_ci95"][0] > 0 and better["warnings"] == [] and better["halves"]["both_positive"]
    worse = sp.certificate_profile(-(base_loss + 0.2 + 0.3 * rng.standard_normal(n)), -base_loss)
    assert worse["mean_gain"] < 0 and worse["gain_p_one_sided"] > 0.99
    assert any("does not beat the baseline" in w for w in worse["warnings"])
    noise = sp.certificate_profile(-(base_loss + 0.3 * rng.standard_normal(n) - 0.01), -base_loss)
    if noise["mean_gain"] > 0 and noise["gain_p_one_sided"] > 0.05:
        assert any("could be noise" in w for w in noise["warnings"])
    # scores that are not negative losses: no relative skill, with the reason
    returns = sp.certificate_profile(rng.standard_normal(n) * 0.01 + 0.002, rng.standard_normal(n) * 0.01)
    assert returns["relative_skill"] is None and "negative" in returns["relative_skill_note"]


def test_certificate_profile_stability_warnings():
    rng = np.random.default_rng(32)
    n = 200
    flips = np.concatenate([0.5 + 0.2 * rng.standard_normal(n // 2), -0.3 + 0.2 * rng.standard_normal(n // 2)])
    p = sp.certificate_profile(-1.0 + flips, -np.ones(n))
    assert not p["halves"]["same_sign"] and any("changes sign" in w for w in p["warnings"])
    assert p["halves"]["difference_z"] < -5

    fading = np.concatenate([0.6 + 0.2 * rng.standard_normal(n // 2), 0.1 + 0.2 * rng.standard_normal(n // 2)])
    q = sp.certificate_profile(-1.0 + fading, -np.ones(n))
    assert q["halves"]["same_sign"] and any("differs between the two halves" in w for w in q["warnings"])

    spike = np.full(n, -0.01) + 0.002 * rng.standard_normal(n)
    spike[17] = 30.0  # one unit carries the whole gain
    s = sp.certificate_profile(spike, np.zeros(n))
    assert s["mean_gain"] > 0 and s["trimmed_gain"] == {"dropped_each_tail": 10, "mean_gain": pytest.approx(np.sort(spike)[10:190].mean())}
    assert s["trimmed_gain"]["mean_gain"] < 0 and any("a few extreme units" in w for w in s["warnings"])
    assert any("minority of large wins" in w for w in s["warnings"])
    # a small real gain in symmetric noise is NOT accused: trimming both tails equally leaves it in place
    small = 0.05 + rng.standard_normal(10_000)  # a gain of one twentieth of the noise, about 5 standard errors
    t = sp.certificate_profile(small, np.zeros(10_000))
    assert t["gain_p_one_sided"] < 0.01 and t["trimmed_gain"]["mean_gain"] > 0.02
    assert np.sort(small)[:9500].mean() < 0  # dropping only the top 5% would have turned it negative
    assert not any("extreme units" in w for w in t["warnings"])

    walk = np.empty(n)  # strongly autocorrelated gains: an h = 1 test understates the uncertainty
    walk[0] = 0.0
    for t in range(1, n):
        walk[t] = 0.9 * walk[t - 1] + rng.standard_normal()
    a = sp.certificate_profile(walk + 0.5, np.zeros(n))
    assert a["lag1_autocorrelation"] > 0.7 and any("positively correlated" in w for w in a["warnings"])
    assert not any("positively correlated" in w for w in sp.certificate_profile(walk + 0.5, np.zeros(n), h=5)["warnings"])

    one_cluster = np.concatenate([np.full(20, 2.0) + rng.standard_normal(20) * 0.1, rng.standard_normal(180) * 0.1 - 0.05])
    labels = ["big"] * 20 + [f"c{i % 9}" for i in range(180)]
    c = sp.certificate_profile(one_cluster, np.zeros(n), clusters=labels)
    assert c["clusters"]["leave_one_out_worst"] == "big" and any("depends on one cluster" in w for w in c["warnings"])


def test_certificate_profile_reports_an_unusable_long_run_variance():
    # the brief's negative-variance pair as unit scores (negative losses) at h = 3
    p = sp.certificate_profile(-(N2**2), -(N1**2), h=3)
    assert p["ok"] and p["dm"]["valid"] is False and p["dm"]["lrv_nonpositive"] and p["gain_p_one_sided"] is None
    assert p["mean_gain"] == pytest.approx(0.4435)
    assert any("could not be computed" in w and "EWC" in w for w in p["warnings"])
    assert "no valid test statistic" in p["summary"]
    fragile = sp.certificate_profile(-(E2**2), -(E1**2), h=3)
    assert fragile["dm"]["lrv_fragile"] and any("close to zero" in w for w in fragile["warnings"])
    json.dumps(p, allow_nan=False)


def test_certificate_profile_model_confidence_set():
    rng = np.random.default_rng(33)
    n = 240
    common = rng.standard_normal(n)
    champion = -(common + 0.3 * rng.standard_normal(n)) ** 2
    twin = -(common + 0.3 * rng.standard_normal(n)) ** 2  # as good as the champion
    weak = champion - 1.0 - 0.5 * rng.standard_normal(n) ** 2  # clearly worse
    baseline = -(common + 1.0 * rng.standard_normal(n)) ** 2
    matrix = np.column_stack([weak, champion, twin])
    p = sp.certificate_profile(champion, baseline, trial_matrix=matrix)
    m = p["mcs"]
    assert m["n_trials"] == 3 and m["n_units"] == n and m["champion_column"] == 1 and m["champion_in_set"] is True
    assert m["included"] == [1, 2] and m["pvalues"]["0"] < 0.1 and m["confidence"] == 0.9
    assert any("cannot be told apart" in w for w in p["warnings"])
    # the ledger's (cand_ids, unit_ids, matrix) tuple is accepted as is
    named = sp.certificate_profile(champion, baseline, trial_matrix=(["C1", "C2", "C3"], list(range(n)), matrix))
    assert named["mcs"]["included_names"] == ["C2", "C3"]
    # a champion that is not among the best trials is called out
    outside = sp.certificate_profile(weak, baseline, trial_matrix=matrix)
    assert outside["mcs"]["champion_column"] == 0 and outside["mcs"]["champion_in_set"] is False
    assert any("not in the 90% model confidence set" in w for w in outside["warnings"])
    unknown = sp.certificate_profile(champion + 1e-3, baseline, trial_matrix=matrix)
    assert unknown["mcs"]["champion_column"] is None and unknown["mcs"]["champion_in_set"] is None
    assert p["mcs"] == sp.certificate_profile(champion, baseline, trial_matrix=matrix)["mcs"]  # seeded
    json.dumps(p, allow_nan=False)
    # the trial matrix is usually on another split (other units), so the champion's column is named explicitly
    vault_c, vault_b = champion[:100], baseline[:100]
    by_name = sp.certificate_profile(vault_c, vault_b, trial_matrix=(["C1", "C2", "C3"], list(range(n)), matrix), champion_trial="C2")
    assert by_name["mcs"]["champion_column"] == 1 and by_name["mcs"]["champion_in_set"] is True
    by_index = sp.certificate_profile(vault_c, vault_b, trial_matrix=matrix, champion_trial=0)
    assert by_index["mcs"]["champion_column"] == 0 and by_index["mcs"]["champion_in_set"] is False
    assert sp.certificate_profile(vault_c, vault_b, trial_matrix=matrix)["mcs"]["champion_column"] is None
    for bad in ("nope", 3, -1, 1.5, True):
        lost = sp.certificate_profile(vault_c, vault_b, trial_matrix=matrix, champion_trial=bad)
        assert lost["mcs"]["champion_column"] is None and any("champion_trial" in w for w in lost["warnings"])
    # the set is still reported when no paired comparison is possible
    alone = sp.certificate_profile([1.0], [0.5], trial_matrix=matrix)
    assert not alone["ok"] and alone["mcs"]["included"] == [1, 2]
    assert sp.certificate_profile(None, None, trial_matrix=matrix)["mcs"]["n_trials"] == 3


def test_certificate_profile_caps_the_number_of_trials_examined(monkeypatch):
    rng = np.random.default_rng(37)
    n = 120
    matrix = -(rng.standard_normal((n, 8)) ** 2) - np.array([0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 6.4])
    monkeypatch.setattr(sp, "_MCS_MAX_TRIALS", 4)
    p = sp.certificate_profile(-np.ones(n), -2 * np.ones(n), trial_matrix=matrix, champion_trial=7)
    m = p["mcs"]
    assert m["n_trials"] == 8 and m["n_examined"] == 4 and set(m["pvalues"]) == {"0", "1", "2", "7"}  # the champion is kept in
    assert m["champion_column"] == 7 and m["champion_in_set"] is False and m["best_trial"] == 0
    assert any("best mean score out of 8" in w for w in p["warnings"])
    json.dumps(p, allow_nan=False)


THIN_INPUTS = [
    dict(champion_unit_scores=None, baseline_unit_scores=None),
    dict(champion_unit_scores=[], baseline_unit_scores=[]),
    dict(champion_unit_scores=[1.0], baseline_unit_scores=[0.5]),
    dict(champion_unit_scores=[1.0, 2.0], baseline_unit_scores=[0.5]),
    dict(champion_unit_scores=[1.0, 2.0, 3.0], baseline_unit_scores=[1.0, 2.0, 3.0]),
    dict(champion_unit_scores=[1.0, 2.0, 3.0], baseline_unit_scores=[0.0, 1.0, 2.0]),
    dict(champion_unit_scores=[np.nan, np.inf, 1.0, 2.0], baseline_unit_scores=[0.0, 1.0, np.nan, 1.5]),
    dict(champion_unit_scores=[np.nan] * 3, baseline_unit_scores=[1.0] * 3),
    dict(champion_unit_scores="abc", baseline_unit_scores=[1.0, 2.0, 3.0]),
    dict(champion_unit_scores=[["a"]], baseline_unit_scores=[[1.0]]),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], h=0),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], h=None),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], h="x"),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], h=50),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], clusters=["a", "b"]),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], clusters=["a"] * 4),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], clusters=7),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], trial_matrix=[1.0, 2.0]),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], trial_matrix=[[1.0, 2.0], [3.0]]),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], trial_matrix=np.full((10, 3), np.nan)),
    dict(champion_unit_scores=[1.0, 2.0, 0.5, 3.0], baseline_unit_scores=[0.5, 1.0, 1.5, 2.0], trial_matrix="matrix"),
    dict(champion_unit_scores=None, baseline_unit_scores=[1.0], trial_matrix=np.arange(40.0).reshape(10, 4)),
    dict(champion_unit_scores=np.arange(10.0), baseline_unit_scores=np.arange(10.0) * 0.5, trial_matrix=np.ones((10, 3))),
    dict(champion_unit_scores=[1e308, -1e308, 1e308, 2.0], baseline_unit_scores=[-1e308, 1e308, 0.0, 1.0]),
    dict(champion_unit_scores=[1e200, -1e200, 3e200, 2e200, 1.0], baseline_unit_scores=[0.0, 1e200, -1e200, 0.0, 0.5]),
    dict(champion_unit_scores=np.arange(10.0), baseline_unit_scores=np.arange(10.0) * 0.5, trial_matrix=np.ones((10, 3)),
         champion_trial=object()),
    dict(champion_unit_scores=np.arange(10.0), baseline_unit_scores=np.arange(10.0) * 0.5,
         trial_matrix=(["a", "b"], None, np.ones((10, 3))), champion_trial="a"),
    dict(champion_unit_scores=np.arange(10.0), baseline_unit_scores=np.arange(10.0) * 0.5, clusters=[None, 1, "a", 2.5, None] * 2),
]


@pytest.mark.parametrize("kwargs", THIN_INPUTS)
def test_certificate_profile_never_raises(kwargs):
    p = sp.certificate_profile(**kwargs)
    assert p["profile"] == "predictive" and isinstance(p["warnings"], list) and isinstance(p["ok"], bool)
    json.dumps(p, allow_nan=False)  # strict JSON: no NaN or infinity anywhere
    # every one of these inputs is handled by an explicit guard, not by the catch-all safety net
    assert not any("could not be completed" in w or "confidence set could not be computed" in w for w in p["warnings"]), p["warnings"]
    expected_keys = {"n_units", "mean_gain", "dm", "wins", "losses", "halves", "clusters", "mcs", "summary", "relative_skill"}
    assert expected_keys <= set(p)


def test_certificate_profile_thin_input_says_why():
    assert "missing or unreadable" in sp.certificate_profile(None, None)["warnings"][0]
    mismatch = sp.certificate_profile([1.0, 2.0], [0.5])
    assert not mismatch["ok"] and "not scored on the same units" in mismatch["warnings"][0]
    single = sp.certificate_profile([1.0], [0.5])
    assert not single["ok"] and single["mean_gain"] == 0.5 and any("Fewer than two" in w for w in single["warnings"])
    identical = sp.certificate_profile([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert identical["ok"] and identical["dm"]["valid"] is False and identical["gain_p_one_sided"] is None
    assert any("could not be computed" in w for w in identical["warnings"])
    dropped = sp.certificate_profile([np.nan, np.inf, 1.0, 2.0, 2.5], [0.0, 1.0, np.nan, 1.5, 1.0])
    assert dropped["n_units"] == 2 and any("3 unit(s)" in w for w in dropped["warnings"])
    bad_h = sp.certificate_profile([1.0, 2.0, 0.5, 3.0], [0.5, 1.0, 1.5, 2.0], h="x")
    assert bad_h["h"] == 1 and any("not a positive integer" in w for w in bad_h["warnings"])
    long_h = sp.certificate_profile([1.0, 2.0, 0.5, 3.0], [0.5, 1.0, 1.5, 2.0], h=50)
    assert long_h["dm"]["h"] == 3 and any("h=3 was used" in w for w in long_h["warnings"])
    labels = sp.certificate_profile([1.0, 2.0, 0.5, 3.0], [0.5, 1.0, 1.5, 2.0], clusters=["a", "b"])
    assert labels["clusters"] is None and any("cluster labels" in w for w in labels["warnings"])
    one = sp.certificate_profile([1.0, 2.0, 0.5, 3.0], [0.5, 1.0, 1.5, 2.0], clusters=["a"] * 4)
    assert one["clusters"]["n_clusters"] == 1 and any("one cluster" in w for w in one["warnings"])
    matrix = sp.certificate_profile([1.0, 2.0, 0.5, 3.0], [0.5, 1.0, 1.5, 2.0], trial_matrix=[1.0, 2.0])
    assert matrix["mcs"] is None and any("trial matrix" in w for w in matrix["warnings"])


def test_certificate_profile_survives_an_internal_failure(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(sp, "dm_test", broken)
    p = sp.certificate_profile([1.0, 2.0, 3.0, 2.5], [0.5, 1.0, 1.5, 2.0])
    assert p["mean_gain"] == pytest.approx(0.875) and any("RuntimeError: boom" in w for w in p["warnings"])
    json.dumps(p, allow_nan=False)


def test_public_api_is_complete_and_documented():
    for name in sp.__all__:
        fn = getattr(sp, name)
        assert callable(fn) and fn.__doc__ and len(fn.__doc__) > 60, name
    required = {"dm_test", "clark_west", "model_confidence_set", "squared_error", "absolute_error", "pinball_loss", "crps_gaussian",
                "crps_sample", "log_score_gaussian", "brier_score", "interval_score", "skill_score", "mase", "wape", "smape",
                "pit_values", "expected_calibration_error", "reliability_table", "interval_coverage", "split_conformal_radius",
                "conformal_coverage_check", "aci_step", "rolling_origin_splits", "blocked_kfold", "group_kfold", "duplicate_rows",
                "temporal_order_check", "feature_target_scan", "target_shuffle_test", "population_stability_index", "ks_shift",
                "certificate_profile"}
    assert required <= set(sp.__all__)
    assert "under-forecast" in sp.mape.__doc__.lower() and "mape" in sp.smape.__doc__.lower() and "mape" in sp.wape.__doc__.lower()
