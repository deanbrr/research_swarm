"""Known-answer tests for the statistical guards in ``stats_core`` (items S1-S11 of the review).

Reference values come from exact enumeration (sign flips), closed forms, scipy, or 40-digit
quadrature done once outside the kit (noted where used); never from the code under test.
The calibration checks at the end are small (fixed seeds, generous bands) and take a few seconds.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import copy  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from fractions import Fraction  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from swarmlab import gate  # noqa: E402
from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.contract import DEFAULTS  # noqa: E402

ALPHA = 0.5 * math.erfc(1.645 / math.sqrt(2.0))  # the gate's default level, about 0.04998


def _json_safe(result: dict) -> bool:
    """True when the dict serialises as strict JSON (no NaN, no infinity)."""
    try:
        json.dumps(result, allow_nan=False)
    except ValueError:
        return False
    return True


# ------------------------------------------------------------------ S4  Wilcoxon refuses NaN / inf


def test_s4_wilcoxon_refuses_non_finite_differences():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="NaN or inf"):
            sc.wilcoxon_signed_rank([1.0, bad, 2.0, -0.5])
    # unchanged behaviour on good input: exact enumeration of the 2^10 sign patterns
    w = sc.wilcoxon_signed_rank([1.2, -0.4, 0.9, 1.5, 0.3, -0.2, 0.8, 1.1, 0.6, 0.7])
    assert w["w_plus"] == 51.0 and w["p_one_sided"] == pytest.approx(7 / 1024, abs=1e-15)
    assert sc.wilcoxon_signed_rank([0.0, 0.0])["p_one_sided"] == 1.0
    assert sc.wilcoxon_signed_rank([])["n"] == 0


# ------------------------------------------------------------------------- S5  distribution tails


@pytest.mark.parametrize("z", [0.0, 1.0, 1.645, 5.0, 8.0, 8.2, 9.0, 20.0, 30.0, 37.0, -3.0, -9.0])
def test_s5_normal_tails_match_scipy(z):
    assert sc.norm_sf(z) == pytest.approx(float(stats.norm.sf(z)), rel=1e-12)
    assert sc.norm_cdf(z) == pytest.approx(float(stats.norm.cdf(z)), rel=1e-12)


def test_s5_normal_tail_known_values():
    # 40-digit references: Q(8) = 6.22096057427178e-16, Q(8.2) = 1.20193515427359e-16, Q(37) = 5.72557122252458e-300
    assert sc.norm_sf(8.0) == pytest.approx(6.22096057427178e-16, rel=1e-12)
    assert sc.norm_sf(8.2) == pytest.approx(1.20193515427359e-16, rel=1e-12)
    assert sc.norm_sf(37.0) == pytest.approx(5.72557122252458e-300, rel=1e-11)
    assert sc.norm_sf(float("inf")) == 0.0 and sc.norm_sf(float("-inf")) == 1.0
    assert sc.norm_sf(-8.0) == 1.0 - 6.22096057427178e-16 or sc.norm_sf(-8.0) == pytest.approx(1.0, abs=1e-15)


def test_s5_t_tail_is_accurate_for_every_df():
    # 40-digit references (regularised incomplete beta): the last two were 22% and 2% low when
    # df above 1e6 was sent to the normal
    refs = [(50.0, 5.0, 3.0238788133e-08), (1e6, 5.0, 9.49016724546e-30), (300.0, 15.0, 4.66644614579e-30),
            (8.0, 1e6, 6.2275317166e-16), (30.0, 1e6, 6.01004711683e-198), (30.0, 1e7, 5.00730684541e-198)]
    for t, df, ref in refs:
        assert sc.t_sf(t, df) == pytest.approx(ref, rel=1e-9), (t, df)
    assert sc.t_sf(30.0, 2e6) == pytest.approx(float(stats.t.sf(30.0, 2e6)), rel=1e-12)
    assert sc.t_sf(2.0, None) == sc.norm_sf(2.0) == sc.t_sf(2.0, float("inf")) == sc.t_sf(2.0, 0.0)
    assert sc.t_sf(float("inf"), 5.0) == 0.0


# ------------------------------------------------------------------ S6  sign-flip test, any scale


def _sign_flip_exact(d) -> Fraction:
    """Reference: exact rational count of sign assignments whose sum is at least the observed sum."""
    fr = [Fraction(float(v)) for v in d]
    den = math.lcm(*[f.denominator for f in fr])
    ints = [int(f * den) for f in fr]  # exact: every float is a ratio of integers
    total = sum(ints)
    count = sum(1 for signs in itertools.product((1, -1), repeat=len(ints)) if sum(s * v for s, v in zip(signs, ints)) >= total)
    return Fraction(count, 2 ** len(ints))


def test_s6_sign_flip_reported_cases():
    assert sc.sign_flip_test([8705.4, 2727.1, 2562.7, 2381.9])["p_one_sided"] == 1 / 16
    d = [1.2, -0.4, 0.9, 1.5, 0.3, -0.2, 0.8, 1.1, 0.6, 0.7]
    for scale in (1.0, 123456.789, 1e-9, 1e12, 3.3e-7, -1.0):
        got = sc.sign_flip_test([v * scale for v in d])["p_one_sided"]
        if scale > 0:
            assert got == 7 / 1024, scale  # 6 strict cases, the decimal tie 0.6 - 0.4 - 0.2 and none lost to rounding
        else:
            assert got > 0.99


def test_s6_sign_flip_exact_branch_matches_rational_enumeration_at_every_scale():
    rng = np.random.default_rng(606)
    for scale in (1e-9, 1e-3, 1.0, 123456.789, 1e12):
        for n in (1, 2, 5, 9, 12):
            for _ in range(4):
                d = rng.normal(0.3, 1.0, n) * scale
                assert Fraction(sc.sign_flip_test(d)["p_one_sided"]) == _sign_flip_exact(d), (scale, n)
    # integers: exact ties must be counted, and the observed assignment always counts
    for d in ([1, 1, 1, 1], [3, -1, -2], [1, 2, 3, -6], [5], [-5], [0, 0, 0], [2, 2, -2, -2, 1]):
        got = sc.sign_flip_test(d)["p_one_sided"]
        assert Fraction(got) == _sign_flip_exact(d), d
        assert got >= 1 / 2 ** len(d)


def test_s6_sign_flip_monte_carlo_branch_is_scale_invariant_and_never_zero():
    rng = np.random.default_rng(607)
    d = rng.normal(0.5, 1.0, 40)
    base = sc.sign_flip_test(d, B=4000, seed=3)
    for scale in (1e-9, 123456.789, 1e12):
        assert sc.sign_flip_test(d * scale, B=4000, seed=3)["p_one_sided"] == base["p_one_sided"]
    big = sc.sign_flip_test(np.full(40, 1e9), B=999, seed=1)
    assert big["p_one_sided"] == pytest.approx(1 / 1000)  # only the observed assignment
    assert sc.sign_flip_test(np.zeros(40), B=999)["p_one_sided"] == 1.0


# --------------------------------------------------------- S7  expected maximum of k normals


def test_s7_expected_max_closed_forms():
    assert sc.expected_max_normal(1) == 0.0
    assert sc.expected_max_normal(2) == pytest.approx(1 / math.sqrt(math.pi), abs=1e-10)
    assert sc.expected_max_normal(3) == pytest.approx(1.5 / math.sqrt(math.pi), abs=1e-10)
    e5 = (5 / (4 * math.sqrt(math.pi))) * (1 + (6 / math.pi) * math.asin(1 / 3))
    assert sc.expected_max_normal(5) == pytest.approx(e5, abs=1e-10)


def test_s7_expected_max_large_k_and_limit():
    # 40-digit quadrature of x k phi(x) Phi(x)^(k-1), done once with mpmath
    refs = {10: 1.53875273083517, 100: 2.50759363644168, 1000: 3.24143576913344, 2.5: 0.723184261165497,
            1e4: 3.85161581706667, 1e6: 4.86289748619646, 1e8: 5.70721847567309, 1e9: 6.08768458444596}
    for k, ref in refs.items():
        assert sc.expected_max_normal(k) == pytest.approx(ref, abs=1e-9), k
    assert sc.expected_max_normal(10**9) == pytest.approx(6.08768458444596, abs=1e-9)
    for bad in (1e9 + 1, 1e15, 1e20, float("inf"), float("nan"), "many"):
        with pytest.raises(ValueError):
            sc.expected_max_normal(bad)
    assert sc.expected_max_normal(0) == 0.0 and sc.expected_max_normal(0.5) == 0.0


# ----------------------------------------------------------------- S10  very few clusters


def test_s10_cluster_test_needs_eight_clusters():
    rng = np.random.default_rng(1010)
    n = 240
    d = rng.normal(0.3, 1.0, n)
    assert sc.MIN_CLUSTERS == 8
    for g in (2, 3, 7):
        labels = np.arange(n) % g
        m, se, df = sc.mean_se(d, "cluster", None, labels, min_clusters=sc.MIN_CLUSTERS)
        assert m == pytest.approx(d.mean()) and se == float("inf") and df == 0.0
        # the paired test (what the gate calls) refuses, and says why
        res = sc.paired_mean_test(d, np.zeros(n), method="cluster", clusters=labels)
        assert res["se"] == float("inf") and res["z"] == 0.0 and res["p_one_sided"] == 1.0 and res["df"] == 0.0
        assert f"{g} clusters" in res["note"] and "at least 8" in res["note"]
        assert not gate.passes(res, 1.645, 0.0)
        # mean_se on its own stays a plain estimator (stats_predictive's cluster profile reads it):
        # CR1 standard error and G - 1 degrees of freedom, by hand
        m2, se2, df2 = sc.mean_se(d, "cluster", None, labels)
        sums = np.array([(d[labels == k] - d.mean()).sum() for k in range(g)])
        assert df2 == g - 1 and se2 == pytest.approx(math.sqrt(g / (g - 1) * (sums @ sums)) / n, rel=1e-12)
    one = sc.paired_mean_test(d, np.zeros(n), method="cluster", clusters=["a"] * n)
    assert one["se"] == float("inf") and one["p_one_sided"] == 1.0 and "1 clusters" in one["note"]
    # eight clusters: the cluster-robust formula, checked by hand
    labels = np.arange(n) % 8
    m, se, df = sc.mean_se(d, "cluster", None, labels)
    sums = np.array([(d[labels == k] - d.mean()).sum() for k in range(8)])
    assert df == 7.0 and se == pytest.approx(math.sqrt(8 / 7 * (sums @ sums)) / n, rel=1e-12)
    res = sc.paired_mean_test(d, np.zeros(n), method="cluster", clusters=labels)
    assert res["p_one_sided"] == pytest.approx(float(stats.t.sf(m / se, 7)), rel=1e-12) and "note" not in res


# ------------------------------------------------------------------ S11  helpers fail clearly


def test_s11_power_calculators():
    assert sc.units_needed(0.25, 0.02, 1.645, 0.8) == 967
    z = 1.645 + stats.norm.ppf(0.8)
    assert sc.min_detectable_effect(0.25, 967) == pytest.approx(z * 0.25 / math.sqrt(967), rel=1e-9)
    assert sc.units_needed(1.0, 1e-100) == math.ceil((z * 1e100) ** 2)  # large but representable
    for args in ((1.0, 1e-200), (1.0, 5e-324), (1.0, 0.0), (1.0, -1.0), (1.0, float("nan")), (float("inf"), 1.0),
                 (-1.0, 1.0), (1.0, 1.0, 1.645, 1.0), (1.0, 1.0, 1.645, 0.0), (1.0, 1.0, 1.645, 0.01), ("x", 1.0)):
        with pytest.raises(ValueError):
            sc.units_needed(*args)
    for args in ((1.0, 0), (1.0, -5), (1.0, float("nan")), (float("nan"), 10), (1e308, 1), (1.0, 10**400), (1.0, 10, 1.645, 2.0)):
        with pytest.raises(ValueError):
            sc.min_detectable_effect(*args)


def test_s11_block_indices_wants_a_generator():
    with pytest.raises(ValueError, match="Generator"):
        sc.block_indices(10, 3, 12345)
    with pytest.raises(ValueError, match="Generator"):
        sc.block_indices(10, 3, None)
    with pytest.raises(ValueError):
        sc.block_indices(0, 3, np.random.default_rng(0))
    with pytest.raises(ValueError, match="kind"):
        sc.block_indices(10, 1, np.random.default_rng(0), kind="moving")
    for kind in ("circular", "stationary"):
        idx = sc.block_indices(10, 3, np.random.default_rng(0), kind)
        assert idx.shape == (10,) and idx.min() >= 0 and idx.max() < 10
    idx = sc.block_indices(12, 4, np.random.default_rng(1))
    assert all((idx[i + 1] - idx[i]) % 12 == 1 for i in range(11) if (i + 1) % 4)  # consecutive inside a block
    # the same generator state gives the same resample as before this guard was added
    assert sc.block_indices(7, 1, np.random.default_rng(5)).tolist() == np.random.default_rng(5).integers(0, 7, size=7).tolist()


def test_s11_long_run_variance_inputs():
    with pytest.raises(ValueError, match="at least 2"):
        sc.ewc_lrv([3.0])
    with pytest.raises(ValueError, match="at least 2"):
        sc.hac_lrv([3.0])
    lrv, nu = sc.ewc_lrv([1.0, -1.0])
    assert nu == 1 and lrv == pytest.approx(2.0)  # L_1 = sqrt(2/2) * (cos(pi/4) - cos(3pi/4)) = sqrt(2)
    assert sc.ewc_lrv(np.arange(6.0), 99)[1] == 5 and sc.ewc_lrv(np.arange(6.0), 0)[1] == 1
    with pytest.raises(ValueError, match="2-d"):
        sc.hac_cov([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        sc.hac_cov([[1.0, 2.0]])
    with pytest.raises(ValueError, match="NaN"):
        sc.hac_cov([[1.0, 2.0], [float("nan"), 1.0]])
    rng = np.random.default_rng(11)
    y = rng.normal(size=(200, 2))
    s = sc.hac_cov(y, 3)
    assert s.shape == (2, 2) and s[0, 0] == pytest.approx(sc.hac_lrv(y[:, 0], 3), rel=1e-12)
    assert sc.hac_cov(y[:, :1], 3)[0, 0] == pytest.approx(sc.hac_lrv(y[:, 0], 3), rel=1e-12)


# ----------------------------------------------------------- shared fixtures for S1 - S3, S8, S9


def _contract(agg="mean", se="ewc", **g):
    c = copy.deepcopy(DEFAULTS)
    c["objective"]["aggregate"] = agg
    c["gate"]["aggregate"] = agg
    c["gate"]["se"] = se
    c["gate"].update(g)
    return c


def _ser(x, clusters=None):
    x = [float(v) for v in x]
    d = {"unit_ids": [str(i) for i in range(len(x))], "unit_scores": x}
    if clusters is not None:
        d["unit_clusters"] = list(clusters)
    return d


def _gate(agg, se, ch, inc, **g):
    st = gate.paired_statistic(_contract(agg, se, **g), _ser(ch), _ser(inc))
    return st, gate.passes(st, 1.645, 0.0)


def _returns(n=250, seed=3):
    return np.random.default_rng(seed).normal(0.0005, 0.01, n)


def _ar1(rng, reps, n, phi):
    """reps stationary AR(1) paths of length n with unit variance (exact start, no burn-in)."""
    e = rng.normal(size=(reps, n))
    x = np.empty((reps, n))
    x[:, 0] = e[:, 0]
    s = math.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + s * e[:, t]
    return x


def _ledoit_wolf_reference(a, b):
    """The Sharpe-difference statistic exactly as printed in Ledoit & Wolf (2008): gradient of
    (mu_a / sqrt(g_a - mu_a^2) - mu_b / sqrt(g_b - mu_b^2)) applied to (a, b, a^2, b^2)."""
    mu_a, mu_b, g_a, g_b = a.mean(), b.mean(), (a * a).mean(), (b * b).mean()
    va, vb = g_a - mu_a**2, g_b - mu_b**2
    grad = np.array([g_a / va**1.5, -g_b / vb**1.5, -0.5 * mu_a / va**1.5, 0.5 * mu_b / vb**1.5])
    psi = np.column_stack([a - mu_a, b - mu_b, a * a - g_a, b * b - g_b]) @ grad
    return mu_a / math.sqrt(va) - mu_b / math.sqrt(vb), psi


# --------------------------------------------- S1  a difference that is rounding noise is no gain


@pytest.mark.parametrize("k", [1.5, 3.0, 0.7, 2.0, 0.1, 1.1, 10.0, 1e6, 1e-9])
def test_s1_scaled_copy_has_no_sharpe_gain_under_any_se(k):
    inc = _returns()
    for method in ("ewc", "iid", "hac"):
        res = sc.sharpe_diff_test(inc * k, inc, method=method, periods_per_year=252.0)
        assert res["delta"] == 0.0 and res["z"] == 0.0 and res["p_one_sided"] == 1.0 and res["se"] == 0.0
        assert "rounding" in res["note"] and _json_safe(res)
        assert not gate.passes(res, 1.645, 0.0)
    boot = sc.bootstrap_paired(inc * k, inc, lambda x: sc.sharpe(x, 252.0), B=300)
    assert boot["delta"] == 0.0 and boot["z"] == 0.0 and boot["p_one_sided"] == 1.0 and "rounding" in boot["note"]
    for se in ("ewc", "iid", "hac", "bootstrap"):
        st, ok = _gate("sharpe", se, inc * k, inc, bootstrap_B=300)
        assert not ok and st["delta"] == 0.0, (k, se)


def test_s1_identical_series_never_pass():
    inc = _returns()
    for agg in ("mean", "sharpe", "sum", "median", "neg_rmse"):
        x = -np.abs(inc) if agg == "neg_rmse" else inc
        for se in ("ewc", "iid", "hac", "bootstrap"):
            st, ok = _gate(agg, se, x, x, bootstrap_B=200)
            assert not ok and st["delta"] == 0.0 and st["p_one_sided"] == 1.0, (agg, se)


def test_s1_mean_test_noise_floor_is_relative_to_the_scores():
    inc = _returns()
    for scale in (1.0, 1e9, 1e-9):
        b = inc * scale
        for c in (b * (1.0 + 4e-16), b + 1e-13 * np.abs(b).mean() * np.sign(inc), b.copy()):
            for method in ("ewc", "iid", "hac"):
                res = sc.paired_mean_test(c, b, method=method)
                assert res["delta"] == 0.0 and res["z"] == 0.0 and res["p_one_sided"] == 1.0 and "rounding" in res["note"]
            boot = sc.bootstrap_paired(c, b, lambda x: float(x.mean()), B=200)
            assert boot["delta"] == 0.0 and boot["p_one_sided"] == 1.0
        # a difference of one part in a million of the scores is far above the floor and is tested as usual
        rng = np.random.default_rng(12)
        d = rng.normal(0.3e-6, 1e-6, inc.size) * scale * 0.01
        res = sc.paired_mean_test(b + d, b, method="iid")
        dd = (b + d) - b
        assert "note" not in res and res["z"] == pytest.approx(dd.mean() / (dd.std(ddof=1) / math.sqrt(dd.size)), rel=1e-9)
        assert res["p_one_sided"] == pytest.approx(float(stats.t.sf(res["z"], dd.size - 1)), rel=1e-9)


def test_s1_real_sharpe_differences_match_the_published_formula():
    rng = np.random.default_rng(77)
    b = rng.normal(0.0004, 0.01, 400)
    a = 0.6 * b + rng.normal(0.0012, 0.008, 400)
    delta, psi = _ledoit_wolf_reference(a, b)
    n = a.size
    iid = sc.sharpe_diff_test(a, b, method="iid")
    assert "note" not in iid and iid["delta"] == pytest.approx(delta, rel=1e-9)
    assert iid["se"] == pytest.approx(math.sqrt(psi @ psi) / n, rel=1e-7) and iid["df"] == n - 1
    assert iid["p_one_sided"] == pytest.approx(float(stats.t.sf(delta / iid["se"], n - 1)), rel=1e-6)
    hac = sc.sharpe_diff_test(a, b, method="hac", lags=4)
    assert hac["se"] == pytest.approx(math.sqrt(sc.hac_lrv(psi, 4) / n), rel=1e-7) and hac["df"] is None
    ewc = sc.sharpe_diff_test(a, b, method="ewc", lags=9)  # explicit nu: the plain estimator
    assert ewc["se"] == pytest.approx(math.sqrt(sc.ewc_lrv(psi, 9)[0] / n), rel=1e-7) and ewc["df"] == 9.0
    ann = sc.sharpe_diff_test(a, b, method="iid", periods_per_year=252.0)
    assert ann["delta"] == pytest.approx(delta * math.sqrt(252.0), rel=1e-9) and ann["z"] == pytest.approx(iid["z"], rel=1e-12)
    # antisymmetry, and a sign flip is a real difference (not a "scaled copy")
    assert sc.sharpe_diff_test(b, a, method="iid")["delta"] == pytest.approx(-delta, rel=1e-9)
    flip = sc.sharpe_diff_test(-b, b, method="iid")
    assert "note" not in flip and flip["delta"] == pytest.approx(-2.0 * b.mean() / b.std(), rel=1e-9)
    # a large mean against a small sd: the centred form keeps full accuracy where g - mu^2 cancels
    big_b = 1000.0 + rng.normal(0.0, 0.01, 400)
    big_a = 1000.0 + 0.5 * (big_b - 1000.0) + rng.normal(0.001, 0.01, 400)
    res = sc.sharpe_diff_test(big_a, big_b, method="iid")
    assert res["challenger"] == pytest.approx(big_a.mean() / big_a.std(), rel=1e-12)
    assert res["incumbent"] == pytest.approx(big_b.mean() / big_b.std(), rel=1e-12) and math.isfinite(res["z"])


def test_s1_scaled_copy_of_a_series_with_a_large_mean_against_its_sd():
    # The rounding of x reaches (x - mean) / sd multiplied by rms / sd.  With a mean 1e6 to 1e9 times the sd
    # that is 1e-10 to 1e-7 of the influence series: above NOISE_REL, so the floor has to follow rms / sd.
    # (Before it did, such a copy was tested as if its rounding were data: a non-zero delta, and a pass
    # about once in a hundred.)
    rng = np.random.default_rng(1001)
    for ratio in (1e3, 1e5, 1e6, 1e7, 1e9):
        for _ in range(25):
            x = 1.0 + rng.normal(0.0, 1.0 / ratio, 120)
            k = math.exp(rng.uniform(-5.0, 5.0))
            for method in ("ewc", "iid", "hac"):
                res = sc.sharpe_diff_test(x * k, x, method=method)
                assert res["delta"] == 0.0 and res["p_one_sided"] == 1.0 and "rounding" in res["note"], (ratio, k, method)
    # the wider floor does not swallow a real difference: two unrelated series with the same huge ratio
    a = 1.0 + rng.normal(0.0, 1e-7, 400)
    b = 1.0 + rng.normal(0.0, 1e-7, 400)
    res = sc.sharpe_diff_test(a, b, method="iid")
    assert "note" not in res and res["delta"] == pytest.approx(a.mean() / a.std() - b.mean() / b.std(), rel=1e-6)
    assert math.isfinite(res["z"]) and 0.0 < res["p_one_sided"] < 1.0
    # and it is NOISE_REL itself for ordinary returns (rms / sd near 1)
    assert sc.SHARPE_ROUNDING * 7000 < sc.NOISE_REL < sc.SHARPE_ROUNDING * 7100


# ------------------------------------------------------------ S2  a constant series has no Sharpe


def test_s2_sharpe_of_degenerate_series():
    for v in (0.1, 0.001, 0.3, 1 / 3, -0.2, 1e9, 1e-12):
        for n in (2, 7, 60, 250, 251, 1000):
            assert math.isnan(sc.sharpe(np.full(n, v))), (v, n)
            assert math.isnan(sc.aggregate(np.full(n, v), "sharpe", 252.0))
            assert sc.score_se(np.full(n, v), "sharpe") is None
    assert math.isnan(sc.sharpe([0.1])) and math.isnan(sc.sharpe(1.0 + 1e-13 * np.arange(50)))  # sd / rms about 1.4e-12
    for n in (1, 2, 250):
        assert sc.sharpe(np.zeros(n)) == 0.0 and sc.aggregate(np.zeros(n), "sharpe") == 0.0
    x = _returns()
    assert sc.sharpe(x, 252.0) == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252.0), rel=1e-12)
    for scale in (1e-9, 1e9):
        assert sc.sharpe(x * scale) == pytest.approx(sc.sharpe(x), rel=1e-9)  # the tolerance is relative
    steady = 1.0 + 1e-6 * np.random.default_rng(1).normal(size=500)  # Sharpe about 1e6: large, real, finite
    assert sc.sharpe(steady) == pytest.approx(steady.mean() / steady.std(ddof=1), rel=1e-9)
    assert sc.NOISE_REL == 1e-10


@pytest.mark.parametrize("const", [0.1, 0.001, 0.0, -0.05])
def test_s2_sharpe_test_refuses_a_constant_series(const):
    inc = _returns()
    flat = np.full(inc.size, const)
    for method in ("ewc", "iid", "hac"):
        for ch, base, who in ((flat, inc, "challenger"), (inc, flat, "incumbent")):
            res = sc.sharpe_diff_test(ch, base, method=method)
            assert res["se"] == float("inf") and res["z"] == 0.0 and res["p_one_sided"] == 1.0 and res["delta"] == 0.0
            assert who in res["note"] and "constant" in res["note"]
            assert not gate.passes(res, 1.645, 0.0)
    for se in ("ewc", "iid", "hac", "bootstrap"):
        assert not _gate("sharpe", se, flat, inc, bootstrap_B=200)[1], (const, se)
    if const != 0.0:
        boot = sc.bootstrap_paired(flat, inc, lambda x: sc.sharpe(x), B=100)
        assert boot["se"] == float("inf") and boot["p_one_sided"] == 1.0 and "not finite" in boot["note"]
    few = sc.sharpe_diff_test(inc[:7], inc[:7] * 0.5 + 0.001, method="iid")
    assert few["se"] == float("inf") and few["p_one_sided"] == 1.0 and "fewer than 8" in few["note"]


# ----------------------------------------- S3  the same gain on every unit: a pass, in finite numbers


@pytest.mark.parametrize("method", ["ewc", "iid", "hac"])
def test_s3_constant_difference_is_a_finite_pass(method):
    inc = _returns()
    up = sc.paired_mean_test(inc + 0.001, inc, method=method)
    assert _json_safe(up) and up["delta"] == pytest.approx(0.001, rel=1e-9) and "same amount" in up["note"]
    assert 1e6 < up["z"] < 1e13 and up["p_one_sided"] < 1e-12 and gate.passes(up, 1.645, 0.0)
    floor = sc.NOISE_REL * math.sqrt(((inc + 0.001) ** 2).mean()) / math.sqrt(inc.size)
    assert up["se"] == pytest.approx(floor, rel=1e-9)  # the stated rule: 1e-10 * rms of the scores / sqrt(n)
    down = sc.paired_mean_test(inc - 0.001, inc, method=method)
    assert _json_safe(down) and down["z"] < -1e6 and down["p_one_sided"] == 1.0 and not gate.passes(down, 1.645, 0.0)
    both = sc.paired_mean_test(np.full(40, 0.3), np.full(40, 0.2), method=method)
    assert _json_safe(both) and both["delta"] == pytest.approx(0.1) and gate.passes(both, 1.645, 0.0)


def test_s3_constant_difference_through_the_gate_and_the_bootstrap():
    inc = _returns()
    for se in ("ewc", "iid", "hac", "bootstrap"):
        st, ok = _gate("mean", se, inc + 0.001, inc, bootstrap_B=300)
        assert ok and _json_safe(st) and st["delta"] == pytest.approx(0.001, rel=1e-9), se
        st, ok = _gate("mean", se, inc - 0.001, inc, bootstrap_B=300)
        assert not ok and _json_safe(st), se
    boot = sc.bootstrap_paired(inc + 0.001, inc, lambda x: float(np.median(x)), B=300)
    assert _json_safe(boot) and boot["p_one_sided"] == pytest.approx(1 / 301) and "same difference" in boot["note"]
    labels = np.arange(inc.size) % 10
    cl = sc.paired_mean_test(inc + 0.001, inc, method="cluster", clusters=labels)
    assert _json_safe(cl) and gate.passes(cl, 1.645, 0.0)


# ----------------------------------------------------- S8  EWC terms adapt to persistence


def test_s8_persistence_estimate_known_answers():
    x = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 7.0, 6.0, 8.0, 9.0, 12.0])
    c = x - x.mean()
    r1 = float(c[1:] @ c[:-1]) / float(c @ c)
    rho, upper = sc.persistence(x)
    assert rho == pytest.approx((10 * r1 + 1) / 7, rel=1e-12)  # Kendall: E[r1] = rho - (1 + 3 rho)/n
    assert upper == pytest.approx(min(0.995, rho + math.sqrt((1 - rho * rho) / 10)), rel=1e-12)
    assert sc.persistence(np.arange(7.0)) == (0.0, 0.0)          # fewer than 8 points
    assert sc.persistence(np.full(50, 3.0)) == (0.0, 0.0)        # constant
    assert sc.persistence(np.arange(200.0))[0] == 0.99           # a trend: capped
    alt = sc.persistence(np.tile([1.0, -1.0], 100))
    assert alt[0] < -0.9 and alt[1] < 0.0
    # the small-sample correction removes the bias: mean over 4000 AR(1) paths of length 60
    paths = _ar1(np.random.default_rng(8), 4000, 60, 0.8)
    est = np.array([sc.persistence(p)[0] for p in paths[:1500]])
    assert abs(est.mean() - 0.8) < 0.02


def _exact_ewc_ratios(n, nu_max, rho):
    """E[EWC long-run variance with 1..nu_max terms] / true long-run variance for an AR(1), computed
    from its covariance matrix (no formula shared with the code under test)."""
    t = np.arange(1, n + 1) - 0.5
    j = np.arange(1, nu_max + 1)
    basis = math.sqrt(2.0 / n) * np.cos(math.pi * np.outer(j, t) / n)
    basis = basis - basis.mean(axis=1, keepdims=True)  # the estimator removes the sample mean
    cov = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / (1.0 - rho * rho)
    terms = np.einsum("ij,jk,ik->i", basis, cov, basis) * (1.0 - rho) ** 2
    return np.cumsum(terms) / j


def test_s8_ar1_ratio_is_the_exact_expectation():
    for n, nu, rho in ((8, 2, 0.5), (8, 2, 0.95), (12, 2, 0.8), (60, 6, 0.8), (60, 6, 0.9), (250, 15, 0.8), (250, 7, 0.95),
                       (30, 3, 0.2), (1000, 39, 0.9), (60, 2, 0.995)):
        assert sc.ewc_ar1_ratios(n, nu, rho) == pytest.approx(_exact_ewc_ratios(n, nu, rho), abs=1e-10), (n, nu, rho)
    # what the rule of thumb loses at rho = 0.8 (the numbers quoted in the docstring of ewc_terms)
    assert sc.ewc_ar1_ratios(250, 15, 0.8)[-1] == pytest.approx(0.79, abs=0.005)
    assert sc.ewc_ar1_ratios(60, 6, 0.8)[-1] == pytest.approx(0.56, abs=0.005)
    # the AR(1) spectrum, the usual shortcut, is too optimistic on short persistent slices ...
    spectrum = float(np.mean((1 - 0.9) ** 2 / (1 - 1.8 * np.cos(math.pi * np.arange(1, 3) / 60) + 0.81)))
    assert spectrum == pytest.approx(0.65, abs=0.005) and sc.ewc_ar1_ratios(60, 2, 0.9)[-1] == pytest.approx(0.51, abs=0.005)
    # ... and agrees with the exact value, and with the first-order form, when nu / n and 1 / n are small
    for n, nu, rho in ((4000, 20, 0.8), (4000, 40, 0.5), (20000, 100, 0.8)):
        j = np.arange(1, nu + 1)
        spectrum = float(np.mean((1 - rho) ** 2 / (1 - 2 * rho * np.cos(math.pi * j / n) + rho * rho)))
        first = 1 - rho / (1 - rho) ** 2 * math.pi**2 * (nu + 1) * (2 * nu + 1) / (6 * n * n)
        exact = sc.ewc_ar1_ratios(n, nu, rho)[-1]
        assert exact == pytest.approx(spectrum, abs=0.004) and spectrum == pytest.approx(first, abs=0.002)
        assert exact <= spectrum
    assert np.all(sc.ewc_ar1_ratios(100, 9, 0.0) == 1.0) and np.all(sc.ewc_ar1_ratios(100, 9, -0.5) == 1.0)
    for bad in ((1, 1, 0.5), (10, 0, 0.5), (10, 10, 0.5)):
        with pytest.raises(ValueError):
            sc.ewc_ar1_ratios(*bad)


def test_s8_ewc_terms_rule():
    rng = np.random.default_rng(88)
    white = rng.normal(size=250)
    plan = sc.ewc_terms(white)
    assert plan["nu"] == plan["nu_rule"] == sc.ewc_dof(250) == 15 and plan["ratio"] > 0.99
    for phi, n in ((0.8, 250), (0.9, 250), (0.9, 1000), (0.8, 60), (0.95, 60)):
        x = _ar1(rng, 1, n, phi)[0]
        plan = sc.ewc_terms(x)
        assert plan["rho_upper"] == sc.persistence(x)[1] and plan["nu_rule"] == sc.ewc_dof(n)
        ratios = _exact_ewc_ratios(n, plan["nu_rule"], plan["rho_upper"])
        ok = [nu for nu in range(1, plan["nu_rule"] + 1) if ratios[nu - 1] >= 1 - sc.EWC_SHORTFALL]
        assert plan["nu"] == max(max(ok, default=0), sc.EWC_MIN_TERMS) and plan["nu"] < plan["nu_rule"]
        assert plan["ratio"] == pytest.approx(ratios[plan["nu"] - 1], rel=1e-9)
        # mean_se uses the plan: EWC variance with nu terms, divided by the ratio; t(nu)
        m, se, df = sc.mean_se(x, "ewc")
        assert df == plan["nu"] and se == pytest.approx(math.sqrt(sc.ewc_lrv(x, plan["nu"])[0] / plan["ratio"] / n), rel=1e-12)
        res = sc.paired_mean_test(x + 1.0, np.ones(n), method="ewc")
        assert "persistence" in res["note"] and res["df"] == plan["nu"]
        # an explicit ewc_dof overrides: the plain estimator, no correction, no note
        m5, se5, df5 = sc.mean_se(x, "ewc", lags=5)
        assert df5 == 5.0 and se5 == pytest.approx(math.sqrt(sc.ewc_lrv(x, 5)[0] / n), rel=1e-12)
        assert "note" not in sc.paired_mean_test(x + 1.0, np.ones(n), method="ewc", lags=5)
    neg = sc.ewc_terms(np.tile([1.0, -1.0], 100) + rng.normal(0, 0.1, 200))
    assert neg["nu"] == neg["nu_rule"] and neg["ratio"] == 1.0  # no adjustment for negative autocorrelation


def test_s8_white_noise_results_barely_move():
    rng = np.random.default_rng(5)
    for n in (60, 250, 1000):
        d = rng.normal(0.1, 1.0, n)
        m, se, df = sc.mean_se(d, "ewc")
        plain = math.sqrt(sc.ewc_lrv(d)[0] / n)
        assert df == sc.ewc_dof(n) and plain <= se <= plain * (1.0 + 3.0 / n)  # at most 5% at n = 60, 0.3% at 1000


def _rates(phi, n, reps, seed, gain=0.0):
    """(share released with the rule-of-thumb nu, share released with the adaptive rule)."""
    x = _ar1(np.random.default_rng(seed), reps, n, phi) + gain
    zero = np.zeros(n)
    old = new = 0
    for row in x:
        old += sc.paired_mean_test(row + 1.0, zero + 1.0, method="ewc", lags=sc.ewc_dof(n))["p_one_sided"] <= ALPHA
        new += sc.paired_mean_test(row + 1.0, zero + 1.0, method="ewc")["p_one_sided"] <= ALPHA
    return old / reps, new / reps


def test_s8_calibration_under_persistence():
    # measured with 10,000 replications a cell: phi 0.8 n 250: 0.066 -> 0.046; phi 0.9 n 60: 0.159 -> 0.044;
    # power at phi 0, n 250, gain 0.2 sd: 0.914 -> 0.913.  Here 1,200 replications and wide bands.
    old, new = _rates(0.8, 250, 1200, 801)
    assert old > new and new < 0.075
    old, new = _rates(0.9, 60, 1200, 802)
    assert old > 0.11 and new < 0.08
    old, new = _rates(0.0, 250, 1200, 803)
    assert abs(old - new) < 0.01 and new < 0.075
    old, new = _rates(0.0, 250, 1200, 804, gain=0.2)   # power: about 0.91 before and after
    assert new > old - 0.02 and new > 0.85


# ------------------------------------------------- S9  block bootstrap: blocks follow persistence


def test_s9_bartlett_ratio_and_block_rule():
    for b, rho in ((1, 0.5), (4, 0.5), (10, 0.8), (30, 0.9), (7, 0.2)):
        k = np.arange(-(b - 1), b)
        direct = float(np.sum((1 - np.abs(k) / b) * rho ** np.abs(k))) / ((1 + rho) / (1 - rho))
        assert sc.bartlett_ratio(b, rho) == pytest.approx(direct, rel=1e-12)
    assert sc.bartlett_ratio(5, 0.0) == 1.0 and sc.bartlett_ratio(5, -0.4) == 1.0
    for rho in (0.05, 0.3, 0.5, 0.8, 0.9, 0.97):
        b = sc.block_for_persistence(rho)
        assert sc.bartlett_ratio(b, rho) >= 0.8 and (b == 1 or sc.bartlett_ratio(b - 1, rho) < 0.8)
        assert b <= math.ceil(2 * rho / ((1 - rho * rho) * 0.2))  # the closed-form bound
    assert sc.block_for_persistence(0.0) == 1 and sc.block_for_persistence(-0.5) == 1
    assert [sc.block_for_persistence(r) for r in (0.5, 0.8, 0.9)] == [7, 23, 48]
    with pytest.raises(ValueError):
        sc.block_for_persistence(0.5, 1.5)


def test_s9_auto_block():
    assert [sc.auto_block(n) for n in (8, 60, 250, 1000)] == [2, 4, 7, 10]   # unchanged without a series
    assert sc.auto_block(250, min_block=12) == 12
    rng = np.random.default_rng(99)
    white = rng.normal(size=1000)
    assert sc.auto_block(1000, series=white) == max(10, sc.block_for_persistence(sc.persistence(white)[1]))
    strong = _ar1(rng, 1, 1000, 0.8)[0]
    need = sc.block_for_persistence(sc.persistence(strong)[1])
    assert 15 <= need <= 60 and sc.auto_block(1000, series=strong) == need
    short = _ar1(rng, 1, 60, 0.9)[0]
    assert sc.auto_block(60, series=short) == 15  # capped at n // 4
    with pytest.raises(ValueError):
        sc.auto_block(10, series=white)


def test_s9_bootstrap_with_an_explicit_block_is_the_documented_recipe():
    rng = np.random.default_rng(9)
    n, blk, B = 120, 6, 400
    b = rng.normal(0.0, 1.0, n)
    a = b + rng.normal(0.25, 1.0, n)
    res = sc.bootstrap_paired(a, b, lambda x: float(x.mean()), B=B, block=blk, seed=4)
    gen = np.random.default_rng(4)
    draws = np.empty(B)
    for i in range(B):
        idx = sc.block_indices(n, blk, gen)
        draws[i] = a[idx].mean() - b[idx].mean()
    obs = a.mean() - b.mean()
    se = draws.std(ddof=1) / math.sqrt(1 - blk / n)          # centring loss of a block bootstrap
    df = 1.5 * n / blk                                        # degrees of freedom of the block variance
    p = max((np.sum(draws - draws.mean() >= obs) + 1) / (B + 1), float(stats.t.sf(obs / se, df)))
    assert res["delta"] == pytest.approx(obs) and res["se"] == pytest.approx(se, rel=1e-12) and res["df"] == df
    assert res["p_one_sided"] == pytest.approx(p, rel=1e-12) and res["block"] == blk and "note" not in res
    assert res["ci95"] == pytest.approx(list(np.quantile(draws, [0.025, 0.975])))
    # independent draws (block 1): the corrected bootstrap se is the textbook s / sqrt(n), t(n - 1)
    iid = sc.bootstrap_paired(a, b, lambda x: float(x.mean()), B=4000, block=1, seed=5)
    assert iid["df"] == n - 1 and iid["se"] == pytest.approx((a - b).std(ddof=1) / math.sqrt(n), rel=0.05)
    with pytest.raises(ValueError):
        sc.bootstrap_paired(a, b, lambda x: float(x.mean()), B=1)
    with pytest.raises(ValueError):
        sc.bootstrap_paired(a, b, lambda x: float(x.mean()), B=50, kind="moving")
    whole = sc.bootstrap_paired(a, b, lambda x: float(x.mean()), B=50, block=n)
    assert whole["se"] == float("inf") and whole["p_one_sided"] == 1.0 and "No test was run" in whole["note"]


def test_s9_block_variance_facts_known_answers():
    centring, ratio, df = sc._block_variance_facts(120, 6, 0.5, "circular")
    assert centring == 1 - 6 / 120 and ratio == sc.bartlett_ratio(6, 0.5) and df == 1.5 * 120 / 6
    # stationary bootstrap: weights (1 - 1/b)^k, so the AR(1) ratio is a geometric sum; n / b degrees of freedom
    centring, ratio, df = sc._block_variance_facts(120, 6, 0.5, "stationary")
    k = np.arange(1, 2000)
    direct = (1 + 2 * np.sum((5 / 6 * 0.5) ** k)) / ((1 + 0.5) / (1 - 0.5))
    assert centring == pytest.approx(1 - 11 / 120) and ratio == pytest.approx(direct, rel=1e-12) and df == 20.0
    # independent draws: the bootstrap variance of a mean is (n - 1)/n of s^2/n; an AR(1) keeps (1 - rho)/(1 + rho) of its variance
    centring, ratio, df = sc._block_variance_facts(50, 1, 0.5, "circular")
    assert centring == 1 - 1 / 50 and ratio == pytest.approx(1 / 3) and df == 49.0
    # the centring loss, measured: blocks of 10 on 40 independent points lose a quarter of the variance of the mean
    rng = np.random.default_rng(3)
    shares = []
    for _ in range(300):
        x = rng.normal(size=40)
        ext = np.concatenate([x, x])
        block_means = np.array([ext[s : s + 10].mean() for s in range(40)])
        shares.append(block_means.var() / 4 / (x.var(ddof=1) / 40))  # exact bootstrap variance of the mean / (s^2 / n)
    assert np.mean(shares) == pytest.approx(1 - 10 / 40, abs=0.05)


def test_s9_short_persistent_slice_is_refused_not_guessed():
    rng = np.random.default_rng(909)
    refused = 0
    for _ in range(40):
        d = _ar1(rng, 1, 60, 0.95)[0]
        res = sc.bootstrap_paired(d + 5.0, np.zeros(60), lambda x: float(x.mean()), B=100)
        if not math.isfinite(res["se"]):
            refused += 1
            assert res["p_one_sided"] == 1.0 and res["z"] == 0.0 and "too short for its persistence" in res["note"]
            assert res["delta"] == pytest.approx(d.mean() + 5.0, rel=1e-12)  # the observed difference is still reported
            assert not gate.passes(res, 1.645, 0.0)
        else:  # the block is the largest that fits and the note says what was assumed
            assert res["block"] == 15 and "persistence" in res["note"]
    assert refused >= 25
    # a long slice with the same persistence is tested, with long blocks
    d = _ar1(rng, 1, 4000, 0.9)[0]
    res = sc.bootstrap_paired(d + 1.0, np.zeros(4000), lambda x: float(x.mean()), B=200)
    assert math.isfinite(res["se"]) and 40 <= res["block"] <= 80 and res["p_one_sided"] < 0.01


def test_s9_calibration_under_persistence():
    # measured with 4,000 replications a cell (B = 399): phi 0.5, n 250: 0.07 -> 0.05 for the mean
    rng = np.random.default_rng(910)
    reps, n = 300, 120
    x = _ar1(rng, reps, n, 0.5)
    zero = np.zeros(n)
    rel = sum(sc.bootstrap_paired(row + 1.0, zero + 1.0, lambda v: float(v.mean()), B=199, seed=i)["p_one_sided"] <= ALPHA
              for i, row in enumerate(x))
    assert rel / reps < 0.09
    hit = sum(sc.bootstrap_paired(row + 1.6, zero + 1.0, lambda v: float(v.mean()), B=199, seed=i)["p_one_sided"] <= ALPHA
              for i, row in enumerate(x[:100]))
    assert hit / 100 > 0.8  # a gain of 0.6 sd, about 3.8 standard errors at this persistence
