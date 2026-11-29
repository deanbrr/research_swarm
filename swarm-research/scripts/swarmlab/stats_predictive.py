"""Statistics that verify forecasting and prediction results.

The exploring half of a swarm produces forecasts and claims about them.  This module is the
rigid half for the predictive domain: it says whether one forecast series is really better than
another, whether a predictive distribution or interval is calibrated, whether a resampling
scheme respects time, and whether a pipeline could have seen its own answers.

Which test for which claim
--------------------------
* two given forecast series                  -> ``dm_test`` (HLN-corrected), read with its ``ewc`` companion
* a model against a model that nests it      -> ``clark_west`` (a raw DM test is undersized there)
* many candidates on the same units          -> ``model_confidence_set``
* "my interval covers 90%"                   -> ``interval_coverage`` / ``conformal_coverage_check``
* "my predictive distribution is calibrated" -> ``pit_values``, ``reliability_table``
* "nothing leaked"                           -> the mechanical checks at the end of the module

Conventions
-----------
* Scoring rules return per-observation LOSSES (lower is better) as numpy arrays, so two models'
  losses can be fed straight into a paired test.  The kit's unit scores are "higher is better":
  a unit score is the negative of a loss.
* A loss differential is always ``d_t = loss_a,t - loss_b,t``; negative ``d`` favours model A.
* Units are in time order wherever autocorrelation matters (``h > 1``, EWC, Christoffersen).
* Malformed input (empty, NaN, mismatched lengths, impossible arguments) raises ``ValueError``.
  Well-formed but statistically degenerate input (too few units, no variation, a non-positive
  long-run variance) returns ``valid: False`` with a ``reason``; it never returns a huge statistic.
  ``certificate_profile`` is the one exception: it never raises.
* Every random draw takes an explicit seed.

Sources are cited per function.  Where a threshold is a rule of thumb rather than a theorem the
docstring says so.
"""

from __future__ import annotations

import functools
import math
from fractions import Fraction
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy import stats as sps
from scipy.fft import dct
from scipy.special import betaln, chdtrc, gammaln, ndtr, stdtr, stdtrit, xlogy

from . import stats_core as sc

__all__ = [
    "ewc_nu", "ewc_t_test", "dm_test", "clark_west", "model_confidence_set",
    "squared_error", "absolute_error", "pinball_loss", "crps_gaussian", "crps_sample", "log_score_gaussian",
    "brier_score", "interval_score", "skill_score", "scaled_absolute_error", "mase", "wape", "smape", "mape",
    "pit_values", "expected_calibration_error", "reliability_table", "brier_decomposition", "interval_coverage",
    "split_conformal_radius", "conformal_coverage_check", "aci_step",
    "rolling_origin_splits", "blocked_kfold", "group_kfold",
    "duplicate_rows", "temporal_order_check", "feature_target_scan", "target_shuffle_test",
    "population_stability_index", "ks_shift",
    "certificate_profile",
]

_ALTERNATIVES = ("less", "greater", "two-sided")
_FRAGILE_LRV_RATIO = 0.05  # rule of thumb, not a theorem: see dm_test


# ------------------------------------------------------------------------ helpers


def _alternative(name: str) -> str:
    alt = str(name).lower().replace("_", "-").replace(".", "-")
    if alt not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}, got {name!r}")
    return alt


def _positive_int(value: Any, name: str, minimum: int = 1) -> int:
    try:
        ok = not isinstance(value, bool) and int(value) == value and int(value) >= minimum
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _horizon(h: Any) -> int:
    return _positive_int(h, "h (the forecast horizon)")


def _p_value(stat: float, df: float | None, alternative: str) -> float:
    """p-value of a statistic referred to Student t with ``df`` degrees of freedom, or to N(0,1) when ``df`` is None.

    Both distributions are symmetric, so upper tails are computed as the CDF at the negated statistic,
    which keeps small p-values accurate.
    """
    def cdf(v: float) -> float:
        return float(ndtr(v)) if df is None else float(stdtr(df, v))

    if alternative == "less":
        return cdf(stat)
    if alternative == "greater":
        return cdf(-stat)
    return min(1.0, 2.0 * cdf(-abs(stat)))


def _autocovariances(x: np.ndarray, max_lag: int) -> list[float]:
    """gamma_k = (1/n) sum_{t=k+1..n} (x_t - xbar)(x_{t-k} - xbar) for k = 0..max_lag (divisor n, full-sample mean)."""
    n = x.size
    c = x - x.mean()
    return [float(c[k:] @ c[: n - k]) / n for k in range(max_lag + 1)]


def _no_variation(x: np.ndarray, gamma0: float) -> bool:
    """True when a series is constant up to floating-point noise (relative standard deviation below 1e-12)."""
    with np.errstate(over="ignore"):
        scale = float(np.mean(x * x))
    return gamma0 <= 1e-24 * max(scale, np.finfo(float).tiny)


def _exact_fraction(x: Any) -> Fraction:
    """The decimal a caller typed (0.1 -> 1/10), so that order-statistic indices are computed without float error."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return Fraction(int(x))
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError("a finite number is required")
    return Fraction(repr(xf))


def _bcast(*arrays: Any) -> list[np.ndarray]:
    return [np.atleast_1d(a) for a in np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in arrays])]


def _ratio(num: Any, den: Any) -> np.ndarray:
    """num / den where a zero denominator gives 0 (num == 0) or +-inf (num != 0), never NaN."""
    num, den = np.broadcast_arrays(np.asarray(num, dtype=float), np.asarray(den, dtype=float))
    out = np.zeros(num.shape)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    bad = ~ok
    out[bad] = np.where(num[bad] > 0, np.inf, np.where(num[bad] < 0, -np.inf, 0.0))
    return out


def _random_subsets(rows: int, n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """A rows x n boolean matrix with exactly ``size`` True per row, each subset equally likely (0 < size < n).

    Every position gets an independent uniform key and the ``size`` smallest keys of a row are selected.
    """
    keys = rng.random((rows, n))
    return keys <= np.partition(keys, size - 1, axis=1)[:, size - 1 : size]


def _jsonable(obj: Any) -> Any:
    """Plain Python containers with numpy scalars converted and non-finite floats replaced by None (strict JSON)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    return str(obj)


# ------------------------------------------------------------- comparing forecasts


def ewc_nu(n: int) -> int:
    """Degrees of freedom of the equal-weighted cosine estimator: nu = floor(0.4 n^(2/3)), at least 1.

    Computed in integer arithmetic as the largest nu with 125 nu^3 <= 8 n^2, because the float
    expression returns 39 instead of 40 at n = 1000.  Source: Lazarus, Lewis, Stock & Watson (2018),
    "HAR Inference: Recommendations for Practice", JBES 36(4), eq. 10.
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    nu = int(0.4 * n ** (2.0 / 3.0))
    while 125 * (nu + 1) ** 3 <= 8 * n * n:
        nu += 1
    while nu > 0 and 125 * nu**3 > 8 * n * n:
        nu -= 1
    return max(1, nu)


_EWC_EXPLICIT_MAX = 250_000


@functools.lru_cache(maxsize=16)
def _ewc_weights(n: int, k: int) -> np.ndarray:
    """The k x n matrix sqrt(2/n) cos(pi j (t - 1/2) / n), j = 1..k, t = 1..n (cached; callers must not modify it)."""
    return math.sqrt(2.0 / n) * np.cos(math.pi * np.outer(np.arange(1, k + 1), np.arange(1, n + 1) - 0.5) / n)


def ewc_t_test(x: Iterable[float], mu0: float = 0.0, nu: int | None = None, alternative: str = "two-sided") -> dict:
    """Autocorrelation-robust t-test of mean(x) = mu0 with the equal-weighted cosine (EWC) long-run variance.

    Formula (x in time order, t = 1..n):
        Lambda_j = sqrt(2/n) * sum_t x_t cos(pi j (t - 1/2) / n),   j = 1..nu
        omega2   = (1/nu) * sum_j Lambda_j^2
        t        = sqrt(n) (xbar - mu0) / sqrt(omega2),   referred to Student t with nu degrees of freedom
    with nu = ``ewc_nu(n)`` unless given (capped at n - 1).  The cosine weights are orthogonal to a
    constant, so omega2 does not depend on the mean; it is never negative; and for i.i.d. Gaussian
    data the statistic is exactly t_nu.  That is why it is the companion of every rectangular-kernel
    test in this module: it cannot produce a negative variance and its critical values account for
    the noise in the variance estimate.

    Source: Lazarus, Lewis, Stock & Watson (2018), JBES 36(4), eq. 4 and 10.
    ``alternative`` is ``two-sided`` | ``less`` (mean < mu0) | ``greater``.
    Returns ``valid: False`` for fewer than 2 observations or a series without variation.
    """
    a = sc.as_array(x)
    alt = _alternative(alternative)
    n = a.size
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(a.mean())
    out: dict[str, Any] = {"test": "ewc_t", "statistic": None, "p_value": None, "df": None, "mean": mean,
                           "mu0": float(mu0), "se": None, "lrv": None, "n": int(n), "alternative": alt, "valid": False}
    if n < 2:
        out["reason"] = "fewer than 2 observations"
        return out
    k = ewc_nu(n) if nu is None else int(nu)
    if k < 1:
        raise ValueError("nu must be at least 1")
    k = min(k, n - 1)
    with np.errstate(over="ignore", invalid="ignore"):
        if n * k <= _EWC_EXPLICIT_MAX:
            lam = _ewc_weights(n, k) @ a
        else:  # the same projections from a type-II DCT, which scipy defines as 2 * sum_t x_t cos(pi j (2t + 1) / (2n)), t = 0..n-1
            lam = dct(a, type=2)[1 : k + 1] / math.sqrt(2.0 * n)
        lrv = float(lam @ lam) / k
    out["df"] = int(k)
    if not math.isfinite(lrv):
        out["reason"] = "the values are too large for their variance to be computed in floating point"
        return out
    out["lrv"] = lrv
    if _no_variation(a, lrv):
        out["reason"] = "the series has no variation at the frequencies the estimator uses"
        return out
    se = math.sqrt(lrv / n)
    stat = (mean - float(mu0)) / se
    out.update(statistic=float(stat), p_value=_p_value(stat, k, alt), se=se, valid=True)
    return out


def _rectangular_test(d: np.ndarray, h: int) -> dict:
    """Shared core of dm_test and clark_west: mean of ``d`` over its rectangular long-run standard error.

    omega2 = gamma_0 + 2 sum_{k=1..h-1} gamma_k (autocovariances with divisor n);  dm = dbar / sqrt(omega2 / n);
    k_hln = sqrt((n + 1 - 2h + h(h-1)/n) / n).  ``problem`` is None when the statistic exists.
    """
    n = d.size
    res: dict[str, Any] = {"dm": None, "k": None, "lrv": None, "gamma0": None, "ratio": None, "problem": None, "nonpositive": False}
    if n < 2:
        res["problem"] = "fewer than 2 paired observations"
        return res
    if h >= n:
        res["problem"] = f"horizon h={h} needs more than {h} paired observations (there are {n})"
        return res
    with np.errstate(over="ignore", invalid="ignore"):
        gammas = _autocovariances(d, h - 1) if np.all(np.isfinite(d)) else [float("nan")]
    if not all(math.isfinite(g) for g in gammas):
        res["problem"] = "the values are too large for their variance to be computed in floating point"
        return res
    lrv = gammas[0] + 2.0 * sum(gammas[1:])
    res.update(lrv=float(lrv), gamma0=gammas[0], k=math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))
    if _no_variation(d, gammas[0]):
        res.update(problem="the series has no variation, so its sampling error cannot be estimated", nonpositive=True)
        return res
    res["ratio"] = float(lrv / gammas[0])
    if lrv <= 1e-12 * gammas[0]:
        res.update(nonpositive=True, problem=(
            f"the rectangular long-run variance estimate is not positive (omega2 = {lrv:.6g}, lag-0 variance = {gammas[0]:.6g}); "
            f"with h = {h} the sample autocovariances cancelled the variance, so the statistic is undefined"))
        return res
    res["dm"] = float(d.mean() / math.sqrt(lrv / n))
    return res


def dm_test(loss_a: Iterable[float], loss_b: Iterable[float], h: int = 1, alternative: str = "less", hln: bool = True) -> dict:
    """Diebold-Mariano test of equal predictive accuracy, with the Harvey-Leybourne-Newbold correction.

    Inputs are per-period LOSSES of two forecast series for the same targets, in time order, at
    forecast horizon ``h``.  With d_t = loss_a,t - loss_b,t and n periods:

        gamma_k = (1/n) sum_{t=k+1..n} (d_t - dbar)(d_{t-k} - dbar)          (divisor n)
        omega2  = gamma_0 + 2 sum_{k=1..h-1} gamma_k                         (rectangular kernel, h-1 lags)
        DM      = dbar / sqrt(omega2 / n)                                    asymptotically N(0, 1)
        DM*     = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)                     referred to Student t, n-1 df

    ``hln=True`` (default) returns DM* with the t(n-1) reference; ``hln=False`` returns DM with the
    normal reference.  For h = 1, DM* is exactly the one-sample t-statistic of d.

    ``alternative``: ``less`` means model A has the SMALLER expected loss (E[d] < 0; p = P(T <= stat));
    ``greater`` the larger; ``two-sided`` either.  This matches ``forecast::dm.test`` in R.

    What the test is and is not.  It compares two given forecast series (Diebold 2015: it "was not
    intended for comparing models").  It assumes d_t is covariance stationary with autocovariances
    that vanish beyond lag h-1.  It is INVALID for nested models whose parameters are estimated on
    expanding windows (use ``clark_west``), and it loses size control when d_t is autocorrelated
    beyond lag h-1.  Simulated rejection rates at the 5% level under equal accuracy (squared-error
    loss): h=1, n=40: 4.8%; h=3 with MA(2) errors: 5.7% at n=64 and 5.2% at n=300; but h=1 applied
    to those MA(2) errors: 17%.  Passing the true horizon matters.

    Failure handling.  The rectangular omega2 is not guaranteed positive for h > 1.  When it is zero
    or negative the result has ``valid: False``, ``lrv_nonpositive: True``, a ``reason`` and no
    statistic (R's ``dm.test`` falls back to h = 1 in that case; that is not done here, because a
    horizon the caller did not ask for is a different test).  When it is positive but below
    5% of gamma_0 the statistic is returned with ``lrv_fragile: True`` and a warning, because it is
    inflated by a near-cancellation (the 5% line is a rule of thumb).  ``ewc`` always carries the
    equal-weighted-cosine t-test of the same hypothesis, whose variance cannot be negative; quote it
    when the main statistic is missing or fragile.

    Sources: Diebold & Mariano (1995), JBES 13(3); Harvey, Leybourne & Newbold (1997), IJF 13(2), eq. 9;
    implementation conventions checked against ``forecast::dm.test`` (R).
    """
    a, b = sc.as_array(loss_a), sc.as_array(loss_b)
    if a.shape != b.shape:
        raise ValueError("the two loss series must have the same length")
    h = _horizon(h)
    alt = _alternative(alternative)
    with np.errstate(over="ignore", invalid="ignore"):
        d = a - b
        mean_diff = float(d.mean())
    n = d.size
    out: dict[str, Any] = {
        "test": "diebold_mariano", "statistic": None, "p_value": None, "dm": None, "hln": bool(hln), "hln_factor": None,
        "reference": "t(n-1)" if hln else "normal", "df": int(n - 1) if hln and n > 1 else None, "alternative": alt,
        "mean_diff": mean_diff, "se": None, "lrv": None, "gamma0": None, "lrv_ratio": None, "n": int(n), "h": h,
        "valid": False, "lrv_nonpositive": False, "lrv_fragile": False, "warnings": [], "ewc": None,
    }
    if n >= 2 and np.all(np.isfinite(d)):
        out["ewc"] = ewc_t_test(d, 0.0, alternative=alt)
    core = _rectangular_test(d, h)
    out.update(lrv=core["lrv"], gamma0=core["gamma0"], lrv_ratio=core["ratio"], hln_factor=core["k"],
               lrv_nonpositive=bool(core["nonpositive"]))
    if core["problem"]:
        out["reason"] = core["problem"]
        out["warnings"].append("no Diebold-Mariano statistic: " + core["problem"])
        return out
    stat = core["dm"] * core["k"] if hln else core["dm"]
    out.update(statistic=float(stat), dm=core["dm"], p_value=_p_value(stat, n - 1 if hln else None, alt),
               se=float(math.sqrt(core["lrv"] / n) / (core["k"] if hln else 1.0)), valid=True)
    if h > 1 and core["ratio"] < _FRAGILE_LRV_RATIO:
        out["lrv_fragile"] = True
        out["warnings"].append(
            f"the long-run variance is only {100 * core['ratio']:.1f}% of the lag-0 variance: the statistic is inflated by a "
            "near-cancellation of autocovariances and should not be trusted on its own; read the ewc result")
    return out


def clark_west(y: Iterable[float], f_small: Iterable[float], f_big: Iterable[float], h: int = 1) -> dict:
    """Clark-West MSPE-adjusted test for NESTED models (the small model is a special case of the big one).

    Under the null that the extra parameters are zero, the big model's out-of-sample MSPE is inflated
    by the noise of estimating them, so a raw DM test on squared errors almost never rejects.  Clark
    and West remove that inflation.  With forecasts f1 (small) and f2 (big) of y, for P periods:

        f_t = (y_t - f1_t)^2 - [ (y_t - f2_t)^2 - (f1_t - f2_t)^2 ]          (their eq. 2.1)
        t   = fbar / se(fbar)

    For h = 1, se = s_f / sqrt(P) with the ddof=1 standard deviation: the t-statistic of regressing
    f_t on a constant, as the paper prescribes.  For h > 1 the paper only asks for "an
    autocorrelation consistent standard error"; this function uses the Diebold-Mariano one
    (rectangular kernel, h-1 lags) with the Harvey-Leybourne-Newbold factor, which reduces to the
    h = 1 formula exactly.

    Reference distribution: standard normal, ONE-sided (H1: the big model has the smaller MSPE).
    Reject at 10% if t > 1.282, at 5% if t > 1.645.  The statistic is only approximately normal:
    the paper reports actual sizes of 0.05-0.10 at the nominal 10% level, so the test is slightly
    conservative.  ``p_value`` uses the normal; ``p_value_t`` uses t(P-1) and is a little larger.
    Simulated size at the nominal 10% level under the nested null (rolling windows): 6.4% for h=1
    (R = P = 120); 8.0-9.4% for h=4 with a persistent irrelevant regressor (P = 60 to 120), where
    the plain least-squares standard error would have rejected 18-21%.

    Failure handling mirrors ``dm_test``: identical forecasts or a non-positive long-run variance
    give ``valid: False`` with a ``reason``; ``ewc`` carries the EWC t-test of mean(f) > 0.

    Source: Clark & West (2007), "Approximately normal tests for equal predictive accuracy in nested
    models", J. Econometrics 138(1), 291-311 (NBER technical working paper 326), Section 2.
    """
    yv, f1, f2 = sc.as_array(y), sc.as_array(f_small), sc.as_array(f_big)
    if not (yv.shape == f1.shape == f2.shape):
        raise ValueError("y, f_small and f_big must have the same length")
    h = _horizon(h)
    with np.errstate(over="ignore", invalid="ignore"):
        e1, e2 = yv - f1, yv - f2
        adj = (f1 - f2) ** 2
        f = e1**2 - (e2**2 - adj)
        mspe1, mspe2, mean_f, mean_adj = float(np.mean(e1**2)), float(np.mean(e2**2)), float(f.mean()), float(adj.mean())
        mspe_diff = mspe1 - mspe2
    n = f.size
    out: dict[str, Any] = {
        "test": "clark_west", "statistic": None, "p_value": None, "p_value_t": None, "mean_adjusted_diff": mean_f,
        "se": None, "mspe_small": mspe1, "mspe_big": mspe2, "adjustment": mean_adj, "mspe_diff": mspe_diff,
        "reference": "standard normal, one-sided (H1: the big model has the smaller MSPE)", "reject_10": None, "reject_05": None,
        "lrv": None, "n": int(n), "h": h, "valid": False, "lrv_nonpositive": False, "lrv_fragile": False, "warnings": [],
        "ewc": None,
    }
    if n >= 2 and np.all(np.isfinite(f)):
        out["ewc"] = ewc_t_test(f, 0.0, alternative="greater")
    core = _rectangular_test(f, h)
    out.update(lrv=core["lrv"], lrv_nonpositive=bool(core["nonpositive"]))
    if core["problem"]:
        out["reason"] = core["problem"]
        out["warnings"].append("no Clark-West statistic: " + core["problem"])
        return out
    stat = core["dm"] * core["k"]
    out.update(statistic=float(stat), se=float(math.sqrt(core["lrv"] / n) / core["k"]), p_value=_p_value(stat, None, "greater"),
               p_value_t=_p_value(stat, n - 1, "greater"), reject_10=bool(stat > 1.2815515655446004),
               reject_05=bool(stat > 1.6448536269514722), valid=True)
    if h > 1 and core["ratio"] < _FRAGILE_LRV_RATIO:
        out["lrv_fragile"] = True
        out["warnings"].append(
            f"the long-run variance is only {100 * core['ratio']:.1f}% of the lag-0 variance: the statistic is inflated by a "
            "near-cancellation of autocovariances; read the ewc result")
    return out


def _stationary_indices(n: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """``reps`` stationary-bootstrap resamples of range(n) (Politis & Romano 1994), one per row.

    Position 0 is uniform; afterwards, with probability 1/block a fresh uniform position is drawn,
    otherwise the previous position advances by one (wrapping at n).  Block lengths are geometric
    with mean ``block``.  block <= 1 is the i.i.d. bootstrap.
    """
    if block <= 1:
        return rng.integers(0, n, size=(reps, n))
    restart = rng.random((reps, n)) < 1.0 / block
    restart[:, 0] = True
    starts = rng.integers(0, n, size=(reps, n))
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + (pos - last)) % n


def _resample_means(L: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Column means of ``L`` over each row of resampled positions, via multiplicity counts (reps x m)."""
    reps, length = idx.shape
    n = L.shape[0]
    flat = (idx + np.arange(reps)[:, None] * n).ravel()
    counts = np.bincount(flat, minlength=reps * n).reshape(reps, n)
    return counts @ L / length


def _bootstrap_means(L: np.ndarray, reps: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n = L.shape[0]
    out = np.empty((reps, L.shape[1]))
    chunk = max(1, min(reps, 2_000_000 // n))
    done = 0
    while done < reps:
        c = min(chunk, reps - done)
        out[done : done + c] = _resample_means(L, _stationary_indices(n, block, c, rng))
        done += c
    return out


_PAIR_CHUNK_ELEMENTS = 4_000_000


def _pair_chunks(reps: int, k: int) -> Iterable[slice]:
    """Slices of the resamples small enough that a (slice x k x k) array of pairwise differences fits in memory."""
    step = max(1, _PAIR_CHUNK_ELEMENTS // max(1, k * k))
    for start in range(0, reps, step):
        yield slice(start, min(reps, start + step))


def model_confidence_set(loss_matrix: Any, alpha: float = 0.1, B: int = 1000, block: int | None = None,
                         statistic: str = "Tmax", seed: int = 0, *, indices: Any = None) -> dict:
    """Model Confidence Set of Hansen, Lunde & Nason: the models that cannot be told apart from the best.

    ``loss_matrix`` is n x m: rows are units (in time order), columns are models, entries are LOSSES.
    The set returned contains the best model with probability at least 1 - alpha (asymptotically),
    so ``alpha = 0.1`` gives a 90% confidence set.

    Bootstrap.  B stationary-bootstrap resamples of the row positions, the SAME positions for every
    model, mean block length ``block`` (default floor(sqrt(n)), the default of the ``arch`` package;
    use block=1 for independent units).  Lbar_i is model i's mean loss and Lbar*_{b,i} its mean over
    resample b.

    Equivalence test on the current set M, ``statistic='Tmax'`` (default), recomputed for each M:
        zeta_{b,i} = (Lbar*_{b,i} - Lbar_i) - mean_{j in M} (Lbar*_{b,j} - Lbar_j)
        sd_i  = sqrt((1/B) sum_b zeta_{b,i}^2)
        t_i   = (Lbar_i - mean_{j in M} Lbar_j) / sd_i
        T_max = max_i t_i,   T*_b = max_i zeta_{b,i} / sd_i,   p = (1/B) #{T*_b > T_max}
        eliminate argmax_i t_i
    ``statistic='TR'`` (range): var_ij = (1/B) sum_b (dbar*_{b,ij} - dbar_ij)^2 with dbar_ij = Lbar_i - Lbar_j;
        t_ij = dbar_ij / sqrt(var_ij);  T_R = max_{i,j in M} |t_ij|;  T*_b = max_{i,j in M} |dbar*_{b,ij} - dbar_ij| / sqrt(var_ij);
        eliminate argmax_i max_j t_ij.  Its cost grows as B m^3; use it for a handful of models.

    Sequence.  Test M; remove the eliminated model; repeat until one model is left.  The MCS p-value
    of the j-th eliminated model is the largest test p-value up to step j; the last survivor gets 1.
    The set at level 1 - alpha is {i : p_i >= alpha} (Hansen-Lunde-Nason, Definition 4 and the text
    after it; the ``arch`` package applies the same rule).

    Returns ``included`` (column indices, ascending), ``eliminated_order`` (the excluded columns in
    the order they were removed), ``pvalues`` (MCS p-value per column), plus ``ranking`` (the full
    elimination order, worst first) with the per-step ``test_pvalues`` and ``statistics``.

    Models whose losses are identical are equivalent by construction (p = 1); a model that is worse
    than another by a constant on every unit is eliminated with p = 0.  ``indices`` (B' x n integer
    array) replays explicit resamples instead of drawing them, for replication.

    Limits: the guarantee is asymptotic in n; with short series the set is wide, which is the
    honest answer.  Simulated frequency of wrongly eliminating a model at alpha = 0.10 (4 models of
    equal accuracy, squared-error losses, n = 100 to 500): T_max with block=1 on independent units
    5-6%; T_max with the default block 11% on independent units and 10-17% on AR(1) losses
    (coefficient 0.5-0.8).  block=1 on such autocorrelated losses eliminated 19-59%, so never use it
    for time-ordered units; and TR was more liberal than T_max throughout (up to 35%).
    Source: Hansen, Lunde & Nason (2011), Econometrica 79(2), 453-497, Section 3.1.
    """
    L = np.asarray(loss_matrix, dtype=float)
    if L.ndim != 2:
        raise ValueError("loss_matrix must be 2-D: rows are units, columns are models")
    n, m = L.shape
    if n < 2 or m < 1:
        raise ValueError("the model confidence set needs at least 2 units and 1 model")
    if not np.all(np.isfinite(L)):
        raise ValueError("loss_matrix contains NaN or inf")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    kind = {"tmax": "Tmax", "max": "Tmax", "tr": "TR", "r": "TR", "range": "TR"}.get(str(statistic).lower())
    if kind is None:
        raise ValueError("statistic must be 'Tmax' or 'TR'")
    Lbar = L.mean(axis=0)
    if indices is None:
        if int(B) < 1:
            raise ValueError("B must be at least 1")
        blk = max(1, math.isqrt(n)) if block is None else int(block)
        if blk < 1:
            raise ValueError("block must be at least 1")
        Z = _bootstrap_means(L, int(B), blk, np.random.default_rng(seed)) - Lbar
    else:
        idx = np.asarray(indices)
        if idx.ndim != 2 or idx.shape[0] < 1 or idx.shape[1] != n or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError("indices must be an integer array with one row per resample and n columns")
        if idx.min() < 0 or idx.max() >= n:
            raise ValueError("indices must lie in 0..n-1")
        blk = None
        Z = _resample_means(L, idx.astype(np.int64)) - Lbar
    reps = Z.shape[0]

    pair_var = None
    if kind == "TR":
        pair_var = np.zeros((m, m))
        for sl in _pair_chunks(reps, m):
            diff = Z[sl, :, None] - Z[sl, None, :]
            pair_var += np.sum(diff * diff, axis=0)
        pair_var /= reps

    alive = list(range(m))
    ranking: list[int] = []
    test_p: list[float] = []
    test_stat: list[float | None] = []
    while len(alive) > 1:
        ix = np.asarray(alive)
        if kind == "Tmax":
            zeta = Z[:, ix] - Z[:, ix].mean(axis=1, keepdims=True)
            sd = np.sqrt(np.mean(zeta * zeta, axis=0))
            t = _ratio(Lbar[ix] - Lbar[ix].mean(), sd)
            T = float(t.max())
            worst = int(np.argmax(t))
            boot = _ratio(zeta, sd[None, :]).max(axis=1)
        else:
            sd = np.sqrt(pair_var[np.ix_(ix, ix)])
            tij = _ratio(Lbar[ix][:, None] - Lbar[ix][None, :], sd)
            T = float(tij.max())
            worst = int(np.argmax(tij.max(axis=1)))
            sub = Z[:, ix]
            boot = np.empty(reps)
            for sl in _pair_chunks(reps, ix.size):
                boot[sl] = _ratio(np.abs(sub[sl, :, None] - sub[sl, None, :]), sd[None, :, :]).max(axis=(1, 2))
        p = 1.0 if T <= 0.0 else float(np.mean(boot > T))
        ranking.append(alive.pop(worst))
        test_p.append(p)
        test_stat.append(T if math.isfinite(T) else None)
    ranking.append(alive[0])
    test_p.append(1.0)
    test_stat.append(None)

    pvalues = [0.0] * m
    running = 0.0
    for model, p in zip(ranking, test_p):
        running = max(running, p)
        pvalues[model] = float(running)
    return {
        "included": sorted(i for i in range(m) if pvalues[i] >= alpha),
        "eliminated_order": [i for i in ranking if pvalues[i] < alpha],
        "pvalues": pvalues, "ranking": ranking, "test_pvalues": [float(p) for p in test_p], "statistics": test_stat,
        "mean_losses": [float(v) for v in Lbar], "alpha": alpha, "statistic": kind, "B": int(reps), "block": blk,
        "n": int(n), "m": int(m),
    }


# ------------------------------------------------------------------ scoring rules


def squared_error(y: Any, yhat: Any) -> np.ndarray:
    """(y - yhat)^2 per observation.  Elicits the MEAN: its expected value is minimised by forecasting E[Y]."""
    yv, fv = _bcast(y, yhat)
    return (yv - fv) ** 2


def absolute_error(y: Any, yhat: Any) -> np.ndarray:
    """|y - yhat| per observation.  Elicits the MEDIAN, not the mean: do not grade a mean forecast with it."""
    yv, fv = _bcast(y, yhat)
    return np.abs(yv - fv)


def pinball_loss(y: Any, q: Any, tau: Any) -> np.ndarray:
    """Quantile (pinball) loss (y - q) * (tau - 1{y < q}) per observation, for a forecast ``q`` of the tau-quantile.

    Equals tau*(y - q) when y >= q and (1 - tau)*(q - y) otherwise; at tau = 0.5 it is half the
    absolute error.  Elicits the tau-quantile.  ``tau`` must lie strictly between 0 and 1.
    Source: Koenker & Bassett (1978); Gneiting & Raftery (2007), JASA 102(477), Section 6.1, eq. 41
    (there with the opposite sign: the "tick" or "check" loss in negative orientation).
    """
    yv, qv, tv = _bcast(y, q, tau)
    if np.any((tv <= 0.0) | (tv >= 1.0)):
        raise ValueError("tau must lie strictly between 0 and 1")
    u = yv - qv
    return u * (tv - (u < 0))


def crps_gaussian(y: Any, mu: Any, sigma: Any) -> np.ndarray:
    """Continuous ranked probability score of a N(mu, sigma^2) forecast, per observation (lower is better).

        CRPS = sigma * [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ],   z = (y - mu) / sigma

    This is the closed form of  integral (F(x) - 1{x >= y})^2 dx = E|X - y| - 0.5 E|X - X'|.  It is in
    the units of y and is negatively oriented (Gneiting & Raftery write the positively oriented
    negative of it).  At y = mu it equals sigma (sqrt(2) - 1) / sqrt(pi).  sigma = 0 is a point
    forecast and gives |y - mu|, the limit of the formula; negative sigma raises.
    Source: Gneiting & Raftery (2007), JASA 102(477), Section 4.2: eq. 20-21 and the Gaussian closed
    form that follows eq. 21.
    """
    yv, mv, sv = _bcast(y, mu, sigma)
    if np.any(sv < 0.0):
        raise ValueError("sigma must not be negative")
    out = np.abs(yv - mv)
    pos = sv > 0.0
    z = (yv[pos] - mv[pos]) / sv[pos]
    out[pos] = sv[pos] * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) - 1.0 / math.sqrt(math.pi))
    out[np.isnan(sv)] = np.nan
    return out


def crps_sample(y: Any, samples: Any, fair: bool = False) -> np.ndarray:
    """CRPS of an ensemble (sample) forecast, per observation (lower is better).

    ``samples`` has shape (n, m): m draws from the predictive distribution of each of n outcomes
    (a 1-D array is one ensemble used for every outcome).

        CRPS = (1/m) sum_i |x_i - y|  -  (1 / (2 m^2)) sum_i sum_j |x_i - x_j|

    ``fair=True`` divides the second term by 2 m (m - 1) instead: unbiased for the CRPS of the
    underlying distribution, and the version to use when ensembles of different sizes are compared
    (needs m >= 2).  The double sum is computed from the sorted sample as 2 sum_i (2i - m - 1) x_(i).
    Source: Gneiting & Raftery (2007), eq. 21 applied to the empirical distribution of the sample;
    Ferro (2014) for the fair version.
    """
    xs = np.asarray(samples, dtype=float)
    if xs.ndim == 0:
        raise ValueError("samples must have at least one dimension")
    if xs.ndim == 1:
        xs = xs[None, :]
    m = xs.shape[-1]
    if m < 1 or (fair and m < 2):
        raise ValueError("the ensemble needs at least 1 member (2 for the fair version)")
    yv = np.atleast_1d(np.asarray(y, dtype=float))
    xs = np.sort(np.broadcast_to(xs, np.broadcast_shapes(xs.shape[:-1], yv.shape) + (m,)), axis=-1)
    spread = 2.0 * np.sum((2.0 * np.arange(1, m + 1) - m - 1.0) * xs, axis=-1)
    denom = 2.0 * m * (m - 1.0) if fair else 2.0 * m * m
    return np.mean(np.abs(xs - yv[..., None]), axis=-1) - spread / denom


def log_score_gaussian(y: Any, mu: Any, sigma: Any) -> np.ndarray:
    """Logarithmic score (negative log density) of a N(mu, sigma^2) forecast, per observation.

        LS = 0.5 ln(2 pi sigma^2) + (y - mu)^2 / (2 sigma^2)

    Lower is better; it can be negative (a sharp, correct density), so it has no meaningful ratio
    scale and must not be fed to ``skill_score``.  It punishes overconfidence without bound.
    sigma must be strictly positive.
    """
    yv, mv, sv = _bcast(y, mu, sigma)
    if np.any(sv <= 0.0):
        raise ValueError("sigma must be strictly positive")
    return 0.5 * np.log(2.0 * math.pi * sv * sv) + (yv - mv) ** 2 / (2.0 * sv * sv)


def brier_score(p: Any, outcome: Any) -> np.ndarray:
    """Brier score (p - o)^2 per observation, for a forecast probability ``p`` of a binary event ``o`` in {0, 1}.

    Lower is better; 0.25 is what an uninformative p = 0.5 scores.  Probabilities outside [0, 1]
    and outcomes other than 0/1 raise.  Source: Brier (1950).
    """
    pv, ov = _bcast(p, outcome)
    if np.any((pv < 0.0) | (pv > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    if np.any((ov != 0.0) & (ov != 1.0)):
        raise ValueError("outcomes must be 0 or 1")
    return (pv - ov) ** 2


def interval_score(y: Any, lo: Any, hi: Any, alpha: float) -> np.ndarray:
    """Interval (Winkler) score of a central (1 - alpha) prediction interval [lo, hi], per observation.

        IS = (hi - lo) + (2/alpha) (lo - y) 1{y < lo} + (2/alpha) (y - hi) 1{y > hi}

    Lower is better: width is charged always, a miss is charged 2/alpha per unit of distance.  It
    equals (2/alpha) [pinball_{alpha/2}(y, lo) + pinball_{1-alpha/2}(y, hi)], so it is proper for the
    pair of quantiles.  ``alpha`` is the MISS rate (0.1 for a 90% interval).  lo > hi raises.
    Source: Gneiting & Raftery (2007), eq. 43.
    """
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    yv, lv, hv = _bcast(y, lo, hi)
    if np.any(lv > hv):
        raise ValueError("lo must not exceed hi")
    return (hv - lv) + (2.0 / alpha) * np.maximum(lv - yv, 0.0) + (2.0 / alpha) * np.maximum(yv - hv, 0.0)


def skill_score(loss: Iterable[float], loss_ref: Iterable[float]) -> float:
    """Skill relative to a reference forecast: 1 - mean(loss) / mean(loss_ref).

    1 is perfect, 0 matches the reference, negative is worse.  Both series are losses on the SAME
    units.  It is defined only for scores whose ideal value is 0 (squared and absolute error,
    pinball, CRPS, Brier, interval score) and a reference with positive mean loss; anything else
    raises.  It is a description, not a test: a ratio has no simple sampling distribution, so test
    the paired difference loss_ref - loss with ``dm_test`` instead.
    """
    a, b = sc.as_array(loss), sc.as_array(loss_ref)
    if a.shape != b.shape:
        raise ValueError("loss and loss_ref must cover the same units")
    ref = float(b.mean())
    if not ref > 0.0:
        raise ValueError("the reference's mean loss must be positive for a skill score to exist")
    return float(1.0 - a.mean() / ref)


def _naive_scale(y_train: Iterable[float], m: int) -> float:
    tr = sc.as_array(y_train)
    m = _positive_int(m, "m (the seasonal period)")
    if tr.size <= m:
        raise ValueError("the training series must be longer than the seasonal period m")
    scale = float(np.mean(np.abs(tr[m:] - tr[:-m])))
    if not scale > 0.0:
        raise ValueError("the training series does not change at lag m, so the scaled error is undefined")
    return scale


def scaled_absolute_error(y: Any, yhat: Any, y_train: Iterable[float], m: int = 1) -> np.ndarray:
    """|y - yhat| divided by the in-sample mean absolute error of the (seasonal) naive forecast, per observation.

    scale = (1 / (T - m)) sum_{t=m+1..T} |y_t - y_{t-m}| on the TRAINING series; m = 1 for non-seasonal
    data.  Its mean is the MASE.  Source: Hyndman & Koehler (2006), IJF 22(4).
    """
    yv, fv = _bcast(y, yhat)
    return np.abs(yv - fv) / _naive_scale(y_train, m)


def mase(y: Any, yhat: Any, y_train: Iterable[float], m: int = 1) -> float:
    """Mean absolute scaled error: mean|y - yhat| / [(1/(T-m)) sum_{t=m+1..T} |ytrain_t - ytrain_{t-m}|].

    Below 1 the forecast beats the in-sample one-step (seasonal) naive forecast; it is scale free and
    defined at y = 0, which is why it is the interpretable companion to a proper score.  Raises when
    the training series is not longer than m or is constant at lag m.
    Source: Hyndman & Koehler (2006), IJF 22(4), 679-688.
    """
    return float(np.mean(scaled_absolute_error(y, yhat, y_train, m)))


def wape(y: Any, yhat: Any) -> float:
    """Weighted absolute percentage error: sum|y - yhat| / sum|y|, as a FRACTION (0.05 is 5%).

    The volume-weighted cousin of MAPE: one ratio of totals, so single small actuals cannot blow it
    up, and it is defined unless every actual is zero (then it raises).  It is still a percentage
    error: it needs a ratio scale with a meaningful zero, and across series it is dominated by the
    high-volume ones.  It is the mean absolute error rescaled by a constant, so it elicits the
    median.  See ``mape`` for the hazards it shares with the family.
    """
    yv, fv = _bcast(y, yhat)
    denom = float(np.sum(np.abs(yv)))
    if not denom > 0.0:
        raise ValueError("WAPE is undefined when every actual value is zero")
    return float(np.sum(np.abs(yv - fv)) / denom)


def smape(y: Any, yhat: Any) -> float:
    """Symmetric MAPE: mean( 2 |y - yhat| / (|y| + |yhat|) ), as a FRACTION between 0 and 2 (not percent).

    A term with y = yhat = 0 counts as 0 (a perfect forecast of zero).  Despite its name it is not
    symmetric: for the same absolute error it charges an under-forecast more than an over-forecast
    (y=100: forecasting 50 costs 0.667, forecasting 150 costs 0.4), it saturates at 2 whenever
    exactly one of y, yhat is zero no matter how wrong the forecast is, and it is not a proper
    score for the mean or the median.  Report it only for comparability with older work; gate on a
    proper score.  See ``mape`` for the hazards of the whole family.
    Source: Makridakis (1993); Hyndman & Koehler (2006) for the critique.
    """
    yv, fv = _bcast(y, yhat)
    num, den = 2.0 * np.abs(yv - fv), np.abs(yv) + np.abs(fv)
    terms = np.zeros(num.shape)
    nz = den > 0.0
    terms[nz] = num[nz] / den[nz]
    terms[np.isnan(den) | np.isnan(num)] = np.nan
    return float(np.mean(terms))


def mape(y: Any, yhat: Any) -> float:
    """Mean absolute percentage error: mean( |y - yhat| / |y| ), as a FRACTION.  Provided so that a claimed MAPE can be recomputed.

    Why MAPE-type metrics are hazardous as a target for a search:

    * Undefined at y = 0 (this function raises) and explosive near 0: a handful of small actuals
      decide the ranking.
    * It needs a ratio scale with a meaningful zero; it is meaningless for temperatures, returns,
      or anything that can change sign.
    * It is asymmetric: a forecast between 0 and y can never cost more than 100%, a forecast above
      y is unbounded, so it charges over-forecasting more.  y=100, f=150 costs 0.50; y=150, f=100
      costs 0.33.
    * Therefore it rewards systematic UNDER-forecasting.  The forecast that minimises expected APE
      is not the mean or the median but the median of a distribution reweighted by 1/y; for a
      log-normal(mu, sigma^2) target it is exp(mu - sigma^2), against a median of exp(mu) and a mean
      of exp(mu + sigma^2/2).  A swarm graded on MAPE learns to shade its forecasts down.

    Use a proper score matched to the functional you want (``squared_error`` for means,
    ``pinball_loss`` for quantiles, CRPS or the log score for distributions) and report ``mase``
    or ``skill_score`` for interpretability.
    Sources: Hyndman & Athanasopoulos, Forecasting: Principles and Practice (3rd ed.), ch. 5.8;
    Gneiting (2011), "Making and evaluating point forecasts", JASA 106.
    """
    yv, fv = _bcast(y, yhat)
    if np.any(yv == 0.0):
        raise ValueError("MAPE is undefined when an actual value is zero")
    return float(np.mean(np.abs(yv - fv) / np.abs(yv)))


# -------------------------------------------------------------------- calibration


def _cdf_at(spec: Any, y: np.ndarray, name: str) -> np.ndarray:
    if callable(spec):
        vals = np.asarray(spec(y), dtype=float)
        if vals.shape != y.shape:
            vals = np.asarray([float(spec(v)) for v in y], dtype=float)
    else:
        vals = sc.as_array(spec)
    if vals.shape != y.shape:
        raise ValueError(f"{name} must give one value per outcome")
    if not np.all(np.isfinite(vals)) or vals.min() < -1e-12 or vals.max() > 1.0 + 1e-12:
        raise ValueError(f"{name} must be probabilities in [0, 1]")
    return np.clip(vals, 0.0, 1.0)


def _ks_uniform(u: np.ndarray) -> tuple[float, float]:
    """One-sample two-sided Kolmogorov-Smirnov test of U(0, 1): D = sup |F_n(x) - x| and its p-value.

    D = max( max_i (i/n - u_(i)),  max_i (u_(i) - (i-1)/n) ).  The p-value comes from the finite-n
    distribution of D (``scipy.stats.kstwo``), which is what ``scipy.stats.kstest`` uses for this test.
    """
    n = u.size
    s = np.sort(u)
    i = np.arange(1, n + 1)
    d = float(max(np.max(i / n - s), np.max(s - (i - 1) / n)))
    return d, min(1.0, max(0.0, float(sps.kstwo.sf(d, n))))


def pit_values(y: Iterable[float], cdf_values: Any, *, cdf_lower: Any = None, h: int = 1, bins: int = 10, seed: int = 0) -> dict:
    """Probability integral transform u_t = F_t(y_t) of a predictive distribution, with tests of uniformity.

    ``cdf_values`` is either the predictive CDF evaluated at each outcome (an array, one value per
    outcome) or a callable ``F(y)`` that returns it.  If the forecasts are right, u_t is U(0, 1);
    for one-step forecasts it is also independent across t.

    Discrete forecasts: pass ``cdf_lower`` = F_t(y_t -) (the CDF just below the outcome) and the
    randomised PIT u = F(y-) + V (F(y) - F(y-)) with seeded V ~ U(0,1) is used, which is uniform
    under the null.

    Tests reported:
    * ``ks_statistic`` / ``ks_pvalue``: one-sample Kolmogorov-Smirnov against U(0, 1).  Valid for
      independent PITs only, i.e. h = 1.
    * ``mean_test_pvalue`` and ``dispersion_test_pvalue``: EWC t-tests (``ewc_t_test``) of E[u] = 1/2
      and E[(u - 1/2)^2] = 1/12.  They test two moments, not the whole distribution, but they stay
      valid when PITs are serially dependent, which they are for h > 1 (Diebold, Gunther & Tay 1998).
      ``moments_pvalue`` is their Bonferroni combination min(1, 2 min(p1, p2)).
    * ``p_value`` is the KS p-value for h = 1 and the moments p-value for h > 1; ``method`` says which.

    Reading the shape: variance above 1/12 (U-shaped histogram) means the forecast distribution is
    too narrow; below 1/12 (hump) too wide; mean above 1/2 means outcomes fall high in the forecast
    distribution, i.e. the forecasts are located too low.

    Returns ``valid: False`` for fewer than 2 outcomes.  Probabilities outside [0, 1] raise.
    """
    yv = sc.as_array(y)
    h = _horizon(h)
    bins = int(bins)
    if bins < 2:
        raise ValueError("bins must be at least 2")
    u = _cdf_at(cdf_values, yv, "cdf_values")
    if cdf_lower is not None:
        lower = _cdf_at(cdf_lower, yv, "cdf_lower")
        if np.any(lower > u + 1e-12):
            raise ValueError("cdf_lower must not exceed cdf_values")
        u = lower + np.random.default_rng(seed).random(yv.size) * (u - lower)
    n = u.size
    out: dict[str, Any] = {
        "pit": [float(v) for v in u], "n": int(n), "h": h, "mean": float(u.mean()),
        "variance": float(u.var(ddof=1)) if n > 1 else None, "uniform_mean": 0.5, "uniform_variance": 1.0 / 12.0,
        "histogram": [int(c) for c in np.histogram(u, bins=bins, range=(0.0, 1.0))[0]], "bins": bins,
        "ks_statistic": None, "ks_pvalue": None, "mean_test_pvalue": None, "dispersion_test_pvalue": None,
        "moments_pvalue": None, "p_value": None, "method": None, "diagnosis": [], "valid": False,
    }
    if n < 2:
        out["reason"] = "fewer than 2 outcomes"
        return out
    ks_d, ks_p = _ks_uniform(u)
    out.update(ks_statistic=ks_d, ks_pvalue=ks_p)
    loc, disp = ewc_t_test(u, 0.5), ewc_t_test((u - 0.5) ** 2, 1.0 / 12.0)
    if loc["valid"] and disp["valid"]:
        out.update(mean_test_pvalue=loc["p_value"], dispersion_test_pvalue=disp["p_value"],
                   moments_pvalue=float(min(1.0, 2.0 * min(loc["p_value"], disp["p_value"]))))
        if loc["p_value"] < 0.05:
            out["diagnosis"].append("outcomes fall high in the forecast distribution: forecasts are located too low" if u.mean() > 0.5
                                    else "outcomes fall low in the forecast distribution: forecasts are located too high")
        if disp["p_value"] < 0.05:
            out["diagnosis"].append("PIT values pile up in the tails (U shape): the forecast distribution is too narrow"
                                    if np.mean((u - 0.5) ** 2) > 1.0 / 12.0
                                    else "PIT values pile up in the middle (hump): the forecast distribution is too wide")
    if h == 1:
        out.update(p_value=out["ks_pvalue"], method="kolmogorov-smirnov (independent PITs, h = 1)")
    else:
        out.update(p_value=out["moments_pvalue"], method="EWC tests of the first two moments (serially dependent PITs, h > 1)")
        out["diagnosis"].append("h > 1: PIT values are serially dependent, so the Kolmogorov-Smirnov p-value is not valid here")
    out["valid"] = out["p_value"] is not None
    return out


def _reliability_bins(p: Iterable[float], outcome: Iterable[float], n_bins: int) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    pv, ov = sc.as_array(p), sc.as_array(outcome)
    if pv.shape != ov.shape:
        raise ValueError("p and outcome must have the same length")
    if np.any((pv < 0.0) | (pv > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    if np.any((ov != 0.0) & (ov != 1.0)):
        raise ValueError("outcomes must be 0 or 1")
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    # bins are (lo, hi] with the first bin also holding p = 0; the 1e-9 guard keeps a value that sits on an edge
    # (0.3 * 10 is not exactly 3 in floating point) in the bin it belongs to
    idx = np.clip(np.ceil(pv * n_bins - 1e-9).astype(int) - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    sum_p = np.bincount(idx, weights=pv, minlength=n_bins)
    sum_o = np.bincount(idx, weights=ov, minlength=n_bins)
    rows = []
    for b in range(n_bins):
        if count[b]:
            mean_p, freq = float(sum_p[b] / count[b]), float(sum_o[b] / count[b])
            rows.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": int(count[b]), "mean_p": mean_p, "freq": freq,
                         "gap": freq - mean_p})
    return pv, ov, rows


def expected_calibration_error(p: Iterable[float], outcome: Iterable[float], n_bins: int = 10) -> float:
    """Expected calibration error of binary-event probabilities: ECE = sum_b (n_b / n) |freq_b - conf_b|.

    ``p`` is the forecast probability of the event, ``outcome`` is 0/1.  Bins are ``n_bins`` equal
    widths on [0, 1], each (lo, hi] with p = 0 in the first; conf_b is the mean forecast in bin b
    and freq_b the observed event frequency there.  0 is perfectly calibrated.

    Cautions: the value depends on the binning (always state it); it is biased upward in small
    samples; and it is NOT a proper score - a constant forecast of the base rate has ECE 0 and no
    skill.  Never gate on it alone; pair it with ``brier_score`` or a log score.
    Source: Naeini et al. (2015); Guo et al. (2017), "On calibration of modern neural networks".
    """
    pv, _, rows = _reliability_bins(p, outcome, n_bins)
    return float(sum(r["n"] * abs(r["gap"]) for r in rows) / pv.size)


def reliability_table(p: Iterable[float], outcome: Iterable[float], n_bins: int = 10) -> dict:
    """The table behind a reliability diagram: per non-empty bin its range, count, mean forecast and observed frequency.

    Same binning as ``expected_calibration_error`` ((lo, hi] equal-width bins, p = 0 in the first).
    ``gap`` = freq - mean_p: positive means the event happened more often than forecast.  Also
    returns ``ece`` (count-weighted mean |gap|), ``mce`` (largest |gap|), the mean Brier score and
    the base rate.  Bins with few observations have noisy frequencies; read ``n`` before ``gap``.
    """
    pv, ov, rows = _reliability_bins(p, outcome, n_bins)
    n = pv.size
    return {
        "bins": rows, "n": int(n), "n_bins": int(n_bins), "binning": "equal width, (lo, hi], p = 0 in the first bin",
        "ece": float(sum(r["n"] * abs(r["gap"]) for r in rows) / n), "mce": float(max(abs(r["gap"]) for r in rows)),
        "brier": float(np.mean((pv - ov) ** 2)), "base_rate": float(ov.mean()),
    }


def brier_decomposition(p: Iterable[float], outcome: Iterable[float]) -> dict:
    """Murphy's decomposition of the mean Brier score: BS = reliability - resolution + uncertainty.

    Observations are grouped by DISTINCT forecast value p_k (n_k of them, observed frequency o_k):
        reliability = sum_k (n_k/n) (p_k - o_k)^2      lower is better (0 = calibrated)
        resolution  = sum_k (n_k/n) (o_k - obar)^2     higher is better (forecasts separate outcomes)
        uncertainty = obar (1 - obar)                  a property of the data, not of the forecast
    The identity is exact for this grouping.  With continuous forecasts every group has one member,
    reliability and resolution are both inflated, and the table is uninformative: round the
    forecasts first.  ``skill`` is the Brier skill score against the base rate, 1 - BS/uncertainty
    (None when every outcome is the same).  Source: Murphy (1973), J. Applied Meteorology 12.
    """
    pv, ov, _ = _reliability_bins(p, outcome, 1)
    n = pv.size
    obar = float(ov.mean())
    values, inv, counts = np.unique(pv, return_inverse=True, return_counts=True)
    freq = np.bincount(inv, weights=ov) / counts
    rel = float(np.sum(counts * (values - freq) ** 2) / n)
    res = float(np.sum(counts * (freq - obar) ** 2) / n)
    unc = obar * (1.0 - obar)
    bs = float(np.mean((pv - ov) ** 2))
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc, "n": int(n),
            "n_distinct": int(values.size), "skill": float(1.0 - bs / unc) if unc > 0.0 else None}


def _log_binomial_coefficients(n: int) -> np.ndarray:
    k = np.arange(n + 1)
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def _binomial_two_sided(x: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value: the total probability of every outcome no more likely than the observed one.

    (The "minimum likelihood" definition used by R's binom.test and scipy's binomtest, with their 1e-7 relative tolerance.)
    """
    k = np.arange(n + 1)
    logpmf = _log_binomial_coefficients(n) + xlogy(k, p) + xlogy(n - k, 1.0 - p)
    return float(min(1.0, np.exp(logpmf[logpmf <= logpmf[x] + 1e-7]).sum()))


def _kupiec(n: int, x: int, p: float) -> dict:
    pi = x / n
    lr = max(0.0, -2.0 * float(xlogy(x, p) + xlogy(n - x, 1.0 - p) - xlogy(x, pi) - xlogy(n - x, 1.0 - pi)))
    return {"lr": lr, "p_value": float(chdtrc(1, lr)), "exact_p_value": _binomial_two_sided(x, n, p),
            "expected_violations": float(n * p)}


def _lr_independence(n00: Any, n01: Any, n10: Any, n11: Any) -> np.ndarray:
    """Christoffersen's LR_ind from transition counts (scalars or arrays); 0 where a row of the table is empty."""
    n00, n01, n10, n11 = (np.asarray(v, dtype=float) for v in (n00, n01, n10, n11))
    row0, row1 = n00 + n01, n10 + n11
    pi01 = n01 / np.maximum(row0, 1.0)
    pi11 = n11 / np.maximum(row1, 1.0)
    pi = (n01 + n11) / np.maximum(row0 + row1, 1.0)
    free = xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11)
    same = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    return np.where((row0 > 0) & (row1 > 0), np.maximum(0.0, -2.0 * (same - free)), 0.0)


_MC_INDEPENDENCE_MAX_N = 50_000
_MC_INDEPENDENCE_VECTOR_ELEMENTS = 4_000_000


def _independence_mc(hits: np.ndarray, lr_obs: float, n_perm: int, rng: np.random.Generator) -> float:
    """Permutation p-value of LR_ind: the observed violations are placed uniformly at random among the n periods.

    LR_ind does not change when the two states swap names, so the rarer state is the one that is placed.  With
    ``m`` of them at sorted positions, ``both`` adjacent pairs, and ``first`` / ``last`` flagging a placement at either
    end, the transition counts (rarer state coded 1) are n11 = both, n01 = m - first - both, n10 = m - last - both.
    """
    n, x = int(hits.size), int(hits.sum())
    m = min(x, n - x)
    if n * n_perm <= _MC_INDEPENDENCE_VECTOR_ELEMENTS:  # short series: every placement in one boolean matrix
        placed = _random_subsets(n_perm, n, m, rng)
        both = np.sum(placed[:, :-1] & placed[:, 1:], axis=1)
        first, last = placed[:, 0], placed[:, -1]
    else:  # long series: only the positions of the rarer state are drawn
        both, first, last = np.empty(n_perm), np.empty(n_perm), np.empty(n_perm)
        for b in range(n_perm):
            pos = np.sort(rng.choice(n, size=m, replace=False))
            both[b] = np.count_nonzero(np.diff(pos) == 1)
            first[b], last[b] = pos[0] == 0, pos[-1] == n - 1
    n01, n10 = m - first - both, m - last - both
    lr = _lr_independence((n - 1) - n01 - n10 - both, n01, n10, both)
    return float((np.sum(lr >= lr_obs - 1e-9) + 1.0) / (n_perm + 1.0))


def _christoffersen(hits: np.ndarray, p: float, n_perm: int, seed: int) -> dict:
    prev, cur = hits[:-1], hits[1:]
    n00, n01 = int(np.sum((prev == 0) & (cur == 0))), int(np.sum((prev == 0) & (cur == 1)))
    n10, n11 = int(np.sum((prev == 1) & (cur == 0))), int(np.sum((prev == 1) & (cur == 1)))
    out: dict[str, Any] = {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "pi01": None, "pi11": None, "lr_ind": None,
                           "p_value": None, "mc_p_value": None, "lr_cc": None, "p_value_cc": None, "testable": False}
    if n00 + n01 == 0 or n10 + n11 == 0:
        out["reason"] = "no violation (or no non-violation) is followed by another observation, so clustering cannot be assessed"
        return out
    pi01, pi11 = n01 / (n00 + n01), n11 / (n10 + n11)
    ll_free = float(xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11))
    ll_nominal = float(xlogy(n00 + n10, 1.0 - p) + xlogy(n01 + n11, p))
    lr_ind, lr_cc = float(_lr_independence(n00, n01, n10, n11)), max(0.0, -2.0 * (ll_nominal - ll_free))
    out.update(pi01=pi01, pi11=pi11, lr_ind=lr_ind, p_value=float(chdtrc(1, lr_ind)), lr_cc=lr_cc,
               p_value_cc=float(chdtrc(2, lr_cc)), testable=True)
    if n_perm > 0 and hits.size <= _MC_INDEPENDENCE_MAX_N:
        out["mc_p_value"] = _independence_mc(hits, lr_ind, n_perm, np.random.default_rng(seed))
    return out


def interval_coverage(y: Iterable[float], lo: Iterable[float], hi: Iterable[float], nominal: float, *,
                      n_perm: int = 999, seed: int = 0) -> dict:
    """Empirical coverage of prediction intervals [lo_t, hi_t] against a nominal level, with two backtests.

    ``nominal`` is the claimed COVERAGE (0.9 for a 90% interval); the nominal violation rate is
    p = 1 - nominal.  A violation is y_t outside the closed interval.  With x violations in n:

    * Kupiec unconditional coverage: LR_uc = -2 [ ln(p^x (1-p)^(n-x)) - ln(pi^x (1-pi)^(n-x)) ], pi = x/n,
      referred to chi-square(1).  ``exact_p_value`` is the exact two-sided binomial test of the same
      hypothesis; prefer it when the expected number of violations n*p is small.
    * Christoffersen independence (needs time order): from the counts n_ij of a violation state i
      followed by state j, pi01 = n01/(n00+n01), pi11 = n11/(n10+n11), pi = (n01+n11)/(n-1);
      LR_ind = -2 [ ln L(pi) - ln L(pi01, pi11) ], chi-square(1) (``p_value``).  It detects violations
      that cluster.  The chi-square approximation is poor when few violations follow violations
      (about n p^2 are expected): in simulation it rejected 8% of the time at the 5% level with 2.5
      expected.  ``mc_p_value`` is the finite-sample alternative: the same statistic referred to
      ``n_perm`` seeded random placements of the x violations among the n periods, which is exactly
      what independence implies given x; p = (1 + #{LR* >= LR}) / (n_perm + 1).  It is skipped
      (None) for n above 50,000 or when n_perm is 0.
      ``lr_cc`` is the joint conditional-coverage statistic -2 [ ln L(p) - ln L(pi01, pi11) ] on the same
      n-1 transitions, chi-square(2).  When no violation (or no non-violation) has a successor the
      test is undefined and ``testable`` is False.

    All of these assume violations are independent under the null, which holds for one-step
    forecasts; multi-step intervals produce dependent violations and the tests then over-reject.
    Also reported: violations below and above the interval and the mean width.
    Sources: Kupiec (1995), J. Derivatives 3(2); Christoffersen (1998), Int. Economic Review 39(4);
    the Monte Carlo p-value follows Christoffersen & Pelletier (2004) and Dufour (2006).
    """
    yv, lv, hv = sc.as_array(y), sc.as_array(lo), sc.as_array(hi)
    if not (yv.shape == lv.shape == hv.shape):
        raise ValueError("y, lo and hi must have the same length")
    nominal = float(nominal)
    if not 0.0 < nominal < 1.0:
        raise ValueError("nominal coverage must lie strictly between 0 and 1")
    if np.any(lv > hv):
        raise ValueError("lo must not exceed hi")
    n_perm = _positive_int(n_perm, "n_perm", 0)
    below, above = yv < lv, yv > hv
    hits = (below | above).astype(int)
    n, x = int(hits.size), int(hits.sum())
    p = 1.0 - nominal
    out: dict[str, Any] = {
        "n": n, "covered": n - x, "violations": x, "coverage": (n - x) / n, "nominal": nominal, "coverage_gap": (n - x) / n - nominal,
        "below": int(below.sum()), "above": int(above.sum()), "mean_width": float(np.mean(hv - lv)),
        "kupiec": _kupiec(n, x, p), "christoffersen": _christoffersen(hits, p, n_perm, seed), "warnings": [],
    }
    if n * p < 5.0:
        out["warnings"].append(f"only {n * p:.1f} violations are expected at this sample size: the chi-square p-values are rough, "
                               "read the exact binomial p-value")
    if n * p * p < 5.0 and out["christoffersen"]["testable"]:
        out["warnings"].append(f"only {n * p * p:.1f} consecutive violations are expected: read the independence test's mc_p_value, "
                               "not its chi-square p-value")
    return out


# ---------------------------------------------------------------------- conformal


def _conformal_rank(n: int, alpha: Any) -> tuple[Fraction, int]:
    a = _exact_fraction(alpha)
    return a, math.ceil((n + 1) * (1 - a))


def split_conformal_radius(cal_residuals: Iterable[float], alpha: float) -> float:
    """Split-conformal interval half-width: the k-th smallest |residual| with k = ceil((n + 1)(1 - alpha)).

    ``cal_residuals`` are y - yhat on n calibration points the model was NOT fitted on (absolute
    values are taken).  The interval yhat +- radius then covers a new exchangeable point with
    probability at least 1 - alpha, and at most 1 - alpha + 1/(n + 1) when scores are distinct;
    for continuous scores coverage is exactly k/(n + 1).  If k > n there are too few calibration
    points for this alpha and the radius is +inf (the honest answer, not an error).

    k is computed in exact rational arithmetic from the decimal the caller typed: in floating point
    ceil((24 + 1)(1 - 0.44)) is 15, not 14.  ``np.quantile(method='higher')`` at level k/n is also
    off by one.  For adaptive use (``aci_step``) alpha <= 0 returns +inf (cover everything) and
    alpha >= 1 returns -inf (cover nothing).
    Source: Angelopoulos & Bates (2021), arXiv:2107.07511, Section 1 (Theorem 1, due to Vovk, Gammerman
    & Saunders) and Appendix D for the proof and the upper bound.
    """
    scores = np.sort(np.abs(sc.as_array(cal_residuals)))
    n = scores.size
    a, k = _conformal_rank(n, alpha)
    if a <= 0:
        return float("inf")
    if a >= 1:
        return float("-inf")
    return float("inf") if k > n else float(scores[k - 1])


def _betabinomial_pmf(n: int, a: float, b: float) -> np.ndarray:
    """P(X = j), j = 0..n, for X | q ~ Binomial(n, q), q ~ Beta(a, b):  C(n, j) B(j + a, n - j + b) / B(a, b)."""
    j = np.arange(n + 1)
    pmf = np.exp(_log_binomial_coefficients(n) + betaln(j + a, n - j + b) - betaln(a, b))
    return pmf / pmf.sum()


def conformal_coverage_check(cal_residuals: Iterable[float], test_residuals: Iterable[float], alpha: float,
                             band: float = 0.99) -> dict:
    """Does a split-conformal interval deliver its guarantee on fresh points?

    The radius is computed from ``cal_residuals`` (``split_conformal_radius``) and applied to
    ``test_residuals``; ``coverage`` is the share of test points with |residual| <= radius.

    What to compare it with.  For exchangeable continuous scores, with k = ceil((n + 1)(1 - alpha)):
    * averaged over calibration sets, coverage is exactly k/(n + 1), inside [1 - alpha, 1 - alpha + 1/(n + 1)];
    * GIVEN the calibration set, coverage is random: it is Beta(k, n + 1 - k) distributed, so the
      number covered out of n_test fresh points is BetaBinomial(n_test, k, n + 1 - k).
    ``band_count`` is the central ``band`` (default 99%) interval of that count and ``within_band``
    says whether the observed count lies in it; ``p_value`` is the two-sided tail probability
    min(1, 2 min(P(X <= covered), P(X >= covered))).  A count below the band means the guarantee
    failed, which under the method's assumptions points to calibration and test data that are not
    exchangeable (shift, leakage in calibration, time dependence).  A count above it means the
    intervals are wider than they need to be on this data, also a sign of shift.

    An infinite radius (k > n) covers everything; that is reported with ``infinite_radius: True``.
    Source: Angelopoulos & Bates (2021), arXiv:2107.07511, Section 3.2 (coverage given the calibration
    set is Beta(n + 1 - l, l) with l = floor((n + 1) alpha), a result they credit to Vovk) and 3.3.
    """
    cal, test = np.abs(sc.as_array(cal_residuals)), np.abs(sc.as_array(test_residuals))
    band = float(band)
    if not 0.0 < band < 1.0:
        raise ValueError("band must lie strictly between 0 and 1")
    n, n_test = int(cal.size), int(test.size)
    a, k = _conformal_rank(n, alpha)
    if not 0 < a < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    radius = split_conformal_radius(cal, alpha)
    covered = int(np.sum(test <= radius))
    out: dict[str, Any] = {
        "n_cal": n, "n_test": n_test, "alpha": float(a), "k": int(k), "radius": radius, "covered": covered,
        "coverage": covered / n_test, "guarantee_lower": float(1 - a), "guarantee_upper": float(1 - a + Fraction(1, n + 1)),
        "expected_coverage": min(1.0, k / (n + 1)), "band_level": band, "infinite_radius": k > n,
    }
    if k > n:
        out.update(band_count=[n_test, n_test], band_coverage=[1.0, 1.0], within_band=True, p_value=1.0, status="PASS",
                   detail="the calibration set is too small for this alpha: the interval is infinite and covers trivially")
        return out
    pmf = _betabinomial_pmf(n_test, k, n + 1 - k)
    cdf = np.cumsum(pmf)
    tail = (1.0 - band) / 2.0
    lo = min(n_test, int(np.searchsorted(cdf, tail, side="left")))  # smallest count whose CDF reaches the tail level
    hi = min(n_test, int(np.searchsorted(cdf, 1.0 - tail, side="left")))
    p_value = float(min(1.0, 2.0 * min(pmf[: covered + 1].sum(), pmf[covered:].sum())))
    within = lo <= covered <= hi
    if within:
        detail = "coverage is consistent with the conformal guarantee"
    elif covered < lo:
        detail = "coverage is below what exchangeable data would give: the guarantee did not hold on these points"
    else:
        detail = "coverage is above what exchangeable data would give: the intervals are wider than this data needs"
    out.update(band_count=[lo, hi], band_coverage=[lo / n_test, hi / n_test], within_band=bool(within), p_value=p_value,
               status="PASS" if within else "FAIL", detail=detail)
    return out


def aci_step(alpha_t: float, target_alpha: float, covered: bool, gamma: float) -> float:
    """One update of adaptive conformal inference: alpha_{t+1} = alpha_t + gamma (target_alpha - err_t).

    err_t = 0 if the interval issued at level alpha_t covered the outcome, 1 if it missed.  A miss
    lowers alpha (wider intervals next time), a cover raises it.  alpha_t may leave [0, 1]: at or
    below 0 the next interval must be the whole line, at or above 1 the empty set
    (``split_conformal_radius`` returns +inf and -inf for those).  With that convention, for ANY
    sequence of outcomes
        | (1/T) sum_t err_t - target_alpha |  <=  (max(alpha_1, 1 - alpha_1) + gamma) / (T gamma),
    and exactly (1/T) sum err_t - target_alpha = (alpha_1 - alpha_{T+1}) / (T gamma).  It is a long-run
    frequency guarantee, not coverage conditional on anything.  A drifting alpha_t is itself a
    signal that the score distribution is shifting.
    Source: Gibbs & Candes (2021), arXiv:2106.00170, eq. 2 and Proposition 4.1.
    """
    gamma, target = float(gamma), float(target_alpha)
    if not gamma > 0.0:
        raise ValueError("gamma must be positive")
    if not 0.0 < target < 1.0:
        raise ValueError("target_alpha must lie strictly between 0 and 1")
    return float(alpha_t) + gamma * (target - (0.0 if covered else 1.0))


# ---------------------------------------------------------------------- splitters


def rolling_origin_splits(n: int, initial: int, horizon: int, step: int = 1, gap: int = 0,
                          max_train: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rolling-origin (walk-forward) evaluation folds for n time-ordered observations.

    Fold k (k = 0, 1, ...) has
        train = [start_k, end_k),   test = [end_k + gap, end_k + gap + horizon),   end_k = initial + k * step,
    with start_k = 0 (expanding window) or end_k - max_train (rolling window of at most ``max_train``).
    Only folds whose whole test block fits are produced, so every fold has the same test length and
    no fold ever trains on anything at or after its test block.

    Set ``gap`` to at least h - 1 for h-step-ahead targets, plus any look-ahead in the features or
    labels; and refit every transform, feature selector and tuner inside each training fold.
    Unlike scikit-learn's ``TimeSeriesSplit`` (which anchors test blocks to the end of the series and
    takes the gap out of the END of the training window), the training window here always ends at
    end_k and the gap pushes the test block later.

    Returns a list of (train_indices, test_indices) integer arrays.  Raises when no fold fits.
    Source: Tashman (2000), IJF 16(4); Hyndman & Athanasopoulos, FPP3 ch. 5.10.
    """
    n, initial, horizon, step = (_positive_int(v, name) for v, name in
                                 ((n, "n"), (initial, "initial"), (horizon, "horizon"), (step, "step")))
    gap = _positive_int(gap, "gap", 0)
    window = None if max_train is None else _positive_int(max_train, "max_train")
    folds = []
    end = initial
    while end + gap + horizon <= n:
        start = 0 if window is None else max(0, end - window)
        folds.append((np.arange(start, end), np.arange(end + gap, end + gap + horizon)))
        end += step
    if not folds:
        raise ValueError(f"no complete fold fits: initial + gap + horizon = {initial + gap + horizon} exceeds n = {n}")
    return folds


def blocked_kfold(n: int, k: int, gap: int = 0, embargo: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold cross-validation with CONTIGUOUS, unshuffled test blocks and a purged margin around each.

    The n time-ordered observations are cut into k consecutive blocks (the first n mod k blocks get
    one extra observation, as in scikit-learn's ``KFold``).  For the fold whose test block is [t0, t1):
        train = [0, t0 - gap)  union  [t1 + gap + embargo, n)
    ``gap`` observations are dropped on BOTH sides (set it to the label horizon: an observation
    whose label window overlaps the test block must not be trained on) and ``embargo`` more after
    the block (for features that look back into it).

    Unlike ``rolling_origin_splits`` this trains on data from AFTER the test block.  That is
    defensible only when what matters is serial dependence in the errors, not non-stationarity or a
    model that must be causal; when in doubt use the rolling origin.
    Returns a list of (train_indices, test_indices).  Raises when a fold would have no training data.
    Source: Bergmeir & Benitez (2012); the purge-and-embargo scheme follows Lopez de Prado (2018), ch. 7.
    """
    n, k = _positive_int(n, "n"), _positive_int(k, "k", 2)
    gap, embargo = _positive_int(gap, "gap", 0), _positive_int(embargo, "embargo", 0)
    if k > n:
        raise ValueError("k cannot exceed n")
    folds = []
    t0 = 0
    for f in range(k):
        t1 = t0 + n // k + (1 if f < n % k else 0)
        train = np.concatenate([np.arange(0, max(0, t0 - gap)), np.arange(min(n, t1 + gap + embargo), n)])
        if train.size == 0:
            raise ValueError(f"fold {f} has no training data left after the gap and embargo")
        folds.append((train, np.arange(t0, t1)))
        t0 = t1
    return folds


def group_kfold(groups: Iterable[Any], k: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """K folds in which no group appears on both sides: every observation of a group shares one test fold.

    Use it whenever observations share an entity (a patient, a store, a series, a question template):
    with ordinary K-fold the model is tested on entities it has already seen and the score is inflated.

    Groups are shuffled with ``seed``, then dealt largest first to whichever fold currently holds the
    fewest observations, so fold sizes are balanced and the assignment is reproducible.  Returns a
    list of (train_indices, test_indices); the group sets of the two sides are disjoint by
    construction.  Raises when there are fewer distinct groups than folds.
    """
    labels = np.asarray(list(groups))
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("groups must be a non-empty 1-D sequence of labels")
    k = _positive_int(k, "k", 2)
    _, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    if counts.size < k:
        raise ValueError(f"only {counts.size} distinct groups for {k} folds")
    order = np.random.default_rng(seed).permutation(counts.size)
    order = order[np.argsort(-counts[order], kind="stable")]
    fold_of = np.empty(counts.size, dtype=int)
    load = np.zeros(k)
    for g in order:
        f = int(np.argmin(load))
        fold_of[g] = f
        load[f] += counts[g]
    assigned = fold_of[inv]
    return [(np.flatnonzero(assigned != f), np.flatnonzero(assigned == f)) for f in range(k)]


# ----------------------------------------------------------------- leakage checks


def _as_table(table: Any) -> tuple[np.ndarray, bool]:
    """(2-D array, is_numeric).  A table that is not all numbers is kept as Python objects so floats stay floats."""
    try:
        arr, numeric = np.asarray(table, dtype=float), True
    except (TypeError, ValueError):
        try:
            arr, numeric = np.asarray(table, dtype=object), False
        except ValueError:
            raise ValueError("a table must be rectangular") from None
    if arr.ndim == 1:
        if not numeric and any(isinstance(v, (list, tuple, np.ndarray)) for v in arr):
            raise ValueError("a table must be rectangular")
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("a table must be 1-D or 2-D")
    return arr, numeric


def _row_keys(arr: np.ndarray, numeric: bool, decimals: int | None) -> list:
    """One hashable key per row; equal keys mean equal rows (NaN equals NaN, -0.0 equals 0.0)."""
    if numeric:
        num = arr if decimals is None else np.round(arr, decimals)
        num = np.ascontiguousarray(np.where(np.isnan(num), np.nan, num + 0.0))  # one NaN bit pattern, no negative zero
        return [row.tobytes() for row in num]

    def norm(v: Any) -> Any:
        if isinstance(v, float):
            if math.isnan(v):
                return "nan"
            return (round(v, decimals) if decimals is not None else v) + 0.0
        return v

    return [tuple(norm(v) for v in row) for row in arr.tolist()]


def _overlap(keys_a: list, keys_b: list) -> list[int]:
    seen = set(keys_a)
    return [i for i, key in enumerate(keys_b) if key in seen]


def duplicate_rows(a: Any, b: Any, decimals: int | None = None) -> dict:
    """Rows of table ``b`` (say, the test set) that also occur in table ``a`` (the training set).

    A test row that is also a training row is not a test: it measures memory.  ``exact`` counts rows
    of ``b`` whose every column equals some row of ``a`` (NaN matches NaN, -0.0 matches 0.0, integer
    and float columns compare by value).  With ``decimals`` the comparison is repeated after
    rounding every float to that many decimals (``rounded``), which catches near-duplicates produced
    by re-export or re-scaling; without it ``rounded`` is None.  ``within_a`` and ``within_b`` count
    rows that repeat an earlier row of the same table.

    ``status`` is FAIL if any exact duplicate crosses the tables, WARN if only rounded ones do, PASS
    otherwise.  A FAIL is not always a leak (genuinely repeated measurements exist) but it must be
    explained.  This is exact matching; it does not find duplicates that differ in one column.
    Source: Kapoor & Narayanan (2023), "Leakage and the reproducibility crisis", leakage type L1.4.
    """
    if decimals is not None:
        decimals = _positive_int(decimals, "decimals", 0)
    (ta, numeric_a), (tb, numeric_b) = _as_table(a), _as_table(b)
    if tb.shape[0] == 0:
        raise ValueError("table b is empty")
    if ta.shape[0] and ta.shape[1] != tb.shape[1]:
        raise ValueError("the two tables must have the same number of columns")
    numeric = numeric_a and numeric_b
    if not numeric:  # compare both as Python objects, so that 3 and 3.0 still match
        ta, tb = ta.astype(object), tb.astype(object)
    ka, kb = _row_keys(ta, numeric, None), _row_keys(tb, numeric, None)
    exact = _overlap(ka, kb)
    out: dict[str, Any] = {
        "n_a": len(ka), "n_b": len(kb), "exact": len(exact), "exact_share": len(exact) / len(kb), "exact_rows_b": exact[:20],
        "decimals": decimals, "rounded": None, "rounded_share": None, "rounded_rows_b": None,
        "within_a": len(ka) - len(set(ka)), "within_b": len(kb) - len(set(kb)),
    }
    near: list[int] = []
    if decimals is not None:
        near = _overlap(_row_keys(ta, numeric, decimals), _row_keys(tb, numeric, decimals))
        out.update(rounded=len(near), rounded_share=len(near) / len(kb), rounded_rows_b=near[:20])
    out["status"] = "FAIL" if exact else ("WARN" if near else "PASS")
    return out


def _as_times(values: Iterable[Any], name: str) -> tuple[np.ndarray, str]:
    arr = (values if isinstance(values, np.ndarray) else np.asarray(list(values))).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if arr.dtype.kind in "iuf":
        if not np.all(np.isfinite(arr.astype(float))):
            raise ValueError(f"{name} contains NaN or inf")
        return arr.astype(float), "number"
    if arr.dtype.kind != "M":
        try:
            arr = np.asarray([np.datetime64(str(v)) for v in arr.tolist()])
        except ValueError:
            raise ValueError(f"{name} must be numbers, numpy datetimes or ISO-8601 strings") from None
    arr = arr.astype("datetime64[ns]")
    if np.any(np.isnat(arr)):
        raise ValueError(f"{name} contains a missing time")
    return arr, "datetime"


def temporal_order_check(train_times: Iterable[Any], test_times: Iterable[Any], min_gap: float | None = None) -> dict:
    """Is every training observation strictly earlier than every test observation?

    ``train_times`` and ``test_times`` are the times at which each row's information was complete
    (for a row with an h-step label, the time its label is known), as numbers, numpy datetimes or
    ISO-8601 strings.  The check passes only if max(train) < min(test).  It reports how many
    training rows are at or after the first test time and how many test rows are at or before the
    last training time, which is what an auditor needs to locate the offending rows.

    ``min_gap`` additionally requires min(test) - max(train) >= min_gap (in the units of the
    numbers, or in seconds for datetimes): use it to enforce a purge for overlapping labels.

    ``status`` is PASS or FAIL.  A PASS says the split is ordered; it says nothing about features
    that were computed with future data, which only an as-of audit of each feature can show.
    Source: Kapoor & Narayanan (2023), leakage type L3.1 (temporal leakage).
    """
    tr, kind_tr = _as_times(train_times, "train_times")
    te, kind_te = _as_times(test_times, "test_times")
    if kind_tr != kind_te:
        raise ValueError("train_times and test_times must be the same kind of time (both numbers or both dates)")
    train_max, test_min = tr.max(), te.min()
    late = int(np.sum(tr >= test_min))
    early = int(np.sum(te <= train_max))
    if kind_tr == "datetime":
        gap = float((test_min - train_max) / np.timedelta64(1, "ns")) / 1e9
        shown = (str(np.datetime_as_string(train_max, unit="s")), str(np.datetime_as_string(test_min, unit="s")))
    else:
        gap = float(test_min - train_max)
        shown = (float(train_max), float(test_min))
    ordered = bool(train_max < test_min)
    gap_ok = True if min_gap is None else bool(gap >= float(min_gap))
    if not ordered:
        detail = (f"{late} training row(s) are at or after the first test time and {early} test row(s) are at or before "
                  "the last training time")
    elif not gap_ok:
        detail = f"the split is ordered but the gap {gap:g} is smaller than the required {float(min_gap):g}"
    else:
        detail = "every training time is strictly before every test time"
    return {"ok": ordered and gap_ok, "status": "PASS" if ordered and gap_ok else "FAIL", "ordered": ordered,
            "train_max": shown[0], "test_min": shown[1], "gap": gap, "min_gap": None if min_gap is None else float(min_gap),
            "n_train": int(tr.size), "n_test": int(te.size), "train_at_or_after_test_start": late,
            "test_at_or_before_train_end": early, "detail": detail}


def _auc(x: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random positive has a larger x than a random negative (ties count half): Mann-Whitney U / (n1 n0)."""
    n1 = int(positive.sum())
    n0 = int(positive.size - n1)
    ranks = sps.rankdata(x)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def feature_target_scan(X: Any, y: Iterable[float], names: Sequence[str] | None = None, corr_threshold: float = 0.95,
                        auc_threshold: float = 0.95) -> dict:
    """Flag features whose association with the target is implausibly strong (candidate label proxies).

    For each column of ``X`` (n x p), on the rows where both it and ``y`` are finite:
    * ``pearson``: the linear correlation with y;
    * ``spearman``: the correlation of ranks (any monotone relation);
    * ``auc``, when y takes exactly two values: the probability that a row of the larger class has a
      larger feature value than a row of the smaller class; ``separation`` = max(auc, 1 - auc).
    A feature is flagged when |pearson| or |spearman| exceeds ``corr_threshold`` or the separation
    exceeds ``auc_threshold``, and also when it equals the target on every row.

    The thresholds (0.95) are rules of thumb, not tests: in most real problems no single raw
    feature explains 90% of the target's variance, so one that does is usually the label in
    disguise (an id that encodes the class, a post-outcome field, the target lagged by zero).  A
    flag is a question to answer, not a verdict; legitimate exceptions exist (a persistent series'
    own last value).  The scan is blind to non-monotone and to multi-feature leaks; use
    ``target_shuffle_test`` for those.

    Returns one record per feature sorted by strength, the ``flagged`` names, and ``status`` WARN or PASS.
    Source: Kaufman et al. (2012), "Leakage in data mining"; Kapoor & Narayanan (2023), leakage type L2.
    """
    Xa = np.asarray(X, dtype=float)
    if Xa.ndim == 1:
        Xa = Xa.reshape(-1, 1)
    if Xa.ndim != 2:
        raise ValueError("X must be 1-D or 2-D")
    yv = np.asarray(list(y) if not isinstance(y, np.ndarray) else y, dtype=float).ravel()
    n, p = Xa.shape
    if yv.size != n:
        raise ValueError("X and y must have the same number of rows")
    if names is None:
        names = [f"x{j}" for j in range(p)]
    if len(names) != p:
        raise ValueError("names must have one entry per column of X")
    y_ok = np.isfinite(yv)
    levels = np.unique(yv[y_ok])
    binary = levels.size == 2
    records = []
    for j in range(p):
        x = Xa[:, j]
        ok = y_ok & np.isfinite(x)
        rec: dict[str, Any] = {"name": str(names[j]), "index": j, "n": int(ok.sum()), "pearson": None, "spearman": None,
                               "auc": None, "separation": None, "strength": 0.0, "flag": False, "reasons": []}
        xs, ys = x[ok], yv[ok]
        if xs.size >= 3 and np.ptp(xs) > 0.0 and np.ptp(ys) > 0.0:
            rec["pearson"] = float(np.corrcoef(xs, ys)[0, 1])
            rec["spearman"] = float(np.corrcoef(sps.rankdata(xs), sps.rankdata(ys))[0, 1])
            strength = max(abs(rec["pearson"]), abs(rec["spearman"]))
            if abs(rec["pearson"]) > corr_threshold:
                rec["reasons"].append(f"|pearson| = {abs(rec['pearson']):.3f} > {corr_threshold:g}")
            if abs(rec["spearman"]) > corr_threshold:
                rec["reasons"].append(f"|spearman| = {abs(rec['spearman']):.3f} > {corr_threshold:g}")
            if binary and np.unique(ys).size == 2:
                rec["auc"] = _auc(xs, ys == levels[1])
                rec["separation"] = max(rec["auc"], 1.0 - rec["auc"])
                strength = max(strength, 2.0 * rec["separation"] - 1.0)
                if rec["separation"] > auc_threshold:
                    rec["reasons"].append(f"separates the two classes with AUC {rec['separation']:.3f} > {auc_threshold:g}")
            if np.array_equal(xs, ys):
                rec["reasons"].append("identical to the target on every row")
            rec["strength"] = float(strength)
        rec["flag"] = bool(rec["reasons"])
        records.append(rec)
    records.sort(key=lambda r: (-r["strength"], r["index"]))
    flagged = [r["name"] for r in records if r["flag"]]
    return {"n": int(n), "p": int(p), "binary_target": bool(binary), "corr_threshold": float(corr_threshold),
            "auc_threshold": float(auc_threshold), "features": records, "flagged": flagged,
            "status": "WARN" if flagged else "PASS",
            "note": "thresholds are rules of thumb; a flag asks for an explanation, it is not proof of leakage"}


_REPAIRINGS = 8


def _scored(pred: np.ndarray) -> np.ndarray:
    if pred.dtype.kind != "f":
        return np.ones(pred.shape[0], dtype=bool)
    return np.isfinite(pred) if pred.ndim == 1 else np.all(np.isfinite(pred.reshape(pred.shape[0], -1)), axis=1)


def target_shuffle_test(fit_predict: Callable[[Any, np.ndarray], Any], X: Any, y: Iterable[Any],
                        score: Callable[[np.ndarray, np.ndarray], float], n_perm: int = 20, seed: int = 0,
                        alpha: float = 0.05, leak_alpha: float = 0.01) -> dict:
    """Does the WHOLE pipeline still "predict" a target that has been shuffled?  The closest thing to a proof check for leakage.

    ``fit_predict(X, y)`` must run the entire pipeline exactly as it was run for the claim
    (preprocessing, feature selection, tuning, its own internal train/test or cross-validation
    protocol) and return one out-of-sample prediction per row of ``y``, with NaN for rows it never
    predicts.  ``score(y_true, y_pred)`` is higher-is-better.

    The target is permuted at the raw-data level, BEFORE the pipeline sees it, ``n_perm`` times.
    A shuffled target is independent of X, so an honest pipeline cannot predict it.  Two questions:

    1. Is the real score real?  p_value = (C + 1) / (n_perm + 1), C = #{shuffled score >= real score}
       (Ojala & Garriga 2010; needs n_perm >= 19 to reach 0.05).
    2. Does the pipeline beat chance on a shuffled target?  For each shuffled run the SAME
       predictions are also scored against a random re-pairing of the SAME targets (the mean of 8
       re-pairings): that is what chance looks like for those predictions and that metric, whatever
       the class balance or scale.  ``shuffled_minus_chance`` is the mean gap over the runs and
       ``leak_p_value`` its one-sided t-test (n_perm - 1 df).  An honest pipeline has a gap of zero
       or slightly below; a positive, significant gap means information about held-out targets
       reached the predictions (preprocessing or feature selection fitted on all rows, a target
       encoding, duplicates across folds).

    ``status``: FAIL when leak_p_value < ``leak_alpha`` with a positive gap; otherwise WARN when the
    real score is not distinguishable from shuffled scores (p_value > ``alpha``); otherwise PASS.

    Limits: the shuffle assumes exchangeable rows.  For time series or grouped data the p-value of
    question 1 is too small (dependence is destroyed along with the signal); question 2 remains a
    valid leak detector.  The test cannot see leakage that lives in X alone (a feature that encodes
    the label): ``feature_target_scan`` and ``duplicate_rows`` cover that.
    Sources: Ojala & Garriga (2010), JMLR 11; Kapoor & Narayanan (2023); scikit-learn ``permutation_test_score``.
    """
    yv = np.asarray(list(y) if not isinstance(y, np.ndarray) else y)
    n = yv.shape[0]
    n_perm = _positive_int(n_perm, "n_perm", 2)
    if n < 4:
        raise ValueError("at least 4 rows are needed")
    rng = np.random.default_rng(seed)

    def run(target: np.ndarray) -> tuple[float, float]:
        pred = np.asarray(fit_predict(X, target))
        if pred.ndim == 0 or pred.shape[0] != n:
            raise ValueError("fit_predict must return one prediction per row (NaN for rows it does not predict)")
        keep = _scored(pred)
        if int(keep.sum()) < 2:
            raise ValueError("fit_predict returned fewer than 2 usable predictions")
        truth, guess = target[keep], pred[keep]
        achieved = float(score(truth, guess))
        chance = float(np.mean([float(score(truth[rng.permutation(truth.shape[0])], guess)) for _ in range(_REPAIRINGS)]))
        return achieved, chance

    real, real_chance = run(yv)
    shuffled, chance = [], []
    for _ in range(n_perm):
        s, c = run(yv[rng.permutation(n)])
        shuffled.append(s)
        chance.append(c)
    shuffled_a, chance_a = np.asarray(shuffled), np.asarray(chance)
    if not (np.isfinite(real) and np.all(np.isfinite(shuffled_a)) and np.all(np.isfinite(chance_a))):
        raise ValueError("score returned a non-finite value")
    p_value = float((np.sum(shuffled_a >= real) + 1.0) / (n_perm + 1.0))
    gap = shuffled_a - chance_a
    gap_mean, gap_sd = float(gap.mean()), float(gap.std(ddof=1))
    if gap_sd > 0.0:
        leak_t = gap_mean / (gap_sd / math.sqrt(n_perm))
        leak_p = _p_value(leak_t, n_perm - 1, "greater")
    else:
        leak_t = math.copysign(float("inf"), gap_mean) if gap_mean != 0.0 else 0.0
        leak_p = 0.0 if gap_mean > 0.0 else 1.0
    leak = bool(gap_mean > 0.0 and leak_p < leak_alpha)
    signal = bool(p_value <= alpha)
    if leak:
        status, detail = "FAIL", ("the pipeline scores above chance on shuffled targets: information about held-out targets "
                                  "reaches its predictions")
    elif not signal:
        status, detail = "WARN", "the real score is not distinguishable from scores on shuffled targets"
    else:
        status, detail = "PASS", "the real score stands out from the shuffled runs, and the shuffled runs sit at chance"
    return {
        "real_score": real, "real_chance": real_chance, "real_minus_chance": real - real_chance,
        "shuffled_scores": [float(v) for v in shuffled_a], "shuffled_mean": float(shuffled_a.mean()),
        "chance_mean": float(chance_a.mean()), "shuffled_minus_chance": gap_mean, "p_value": p_value,
        "leak_t": float(leak_t) if math.isfinite(leak_t) else None, "leak_p_value": leak_p, "leak_suspected": leak,
        "signal_detected": signal, "n_perm": int(n_perm), "alpha": float(alpha), "leak_alpha": float(leak_alpha),
        "status": status, "detail": detail,
    }


def _psi_rows(pooled: np.ndarray, reference: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PSI for each row of ``reference``, a boolean matrix saying which entries of the SORTED ``pooled`` values play
    the reference sample (every row selects the same number); the rest play the new sample.

    Per row: edges are the i/bins quantiles of the reference values (linear interpolation at (n-1)q, numpy's
    default); bins are [edge_{i-1}, edge_i) with open ends; shares are floored at 1e-4.  Repeated edges leave empty
    bins, which contribute nothing.  Returns (psi, edges, reference shares, new-sample shares).
    """
    rows, total = reference.shape
    n = int(reference[0].sum())
    m = total - n
    h = (n - 1) * np.arange(1, bins) / bins
    lo = np.floor(h).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    where = np.nonzero(reference)[1].reshape(rows, n)  # positions of the reference values, ascending within a row
    low, high = pooled[where[:, lo]], pooled[where[:, hi]]
    edges = low + (h - lo) * (high - low)
    below = np.searchsorted(pooled, edges.ravel(), side="left").reshape(rows, bins - 1)  # pooled values under each edge
    running = np.concatenate([np.zeros((rows, 1), dtype=np.int64), np.cumsum(reference, axis=1, dtype=np.int64)], axis=1)
    ref_below = np.take_along_axis(running, below, axis=1)
    share_e = np.diff(ref_below, axis=1, prepend=0, append=n) / n
    share_a = np.diff(below - ref_below, axis=1, prepend=0, append=m) / m
    floor_e, floor_a = np.maximum(share_e, 1e-4), np.maximum(share_a, 1e-4)
    return np.sum((floor_a - floor_e) * np.log(floor_a / floor_e), axis=1), edges, share_e, share_a


_PSI_CHI2_MIN_PER_BIN = 30.0
_PSI_PERMUTATION_MAX_N = 20_000


def population_stability_index(expected: Iterable[float], actual: Iterable[float], bins: int = 10, *,
                               n_perm: int = 999, seed: int = 0) -> dict:
    """Population stability index between a reference sample (``expected``, e.g. training) and a new one (``actual``).

        PSI = sum_i (a_i - e_i) ln(a_i / e_i)

    over bins whose edges are the i/bins quantiles of ``expected`` (the outer bins are open-ended;
    repeated edges are merged, so discrete data gives fewer bins).  e_i and a_i are the shares of
    each sample in bin i, floored at 1e-4 so that an empty bin gives a large finite term instead of
    infinity.  PSI is the symmetrised Kullback-Leibler divergence of the binned distributions:
    0 means identical shares.

    Reading it.  The folklore bands (below 0.10 stable, 0.10-0.25 moderate, above 0.25 major shift;
    reported as ``band``) ignore sample size and have no statistical basis.  With no shift at all,
    PSI / (1/N + 1/M) is approximately chi-square with (bins - 1) degrees of freedom (N, M the two
    sample sizes), so its expected value is about (bins - 1)(1/N + 1/M), reported as
    ``expected_under_no_shift``: two samples of 50 with 10 bins average more than 0.36, a "major
    shift" by the folklore, with no shift at all.

    ``p_value`` tests "no shift".  With at least 30 observations per bin in the smaller sample it
    uses the chi-square reference (simulated size 4.7-5.5% at the 5% level).  Below that the
    chi-square is too liberal (7-9% at 10 per bin, 24% at 5 per bin), so the p-value comes from
    ``n_perm`` seeded random relabellings of the pooled data instead:
    p = (1 + #{PSI* >= PSI}) / (n_perm + 1), which is exact for independent observations.
    ``p_value_method`` says which was used.  (The permutation is skipped for pooled samples above
    20,000 or n_perm = 0; the chi-square p-value is then reported with ``p_value_reliable: False``.)
    Both assume independent observations within each sample; autocorrelated series reject too often.

    Returns ``psi``, the per-bin shares, the p-value (None when the reference sample has a single
    value) and ``band``.  Source: the index is credit-scoring practice (Siddiqi 2006); the
    chi-square reference is Yurdakul (2018), "Statistical properties of population stability index".
    """
    e, a = sc.as_array(expected), sc.as_array(actual)
    bins = _positive_int(bins, "bins", 2)
    n_perm = _positive_int(n_perm, "n_perm", 0)
    n, m = int(e.size), int(a.size)
    order = np.argsort(np.concatenate([e, a]), kind="stable")
    pooled = np.concatenate([e, a])[order]
    psi_row, edge_row, share_e_row, share_a_row = _psi_rows(pooled, (order < n)[None, :], bins)
    psi, edges, share_e, share_a = float(psi_row[0]), edge_row[0], share_e_row[0], share_a_row[0]
    real = np.concatenate([[True], edges[1:] > edges[:-1], [True]])  # a bin between two equal edges is not a bin
    used = int(np.sum(real & (share_e > 0.0)))
    scale = 1.0 / n + 1.0 / m
    p_value, method, reliable = None, None, None
    if used > 1:
        reliable = min(n, m) / used >= _PSI_CHI2_MIN_PER_BIN
        if reliable or n_perm == 0 or n + m > _PSI_PERMUTATION_MAX_N:
            p_value, method = float(chdtrc(used - 1, max(psi, 0.0) / scale)), "chi-square"
        else:
            rng = np.random.default_rng(seed)
            chunk = max(1, min(n_perm, 1_000_000 // (n + m)))
            count = done = 0
            while done < n_perm:
                c = min(chunk, n_perm - done)
                count += int(np.sum(_psi_rows(pooled, _random_subsets(c, n + m, n, rng), bins)[0] >= psi - 1e-12))
                done += c
            p_value, method, reliable = float((count + 1.0) / (n_perm + 1.0)), "permutation", True
    bounds = [None] + [float(v) for v in edges] + [None]
    floor_e, floor_a = np.maximum(share_e, 1e-4), np.maximum(share_a, 1e-4)
    terms = (floor_a - floor_e) * np.log(floor_a / floor_e)
    return {
        "psi": psi, "n_expected": n, "n_actual": m, "bins_requested": bins, "bins_used": used,
        "bins": [{"lo": bounds[i], "hi": bounds[i + 1], "expected": float(share_e[i]), "actual": float(share_a[i]),
                  "term": float(terms[i])} for i in range(bins) if real[i]],
        "expected_under_no_shift": float((used - 1) * scale) if used > 1 else None,
        "p_value": p_value, "p_value_method": method, "p_value_reliable": reliable,
        "band": "stable" if psi < 0.10 else ("moderate" if psi < 0.25 else "major"),
        "note": "the 0.10 / 0.25 bands are folklore; judge the shift by p_value and by the size of psi together",
    }


def ks_shift(a: Iterable[float], b: Iterable[float]) -> dict:
    """Two-sample Kolmogorov-Smirnov test that samples ``a`` and ``b`` come from the same distribution.

    statistic D = sup_x |F_a(x) - F_b(x)| (the largest gap between the two empirical CDFs), with the
    two-sided p-value from ``scipy.stats.ks_2samp`` (exact for small samples, asymptotic otherwise).
    Use it per feature, train against test, to detect covariate shift.  It assumes independent
    observations within each sample (autocorrelated series reject too often) and continuous data
    (with many ties it is conservative).  With large samples it flags shifts too small to matter:
    read D, not only p.  Remember the multiple testing when scanning many features (``stats_core.holm``).
    """
    av, bv = sc.as_array(a), sc.as_array(b)
    res = sps.ks_2samp(av, bv)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n_a": int(av.size), "n_b": int(bv.size)}


# ------------------------------------------------------------- certificate profile


def _sign_test(wins: int, losses: int) -> float:
    """Exact one-sided sign test: P(at least ``wins`` successes in wins + losses fair coin flips).  Ties are left out."""
    n = wins + losses
    logpmf = _log_binomial_coefficients(n) - n * math.log(2.0)
    return float(min(1.0, np.exp(logpmf[wins:]).sum()))


def _float_vector(x: Any) -> np.ndarray | None:
    if x is None:
        return None
    try:
        return np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
    except (TypeError, ValueError):
        return None


def _paired_summary(d: np.ndarray, h: int) -> dict:
    """Mean gain of a gain series d (higher is better) with its HLN-DM standard error, t and one-sided p."""
    res = dm_test(-d, np.zeros(d.size), h=h, alternative="less")
    out = {"n": int(d.size), "mean_gain": float(d.mean()), "se": None, "t": None, "p_one_sided": None, "valid": bool(res["valid"])}
    if res["valid"]:
        out.update(se=res["se"], t=-res["statistic"], p_one_sided=res["p_value"])
    return out


def _halves(d: np.ndarray, h: int) -> dict | None:
    n = d.size
    if n < 4:
        return None
    first, second = _paired_summary(d[: n // 2], min(h, max(1, n // 2 - 1))), _paired_summary(d[n // 2 :], min(h, max(1, n - n // 2 - 1)))
    out: dict[str, Any] = {"first": first, "second": second, "difference": second["mean_gain"] - first["mean_gain"],
                           "same_sign": bool(first["mean_gain"] * second["mean_gain"] > 0.0),
                           "both_positive": bool(first["mean_gain"] > 0.0 and second["mean_gain"] > 0.0), "difference_z": None}
    if first["se"] and second["se"]:
        out["difference_z"] = out["difference"] / math.sqrt(first["se"] ** 2 + second["se"] ** 2)
    return out


def _cluster_section(d: np.ndarray, clusters: Any, keep: np.ndarray, n_raw: int, warnings: list[str]) -> dict | None:
    try:
        labels = np.asarray([str(c) for c in clusters])
    except TypeError:
        warnings.append("The cluster labels could not be read, so stability across clusters was not assessed.")
        return None
    if labels.size != n_raw:
        warnings.append(f"There are {labels.size} cluster labels for {n_raw} units, so stability across clusters was not assessed.")
        return None
    labels = labels[keep]
    names, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    G = int(names.size)
    sums = np.bincount(inv, weights=d, minlength=G)
    gains = sums / counts
    out: dict[str, Any] = {
        "n_clusters": G, "positive": int(np.sum(gains > 0.0)), "negative": int(np.sum(gains < 0.0)),
        "share_positive": float(np.mean(gains > 0.0)), "min_gain": float(gains.min()), "max_gain": float(gains.max()),
        "largest_cluster_share": float(counts.max() / d.size), "se": None, "t": None, "df": None, "p_one_sided": None,
        "leave_one_out_min_gain": None, "leave_one_out_worst": None,
        "cluster_gains": {str(names[i]): float(gains[i]) for i in np.argsort(-counts, kind="stable")[:50]},
    }
    if G < 2:
        warnings.append("All units are in one cluster, so a cluster-robust test is impossible.")
        return out
    with np.errstate(over="ignore", invalid="ignore"):
        mean, se, df = sc.mean_se(d, "cluster", None, labels)
    out.update(se=float(se), df=float(df))
    if math.isfinite(se) and se > 0.0:
        t = mean / se
        out.update(t=float(t), p_one_sided=_p_value(t, df, "greater"))
    loo = (d.sum() - sums) / (d.size - counts)
    worst = int(np.argmin(loo))
    out.update(leave_one_out_min_gain=float(loo[worst]), leave_one_out_worst=str(names[worst]))
    if G < 5:
        warnings.append(f"Only {G} clusters: the cluster-robust test has {G - 1} degrees of freedom and little power.")
    if mean > 0.0 and loo[worst] <= 0.0:
        warnings.append(f"Without cluster '{names[worst]}' the mean gain is not positive: the result depends on one cluster.")
    return out


_MCS_MAX_TRIALS = 300


def _champion_column(champion_trial: Any, names: list[str] | None, n_trials: int, warnings: list[str]) -> int | None:
    if names is not None and str(champion_trial) in names:
        return names.index(str(champion_trial))
    try:
        col = _positive_int(champion_trial, "champion_trial", 0)
    except ValueError:
        col = n_trials
    if col >= n_trials:
        warnings.append(f"champion_trial={champion_trial!r} is not a column of the trial matrix, so the champion's place in the "
                        "model confidence set is not reported.")
        return None
    return col


def _mcs_section(trial_matrix: Any, champion: np.ndarray | None, champion_trial: Any, warnings: list[str]) -> dict | None:
    names = None
    if isinstance(trial_matrix, tuple) and len(trial_matrix) == 3:  # Ledger.trial_matrix returns (cand_ids, unit_ids, matrix)
        names, trial_matrix = [str(v) for v in trial_matrix[0]], trial_matrix[2]
    try:
        M = np.asarray(trial_matrix, dtype=float)
    except (TypeError, ValueError):
        warnings.append("The trial matrix could not be read, so no model confidence set was computed.")
        return None
    if names is not None and (M.ndim != 2 or len(names) != M.shape[1]):
        names = None
    if M.ndim != 2 or M.shape[0] < 8 or M.shape[1] < 2:
        warnings.append("The trial matrix needs at least 8 units (rows) and 2 trials (columns) for a model confidence set; none was computed.")
        return None
    good = np.all(np.isfinite(M), axis=1)
    if int(good.sum()) < 8:
        warnings.append("Fewer than 8 units have a finite score for every trial, so no model confidence set was computed.")
        return None
    dropped_rows = int((~good).sum())
    n_all = int(M.shape[1])
    champion_col = None
    if champion_trial is not None:
        champion_col = _champion_column(champion_trial, names, n_all, warnings)
    elif champion is not None and champion.size == M.shape[0]:  # same units: the champion is the column equal to its scores
        match = np.flatnonzero(np.all(np.isclose(M[good], champion[good, None], rtol=1e-12, atol=1e-12), axis=0))
        champion_col = int(match[0]) if match.size else None
    M = M[good]
    cols = np.arange(n_all)
    if n_all > _MCS_MAX_TRIALS:
        best_first = np.argsort(-M.mean(axis=0), kind="stable")[:_MCS_MAX_TRIALS]
        if champion_col is not None and champion_col not in best_first:
            best_first[-1] = champion_col
        cols = np.sort(best_first)
        warnings.append(f"The model confidence set was computed over the {_MCS_MAX_TRIALS} trials with the best mean score "
                        f"out of {n_all}; the rest were not examined.")
    res = model_confidence_set(-M[:, cols], alpha=0.10, B=1000, block=None, statistic="Tmax", seed=0)
    included = [int(cols[i]) for i in res["included"]]
    pvalues = {str(int(cols[i])): float(p) for i, p in enumerate(res["pvalues"])}
    best = int(cols[int(np.argmin(res["mean_losses"]))])
    out = {
        "n_units": int(M.shape[0]), "n_trials": n_all, "n_examined": int(cols.size), "alpha": 0.10, "confidence": 0.90,
        "statistic": res["statistic"], "B": res["B"], "block": res["block"], "included": included, "n_included": len(included),
        "included_names": None if names is None else [names[i] for i in included],
        "pvalues": pvalues, "best_trial": best, "champion_column": champion_col,
        "champion_in_set": None if champion_col is None else bool(champion_col in included), "dropped_units": dropped_rows,
    }
    if len(included) > 1:
        warnings.append(f"The 90% model confidence set holds {len(included)} of the {int(cols.size)} trials examined: on the units "
                        "of the trial matrix the best trial cannot be told apart from the others in the set.")
    if champion_col is not None and champion_col not in included:
        warnings.append("The champion is not in the 90% model confidence set of the trials: at least one other trial is "
                        "significantly better on the units of the trial matrix.")
    return out


def _paired_profile(champion_unit_scores: Any, baseline_unit_scores: Any, h: Any, clusters: Any, out: dict,
                    warnings: list[str]) -> None:
    try:
        horizon = _horizon(h)
    except ValueError:
        horizon = 1
        warnings.append(f"The horizon h={h!r} is not a positive integer; h=1 was used.")
    out["h"] = horizon
    c, b = _float_vector(champion_unit_scores), _float_vector(baseline_unit_scores)
    if c is None or b is None or c.size == 0 or b.size == 0:
        warnings.append("Unit scores are missing or unreadable for the champion or the baseline, so no comparison was made.")
        return
    if c.size != b.size:
        warnings.append(f"The champion has {c.size} unit scores and the baseline {b.size}: they were not scored on the same "
                        "units, so no paired comparison was made.")
        return
    with np.errstate(over="ignore", invalid="ignore"):
        keep = np.isfinite(c) & np.isfinite(b) & np.isfinite(c - b)
    if not keep.all():
        warnings.append(f"{int((~keep).sum())} unit(s) with a missing or infinite score were left out.")
    cs, bs = c[keep], b[keep]
    n = int(cs.size)
    out["n_units"] = n
    if n == 0:
        warnings.append("No unit has a finite score for both the champion and the baseline.")
        return
    d = cs - bs
    wins, losses = int(np.sum(d > 0.0)), int(np.sum(d < 0.0))
    out.update(champion_mean=float(cs.mean()), baseline_mean=float(bs.mean()), mean_gain=float(d.mean()),
               median_gain=float(np.median(d)), wins=wins, losses=losses, ties=n - wins - losses,
               win_rate=wins / (wins + losses) if wins + losses else None,
               sign_test_p=_sign_test(wins, losses) if wins + losses else None)

    if np.all(cs <= 0.0) and np.all(bs <= 0.0) and bs.mean() < 0.0:
        out["relative_skill"] = float(1.0 - cs.mean() / bs.mean())
    else:
        out["relative_skill_note"] = ("relative skill (1 - champion loss / baseline loss) needs unit scores that are negative "
                                      "losses with a positive baseline loss; these are not")

    if n < 2:
        warnings.append("Fewer than two paired units: no standard error or test is possible.")
        return
    out["ok"] = True
    if n < 30:
        warnings.append(f"Only {n} paired units: the test can detect only large gains.")

    dm = dm_test(-cs, -bs, h=min(horizon, n - 1) if horizon >= n else horizon, alternative="less")
    if horizon >= n:
        warnings.append(f"The horizon h={horizon} is not smaller than the number of units; h={dm['h']} was used.")
    out["dm"] = dm
    ewc = dm.get("ewc") or {}
    if dm["valid"]:
        se, t = dm["se"], -dm["statistic"]
        crit = float(stdtrit(n - 1, 0.975))
        out.update(gain_se=se, gain_t=t, gain_df=n - 1, gain_p_one_sided=dm["p_value"],
                   gain_ci95=[float(d.mean() - crit * se), float(d.mean() + crit * se)])
        if dm["lrv_fragile"]:
            extra = f" The autocorrelation-robust EWC test gives one-sided p = {ewc['p_value']:.3g}." if ewc.get("valid") else ""
            warnings.append("The long-run variance behind the Diebold-Mariano statistic is close to zero, which inflates it; "
                            "do not rely on its p-value." + extra)
    else:
        extra = f" The autocorrelation-robust EWC test gives one-sided p = {ewc['p_value']:.3g}." if ewc.get("valid") else ""
        warnings.append(f"The Diebold-Mariano test could not be computed: {dm.get('reason', 'unknown reason')}." + extra)

    gain = float(d.mean())
    p_one = out.get("gain_p_one_sided")
    if gain <= 0.0:
        warnings.append("The champion does not beat the baseline on these units: the mean gain is not positive.")
    elif p_one is not None and p_one > 0.05:
        warnings.append(f"The mean gain is positive but could be noise (one-sided p = {p_one:.3g}).")
    if gain > 0.0 and wins < losses:
        warnings.append(f"The champion wins on {wins} units and loses on {losses}: the mean gain comes from a minority of large wins.")

    # Trimming both tails equally leaves the mean of symmetric noise where it was, so a sign change here means the
    # gain lives in a few extreme units.  (Dropping only the largest gains would lower any noisy mean and prove nothing.)
    tail = max(1, -(-n // 20))  # ceil(n / 20) in integer arithmetic
    if n - 2 * tail >= 1:
        trimmed = float(np.sort(d)[tail : n - tail].mean())
        out["trimmed_gain"] = {"dropped_each_tail": tail, "mean_gain": trimmed}
        if gain > 0.0 and trimmed <= 0.0:
            warnings.append(f"Setting aside the {tail} largest and the {tail} smallest gains (5% at each end), the mean gain is "
                            "not positive: the result comes from a few extreme units.")

    with np.errstate(over="ignore", invalid="ignore"):
        gam = _autocovariances(d, 1) if n >= 3 else None
    if gam and all(math.isfinite(g) for g in gam) and not _no_variation(d, gam[0]):
        rho = gam[1] / gam[0]
        out["lag1_autocorrelation"] = float(rho)
        if horizon == 1 and rho * math.sqrt(n) > 2.5758293035489004:
            extra = f" (EWC one-sided p = {ewc['p_value']:.3g})" if ewc.get("valid") else ""
            warnings.append(f"The gains of neighbouring units are positively correlated (lag-1 autocorrelation {rho:.2f}): a test "
                            f"with h=1 understates the uncertainty; prefer the autocorrelation-robust EWC result{extra}.")

    out["halves"] = _halves(d, horizon)
    hv = out["halves"]
    if hv is not None:
        if not hv["same_sign"]:
            warnings.append(f"The gain changes sign between the first and second half of the units "
                            f"({hv['first']['mean_gain']:.4g} then {hv['second']['mean_gain']:.4g}): it is not stable.")
        elif hv["difference_z"] is not None and abs(hv["difference_z"]) > 2.5758293035489004:
            warnings.append(f"The gain differs between the two halves by more than sampling noise explains "
                            f"({hv['first']['mean_gain']:.4g} then {hv['second']['mean_gain']:.4g}).")

    if clusters is not None:
        out["clusters"] = _cluster_section(d, clusters, keep, int(c.size), warnings)
        cl = out["clusters"]
        if cl and cl.get("p_one_sided") is not None and p_one is not None and p_one <= 0.05 < cl["p_one_sided"]:
            warnings.append(f"Allowing for dependence within clusters the gain is not significant (clustered one-sided "
                            f"p = {cl['p_one_sided']:.3g}), although the unit-level test is: units in a cluster move together.")

    if p_one is not None:
        lo, hi = out["gain_ci95"]
        out["summary"] = (f"Champion minus baseline: mean gain {gain:.6g} per unit over {n} units (95% CI {lo:.6g} to {hi:.6g}; "
                          f"one-sided p = {p_one:.3g}, Diebold-Mariano with the HLN correction, h={dm['h']}); "
                          f"wins/losses/ties {wins}/{losses}/{n - wins - losses}.")
    else:
        out["summary"] = (f"Champion minus baseline: mean gain {gain:.6g} per unit over {n} units; no valid test statistic; "
                          f"wins/losses/ties {wins}/{losses}/{n - wins - losses}.")


def certificate_profile(champion_unit_scores: Any, baseline_unit_scores: Any, h: int = 1, clusters: Any = None,
                        trial_matrix: Any = None, *, champion_trial: Any = None) -> dict:
    """The predictive-domain block of the final certificate: one JSON-safe dict, and it never raises.

    Inputs are the champion's and the baseline's per-unit scores on the vault, HIGHER is better
    (negative losses), on the same units in the same (time) order.  ``h`` is the forecast horizon
    of the units (it sets the autocorrelation allowance of the paired test).  ``clusters`` is an
    optional label per unit (series, entity, time block).

    ``trial_matrix`` is an optional units x trials array of higher-is-better scores of every
    candidate tried, on whatever split they were all scored on (usually the selection split, so its
    units need not be the vault's).  The ``(cand_ids, unit_ids, matrix)`` tuple that
    ``Ledger.trial_matrix`` returns is accepted as is.  ``champion_trial`` names the champion's
    column (an index, or a candidate id when the tuple is given); without it the champion is
    identified only if a column equals its unit scores.

    Reported:
    * ``mean_gain`` = mean(champion - baseline) with ``gain_se``, ``gain_t``, ``gain_p_one_sided``
      (H1: the champion is better) and ``gain_ci95``, all from ``dm_test`` on the losses; the full
      test, including its EWC companion, is under ``dm`` (there a NEGATIVE statistic favours the champion);
    * ``relative_skill`` = 1 - champion loss / baseline loss, when the scores are negative losses;
    * ``wins`` / ``losses`` / ``ties`` with an exact one-sided sign test;
    * ``trimmed_gain``: the mean gain without the largest 5% and the smallest 5% of the unit gains;
    * ``lag1_autocorrelation`` of the gains;
    * ``halves``: the gain in the first and second half of the units and whether they agree;
    * ``clusters``: gains per cluster, a cluster-robust (CR1, t with G-1 df) test and a leave-one-cluster-out check;
    * ``mcs``: the 90% model confidence set over the trials (T_max, 1000 stationary-bootstrap
      resamples, seed 0), and whether the champion's column is in it when it can be identified;
    * ``warnings``: plain-language statements of everything that weakens the headline;
    * ``summary``: one sentence.

    ``ok`` is True when a paired comparison was possible (at least 2 paired units).  Thin or
    malformed input (missing scores, different lengths, NaN, a single unit, constant gains) yields a
    partial profile with warnings; any unexpected error is reported in ``warnings`` rather than raised,
    because a certificate must still be issued.  Non-finite numbers are written as None.
    """
    warnings: list[str] = []
    out: dict[str, Any] = {
        "profile": "predictive", "ok": False, "n_units": 0, "h": 1, "champion_mean": None, "baseline_mean": None,
        "mean_gain": None, "median_gain": None, "gain_se": None, "gain_t": None, "gain_df": None, "gain_p_one_sided": None,
        "gain_ci95": None, "dm": None, "relative_skill": None, "relative_skill_note": None, "wins": None, "losses": None,
        "ties": None, "win_rate": None, "sign_test_p": None, "trimmed_gain": None, "lag1_autocorrelation": None,
        "halves": None, "clusters": None, "mcs": None, "summary": None, "warnings": warnings,
    }
    try:
        _paired_profile(champion_unit_scores, baseline_unit_scores, h, clusters, out, warnings)
    except Exception as exc:  # a diagnostic that crashes must not stop the certificate from being issued
        warnings.append(f"The predictive profile could not be completed ({type(exc).__name__}: {exc}); what is shown is partial.")
    if trial_matrix is not None:
        try:
            out["mcs"] = _mcs_section(trial_matrix, _float_vector(champion_unit_scores), champion_trial, warnings)
        except Exception as exc:
            warnings.append(f"The model confidence set could not be computed ({type(exc).__name__}: {exc}).")
    return _jsonable(out)
