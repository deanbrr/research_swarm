"""Statistical primitives behind every release decision.

Only well-understood, citable procedures live here, because this module plays
the role a proof checker plays for mathematics: the exploratory half of the
swarm may be as noisy as it likes, as long as what it produces is judged by
something rigid.

Conventions
-----------
* A *unit* is the thing a paired comparison is paired on: a trading period, a
  forecast origin, a test instance, a cross-validation fold.
* Scores are always "higher is better".
* Dependence between units is the normal case (time series), so every test has
  an i.i.d. form, a HAC (Newey-West) form, a clustered form and a block
  bootstrap form.
* A paired test returns a dict.  When no test can be run (too few units or
  clusters, a constant series under a Sharpe test, a slice too short for its
  persistence under the bootstrap) it returns ``se`` = inf, ``z`` = 0,
  ``p_one_sided`` = 1 and a ``note``: a result that cannot pass, never a guess.
  A difference that is rounding noise is reported as ``delta`` = 0, ``p`` = 1.
* Guards are relative to the data (NOISE_REL), so no result depends on the
  unit the scores are expressed in.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Iterable, Sequence

import numpy as np

_NORM = NormalDist()
EULER_GAMMA = 0.5772156649015329

# sign_flip_test: a subset sum this close to zero, relative to sum(|d|), counts as a tie.
SIGN_FLIP_TIE_REL = 1e-12
SIGN_FLIP_TIE_DEN = 10**12
# expected_max_normal refuses a trial count above this.
EXPECTED_MAX_K_LIMIT = 1e9
# paired_mean_test(method="cluster"): fewer independent clusters than this cannot gate a release.
MIN_CLUSTERS = 8

# Noise floor of the paired tests.  Double precision carries about 16 digits; a series that reaches
# the gate through two different arithmetic paths (a rescaled book, a different summation order)
# can differ by 1e-13 of its size.  Anything below 1e-10 of the scale of the series it is computed
# from is therefore treated as rounding, not as a difference.  The scale is always that of the
# per-unit series being tested (see paired_mean_test, sharpe_diff_test, bootstrap_paired), never an
# absolute number, so the rule is unchanged when every score is multiplied by a constant.
NOISE_REL = 1e-10
# sharpe_diff_test only.  A Sharpe ratio is computed from standardised values (x - mean) / sd, and the
# rounding of x (about 1e-16 of its size) reaches them multiplied by C = rms(x) / sd(x).  For a series
# whose mean is thousands of times its sd that exceeds NOISE_REL, so the floor used there is
# max(NOISE_REL, SHARPE_ROUNDING * C).  Measured on 3,200 scaled copies with C from 1e2 to 1e9: the
# rounding in the influence difference was at most 4.5 * 2.2e-16 * C of the influence; 64 leaves a
# factor of 14.  The floor is above NOISE_REL only when C exceeds about 7,000.
SHARPE_ROUNDING = 64 * 2.220446049250313e-16

# Persistence-aware EWC (see ewc_terms): the number of cosine terms is cut until the long-run
# variance of an AR(1) with the estimated coefficient would be under-estimated by at most this
# share; what remains is corrected for.
EWC_SHORTFALL = 0.2
EWC_MIN_TERMS = 2      # the floor of the rule of thumb itself (ewc_dof never returns less)
# Persistence-aware block bootstrap (see block_for_persistence, bootstrap_paired).
BLOCK_SHORTFALL = 0.2      # the block is lengthened until an AR(1) loses at most this share of its variance
BLOCK_MAX_FRACTION = 0.25  # but not beyond n/4, which leaves 4 blocks
BLOCK_MIN_RATIO = 0.5      # if even that block loses more than half the variance: no test


# ------------------------------------------------------------------ distributions


_SQRT2 = math.sqrt(2.0)


def norm_cdf(x: float) -> float:
    """Standard normal distribution function, from the complementary error function.

    Relative accuracy is that of ``math.erfc`` in both tails (about 1e-15 down to 1e-300), where
    the textbook ``0.5 * (1 + erf)`` form loses every digit below about 1e-16.
    """
    return 0.5 * math.erfc(-float(x) / _SQRT2)


def norm_sf(x: float) -> float:
    """Upper tail of the standard normal, ``0.5 * erfc(x / sqrt 2)``: accurate to about 1e-300."""
    return 0.5 * math.erfc(float(x) / _SQRT2)


def norm_ppf(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    return _NORM.inv_cdf(float(p))


def t_sf(t: float, df: float) -> float:
    """Upper tail of Student's t; the normal tail when ``df`` is None, not positive or not finite.

    Every finite positive ``df`` goes to scipy, whose tail is accurate to its last digits for any
    ``df`` (checked against 40-digit arithmetic at t = 8 and 30 with df from 5 to 1e15).  An earlier
    version switched to the normal above df = 1e6, which is 22% low at t = 30.
    """
    if df is None or df <= 0 or not math.isfinite(df):
        return norm_sf(t)
    from scipy import stats  # local import keeps blackboard commands fast

    return float(stats.t.sf(t, df))


def z_to_alpha(z: float) -> float:
    return norm_sf(z)


# ------------------------------------------------------------------------ helpers


def as_array(x: Iterable[float]) -> np.ndarray:
    a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
    if a.size == 0:
        raise ValueError("empty series")
    if not np.all(np.isfinite(a)):
        raise ValueError("series contains NaN or inf")
    return a


def _rms(a: np.ndarray) -> float:
    """Root mean square of a series, computed so that very large values do not overflow."""
    top = float(np.max(np.abs(a)))
    if top == 0.0:
        return 0.0
    s = a / top
    return top * math.sqrt(float(s @ s) / a.size)


def _sd(a: np.ndarray, ddof: int = 0) -> float:
    """Standard deviation of a series, computed so that very large values do not overflow."""
    top = float(np.max(np.abs(a)))
    if top == 0.0 or a.size <= ddof:
        return 0.0
    return top * float((a / top).std(ddof=ddof))


def is_constant(x: Iterable[float]) -> bool:
    """True when a series does not vary beyond rounding: sd <= NOISE_REL * rms (or fewer than 2 points).

    An all-zero series is constant.  For a series with a non-zero mean the rule reads
    "|mean| / sd above about 1e10", far outside anything a real score series produces.
    """
    a = as_array(x)
    return a.size < 2 or _sd(a) <= NOISE_REL * _rms(a)


def persistence(x: Iterable[float]) -> tuple[float, float]:
    """Lag-1 autocorrelation of a series: (bias-corrected estimate, upper estimate).

    r1 = sum (x_t - m)(x_{t-1} - m) / sum (x_t - m)^2  is biased towards zero by about (1 + 3 rho)/n
    (Kendall 1954; Marriott & Pope 1954), so the estimate is  rho = (n r1 + 1) / (n - 3).  The upper
    estimate adds one standard error,  sqrt((1 - rho^2) / n):  the rules that use it (number of
    cosine terms, block length) fail on the unsafe side when persistence is under-estimated, and
    cost nothing when it is over-estimated at rho near 0.  Both values are limited to
    [-0.99, 0.995].  A series shorter than 8 points or constant gives (0, 0): nothing can be learnt.

    How good the estimate is (mean over 40,000 simulated AR(1) series): at rho = 0 it is within
    0.003 of 0 for every n from 8 up; at rho = 0.8 it is 0.59 at n = 8, 0.72 at n = 20, 0.78 at
    n = 60 and 0.80 at n = 250.  Below about 20 points it is mostly noise (standard error
    1/sqrt(n)), and so is everything built on it.

    What this does not see: dependence that is weak at lag 1 but long-lived (a persistent component
    buried in noise).  Its lag-1 autocorrelation understates its memory.
    """
    a = as_array(x)
    n = a.size
    if n < 8:
        return 0.0, 0.0
    c = a - a.mean()
    den = float(c @ c)
    if den <= 0.0 or is_constant(a):
        return 0.0, 0.0
    r1 = float(c[1:] @ c[:-1]) / den
    rho = min(0.99, max(-0.99, (n * r1 + 1.0) / (n - 3.0)))
    upper = min(0.995, max(-0.99, rho + math.sqrt(max(1.0 - rho * rho, 0.0) / n)))
    return rho, upper


def nw_lags(n: int) -> int:
    """Newey-West (1994) plug-in rule of thumb: floor(4 (n/100)^(2/9))."""
    return int(max(0, math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))


def bartlett_ratio(block: int, rho: float) -> float:
    """Expected block-bootstrap variance of a mean over the true one, for an AR(1) with coefficient rho.

    Blocks of length b weight the autocovariance at lag k by (1 - k/b), which for an AR(1) gives
    1 - 2 rho (1 - rho^b) / (b (1 - rho^2)).  1 for rho <= 0 (no shortfall is claimed there).  The
    further loss from centring on the sample mean, a factor (1 - b/n), is not included.
    """
    b = max(1, int(block))
    if rho <= 0.0:
        return 1.0
    return 1.0 - 2.0 * rho * (1.0 - rho**b) / (b * (1.0 - rho * rho))


def block_for_persistence(rho: float, shortfall: float | None = None) -> int:
    """Smallest block length whose AR(1) variance shortfall (see ``bartlett_ratio``) is at most ``shortfall``.

    About 2 rho / ((1 - rho^2) shortfall): with the default 0.2 that is 2.2 to 2.6 integrated
    autocorrelation times (1 + rho)/(1 - rho): 4 units for rho 0.3, 7 for 0.5, 23 for 0.8, 48 for 0.9.
    """
    beta = BLOCK_SHORTFALL if shortfall is None else float(shortfall)
    if not 0.0 < beta < 1.0:
        raise ValueError("shortfall must be strictly between 0 and 1")
    if not rho > 0.0:
        return 1
    rho = min(float(rho), 0.999)
    bound = int(math.ceil(2.0 * rho / ((1.0 - rho * rho) * beta)))  # the ratio is at least 1 - 2 rho/(b (1 - rho^2))
    b = np.arange(1, bound + 1)
    ok = 1.0 - 2.0 * rho * (1.0 - rho**b) / (b * (1.0 - rho * rho)) >= 1.0 - beta
    return int(np.argmax(ok)) + 1 if ok.any() else bound


def auto_block(n: int, min_block: int = 1, series: Iterable[float] | None = None) -> int:
    """Default block length for block bootstraps.

    Without ``series``: ceil(n^(1/3)), at least ``min_block``.  That rule does not grow with
    persistence, and a block bootstrap with blocks shorter than the memory of the data
    under-estimates the variance (measured: a "5%" paired test releases 10-20% of the time at
    lag-1 autocorrelation 0.5-0.8).

    With ``series`` (the series whose mean-like statistic is resampled, e.g. the paired
    differences): at least the rule above and at least ``block_for_persistence`` of the upper
    lag-1 autocorrelation estimate of the series (``persistence``), but never more than n // 4
    unless the n^(1/3) rule itself asks for more.  When the cap binds, the block is shorter than
    the persistence asks for: ``bartlett_ratio(block, rho)`` says how much of the variance such a
    block still loses, and ``bootstrap_paired`` corrects for it or, below one half, refuses.
    """
    base = int(max(min_block, math.ceil(n ** (1.0 / 3.0))))
    if series is None:
        return base
    a = as_array(series)
    if a.size != n:
        raise ValueError(f"series has {a.size} points but n = {n}")
    need = block_for_persistence(persistence(a)[1])
    return int(max(base, min(need, int(n * BLOCK_MAX_FRACTION))))


def hac_lrv(x: np.ndarray, lags: int | None = None) -> float:
    """Newey-West long-run variance of a scalar series (Bartlett kernel).

    LRV = g0 + 2 * sum_{k=1..L} (1 - k/(L+1)) g_k ,  g_k = (1/n) sum (x_t - m)(x_{t-k} - m)
    """
    x = as_array(x)
    n = x.size
    if n < 2:
        raise ValueError("a long-run variance needs at least 2 points; got 1")
    L = nw_lags(n) if lags is None else int(lags)
    L = max(0, min(L, n - 1))
    d = x - x.mean()
    lrv = float(d @ d) / n
    for k in range(1, L + 1):
        g = float(d[k:] @ d[:-k]) / n
        lrv += 2.0 * (1.0 - k / (L + 1.0)) * g
    return max(lrv, 0.0)


def ewc_dof(n: int) -> int:
    """Degrees of freedom of the EWC estimator: nu = floor(0.4 n^(2/3)), at least 2 (Lazarus et al. 2018)."""
    return int(max(2, math.floor(0.4 * n ** (2.0 / 3.0))))


def ewc_lrv(x: np.ndarray, nu: int | None = None) -> tuple[float, int]:
    """Equal-weighted cosine (EWC) long-run variance and its degrees of freedom.

    LRV = (1/nu) * sum_{j=1..nu} L_j^2 ,  L_j = sqrt(2/n) * sum_t (x_t - mean) cos(pi j (t - 1/2) / n)

    Lazarus, Lewis, Stock & Watson (2018) recommend it with Student-t(nu) critical values in place
    of the textbook Newey-West estimator, which rejects too often on autocorrelated data: a
    "5%" test can be a 9-18% test.  For a release gate that difference is the false-release rate.

    ``nu=None`` uses the rule of thumb ``ewc_dof(n)``; an explicit ``nu`` is used as given.  Either
    is limited to 1..n-1, because only n-1 cosine terms are independent of the mean.  This function
    does NOT adapt ``nu`` to the persistence of the series: with strong autocorrelation and few
    points the first ``nu`` ordinates are not flat and the result is too small.  ``mean_se`` and the
    paired tests choose ``nu`` with ``ewc_terms``, which does adapt.  Raises ``ValueError`` for a
    single point, which has no long-run variance.
    """
    x = as_array(x)
    n = x.size
    if n < 2:
        raise ValueError("a long-run variance needs at least 2 points; got 1")
    nu = int(max(1, min(ewc_dof(n) if nu is None else int(nu), n - 1)))
    d = x - x.mean()
    t = np.arange(1, n + 1) - 0.5
    j = np.arange(1, nu + 1)
    L = math.sqrt(2.0 / n) * (np.cos(math.pi * np.outer(j, t) / n) @ d)
    return float((L @ L) / nu), nu


def ewc_ar1_ratios(n: int, nu_max: int, rho: float) -> np.ndarray:
    """Expected EWC long-run variance over the true one for an AR(1), for 1..nu_max cosine terms.

    Exact for a stationary AR(1) with coefficient rho observed n times (no large-sample
    approximation).  With w_j = pi j / n and z = rho exp(i w_j),

        E[L_j^2] (1 - rho)^2 = (1 - rho)/(1 + rho) * [1 + 2 (Re S0 - Re S1 / n - Im S0 / (n sin w_j))]
        S0 = sum_{h=1}^{n-1} z^h = z (1 - z^(n-1)) / (1 - z)
        S1 = sum_{h=1}^{n-1} h z^h = z (1 - n z^(n-1) + (n-1) z^n) / (1 - z)^2

    which follows from  sum_t cos(w(t-1/2)) cos(w(t+h-1/2)) = ((n-h) cos(wh) - sin(wh)/sin(w)) / 2.
    Element nu-1 of the result is the mean of the first nu such terms.  The usual shortcut, the
    AR(1) spectrum (1-rho)^2 / (1 - 2 rho cos w_j + rho^2), ignores the last term in the bracket and
    is too optimistic on short persistent slices: 0.65 against the exact 0.51 for n = 60, nu = 2,
    rho = 0.9.  To first order in nu/n both are 1 - rho/(1-rho)^2 * pi^2 (nu+1)(2nu+1)/(6 n^2), the
    exact one minus a further (1+rho)/((1-rho) n) or so.  For rho <= 0 the result is all ones (no
    shortfall is claimed).
    """
    n, nu_max = int(n), int(nu_max)
    if n < 2 or not 1 <= nu_max <= n - 1:
        raise ValueError(f"need n >= 2 and 1 <= nu_max <= n - 1; got n = {n}, nu_max = {nu_max}")
    if not rho > 0.0:
        return np.ones(nu_max)
    rho = min(float(rho), 0.999)
    j = np.arange(1, nu_max + 1)
    w = math.pi * j / n
    z = rho * np.exp(1j * w)
    zn1 = z ** (n - 1)
    s0 = z * (1.0 - zn1) / (1.0 - z)
    s1 = z * (1.0 - n * zn1 + (n - 1) * zn1 * z) / (1.0 - z) ** 2
    terms = (1.0 - rho) / (1.0 + rho) * (1.0 + 2.0 * (s0.real - s1.real / n - s0.imag / (n * np.sin(w))))
    return np.cumsum(terms) / j


def ewc_terms(x: Iterable[float]) -> dict:
    """Number of cosine terms for the EWC estimator, adapted to the persistence of the series.

    Why.  The estimator averages the first nu cosine ordinates as if the spectrum were flat over
    them.  For a persistent series it is not, and the estimate is too small: for an AR(1) with
    coefficient 0.8 and the rule-of-thumb nu = floor(0.4 n^(2/3)) its expectation is 0.79 of the
    true long-run variance at n = 250 and 0.56 at n = 60 (``ewc_ar1_ratios``), and a nominal 5%
    test releases 7% and 9-11% of the time.

    Rule.  rho is the upper lag-1 estimate of ``persistence``.  nu is the largest value, not above
    the rule of thumb, whose AR(1) ratio is at least 1 - EWC_SHORTFALL (0.8); if none qualifies, nu
    is EWC_MIN_TERMS (2, the floor the rule of thumb itself uses; below it the t reference is a
    Cauchy and the test is nearly powerless).  The caller divides the long-run variance by
    ``ratio`` to remove what shortfall is left.  For rho <= 0 the rule of thumb is kept and
    ratio = 1 (the estimator errs on the safe side there).

    Returns {"nu", "nu_rule", "rho", "rho_upper", "ratio"}.

    What the correction is and is not.  It assumes AR(1)-shaped dependence.  While nu is above its
    floor it moves the variance by at most 20%.  At the floor (a slice too short for its
    persistence) ``ratio`` can be far below 1 and the standard error is then mostly an AR(1)
    extrapolation on the cautious side: with 8 units and an upper estimate of 0.95 the variance is
    multiplied by about 100, so only an overwhelming gain passes.  There is no hard refusal,
    because a hard one cannot tell 8 white-noise units with a chance autocorrelation of 0.3 (which
    occurs one time in ten) from a persistent series.

    Measured (one-sided 5% test of a mean, AR(1) null, 10,000 series a cell; rule of thumb ->
    this rule): coefficient 0.8: 0.093 -> 0.044 at n = 60, 0.066 -> 0.046 at n = 250, 0.060 -> 0.050
    at n = 1000; coefficient 0.9: 0.159 -> 0.044, 0.102 -> 0.051, 0.080 -> 0.046; coefficient 0 and
    0.5: unchanged to within 0.01; power at coefficient 0, n = 250, gain 0.2 sd: 0.914 -> 0.913.

    Not helped: a persistent component buried in noise, whose lag-1 autocorrelation understates its
    memory (an AR(1) with coefficient 0.9 plus white noise of equal variance still releases about
    10% of the time at n = 250), and series so short or so persistent that the lag-1 estimate is
    itself noise (0.05-0.08 for 8 to 12 units at coefficient 0.8-0.9, where the rule of thumb gave
    0.12-0.22; and on 8 to 12 white-noise units the test now needs a larger gain: power at a gain of
    6 standard errors is 0.73-0.87, where the rule of thumb had 0.97).

    Over-cautious: units with a short, finite memory but a high lag-1 autocorrelation, typically
    overlapping units (h-day forecasts from daily origins have lag-1 autocorrelation (h-1)/h and no
    memory beyond h-1).  They are treated as an AR(1) with that coefficient, whose long-run variance
    is about twice theirs, and a short slice of them ends at the floor of 2 terms.  Measured for a
    7-day overlap on 71 units: release rate under the null 0.063 -> 0.034, power for a gain of 4
    standard errors 0.98 -> 0.53 (on 250 units: 0.061 -> 0.042 and 0.985 -> 0.92).  From 71 units
    the two structures cannot be told apart, so the cautious reading is kept; a contract that knows
    its units overlap states it with an explicit number of terms (``gate.ewc_dof``), which is used
    as given and reproduces the rule-of-thumb numbers.
    """
    a = as_array(x)
    n = a.size
    if n < 2:
        raise ValueError("a long-run variance needs at least 2 points; got 1")
    nu_rule = int(max(1, min(ewc_dof(n), n - 1)))
    rho, upper = persistence(a)
    if upper <= 0.0:
        return {"nu": nu_rule, "nu_rule": nu_rule, "rho": rho, "rho_upper": upper, "ratio": 1.0}
    ratios = ewc_ar1_ratios(n, nu_rule, upper)
    ok = np.nonzero(ratios >= 1.0 - EWC_SHORTFALL)[0]
    nu = int(max(min(EWC_MIN_TERMS, nu_rule), int(ok[-1]) + 1 if ok.size else 0))
    return {"nu": nu, "nu_rule": nu_rule, "rho": rho, "rho_upper": upper, "ratio": float(ratios[nu - 1])}


def _ewc_se(a: np.ndarray, nu: int | None = None) -> tuple[float, float, str | None]:
    """(standard error of the mean, degrees of freedom, note) from the EWC long-run variance.

    An explicit ``nu`` (a contract's ``gate.ewc_dof``) is used as given, with no adaptation and no
    correction.  Otherwise ``ewc_terms`` chooses it and the variance is divided by its ``ratio``; the
    note says so whenever nu was cut or the variance moved by more than 5%.
    """
    n = a.size
    if nu is not None:
        lrv, k = ewc_lrv(a, nu)
        return math.sqrt(max(lrv, 0.0) / n), float(k), None
    plan = ewc_terms(a)
    lrv, k = ewc_lrv(a, plan["nu"])
    note = None
    if plan["nu"] < plan["nu_rule"] or plan["ratio"] < 0.95:
        note = (f"persistence allowed for (lag-1 autocorrelation about {plan['rho']:.2f}, taken as up to "
                f"{plan['rho_upper']:.2f}): {plan['nu']} cosine terms where the rule of thumb gives {plan['nu_rule']}, "
                f"long-run variance divided by {plan['ratio']:.3g}")
    return math.sqrt(max(lrv, 0.0) / plan["ratio"] / n), float(k), note


def t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t (the normal quantile when df is not finite)."""
    if df is None or df <= 0 or not math.isfinite(df) or df > 1e6:
        return norm_ppf(p)
    from scipy import stats

    return float(stats.t.ppf(p, df))


def critical_value(alpha: float, df: float | None) -> float:
    """One-sided critical value at level alpha for a statistic with the given degrees of freedom."""
    return t_ppf(1.0 - alpha, df if df is not None else float("inf"))


def hac_cov(Y: np.ndarray, lags: int | None = None) -> np.ndarray:
    """Multivariate Newey-West long-run covariance of the columns of ``Y`` (n x p), a p x p matrix.

    ``Y`` must be two-dimensional with at least 2 rows and finite entries; anything else raises
    ``ValueError``.  For one scalar series use ``hac_lrv``, which returns a number.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2:
        raise ValueError(f"Y must be a 2-d array (n rows x p series); got {Y.ndim} dimension(s). "
                         "For a single series use hac_lrv")
    if Y.shape[0] < 2 or Y.shape[1] < 1:
        raise ValueError(f"Y needs at least 2 rows and 1 column; got shape {Y.shape}")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains NaN or inf")
    n = Y.shape[0]
    L = nw_lags(n) if lags is None else int(lags)
    L = max(0, min(L, n - 1))
    D = Y - Y.mean(axis=0)
    S = D.T @ D / n
    for k in range(1, L + 1):
        G = D[k:].T @ D[:-k] / n
        S += (1.0 - k / (L + 1.0)) * (G + G.T)
    return S


# ----------------------------------------------------------------- mean inference


def _mean_se(a: np.ndarray, method: str, lags: int | None, clusters: Sequence | None,
             min_clusters: int = 2) -> tuple[float, float, float, str | None]:
    """(mean, standard error, degrees of freedom, note); see ``mean_se``."""
    n = a.size
    m = float(a.mean())
    if method == "iid":
        if n < 2:
            return m, float("inf"), 0.0, "fewer than 2 units: no test was run"
        return m, float(a.std(ddof=1) / math.sqrt(n)), float(n - 1), None
    if method == "ewc":
        if n < 8:
            return m, float("inf"), 0.0, "fewer than 8 units: no test was run"
        se, df, note = _ewc_se(a, lags)
        return m, se, df, note
    if method == "hac":
        if n < 3:
            return m, float("inf"), 0.0, "fewer than 3 units: no test was run"
        return m, math.sqrt(hac_lrv(a, lags) / n), float("inf"), None
    if method == "cluster":
        if clusters is None:
            raise ValueError("cluster method needs cluster labels")
        labels = np.asarray(list(clusters))
        if labels.shape[0] != n:
            raise ValueError("cluster labels must align with the series")
        _, inv = np.unique(labels, return_inverse=True)
        G = int(inv.max()) + 1
        need = max(2, int(min_clusters))
        if G < need:
            # t(G-1) with a cluster-robust variance is unreliable with very few clusters (two
            # clusters "pass" at p = 0.026 on t(1)).  No finite standard error is reported.
            return m, float("inf"), 0.0, (f"{G} clusters: cluster-robust inference needs at least {need} "
                                           "independent clusters. No test was run")
        sums = np.bincount(inv, weights=a - m, minlength=G)
        var = (G / (G - 1.0)) * float(sums @ sums) / (n * n)
        return m, math.sqrt(max(var, 0.0)), float(G - 1), None
    raise ValueError(f"unknown se method {method!r}")


def mean_se(
    x: Iterable[float],
    method: str = "iid",
    lags: int | None = None,
    clusters: Sequence | None = None,
    min_clusters: int = 2,
) -> tuple[float, float, float]:
    """(mean, standard error, degrees of freedom of the t reference) of a series.

    method:
      ``iid``      independent units; t(n-1)
      ``ewc``      dependent (time-ordered) units; EWC long-run variance, t(nu).  The default of the
                   gate.  With ``lags=None`` the number of cosine terms nu is chosen by ``ewc_terms``:
                   the rule of thumb floor(0.4 n^(2/3)), cut down when the series is persistent, and
                   the variance corrected for the shortfall that is left.  An explicit ``lags`` is
                   used as nu with no adaptation.
      ``hac``      Newey-West with a normal reference (df = inf).  Kept for comparison: it
                   over-rejects on autocorrelated data and should not gate a release.
      ``cluster``  units in independent groups; cluster-robust (CR1), t(G-1).  With fewer than
                   ``min_clusters`` groups no standard error is given.

    ``min_clusters`` defaults to 2, which makes this function a plain estimator: with 2 to 7 clusters
    it returns the CR1 standard error and G-1 degrees of freedom, and a t(G-1) p-value computed from
    them is NOT reliable (two clusters reach p = 0.026 on t(1) by chance far more often than 2.6% of
    the time when clusters differ in size or variance).  ``paired_mean_test``, which is what the
    release gate calls, passes MIN_CLUSTERS (8) and refuses to test below it.  A caller that turns
    this function's output into a decision should pass ``min_clusters=MIN_CLUSTERS`` too.

    The standard error is infinite and df is 0 when no test can be run: too few units (2 for iid,
    8 for ewc, 3 for hac) or fewer than ``min_clusters`` clusters.  Callers must treat that as
    "cannot pass", not as a small statistic.
    """
    m, se, df, _ = _mean_se(as_array(x), method, lags, clusters, min_clusters)
    return m, se, df


def paired_mean_test(
    challenger: Iterable[float],
    incumbent: Iterable[float],
    method: str = "ewc",
    lags: int | None = None,
    clusters: Sequence | None = None,
) -> dict:
    """One-sided test that mean(challenger - incumbent) > 0 on paired units.

    ``z`` is the studentised gain; ``p_one_sided`` is read from the t distribution with the
    method's degrees of freedom, so "1.645 standard errors" means 5% only when df is large.
    ``lags`` is the truncation lag for ``hac`` and the number of cosine terms for ``ewc``.

    Guards (each adds a ``note``; every number in the result is finite except ``se`` in case 1):

    1. No test could be run (an infinite standard error: too few units, or fewer than MIN_CLUSTERS
       (8) clusters): se inf, z 0, p 1.  Cannot pass.
    2. The differences are rounding noise: rms(d) <= NOISE_REL * S, where d = challenger -
       incumbent and S = max(rms(challenger), rms(incumbent)) is the scale of the scores the
       differences were computed from.  Reported as delta 0, se 0, z 0, p 1.  Without this rule
       delta and its standard error are both of order 1e-17 and their ratio is an arbitrary "z".
    3. Every unit differs by the same non-zero amount: sd(d) <= NOISE_REL * S but rms(d) is not.
       That is a certain gain or loss on this slice.  The standard error is set to the noise floor
       NOISE_REL * S / sqrt(n) rather than to the rounding residue of sd(d), so z is finite (at most
       about 2e10 sqrt(n)) and the sign of delta decides.
    A series whose scores span more than ten orders of magnitude can fall under rule 2 although its
    small units differ; that is a non-release, never a release.
    """
    c, b = as_array(challenger), as_array(incumbent)
    if c.shape != b.shape:
        raise ValueError("paired series must have the same length")
    d = c - b
    n = int(d.size)
    delta, se, df, note = _mean_se(d, method, lags, clusters, MIN_CLUSTERS)
    out = {
        "statistic": "paired_mean", "delta": delta, "se": se, "z": 0.0,
        "p_one_sided": 1.0, "df": (df if math.isfinite(df) else None),
        "n": n, "method": method,
        "challenger": float(c.mean()), "incumbent": float(b.mean()),
    }
    floor = NOISE_REL * max(_rms(c), _rms(b))
    if _rms(d) <= floor:
        out.update(delta=0.0, se=0.0, note="the two series are equal to within rounding "
                   f"(every difference below {NOISE_REL:g} of the size of the scores): no gain")
        return out
    if not math.isfinite(se):
        out["note"] = note or "no test was run"
        return out
    if float(d.std()) <= floor:
        se = max(se, floor / math.sqrt(n))
        note = ("every unit differs by the same amount (the spread of the differences is below "
                f"{NOISE_REL:g} of the size of the scores); the standard error is set to that rounding floor")
    z = _safe_ratio(delta, se)
    if not math.isfinite(z):
        out.update(se=float("inf"), note="the variance estimate is exactly zero although the differences vary: no test was run")
        return out
    out.update(se=se, z=z, p_one_sided=t_sf(z, df))
    if note:
        out["note"] = note
    return out


def _safe_ratio(delta: float, se: float) -> float:
    if se == 0.0 or not math.isfinite(se):
        if se == 0.0 and delta != 0.0:
            return math.copysign(float("inf"), delta)
        return 0.0
    return delta / se


# ------------------------------------------------------------------- Sharpe ratio


def sharpe(x: Iterable[float], periods_per_year: float = 1.0) -> float:
    """Sharpe ratio mean / sd (sample sd, n-1), times sqrt(periods_per_year).

    0.0 for an all-zero series (a flat book).  NaN for any other series that does not vary:
    fewer than 2 points, or sd <= NOISE_REL (1e-10) times its root mean square, which for a
    non-zero mean means a ratio above about 1e10 per period.  Such a series has no Sharpe ratio;
    dividing by the rounding residue of its sd used to give numbers like 7.6e7 or 4.6e15.
    """
    a = as_array(x)
    if not np.any(a):
        return 0.0
    if is_constant(a):
        return float("nan")
    return float(a.mean() / _sd(a, 1) * math.sqrt(periods_per_year))


def _sharpe_influence(a: np.ndarray) -> tuple[float, np.ndarray]:
    """(Sharpe ratio with the population sd, its influence series) of a series that varies.

    With z_t = (a_t - mean) / sd the influence of observation t on mean / sd is
    psi_t = z_t - (SR / 2)(z_t^2 - 1).  This is the gradient form of Ledoit & Wolf (2008),
    (g / v^1.5)(a_t - mu) - (mu / (2 v^1.5))(a_t^2 - g) with g = E[a^2] and v = g - mu^2, written
    in centred quantities: the same number, without the cancellation in g - mu^2 that destroys the
    variance of a series whose mean is large against its sd.
    """
    mu = float(a.mean())
    c = a - mu
    sd = _rms(c)
    z = c / sd
    sr = mu / sd
    return sr, z - 0.5 * sr * (z * z - 1.0)


def sharpe_diff_test(
    challenger: Iterable[float],
    incumbent: Iterable[float],
    lags: int | None = None,
    periods_per_year: float = 1.0,
    method: str = "ewc",
) -> dict:
    """Paired test that Sharpe(challenger) > Sharpe(incumbent), after Ledoit & Wolf (2008).

    Delta method on v = (mu_a, mu_b, g_a, g_b) with g = E[r^2]; the Sharpe uses the population
    variance g - mu^2.  The difference of Sharpe ratios is asymptotically the mean of the
    influence series  psi_t = psi_a,t - psi_b,t  (see ``_sharpe_influence``), so its standard error
    is a long-run variance of one scalar series.  Robust to fat tails, to autocorrelation, and to
    the correlation between the two return streams (which is what makes a paired test far more
    powerful than comparing two separate Sharpe ratios).

    method: ``ewc`` (default; t(nu) reference, nu chosen by ``ewc_terms`` unless ``lags`` gives
    it), ``hac`` (Newey-West, normal reference, as in the original paper; over-rejects under
    dependence) or ``iid`` (no dependence correction; t(n-1)).

    Guards (each adds a ``note``):

    1. Fewer than 8 units, or a constant series on either side (``is_constant``: sd below 1e-10 of
       its rms, which includes an all-zero series): no test, delta 0, se inf, z 0, p 1.  ``challenger`` / ``incumbent`` then hold ``sharpe()``
       of each series, which is NaN for a constant non-zero series.
    2. The difference is rounding noise: sqrt(delta^2 + var(psi)) <= F * P, where P is the larger
       rms of the two influence series psi_a, psi_b (the scale of the per-unit series whose
       difference is tested) and F = max(NOISE_REL, SHARPE_ROUNDING * C), C being the larger
       rms / sd of the two series.  F is NOISE_REL (1e-10) unless a series has a mean more than
       about 7,000 times its sd; beyond that the rounding of the series itself, magnified by C in
       the standardised values, is what sets the floor.  Reported as delta 0, se 0, z 0, p 1.  A
       challenger that is a positive multiple of the incumbent lands here: its Sharpe ratio is
       the same, and delta and its standard error are both rounding (of order 1e-17 for ordinary
       returns).
    3. The influence difference is noise but delta is not (possible only when both standardised
       series take the values +1 and -1 equally often): the delta method has no first-order
       variance to offer.  No test, se inf, p 1; delta is reported.
    """
    if method not in ("ewc", "hac", "iid"):
        raise ValueError(f"unknown method {method!r}")
    a, b = as_array(challenger), as_array(incumbent)
    if a.shape != b.shape:
        raise ValueError("paired series must have the same length")
    n = int(a.size)
    ann = math.sqrt(periods_per_year)
    out = {"statistic": "sharpe_diff", "delta": 0.0, "se": float("inf"), "z": 0.0, "p_one_sided": 1.0, "df": None,
           "n": n, "method": f"ledoit_wolf_{method}", "challenger": sharpe(a, periods_per_year),
           "incumbent": sharpe(b, periods_per_year)}
    if n < 8:
        out["note"] = "fewer than 8 units: no test was run"
        return out
    flat = [name for name, s in (("challenger", a), ("incumbent", b)) if is_constant(s)]
    if flat:
        out["note"] = (f"the {' and the '.join(flat)} series is constant (sd below {NOISE_REL:g} of its size), so it has no "
                       "Sharpe ratio to compare. No test was run")
        return out
    sr_a, psi_a = _sharpe_influence(a)
    sr_b, psi_b = _sharpe_influence(b)
    out.update(challenger=sr_a * ann, incumbent=sr_b * ann)
    psi = psi_a - psi_b  # influence series of the Sharpe difference (mean zero by construction)
    delta = sr_a - sr_b
    rel = max(NOISE_REL, SHARPE_ROUNDING * max(_rms(a) / _sd(a), _rms(b) / _sd(b)))
    floor = rel * max(_rms(psi_a), _rms(psi_b))
    spread = float(psi.std())
    if math.hypot(delta, spread) <= floor:
        out.update(se=0.0, note="the two Sharpe ratios are equal to within rounding (the per-unit influence of the "
                   f"difference is below {rel:.1g} of the influence of either series): no gain. A challenger that is "
                   "a multiple of the incumbent gives this")
        return out
    out["delta"] = delta * ann
    if spread <= floor:
        out["note"] = ("the Sharpe ratios differ but the per-unit influence of the difference is zero to within rounding: "
                       "the delta method has no variance to offer. No test was run")
        return out
    note = None
    if method == "ewc":
        se, df, note = _ewc_se(psi, lags)
        if not math.isfinite(se):
            out["note"] = note
            return out
    elif method == "hac":
        se, df = math.sqrt(hac_lrv(psi, lags) / n), float("inf")
    else:
        se, df = math.sqrt(float(psi @ psi) / n / n), float(n - 1)
    z = _safe_ratio(delta, se)
    if not math.isfinite(z):
        out["note"] = "the variance estimate is exactly zero although the influence series varies: no test was run"
        return out
    out.update(se=se * ann, z=z, p_one_sided=t_sf(z, df), df=(df if math.isfinite(df) else None))
    if note:
        out["note"] = note
    return out


# ---------------------------------------------------------------------- bootstrap


def block_indices(n: int, block: int, rng: np.random.Generator, kind: str = "circular") -> np.ndarray:
    """One resample of ``n`` positions built from blocks (circular or stationary).

    ``rng`` must be a ``numpy.random.Generator``.  A bare seed is refused (``ValueError``) instead of
    being turned into a generator, because a caller looping over resamples with the same seed would
    get the same resample every time.  ``block`` below 1 is read as 1 (independent draws).
    """
    if not isinstance(rng, np.random.Generator):
        raise ValueError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}; "
                         "build one once with numpy.random.default_rng(seed) and pass it to every call")
    if kind not in ("circular", "stationary"):
        raise ValueError(f"unknown bootstrap kind {kind!r}")
    try:
        n, block = int(n), int(block)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("n and block must be whole numbers") from None
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    block = max(1, block)
    if block == 1:
        return rng.integers(0, n, size=n)
    if kind == "circular":
        k = int(math.ceil(n / block))
        starts = rng.integers(0, n, size=k)
        idx = (starts[:, None] + np.arange(block)[None, :]) % n
        return idx.ravel()[:n]
    # stationary, Politis & Romano (1994): geometric block lengths, mean = block
    p = 1.0 / block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(0, n)
    jumps = rng.random(n) < p
    fresh = rng.integers(0, n, size=n)
    for t in range(1, n):
        idx[t] = fresh[t] if jumps[t] else (idx[t - 1] + 1) % n
    return idx


def _block_variance_facts(n: int, block: int, rho: float, kind: str) -> tuple[float, float, float]:
    """(centring factor, AR(1) ratio, degrees of freedom) of the block-bootstrap variance of a mean.

    The bootstrap variance of a mean is a kernel estimate of the long-run variance: weights
    (1 - k/b) for circular blocks of length b, about (1 - 1/b)^k for the stationary bootstrap.
    Three things separate it from the truth, and each is stated here so that the caller can undo it:

    * centring on the sample mean removes a share (sum of the weights)/n of the variance:
      factor 1 - b/n (circular; exact for independent data) or 1 - (2b - 1)/n (stationary);
    * the weights cut off autocovariance: for an AR(1) the expected estimate is ``ratio`` times the
      truth (``bartlett_ratio`` for circular; (1 + q rho)(1 - rho) / ((1 - q rho)(1 + rho)) with
      q = 1 - 1/b for stationary); 1 for rho <= 0;
    * it is itself a noisy estimate with about n / (b * integral of the squared kernel) degrees of
      freedom: 1.5 n/b (circular), n/b (stationary), at most n - 1.  A percentile p-value ignores
      this in the same way a normal reference ignores the degrees of freedom of a t statistic.
    """
    b = max(1, int(block))
    if b == 1:
        return 1.0 - 1.0 / n, bartlett_ratio(1, rho), float(max(n - 1, 1))
    if kind == "stationary":
        q = 1.0 - 1.0 / b
        ratio = 1.0 if rho <= 0.0 else (1.0 + q * rho) * (1.0 - rho) / ((1.0 - q * rho) * (1.0 + rho))
        return 1.0 - (2.0 * b - 1.0) / n, ratio, float(min(n - 1, n / b))
    return 1.0 - b / n, bartlett_ratio(b, rho), float(min(n - 1, 1.5 * n / b))


def bootstrap_paired(
    challenger: Iterable[float],
    incumbent: Iterable[float],
    metric: Callable[[np.ndarray], float],
    B: int = 2000,
    block: int | None = None,
    seed: int = 12345,
    kind: str = "circular",
) -> dict:
    """Paired block bootstrap of metric(challenger) - metric(incumbent).

    The same resampled positions are used for both series, so their dependence is preserved.

    Block length.  ``block=None``: ``auto_block(n, series=differences)``, i.e. the larger of
    ceil(n^(1/3)) and ``block_for_persistence`` of the upper lag-1 autocorrelation estimate of the
    paired differences (``persistence``), long enough that an AR(1) with that coefficient loses at
    most BLOCK_SHORTFALL (20%) of its long-run variance, but not beyond n/4.  If the block that
    fits still loses more than half the variance (``bartlett_ratio`` below BLOCK_MIN_RATIO) the
    slice is too short for its persistence and no test is run (se inf, p 1, a note): corrected
    instead of refused, such slices released 7-12% of the time at a nominal 5% in simulation.
    An explicit ``block`` is used as given, with no persistence correction and no refusal.

    Standard error.  The standard deviation of the resampled differences, divided by the square
    root of the two factors of ``_block_variance_facts``: the centring loss (1 - b/n) and, when the
    block was chosen here, the AR(1) shortfall that the block length leaves.

    p-value.  The larger of (a) the share of centred resamples at or above the observed difference
    and (b) the Student-t tail of z = delta / se with the degrees of freedom of the block variance
    (1.5 n/b for circular blocks).  (a) alone treats the bootstrap variance as known and released
    10-20% of the time at a nominal 5% under autocorrelation 0.5-0.8.  ``df`` in the result is that
    number of degrees of freedom; ``ci95`` is the plain percentile interval of the resamples, not
    corrected for either effect.

    Guards (each adds a ``note``).  When no test is run (se inf, z 0, p 1), ``delta`` is still the
    observed difference, except when the metric is not finite on a series (then 0):
    * the metric is not finite on a series, or on more than 10% of the resamples: no test.  Up to
      10% non-finite resamples are counted as exceeding the observed difference.
    * the difference is rounding noise: |delta| and the bootstrap sd are both below NOISE_REL
      (1e-10) of the size of the metric values being subtracted.  Reported as delta 0, se 0, z 0, p 1.
      A challenger that is a multiple of the incumbent, under a Sharpe metric, lands here.
    * every resample gives the same non-zero difference: the standard error is set to that noise
      floor, so z is finite; the sign of delta decides.

    Measured (one-sided 5% test, AR(1) null, 4,000 pairs a cell, B = 399; percentile p-value with
    n^(1/3) blocks -> this procedure).  Mean: coefficient 0: 0.057 -> 0.047 (n = 60), 0.049 -> 0.042
    (250), 0.047 -> 0.041 (1000); 0.5: 0.100 -> 0.054, 0.073 -> 0.050, 0.063 -> 0.050; 0.8: 0.191 ->
    0.062 with 35% of the slices refused, 0.133 -> 0.053, 0.098 -> 0.054; 0.9: 0.283 -> 0.055 with 74%
    refused, 0.193 -> 0.057, 0.152 -> 0.051.  Median: 0.035-0.049 in every one of those cells (0.043-
    0.223 before).  Power at coefficient 0, n = 250, gain 0.2 sd: mean 0.923 -> 0.918, median 0.680
    -> 0.660.  The stationary variant was checked on six cells only (at most 0.054).

    What is not guaranteed: the corrections are those of a mean.  For a median or another aggregate
    they hold to the extent the statistic behaves like a mean of its influence series, and the
    persistence is read from the paired differences, not from that influence series.  The limits of
    a lag-1 reading of persistence stated under ``ewc_terms`` apply here too.
    """
    a, b = as_array(challenger), as_array(incumbent)
    if a.shape != b.shape:
        raise ValueError("paired series must have the same length")
    if kind not in ("circular", "stationary"):
        raise ValueError(f"unknown bootstrap kind {kind!r}")
    n, B = int(a.size), int(B)
    if B < 2:
        raise ValueError("B must be at least 2")
    m_a, m_b = float(metric(a)), float(metric(b))
    out = {
        "statistic": "paired_block_bootstrap", "delta": 0.0, "se": float("inf"), "z": 0.0, "p_one_sided": 1.0, "df": None,
        "ci95": None, "n": n, "method": f"{kind}_block_bootstrap", "block": None, "B": B,
        "challenger": m_a, "incumbent": m_b,
    }
    if not (math.isfinite(m_a) and math.isfinite(m_b)):
        which = " and the ".join(name for name, v in (("challenger", m_a), ("incumbent", m_b)) if not math.isfinite(v))
        out["note"] = f"the metric is not finite on the {which} series (a constant series has no Sharpe ratio). No test was run"
        return out
    obs = m_a - m_b
    out["delta"] = obs  # the observed difference is reported even when no test is run below
    rho, rho_up = persistence(a - b)
    if block is None:
        need = block_for_persistence(rho_up)
        blk = max(auto_block(n), min(need, int(n * BLOCK_MAX_FRACTION)))
        if _block_variance_facts(n, blk, rho_up, kind)[1] < BLOCK_MIN_RATIO:
            out["note"] = (f"slice too short for its persistence: lag-1 autocorrelation of the differences about {rho:.2f} "
                           f"(taken as up to {rho_up:.2f}) asks for blocks of {need} units; the {blk} that fit in {n} units "
                           "would lose more than half the variance. No test was run")
            return out
        rho_used = rho_up
    else:
        blk = max(1, min(int(block), n))
        rho_used = 0.0  # an explicit block is taken as given: no persistence correction
    out["block"] = blk
    centring, ratio, df = _block_variance_facts(n, blk, rho_used, kind)
    if centring <= 0.0:
        out["note"] = (f"blocks of {blk} units on a slice of {n}: every resample is nearly the whole series, so the "
                       "resamples carry no information about the variance. No test was run")
        return out
    rng = np.random.default_rng(seed)
    da, db = np.empty(B), np.empty(B)
    for i in range(B):
        idx = block_indices(n, blk, rng, kind)
        da[i], db[i] = metric(a[idx]), metric(b[idx])
    draws = da - db
    good = np.isfinite(draws)
    n_bad = int(B - good.sum())
    if n_bad > 0.1 * B:
        out["note"] = f"the metric is not finite on {n_bad} of {B} resamples. No test was run"
        return out
    fin = draws[good]
    sd = float(fin.std(ddof=1))
    p_perc = float((np.sum(fin - fin.mean() >= obs) + n_bad + 1.0) / (B + 1.0))
    lo, hi = np.quantile(fin, [0.025, 0.975])
    out.update(delta=obs, ci95=[float(lo), float(hi)], df=df)
    floor = NOISE_REL * max(_rms(da[good]), _rms(db[good]), abs(m_a), abs(m_b))
    notes = []
    if n_bad:
        notes.append(f"the metric is not finite on {n_bad} of {B} resamples; they are counted against the challenger")
    if math.hypot(obs, sd) <= floor:
        out.update(delta=0.0, se=0.0, note="; ".join(notes + [
            f"the two metric values are equal to within rounding in every resample (below {NOISE_REL:g} of their size): no gain"]))
        return out
    if sd <= floor:
        se = floor
        p = p_perc
        notes.append("every resample gives the same difference (its spread is below "
                     f"{NOISE_REL:g} of the size of the metric); the standard error is set to that rounding floor")
    else:
        se = sd / math.sqrt(centring * ratio)
        p = max(p_perc, t_sf(obs / se, df))
        if block is None and (blk > auto_block(n) or ratio < 0.95):
            notes.append(f"persistence allowed for (lag-1 autocorrelation of the differences about {rho:.2f}, taken as up "
                         f"to {rho_up:.2f}): blocks of {blk} units, variance divided by {ratio:.3g}")
    out.update(se=se, z=obs / se, p_one_sided=float(p))
    if notes:
        out["note"] = "; ".join(notes)
    return out


# ------------------------------------------------------------ nonparametric paired


def _midranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=float)
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def wilcoxon_signed_rank(differences: Iterable[float], exact_max_n: int = 25) -> dict:
    """One-sided Wilcoxon signed-rank test that the paired differences are shifted above zero.

    Zero differences are dropped.  The null distribution is enumerated exactly for up to
    ``exact_max_n`` non-zero pairs (ties handled through doubled mid-ranks); beyond that the normal
    approximation with tie and continuity corrections is used.  It is the usual cross-check of a
    paired z-test when a few instances could be carrying the mean.

    A NaN or infinite difference raises ``ValueError``: a unit that failed to produce a score must
    not silently leave the test.  An empty input gives the same answer as all-zero differences
    (n = 0, p = 1).
    """
    d = np.asarray(list(differences) if not isinstance(differences, np.ndarray) else differences, dtype=float).ravel()
    if not np.all(np.isfinite(d)):
        raise ValueError(f"differences contain NaN or inf ({int(np.sum(~np.isfinite(d)))} of {d.size} values)")
    d = d[d != 0.0]
    n = int(d.size)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "p_one_sided": 1.0, "method": "no non-zero differences", "wins": 0, "losses": 0}
    ranks = _midranks(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    if n <= exact_max_n:
        r2 = np.rint(2.0 * ranks).astype(int)
        total = int(r2.sum())
        counts = [0] * (total + 1)
        counts[0] = 1
        for r in r2:
            for s in range(total, int(r) - 1, -1):
                if counts[s - r]:
                    counts[s] += counts[s - r]
        threshold = int(round(2.0 * w_plus))
        p = sum(counts[threshold:]) / float(2**n)
        method = "exact"
    else:
        mean = n * (n + 1) / 4.0
        _, tie_counts = np.unique(np.abs(d), return_counts=True)
        var = n * (n + 1) * (2 * n + 1) / 24.0 - float(((tie_counts**3 - tie_counts).sum())) / 48.0
        z = (w_plus - mean - 0.5) / math.sqrt(var) if var > 0 else 0.0
        p = norm_sf(z)
        method = "normal approximation"
    return {"n": n, "w_plus": w_plus, "p_one_sided": float(min(1.0, p)), "method": method, "wins": wins, "losses": losses}


def sign_flip_test(differences: Iterable[float], B: int = 20000, seed: int = 12345) -> dict:
    """One-sided sign-flip permutation test of mean(d) > 0 (exact enumeration for n <= 16).

    The p-value is the share of sign assignments whose mean is at least the observed one.  Flipping
    the signs of a subset F changes the sum by -2 * sum(d[F]), so an assignment counts exactly when
    sum(d[F]) <= 0.  The observed assignment is F = {} and always counts, so p is never 0.

    Ties.  A subset sum within ``SIGN_FLIP_TIE_REL`` (1e-12) of sum(|d|) above zero is counted as a
    tie, i.e. as "at least as extreme".  The tolerance is relative to the data, so multiplying every
    difference by a constant does not change the answer, and it only ever moves p upward.  It exists
    because decimal ties (0.6 - 0.4 - 0.2) are not exact ties in binary and a rescaling can push them
    to either side of zero.

    n <= 16: every one of the 2^n subsets is enumerated in exact integer arithmetic (each float is
    an integer times a power of two), so there is no summation error at any scale.
    n > 16: ``B`` random assignments from ``seed``; p = (count + 1) / (B + 1), the observed
    assignment being the +1.  The comparison uses the same relative rule, widened to cover the
    rounding of an n-term floating-point sum.
    """
    d = as_array(differences)
    n = d.size
    obs = float(d.mean())
    if n <= 16:
        ratios = [float(v).as_integer_ratio() for v in d]
        den = max(q for _, q in ratios)  # denominators are powers of two, so the largest is a common one
        ints = [p * (den // q) for p, q in ratios]
        tie = sum(abs(v) for v in ints) // SIGN_FLIP_TIE_DEN
        sums = [0]
        for v in ints:
            sums += [s + v for s in sums]
        count = sum(1 for s in sums if s <= tie)
        return {"n": int(n), "mean": obs, "p_one_sided": count / float(2**n), "method": "exact"}
    B = int(B)
    if B < 1:
        raise ValueError("B must be at least 1")
    rng = np.random.default_rng(seed)
    flipped = 1.0 - rng.integers(0, 2, size=(B, n))  # 1 where the sign is flipped
    scale = float(np.abs(d).sum())
    tol = max(SIGN_FLIP_TIE_REL, 8.0 * n * np.finfo(float).eps) * scale
    count = int(np.sum(flipped @ d <= tol))
    p = float((count + 1.0) / (B + 1.0))
    return {"n": int(n), "mean": obs, "p_one_sided": p, "method": "monte carlo", "B": B}


# -------------------------------------------------------------- multiple testing


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down: which hypotheses are rejected at family-wise level alpha."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    rejected = [False] * m
    for rank, i in enumerate(order):
        if pvalues[i] <= alpha / (m - rank):
            rejected[i] = True
        else:
            break
    return rejected


def holm_adjusted(pvalues: Sequence[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> list[bool]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    cutoff = -1
    for rank, i in enumerate(order, start=1):
        if pvalues[i] <= alpha * rank / m:
            cutoff = rank
    rejected = [False] * m
    for rank, i in enumerate(order, start=1):
        if rank <= cutoff:
            rejected[i] = True
    return rejected


def benjamini_yekutieli(pvalues: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """BH under arbitrary dependence: alpha is divided by the harmonic number c(m)."""
    m = len(pvalues)
    c = sum(1.0 / k for k in range(1, m + 1)) if m else 1.0
    return benjamini_hochberg(pvalues, alpha / c)


# ------------------------------------------------------------------- aggregation


def aggregate(unit_scores: Iterable[float], how: str = "mean", periods_per_year: float = 1.0) -> float:
    """Recompute a headline score from per-unit scores (so the host never trusts a reported one).

    ``sharpe`` follows ``sharpe()``: 0.0 for an all-zero series and NaN for any other series that
    does not vary, so a constant non-zero series cannot post an astronomically large score.  The
    caller decides what a non-finite score means (the evaluator treats it as an invalid evaluation).
    """
    a = as_array(unit_scores)
    if how == "mean":
        return float(a.mean())
    if how == "sum":
        return float(a.sum())
    if how == "median":
        return float(np.median(a))
    if how == "sharpe":
        return sharpe(a, periods_per_year)
    if how == "neg_rmse":  # unit scores are negative squared errors
        return -math.sqrt(max(float((-a).mean()), 0.0))
    raise ValueError(f"unknown aggregate {how!r}")


def score_se(unit_scores: Iterable[float], how: str = "mean", method: str = "hac", periods_per_year: float = 1.0,
             lags: int | None = None, clusters: Sequence | None = None) -> float | None:
    """Standard error of an aggregate score; None where there is none.

    ``mean`` and ``sum``: the standard error of the mean of the units under ``method``.  ``median``:
    that of the mean times sqrt(pi/2), the large-sample ratio for normal units (a grid step and an
    interval need the size, not a third decimal).  ``neg_rmse`` (units are negative squared errors):
    the delta method on the mean squared error, se(mse) / (2 rmse).  ``sharpe``: Lo (2002) / Mertens
    (2002), which assumes independent periods whatever ``method`` says.

    ``method`` "cluster" with ``clusters`` (one label per unit) treats the units that share a label
    as one draw, when there are at least MIN_CLUSTERS (8) labels: the number below which the gate
    runs no test.  With fewer, or without usable labels, the independent-units formula is used.

    None when the series has fewer than 8 units, when a Sharpe ratio does not exist (constant
    series), and for a ``neg_rmse`` of 0.
    """
    a = as_array(unit_scores)
    n = a.size
    if n < 8:
        return None
    if how in ("mean", "sum", "median", "neg_rmse"):
        x = -a if how == "neg_rmse" else a  # neg_rmse: the error of the mean squared error first
        labels = [str(c) for c in clusters] if (method == "cluster" and clusters is not None) else []
        if len(labels) == n and len(set(labels)) >= MIN_CLUSTERS:
            se = mean_se(x, "cluster", clusters=labels)[1]
        else:
            se = mean_se(x, method if method in ("hac", "ewc") else "iid", lags)[1]
        if not math.isfinite(se):
            return None
        if how == "sum":
            return se * n
        if how == "median":
            return math.sqrt(math.pi / 2.0) * se
        if how == "neg_rmse":
            mse = float(x.mean())
            return se / (2.0 * math.sqrt(mse)) if mse > 0.0 else None
        return se
    if how == "sharpe":
        # Lo (2002) / Mertens (2002) with skewness and kurtosis, per-period then annualised
        if is_constant(a):  # no Sharpe ratio, so no standard error (see sharpe)
            return None
        sd = a.std(ddof=1)
        sr = a.mean() / sd
        z = (a - a.mean()) / a.std(ddof=0)
        g3, g4 = float((z**3).mean()), float((z**4).mean())
        var = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr) / (n - 1.0)
        return math.sqrt(max(var, 0.0)) * math.sqrt(periods_per_year)
    return None


def median_unbiased_gain(z_obs: float, threshold: float) -> float:
    """Winner's-curse correction for a gain that was reported BECAUSE it passed a threshold.

    Conditional on z >= threshold the observed z overstates the truth.  The median-unbiased
    estimate m (in standard errors) solves  P(Z >= z_obs | m) / P(Z >= threshold | m) = 1/2
    (Andrews, Kitagawa & McCloskey).  An observed 2.0 SE at a 1.645 gate is worth about 0.31 SE.
    """
    if not (math.isfinite(z_obs) and math.isfinite(threshold)) or z_obs < threshold:
        return float("nan")

    def ratio(m: float) -> float:
        den = norm_sf(threshold - m)
        return norm_sf(z_obs - m) / den if den > 0 else 0.0

    lo, hi = z_obs - 40.0, z_obs + 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ratio(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def expected_max_normal(k: int) -> float:
    """E[max of k iid N(0,1)]: how many standard errors the best of k noisy scores is inflated by.

    Computed as  int_0^inf (1 - Phi(x)^k) dx - int_0^inf Phi(-x)^k dx  with Phi^k = exp(k log Phi)
    from an accurate log Phi, by the trapezoid rule on [0, 16] with step 1e-4.  Checked against
    40-digit quadrature for k from 1.5 to 1e9 (and beyond): the error is below 1e-12.  The earlier
    form raised Phi(x) to the power k-1 directly and lost the upper tail for k above about 1e13.

    ``k`` is a count of trials and need not be whole; k <= 1 gives 0.  Raises ``ValueError`` for a
    NaN and for k above 1e9: no run has that many trials, so such a value is a mistake upstream.
    """
    try:
        kf = float(k)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"k must be a number of trials, got {k!r}") from None
    if math.isnan(kf):
        raise ValueError("k must be a number of trials, got NaN")
    if kf > EXPECTED_MAX_K_LIMIT:
        raise ValueError(f"k = {k!r} is above 1e9; expected_max_normal is only meant for a count of trials")
    if kf <= 1.0:
        return 0.0
    from scipy.special import log_ndtr

    h = 1e-4
    xs = np.arange(0, 160001) * h
    y = -np.expm1(kf * log_ndtr(xs)) - np.exp(kf * log_ndtr(-xs))
    return float((y.sum() - 0.5 * (y[0] + y[-1])) * h)


def spending_alpha(alpha: float, attempt: int) -> float:
    """alpha_r = alpha * 6 / (pi^2 r^2): the r-th test's share so that all tests together stay at alpha."""
    return alpha * 6.0 / (math.pi**2 * max(1, int(attempt)) ** 2)


def min_detectable_effect(sd_diff: float, n: int, z_alpha: float = 1.645, power: float = 0.8) -> float:
    """Smallest true paired gain a slice of ``n`` units detects with the given power.

    delta_min = (z_alpha + z_power) * sd_diff / sqrt(n)

    Normal approximation for independent units.  Raises ``ValueError`` unless sd_diff >= 0 and
    finite, n >= 1, 0 < power < 1 and z_alpha + z_power > 0 (a power below the test's own level has
    no detectable effect).
    """
    zsum, sd = _power_inputs(sd_diff, z_alpha, power)
    try:
        nf = float(n)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"n must be a finite number of units, got {n!r}") from None
    if not (math.isfinite(nf) and nf >= 1.0):
        raise ValueError(f"n must be a finite number of units, at least 1; got {n!r}")
    out = zsum * sd / math.sqrt(nf)
    if not math.isfinite(out):
        raise ValueError("the detectable effect overflows a float: sd_diff is too large")
    return out


def units_needed(sd_diff: float, delta: float, z_alpha: float = 1.645, power: float = 0.8) -> int:
    """Units a fresh confirmation slice needs to detect a paired gain ``delta``.

    n = ceil(((z_alpha + z_power) * sd_diff / delta)^2), normal approximation for independent units.
    Raises ``ValueError`` for a non-positive or non-finite ``delta``, for the inputs refused by
    ``min_detectable_effect``, and when the answer is too large for a float (above about 1e308
    units), which means the effect is too small relative to ``sd_diff`` to plan for.
    """
    zsum, sd = _power_inputs(sd_diff, z_alpha, power)
    try:
        df = float(delta)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"delta must be a positive finite number, got {delta!r}") from None
    if not (math.isfinite(df) and df > 0.0):
        raise ValueError(f"delta must be a positive finite number, got {delta!r}")
    ratio = zsum * sd / df
    if not math.isfinite(ratio) or ratio > 1e154:
        raise ValueError(f"delta = {delta!r} is too small relative to sd_diff = {sd_diff!r}: "
                         "the number of units needed overflows (more than 1e308)")
    return int(math.ceil(ratio * ratio))


def _power_inputs(sd_diff: float, z_alpha: float, power: float) -> tuple[float, float]:
    """Validate the shared inputs of the power calculators; returns (z_alpha + z_power, sd_diff)."""
    try:
        sd, za, pw = float(sd_diff), float(z_alpha), float(power)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("sd_diff, z_alpha and power must be numbers") from None
    if not (math.isfinite(sd) and sd >= 0.0):
        raise ValueError(f"sd_diff must be finite and not negative, got {sd_diff!r}")
    if not math.isfinite(za):
        raise ValueError(f"z_alpha must be finite, got {z_alpha!r}")
    if not 0.0 < pw < 1.0:
        raise ValueError(f"power must be strictly between 0 and 1, got {power!r}")
    zsum = za + norm_ppf(pw)
    if zsum <= 0.0:
        raise ValueError(f"power = {power!r} is not above the level of a test at z_alpha = {z_alpha!r}: "
                         "nothing is detectable with less power than the test's own false-alarm rate")
    return zsum, sd
