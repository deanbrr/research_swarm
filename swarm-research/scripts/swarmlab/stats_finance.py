"""Statistics that tell a real trading result from the best of many noisy backtests.

A swarm that scores thousands of strategies on the same history is a multiple-testing machine:
the best of N unskilled backtests shows a Sharpe ratio near sqrt(2 ln N) standard errors by
construction.  The functions here put a number on that from three directions:

* closed forms that deflate one Sharpe ratio for sample length, fat tails and the number of
  trials (PSR, DSR, minimum track record and backtest lengths, the Harvey-Liu haircut);
* resampling tests that use the whole T x N matrix of trial returns (probability of backtest
  overfitting by CSCV, White's Reality Check, Hansen's SPA);
* mechanical guards that keep the evidence clean in the first place (purged and combinatorial
  splits, a chronological data budget, confirmation-slice sizes, a look-ahead test).

Conventions (each docstring repeats the ones it depends on)
----------------------------------------------------------
* Returns are per-period EXCESS returns on the full calendar: one row per period, and a period
  in which a strategy did not trade is a zero, not a missing row.
* Every Sharpe ratio argument is PER PERIOD (mean / standard deviation with ddof = 1) unless its
  name says ``annual``; annual = per-period * sqrt(periods_per_year).  The variance of trial
  Sharpe ratios is in per-period units as well (annual variance / periods_per_year).  Mixing the
  two moves a deflated Sharpe ratio between 0 and 1.
* Kurtosis is RAW (a normal distribution has 3).  Skewness and kurtosis are the plain moment
  estimators (ddof = 0).
* PSR, DSR and the bootstrap p-values are one-sided ("is it better than the benchmark?"); the
  haircut follows Harvey & Liu's two-sided test.
* A trial matrix is T x N: T synchronous periods in rows, one trial per column.
* Scalars are returned where the task is one number (``psr``, ``expected_max_sharpe``); every
  other function returns a plain dict or list that ``json.dumps`` accepts, with ``None`` (never
  NaN or infinity) where a value does not exist.
* Every random draw takes an explicit ``seed``; the same inputs give the same output.

Two limits that apply throughout
--------------------------------
* The closed forms (PSR, DSR, track-record and slice lengths, the haircut) assume serially
  uncorrelated returns.  Positive autocorrelation makes all of them optimistic.  Only the
  bootstrap tests (``reality_check``, ``spa_test``) allow for dependence, through their block
  length, and they are themselves liberal when blocks are long relative to T.
* None of this checks that a backtest is CORRECT (costs, fills, look-ahead).  Run the mechanical
  audits first: the statistics of a wrong backtest are precise nonsense.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy import special
from scipy import stats as sps

from .stats_core import EULER_GAMMA, as_array, auto_block, holm_adjusted, norm_cdf, norm_ppf, norm_sf

# Harvey, Liu & Zhu (2016, RFS 29(1), "... and the Cross-Section of Expected Returns"): after
# decades of factor mining a newly proposed strategy should clear a t-statistic of 3.0 (two-sided
# normal p = 0.27%), not 2.0.  With t = SR_per_period * sqrt(T) this is the cheapest multiplicity
# check there is.  It is a floor for ONE new idea; a search over N trials needs the Bonferroni
# hurdle for N (3.48 for 100 trials, 4.06 for 1,000) or one of the tests below.
HLZ_T_HURDLE = 3.0

# Reading guide used by ``certificate_profile``.  DSR is a probability and 0.95 is its usual bar.
# PBO is noisy (its standard deviation across pure-noise data sets is about 0.2), so it is read
# in three bands: at or below PBO_LOW no sign of overfitting, at or above PBO_HIGH the selection
# is no better than chance, in between inconclusive, which is never a pass.  The cut-offs are this
# kit's, not the paper's (which mentions only a customary "reject above 0.05").  Measured on pure
# noise (20 trials, 320 rows): PBO <= 0.10 in 3% of data sets with 8 blocks and 1% with 16;
# PBO >= 0.50 in about half; so half of all pure-noise searches land in the inconclusive band.
DSR_BAR = 0.95
PBO_LOW = 0.10
PBO_HIGH = 0.50

_REL_TOL = 1e-12

# Array elements per vectorised batch in the chunked loops (bootstrap resamples, CSCV combinations,
# Monte Carlo draws), and the cap on the arithmetic spent on Monte Carlo draws in ``effective_trials``.
_BATCH = 2_000_000
_DRAW_WORK = 4_000_000_000


# ------------------------------------------------------------------------ helpers


def _as_matrix(x: Any, name: str = "trial_matrix", min_rows: int = 2) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric T x N array") from exc
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[1] < 1:
        raise ValueError(f"{name} must be a T x N array (periods in rows, one trial per column)")
    if a.shape[0] < min_rows:
        raise ValueError(f"{name} has {a.shape[0]} rows; at least {min_rows} are needed")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or inf")
    return a


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be an integer")
    if float(value) != math.floor(float(value)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _finite(value: Any, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


def _constant_columns(a: np.ndarray) -> np.ndarray:
    """Columns with no variation beyond rounding.

    The float standard deviation of a constant non-zero series is about 1e-17, not 0, so an exact
    ``sd == 0`` test lets a constant series through with a Sharpe ratio of 1e15.
    """
    scale = np.maximum(np.abs(a).max(axis=0), 1e-300)
    return np.ptp(a, axis=0) <= _REL_TOL * scale


def _column_sharpes(a: np.ndarray) -> np.ndarray:
    """Per-period Sharpe ratio of every column (ddof = 1); 0 for a column without variation."""
    out = np.zeros(a.shape[1])
    live = ~_constant_columns(a)
    if a.shape[0] > 1 and live.any():
        out[live] = a[:, live].mean(axis=0) / a[:, live].std(axis=0, ddof=1)
    return out


def _z(delta: float, se: float) -> float:
    if se > 0.0:
        return delta / se
    if delta == 0.0:
        return 0.0
    return math.copysign(float("inf"), delta)


def _sr_radicand(sr: float, skew: float, kurt: float) -> float:
    """1 - skew*SR + (kurt - 1)/4 * SR^2: T times the asymptotic variance of a Sharpe estimate (Mertens 2002)."""
    rad = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if rad < -1e-9:
        raise ValueError("skew and kurt are inconsistent (raw kurtosis is at least skew^2 + 1): the Sharpe variance is negative")
    return max(rad, 0.0)


def _zmax_raw(n_trials: float) -> float:
    return float(-(1.0 - EULER_GAMMA) * special.ndtri(1.0 / n_trials) - EULER_GAMMA * special.ndtri(1.0 / (n_trials * math.e)))


def _zmax(n_trials: float) -> float:
    """Expected maximum of N independent standard normals, Euler-Mascheroni form, never below 0."""
    if n_trials <= 1.0:
        return 0.0
    return max(_zmax_raw(n_trials), 0.0)


def _zmax_inverse(e: float) -> float:
    """The N (real, >= 1) whose ``_zmax`` equals ``e``; 1 for e <= 0."""
    if e <= 0.0:
        return 1.0
    lo, hi = 1e-12, 80.0  # ln N
    if _zmax_raw(math.exp(hi)) <= e:
        return math.exp(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _zmax_raw(math.exp(mid)) < e:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def _json_safe(obj: Any) -> Any:
    """Plain Python containers and scalars; NaN and infinities become None."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    return obj


# ---------------------------------------------------------------- one Sharpe ratio


def sharpe_stats(returns: Iterable[float], periods_per_year: float = 1.0) -> dict:
    """Sample size, mean, volatility, Sharpe ratio, skewness and raw kurtosis of a return series.

    sr = mean / sd with sd the ddof = 1 standard deviation; sr_annual = sr * sqrt(periods_per_year).
    skew = m3 / m2^1.5 and kurt = m4 / m2^2 with central moments m_k = mean((r - mean)^k), ddof = 0:
    kurt is RAW (normal = 3) and kurt >= skew^2 + 1 always holds, which keeps the variance used by
    ``psr`` non-negative.

    A series with fewer than 2 observations, or with no variation beyond rounding, has no Sharpe
    ratio.  It is returned with sr = 0, skew = 0, kurt = 3 and ``degenerate = True`` instead of a
    division by a standard deviation of 1e-17.  Raises ValueError on an empty series or NaN / inf.
    """
    a = as_array(returns)
    ppy = _finite(periods_per_year, "periods_per_year")
    if ppy <= 0.0:
        raise ValueError("periods_per_year must be positive")
    n = int(a.size)
    mean = float(a.mean())
    if n < 2 or bool(_constant_columns(a[:, None])[0]):
        return {"n": n, "mean": mean, "sd": 0.0, "sr": 0.0, "sr_annual": 0.0, "skew": 0.0, "kurt": 3.0, "degenerate": True}
    sd = float(a.std(ddof=1))
    z = (a - mean) / float(a.std(ddof=0))
    sr = mean / sd
    return {"n": n, "mean": mean, "sd": sd, "sr": sr, "sr_annual": sr * math.sqrt(ppy),
            "skew": float((z**3).mean()), "kurt": float((z**4).mean()), "degenerate": False}


def psr(sr: float, n: float, skew: float = 0.0, kurt: float = 3.0, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio: the probability that the true Sharpe ratio exceeds ``sr_benchmark``.

    PSR(SR*) = Phi( (SR - SR*) * sqrt(n - 1) / sqrt(1 - skew*SR + (kurt - 1)/4 * SR^2) )

    Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier", J. Risk 15(2), eq. 11.
    Conventions: ``sr`` and ``sr_benchmark`` are PER PERIOD, ``kurt`` is RAW (normal = 3), ``n`` is
    the number of observations (n - 1 is Bessel's correction; a non-integer n is accepted), the
    result is one-sided and equals 1 - p of H0: SR <= SR*.  The standard error is evaluated at the
    OBSERVED Sharpe ratio, as in the 2012 and 2014 papers.  The authors' 2025 revision evaluates
    it at SR* and divides by n; on the paper's own example (n = 24, skew -2.448, kurt 10.164) the
    two give 0.913 and 0.987, so say which convention a quoted PSR uses.

    Returns a float in [0, 1].  The formula is asymptotic and assumes serially uncorrelated
    returns.  Measured rejection rate of "PSR > 0.95" when the true Sharpe ratio equals the
    benchmark (moments estimated from each sample): normal returns 4.9% at n = 24 and 5.0% at
    n = 250; skewness -2.5 with kurtosis 12 (a shifted negative gamma) 6.6% at n = 24, 5.1% at
    n = 60, 4.7% at n = 250; skewness -2.5 with kurtosis 17 (a two-normal mixture, from the
    research fact-check) 9.0%, 8.2% and 5.4%.  Short, fat-tailed samples therefore pass too
    often, and positive autocorrelation makes it optimistic at any n.

    Slips this formula is sensitive to, on the paper's example (true value 0.913361): n instead
    of n - 1 gives 0.917893; EXCESS kurtosis (7.164) gives 0.919972.  Moments from pandas
    (``.skew()``, ``.kurt()``) are bias-adjusted and excess: add 3 to the kurtosis, and expect
    the consistency check below to fail now and then.  Raises ValueError if n <= 1, or if skew
    and kurt are inconsistent (kurt < skew^2 + 1), which makes the variance negative.
    """
    n = _finite(n, "n")
    if n <= 1.0:
        raise ValueError("n must be greater than 1")
    sr, skew, kurt, bench = _finite(sr, "sr"), _finite(skew, "skew"), _finite(kurt, "kurt"), _finite(sr_benchmark, "sr_benchmark")
    se = math.sqrt(_sr_radicand(sr, skew, kurt) / (n - 1.0))
    return norm_cdf(_z(sr - bench, se))


def psr_from_returns(returns: Iterable[float], sr_benchmark: float = 0.0) -> dict:
    """PSR of a return series, with the sample statistics it was computed from.

    Calls ``sharpe_stats`` then ``psr``; ``sr_benchmark`` is per period.  ``se`` is the standard
    error of the per-period Sharpe ratio, sqrt((1 - skew*SR + (kurt - 1)/4 * SR^2) / (n - 1)).
    Raises ValueError for fewer than 2 observations or a series without variation.
    """
    s = sharpe_stats(returns)
    if s["degenerate"]:
        raise ValueError("returns need at least 2 observations and some variation")
    bench = _finite(sr_benchmark, "sr_benchmark")
    se = math.sqrt(_sr_radicand(s["sr"], s["skew"], s["kurt"]) / (s["n"] - 1.0))
    return {"psr": psr(s["sr"], s["n"], s["skew"], s["kurt"], bench), "sr": s["sr"], "sr_benchmark": bench, "se": se,
            "n": s["n"], "skew": s["skew"], "kurt": s["kurt"]}


def sharpe_t_stat(sr: float, n: float) -> dict:
    """t-statistic of a Sharpe ratio, t = SR_per_period * sqrt(n), against the Harvey-Liu-Zhu hurdle of 3.

    Equivalent to SR_annual * sqrt(years).  ``p_two_sided`` = 2 (1 - Phi(|t|)) and ``p_one_sided`` =
    1 - Phi(t) use the normal distribution, as Harvey, Liu & Zhu (2016) do.  ``passes_hurdle`` is
    t > HLZ_T_HURDLE (3.0).  The t-statistic ignores skewness, kurtosis and autocorrelation; use
    ``psr`` for the first two.  Raises ValueError if n <= 0.
    """
    sr, n = _finite(sr, "sr"), _finite(n, "n")
    if n <= 0.0:
        raise ValueError("n must be positive")
    t = sr * math.sqrt(n)
    return {"t": t, "p_two_sided": 2.0 * norm_sf(abs(t)), "p_one_sided": norm_sf(t), "hurdle": HLZ_T_HURDLE,
            "passes_hurdle": bool(t > HLZ_T_HURDLE)}


# ------------------------------------------------------------ the best of N trials


def expected_max_sharpe(n_trials: float, var_trials: float) -> float:
    """Expected maximum Sharpe ratio among ``n_trials`` independent trials with no skill.

    SR0 = sqrt(V) * ( (1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)) ),   g = 0.5772156649...

    Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", JPM 40(5), eq. 1; the bracket is
    the Euler-Mascheroni approximation of E[max of N standard normals].  ``var_trials`` is the
    variance of the trials' Sharpe ratio estimates in the SAME per-period units as the Sharpe
    ratio it will be compared with (annual variance / periods_per_year); the result is per period.
    N may be fractional (an effective number of trials).

    Accuracy against the exact expectation: +0.036 at N = 10, +0.023 at N = 100 (slightly
    conservative), -0.044 at N = 2.  The formula is undefined at N = 1 and negative just above it,
    so the result is 0 for N <= 1 and never below 0.  Raises ValueError if N < 1 or V < 0.
    """
    n = _finite(n_trials, "n_trials")
    v = _finite(var_trials, "var_trials")
    if n < 1.0:
        raise ValueError("n_trials must be at least 1")
    if v < 0.0:
        raise ValueError("var_trials must not be negative")
    return math.sqrt(v) * _zmax(n)


def dsr(sr: float, n: float, skew: float, kurt: float, n_trials: float, var_trials: float) -> dict:
    """Deflated Sharpe Ratio: PSR against the Sharpe ratio expected from the best of N unskilled trials.

    SR0 = expected_max_sharpe(n_trials, var_trials);  DSR = PSR(SR* = SR0)
        = Phi( (SR - SR0) * sqrt(n - 1) / sqrt(1 - skew*SR + (kurt - 1)/4 * SR^2) )

    Bailey & Lopez de Prado (2014), JPM 40(5), eq. 2.  ``sr`` is the selected trial's PER-PERIOD
    Sharpe ratio, ``n`` its number of observations, ``skew`` and ``kurt`` (RAW, normal = 3) its
    return moments, ``n_trials`` the number of INDEPENDENT trials behind the selection and
    ``var_trials`` the variance of the trials' per-period Sharpe ratios.  The usual bar is
    DSR > 0.95.

    Published example: annual SR 2.5 on 1250 daily observations (250 a year), skew -3, kurt 10,
    100 trials, annual variance 1/2 gives SR0 = 0.1132 per period and DSR = 0.9004.

    What it is not: an exact test.  It compares the best Sharpe ratio with the MEAN of the null
    maximum using the standard error of a SINGLE estimate, so "DSR > 0.95" is not a 5% test: with
    N independent unskilled trials it happens with probability 1 - Phi(Zmax(N) + 1.645)^N, which is
    0.64% for N = 10, 0.15% for N = 100 and 0.05% for N = 1000 (it approaches 5% only as N falls
    to 1).  It is conservative, and it is only as good as N and V: 16 / 46 / 100 / 1000 trials
    give 0.987 / 0.950 / 0.900 / 0.640 on the example.  This is the 2014 form; a 2025 revision by
    the same lead author scales the variance by that of the maximum of the trials and can reverse
    the verdict on the same inputs, so say which convention a quoted DSR uses.  Returns
    ``psr_zero`` (the undeflated PSR against 0) for comparison.  Raises as ``psr`` and
    ``expected_max_sharpe`` do.
    """
    sr0 = expected_max_sharpe(n_trials, var_trials)
    n = _finite(n, "n")
    value = psr(sr, n, skew, kurt, sr0)
    se = math.sqrt(_sr_radicand(float(sr), float(skew), float(kurt)) / (n - 1.0))
    return {"dsr": value, "sr0": sr0, "sr": float(sr), "se": se, "n": n, "skew": float(skew), "kurt": float(kurt),
            "n_trials": float(n_trials), "var_trials": float(var_trials), "expected_max_z": _zmax(float(n_trials)),
            "psr_zero": psr(sr, n, skew, kurt, 0.0)}


def effective_rank(corr: Any) -> float:
    """Effective rank of a correlation matrix: exp of the entropy of its normalised eigenvalues.

    erank = exp( -sum_i p_i ln p_i ),  p_i = lambda_i / sum(lambda) over the positive eigenvalues.
    Roy & Vetterli (2007), "The effective rank"; used as a count of independent trials by Lopez de
    Prado, Lipton & Zoonekynd (2025).  Equals N for the identity and 1 for a rank-one matrix.
    Raises ValueError unless the matrix is square, symmetric and finite with a positive eigenvalue.
    """
    c = np.asarray(corr, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] == 0 or not np.all(np.isfinite(c)):
        raise ValueError("corr must be a finite square matrix")
    if not np.allclose(c, c.T, atol=1e-10):
        raise ValueError("corr must be symmetric")
    return _entropy_rank(np.linalg.eigvalsh(c))


def _entropy_rank(eigenvalues: np.ndarray) -> float:
    p = np.asarray(eigenvalues, dtype=float)
    p = p[p > 0.0]
    if p.size == 0:
        raise ValueError("no positive eigenvalue")
    p = p / p.sum()
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def effective_trials(trial_matrix: Any, method: str = "expected_max", draws: int = 4096, seed: int = 0) -> dict:
    """How many independent trials a set of correlated trials is worth, for the expected-maximum hurdle.

    A deflated Sharpe ratio needs the number of INDEPENDENT trials; 500 variants of one idea are
    not 500 trials.  Three estimates are computed from the T x N matrix of trial returns (columns
    without variation are set aside: a trial that never trades cannot be a false discovery) and
    ``method`` chooses which one is reported as ``n_eff``:

    ``expected_max`` (default)
        Draw from N(0, C), C the sample correlation matrix of the trials, estimate the expected
        maximum e by Monte Carlo (``draws`` draws, explicit ``seed``), and return the N for which
        ``expected_max_sharpe`` gives the same value: (1-g) Phi^-1(1-1/N) + g Phi^-1(1-1/(N e)) = e.
        This answers the question the hurdle asks, for any correlation structure, and it also
        removes the Euler-Mascheroni approximation error.  It can exceed N when trials are
        negatively correlated (a signal and its mirror image have a larger expected maximum than
        two independent trials).  Bias: it assumes jointly normal Sharpe estimates and captures
        linear dependence only; with N much larger than T the sample correlation matrix has rank
        T - 1 and the estimate runs a few per cent low; Monte Carlo error is in ``expected_max_z_se``.
    ``avg_corr``
        N_hat = rho + (1 - rho) * N with rho the average off-diagonal correlation (Bailey & Lopez
        de Prado 2014, App. A.3, eq. 8-9).  A linear interpolation, not an estimate of anything:
        against the true expected maximum the hurdle it implies is 20-60% too high for tens of
        trials (+21% for 20 and +29% for 100 trials at correlation 0.5, +60% for ten ideas
        duplicated ten times) and far too low for a handful of very highly correlated trials
        (5 trials at 0.9: a third of the true value).
    ``rank``
        The effective rank of C (``effective_rank``).  Close for clustered trials, too low when
        one common factor dominates (100 trials at correlation 0.9: hurdle 25% low).

    PAIRING.  ``n_eff`` already discounts correlation, so it must be paired with the sampling
    variance of ONE trial's Sharpe ratio (about 1/(T-1) per period under the null), never with
    the cross-trial variance of correlated trials: the expectation of that variance is
    (1 - average correlation) times the marginal one, so correlation is already priced into it
    and a reduced N would discount it twice.  The safe pairs are (cross-trial variance, raw N)
    and (marginal variance, reduced N); ``dsr_from_trials`` uses the second with a floor.

    Returns {n, n_eff, avg_corr, method, n_varying, n_eff_expected_max, n_eff_avg_corr, n_eff_rank,
    expected_max_z, expected_max_z_se, draws}.  With fewer than two varying trials n_eff is 1 and
    the correlation fields are None.  Raises ValueError for fewer than 3 rows, NaN / inf, or an
    unknown method.
    """
    if method not in ("expected_max", "avg_corr", "rank"):
        raise ValueError("method must be 'expected_max', 'avg_corr' or 'rank'")
    x = _as_matrix(trial_matrix, "trial_matrix", min_rows=3)
    n_draws = _as_int(draws, "draws")
    if n_draws < 16:
        raise ValueError("draws must be at least 16")
    t, n_all = x.shape
    live = ~_constant_columns(x)
    m = int(live.sum())
    out: dict[str, Any] = {"n": int(n_all), "n_eff": 1.0, "avg_corr": None, "method": method, "n_varying": m,
                           "n_eff_expected_max": None, "n_eff_avg_corr": None, "n_eff_rank": None,
                           "expected_max_z": None, "expected_max_z_se": None, "draws": None}
    if m < 2:
        return out
    z = x[:, live]
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    s, vt = np.linalg.svd(z, full_matrices=False)[1:]
    row = z.sum(axis=1)
    avg = (float(row @ row) / t - m) / (m * (m - 1.0))
    n_avg = min(max(avg + (1.0 - avg) * m, 1.0), float(m))
    n_rank = _entropy_rank(s * s / t)

    factor = vt.T * (s / math.sqrt(t))  # m x r with factor @ factor.T equal to the sample correlation matrix
    r = factor.shape[1]
    n_draws = int(min(n_draws, max(256, _DRAW_WORK // (r * m))))
    rng = np.random.default_rng(seed)
    chunk = max(1, _BATCH // max(m, r))
    maxima = np.empty(n_draws)
    done = 0
    while done < n_draws:
        b = min(chunk, n_draws - done)
        maxima[done:done + b] = (rng.standard_normal((b, r)) @ factor.T).max(axis=1)
        done += b
    e = float(maxima.mean())
    n_max = _zmax_inverse(e)

    out.update({"avg_corr": avg, "n_eff_expected_max": n_max, "n_eff_avg_corr": n_avg, "n_eff_rank": n_rank,
                "expected_max_z": e, "expected_max_z_se": float(maxima.std(ddof=1) / math.sqrt(n_draws)), "draws": n_draws})
    out["n_eff"] = {"expected_max": n_max, "avg_corr": n_avg, "rank": n_rank}[method]
    return out


def dsr_from_trials(champion_returns: Iterable[float], trial_matrix: Any, method: str = "expected_max",
                    draws: int = 4096, seed: int = 0) -> dict:
    """Deflated Sharpe Ratio of a champion, with N and V estimated from the T x N matrix of trial returns.

    n_trials   = effective_trials(trial_matrix, method)["n_eff"]
    var_trials = max( sample variance (ddof = 1) of the varying trials' per-period Sharpe ratios,
                      1 / (T - 1) )
    then ``dsr(SR, n, skew, kurt, n_trials, var_trials)`` with the champion's own statistics.

    The floor 1/(T - 1) is the sampling variance of one Sharpe estimate with no skill.  The paper
    uses the cross-trial variance alone, which is right for independent trials; for positively
    correlated trials that variance shrinks with the correlation, and combining it with a reduced
    N discounts the same correlation twice (for 100 trials at correlation 0.5 the hurdle would be
    about 30% too low with the expected-maximum N and 8% too low with the paper's
    average-correlation N).  With the floor the hurdle tracks the expected maximum Sharpe ratio
    under the global null for any correlation structure.  Measured against the simulated mean of
    the best Sharpe ratio: +1% to +12% for independent, equicorrelated, clustered, fat-tailed and
    mirrored trials on 250-500 rows (the excess comes from taking the larger of two variances, and
    is largest for two or three trials); -1% for 200 trials on 120 rows and -5% for 500 trials on
    60 rows, where Sharpe estimates are no longer normal.  With few rows and very many trials the
    hurdle is therefore slightly too low.

    When the trials' Sharpe ratios are MORE dispersed than noise (some trials genuinely bad or
    good) the sample variance is used, as in the paper: this treats all the dispersion as luck and
    errs toward rejecting.  The champion's own Sharpe ratio is part of that dispersion, so an
    outstanding champion raises its own hurdle.  Serial correlation of returns is ignored, as in
    the paper: positive autocorrelation makes the result optimistic.

    The champion is normally one column of the matrix; it does not have to be.  Returns the ``dsr``
    dict plus {n_trials_raw, var_trials_sample, var_trials_null, avg_corr, n_eff_method,
    effective_trials}.  Raises ValueError if the champion has no variation or the matrix has fewer
    than 3 rows.
    """
    s = sharpe_stats(champion_returns)
    if s["degenerate"]:
        raise ValueError("champion returns need at least 2 observations and some variation")
    x = _as_matrix(trial_matrix, "trial_matrix", min_rows=3)
    return _dsr_given_trials(s, x, effective_trials(x, method=method, draws=draws, seed=seed))


def _dsr_given_trials(s: dict, x: np.ndarray, eff: dict) -> dict:
    """``dsr_from_trials`` once the champion's statistics and the effective number of trials are in hand."""
    live = ~_constant_columns(x)
    var_null = 1.0 / (x.shape[0] - 1.0)
    var_sample = float(np.var(_column_sharpes(x[:, live]), ddof=1)) if int(live.sum()) >= 2 else None
    var_trials = max(var_sample or 0.0, var_null)
    out = dsr(s["sr"], s["n"], s["skew"], s["kurt"], eff["n_eff"], var_trials)
    out.update({"n_trials_raw": eff["n"], "var_trials_sample": var_sample, "var_trials_null": var_null,
                "avg_corr": eff["avg_corr"], "n_eff_method": eff["method"], "effective_trials": eff})
    return out


def min_track_record_length(sr: float, sr_benchmark: float = 0.0, skew: float = 0.0, kurt: float = 3.0,
                            alpha: float = 0.05) -> dict:
    """Minimum Track Record Length: observations needed before PSR(sr_benchmark) reaches 1 - alpha.

    MinTRL = 1 + (1 - skew*SR + (kurt - 1)/4 * SR^2) * ( z_{1-alpha} / (SR - SR*) )^2

    Bailey & Lopez de Prado (2012), J. Risk 15(2), eq. 13.  ``sr`` and ``sr_benchmark`` are PER
    PERIOD, ``kurt`` is RAW, the test is one-sided at confidence 1 - alpha, and the answer is in
    OBSERVATIONS (divide by periods_per_year for years).  ``min_trl`` is the exact value,
    ``periods`` its ceiling.  It assumes the observed Sharpe ratio and moments stay what they are
    and that those moments came from at least about 30 observations.

    If SR <= SR* no track record is long enough: ``min_trl`` is None with a ``reason``.  Raises
    ValueError for alpha outside (0, 1) or inconsistent skew and kurt.
    """
    sr, bench = _finite(sr, "sr"), _finite(sr_benchmark, "sr_benchmark")
    skew, kurt = _finite(skew, "skew"), _finite(kurt, "kurt")
    z = norm_ppf(1.0 - _finite(alpha, "alpha"))
    rad = _sr_radicand(sr, skew, kurt)
    out: dict[str, Any] = {"min_trl": None, "periods": None, "sr": sr, "sr_benchmark": bench, "skew": skew, "kurt": kurt,
                           "alpha": float(alpha)}
    if sr <= bench:
        out["reason"] = "the observed Sharpe ratio does not exceed the benchmark, so no track record is long enough"
        return out
    trl = 1.0 + rad * (z / (sr - bench)) ** 2
    out.update({"min_trl": trl, "periods": int(math.ceil(trl - 1e-9))})
    return out


def min_backtest_length(n_trials: float, sr_annual_target: float = 1.0) -> dict:
    """Minimum Backtest Length: years of data below which N unskilled trials are expected to reach the target Sharpe.

    MinBTL = ( ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))) / SR_target )^2  <  2 ln(N) / SR_target^2

    Bailey, Borwein, Lopez de Prado & Zhu (2014), Notices of the AMS 61(5), Theorem 2.
    ``sr_annual_target`` is the ANNUAL in-sample Sharpe ratio one would act on; the result is in
    YEARS, for N INDEPENDENT trials.  With 5 years of data, 45 trials are expected to produce an
    annual Sharpe ratio of 1 from noise alone.  A backtest longer than MinBTL can still be overfit:
    this is a necessary condition, and a budget for the number of trials, not a test.  Raises
    ValueError if n_trials < 1 or the target is not positive.
    """
    n = _finite(n_trials, "n_trials")
    target = _finite(sr_annual_target, "sr_annual_target")
    if n < 1.0:
        raise ValueError("n_trials must be at least 1")
    if target <= 0.0:
        raise ValueError("sr_annual_target must be positive")
    z = _zmax(n)
    return {"min_btl_years": (z / target) ** 2, "upper_bound_years": 2.0 * math.log(n) / target**2, "expected_max_z": z,
            "n_trials": n, "sr_annual_target": target}


# ------------------------------------------------- probability of backtest overfitting


def _sample_combinations(n_blocks: int, half: int, count: int, rng: np.random.Generator) -> np.ndarray:
    seen: set[tuple[int, ...]] = set()
    picked: list[tuple[int, ...]] = []
    while len(picked) < count:
        keys = rng.random((count - len(picked) + 8, n_blocks))
        rows = np.sort(np.argpartition(keys, half - 1, axis=1)[:, :half], axis=1)
        for row in rows:
            key = tuple(int(v) for v in row)
            if key not in seen:
                seen.add(key)
                picked.append(key)
                if len(picked) == count:
                    break
    return np.array(picked, dtype=np.int64)


def _subset_metric(block_mean: np.ndarray, block_ss: np.ndarray, groups: np.ndarray, rows: int, metric: str,
                   scale: np.ndarray) -> np.ndarray:
    """Metric of every column on the union of the blocks in each row of ``groups``.

    Uses block means and within-block sums of squares, so a column that is exactly constant on a
    subset (a strategy that did not trade there) gets a variance of exactly 0, which a
    sum-of-squares shortcut does not deliver.
    """
    gm = block_mean[groups]  # (c, half, N)
    mean = gm.mean(axis=1)
    if metric == "mean":
        return mean
    n_obs = rows * groups.shape[1]
    ss = block_ss[groups].sum(axis=1) + rows * ((gm - mean[:, None, :]) ** 2).sum(axis=1)
    sd = np.sqrt(ss / (n_obs - 1.0))
    live = sd > 1e-10 * scale
    return np.where(live, mean / np.where(live, sd, 1.0), 0.0)


def pbo_cscv(trial_matrix: Any, n_blocks: int = 16, metric: str = "sharpe", max_combinations: int = 20000,
             seed: int = 0) -> dict:
    """Probability of Backtest Overfitting by combinatorially symmetric cross-validation (CSCV).

    Bailey, Borwein, Lopez de Prado & Zhu (2017), J. Computational Finance, Algorithm 2.3:

    1. Cut the T rows into S = ``n_blocks`` (even) contiguous blocks of T // S rows; the T mod S
       OLDEST rows are dropped.
    2. For every way of choosing S/2 blocks as in-sample (IS), the rest out-of-sample (OOS):
       compute the metric of each of the N trials on both halves; n* = the best trial IS (first
       index on ties); r = ascending rank of trial n* OOS (1 = worst, N = best, average rank on
       ties); w = r / (N + 1); logit = ln(w / (1 - w)).
    3. PBO = share of combinations with logit <= 0: the IS winner is at or below the OOS median.

    ``metric`` is 'sharpe' (mean / sd, ddof = 1, 0 where a trial has no variation in that half) or
    'mean'.  C(S, S/2) combinations are enumerated when that is at most ``max_combinations``
    (C(16, 8) = 12,870), otherwise ``max_combinations`` distinct ones are drawn with ``seed``.

    Also returned: ``pbo_strict`` (logit < 0; differs from ``pbo`` only when a logit is exactly 0,
    which needs an odd N or OOS ties), ``logit_median``, ``logits_quantiles`` (5/25/50/75/95%),
    ``degradation_slope`` and ``degradation_intercept`` of the least-squares line OOS[n*] = a +
    b IS[n*] (None when the selected IS values do not vary), and ``prob_oos_loss`` = share of
    combinations with OOS[n*] < 0.

    How to read it.  PBO is a noisy statistic: across pure-noise data sets it averages 0.5 with a
    standard deviation near 0.2 (the 12,870 combinations overlap heavily and are far from
    independent).  This kit reads it in three bands, which are its own and not the paper's:
    <= 0.1 clean (reached by 1-3% of pure-noise data sets), >= 0.5 no better than chance, and
    the range between inconclusive, which is where half of all pure-noise searches land and
    which is never a pass.  The slope is partly mechanical (for one fixed trial the IS and OOS
    means sum to a constant, slope -1), so a negative slope is not evidence of overfitting.

    What goes in the columns matters.  Near-duplicate good trials inflate PBO, because they
    outrank each other out of sample at random: thirty copies of one skilled strategy with a
    little noise give PBO about 0.5 with ``prob_oos_loss`` 0.  For a guided search the paper asks
    for the FINAL outcome of each line of search as a column, not its intermediate steps, and
    warns that adding trials doomed to fail biases the result the other way.  The procedure
    shuffles blocks, so it ignores dependence across block boundaries, and it says nothing about
    whether the backtests are correct.  Never use it as an optimisation target.

    Raises ValueError for an odd or too large ``n_blocks``, fewer than 2 trials, an unknown metric,
    or NaN / inf.
    """
    x = _as_matrix(trial_matrix, "trial_matrix", min_rows=2)
    t, n_trials = x.shape
    s_blocks = _as_int(n_blocks, "n_blocks")
    max_c = _as_int(max_combinations, "max_combinations")
    if s_blocks < 2 or s_blocks % 2:
        raise ValueError("n_blocks must be an even integer of at least 2")
    if max_c < 1:
        raise ValueError("max_combinations must be at least 1")
    if n_trials < 2:
        raise ValueError("PBO needs at least 2 trials (columns)")
    if metric not in ("sharpe", "mean"):
        raise ValueError("metric must be 'sharpe' or 'mean'")
    rows, half = t // s_blocks, s_blocks // 2
    if rows < 1 or (metric == "sharpe" and rows * half < 2):
        raise ValueError(f"{t} rows are too few for {s_blocks} blocks")

    used = rows * s_blocks
    blocks = x[t - used:].reshape(s_blocks, rows, n_trials)
    block_mean = blocks.mean(axis=1)
    block_ss = ((blocks - block_mean[:, None, :]) ** 2).sum(axis=1)
    scale = np.maximum(np.abs(x).max(axis=0), 1e-300)

    total = math.comb(s_blocks, half)
    exhaustive = total <= max_c
    if exhaustive:
        is_groups = np.array(list(combinations(range(s_blocks), half)), dtype=np.int64)
    else:
        is_groups = _sample_combinations(s_blocks, half, max_c, np.random.default_rng(seed))
    n_comb = int(is_groups.shape[0])
    member = np.zeros((n_comb, s_blocks), dtype=bool)
    member[np.arange(n_comb)[:, None], is_groups] = True
    oos_groups = np.nonzero(~member)[1].reshape(n_comb, half)

    sel_is, sel_oos = np.empty(n_comb), np.empty(n_comb)
    two_r = np.empty(n_comb, dtype=np.int64)
    chunk = max(1, _BATCH // (half * n_trials))
    for start in range(0, n_comb, chunk):
        sl = slice(start, min(start + chunk, n_comb))
        r_is = _subset_metric(block_mean, block_ss, is_groups[sl], rows, metric, scale)
        r_oos = _subset_metric(block_mean, block_ss, oos_groups[sl], rows, metric, scale)
        star = r_is.argmax(axis=1)
        pick = np.arange(r_is.shape[0])
        sel_is[sl] = r_is[pick, star]
        chosen = r_oos[pick, star]
        sel_oos[sl] = chosen
        two_r[sl] = 2 * (r_oos < chosen[:, None]).sum(axis=1) + (r_oos == chosen[:, None]).sum(axis=1) + 1

    omega = two_r / (2.0 * (n_trials + 1.0))
    logits = np.log(omega / (1.0 - omega))
    slope = intercept = None
    if float(np.ptp(sel_is)) > _REL_TOL * max(float(np.abs(sel_is).max()), 1e-300):
        dx = sel_is - sel_is.mean()
        slope = float(dx @ (sel_oos - sel_oos.mean())) / float(dx @ dx)
        intercept = float(sel_oos.mean() - slope * sel_is.mean())
    q = np.quantile(logits, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "pbo": float(np.count_nonzero(two_r <= n_trials + 1) / n_comb),
        "pbo_strict": float(np.count_nonzero(two_r < n_trials + 1) / n_comb),
        "n_combinations": n_comb, "exhaustive": bool(exhaustive),
        "logit_median": float(np.median(logits)),
        "logits_quantiles": {"q05": float(q[0]), "q25": float(q[1]), "q50": float(q[2]), "q75": float(q[3]), "q95": float(q[4])},
        "degradation_slope": slope, "degradation_intercept": intercept,
        "prob_oos_loss": float(np.count_nonzero(sel_oos < 0.0) / n_comb),
        "n_trials": int(n_trials), "n_blocks": s_blocks, "rows_per_block": int(rows), "rows_used": int(used), "metric": metric,
        "tie_convention": "pbo counts logit <= 0; IS ties take the first trial; OOS ties take the average rank",
    }


# ------------------------------------------------------------- stationary bootstrap


def _stationary_indices(n: int, block: float, reps: int, rng: np.random.Generator) -> np.ndarray:
    """``reps`` stationary-bootstrap resamples of range(n) (Politis & Romano 1994), one per row.

    The first index is uniform; each later index is a fresh uniform draw with probability
    q = 1 / block and otherwise the previous index plus one, wrapping from n - 1 to 0.  Block
    lengths are geometric with mean ``block``.
    """
    fresh = rng.integers(0, n, size=(reps, n))
    q = 1.0 / block
    if q >= 1.0:
        return fresh
    jump = rng.random((reps, n)) < q
    jump[:, 0] = True
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(jump, pos, 0), axis=1)
    return (np.take_along_axis(fresh, last, axis=1) + pos - last) % n


def _resample_counts(idx: np.ndarray, n: int) -> np.ndarray:
    reps = idx.shape[0]
    flat = idx + np.arange(reps)[:, None] * n
    return np.bincount(flat.ravel(), minlength=reps * n).reshape(reps, n)


def _sb_variance(d: np.ndarray, q: float) -> np.ndarray:
    """Stationary-bootstrap variance of sqrt(n) * mean for every column; time is axis -2.

    omega^2 = g_0 + 2 sum_{i=1}^{n-1} k(n, i) g_i,   k(n, i) = (1 - i/n)(1 - q)^i + (i/n)(1 - q)^(n - i),
    g_i = (1/n) sum_{j=1}^{n-i} (x_j - mean)(x_{j+i} - mean)        (Politis & Romano 1994).

    Evaluated through the periodogram: the same sum is sum_i w_i c_i over the circular
    autocovariances c_i = g_i + g_{n-i} with w_0 = 1 and w_i = 2 (1 - i/n)(1 - q)^i.
    """
    n = d.shape[-2]
    c = d - d.mean(axis=-2, keepdims=True)
    f = np.fft.rfft(c, axis=-2)
    power = f.real**2 + f.imag**2
    lag = np.arange(n)
    w = 2.0 * (1.0 - lag / n) * (1.0 - q) ** lag
    w[0] = 1.0
    sw = np.fft.rfft(w).real
    sw[1:] *= 2.0
    if n % 2 == 0:
        sw[-1] *= 0.5
    return np.maximum(np.einsum("k,...km->...m", sw, power) / float(n) ** 2, 0.0)


def stationary_bootstrap_variance(series: Iterable[float], block: float | None = None) -> dict:
    """Long-run variance of a series as the stationary bootstrap sees it, and the implied standard error of its mean.

    variance = g_0 + 2 sum_{i=1}^{n-1} k(n, i) g_i,   k(n, i) = (1 - i/n)(1 - q)^i + (i/n)(1 - q)^(n - i),
    q = 1 / block, g_i the lag-i sample autocovariance with divisor n (Politis & Romano 1994).  It
    is the exact variance of sqrt(n) * (resampled mean) under the stationary bootstrap with mean
    block length ``block``, so no resampling is needed; ``se_mean`` = sqrt(variance / n).
    ``block`` defaults to ceil(n^(1/3)); block = 1 gives the plain variance (ddof = 0).  Raises
    ValueError for fewer than 2 observations or a block outside [1, n].
    """
    a = as_array(series)
    n = int(a.size)
    if n < 2:
        raise ValueError("at least 2 observations are needed")
    blk = _block_length(block, n)
    var = float(_sb_variance(a[:, None], 1.0 / blk)[0])
    return {"variance": var, "se_mean": math.sqrt(var / n), "block": blk, "n": n}


def _block_length(block: float | None, n: int) -> float:
    blk = float(auto_block(n)) if block is None else _finite(block, "block")
    if blk < 1.0 or blk > n:
        raise ValueError(f"block must be between 1 and the number of rows ({n})")
    return blk


def _prepare_excess(excess_matrix: Any, bootstraps: int, block: float | None) -> tuple[np.ndarray, np.ndarray, int, float, int]:
    """(varying columns, their original indices, resamples, block length, number of constant columns dropped)."""
    d = _as_matrix(excess_matrix, "excess_matrix", min_rows=4)
    reps = _as_int(bootstraps, "B")
    if reps < 1:
        raise ValueError("B must be at least 1")
    keep = np.nonzero(~_constant_columns(d))[0]
    if keep.size == 0:
        raise ValueError("no column of excess_matrix varies: there is nothing to test")
    return d[:, keep], keep, reps, _block_length(block, d.shape[0]), int(d.shape[1] - keep.size)


def reality_check(excess_matrix: Any, B: int = 2000, block: float | None = None, seed: int = 0) -> dict:
    """White's Reality Check: is the best of N strategies better than the benchmark, allowing for the search?

    ``excess_matrix`` is T x N performance RELATIVE TO THE BENCHMARK (strategy return minus
    benchmark return, period by period; higher is better).  H0: no strategy has a positive mean.

    statistic   V  = max_k sqrt(T) * dbar_k
    bootstrap   V*_b = max_k sqrt(T) * (dbar*_{k,b} - dbar_k)       b = 1..B
    p_value     = (1 + #{V*_b >= V}) / (B + 1)

    White (2000), Econometrica 68(5), sec. 2-3, with the stationary bootstrap of Politis & Romano
    (1994): mean block length ``block`` (default ceil(T^(1/3)); 1 = i.i.d. resampling), the same
    resampled rows for every column, explicit ``seed``.  White's own p-value is #{V* > V} / B; the
    form used here is never 0 and, ties aside, at most 1/(B+1) larger.

    Properties to know.  The null distribution is centred at "every strategy exactly as good as
    the benchmark" and the statistic is not studentised, so poor or very volatile strategies in
    the set cost power: with 2 good, 8 neutral and 10 poor, noisy strategies the Reality Check
    gives p of about 0.4 where ``spa_test`` gives about 0.  It tests the BEST strategy only.
    Columns without variation are dropped (``dropped_constant``).

    Measured size at a nominal 5% when no strategy has skill: i.i.d. returns, T = 200, N = 10:
    5.6% with the default block and 5.2% with block = 1 (3,000 data sets); AR(1) returns with
    coefficient 0.2 and block = 10: 7.2% and 8.5% at T = 200 in two independent runs, 7% at
    T = 1,000.  A block bootstrap understates the variance of a mean by roughly
    (2 block - 1) / T, so the test is liberal when blocks are long relative to T; the block
    length is a tuning choice, and with autocorrelated returns the p-value at half and at double
    the block belongs next to it.

    Returns {p_value, statistic, best, best_mean, n, n_models, dropped_constant, block, B, method};
    ``best`` is the column index in the matrix as given.  Raises ValueError for fewer than 4 rows,
    no varying column, a block outside [1, T], or NaN / inf.
    """
    d, keep, reps, blk, dropped = _prepare_excess(excess_matrix, B, block)
    n, m = d.shape
    dbar = d.mean(axis=0)
    root_n = math.sqrt(n)
    stat = root_n * float(dbar.max())
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    chunk = max(1, _BATCH // n)
    while done < reps:
        b = min(chunk, reps - done)
        means = _resample_counts(_stationary_indices(n, blk, b, rng), n) @ d / n
        hits += int(np.count_nonzero(root_n * (means - dbar).max(axis=1) >= stat))
        done += b
    best = int(np.argmax(dbar))
    return {"p_value": (hits + 1.0) / (reps + 1.0), "statistic": stat, "best": int(keep[best]), "best_mean": float(dbar[best]),
            "n": int(n), "n_models": int(m), "dropped_constant": dropped, "block": blk, "B": reps,
            "method": "white_reality_check_stationary_bootstrap"}


def spa_test(excess_matrix: Any, B: int = 2000, block: float | None = None, seed: int = 0,
             studentize: str = "resample") -> dict:
    """Hansen's test for Superior Predictive Ability: the Reality Check, studentised and less hurt by poor strategies.

    ``excess_matrix`` is T x N performance RELATIVE TO THE BENCHMARK (higher is better).
    H0: no strategy has a positive mean.

    statistic   T_SPA = max( max_k sqrt(T) * dbar_k / omega_k , 0 )
    bootstrap   T*_b  = max( max_k sqrt(T) * (dbar*_{k,b} - g(dbar_k)) / omega*_{k,b} , 0 )
    p           = (1 + #{T*_b >= T_SPA}) / (B + 1)

    omega_k^2 is the stationary-bootstrap variance of sqrt(T) * dbar_k (``stationary_bootstrap_variance``
    with the same block).  The three p-values differ in the recentring g:

    ``p_lower``       g(x) = max(x, 0): every strategy with a negative mean keeps it.  Liberal.
    ``p_consistent``  g(x) = x if x >= -sqrt((omega_k^2 / T) * 2 ln ln T) else 0: only strategies that are
                      significantly worse than the benchmark keep their negative mean.  The one to use.
    ``p_upper``       g(x) = x: every strategy is recentred to the benchmark, a studentised Reality Check.

    p_lower <= p_consistent <= p_upper always.  Hansen (2005), JBES 23(4), sec. 2-3; stationary
    bootstrap of Politis & Romano (1994), mean block length ``block`` (default ceil(T^(1/3))).
    Hansen's p-value is #{T* > T} / B; the form here is never 0.

    ``studentize``.  'resample' (default) re-estimates omega inside every resample, so the
    bootstrap distribution carries the sampling noise of the standard errors as the statistic
    does.  'full' is the paper's literal recipe (the full-sample omega_k in every resample); it is
    cheaper and it over-rejects, because a max of t-statistics with noisy denominators has fatter
    tails than its bootstrap copy with fixed ones.  A resample in which a column has no variation
    falls back to that column's full-sample omega.

    Measured size of the consistent p-value at a nominal 5% when no strategy has skill
    ('resample' / 'full'): i.i.d. returns, T = 200, N = 10: 5.4% / 7.8%; T = 250, N = 50:
    5.8% / 13.2%; T = 60, N = 20: 6.4% / 16.0%; AR(1) returns with coefficient 0.2 and block = 10:
    8.0% / 14.8% at T = 200 (6.6% / 13.1% in an independent run) and 5.5% / 8.0% at T = 1,000;
    fat-tailed t(4) returns, T = 200, N = 10, 'resample': 6.0%.  In-resample studentisation
    brings the size near nominal, not exactly to it, and as with the Reality Check long blocks
    relative to T make every variant liberal.  The lower p-value rejects 8% in the first case
    and is not a test on its own.

    When the benchmark beats every strategy in sample the statistic is 0, every resampled
    statistic is >= 0, and all three p-values are 1.  (With a strict ">" and without recentring
    they would be 0: a "superior" model with a t-statistic of -11.)

    Columns without variation are dropped (``dropped_constant``).  Returns {p_value (the consistent
    one), p_lower, p_consistent, p_upper, statistic, best, best_t, n_recentred, n, n_models,
    dropped_constant, block, B, studentize, method}.  Raises ValueError for fewer than 4 rows, no
    varying column, a block outside [1, T], an unknown ``studentize``, or NaN / inf.
    """
    if studentize not in ("resample", "full"):
        raise ValueError("studentize must be 'resample' or 'full'")
    d, keep, reps, blk, dropped = _prepare_excess(excess_matrix, B, block)
    n, m = d.shape
    q = 1.0 / blk
    dbar = d.mean(axis=0)
    root_n = math.sqrt(n)
    omega = np.sqrt(_sb_variance(d, q))
    if np.any(omega <= 0.0):
        raise ValueError("a column has zero long-run variance at this block length")
    t_k = root_n * dbar / omega
    stat = max(float(t_k.max()), 0.0)
    threshold = -np.sqrt(omega**2 / n * 2.0 * math.log(math.log(n)))
    recentred = dbar >= threshold
    centres = np.stack([np.maximum(dbar, 0.0), np.where(recentred, dbar, 0.0), dbar])

    rng = np.random.default_rng(seed)
    hits = np.zeros(3, dtype=np.int64)
    chunk = max(1, _BATCH // (n * m)) if studentize == "resample" else max(1, _BATCH // n)
    done = 0
    while done < reps:
        b = min(chunk, reps - done)
        idx = _stationary_indices(n, blk, b, rng)
        if studentize == "resample":
            series = d[idx]
            means = series.mean(axis=1)
            om = np.sqrt(_sb_variance(series, q))
            om = np.where(om > 1e-9 * omega, om, omega)
        else:
            means = _resample_counts(idx, n) @ d / n
            om = omega
        for i in range(3):
            t_star = np.maximum((root_n * (means - centres[i]) / om).max(axis=1), 0.0)
            hits[i] += int(np.count_nonzero(t_star >= stat))
        done += b
    p = (hits + 1.0) / (reps + 1.0)
    best = int(np.argmax(t_k))
    return {"p_value": float(p[1]), "p_lower": float(p[0]), "p_consistent": float(p[1]), "p_upper": float(p[2]),
            "statistic": stat, "best": int(keep[best]), "best_t": float(t_k[best]), "n_recentred": int(recentred.sum()),
            "n": int(n), "n_models": int(m), "dropped_constant": dropped, "block": blk, "B": reps, "studentize": studentize,
            "method": "hansen_spa_stationary_bootstrap"}


# ------------------------------------------------------------------ haircut Sharpe


def bhy_adjusted(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg-Yekutieli adjusted p-values (false discovery rate under arbitrary dependence).

    With p_(1) <= ... <= p_(M) and c(M) = sum_{j=1}^{M} 1/j:
        p_adj_(i) = min( 1, min_{j >= i} (M * c(M) / j) * p_(j) )
    Rejecting every hypothesis with p_adj <= alpha is the step-up rule "largest k with
    p_(k) <= k * alpha / (M * c(M))" (Benjamini & Yekutieli 2001).  Output is in input order.

    This is the standard form, in which every p-value including the largest is scaled by c(M).
    The formula printed in Harvey, Liu & Zhu (2016) and Harvey & Liu (2015) leaves the largest
    p-value unscaled, which contradicts their own step-up rule (10 instead of 6 discoveries on HLZ
    Table 4); the two agree for the small p-values that matter.  Raises ValueError for a p-value
    outside [0, 1].
    """
    p = np.asarray(list(pvalues), dtype=float).ravel()
    m = int(p.size)
    if m == 0:
        return []
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p-values must lie in [0, 1]")
    c = float(np.sum(1.0 / np.arange(1, m + 1)))
    order = np.argsort(p, kind="mergesort")
    scaled = p[order] * m * c / np.arange(1, m + 1)
    adj = np.empty(m)
    adj[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return [float(v) for v in adj]


def haircut_sharpe(sr_annual: float, n_obs: float, n_tests: int, periods_per_year: float = 252, method: str = "bonferroni",
                   other_p_values: Sequence[float] | None = None, dist: str = "normal") -> dict:
    """Haircut Sharpe ratio: the Sharpe ratio that would carry, in a single test, the significance left after N tests.

    Harvey & Liu (2015), "Backtesting", JPM 42(1), eq. 1-5:

        t        = SR_annual * sqrt(years),  years = n_obs / periods_per_year     (= SR_period * sqrt(n_obs))
        p_single = P(|r| > |t|)                    two-sided
        p_adj    = multiple-testing adjustment of p_single for n_tests tests
        HSR      = the |SR_annual| whose single-test p-value is p_adj, with the sign of SR_annual
        haircut  = 1 - HSR / SR_annual

    ``method``:
    'bonferroni'  p_adj = min(1, N * p_single).
    'sidak'       p_adj = 1 - (1 - p_single)^N, independent tests: the paper's eq. 4 and its worked example.
    'holm'        Holm step-down adjusted p-value.
    'bhy'         Benjamini-Hochberg-Yekutieli adjusted p-value (``bhy_adjusted``).

    Holm and BHY depend on the p-values of the OTHER tests.  Pass them as ``other_p_values``
    (len = n_tests - 1; in this kit they come from the trial ledger) for the exact adjustment.
    Without them the result is the bound that holds whatever the others are, flagged
    ``exact = False``: for Holm N * p_single (exact when this is the most significant of the N
    tests, as a champion is); for BHY N * c(N) * p_single, c(N) = sum_{j<=N} 1/j, attained when no
    other test is significant, and harsher than Bonferroni.  Harvey & Liu instead simulate the
    other tests from the factor model of Harvey, Liu & Zhu; that model describes published
    equity factors, not the trials of a search, and is not implemented here.

    ``dist``: 'normal' (default) reproduces the paper's numbers and the HLZ hurdles; 't' uses
    Student's t with n_obs - 1 degrees of freedom, which the paper's text states and which is exact
    for i.i.d. normal returns (it matters below about 60 observations).  Autocorrelation is not
    corrected: pass a Sharpe ratio that already is.

    Returns {sr_annual, t_stat, p_single, p_adjusted, haircut_sr_annual, haircut, n_tests, years,
    method, dist, exact, note}; ``haircut`` is None when sr_annual is 0.  Raises ValueError for
    n_obs <= 1, n_tests < 1, an unknown method or dist, or other_p_values of the wrong length.
    """
    sr = _finite(sr_annual, "sr_annual")
    obs = _finite(n_obs, "n_obs")
    ppy = _finite(periods_per_year, "periods_per_year")
    m = _as_int(n_tests, "n_tests")
    if obs <= 1.0 or ppy <= 0.0:
        raise ValueError("n_obs must exceed 1 and periods_per_year must be positive")
    if m < 1:
        raise ValueError("n_tests must be at least 1")
    if method not in ("bonferroni", "sidak", "holm", "bhy"):
        raise ValueError("method must be 'bonferroni', 'sidak', 'holm' or 'bhy'")
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    others: list[float] | None = None
    if other_p_values is not None:
        others = [float(v) for v in other_p_values]
        if len(others) != m - 1:
            raise ValueError(f"other_p_values must hold the n_tests - 1 = {m - 1} other p-values, got {len(others)}")
        if any((not math.isfinite(v)) or v < 0.0 or v > 1.0 for v in others):
            raise ValueError("other_p_values must lie in [0, 1]")

    years = obs / ppy
    t = sr * math.sqrt(years)
    if dist == "normal":
        p_single = float(2.0 * special.ndtr(-abs(t)))
    else:
        p_single = float(2.0 * sps.t.sf(abs(t), obs - 1.0))
    exact, note = True, ""
    if method == "sidak":
        p_adj = -math.expm1(m * math.log1p(-p_single)) if p_single < 1.0 else 1.0
    elif method == "bonferroni":
        p_adj = min(1.0, m * p_single)
    elif method == "holm":
        if others is None:
            p_adj = min(1.0, m * p_single)
            exact = False
            note = "no other p-values given: N * p, exact if this is the most significant of the tests, otherwise an upper bound"
        else:
            p_adj = float(holm_adjusted([p_single] + others)[0])
    else:
        if others is None:
            c = sum(1.0 / j for j in range(1, m + 1))
            p_adj = min(1.0, m * c * p_single)
            exact = False
            note = "no other p-values given: N * c(N) * p, the upper bound attained when no other test is significant"
        else:
            p_adj = bhy_adjusted([p_single] + others)[0]

    if p_adj >= 1.0:
        z = 0.0
    elif p_adj <= 0.0:
        z = abs(t)
    elif dist == "normal":
        z = float(-special.ndtri(p_adj / 2.0))
    else:
        z = float(sps.t.isf(p_adj / 2.0, obs - 1.0))
    hsr = math.copysign(min(z, abs(t)) / math.sqrt(years), sr) if sr != 0.0 else 0.0
    return {"sr_annual": sr, "t_stat": t, "p_single": p_single, "p_adjusted": float(p_adj), "haircut_sr_annual": hsr,
            "haircut": (1.0 - hsr / sr) if sr != 0.0 else None, "n_tests": m, "years": years, "method": method, "dist": dist,
            "exact": exact, "note": note}


# ------------------------------------------------------------------------ splitters


def _purged_train_mask(n: int, test_mask: np.ndarray, label_horizon: int, embargo: int) -> np.ndarray:
    """Rows that may be trained on: outside the test set, clear of every test label, and past the embargo."""
    banned = test_mask.copy()
    edges = np.flatnonzero(np.diff(np.concatenate(([0], test_mask.astype(np.int8), [0]))))
    for a, b in zip(edges[::2], edges[1::2]):  # each test run is rows a .. b - 1
        banned[max(0, a - (label_horizon - 1)):min(n, b + (label_horizon - 1) + embargo)] = True
    return ~banned


def _ranges(mask: np.ndarray) -> list[list[int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]


def _split_args(label_horizon: Any, embargo: Any) -> tuple[int, int]:
    h, e = _as_int(label_horizon, "label_horizon"), _as_int(embargo, "embargo")
    if h < 1:
        raise ValueError("label_horizon must be at least 1 (1 = a label that uses its own period only)")
    if e < 0:
        raise ValueError("embargo must not be negative")
    return h, e


def purged_kfold(n: int, k: int, label_horizon: int = 1, embargo: int = 0) -> list[tuple[list[int], list[int]]]:
    """K contiguous test folds with training rows purged around each fold and embargoed after it.

    Row i carries a label that spans ``label_horizon`` consecutive periods starting at i.
    ``label_horizon`` = 1 is a label that depends on one period only; a forward return over the
    next 5 periods is label_horizon = 5.  A training row leaks if its label window overlaps the
    label window of any test row, i.e. if it lies within label_horizon - 1 rows of the test fold
    on either side.  Those rows are purged, and a further ``embargo`` rows after the fold are
    dropped to cover serial correlation in features (Lopez de Prado 2018, Advances in Financial
    Machine Learning, ch. 7).  Nothing extra is dropped before the fold.  Lopez de Prado states
    the rule on closed timestamp intervals [t0, t1], which also purges labels that merely touch
    the test span: for a label over [i, i + 5] that is one row more on each side, obtained here
    with label_horizon = 6.

    Folds are the contiguous blocks of ``numpy.array_split(range(n), k)`` in time order.  Returns
    a list of (train_idx, test_idx) with sorted integer lists.  An interior fold costs
    2 (label_horizon - 1) + embargo training rows; keep that small against n / k.

    Raises ValueError if k is not in 2..n, label_horizon < 1, embargo < 0, or a fold is left with
    no training rows.
    """
    n, k = _as_int(n, "n"), _as_int(k, "k")
    h, e = _split_args(label_horizon, embargo)
    if n < 2 or k < 2 or k > n:
        raise ValueError("need n >= 2 and 2 <= k <= n")
    out: list[tuple[list[int], list[int]]] = []
    for fold, test in enumerate(np.array_split(np.arange(n), k)):
        mask = np.zeros(n, dtype=bool)
        mask[test] = True
        train = np.flatnonzero(_purged_train_mask(n, mask, h, e))
        if train.size == 0:
            raise ValueError(f"fold {fold} has no training rows left after purging: reduce k, label_horizon or embargo")
        out.append(([int(i) for i in train], [int(i) for i in test]))
    return out


def cpcv_splits(n_groups: int, k_test: int, n: int | None = None, label_horizon: int = 1, embargo: int = 0) -> dict:
    """Combinatorial purged cross-validation: every way of holding out ``k_test`` of ``n_groups`` groups.

    There are C(N, k) splits, each trains on N - k groups (a fraction 1 - k/N of the data), and
    together they yield phi = (k / N) * C(N, k) = C(N - 1, k - 1) complete backtest paths, because
    every group is tested in that many splits (Lopez de Prado 2018, ch. 12).  ``splits`` lists them
    in ``itertools.combinations`` order as {id, test_groups, train_groups}; ``paths[p][g]`` is the
    id of the p-th split that tests group g, so path p is assembled from those out-of-sample
    forecasts.  One path is a history, not a new sample: the paths share data and are correlated.

    With ``n`` rows, the groups are the contiguous blocks of ``numpy.array_split(range(n), N)`` and
    every split also carries ``test_ranges`` and ``train_ranges`` as [start, end) row ranges, the
    training rows purged around EVERY test block and embargoed after it exactly as in
    ``purged_kfold`` (same meaning of ``label_horizon`` and ``embargo``).

    Returns {splits, n_paths, paths, n_splits, n_groups, k_test, train_fraction}.  Raises ValueError
    unless 1 <= k_test < n_groups, and when n is given, n_groups <= n.
    """
    g_count, k = _as_int(n_groups, "n_groups"), _as_int(k_test, "k_test")
    if g_count < 2 or k < 1 or k >= g_count:
        raise ValueError("need n_groups >= 2 and 1 <= k_test < n_groups")
    groups = None
    if n is not None:
        n = _as_int(n, "n")
        h, e = _split_args(label_horizon, embargo)
        if g_count > n:
            raise ValueError("n_groups cannot exceed n")
        groups = np.array_split(np.arange(n), g_count)
    n_paths = math.comb(g_count - 1, k - 1)
    splits: list[dict] = []
    paths = [[-1] * g_count for _ in range(n_paths)]
    seen = [0] * g_count
    for sid, combo in enumerate(combinations(range(g_count), k)):
        row: dict[str, Any] = {"id": sid, "test_groups": list(combo), "train_groups": [g for g in range(g_count) if g not in combo]}
        if groups is not None:
            mask = np.zeros(n, dtype=bool)
            for g in combo:
                mask[groups[g]] = True
            row["test_ranges"] = _ranges(mask)
            row["train_ranges"] = _ranges(_purged_train_mask(n, mask, h, e))
        splits.append(row)
        for g in combo:
            paths[seen[g]][g] = sid
            seen[g] += 1
    return {"splits": splits, "n_paths": n_paths, "paths": paths, "n_splits": len(splits), "n_groups": g_count, "k_test": k,
            "train_fraction": 1.0 - k / g_count}


def chronological_partition(n: int, n_train: int | None, n_selection: int, n_confirm_slices: int, n_confirm: int,
                            n_vault: int, gap: int) -> list[dict]:
    """Cut n time-ordered rows into train, selection, confirmation slices and vault, with a gap at every boundary.

    Order in time: train, selection, confirm_1 .. confirm_K, vault (the vault is the most recent
    data).  ``gap`` rows are left unused between every pair of adjacent slices so that no label or
    feature window straddles a boundary: use (label horizon - 1) + embargo.  A slice of size 0 is
    left out and takes no gap.  Rows needed = sum of sizes + gap * (number of slices - 1).

    ``n_train`` = None gives the training slice every row that is left.  If the sizes need fewer
    than n rows the layout is right-aligned: the vault ends at row n and the oldest rows stay
    unused.  Returns a list of {name, start, end} in time order, ``end`` exclusive.

    Every confirmation slice is spent by one release ATTEMPT, passed or failed, so
    ``n_confirm_slices`` is the number of attempts the run can afford.

    Raises ValueError, stating the shortfall, if the slices and gaps do not fit in n rows, or if a
    size is negative.
    """
    n = _as_int(n, "n")
    sizes = {"n_selection": _as_int(n_selection, "n_selection"), "n_confirm_slices": _as_int(n_confirm_slices, "n_confirm_slices"),
             "n_confirm": _as_int(n_confirm, "n_confirm"), "n_vault": _as_int(n_vault, "n_vault"), "gap": _as_int(gap, "gap")}
    if n < 1 or any(v < 0 for v in sizes.values()):
        raise ValueError("n must be positive and no size may be negative")
    tail = [("selection", sizes["n_selection"])]
    tail += [(f"confirm_{i + 1}", sizes["n_confirm"]) for i in range(sizes["n_confirm_slices"])]
    tail += [("vault", sizes["n_vault"])]
    tail = [(name, size) for name, size in tail if size > 0]
    g = sizes["gap"]
    if n_train is None:
        train = n - sum(size for _, size in tail) - g * len(tail)
        if train < 1:
            raise ValueError(f"the held-out slices and their gaps need {n - train + 1} rows including one training row, "
                             f"but only {n} are available")
    else:
        train = _as_int(n_train, "n_train")
        if train < 0:
            raise ValueError("n_train must not be negative")
    layout = ([("train", train)] if train > 0 else []) + tail
    if not layout:
        raise ValueError("every slice has size 0")
    needed = sum(size for _, size in layout) + g * (len(layout) - 1)
    if needed > n:
        raise ValueError(f"the partition does not fit: {len(layout)} slices of {sum(size for _, size in layout)} rows plus "
                         f"{len(layout) - 1} gaps of {g} need {needed} rows, but only {n} are available ({needed - n} short)")
    out, pos = [], n - needed
    for name, size in layout:
        out.append({"name": name, "start": pos, "end": pos + size})
        pos += size + g
    return out


# ------------------------------------------------------------------ slice lengths


def _power_z(z: Any, power: Any) -> float:
    z = _finite(z, "z")
    return z + norm_ppf(_finite(power, "power"))


def sharpe_slice_length(sr_annual: float, periods_per_year: float = 252, z: float = 1.645, power: float = 0.8) -> dict:
    """Periods a fresh confirmation slice needs to confirm a Sharpe ratio at a z-standard-error gate.

    T = ((z + z_power) / s)^2 * (1 + s^2 / 2),   s = sr_annual / sqrt(periods_per_year)

    from Var(SR_hat) = (1 + s^2 / 2) / T for i.i.d. normal returns (Lo 2002): the gate passes when
    SR_hat >= z standard errors, and T is where a strategy whose TRUE annual Sharpe ratio is
    ``sr_annual`` passes with probability ``power``.  ``z`` = 1.645 is a one-sided 5% test.
    Fat tails and negative skew lengthen it (multiply by 1 - skew*s + (kurt - 1)/4 * s^2 over
    1 + s^2/2); positive autocorrelation of returns multiplies it by about (1 + phi) / (1 - phi).
    An annual Sharpe ratio of 1 on daily data needs about 1,560 days, 6.2 years.

    Returns {periods (ceiling), periods_exact, years}.  Raises ValueError unless sr_annual > 0,
    periods_per_year > 0 and 0 < power < 1.
    """
    sr, ppy = _finite(sr_annual, "sr_annual"), _finite(periods_per_year, "periods_per_year")
    if sr <= 0.0 or ppy <= 0.0:
        raise ValueError("sr_annual and periods_per_year must be positive")
    s = sr / math.sqrt(ppy)
    exact = (_power_z(z, power) / s) ** 2 * (1.0 + 0.5 * s * s)
    return {"periods": int(math.ceil(exact - 1e-9)), "periods_exact": exact, "years": exact / ppy}


def paired_sharpe_slice_length(delta_sr_annual: float, correlation: float, periods_per_year: float = 252, z: float = 1.645,
                               power: float = 0.8, incumbent_sr_annual: float | None = None) -> dict:
    """Periods a fresh slice needs to confirm a Sharpe-ratio GAIN over a correlated incumbent.

    T = (z + z_power)^2 * v / d^2,   d = delta_sr_annual / sqrt(periods_per_year)
    v = 2 (1 - rho)                                        when the incumbent's level is not given
    v = 2 (1 - rho) + (a^2 + b^2 - 2 a b rho^2) / 2        with b = incumbent_sr_annual / sqrt(periods_per_year), a = b + d

    from Var(SRa_hat - SRb_hat) = v / T for i.i.d. normal returns (Jobson & Korkie 1981, Memmel
    2003).  ``correlation`` is the correlation of the two return streams: a challenger that is a
    variant of the incumbent (rho = 0.95) needs a twentieth of the data that two unrelated
    strategies do, which is why the gate is paired.  A gain of 0.5 in annual Sharpe on daily data
    needs about 12,460 days at rho = 0, 2,490 at 0.8 and 620 at 0.95.

    Without ``incumbent_sr_annual`` the Sharpe-squared terms are dropped.  They are never
    negative, so the short form is always too SHORT, by the factor
    1 + (a^2 + b^2 - 2 a b rho^2) / (4 (1 - rho)): about 1% for daily data with annual Sharpe
    ratios near 1 at rho = 0.9, but 17% for MONTHLY data with annual Sharpe ratios of 1 and 1.5 at
    rho = 0.9.  Pass the incumbent's level whenever the per-period Sharpe ratios are not tiny or
    the correlation is very high.  Positive autocorrelation lengthens both forms by about
    (1 + phi) / (1 - phi).

    Returns {periods (ceiling), periods_exact, years, variance_factor (v)}.  Raises ValueError
    unless the gain is positive, -1 <= correlation < 1 and 0 < power < 1.
    """
    delta, rho, ppy = _finite(delta_sr_annual, "delta_sr_annual"), _finite(correlation, "correlation"), _finite(periods_per_year, "periods_per_year")
    if delta <= 0.0 or ppy <= 0.0:
        raise ValueError("delta_sr_annual and periods_per_year must be positive")
    if not -1.0 <= rho < 1.0:
        raise ValueError("correlation must be in [-1, 1): identical streams have no difference to confirm")
    d = delta / math.sqrt(ppy)
    v = 2.0 * (1.0 - rho)
    if incumbent_sr_annual is not None:
        b = _finite(incumbent_sr_annual, "incumbent_sr_annual") / math.sqrt(ppy)
        a = b + d
        v += 0.5 * (a * a + b * b - 2.0 * a * b * rho * rho)
    exact = _power_z(z, power) ** 2 * v / (d * d)
    return {"periods": int(math.ceil(exact - 1e-9)), "periods_exact": exact, "years": exact / ppy, "variance_factor": v}


# -------------------------------------------------------------------- look-ahead


def _time_output(out: Any, n: int) -> np.ndarray:
    try:
        a = np.asarray(out, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("fn must return a numeric array whose first axis is time") from exc
    if a.ndim < 1 or a.shape[0] != n:
        raise ValueError(f"fn must return one output row per input row ({n}), got shape {a.shape}")
    return a.reshape(n, -1)


def _changed_rows(a: np.ndarray, b: np.ndarray, tol: float, rtol: float = 0.0) -> tuple[np.ndarray, float | None]:
    """Rows where the two outputs differ (NaN equals NaN), and the largest finite absolute difference."""
    same = (np.isnan(a) & np.isnan(b)) | (a == b)  # a == b also covers equal infinities, whose difference is NaN
    with np.errstate(invalid="ignore"):
        diff = np.abs(a - b)
        bad = ~same & ~(diff <= tol + rtol * np.abs(a))
    finite = diff[bad & np.isfinite(diff)]
    return bad.any(axis=1), (float(finite.max()) if finite.size else None)


def lookahead_check(fn: Callable[[np.ndarray], Any], data: Any, cut_points: Iterable[int], seed: int = 0, scale: float = 1.0,
                    tol: float = 0.0, truncation: bool = False, rtol: float = 0.0) -> dict:
    """Future-perturbation invariance: does anything a function outputs up to time t depend on data after t?

    ``fn`` maps an array whose first axis is time to an output with one row per input row (a
    signal, positions, features).  For each cut t in ``cut_points`` the rows after t are perturbed,
        data[t+1:] += scale * sd * N(0, 1),
    with sd the per-column standard deviation of the data (for a column that does not vary: its
    absolute level, or 1 if it is zero), ``fn`` is run again, and its output rows 0 .. t must be
    unchanged: |new - old| <= ``tol`` + ``rtol`` * |old|, by default exactly 0, with NaN equal to
    NaN and equal infinities equal.  A full-sample z-score,
    a centred window, a scaler or model fitted on all the data, and a signal read one bar ahead
    all fail.

    ``truncation=True`` adds the companion test fn(data[:t+1]) == fn(data)[:t+1], which also catches
    dependence on how much future data EXISTS (a rule keyed to the length of the array), something
    noise cannot reveal.  ``fn`` is first run twice on the same data: if the two outputs differ it
    is not deterministic, nothing can be concluded, and that is reported as a violation.

    Returns {ok, violations, cuts_checked, ...}; each violation is {kind ('perturbation',
    'truncation' or 'nondeterministic'), cut, first_index (earliest output row that changed),
    n_rows_changed, max_abs_diff}.

    What a pass does not cover.  Only these cuts and this noise were tried.  A signal applied to
    the SAME bar it was computed on (P&L_t = position_t * return_t) uses no data after t and
    passes; test alignment separately by lagging the signal one more bar and looking for a
    collapse.  Look-ahead baked into the DATA before it reached ``fn`` (restated fundamentals,
    survivorship, a universe chosen with hindsight) is invisible here.  Use ``tol`` or ``rtol``
    only for functions whose floating-point path legitimately depends on array length (FFT
    filters, reverse cumulative sums): 1e-12 relative is ample, and a real leak is far larger.

    Raises ValueError if the data has fewer than 2 rows, a cut is outside 0 .. n - 2 (a cut needs
    at least one later row to perturb), no cut is given, a tolerance is negative, or ``fn`` does
    not return one numeric row per input row.  Exceptions raised by ``fn`` propagate.
    """
    try:
        x = np.array(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("data must be a numeric array whose first axis is time") from exc
    if x.ndim < 1 or x.shape[0] < 2:
        raise ValueError("data needs at least 2 rows along its first axis")
    n = x.shape[0]
    cuts = sorted({_as_int(c, "cut point") for c in cut_points})
    if not cuts:
        raise ValueError("at least one cut point is needed")
    if cuts[0] < 0 or cuts[-1] > n - 2:
        raise ValueError(f"cut points must lie in 0 .. {n - 2} so that at least one later row can be perturbed")
    scale, tol, rtol = _finite(scale, "scale"), _finite(tol, "tol"), _finite(rtol, "rtol")
    if scale <= 0.0 or tol < 0.0 or rtol < 0.0:
        raise ValueError("scale must be positive and the tolerances must not be negative")

    base = _time_output(fn(x.copy()), n)
    again = _time_output(fn(x.copy()), n)
    report = {"ok": True, "violations": [], "cuts_checked": 0, "n": int(n), "seed": int(seed), "scale": scale, "tol": tol,
              "rtol": rtol, "truncation": bool(truncation)}
    rows, worst = _changed_rows(base, again, 0.0)
    if rows.any():
        report.update(ok=False, violations=[{"kind": "nondeterministic", "cut": None, "first_index": int(np.argmax(rows)),
                                             "n_rows_changed": int(rows.sum()), "max_abs_diff": worst}])
        return report

    known = np.isfinite(x)
    filled = np.where(known, x, 0.0)
    count = np.maximum(known.sum(axis=0), 1)
    centre = filled.sum(axis=0) / count
    sd = np.sqrt((np.where(known, x - centre, 0.0) ** 2).sum(axis=0) / count)
    size = np.abs(filled).max(axis=0)
    size = np.where(size > 0.0, size, 1.0)
    sd = np.where(sd > _REL_TOL * size, sd, size)  # a column that does not vary is shocked at its own magnitude
    rng = np.random.default_rng(seed)
    violations: list[dict] = []

    def compare(kind: str, cut: int, out: np.ndarray) -> None:
        changed, biggest = _changed_rows(base[:cut + 1], out[:cut + 1], tol, rtol)
        if changed.any():
            violations.append({"kind": kind, "cut": int(cut), "first_index": int(np.argmax(changed)),
                               "n_rows_changed": int(changed.sum()), "max_abs_diff": biggest})

    for cut in cuts:
        shocked = x.copy()
        shocked[cut + 1:] += rng.standard_normal(shocked[cut + 1:].shape) * sd * scale
        compare("perturbation", cut, _time_output(fn(shocked), n))
        if truncation:
            compare("truncation", cut, _time_output(fn(x[:cut + 1].copy()), cut + 1))
    report.update(ok=not violations, violations=violations, cuts_checked=len(cuts))
    return report


# ------------------------------------------------------------- certificate profile

# Below this many observations no Sharpe-ratio statistic is reported in a certificate: the
# formulas are asymptotic, three or five returns can produce any PSR, and a certificate turns a
# number into a verdict.  Between this floor and about 30 the statistics are reported with a warning.
_MIN_OBS = 10

# The SPA test studentises inside every resample, which costs a Fourier transform of the whole
# T x N matrix per resample.  The certificate spends at most _SPA_WORK cell-resamples on it (but
# never fewer than 199 resamples), and above _SPA_MAX_CELLS cells it leaves the test out and says
# so, rather than fall back to the cheaper full-sample studentisation, which over-rejects.
_SPA_MAX_CELLS = 10_000_000
_SPA_WORK = 300_000_000


def _attempt(reasons: dict, field: str, fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception as exc:  # the certificate must survive any statistics failure
        reasons[field] = f"{type(exc).__name__}: {exc}"
        return None


def certificate_profile(champion_selection_returns: Any, trial_matrix: Any = None, vault_returns: Any = None,
                        periods_per_year: float = 252.0, seed: int = 0, B: int = 1000, benchmark_returns: Any = None) -> dict:
    """Everything the final certificate says about a trading champion's multiplicity-adjusted evidence, in one dict.

    Inputs: the champion's per-period returns on the selection split, the T x N matrix of every
    trial's returns on that split (from the trial ledger; the champion is normally one column),
    its returns on the vault if the vault has been opened, and optionally the benchmark's (the
    baseline's) returns on the selection split.

    Fields (None, with an entry in ``reasons``, whenever one cannot be computed; this function
    never raises):

    selection, selection_sharpe, selection_sharpe_annual   ``sharpe_stats`` of the champion.
    t_stat, passes_t3_hurdle     SR * sqrt(n) against the Harvey-Liu-Zhu hurdle of 3.
    psr                          PSR against 0: no allowance for the search.
    trials, effective_trials, avg_trial_correlation   ``effective_trials`` of the matrix.
    expected_max_sharpe(_annual) the Sharpe ratio expected from the best trial with no skill.
    dsr, dsr_detail              ``dsr_from_trials``; the bar is 0.95.
    pbo, pbo_detail              ``pbo_cscv`` with 16 blocks (8 below 64 rows); needs at least
                                 4 trials and 32 rows.
    reality_check_p, spa_p       ``reality_check`` and the consistent ``spa_test`` p-value, ``B``
                                 resamples; they need 20 rows.  With ``benchmark_returns`` (as
                                 many rows as the matrix) the trials are tested against it, H0:
                                 no trial beats the benchmark; without it against ZERO, H0: no
                                 trial has a positive mean return, which a rising market alone
                                 rejects for long-only trials.  ``bootstrap_null`` says which.
                                 The SPA test uses fewer resamples (never under 199) on large
                                 matrices and is left out above 10 million cells.
    min_track_record_length, vault_n, vault_long_enough   MinTRL of the selection Sharpe ratio
                                 against 0 at 95%, compared with the number of vault rows.
    vault                        Sharpe statistics and PSR of the vault returns.
    warnings                     plain-language statements of what the numbers do not support.

    A champion with fewer than 10 selection observations gets its descriptive statistics and
    nothing else: t_stat, psr, dsr and min_track_record_length are None.  If the champion's
    returns have as many rows as the matrix and match none of its columns, the champion is added
    as one more trial (it was a trial).  The selection statistics describe data the champion was
    CHOSEN on; only the vault is an unbiased estimate.
    """
    reasons: dict[str, str] = {}
    warnings: list[str] = []
    keys = ["selection", "selection_sharpe", "selection_sharpe_annual", "t_stat", "passes_t3_hurdle", "psr", "trials",
            "effective_trials", "avg_trial_correlation", "effective_trials_detail", "expected_max_sharpe",
            "expected_max_sharpe_annual", "dsr", "dsr_detail", "pbo", "pbo_detail", "reality_check_p", "reality_check_detail",
            "spa_p", "spa_detail", "bootstrap_null", "min_track_record_length", "vault_n", "vault_long_enough", "vault"]
    out: dict[str, Any] = dict.fromkeys(keys)
    try:
        ppy = float(periods_per_year)
        if not (math.isfinite(ppy) and ppy > 0.0):
            raise ValueError
    except (TypeError, ValueError):
        ppy = 1.0
        warnings.append("periods_per_year was not a positive number; 1 was used, so 'annual' figures are per period.")
    out["periods_per_year"] = ppy
    ann = math.sqrt(ppy)

    # ---- the champion on the selection split
    champ = None
    if champion_selection_returns is None:
        reasons["selection"] = "no champion selection returns were given"
    else:
        champ = _attempt(reasons, "selection", lambda: as_array(champion_selection_returns))
    stats = None
    if champ is not None:
        stats = sharpe_stats(champ, ppy)
        if stats["degenerate"]:
            reasons["selection"] = "the champion's selection returns have fewer than 2 observations or no variation"
            stats = None
    usable = stats is not None and stats["n"] >= _MIN_OBS
    no_stats = reasons.get("selection", "no usable champion selection returns")
    if stats is not None:
        out.update({"selection": stats, "selection_sharpe": stats["sr"], "selection_sharpe_annual": stats["sr_annual"]})
        if not usable:
            no_stats = (f"only {stats['n']} selection observations; at least {_MIN_OBS} are needed before any Sharpe-ratio "
                        "statistic means anything")
            warnings.append(f"Only {stats['n']} selection observations: no significance statistic is reported for the champion.")
    else:
        reasons["selection_sharpe"] = reasons["selection_sharpe_annual"] = no_stats
    if usable:
        t = sharpe_t_stat(stats["sr"], stats["n"])
        out.update({"t_stat": t["t"], "passes_t3_hurdle": t["passes_hurdle"],
                    "psr": _attempt(reasons, "psr", lambda: psr(stats["sr"], stats["n"], stats["skew"], stats["kurt"], 0.0))})
        if stats["n"] < 30:
            warnings.append(f"Only {stats['n']} selection observations: skewness, kurtosis and every normal approximation "
                            "here are unreliable below about 30.")
        if stats["sr"] <= 0.0:
            warnings.append("The champion's selection Sharpe ratio is not positive.")
        elif not t["passes_hurdle"]:
            warnings.append(f"The selection t-statistic is {t['t']:.2f}, below the hurdle of {HLZ_T_HURDLE:g} that a "
                            "newly mined strategy should clear.")
    else:
        for field in ("t_stat", "passes_t3_hurdle", "psr"):
            reasons[field] = no_stats

    # ---- the trials
    x = None
    if trial_matrix is None:
        reasons["trials"] = "no trial matrix was given, so the number and dispersion of trials are unknown"
        warnings.append("No trial matrix: the search behind this champion is not accounted for. PSR and the t-statistic "
                        "ignore selection and overstate the evidence.")
    else:
        x = _attempt(reasons, "trials", lambda: _as_matrix(trial_matrix, "trial_matrix", min_rows=1))
    if x is not None and champ is not None:
        if champ.size == x.shape[0]:
            tol = 1e-9 * max(float(np.abs(champ).max()), 1e-300)
            if not np.any(np.all(np.abs(x - champ[:, None]) <= tol, axis=0)):
                x = np.column_stack([x, champ])
                warnings.append("The champion's selection returns match no column of the trial matrix; it was added "
                                "as one more trial.")
        else:
            warnings.append(f"The champion has {champ.size} selection rows and the trial matrix {x.shape[0]}; trial "
                            "statistics use the matrix as given.")
    if x is not None:
        rows, n_trials = x.shape
        out["trials"] = int(n_trials)
        eff = _attempt(reasons, "effective_trials", lambda: effective_trials(x, seed=seed))
        if eff is not None:
            out.update({"effective_trials": eff["n_eff"], "avg_trial_correlation": eff["avg_corr"], "effective_trials_detail": eff})
            if eff["avg_corr"] is None:
                reasons["avg_trial_correlation"] = "fewer than two trials with any variation"
            if eff["n_varying"] < eff["n"]:
                warnings.append(f"{eff['n'] - eff['n_varying']} of {eff['n']} trials have no variation in their returns "
                                "(they never traded) and are not counted as independent trials.")
            if eff["n_varying"] <= 1:
                warnings.append("Only one trial with any variation is on record, so nothing is deflated: the deflated "
                                "Sharpe ratio equals the plain PSR. If more strategies were tried than were recorded, both "
                                "overstate the evidence.")
        else:
            for field in ("avg_trial_correlation", "effective_trials_detail"):
                reasons[field] = reasons["effective_trials"]

        if not usable:
            reasons["dsr"] = no_stats
        elif eff is None:
            reasons["dsr"] = reasons["effective_trials"]
        else:
            detail = _attempt(reasons, "dsr", lambda: _dsr_given_trials(stats, x, eff))
            if detail is not None:
                out.update({"dsr": detail["dsr"], "dsr_detail": detail, "expected_max_sharpe": detail["sr0"],
                            "expected_max_sharpe_annual": detail["sr0"] * ann})
                if detail["dsr"] < DSR_BAR:
                    warnings.append(f"Deflated Sharpe ratio {detail['dsr']:.3f} is below {DSR_BAR:g}: the selection Sharpe "
                                    f"ratio is not distinguishable from the best of {detail['n_trials']:.1f} effective "
                                    f"trials with no skill (expected maximum {detail['sr0'] * ann:.2f} annual).")
        if out["dsr"] is None:
            for field in ("dsr_detail", "expected_max_sharpe", "expected_max_sharpe_annual"):
                reasons[field] = reasons.get("dsr", "not computed")

        if n_trials < 4:
            reasons["pbo"] = f"PBO needs at least 4 trials; there are {n_trials}"
        elif rows < 32:
            reasons["pbo"] = f"PBO needs at least 32 rows; there are {rows}"
        else:
            pbo = _attempt(reasons, "pbo", lambda: pbo_cscv(x, n_blocks=16 if rows >= 64 else 8, seed=seed))
            if pbo is not None:
                out.update({"pbo": pbo["pbo"], "pbo_detail": pbo})
                if pbo["pbo"] >= PBO_HIGH and pbo["prob_oos_loss"] <= 0.1:
                    warnings.append(f"Probability of backtest overfitting {pbo['pbo']:.2f}, although the in-sample winner made "
                                    f"an out-of-sample loss in only {pbo['prob_oos_loss']:.0%} of the splits: the trials look "
                                    "like near-duplicates of one profitable idea, which PBO cannot tell from overfitting. "
                                    "Keep one trial per line of search and read it again.")
                elif pbo["pbo"] >= PBO_HIGH:
                    warnings.append(f"Probability of backtest overfitting {pbo['pbo']:.2f}: the in-sample winner ranks at or "
                                    "below the out-of-sample median about as often as chance, and it made an out-of-sample "
                                    f"loss in {pbo['prob_oos_loss']:.0%} of the splits. Selection among these trials is not "
                                    "adding value.")
                elif pbo["pbo"] > PBO_LOW:
                    warnings.append(f"Probability of backtest overfitting {pbo['pbo']:.2f} is inconclusive: its standard "
                                    f"deviation under pure noise is about 0.2, so only values at or below {PBO_LOW:g} are "
                                    "reassuring.")
        if out["pbo"] is None:
            reasons["pbo_detail"] = reasons.get("pbo", "not computed")

        if rows < 20:
            reasons["reality_check_p"] = reasons["spa_p"] = f"the bootstrap tests need at least 20 rows; there are {rows}"
            reasons["bootstrap_null"] = reasons["reality_check_p"]
        else:
            excess, null = x, "no trial beats zero"
            if benchmark_returns is not None:
                bench = _attempt({}, "benchmark", lambda: as_array(benchmark_returns))
                if bench is not None and bench.size == rows:
                    excess, null = x - bench[:, None], "no trial beats the benchmark"
                else:
                    warnings.append("The benchmark returns are unusable or do not have one row per row of the trial matrix; "
                                    "the bootstrap tests compare the trials with zero instead.")
            out["bootstrap_null"] = null
            reps = _attempt(reasons, "reality_check_p", lambda: max(99, _as_int(B, "B")))
            rc = spa = None
            if reps is not None:
                rc = _attempt(reasons, "reality_check_p", lambda: reality_check(excess, B=reps, seed=seed))
            if rc is None:
                reasons["spa_p"] = reasons["reality_check_p"]
            elif rows * n_trials > _SPA_MAX_CELLS:
                reasons["spa_p"] = (f"the trial matrix has {rows * n_trials} cells, more than the {_SPA_MAX_CELLS} this "
                                    "profile studentises by resampling; run spa_test on it directly")
            else:
                spa_reps = int(min(reps, max(199, _SPA_WORK // (rows * n_trials))))
                spa = _attempt(reasons, "spa_p", lambda: spa_test(excess, B=spa_reps, seed=seed))
            if rc is not None:
                out.update({"reality_check_p": rc["p_value"], "reality_check_detail": rc})
                rc_fails = rc["p_value"] > 0.05
                if spa is None:
                    if rc_fails:
                        warnings.append(f"The Reality Check does not reject '{null}' at 5% "
                                        f"(p = {rc['p_value']:.3f}) and the SPA test was not run.")
                else:
                    out.update({"spa_p": spa["p_consistent"], "spa_detail": spa})
                    spa_fails = spa["p_consistent"] > 0.05
                    if rc_fails and spa_fails:
                        warnings.append(f"Neither the Reality Check (p = {rc['p_value']:.3f}) nor the SPA test (p = "
                                        f"{spa['p_consistent']:.3f}) rejects '{null}' at 5%: the best trial's "
                                        "edge is within what the search alone produces.")
                    elif rc_fails:
                        warnings.append(f"The Reality Check does not reject (p = {rc['p_value']:.3f}) although the SPA test "
                                        f"does (p = {spa['p_consistent']:.3f}): poor or very volatile trials are masking the "
                                        "best one in the unstudentised test.")
                    elif spa_fails:
                        warnings.append(f"The SPA test does not reject '{null}' at 5% (p = "
                                        f"{spa['p_consistent']:.3f}) although the Reality Check does (p = {rc['p_value']:.3f}): "
                                        "the two disagree, so the best trial's edge is at most borderline.")
        for field, detail_field in (("reality_check_p", "reality_check_detail"), ("spa_p", "spa_detail")):
            if out[field] is None:
                reasons[detail_field] = reasons.get(field, "not computed")
    else:
        for field in ("effective_trials", "avg_trial_correlation", "effective_trials_detail", "expected_max_sharpe",
                      "expected_max_sharpe_annual", "dsr", "dsr_detail", "pbo", "pbo_detail", "reality_check_p",
                      "reality_check_detail", "spa_p", "spa_detail", "bootstrap_null"):
            reasons[field] = reasons.get("trials", "no usable trial matrix")

    # ---- the vault
    vault = None
    if vault_returns is None:
        reasons["vault"] = reasons["vault_n"] = "no vault returns were given (the vault has not been opened)"
    else:
        vault = _attempt(reasons, "vault", lambda: as_array(vault_returns))
        if vault is None:
            reasons["vault_n"] = reasons["vault"]
    if vault is not None:
        out["vault_n"] = int(vault.size)
        vs = sharpe_stats(vault, ppy)
        if vs["degenerate"]:
            reasons["vault"] = "the vault returns have fewer than 2 observations or no variation"
        else:
            vs["psr"] = psr(vs["sr"], vs["n"], vs["skew"], vs["kurt"], 0.0) if vs["n"] >= _MIN_OBS else None
            out["vault"] = vs
            if vs["psr"] is None:
                reasons["vault.psr"] = f"only {vs['n']} vault observations; at least {_MIN_OBS} are needed"
            if usable and stats["sr"] > 0.0 and vs["sr"] < 0.5 * stats["sr"]:
                warnings.append(f"The vault Sharpe ratio ({vs['sr_annual']:.2f} annual) is less than half the selection "
                                f"Sharpe ratio ({stats['sr_annual']:.2f}): most of the selection figure did not carry over.")
    if not usable:
        reasons["min_track_record_length"] = no_stats
    else:
        trl = _attempt(reasons, "min_track_record_length",
                       lambda: min_track_record_length(stats["sr"], 0.0, stats["skew"], stats["kurt"], 0.05))
        if trl is not None and trl["min_trl"] is None:
            reasons["min_track_record_length"] = trl["reason"]
        elif trl is not None:
            out["min_track_record_length"] = trl["min_trl"]
            if vault is not None:
                out["vault_long_enough"] = bool(vault.size >= trl["min_trl"])
                if not out["vault_long_enough"]:
                    warnings.append(f"The vault has {vault.size} rows; a Sharpe ratio of {stats['sr_annual']:.2f} annual with "
                                    f"these tails needs {trl['min_trl']:.0f} to be distinguished from zero at 95%. A vault "
                                    "this short cannot confirm the champion on its own Sharpe ratio.")
    if out["vault_long_enough"] is None:
        reasons["vault_long_enough"] = reasons.get("min_track_record_length") or reasons.get("vault_n") or "not computed"

    out["reasons"] = {k: v for k, v in reasons.items() if out.get(k) is None}
    out["warnings"] = warnings
    return _json_safe(out)
