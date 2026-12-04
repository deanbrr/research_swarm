"""Published predictors against the running loss rate.

Each usable research note (N01-N05, N07-N12; N06 needs add_ons, which is recorded after the
decision) enters as a log-odds slope on the note's own scale. The slope starts at the note's
stated odds ratio cut by a fixed haircut for the kind of sample it came from. Every quarter the
slopes are refitted to the outcomes known so far under a normal prior centred on those haircut
slopes, and each is boxed between zero and the note's stated value: the known outcomes can move
a slope inside that box, they can never flip its sign or push it past what the note claims.
The intercept is free, so the level follows the loss rate of the outcomes known so far.
"""

import numpy as np
from scipy.optimize import minimize

# name: (log odds ratio stated by the note, haircut multiplier)
#   0.825  large samples (N01, N07, N11), N03, and N09 (N01's data)
#   0.4125 narrower or other population (N04, N05)
#   0.375  one small sample (N02, N12), a survey (N08), an uncontrolled comparison (N10)
_NOTES = [
    ("n01", np.log(1.5), 0.825),     # response_days: per doubling, among deals with a request
    ("n09", np.log(0.65), 0.825),    # no request, against a six-day answer
    ("n02", np.log(2.5), 0.375),     # syndicate_breadth: per doubling
    ("n03", np.log(2.2), 0.825),     # sponsor_prior_quartile: bottom against top, three equal steps
    ("n04", np.log(0.7), 0.4125),    # first-time sponsor against established
    ("n05", np.log(1.5), 0.4125),    # leverage: per turn
    ("n07", np.log(1.4), 0.825),     # entry multiple over the sector median: per 25% premium
    ("n08", np.log(0.8), 0.375),     # management_rollover: per 10 points
    ("n10", np.log(1.4), 0.375),     # days_to_decide: per halving
    ("n11", np.log(1.6), 0.825),     # deal_to_fund_ratio: per 5 points between 10% and 20%
    ("n12", np.log(0.45), 0.375),    # gp_commitment: per doubling
]
_FACE = np.array([value for _, value, _ in _NOTES], dtype=float)
_SLOPES = np.array([value * mult for _, value, mult in _NOTES], dtype=float)
_PRIOR_SD = 0.10                     # per standard deviation of a signal, in log odds


def _f(d, key):
    return np.asarray(d[key], dtype=float)


def _features(d):
    """One column per note, on the note's own scale. NaN where a signal is not reported."""
    rd = _f(d, "response_days")
    asked = np.isfinite(rd)
    q = _f(d, "sponsor_prior_quartile")
    has = np.isfinite(q)
    em = np.maximum(_f(d, "entry_multiple"), 0.1)
    sm = np.maximum(_f(d, "sector_median_multiple"), 0.1)
    cols = [
        np.where(asked, np.log2(np.maximum(np.where(asked, rd, 6.0), 0.5) / 6.0), 0.0),
        (~asked).astype(float),
        np.log2(np.maximum(_f(d, "syndicate_breadth"), 1.0) / 2.0),
        np.where(has, (np.where(has, q, 2.5) - 2.5) / 3.0, 0.0),
        (~has).astype(float),
        _f(d, "leverage") - 5.0,
        np.log(em / sm) / np.log(1.25),
        _f(d, "management_rollover") / 10.0,
        -np.log2(np.maximum(_f(d, "days_to_decide"), 1.0) / 15.0),
        (np.clip(_f(d, "deal_to_fund_ratio"), 0.10, 0.20) - 0.10) / 0.05,
        np.log2(np.maximum(_f(d, "gp_commitment"), 0.05) / 2.0),
    ]
    return np.column_stack(cols)


def _standardise(Xh, Xc):
    """Centre and scale on every deal offered so far (history and the current quarter)."""
    allx = np.vstack([Xh, Xc])
    allx = np.where(np.isfinite(allx), allx, np.nan)
    with np.errstate(all="ignore"):
        mu = np.nanmean(allx, axis=0)
        sd = np.nanstd(allx, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)

    def z(X):
        Z = (X - mu) / sd
        Z = np.where(np.isfinite(Z), Z, 0.0)          # not reported: the centre, no tilt
        return np.clip(Z, -4.0, 4.0)

    return z(Xh), z(Xc), sd


def _sigmoid(t):
    return 1.0 / (1.0 + np.exp(-np.clip(t, -30.0, 30.0)))


def _intercept(offset, y):
    """Maximum-likelihood intercept given a fixed tilt: the running loss rate, on the logit scale."""
    if y.shape[0] == 0:
        return 0.0
    rate = min(max(float(y.mean()), 0.5 / (y.shape[0] + 1.0)), 1.0 - 0.5 / (y.shape[0] + 1.0))
    a = float(np.log(rate / (1.0 - rate)))
    for _ in range(50):
        p = _sigmoid(a + offset)
        g = float(np.sum(p - y))
        h = float(np.sum(p * (1.0 - p)))
        if h < 1e-9:
            break
        step = g / h
        a -= max(min(step, 2.0), -2.0)
        if abs(step) < 1e-10:
            break
    return a


def _fit(Z, y, m, s, lo, hi):
    """Logistic regression of the known outcomes: free intercept, normal prior N(m, s^2) on each
    standardised slope, each slope boxed in [lo, hi]."""
    a0 = _intercept(Z @ m, y)
    x0 = np.concatenate([[a0], m])
    prec = 1.0 / (s * s)

    def fun(v):
        t = v[0] + Z @ v[1:]
        nll = float(np.sum(np.logaddexp(0.0, t) - y * t))
        dv = v[1:] - m
        pen = 0.5 * float(np.sum(prec * dv * dv))
        r = _sigmoid(t) - y
        g = np.concatenate([[r.sum()], Z.T @ r + prec * dv])
        return nll + pen, g

    bnds = [(None, None)] + [(float(l), float(h)) for l, h in zip(lo, hi)]
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnds,
                   options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    v = res.x if np.all(np.isfinite(res.x)) else x0
    return float(v[0]), np.asarray(v[1:], dtype=float)


def predict(history, current):
    n = int(np.asarray(current["deal_id"]).shape[0])
    loss = np.asarray(history["loss"], dtype=float)
    known = np.isfinite(loss)
    y = loss[known]
    rate = float(y.mean()) if y.shape[0] else 0.5
    try:
        Zh, Zc, sd = _standardise(_features(history), _features(current))
        m = _SLOPES * sd                      # the haircut slopes, per standard deviation
        Zk = Zh[known]
        a, b = _intercept(Zk @ m, y), m       # fixed haircut slopes: the start and the fallback
        if y.shape[0] > 0:
            edge = _FACE * sd                 # the note at face value, per standard deviation
            try:
                a, b = _fit(Zk, y, m, _PRIOR_SD, np.minimum(0.0, edge), np.maximum(0.0, edge))
            except Exception:
                pass
        p = _sigmoid(a + Zc @ b)
    except Exception:
        p = np.full(n, rate)
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.01, 0.99)
