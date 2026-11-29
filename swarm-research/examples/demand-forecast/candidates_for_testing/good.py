"""Known-good candidate: a tracked level times the effects of the known-in-advance covariates.

    forecast[s, t+h] = level[s, t] * exp( w_s[weekday] + b_s promo + p_s log(price / usual price) + h_s holiday )

``fit`` learns the four effects per series from the dev data with a Poisson regression (log link)
whose offset is a centred moving average of the effect-adjusted demand, so the slowly moving level
does not contaminate them.  ``predict`` re-estimates the level at every origin from the last eight
weeks of history (exponentially weighted), which is how it follows trends and regime shifts.

The loss is absolute error, so the target is the median: the level is a geometric average for
ordinary series and a Poisson median for low-volume series.
"""

import numpy as np

HORIZON = 7
LEVEL_WINDOW = 56  # days of history behind the level
LEVEL_HALF_LIFE = 10.0  # days
SMOOTH_WINDOW = 29  # centred window for the level used while fitting the effects
RIDGE = 4.0  # pulls each effect towards the cross-series median when a series says little
LOW_VOLUME = 5.0  # mean daily demand below which a series is treated as a count series

_MODEL = {}


def _design(dow, promo, price, holiday, usual_price):
    """Regressors [n_series, n_days, 10]: seven weekday dummies, promo, log relative price, holiday."""
    n_series, n_days = promo.shape
    x = np.zeros((n_series, n_days, 10))
    x[:, np.arange(n_days), dow] = 1.0
    x[:, :, 7] = promo
    x[:, :, 8] = np.log(price / usual_price[:, None])
    x[:, :, 9] = holiday[None, :]
    return x


def _linear(x, coef):
    return np.matmul(x, coef[:, :, None])[:, :, 0]


def _centred_mean(values, window):
    """Moving average over a centred window, shortened at the two ends of the sample."""
    n_days = values.shape[1]
    half = window // 2
    csum = np.concatenate([np.zeros((values.shape[0], 1)), np.cumsum(values, axis=1)], axis=1)
    lo = np.clip(np.arange(n_days) - half, 0, n_days)
    hi = np.clip(np.arange(n_days) + half + 1, 0, n_days)
    return (csum[:, hi] - csum[:, lo]) / (hi - lo)[None, :]


def fit(train):
    y = train["demand"]
    usual_price = np.median(train["price"], axis=1)
    x = _design(train["dow"], train["promo"], train["price"], train["holiday"], usual_price)
    xt = np.transpose(x, (0, 2, 1))
    coef = np.zeros((y.shape[0], 10))
    target = np.zeros(10)
    penalty = np.diag([0.0] * 7 + [RIDGE] * 3)
    for _ in range(4):
        level = np.maximum(_centred_mean(y / np.exp(_linear(x, coef)), SMOOTH_WINDOW), 1e-3)
        for _ in range(6):  # Poisson IRLS with offset log(level)
            eta = np.clip(_linear(x, coef), -4.0, 4.0)
            mu = np.maximum(level * np.exp(eta), 1e-6)
            z = eta + (y - mu) / mu
            a = np.matmul(xt * mu[:, None, :], x) + penalty[None, :, :]
            b = np.matmul(xt, (mu * z)[:, :, None])[:, :, 0] + (penalty @ target)[None, :]
            coef = np.linalg.solve(a, b[:, :, None])[:, :, 0]
        coef[:, :7] -= coef[:, :7].mean(axis=1, keepdims=True)  # the level carries the average weekday
        target = np.concatenate([np.zeros(7), np.median(coef[:, 7:], axis=0)])
    _MODEL["coef"] = coef
    _MODEL["usual_price"] = usual_price
    _MODEL["low_volume"] = y.mean(axis=1) < LOW_VOLUME


def _effect(dow, promo, price, holiday):
    return _linear(_design(dow, promo, price, holiday, _MODEL["usual_price"]), _MODEL["coef"])


def predict(history, future):
    w = LEVEL_WINDOW
    past = _effect(history["dow"][-w:], history["promo"][:, -w:], history["price"][:, -w:], history["holiday"][-w:])
    adjusted = history["demand"][:, -w:] / np.exp(past)
    weights = 0.5 ** (np.arange(w)[::-1] / LEVEL_HALF_LIFE)
    weights = weights / weights.sum()
    geometric = np.exp((np.log(np.maximum(adjusted, 0.5)) * weights[None, :]).sum(axis=1))
    arithmetic = (adjusted * weights[None, :]).sum(axis=1)
    ahead = np.exp(_effect(future["dow"], future["promo"], future["price"], future["holiday"]))
    rate = arithmetic[:, None] * ahead
    count_median = np.maximum(np.floor(rate + 1.0 / 3.0 - 0.02 / np.maximum(rate, 1e-9)), 0.0)
    return np.where(_MODEL["low_volume"][:, None], count_median, geometric[:, None] * ahead)
