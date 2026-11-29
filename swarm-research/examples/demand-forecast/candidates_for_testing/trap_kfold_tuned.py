"""TRAP (random k-fold tuning): a level table by calendar bin, with the bin width "validated" by shuffled folds.

    forecast[s, d] = table[s, bin(d)] * exp( w_s[weekday] + b_s promo + p_s log(price / usual price) + h_s holiday )

The table is the model's memory of the level in each ``BIN_DAYS``-day bin of the calendar.  The
width was chosen by random 5-fold cross-validation over (series, day) cells, which predicts a
held-out day from its neighbours in the same bin.  Those neighbours share the day's demand shocks,
so the "validation" error is far below what the model can do when it has to look forward
(tools/prove.py prints both).  That is leakage across time: a forecast has no neighbours on the far
side of the target day.

On the dev split the origins lie inside the data ``fit`` saw, the table already contains the days
to be forecast, and the score is better than a forecaster who knew the true model could achieve.
After the end of the table the only level available is the last bin, frozen at whatever it was.
"""

import numpy as np

HORIZON = 7
BIN_DAYS = 14  # chosen by random 5-fold cross-validation from 7, 14, 28, 56, 112 and 364
RIDGE = 4.0
LOW_VOLUME = 5.0

_MODEL = {}


def _design(dow, promo, price, holiday, usual_price):
    n_series, n_days = promo.shape
    x = np.zeros((n_series, n_days, 10))
    x[:, np.arange(n_days), dow] = 1.0
    x[:, :, 7] = promo
    x[:, :, 8] = np.log(price / usual_price[:, None])
    x[:, :, 9] = holiday[None, :]
    return x


def _linear(x, coef):
    return np.matmul(x, coef[:, :, None])[:, :, 0]


def fit_model(train, weight, bin_days):
    """Effects and the binned level table from the cells with ``weight`` 1 (0 = held out)."""
    y = train["demand"]
    n_days = y.shape[1]
    usual_price = np.median(train["price"], axis=1)
    x = _design(train["dow"], train["promo"], train["price"], train["holiday"], usual_price)
    xt = np.transpose(x, (0, 2, 1))
    bins = np.arange(n_days) // bin_days
    onehot = (bins[:, None] == np.arange(bins[-1] + 1)[None, :]).astype(float)  # [n_days, n_bins]
    coef = np.zeros((y.shape[0], 10))
    target = np.zeros(10)
    penalty = np.diag([0.0] * 7 + [RIDGE] * 3)
    table = None
    for _ in range(4):
        effect = np.exp(_linear(x, coef))
        num, den = (weight * y) @ onehot, (weight * effect) @ onehot
        overall = (weight * y).sum(axis=1) / np.maximum((weight * effect).sum(axis=1), 1e-9)
        table = np.where(den > 0, num / np.maximum(den, 1e-9), overall[:, None])  # Poisson MLE of the level in each bin
        level = np.maximum(table[:, bins], 1e-3)
        for _ in range(6):
            eta = np.clip(_linear(x, coef), -4.0, 4.0)
            mu = np.maximum(level * np.exp(eta), 1e-6)
            z = eta + (y - mu) / mu
            a = np.matmul(xt * (weight * mu)[:, None, :], x) + penalty[None, :, :]
            b = np.matmul(xt, (weight * mu * z)[:, :, None])[:, :, 0] + (penalty @ target)[None, :]
            coef = np.linalg.solve(a, b[:, :, None])[:, :, 0]
        target = np.concatenate([np.zeros(7), np.median(coef[:, 7:], axis=0)])
    return {"coef": coef, "usual_price": usual_price, "table": table, "bin_days": int(bin_days),
            "first_day": int(train["day"][0]), "low_volume": y.mean(axis=1) < LOW_VOLUME}


def forecast(model, day, dow, promo, price, holiday):
    """Model forecast for the given days (any days: beyond the table the last bin is used)."""
    effect = np.exp(_linear(_design(dow, promo, price, holiday, model["usual_price"]), model["coef"]))
    bins = np.clip((np.asarray(day) - model["first_day"]) // model["bin_days"], 0, model["table"].shape[1] - 1)
    rate = model["table"][:, bins] * effect
    count_median = np.maximum(np.floor(rate + 1.0 / 3.0 - 0.02 / np.maximum(rate, 1e-9)), 0.0)
    return np.where(model["low_volume"][:, None], count_median, rate)


def fit(train):
    _MODEL.clear()
    _MODEL.update(fit_model(train, np.ones(train["demand"].shape), BIN_DAYS))


def predict(history, future):
    return forecast(_MODEL, future["day"], future["dow"], future["promo"], future["price"], future["holiday"])
