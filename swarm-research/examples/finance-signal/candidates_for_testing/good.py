"""Test candidate: uses the planted effect sensibly.  SPOILER - not for the swarm.

Two signals, both real on every split:

* f03, linearly (the baseline's feature);
* the product f07 * f10, an interaction that neither feature shows on its own.

``fit`` estimates one coefficient for each by least squares on the dev period, with returns divided
by each asset's volatility.  ``positions`` smooths each signal over time with an exponential moving
average before combining them: the signals are persistent, so a smoothed book earns nearly the same
gross return while trading far less (average turnover 0.17 a day against the baseline's 0.42).
The smoothing weight sits on the plateau of a grid run on the dev split (net Sharpe on dev:
0.15 -> 2.99, 0.2 -> 3.06, 0.3 -> 3.04, 0.4 -> 2.95, 0.6 -> 2.68, no smoothing -> 2.03).

The function is a pure function of the history it is given (no state between calls).
"""

import numpy as np

SLOW = 3            # f03
PAIR = (7, 10)      # f07 * f10
EMA_WEIGHT = 0.3    # weight of the newest day in the moving averages
WINDOW = 40         # days of history used: 0.7 ** 40 is below 1e-6
_model = {}


def _signals(features):
    """[days, assets, features] -> the two raw signals, each [days, assets]."""
    return features[:, :, SLOW], features[:, :, PAIR[0]] * features[:, :, PAIR[1]]


def fit(train_features, train_returns):
    vol = train_returns.std(axis=0)
    y = (train_returns - train_returns.mean(axis=1, keepdims=True)) / vol
    slow, pair = _signals(train_features)
    design = np.column_stack([slow.ravel(), pair.ravel()])
    coef = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    _model["vol"] = vol
    _model["coef"] = coef


def _ema(x):
    """Exponentially weighted average over the rows of x (last row = today), weights summing to 1."""
    age = np.arange(x.shape[0] - 1, -1, -1)
    w = EMA_WEIGHT * (1.0 - EMA_WEIGHT) ** age
    return (w / w.sum()) @ x


def positions(features_hist, returns_hist):
    slow, pair = _signals(features_hist[-WINDOW:])
    coef = _model["coef"]
    forecast = coef[0] * _ema(slow) + coef[1] * _ema(pair)   # expected return in units of volatility
    weights = forecast / _model["vol"]                        # mean-variance weights for independent assets
    weights = weights - weights.mean()
    gross = np.abs(weights).sum()
    return weights / gross if gross > 0 else weights
