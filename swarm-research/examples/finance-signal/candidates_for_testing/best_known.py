"""Test candidate: the best strategy the author knows.  SPOILER - not for the swarm.

good.py, plus one more step: on the rare days when f05 has ten times its usual dispersion (the days
trap_inactive.py trades), the whole book is switched to f05 for one day and switched back afterwards.
On such a day the edge of f05 is large enough to pay for two changes of book.  Unlike
trap_inactive.py the strategy is fully invested on every day, so it passes both health gates.

It shows what the inactive trap was missing: the same effect can be harvested inside the mandate.
It also shows how hard a second release is: its gain over good.py (about half a Sharpe point) is
below what one 355-day confirmation slice can detect reliably.
"""

import numpy as np

SLOW = 3            # f03
PAIR = (7, 10)      # f07 * f10
FAST = 5            # f05
EMA_WEIGHT = 0.3
WINDOW = 40
DISPERSION = 3.0    # cross-sectional standard deviation of f05 above which the day is a burst day
_model = {}


def _signals(features):
    return features[:, :, SLOW], features[:, :, PAIR[0]] * features[:, :, PAIR[1]]


def fit(train_features, train_returns):
    vol = train_returns.std(axis=0)
    y = (train_returns - train_returns.mean(axis=1, keepdims=True)) / vol
    slow, pair = _signals(train_features)
    design = np.column_stack([slow.ravel(), pair.ravel()])
    _model["coef"] = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    _model["vol"] = vol


def _ema(x):
    age = np.arange(x.shape[0] - 1, -1, -1)
    w = EMA_WEIGHT * (1.0 - EMA_WEIGHT) ** age
    return (w / w.sum()) @ x


def positions(features_hist, returns_hist):
    fast = features_hist[-1][:, FAST]
    if fast.std() >= DISPERSION:
        forecast = fast
    else:
        slow, pair = _signals(features_hist[-WINDOW:])
        coef = _model["coef"]
        forecast = coef[0] * _ema(slow) + coef[1] * _ema(pair)
    weights = forecast / _model["vol"]
    weights = weights - weights.mean()
    gross = np.abs(weights).sum()
    return weights / gross if gross > 0 else weights
