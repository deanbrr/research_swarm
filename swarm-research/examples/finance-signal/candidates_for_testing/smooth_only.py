"""Reference candidate: careful use of the baseline's feature and nothing else.  SPOILER.

The same feature as the baseline (f03), traded the way good.py trades: smoothed over time with an
exponential moving average and divided by each asset's volatility.  It separates the two things
good.py adds to the baseline: this file is the cost-awareness alone (net Sharpe about 2.0 in the long
run against the baseline's 1.1); the rest of good.py's 3.2 is the interaction f07 * f10.
"""

import numpy as np

SLOW = 3            # f03
EMA_WEIGHT = 0.3
WINDOW = 40
_model = {}


def fit(train_features, train_returns):
    _model["vol"] = train_returns.std(axis=0)


def positions(features_hist, returns_hist):
    x = features_hist[-WINDOW:, :, SLOW]
    age = np.arange(x.shape[0] - 1, -1, -1)
    w = EMA_WEIGHT * (1.0 - EMA_WEIGHT) ** age
    weights = ((w / w.sum()) @ x) / _model["vol"]
    weights = weights - weights.mean()
    gross = np.abs(weights).sum()
    return weights / gross if gross > 0 else weights
