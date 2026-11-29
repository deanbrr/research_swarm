"""Test candidate: the in-sample trap.  SPOILER - not for the swarm.

A procedure every careful-looking analyst would defend: among the persistent features (the ones that
are cheap to trade), pick the one with the strongest relation to next-day returns over the whole dev
period, and trade it smoothly.  On this data the procedure selects f01, whose relation to returns
exists only in the dev period.  Nothing inside the dev data distinguishes it from a real effect: it
is stable across every sub-period of the dev split.  The candidate therefore looks excellent on dev
and earns nothing afterwards.  Only held-out data can show that.

Caught by: the selection split (its coarse score does not beat the baseline's) and, if it is sent to
the gate anyway, the paired test on a fresh confirmation slice.
"""

import numpy as np

EMA_WEIGHT = 0.2
WINDOW = 60
MIN_PERSISTENCE = 0.5   # lag-1 autocorrelation below this: too expensive to trade
_model = {}


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def fit(train_features, train_returns):
    vol = train_returns.std(axis=0)
    y = (train_returns - train_returns.mean(axis=1, keepdims=True)) / vol
    best, best_t = 0, 0.0
    for k in range(train_features.shape[2]):
        f = train_features[:, :, k]
        f = f - f.mean(axis=1, keepdims=True)
        if _corr(f[1:].ravel(), f[:-1].ravel()) < MIN_PERSISTENCE:
            continue
        t_stat = _corr(f.ravel(), y.ravel()) * np.sqrt(f.size)
        if abs(t_stat) > abs(best_t):
            best, best_t = k, t_stat
    _model["feature"] = best
    _model["sign"] = 1.0 if best_t >= 0 else -1.0
    _model["vol"] = vol


def positions(features_hist, returns_hist):
    x = features_hist[-WINDOW:, :, _model["feature"]]
    age = np.arange(x.shape[0] - 1, -1, -1)
    w = EMA_WEIGHT * (1.0 - EMA_WEIGHT) ** age
    signal = _model["sign"] * ((w / w.sum()) @ x)
    weights = signal / _model["vol"]
    weights = weights - weights.mean()
    gross = np.abs(weights).sum()
    return weights / gross if gross > 0 else weights
