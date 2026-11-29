import numpy as np

USE = [1, 3, 6]      # feature columns, equal weight, sign +1 each
TRAIL = 0    # trailing-return window added as one more equal-weight component (0 = none)


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def positions(features_hist, returns_hist):
    today = features_hist[-1]
    n = today.shape[0]
    score = np.zeros(n)
    for j in USE:
        score = score + _rank(today[:, j])
    if TRAIL > 0:
        if returns_hist.shape[0] >= TRAIL:
            score = score + _rank(returns_hist[-TRAIL:].mean(axis=0))
        elif len(USE) == 0:
            return np.zeros(n)
    ranks = _rank(score)
    weights = ranks - ranks.mean()
    return weights / np.abs(weights).sum()
