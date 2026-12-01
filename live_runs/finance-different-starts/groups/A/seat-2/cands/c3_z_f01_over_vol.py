"""Shape (ii), seat A.2: within-day z-score of f01 divided by the asset's trailing volatility.

Forecast proportional to z x volatility (scout, M000004: the effect in bp is proportional to the
asset's own volatility), variance proportional to volatility squared, so weight = forecast over
variance is proportional to z / volatility.  Gross exposure 1 every day, rebuilt from scratch
every day: no smoothing in time, no other feature.

Volatility comes from returns_hist only: the root mean square of all the asset's past returns
(rows 0..t-1 at decision day t), shrunk towards the pooled value with the weight of PRIOR_DAYS
days.  With no history (t = 0) every asset has the same volatility and the book is the plain
z-score book; the shrinkage fades as history arrives (weight 20 / (t + 20)).

A pure function of the history it is handed: a cold first call gives the same weights as a call
made in sequence.

Hard-coded: the choice of f01 and its positive sign (scout, M000004, dev analysis); PRIOR_DAYS = 20,
set before any run and not tuned.
"""

import numpy as np

FEATURE = 1        # f01
PRIOR_DAYS = 20.0  # weight of the pooled variance, in days of data


def relative_volatility(returns_hist):
    """Per-asset volatility relative to the pooled one, from past returns only."""
    days, n_assets = returns_hist.shape
    if days == 0:
        return np.ones(n_assets)
    sum_sq = (returns_hist ** 2).sum(axis=0)
    pooled = sum_sq.sum() / (days * n_assets)
    if not pooled > 0:
        return np.ones(n_assets)
    variance = (sum_sq + PRIOR_DAYS * pooled) / (days + PRIOR_DAYS)
    return np.sqrt(variance / pooled)


def positions(features_hist, returns_hist):
    # the last feature row is today; returns_hist ends with the return realised today
    assert features_hist.shape[0] == returns_hist.shape[0] + 1
    today = features_hist[-1][:, FEATURE]
    spread = today.std()
    if not spread > 0:
        return np.zeros(today.shape[0])
    z = (today - today.mean()) / spread
    weights = z / relative_volatility(returns_hist)
    weights = weights - weights.mean()
    return weights / np.abs(weights).sum()
