"""Baseline: a daily long/short book on the cross-sectional rank of feature f03.

Every day the assets are ranked by today's value of f03; the weight of an asset is its rank minus
the average rank, scaled so that the absolute weights sum to 1.  The book is rebuilt from scratch
every day: no smoothing, no risk weighting, no other feature.  It is the incumbent every challenger
has to beat on fresh data.
"""

import numpy as np

FEATURE = 3  # f03


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    ranks = np.argsort(np.argsort(today)).astype(float)
    weights = ranks - ranks.mean()
    return weights / np.abs(weights).sum()
