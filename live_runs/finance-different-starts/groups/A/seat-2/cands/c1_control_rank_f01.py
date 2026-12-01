"""Control (seat A.2): the incumbent's file with f01 in place of f03 and nothing else.

Every day the assets are ranked by today's value of f01; the weight of an asset is its rank minus
the average rank, scaled so that the absolute weights sum to 1.  The book is rebuilt from scratch
every day: no smoothing, no risk weighting, no other feature.

Hard-coded from the dev analysis: the choice of f01 and its positive sign (scout, M000004).
"""

import numpy as np

FEATURE = 1  # f01


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    ranks = np.argsort(np.argsort(today)).astype(float)
    weights = ranks - ranks.mean()
    return weights / np.abs(weights).sum()
