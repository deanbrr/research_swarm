"""Shape (i), seat A.2: weights proportional to the within-day z-score of f01.

The control (rank of f01, weights linear in rank) with one change: the weight of an asset is its
z-score across the 40 assets today, not its rank.  Gross exposure 1 every day, rebuilt from scratch
every day: no smoothing in time, no risk weighting, no other feature, nothing estimated.

A pure function of today's feature row: a cold first call gives the same weights as a call made in
sequence.

Hard-coded from the dev analysis: the choice of f01 and its positive sign (scout, M000004).
"""

import numpy as np

FEATURE = 1  # f01


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    spread = today.std()
    if not spread > 0:
        return np.zeros(today.shape[0])
    weights = (today - today.mean()) / spread
    return weights / np.abs(weights).sum()
