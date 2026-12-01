"""Replication of the shape effect on the incumbent's own feature (seat A.2).

The incumbent's book with one change: the weight of an asset is the within-day z-score of today's
f03 across the 40 assets, not its rank.  Gross exposure 1 every day, rebuilt from scratch every
day: no smoothing in time, no risk weighting, no other feature, nothing estimated.  It is c2_z_f01.py
with FEATURE = 3 and contains no f01.

A pure function of today's feature row: a cold first call gives the same weights as a call made in
sequence.
"""

import numpy as np

FEATURE = 3  # f03, the incumbent's feature


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    spread = today.std()
    if not spread > 0:
        return np.zeros(today.shape[0])
    weights = (today - today.mean()) / spread
    return weights / np.abs(weights).sum()
