"""Replication control (seat A.1): the incumbent's file with weights linear in the value, not in the rank.

Every day the weight of an asset is today's value of f03 minus its cross-sectional mean (the within-day
z-score up to scale), scaled so that the absolute weights sum to 1.  The book is rebuilt from scratch
every day: no smoothing, no other feature, nothing estimated.  This is seat A.2's shape (M000061) written
independently, so that the shape is scored twice and this seat has its daily series for paired tests.
"""

import numpy as np

FEATURE = 3  # f03


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    weights = today - today.mean()
    return weights / np.abs(weights).sum()
