"""Replication control (seat A.1): the incumbent's file with f01 in place of f03 and weights linear in the value.

Every day the weight of an asset is today's value of f01 minus its cross-sectional mean (the within-day
z-score up to scale), scaled so that the absolute weights sum to 1.  The book is rebuilt from scratch
every day: no smoothing, no other feature, nothing estimated.  This is seat A.2's unsmoothed z-score book
on f01 (M000028) written independently, so that this seat has its daily series for the paired tests of
shape against smoothing on f01.  For the record only: two f01 books have failed the selection look.
"""

import numpy as np

FEATURE = 1  # f01


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    weights = today - today.mean()
    return weights / np.abs(weights).sum()
