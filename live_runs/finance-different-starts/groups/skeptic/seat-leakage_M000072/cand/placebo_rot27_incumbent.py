"""Skeptic placebo control (target M000072): the incumbent's construction on a feature with NO relation to
the asset's own return but the identical trading pattern.

Asset i trades on f03 of asset (i + SHIFT) mod N.  The book is the incumbent's book with the asset labels
rotated: the same weights, the same turnover on every day, and no information about the asset's own
next-day return.  Pair of placebo_rot27_zema.py.
"""

import numpy as np

FEATURE = 3  # f03
SHIFT = 27


def positions(features_hist, returns_hist):
    today = np.roll(features_hist[-1][:, FEATURE], -SHIFT)
    ranks = np.argsort(np.argsort(today)).astype(float)
    weights = ranks - ranks.mean()
    return weights / np.abs(weights).sum()
