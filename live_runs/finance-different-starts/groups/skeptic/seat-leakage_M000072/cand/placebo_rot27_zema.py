"""Skeptic placebo control (target M000072): the construction of snapshot 3643665e5ffa (EMA half-life 3,
linear weights, gross 1) on a feature with NO relation to the asset's own return but the identical
trading pattern.

Asset i trades on the smoothed f03 of asset (i + SHIFT) mod N.  The book is the snapshot's book with the
asset labels rotated: the same weights, the same turnover on every day, and no information about the
asset's own next-day return.  Pair of placebo_rot27_incumbent.py.
"""

import numpy as np

FEATURE = 3
HALF_LIFE = 3.0          # days
LAG = 0
WINDOW_HALF_LIVES = 40
SHIFT = 27


def positions(features_hist, returns_hist):
    x = features_hist[:, :, FEATURE]
    n_rows = x.shape[0]
    last = max(n_rows - 1 - LAG, 0)
    window = int(np.ceil(WINDOW_HALF_LIVES * HALF_LIFE)) + 1
    first = max(last - window + 1, 0)
    block = x[first:last + 1]
    age = np.arange(block.shape[0] - 1, -1, -1, dtype=float)
    decay = 0.5 ** (age / HALF_LIFE)
    smooth = np.roll(decay @ block / decay.sum(), -SHIFT)
    weights = smooth - smooth.mean()
    gross = np.abs(weights).sum()
    if not gross > 0.0:
        return np.zeros(x.shape[1])
    return weights / gross
