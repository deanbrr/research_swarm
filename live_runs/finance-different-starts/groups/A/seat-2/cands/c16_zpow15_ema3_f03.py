"""Shape control, seat A.2: a convex shape on a causal EMA of f03 (no f01).  Not a candidate for release.

Seat A.1's smoothed z-score book on f03 (M000068) with one change: the weight of an asset is
sign(z) * |z| ** POWER, where z is the within-day z-score of its smoothed f03.  POWER = 1 is the
z-score book; POWER above 1 puts more of the book on the extreme names.  It tests one reading of
why the z-score book is ahead of a book with the same weight profile built from ranks alone: that
the next-day return rises faster than in proportion to z in the tails of f03.

A pure function of features_hist: a cold first call gives the same weights as a call made in
sequence.  returns_hist is not used.

Hard-coded: f03 and its positive sign (the incumbent's choice); HALF_LIFE = 3 days (seat A.1, dev);
POWER = 1.5, picked from a private scan of three values on dev: IN-SAMPLE for that number, which is
why this file is a control and not a finalist.
"""

import numpy as np

FEATURE = 3              # f03, the incumbent's feature
HALF_LIFE = 3.0          # days
WINDOW = 121             # rows: 40 half-lives
POWER = 1.5              # exponent of |z|; 1.0 gives the z-score book


def smoothed_today(x):
    """EMA of the last row of x [rows, N] over its trailing WINDOW rows."""
    block = x[max(x.shape[0] - WINDOW, 0):]
    age = np.arange(block.shape[0] - 1, -1, -1, dtype=float)
    decay = 0.5 ** (age / HALF_LIFE)
    return decay @ block / decay.sum()


def positions(features_hist, returns_hist):
    smooth = smoothed_today(features_hist[:, :, FEATURE])
    spread = smooth.std()
    if not spread > 0:
        return np.zeros(smooth.shape[0])
    z = (smooth - smooth.mean()) / spread
    weights = np.sign(z) * np.abs(z) ** POWER
    weights = weights - weights.mean()
    return weights / np.abs(weights).sum()
