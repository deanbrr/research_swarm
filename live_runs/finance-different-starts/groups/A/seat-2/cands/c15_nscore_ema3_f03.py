"""Shape control, seat A.2: normal-score weights on a causal EMA of f03 (no f01).

Seat A.1's smoothed f03 book with weights that depend on the RANKS only: the weight of an asset is
the standard normal quantile of its rank among the 40 assets today, (rank + 0.5) / 40.  The weight
profile is the one a z-score book has on a normal cross-section, but the feature's actual values
do not enter: an out-of-range value changes nothing, and the largest weight is the same every day.
It sits between the rank book (M000032) and the z-score book (M000068) and separates two reasons
why the z-score book could be ahead of the rank book: the profile of the weights, or the values.

The smoothing is A.1's: trailing rows weighted 0.5 ** (age / HALF_LIFE) over at most 121 rows,
divided by the sum of the weights used.  A pure function of features_hist: a cold first call gives
the same weights as a call made in sequence.  returns_hist is not used.

Hard-coded: f03 and its positive sign (the incumbent's choice); HALF_LIFE = 3 days, fixed by seat
A.1 on dev (M000017, M000035; in-sample for that number).  Nothing is estimated.
"""

import numpy as np
from scipy.special import ndtri

FEATURE = 3              # f03, the incumbent's feature
HALF_LIFE = 3.0          # days
WINDOW = 121             # rows: 40 half-lives


def smoothed_today(x):
    """EMA of the last row of x [rows, N] over its trailing WINDOW rows."""
    block = x[max(x.shape[0] - WINDOW, 0):]
    age = np.arange(block.shape[0] - 1, -1, -1, dtype=float)
    decay = 0.5 ** (age / HALF_LIFE)
    return decay @ block / decay.sum()


def positions(features_hist, returns_hist):
    smooth = smoothed_today(features_hist[:, :, FEATURE])
    ranks = np.argsort(np.argsort(smooth)).astype(float)
    weights = ndtri((ranks + 0.5) / ranks.shape[0])
    weights = weights - weights.mean()
    return weights / np.abs(weights).sum()
