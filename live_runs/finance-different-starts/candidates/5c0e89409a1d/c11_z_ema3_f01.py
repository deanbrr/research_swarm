"""Shape on top of smoothing, seat A.2: z-score weights on a causal EMA of f01.

Seat A.1's smoothed f01 book (M000016) with one change: the weight of an asset is the z-score of
its smoothed feature across the 40 assets today, not its rank.  Gross exposure 1 every day.

The smoothing is A.1's: the trailing rows of the feature weighted 0.5 ** (age / HALF_LIFE), over
at most 40 half-lives (121 rows), divided by the sum of the weights used.

A pure function of features_hist: a cold first call gives the same weights as a call made in
sequence.  returns_hist is not used.

Hard-coded: the choice of f01 and its positive sign (scout, M000004, dev analysis); HALF_LIFE = 3
days, fixed by seat A.1 on dev (M000017; in-sample for that number).
"""

import numpy as np

FEATURE = 1              # f01
HALF_LIFE = 3.0          # days
WINDOW = 121             # rows: 40 half-lives, older rows weigh less than 1e-12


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
    weights = (smooth - smooth.mean()) / spread
    return weights / np.abs(weights).sum()
