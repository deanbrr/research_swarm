"""Linear (z-score) book on one feature, smoothed in time (seats A.1 and A.2 combined: time axis x shape).

The incumbent's construction (one feature, a dollar-neutral book, gross exposure 1 every day) with two
changes, each measured separately on the dev split:
  1. time axis (seat A.1): the feature is replaced by a causal per-asset exponential moving average of
     itself;
  2. shape (seat A.2): the weight of an asset is linear in that value (value minus the day's
     cross-sectional mean, which is the within-day z-score up to scale) and not linear in its rank.
With FEATURE = 3 the feature is the incumbent's own f03 and no other feature is read.

The moving average is a pure function of the history handed in: the trailing rows of the feature,
weighted 0.5 ** (age / HALF_LIFE) and divided by the sum of the weights used.  Nothing is kept
between calls, so a cold first call at day 1505 returns exactly what a call made in sequence returns.
returns_hist is not used.  Nothing is estimated.

Hard-coded numbers and where they come from:
  FEATURE   = __FEATURE__: column of the feature panel (3 = f03, the incumbent's feature; 1 = f01, the scout's lead).
  HALF_LIFE = __HALF_LIFE__ days: chosen on the dev split by seat A.1 (in-sample for this number).
  LAG       = __LAG__: 0 uses today's row; 1 is the red-team variant (every feature row one day older).
"""

import numpy as np

FEATURE = __FEATURE__
HALF_LIFE = __HALF_LIFE__          # days
LAG = __LAG__                  # extra days of lag on every feature row (0 = none)
WINDOW_HALF_LIVES = 40   # rows older than this many half-lives weigh less than 1e-12 and are dropped


def positions(features_hist, returns_hist):
    x = features_hist[:, :, FEATURE]                 # [t + 1, N]; the last row is today
    n_rows = x.shape[0]
    last = max(n_rows - 1 - LAG, 0)                  # newest row used (day 0 has no older row: it uses row 0)
    window = int(np.ceil(WINDOW_HALF_LIVES * HALF_LIFE)) + 1
    first = max(last - window + 1, 0)
    block = x[first:last + 1]                        # oldest ... newest, all dated <= the decision day
    age = np.arange(block.shape[0] - 1, -1, -1, dtype=float)
    decay = 0.5 ** (age / HALF_LIFE)
    smooth = decay @ block / decay.sum()
    weights = smooth - smooth.mean()                 # linear in the value: the z-score shape
    gross = np.abs(weights).sum()
    if not gross > 0.0:                              # all values equal: no position
        return np.zeros(x.shape[1])
    return weights / gross
