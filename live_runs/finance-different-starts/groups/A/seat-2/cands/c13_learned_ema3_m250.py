"""Two smoothed signals with slopes learned from the last MEMORY days, seat A.2 (stage r1e2).

Forecast of an asset = b1 x z1 + b3 x z3, where z1 and z3 are the within-day z-scores across the
40 assets of a causal EMA of f01 and of f03 (seat A.1's smoothing, half-life 3 days), and
(b1, b3) are the slopes of a pooled least-squares regression of the next-day returns of the last
MEMORY days on [z1, z3], computed inside positions() from the history it is handed.  Weights are
proportional to the forecast, gross exposure 1 every day.  No fit(), no slope copied from the dev
analysis, no floor on the slopes: a signal whose relation to the next-day return stops loses its
weight within MEMORY days, and one whose relation reverses is sold, without anyone changing the file.

Pairing (checked by the assertions): at decision day t the regression pairs the smoothed features
of days lo..t-1 with returns_hist rows lo..t-1, lo = max(0, t - MEMORY), and nothing later.  The
smoothed feature of day s uses feature rows up to s only.  Today's row t forms today's forecast
and is never in the regression.

First days: with fewer than MIN_HISTORY days of realised returns nothing can be learned and the
forecast is z1 + z3 (equal weights, both signs positive).  On a held-out split the first call
already has t >= 1505, so this never applies there.

A pure function of the history it is handed: a cold first call gives the same weights as a call
made in sequence.

Hard-coded numbers and where they come from:
  features f01 and f03: the scout's lead (M000004) and the incumbent's feature.
  HALF_LIFE = 3 days: fixed by seat A.1 on dev (M000017, M000035; in-sample for that number).
  MEMORY = 250 days: the brief's number (about one year), the memory of this seat's stage-1 rule
  (M000037); not fitted on dev scores.
  MIN_HISTORY = 20 days, and the positive signs used before that (dev analysis, incumbent).
"""

import numpy as np

F_SLOW = 1        # f01
F_INC = 3         # f03, the incumbent's feature
HALF_LIFE = 3.0   # days
WINDOW = 121      # rows of the moving average: 40 half-lives
MEMORY = 250      # days of history used by the regression
MIN_HISTORY = 20  # days of realised returns required before the slopes are used


def smoothed_z(x, n_tail):
    """Within-day z-scores of the EMA of x [rows, N] for its last n_tail rows, oldest first."""
    n_rows = x.shape[0]
    first = max(n_rows - n_tail - WINDOW + 1, 0)
    block = x[first:]
    rows = np.arange(first, n_rows)
    days = np.arange(n_rows - n_tail, n_rows)
    age = days[:, None] - rows[None, :]              # age of each row on each day; negative = later row
    kernel = np.where((age >= 0) & (age < WINDOW), 0.5 ** (np.maximum(age, 0) / HALF_LIFE), 0.0)
    smooth = kernel @ block / kernel.sum(axis=1, keepdims=True)
    centred = smooth - smooth.mean(axis=1, keepdims=True)
    spread = smooth.std(axis=1, keepdims=True)
    return centred / np.where(spread > 0, spread, 1.0)


def learned_slopes(z1_past, z3_past, y_past):
    """Pooled least-squares slopes of y on [z1, z3]; None if the system is singular."""
    assert z1_past.shape == y_past.shape and z3_past.shape == y_past.shape
    a11 = (z1_past * z1_past).sum()
    a13 = (z1_past * z3_past).sum()
    a33 = (z3_past * z3_past).sum()
    c1 = (z1_past * y_past).sum()
    c3 = (z3_past * y_past).sum()
    det = a11 * a33 - a13 * a13
    if not det > 0:
        return None
    return (a33 * c1 - a13 * c3) / det, (a11 * c3 - a13 * c1) / det


def slopes_today(features_hist, returns_hist):
    """(z1 today, z3 today, slopes or None) at the decision day t = returns_hist.shape[0]."""
    t = returns_hist.shape[0]
    assert features_hist.shape[0] == t + 1           # the extra feature row is today
    memory = min(MEMORY, t)
    z1 = smoothed_z(features_hist[:, :, F_SLOW], memory + 1)   # days t-memory .. t
    z3 = smoothed_z(features_hist[:, :, F_INC], memory + 1)
    slopes = None
    if memory >= MIN_HISTORY:
        y = returns_hist[t - memory:]                # rows t-memory .. t-1, the labels of those days
        assert y.shape[0] == memory and z1.shape[0] == memory + 1
        slopes = learned_slopes(z1[:-1], z3[:-1], y)  # today's row (the last) is left out
    return z1[-1], z3[-1], slopes


def positions(features_hist, returns_hist):
    z1, z3, slopes = slopes_today(features_hist, returns_hist)
    forecast = z1 + z3
    if slopes is not None:
        learned = slopes[0] * z1 + slopes[1] * z3
        if np.all(np.isfinite(learned)) and np.abs(learned - learned.mean()).sum() > 0:
            forecast = learned
    weights = forecast - forecast.mean()
    gross = np.abs(weights).sum()
    if not gross > 0:
        return np.zeros(weights.shape[0])
    return weights / gross
