"""Smoothed rank books on f01 and f03, each weighted by its own trailing realised return (seat A.1).

Written after the selection look of the f01 book (M000022).

Each feature gives one book: within-day rank of a causal per-asset EMA of the feature (half-life
HALF_LIFE days), weights linear in rank, gross 1.  The day's weights are the sum of the books, each
multiplied by the mean gross return it realised over the last MEMORY days (floored at zero), then
scaled to gross 1.  A book whose relation to the next-day return stops therefore loses its weight
within about MEMORY days, without anyone changing the file.

Timing: the decision at the close of day t uses feature rows 0..t and realised returns 0..t-1.  The
book of day s (built from feature rows <= s) is paired with returns_hist[s], the return it earned,
for s = t-MEMORY .. t-1.  Nothing dated after the close of day t exists in the arguments.

Pure function of the history handed in: no state is kept between calls.

Hard-coded numbers and where they come from:
  FEATURES    = (1, 3): f01 (scout's lead, M000004) and f03 (the incumbent's feature).
  HALF_LIFE   = 3.0 days: middle of the range 2-4 days that is flat on dev for both features (M000017, M000035).
  MEMORY      = 125 days: NOT fitted (dev is stationary for f01, so dev would always ask for more memory).
  MIN_HISTORY = 20 days: with fewer realised days the books are weighted equally (first days of dev only).
"""

import numpy as np

FEATURES = (1, 3)
HALF_LIFE = 3.0
MEMORY = 125
MIN_HISTORY = 20
WINDOW_HALF_LIVES = 40


def _books(x, n_tail):
    """Unit-gross rank books of the EMA of x ([T, N]) for its last n_tail days, oldest first."""
    n_rows = x.shape[0]
    window = int(np.ceil(WINDOW_HALF_LIVES * HALF_LIFE)) + 1
    first = max(n_rows - n_tail - window + 1, 0)
    block = x[first:]
    rows = np.arange(first, n_rows)
    days = np.arange(n_rows - n_tail, n_rows)
    age = days[:, None] - rows[None, :]
    kernel = np.where((age >= 0) & (age < window), 0.5 ** (np.maximum(age, 0) / HALF_LIFE), 0.0)
    smooth = kernel @ block / kernel.sum(axis=1, keepdims=True)
    ranks = np.argsort(np.argsort(smooth, axis=1), axis=1).astype(float)
    w = ranks - ranks.mean(axis=1, keepdims=True)
    return w / np.abs(w).sum(axis=1, keepdims=True)


def book_weights(features_hist, returns_hist):
    """(today's book of each feature, the non-negative weight of each book)."""
    n_days = returns_hist.shape[0]                   # realised days 0 .. t-1
    memory = min(MEMORY, n_days)
    today, score = [], []
    for k in FEATURES:
        x = features_hist[:, :, k]
        x = np.concatenate([x[:1], x[:-1]])                         # red team: every feature row one day older
        books = _books(x, memory + 1)                               # days t-memory .. t
        today.append(books[-1])
        if memory >= MIN_HISTORY:
            realised = (books[:-1] * returns_hist[n_days - memory:]).sum(axis=1)
            score.append(max(float(realised.mean()), 0.0))
        else:
            score.append(1.0)
    if sum(score) <= 0.0:
        score = [1.0] * len(FEATURES)                # no book has earned anything lately: weight them equally
    return today, score


def positions(features_hist, returns_hist):
    today, score = book_weights(features_hist, returns_hist)
    w = sum(a * b for a, b in zip(score, today))
    return w / np.abs(w).sum()
