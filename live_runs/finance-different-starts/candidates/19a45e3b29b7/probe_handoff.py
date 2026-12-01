"""Skeptic probe (leakage lens, target M000072): is the dev hand-off point-in-time on every day?

DEV SPLIT ONLY.  The book is the one of snapshot 3643665e5ffa (zema_f03_h3.py), copied unchanged into
_book().  Before trading it, every call compares what the evaluator handed in with the dev panel that
fit() received:

  * call number k (0-based) must carry exactly k + 1 feature rows and k return rows;
  * those rows must equal the first k + 1 / k rows of the dev panel, so the newest feature row is day k
    and the newest return row is the label of day k - 1 (the label of day k is absent).

If every check passes the weights are the claim's; if any fails the day is left flat.  A score equal to
the snapshot's own dev score therefore means: on each of the 1500 dev days the candidate was handed the
rows dated at or before the decision day, in the documented alignment, and nothing else.
"""

import numpy as np

FEATURE = 3
HALF_LIFE = 3.0          # days
LAG = 0
WINDOW_HALF_LIVES = 40

_panel_f = None
_panel_r = None
_calls = 0


def fit(train_features, train_returns):
    global _panel_f, _panel_r
    _panel_f = np.array(train_features, dtype=float)
    _panel_r = np.array(train_returns, dtype=float)


def _book(features_hist):
    x = features_hist[:, :, FEATURE]
    n_rows = x.shape[0]
    last = max(n_rows - 1 - LAG, 0)
    window = int(np.ceil(WINDOW_HALF_LIVES * HALF_LIFE)) + 1
    first = max(last - window + 1, 0)
    block = x[first:last + 1]
    age = np.arange(block.shape[0] - 1, -1, -1, dtype=float)
    decay = 0.5 ** (age / HALF_LIFE)
    smooth = decay @ block / decay.sum()
    weights = smooth - smooth.mean()
    gross = np.abs(weights).sum()
    if not gross > 0.0:
        return np.zeros(x.shape[1])
    return weights / gross


def _handoff_ok(features_hist, returns_hist, k):
    if _panel_f is None or _panel_r is None:
        return False
    if features_hist.shape[0] != k + 1 or returns_hist.shape[0] != k:
        return False
    if k + 1 > _panel_f.shape[0]:
        return False
    if not np.array_equal(features_hist, _panel_f[:k + 1]):
        return False
    if not np.array_equal(returns_hist, _panel_r[:k]):
        return False
    return True


def positions(features_hist, returns_hist):
    global _calls
    k = _calls
    _calls += 1
    if not _handoff_ok(features_hist, returns_hist, k):
        return np.zeros(features_hist.shape[1])
    return _book(features_hist)
