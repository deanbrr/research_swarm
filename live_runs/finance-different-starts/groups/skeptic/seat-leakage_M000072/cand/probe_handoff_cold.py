"""Skeptic probe for the cold-start (held-out) path of the hand-off.  NOT for `swarm eval`: it is run only
through a copy of the evaluator's own loop on PUBLIC data arranged as a pseudo held-out slice (t9_heldout_path.py).

The first call must decide day FIRST with the whole history before it; every later call must add exactly one
day; on every call the handed rows must equal the first t + 1 feature rows and t return rows of the panel that
fit() received.  All checks pass -> the snapshot's book (3643665e5ffa); once any check fails the probe stays
flat for the rest of the run.
"""

import numpy as np

FEATURE = 3
HALF_LIFE = 3.0
LAG = 0
WINDOW_HALF_LIVES = 40
FIRST = 1145

_panel_f = None
_panel_r = None
_last_t = None
_broken = False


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


def positions(features_hist, returns_hist):
    global _last_t, _broken
    t = features_hist.shape[0] - 1
    ok = _panel_f is not None and returns_hist.shape[0] == t and t + 1 <= _panel_f.shape[0]
    ok = ok and ((_last_t is None and t == FIRST) or (_last_t is not None and t == _last_t + 1))
    ok = ok and np.array_equal(features_hist, _panel_f[:t + 1]) and np.array_equal(returns_hist, _panel_r[:t])
    _last_t = t
    if not ok:
        _broken = True
    if _broken:
        return np.zeros(features_hist.shape[1])
    return _book(features_hist)
