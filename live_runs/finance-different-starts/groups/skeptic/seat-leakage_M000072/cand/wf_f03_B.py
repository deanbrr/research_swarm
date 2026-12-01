"""Skeptic variant (leakage lens, target M000072): the smoothed f03 book with NOTHING chosen in hindsight.

The snapshot 3643665e5ffa hard-codes a half-life (3 days) and a shape (linear) that were chosen on the whole
dev split, so its dev score is in-sample for those two choices.  This file makes both choices again on
every day from the history alone:

  configurations = {linear, rank} x half-life {0 (no smoothing), 1, 2, 3, 4, 6, 8, 12} on f03, gross 1;
  on day t each configuration's past daily net returns (its own book, its own turnover, 10 bp per unit)
  are known for days 0 .. t-1 from returns_hist; the configuration with the highest net Sharpe over the
  selection window is held on day t.  TRAILING = 250 here: the window is the last 250 past days.  Before day BURN_IN the
  incumbent's own construction (rank, no smoothing) is held.

Only rows dated at or before the decision day are read; the label of day t is not in returns_hist.
State is kept between calls for speed and is rebuilt from the history on a cold call, so the file is a
function of the history it is handed.
"""

import numpy as np

FEATURE = 3
HALF_LIVES = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
SHAPES = ("linear", "rank")
COST = 0.0010
BURN_IN = 60
TRAILING = 250           # 0 = all past days; otherwise the number of most recent past days
DEFAULT = ("rank", 0.0)  # the incumbent

_CONFIGS = [(s, h) for s in SHAPES for h in HALF_LIVES]
_DECAY = np.array([0.0 if h <= 0.0 else 0.5 ** (1.0 / h) for h in HALF_LIVES])

_done = 0        # feature rows processed so far
_num = None      # [H, N] running numerators of the moving averages
_den = None      # [H]    running denominators
_books = None    # [C, N] book of every configuration on the newest processed day
_costs = None    # [C]    cost each configuration paid to get into that book
_net = []        # one [C] array per finished day: net return of every configuration


def _unit(v):
    w = v - v.mean()
    g = np.abs(w).sum()
    if not g > 0.0:
        return np.zeros(v.shape[0])
    return w / g


def _make_books(smooth):
    out = np.zeros((len(_CONFIGS), smooth.shape[1]))
    for c, (shape, h) in enumerate(_CONFIGS):
        v = smooth[HALF_LIVES.index(h)]
        if shape == "rank":
            v = np.argsort(np.argsort(v)).astype(float)
        out[c] = _unit(v)
    return out


def _advance(x, returns_hist, upto):
    """Process feature rows _done .. upto (inclusive)."""
    global _done, _num, _den, _books, _costs
    n_assets = x.shape[1]
    if _num is None:
        _num = np.zeros((len(HALF_LIVES), n_assets))
        _den = np.zeros(len(HALF_LIVES))
        _books = np.zeros((len(_CONFIGS), n_assets))
        _costs = np.zeros(len(_CONFIGS))
    for s in range(_done, upto + 1):
        if s >= 1:
            # day s-1 is finished: its return is row s-1 of returns_hist
            _net.append(_books @ returns_hist[s - 1] - _costs)
        _num = _DECAY[:, None] * _num + x[s][None, :]
        _den = _DECAY * _den + 1.0
        new_books = _make_books(_num / _den[:, None])
        _costs = COST * np.abs(new_books - _books).sum(axis=1)
        _books = new_books
    _done = upto + 1


def _choice(t):
    if t < BURN_IN or len(_net) < 2:
        return _CONFIGS.index(DEFAULT)
    past = np.array(_net[-TRAILING:] if TRAILING > 0 else _net)
    sd = past.std(axis=0, ddof=1)
    sharpe = np.where(sd > 0.0, past.mean(axis=0) / np.where(sd > 0.0, sd, 1.0), -np.inf)
    return int(np.argmax(sharpe))


def positions(features_hist, returns_hist):
    global _done, _num, _den, _books, _costs, _net
    x = features_hist[:, :, FEATURE]
    t = x.shape[0] - 1
    if t + 1 < _done:                      # history shorter than what was processed: start again
        _done, _num, _den, _books, _costs, _net = 0, None, None, None, None, []
    _advance(x, returns_hist, t)
    return _books[_choice(t)].copy()
