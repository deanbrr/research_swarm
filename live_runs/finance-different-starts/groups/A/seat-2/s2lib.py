"""Vectorised building blocks for the stage r1e2 private scans (seat A.2).

Replica arithmetic: a way to think, NOT evidence.  Nothing computed here is a score.
"""

import numpy as np

HALF_LIFE = 3.0
WINDOW = int(np.ceil(40 * HALF_LIFE)) + 1     # 121 rows, A.1's definition (M000016)


def ema(x, half_life=HALF_LIFE, window=None):
    """Causal per-asset EMA of x [T, N]: row weights 0.5 ** (age / half_life) over the trailing
    `window` rows, divided by the sum of the weights used (A.1's definition)."""
    T = x.shape[0]
    window = int(np.ceil(40 * half_life)) + 1 if window is None else window
    out = np.empty_like(x, dtype=float)
    decay_full = 0.5 ** (np.arange(window - 1, -1, -1, dtype=float) / half_life)   # oldest ... newest
    for t in range(T):
        first = max(t - window + 1, 0)
        block = x[first:t + 1]
        d = decay_full[-block.shape[0]:]
        out[t] = d @ block / d.sum()
    return out


def zscore(x):
    c = x - x.mean(axis=1, keepdims=True)
    s = x.std(axis=1, keepdims=True)
    return c / np.where(s > 0, s, 1.0)


def rank_book(x):
    r = np.argsort(np.argsort(x, axis=1), axis=1).astype(float)
    return r - r.mean(axis=1, keepdims=True)


def rel_vol(R, prior_days=20.0):
    """Per-asset volatility relative to the pooled one from rows 0..t-1 (the c3 definition)."""
    T, N = R.shape
    cs = np.vstack([np.zeros((1, N)), np.cumsum(R ** 2, axis=0)])
    vol = np.ones((T, N))
    for t in range(1, T):
        ss = cs[t]
        pooled = ss.sum() / (t * N)
        vol[t] = np.sqrt((ss + prior_days * pooled) / (t + prior_days) / pooled)
    return vol


def rolling_slopes(x1, x3, R, memory):
    """Pooled OLS slopes of R rows lo..t-1 on [x1, x3] rows lo..t-1, for every decision day t.
    memory = 0 means all past days.  Returns b [T, 2] (nan where the system is singular)."""
    T = R.shape[0]

    def cum(a):
        return np.concatenate([[0.0], np.cumsum(a.sum(axis=1))])

    a11, a13, a33 = cum(x1 * x1), cum(x1 * x3), cum(x3 * x3)
    c1, c3 = cum(x1 * R), cum(x3 * R)
    b = np.full((T, 2), np.nan)
    for t in range(T):
        lo = max(0, t - memory) if memory > 0 else 0
        s11, s13, s33 = a11[t] - a11[lo], a13[t] - a13[lo], a33[t] - a33[lo]
        d1, d3 = c1[t] - c1[lo], c3[t] - c3[lo]
        det = s11 * s33 - s13 * s13
        if det > 0:
            b[t, 0] = (s33 * d1 - s13 * d3) / det
            b[t, 1] = (s11 * d3 - s13 * d1) / det
    return b


def derangement(n, seed=20261201):
    """A fixed permutation of 0..n-1 without fixed points (seeded)."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def break_feature(F, k, day, perm):
    """Copy of F in which, from `day` on, asset i carries asset perm[i]'s path of feature k."""
    G = F.copy()
    G[day:, :, k] = F[day:, :, k][:, perm]
    return G
