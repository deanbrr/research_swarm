import numpy as np

W = 250        # trailing window (days) for judging each signed single-feature rank book
MINHIST = 40   # before this many past days, hold the fallback book
FALLBACK = 3   # f03, the incumbent's feature
COST = 0.0010


def _books(F):
    # F: [S, N, K] -> rank-minus-mean-rank books per day and feature, gross 1
    rk = np.argsort(np.argsort(F, axis=1), axis=1).astype(float)
    w = rk - rk.mean(axis=1, keepdims=True)
    return w / np.abs(w).sum(axis=1, keepdims=True)


def positions(features_hist, returns_hist):
    t = returns_hist.shape[0]
    if t < MINHIST:
        return _books(np.array(features_hist[-1:]))[0][:, FALLBACK]
    lo = max(0, t - W)
    first = max(0, lo - 1)
    B = _books(np.array(features_hist[first:t + 1]))      # days first..t
    off = lo - first                                       # 1, or 0 when lo == 0
    Bp = B[off:off + (t - lo)]                             # books of days lo..t-1
    R = np.array(returns_hist[lo:t])
    g = np.einsum("tnk,tn->tk", Bp, R)                     # gross return of each book, past days only
    if off == 1:
        prev = B[0:t - lo]
    else:
        prev = np.concatenate([np.zeros((1,) + Bp.shape[1:]), Bp[:-1]], axis=0)
    d = np.abs(Bp - prev).sum(axis=1)                      # own turnover of each book
    n = t - lo
    sd = g.std(axis=0, ddof=1) / np.sqrt(n)
    sd = np.where(sd > 0, sd, 1e-12)
    tp = (g.mean(axis=0) - COST * d.mean(axis=0)) / sd
    tn = (-g.mean(axis=0) - COST * d.mean(axis=0)) / sd
    j = int(np.argmax(np.maximum(tp, tn)))
    s = 1.0 if tp[j] >= tn[j] else -1.0
    return s * B[-1][:, j]
