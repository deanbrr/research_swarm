"""Private scan, experiment E3 (f03 beside f01 with a weight learned from trailing data).

Replica arithmetic: a way to think, NOT evidence.  Grid fixed before the first run:
  reference   z(f01) alone
  fixed a     z(f01) + a z(f03), a in {0.25, 0.5, 0.75, 1.0}       (shape of the plateau)
  oracle      a from the full-sample regression                      (in-sample upper bound)
  learned     pooled OLS of past returns on [z(f01), z(f03)], rows 0..t-1 only:
              expanding window; 250-day memory; warm-up (f01 alone) of 250 days, and 60 for expanding
"""

import sys

import numpy as np

sys.path.insert(0, "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
                   "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
import replica as rp  # noqa: E402

F, R = rp.load()
T, N, K = F.shape


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def unit(W):
    W = W - W.mean(axis=1, keepdims=True)
    return W / np.abs(W).sum(axis=1, keepdims=True)


z1 = zscore(F[:, :, 1])
z3 = zscore(F[:, :, 3])

# per-day sufficient statistics of the pooled regression  r ~ b1 z1 + b3 z3  (no intercept: z's and
# the regression are within-day centred, so the day mean of r drops out)
s11 = (z1 * z1).sum(axis=1)
s13 = (z1 * z3).sum(axis=1)
s33 = (z3 * z3).sum(axis=1)
s1y = (z1 * R).sum(axis=1)
s3y = (z3 * R).sum(axis=1)


def cum(x):
    return np.concatenate([[0.0], np.cumsum(x)])  # cum[t] = sum over rows 0..t-1


C11, C13, C33, C1y, C3y = cum(s11), cum(s13), cum(s33), cum(s1y), cum(s3y)


def slopes(t, window=None):
    """Pooled OLS slopes using rows lo..t-1 (what positions() can pair at decision day t)."""
    lo = 0 if window is None else max(0, t - window)
    a11, a13, a33 = C11[t] - C11[lo], C13[t] - C13[lo], C33[t] - C33[lo]
    y1, y3 = C1y[t] - C1y[lo], C3y[t] - C3y[lo]
    det = a11 * a33 - a13 * a13
    return (a33 * y1 - a13 * y3) / det, (a11 * y3 - a13 * y1) / det


b_full = slopes(T)
print("full-sample pooled slopes per unit of within-day z, bp: f01 %+.2f  f03 %+.2f  ratio f03/f01 %.3f; "
      "mean within-day corr(z1, z3) %+.4f" % (b_full[0] * 1e4, b_full[1] * 1e4, b_full[1] / b_full[0],
                                              (s13 / N).mean()))
for lo, hi in ((0, 500), (500, 1000), (1000, 1500), (0, 1250), (1250, 1500)):
    a11, a13, a33 = C11[hi] - C11[lo], C13[hi] - C13[lo], C33[hi] - C33[lo]
    y1, y3 = C1y[hi] - C1y[lo], C3y[hi] - C3y[lo]
    det = a11 * a33 - a13 * a13
    b1, b3 = (a33 * y1 - a13 * y3) / det, (a11 * y3 - a13 * y1) / det
    print("  days %4d-%4d: f01 %+.2f bp  f03 %+.2f bp  ratio %.3f" % (lo, hi - 1, b1 * 1e4, b3 * 1e4, b3 / b1))


def learned(window, warm):
    W = np.zeros((T, N))
    B = np.full((T, 2), np.nan)
    for t in range(T):
        if t < warm:
            W[t] = z1[t]
            continue
        b1, b3 = slopes(t, window)
        B[t] = (b1, b3)
        W[t] = b1 * z1[t] + b3 * z3[t]
    return W, B


books = {"S1 z(f01) alone": z1}
for a in (0.25, 0.5, 0.75, 1.0):
    books["fixed a=%.2f" % a] = z1 + a * z3
books["oracle a=%.3f (in-sample)" % (b_full[1] / b_full[0])] = z1 + (b_full[1] / b_full[0]) * z3
paths = {}
for name, window, warm in (("learned expanding warm250", None, 250), ("learned expanding warm60", None, 60),
                           ("learned 250d warm250", 250, 250), ("learned 125d warm250", 125, 250),
                           ("learned 500d warm250", 500, 250)):
    W, B = learned(window, warm)
    books[name] = W
    paths[name] = B

res = {}
for name, W in books.items():
    s, gross, turn, net = rp.summary(unit(W), R)
    res[name] = (s, gross, turn, net)
    print(rp.fmt(name, s))

print()
ref = "S1 z(f01) alone"
s0, g0, t0, n0 = res[ref]
a_, b_ = T // 3, 2 * T // 3
for name in books:
    if name == ref:
        continue
    s, gross, turn, net = res[name]
    d1 = rp.sharpe_diff(net, n0)
    d2 = rp.sharpe_diff(gross - 2 * rp.COST * turn, g0 - 2 * rp.COST * t0)
    th = [rp.sharpe(net[i:j]) - rp.sharpe(n0[i:j]) for i, j in ((0, a_), (a_, b_), (b_, T))]
    th2 = [rp.sharpe((gross - 2 * rp.COST * turn)[i:j]) - rp.sharpe((g0 - 2 * rp.COST * t0)[i:j])
           for i, j in ((0, a_), (a_, b_), (b_, T))]
    print("%-30s vs z(f01): 1x %+.3f (se %.3f, z %+.2f) | 2x %+.3f (z %+.2f) | by third 1x [%s] 2x [%s] | "
          "turnover %.3f vs %.3f | corr %.3f"
          % (name, d1[0], d1[1], d1[2], d2[0], d2[2], " ".join("%+.2f" % v for v in th),
             " ".join("%+.2f" % v for v in th2), turn.mean(), t0.mean(), np.corrcoef(net, n0)[0, 1]))

print()
print("learned weight of f03 relative to f01, a(t) = b3(t)/b1(t), and the slopes in bp per unit z")
for name in ("learned expanding warm250", "learned 250d warm250"):
    B = paths[name]
    print(name)
    for t in (250, 300, 400, 500, 625, 750, 875, 1000, 1125, 1250, 1375, 1499):
        print("  t=%4d  b1=%+6.2f bp  b3=%+6.2f bp  a=%+.3f" % (t, B[t, 0] * 1e4, B[t, 1] * 1e4, B[t, 1] / B[t, 0]))
    a = B[250:, 1] / B[250:, 0]
    print("  over t=250..1499: a min %+.3f  p10 %+.3f  median %+.3f  p90 %+.3f  max %+.3f; share of days with "
          "b3<0: %.3f; share with b1<0: %.3f" % (a.min(), np.quantile(a, .1), np.median(a), np.quantile(a, .9),
                                                a.max(), (B[250:, 1] < 0).mean(), (B[250:, 0] < 0).mean()))

# what an expanding estimate looks like in its first days (no warm-up), for the notebook
print()
print("expanding estimate in its first days (no warm-up): t, b1 bp, b3 bp")
for t in (1, 2, 5, 10, 20, 40, 60, 100, 150, 250):
    b1, b3 = slopes(t)
    print("  t=%3d  b1=%+7.2f  b3=%+7.2f" % (t, b1 * 1e4, b3 * 1e4))
neg = [t for t in range(1, 250) if slopes(t)[0] <= 0]
print("  days in 1..249 on which the expanding b1 is <= 0: %d (last one: %s)" % (len(neg), neg[-1] if neg else None))
neg3 = [t for t in range(1, T) if slopes(t)[1] <= 0]
print("  days in 1..1499 on which the expanding b3 is <= 0: %d (last one: %s)" % (len(neg3), neg3[-1] if neg3 else None))
