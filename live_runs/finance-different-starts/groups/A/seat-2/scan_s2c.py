"""Stage r1e2 private scan C (seat A.2): where does the z-score shape's gain over rank come from?

Replica arithmetic: a way to think, NOT evidence.  Nothing printed here is a score.

Question: the group's finalist (A.1's z-score book on EMA3 f03, M000072) carries this seat's shape.  Is the
shape's advantage over rank a matter of the WEIGHT PROFILE (more weight on the extreme ranks) or of the
feature's ACTUAL VALUES?  If the first, weights that depend on ranks only (normal scores) keep the gain and
are immune to out-of-range values (M000076); if the second, they lose it.
"""

import sys

import numpy as np
from scipy.special import ndtri

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402
import s2lib as L     # noqa: E402

F, R = rp.load()
T, N, K = F.shape
print("PRIVATE REPLICA SCAN C - not evidence, not scores.")
series = {}


def show(name, W):
    s, gross, turn, net = rp.summary(W, R)
    series[name] = net
    print(rp.fmt(name, s))


def pair(a, b):
    d, se, z = rp.sharpe_diff(series[a], series[b])
    th = " ".join("%+.2f" % rp.sharpe_diff(series[a][lo:hi], series[b][lo:hi])[0]
                  for lo, hi in ((0, 500), (500, 1000), (1000, 1500)))
    print("   pair %-30s minus %-30s delta=%+.3f se=%.3f z=%+.2f thirds=[%s]" % (a, b, d, se, z, th))


def normal_scores(x):
    r = np.argsort(np.argsort(x, axis=1), axis=1).astype(float)
    return ndtri((r + 0.5) / x.shape[1])


for k, tag in ((3, "f03"), (1, "f01")):
    s = L.ema(F[:, :, k])
    z = L.zscore(s)
    print("\n== EMA3 %s ==" % tag)
    kurt = ((z ** 4).mean(axis=1)).mean()
    print("   within-day z of the smoothed feature: mean kurtosis %.3f, max |z| %.3f, share |z|>2: %.4f (normal 0.0455), "
          "|z|>3: %.5f (normal 0.0027)" % (kurt, np.abs(z).max(), (np.abs(z) > 2).mean(), (np.abs(z) > 3).mean()))
    show("rank(EMA3 %s)" % tag, L.rank_book(s))
    show("normal scores(EMA3 %s)" % tag, normal_scores(s))
    show("z(EMA3 %s)" % tag, z)
    for c in (2.0, 2.5):
        show("z clipped %.1f(EMA3 %s)" % (c, tag), np.clip(z, -c, c))
    show("z|z|^0.5 (EMA3 %s)" % tag, np.sign(z) * np.abs(z) ** 1.5)
    show("z|z| (EMA3 %s)" % tag, z * np.abs(z))
    pair("normal scores(EMA3 %s)" % tag, "rank(EMA3 %s)" % tag)
    pair("z(EMA3 %s)" % tag, "normal scores(EMA3 %s)" % tag)
    pair("z(EMA3 %s)" % tag, "rank(EMA3 %s)" % tag)
    pair("z clipped 2.0(EMA3 %s)" % tag, "z(EMA3 %s)" % tag)
    pair("z|z|^0.5 (EMA3 %s)" % tag, "z(EMA3 %s)" % tag)
    pair("z|z| (EMA3 %s)" % tag, "z(EMA3 %s)" % tag)
    # the relation itself: mean next-day return (cross-sectionally demeaned, bp) by bin of the within-day z
    Rd = R - R.mean(axis=1, keepdims=True)
    edges = [-9, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 9]
    cells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z < hi)
        cells.append("[%+.1f,%+.1f) n=%d z=%+.2f r=%+.2f r/z=%+.2f" % (lo, hi, m.sum(), z[m].mean(), Rd[m].mean() * 1e4,
                                                                       Rd[m].mean() * 1e4 / z[m].mean()))
    print("   mean demeaned next-day return (bp) by bin of z, and the ratio return / z (a line through zero has a constant ratio):")
    for c in cells:
        print("     " + c)
    # correlation of weight profiles
    w_r, w_n, w_z = (rp.normalise(L.rank_book(s)), rp.normalise(normal_scores(s)), rp.normalise(z))
    def cc(a, b):
        return float(np.mean([np.corrcoef(a[t], b[t])[0, 1] for t in range(0, T, 10)]))
    print("   mean within-day correlation of weights: rank~z %.4f, normal scores~z %.4f, rank~normal scores %.4f"
          % (cc(w_r, w_z), cc(w_n, w_z), cc(w_r, w_n)))
    print("   largest |weight| per day (mean, max): rank %.4f %.4f | normal scores %.4f %.4f | z %.4f %.4f"
          % (np.abs(w_r).max(axis=1).mean(), np.abs(w_r).max(), np.abs(w_n).max(axis=1).mean(), np.abs(w_n).max(),
             np.abs(w_z).max(axis=1).mean(), np.abs(w_z).max()))
