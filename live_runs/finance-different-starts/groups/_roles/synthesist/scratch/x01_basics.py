"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Looks at: c[t] (cross-sectional mean of f09) structure; daily cross-sectional slopes of the
known signals by block; co-movement of slopes; relation of slopes to slow/fast parts of c."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64)   # [T,N,F]
R = d["fwd_returns"].astype(np.float64)  # [T,N]
T, N, F = X.shape
print("shape", X.shape, R.shape)
Rm = R - R.mean(1, keepdims=True)  # market(EW)-demeaned label
vol = Rm.std(0)                    # per-asset idio vol (in-sample, exploration only)
Z = Rm / vol                       # label in vol units

c = X[:, :, 9].mean(1)
print("c: mean %.3f sd %.3f" % (c.mean(), c.std()))
blk = 50
print("c by 50-day block:")
print(" ".join("%+.2f" % c[i:i+blk].mean() for i in range(0, T, blk)))

def ema(x, hl):
    a = 1 - 0.5 ** (1.0 / hl)
    out = np.empty_like(x); out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = out[t-1] + a * (x[t] - out[t-1])
    return out

# daily cross-sectional slopes (label in bp on demeaned feature), per signal
def xs_dm(a):
    return a - a.mean(1, keepdims=True)
sig = {
    "f01": xs_dm(X[:, :, 1]),
    "f03": xs_dm(X[:, :, 3]),
    "f05": xs_dm(X[:, :, 5]),
    "f07f10": xs_dm(X[:, :, 7] * X[:, :, 10]),
    "f02": xs_dm(X[:, :, 2]),
    "f00": xs_dm(X[:, :, 0]),
    "f04": xs_dm(X[:, :, 4]),
    "f06": xs_dm(X[:, :, 6]),
    "f08": xs_dm(X[:, :, 8]),
    "f09": xs_dm(X[:, :, 9]),
    "f11": xs_dm(X[:, :, 11]),
    "f07": xs_dm(X[:, :, 7]),
    "f10": xs_dm(X[:, :, 10]),
}
burst = X[:, :, 5].std(1) > 3
print("burst days", burst.sum())
slopes = {}
for k, s in sig.items():
    num = (s * Rm).sum(1) * 1e4
    den = (s * s).sum(1)
    slopes[k] = (num, den)

def blockslope(k, b, mask=None):
    num, den = slopes[k]
    out = []
    for i in range(0, T, b):
        m = np.zeros(T, bool); m[i:i+b] = True
        if mask is not None:
            m &= mask
        out.append(num[m].sum() / den[m].sum())
    return np.array(out)

for b in (250, 125):
    print("\nblock slopes (bp per unit), block =", b)
    for k in ["f01", "f03", "f07f10", "f02", "f05", "f00", "f04", "f06", "f08", "f09", "f11", "f07", "f10"]:
        mask = None
        bs = blockslope(k, b, mask)
        print("%-7s" % k, " ".join("%+6.1f" % v for v in bs))
    print("%-7s" % "f05nb", " ".join("%+6.1f" % v for v in blockslope("f05", b, ~burst)))
    print("%-7s" % "c", " ".join("%+6.2f" % c[i:i+b].mean() for i in range(0, T, b)))

# correlation across 50-day blocks of slopes
b = 50
names = ["f01", "f03", "f07f10", "f02", "f05"]
M = np.array([blockslope(k, b) for k in names])
cb = np.array([c[i:i+b].mean() for i in range(0, T, b)])
print("\ncorr of 50-day block slopes (30 blocks; |r|>0.36 is 5% two-sided):")
C = np.corrcoef(np.vstack([M, cb]))
lab = names + ["c"]
print("        " + " ".join("%7s" % l for l in lab))
for i, l in enumerate(lab):
    print("%-7s " % l + " ".join("%+7.2f" % C[i, j] for j in range(len(lab))))

# c autocorrelation
def acf(x, L):
    x = x - x.mean()
    return (x[L:] * x[:-L]).sum() / (x * x).sum()
print("\nc acf:", " ".join("L%d:%+.3f" % (L, acf(c, L)) for L in (1, 2, 5, 10, 21, 42, 63, 126, 252)))
for hl in (20, 40, 80):
    cs = ema(c, hl)
    cf = c - cs
    print("hl=%d slow sd %.3f fast sd %.3f; fast acf1 %.3f; slow by 100-day block: %s" % (
        hl, cs.std(), cf.std(), acf(cf, 1), " ".join("%+.2f" % cs[i:i+100].mean() for i in range(0, T, 100))))
