"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Time-series structure of daily factor returns (daily cross-sectional slopes): autocorrelation,
variance ratio by block length, cross-correlation, dependence on trailing own mean ('factor momentum')."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True); ivol = Rm.std(0)
Y = Rm / ivol                                   # vol units
def dm(a): return a - a.mean(1, keepdims=True)
sig = {"f%02d" % k: dm(X[:, :, k]) for k in range(F)}
sig["f7f10"] = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
names = list(sig)
# daily multivariate cross-sectional regression on the informative set -> daily factor returns
inf = ["f01", "f03", "f05", "f7f10"]
B = np.empty((T, len(inf)))
for t in range(T):
    A = np.stack([sig[k][t] for k in inf], 1)
    B[t] = np.linalg.lstsq(A, Y[t], rcond=None)[0]
# univariate daily slopes for all
U = {k: (sig[k] * Y).sum(1) / (sig[k] ** 2).sum(1) for k in names}

def acf(x, L):
    x = x - x.mean(); return (x[L:] * x[:-L]).sum() / (x * x).sum()
print("daily factor-return ACF (se %.3f):" % (1 / np.sqrt(T)))
for j, k in enumerate(inf):
    x = B[:, j] if k != "f05" else B[~burst, j]
    print("%-6s mean %+.4f sd %.4f t %.1f | " % (k, x.mean(), x.std(), x.mean() / x.std() * np.sqrt(len(x))) +
          " ".join("L%d:%+.3f" % (L, acf(x, L)) for L in (1, 2, 3, 5, 10, 21)))
print("\nvariance ratio of k-day block means vs iid expectation (1.0 = iid; >1 persistent slope variation):")
for k in names:
    x = U[k] if k != "f05" else np.where(burst, np.nan, U[k])
    row = []
    for b in (5, 10, 21, 42, 63, 125, 250):
        nb = T // b
        bm = np.nanmean(x[:nb * b].reshape(nb, b), 1)
        row.append(np.nanvar(bm, ddof=1) / (np.nanvar(x, ddof=1) / b))
    print("%-6s " % k + " ".join("%5.2f" % v for v in row))
print("  (block lengths 5 10 21 42 63 125 250; under iid the ratio has sd about sqrt(2/(nblocks-1)): 0.08 0.12 0.17 0.24 0.30 0.43 0.63)")

print("\n'factor momentum': corr of daily factor return with its own trailing-k mean (k days ending yesterday)")
for j, k in enumerate(inf):
    x = B[:, j]
    row = []
    for w in (5, 21, 63, 125, 250):
        cs = np.cumsum(np.r_[0, x])
        tr = (cs[w:-1] - cs[:-w - 1]) / w      # mean over t-w..t-1
        cur = x[w:]
        row.append(np.corrcoef(tr, cur)[0, 1])
    print("%-6s " % k + " ".join("w%d:%+.3f" % (w, v) for w, v in zip((5, 21, 63, 125, 250), row)))
print("corr matrix of daily factor returns:")
print(np.round(np.corrcoef(B.T), 3))
# combined book daily pnl autocorr: use unit-gross proportional book with fixed slopes
slopes = np.array([10.8, 5.1, 4.7, 5.8])
mu = sum(s * sig[k] for s, k in zip(slopes, inf))
w = mu / np.abs(mu).sum(1, keepdims=True)
pnl = (w * R).sum(1)
print("\nproportional book gross pnl ACF: " + " ".join("L%d:%+.3f" % (L, acf(pnl, L)) for L in (1, 2, 3, 5, 10, 21)))
sl = mu - 4.7 * sig["f05"]; ws = sl / np.abs(sl).sum(1, keepdims=True); ps = (ws * R).sum(1)
print("slow book gross pnl ACF:        " + " ".join("L%d:%+.3f" % (L, acf(ps, L)) for L in (1, 2, 3, 5, 10, 21)))
for w_ in (21, 63, 125):
    cs = np.cumsum(np.r_[0, ps]); tr = (cs[w_:-1] - cs[:-w_ - 1]) / w_
    print("slow book: corr(trailing %d-day mean pnl, next pnl) = %+.3f" % (w_, np.corrcoef(tr, ps[w_:])[0, 1]))
