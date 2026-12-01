"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Do the 'dead' features carry transient relations (slopes that wander around zero)?
Daily multivariate slopes on all 12 features + f07*f10 (label in vol units), then:
variance ratio of block means, and whether the trailing-window slope predicts the next day's slope."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True); ivol = Rm.std(0); Y = Rm / ivol
def dm(a): return a - a.mean(1, keepdims=True)
burst = X[:, :, 5].std(1) > 3
cols = [dm(X[:, :, k]) for k in range(F)] + [dm(X[:, :, 7] * X[:, :, 10])]
names = ["f%02d" % k for k in range(F)] + ["f7f10"]
A = np.stack(cols, 2)                                   # [T,N,13]
A[:, :, 5] = A[:, :, 5] / A[:, :, 5].std(1, keepdims=True)   # within-day standardise f05 so burst days do not dominate
B = np.empty((T, 13))
for t in range(T):
    B[t] = np.linalg.lstsq(A[t], Y[t], rcond=None)[0]
print("daily multivariate slopes (vol units): mean, t")
for j, n in enumerate(names):
    print("%-6s %+.4f t=%+5.1f" % (n, B[:, j].mean(), B[:, j].mean() / B[:, j].std() * np.sqrt(T)))
print("\nvariance ratio of block means (multivariate slopes); blocks 5 10 21 42 63 125 250")
print("  iid sd about: 0.08 0.12 0.17 0.24 0.30 0.43 0.63")
for j, n in enumerate(names):
    x = B[:, j]; row = []
    for b in (5, 10, 21, 42, 63, 125, 250):
        nb = T // b; bm = x[:nb * b].reshape(nb, b).mean(1)
        row.append(bm.var(ddof=1) / (x.var(ddof=1) / b))
    print("%-6s " % n + " ".join("%5.2f" % v for v in row))
print("\ntrailing-window mean slope (days t-w..t-1) vs slope on day t: t-stat of the product mean (tracker's edge), by w")
print("        " + " ".join("w=%-5d" % w for w in (10, 21, 42, 63, 125, 250)))
for j, n in enumerate(names):
    x = B[:, j]; row = []
    for w in (10, 21, 42, 63, 125, 250):
        cs = np.cumsum(np.r_[0, x]); tr = (cs[w:-1] - cs[:-w - 1]) / w; cur = x[w:]
        pr = tr * cur
        # demeaned version: does deviation from the long-run mean persist?  use full-sample mean (scan only)
        trd = tr - x.mean(); curd = cur - x.mean(); prd = trd * curd
        row.append("%+5.1f/%+5.1f" % (pr.mean() / pr.std() * np.sqrt(len(pr) / w), prd.mean() / prd.std() * np.sqrt(len(prd) / w)))
    print("%-6s " % n + " ".join(row))
print("  (first number: raw product, large for features with a constant slope; second: deviations from the full-sample mean,")
print("   i.e. evidence that the slope WANDERS; t scaled down by sqrt(w) for overlap)")
