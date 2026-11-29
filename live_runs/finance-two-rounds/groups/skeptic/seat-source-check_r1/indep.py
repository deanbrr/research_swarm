"""Independent recomputation (different code path: pandas-free loops with scipy.spearmanr) of key numbers
behind M000004, M000005, M000006, M000007, M000016, M000045. usage: python indep.py <train.npz> <run_dir>"""
import sys, json
import numpy as np
from scipy.stats import spearmanr
d = np.load(sys.argv[1]); X = d["features"].astype(float); R = d["fwd_returns"].astype(float); run = sys.argv[2]
T, N, F = X.shape
def ic(k, h):
    v = [spearmanr(X[t, :, k], R[t + h])[0] for t in range(max(0, -h), min(T, T - h))]
    v = np.array(v); return v.mean(), v.mean() / v.std(ddof=1) * np.sqrt(len(v)), v
for k in (1, 3, 5, 6):
    print("INDEP label IC f%02d: " % k + " ".join("h=%+d %+.4f (t %+.1f)" % (h, *ic(k, h)[:2]) for h in (-1, 0, 1)))
null = [ic(k, 0)[0] for k in (0, 2, 4, 7, 8, 9, 10, 11)]
print("INDEP null features label IC min %+.4f max %+.4f" % (min(null), max(null)))
s5 = X[:, :, 5].std(1); b = s5 > 3
print("INDEP f05 burst days (xs std > 3): %d ; between 1.5 and 3: %d ; max non-burst %.3f ; min burst %.3f ; flagged at threshold 2.0: %d" % (b.sum(), ((s5 > 1.5) & (s5 <= 3)).sum(), s5[~b].max(), s5[b].min(), (s5 > 2.0).sum()))
v5 = ic(5, 0)[2]
print("INDEP f05 label IC on burst days %+.4f (n %d) ; other days %+.4f (n %d)" % (v5[b].mean(), b.sum(), v5[~b].mean(), (~b).sum()))
for k in (0, 1, 3, 5, 6):
    w = np.empty((T, N))
    for t in range(T):
        r = np.argsort(np.argsort(X[t, :, k])).astype(float); r -= r.mean(); w[t] = r / np.abs(r).sum()
    print("INDEP f%02d mean sum|w[t]-w[t-1]| = %.4f" % (k, np.abs(np.diff(w, axis=0)).sum(1).mean()))
c36 = np.mean([spearmanr(X[t, :, 3], X[t, :, 6])[0] for t in range(T)])
print("INDEP same-day Spearman f03 vs f06 = %+.3f" % c36)
def ser(e):
    j = json.load(open("%s/ledger/series/%s.json" % (run, e))); k = [x for x in j if x != "unit_ids"][0]; return np.array(j[k], float)
def pair(a, b, lo, hi, tag):
    x = (ser(a) - ser(b))[lo:hi]; se = x.std(ddof=1) / np.sqrt(len(x))
    print("INDEP %s: %s minus %s days %d-%d mean %+.3f bp se %.3f t %+.2f ; days differing %d" % (tag, a, b, lo, hi - 1, x.mean() * 1e4, se * 1e4, x.mean() / se if se > 0 else float("nan"), int((np.abs(x) > 1e-12).sum())))
pair("E000014", "E000009", 0, 1500, "burst k0.5 vs f01")
pair("E000023", "E000009", 0, 1500, "lagged burst vs f01")
pair("E000020", "E000014", 0, 1500, "relative vs fixed threshold")
pair("E000052", "E000004", 750, 1500, "adaptive W120 vs incumbent")
pair("E000052", "E000004", 0, 750, "adaptive W120 vs incumbent")
pair("E000052", "E000005", 0, 1500, "adaptive W120 vs f01 book")
for e in ("E000052", "E000053", "E000014", "E000023"):
    x = ser(e); print("INDEP sharpe of ledger series %s = %.4f" % (e, x.mean() / x.std(ddof=1) * np.sqrt(252)))
