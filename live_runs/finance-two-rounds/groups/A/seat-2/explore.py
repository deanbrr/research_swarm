# Local thinking tool only (NOT evidence of score): replicates the evaluator arithmetic on dev.
import numpy as np, sys
d = np.load(sys.argv[1]); X = d["features"].astype(float); Y = d["fwd_returns"].astype(float)
T, N, F = X.shape
def rk(v):
    r = np.argsort(np.argsort(v)).astype(float); w = r - r.mean(); return w / np.abs(w).sum()
sp = X[:, :, 5].std(axis=1)
print("f05 cross-sectional std: n>3 = %d, n in [1.5,3] = %d, max of rest = %.3f, min of bursts = %.3f" % ((sp > 3).sum(), ((sp >= 1.5) & (sp <= 3)).sum(), sp[sp < 1.5].max(), sp[sp > 3].min()))
burst = sp > 2.0
print("flagged days (std > 2.0): %d of %d" % (burst.sum(), T))
print("flagged per third: %s" % [int(burst[a:b].sum()) for a, b in ((0, 500), (500, 1000), (1000, 1500))])
# trailing-median relative detector (past days only)
rel = np.zeros(T, bool)
for t in range(T):
    if t >= 20:
        rel[t] = sp[t] > 4.0 * np.median(sp[max(0, t - 250):t])
print("relative detector (>4x trailing-250 median of past days, from day 20): %d flagged; disagreements with fixed on days>=20: %d; fixed flags in first 20 days: %d" % (rel.sum(), (rel[20:] != burst[20:]).sum(), burst[:20].sum()))
def run(wf, label):
    prev = np.zeros(N); g = np.zeros(T); c = np.zeros(T); to = np.zeros(T)
    for t in range(T):
        w = wf(t); w = w - w.mean(); s = np.abs(w).sum()
        if s > 1: w = w / s
        g[t] = w @ Y[t]; to[t] = np.abs(w - prev).sum(); c[t] = 0.001 * to[t]; prev = w
    n = g - c
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    print("%-34s gross %.3f net %.3f turnover %.3f gross_bp %.2f cost_bp %.2f" % (label, sh(g), sh(n), to.mean(), g.mean() * 1e4, c.mean() * 1e4))
    return n
base = run(lambda t: rk(X[t, :, 1]), "f01 rank book")
run(lambda t: rk(X[t, :, 3]), "f03 rank book (incumbent)")
run(lambda t: rk(X[t, :, 5]), "f05 rank book")
def tilt(k, flag=burst, lag=0):
    def f(t):
        s = rk(X[t, :, 1])
        tt = t - lag
        if tt >= 0 and flag[tt]: s = (1 - k) * s + k * rk(X[tt, :, 5])
        return s
    return f
for k in (0.25, 0.5, 1.0):
    n = run(tilt(k), "burst tilt k=%.2f" % k)
    d_ = n - base
    print("   paired diff vs f01: mean %.3f bp/day, se %.3f, t %.2f; thirds t: %s; top5 share of gain %.2f" % (d_.mean() * 1e4, d_.std() / np.sqrt(T) * 1e4, d_.mean() / d_.std() * np.sqrt(T), ["%.2f" % (d_[a:b].mean() / d_[a:b].std() * np.sqrt(b - a)) for a, b in ((0, 500), (500, 1000), (1000, 1500))], np.sort(d_)[-5:].sum() / d_.sum()))
    n2 = run(tilt(k, lag=1), "  lagged-1 tilt k=%.2f" % k)
    d2 = n2 - base; print("   lagged paired diff: mean %.3f bp/day, t %.2f" % (d2.mean() * 1e4, d2.mean() / d2.std() * np.sqrt(T)))
for k in (0.1, 0.2):
    allf = np.ones(T, bool)
    n = run(tilt(k, flag=allf), "every-day f05 tilt k=%.2f" % k)
    d_ = n - base; print("   paired diff vs f01: mean %.3f bp/day, t %.2f" % (d_.mean() * 1e4, d_.mean() / d_.std() * np.sqrt(T)))
# every-day tilt in raw z units (bursts weigh more automatically)
