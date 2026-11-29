# Local thinking tool only (NOT evaluator scores): evaluator arithmetic on dev and on a column-permuted copy.
import numpy as np, sys, importlib.util
d = np.load(sys.argv[1]); X = d["features"].astype(float); Y = d["fwd_returns"].astype(float)
T, N, F = X.shape
def load(name):
    sp = importlib.util.spec_from_file_location(name, sys.argv[2] + "/" + name + ".py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
def run(name, X, label):
    m = load(name); prev = np.zeros(N); g = np.zeros(T); to = np.zeros(T); act = 0
    for t in range(T):
        w = np.array(m.positions(X[:t + 1], Y[:t]), float); w = w - w.mean(); s = np.abs(w).sum()
        if s > 1: w = w / s
        act += np.abs(w).sum() >= 0.5
        g[t] = w @ Y[t]; to[t] = np.abs(w - prev).sum(); prev = w
    n = g - 0.001 * to
    sh = lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0.0
    print("%-16s %-22s net %.3f gross %.3f turnover %.3f active %.3f | net by 250-day block: %s" % (name, label, sh(n), sh(g), to.mean(), act / T, " ".join("%.2f" % sh(n[a:a + 250]) for a in range(0, T, 250))))
Xp = X.copy()
Xp[750:, :, 1] = X[750:, :, 7]; Xp[750:, :, 7] = X[750:, :, 1]
Xp[750:, :, 3] = X[750:, :, 10]; Xp[750:, :, 10] = X[750:, :, 3]
Xn = X.copy(); Xn[750:, :, 1] = -X[750:, :, 1]
for name in sys.argv[3:]:
    run(name, X, "dev")
    run(name, Xp, "cols swapped at 750")
    run(name, Xn, "f01 sign flipped at 750")
