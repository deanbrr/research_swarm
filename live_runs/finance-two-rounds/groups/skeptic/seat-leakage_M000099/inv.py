import sys, importlib.util
import numpy as np
cand, data = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("cand", cand); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = np.load(data); X = d["features"].astype(float); Y = d["fwd_returns"].astype(float)
T, N, F = X.shape
rng = np.random.default_rng(0)
def run(X, Y, days):
    return np.array([m.positions(X[:t+1], Y[:t]) for t in days])
days = list(range(T))
base = run(X, Y, days)
print("candidate", cand.replace("\\", "/").split("/")[-1], "days", T)
# 1 future perturbation: for cut c, scramble features and returns dated after c, outputs up to c
worst = 0.0
for c in [0, 1, 10, 48, 49, 50, 200, 749, 1200, 1498]:
    X2 = X.copy(); Y2 = Y.copy()
    X2[c+1:] = rng.normal(size=X2[c+1:].shape) * 5; Y2[c:] = rng.normal(size=Y2[c:].shape)
    out = run(X2, Y2, range(c+1))
    dmax = float(np.abs(out - base[:c+1]).max()); worst = max(worst, dmax)
    after = float(np.abs(run(X2, Y2, range(c+1, min(c+6, T))) - base[c+1:c+6]).max()) if c+1 < T else float("nan")
    print("future-perturb cut=%d: max|dw| on days<=cut = %.3e ; max|dw| on next 5 days = %.3e" % (c, dmax, after))
print("future-perturbation worst max|dw| up to cut = %.3e" % worst)
# 2 label independence: returns_hist replaced by noise, and by the true label shifted forward
out = run(X, rng.normal(size=Y.shape), days)
print("returns_hist replaced by noise: max|dw| = %.3e" % float(np.abs(out - base).max()))
# 3 other features
X3 = X.copy(); X3[:, :, [k for k in range(F) if k != 3]] = rng.normal(size=(T, N, F-1))
print("all features except f03 replaced by noise: max|dw| = %.3e" % float(np.abs(run(X3, Y, days) - base).max()))
# 4 statelessness: call days in reverse order
out = run(X, Y, days[::-1])[::-1]
print("days called in reverse order: max|dw| = %.3e" % float(np.abs(out - base).max()))
# 5 window truncation vs full causal recursion from day 0
A = 0.25
def book(s):
    r = np.argsort(np.argsort(s)).astype(float); w = r - r.mean(); return w / np.abs(w).sum()
w = None; rec = []
for t in range(T):
    tg = book(X[t, :, 3])
    if w is None: w = tg
    else:
        w = (1-A)*w + A*tg; w = w - w.mean(); w = w / np.abs(w).sum()
    rec.append(w)
rec = np.array(rec)
print("vs explicit causal recursion from day 0: max|dw| = %.3e" % float(np.abs(rec - base).max()))
# 6 does f03 hold the label? cross-sectional Pearson IC of f03[t] with fwd_returns[t+h]
def ic(h):
    v = []
    for t in range(max(0, -h), min(T, T-h)):
        a = X[t, :, 3]; b = Y[t+h]
        v.append(np.corrcoef(a, b)[0, 1])
    v = np.array(v); return v.mean(), v.mean()/v.std(ddof=1)*np.sqrt(len(v))
for h in [-5, -2, -1, 0, 1, 2, 5]:
    print("f03[t] vs fwd_returns[t+%d]: mean IC = %+.4f (t = %+.1f)" % ((h,) + ic(h)))
# 7 does the change in f03 on day t+1 reveal that f03[t] is built with later data: f03[t] vs f03[t+1]-level is ordinary persistence
v = [np.corrcoef(X[t+1, :, 3] - X[t, :, 3], Y[t])[0, 1] for t in range(T-1)]
print("f03[t+1]-f03[t] vs fwd_returns[t] (return realised over that day): mean IC = %+.4f" % np.mean(v))
