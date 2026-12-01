"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
How do the slopes of f01, f03, f06, f07*f10, f05 depend on c[t] = cross-sectional mean of f09?
Joint regressions by quantile of c, with slow/fast split of c, and a threshold scan."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True)
ivol = Rm.std(0)
Y = Rm / ivol * ivol.mean() * 1e4     # label in "bp at average vol"
def dm(a): return a - a.mean(1, keepdims=True)
Z = {k: dm(X[:, :, k]) for k in range(F)}
P = dm(X[:, :, 7] * X[:, :, 10])
c = X[:, :, 9].mean(1)

def ema(x, hl):
    a = 1 - 0.5 ** (1.0 / hl); out = np.empty_like(x); out[0] = x[0]
    for t in range(1, len(x)): out[t] = out[t-1] + a * (x[t] - out[t-1])
    return out

def fm(regs, mask=None, y=Y):
    """pooled OLS with day-clustered se. regs: list of [T,N] arrays."""
    A = np.stack(regs, axis=2)
    if mask is not None:
        A = A[mask]; yy = y[mask]
    else:
        yy = y
    Tn = A.shape[0]
    XtX = np.einsum("tnk,tnl->kl", A, A)
    Xty = np.einsum("tnk,tn->k", A, yy)
    b = np.linalg.solve(XtX, Xty)
    resid = yy - A @ b
    G = np.einsum("tnk,tn->tk", A, resid)           # day scores
    V = np.linalg.solve(XtX, np.linalg.solve(XtX, G.T @ G).T)
    se = np.sqrt(np.diag(V))
    return b, b / se

names = ["f01", "f03", "f06", "f7f10", "f05"]
regs = [Z[1], Z[3], Z[6], P, Z[5]]
b, t = fm(regs)
print("all days       : " + "  ".join("%s %+5.1f(t=%+5.1f)" % (n, bb, tt) for n, bb, tt in zip(names, b, t)))
q = np.quantile(c, [0.2, 0.4, 0.6, 0.8])
edges = np.r_[-np.inf, q, np.inf]
print("joint slopes by quintile of c[t] (bp per unit, at average vol):")
for i in range(5):
    m = (c > edges[i]) & (c <= edges[i + 1])
    b, t = fm(regs, m)
    print("c q%d (mean %+.2f): " % (i + 1, c[m].mean()) + "  ".join("%s %+5.1f(t=%+5.1f)" % (n, bb, tt) for n, bb, tt in zip(names, b, t)))

print("\ninteractions with c, jointly (regressors: 5 signals + 5 signals*c):")
cz = (c - c.mean())
b, t = fm(regs + [r * cz[:, None] for r in regs])
print("  main: " + "  ".join("%s %+5.2f(t=%+5.1f)" % (n, bb, tt) for n, bb, tt in zip(names, b[:5], t[:5])))
print("  x c : " + "  ".join("%s %+5.2f(t=%+5.1f)" % (n, bb, tt) for n, bb, tt in zip(names, b[5:], t[5:])))

for hl in (10, 20, 40, 80):
    cs = ema(c, hl); cs = cs - cs.mean(); cf = c - c.mean() - cs
    b, t = fm(regs + [r * cs[:, None] for r in regs] + [r * cf[:, None] for r in regs])
    print("hl=%3d slow: " % hl + "  ".join("%s %+5.2f(t=%+5.1f)" % (n, bb, tt) for n, bb, tt in zip(names, b[5:10], t[5:10])))
    print("       fast: " + "  ".join("%s %+5.2f(t=%+5.1f)" % (n, bb, tt) for n, bb, tt in zip(names, b[10:], t[10:])))

print("\nthreshold form: slopes when c > thr vs c <= thr")
for thr in (-0.5, 0.0, 0.5, 1.0, 1.5):
    m = c > thr
    if m.sum() < 60: continue
    b1, t1 = fm(regs, m); b0, t0 = fm(regs, ~m)
    print("thr %+.1f (n_hi=%4d): hi " % (thr, m.sum()) + " ".join("%s %+5.1f" % (n, bb) for n, bb in zip(names, b1)) +
          " | lo " + " ".join("%s %+5.1f" % (n, bb) for n, bb in zip(names, b0)))

# first vs second half stability of the c interaction
print("\nc-interaction by half (5 signals + 5 x c):")
for lo, hi in ((0, 750), (750, 1500)):
    m = np.zeros(T, bool); m[lo:hi] = True
    b, t = fm(regs + [r * cz[:, None] for r in regs], m)
    print("days %4d-%4d x c: " % (lo, hi) + "  ".join("%s %+5.2f(t=%+5.1f)" % (n, bb, tt) for n, bb, tt in zip(names, b[5:], t[5:])))
