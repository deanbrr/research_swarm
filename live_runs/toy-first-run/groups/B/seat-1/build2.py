import numpy as np, sys, json, importlib.util
D = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/groups/B/seat-1/"
sys.path.insert(0, D)
from common import DATA, kern, fit, pred
r = json.load(open(DATA))
X = np.array([[d["a"], d["b"]] for d in r]); y0 = np.array([d["y"] for d in r]); n = len(y0)
a, b = X[:, 0], X[:, 1]; lo, hi = X.min(0), X.max(0)
LS, LAM, LIN, K = 4.0, 0.03, 1.0, 4
def rcs(x, k):
    Kn = len(k); p = lambda u: np.maximum(u, 0.0) ** 3; cols = [x]
    for j in range(Kn - 2):
        cols.append((p(x - k[j]) - p(x - k[Kn-2]) * (k[Kn-1] - k[j]) / (k[Kn-1] - k[Kn-2]) + p(x - k[Kn-1]) * (k[Kn-2] - k[j]) / (k[Kn-1] - k[Kn-2])) / (k[Kn-1] - k[0]) ** 2)
    return np.c_[tuple(cols)]
def spl_fit(tr, y):
    kn = np.quantile(a[tr], np.linspace(0.05, 0.95, K))
    F = np.c_[np.ones(len(tr)), rcs(a[tr], kn), b[tr], a[tr] * b[tr]]
    return kn, np.linalg.lstsq(F, y[tr], rcond=None)[0]
def spl_pred(kn, w, i): return np.c_[np.ones(len(i)), rcs(a[i], kn), b[i], a[i] * b[i]] @ w
def oof(y, reps):
    E = np.zeros((2, n))
    for rep in range(reps):
        p = np.random.default_rng(5000 + rep).permutation(n)
        for j in range(10):
            te = p[j::10]; tr = np.setdiff1d(np.arange(n), te)
            mu, al = fit(X[tr], y[tr], LS, LAM, LIN); E[0, te] += (y[te] - pred(X[tr], mu, al, X[te], LS, LIN)) ** 2
            kn, w = spl_fit(tr, y); E[1, te] += (y[te] - spl_pred(kn, w, te)) ** 2
    return E / reps
al_i = np.arange(n)
mu, al = fit(X, y0, LS, LAM, LIN); ek = (y0 - pred(X, mu, al, X, LS, LIN)) ** 2
Kf = kern(X, X, LS, LIN); dof = np.trace(Kf @ np.linalg.inv(Kf + LAM * np.eye(n)))
kn, w = spl_fit(al_i, y0); es = (y0 - spl_pred(kn, w, al_i)) ** 2
E = oof(y0, 20)
print(f"n={n} var(y)={y0.var():.4f}; fresh fold seeds (5000+), 20 repeats of 10-fold; configurations fixed, nothing tuned here")
print(f"KRR500 ls={LS} lam={LAM} lin={LIN}: eff_dof={dof:.2f} insample_mse={ek.mean():.4f} oof_mse={E[0].mean():.4f} se_rows={E[0].std(ddof=1)/np.sqrt(n):.4f} ratio_insample_over_oof={ek.mean()/E[0].mean():.3f}")
print(f"SPLINE4 f(a)+b+a*b K={K} params={len(w)}: insample_mse={es.mean():.4f} oof_mse={E[1].mean():.4f} se_rows={E[1].std(ddof=1)/np.sqrt(n):.4f} ratio_insample_over_oof={es.mean()/E[1].mean():.3f}")
d = E[1] - E[0]; print(f"PAIRED oof SPLINE4 minus KRR500: diff={d.mean():+.4f} se_rows={d.std(ddof=1)/np.sqrt(n):.4f}")
print("SPLINE4 knots:", " ".join(f"{v:.4f}" for v in kn), "| coef [1, a, s1, s2, b, a*b]:", " ".join(f"{v:+.4f}" for v in w))
for s in range(3):
    ys = y0[np.random.default_rng(300 + s).permutation(n)]; Es = oof(ys, 1)
    print(f"SHUFFLED-y seed {300+s}: oof_mse KRR500={Es[0].mean():.4f} SPLINE4={Es[1].mean():.4f} (var(y)={y0.var():.4f})")
f = lambda v: "[" + ", ".join(repr(float(x)) for x in v) + "]"
src1 = f'''"""B.1 kernel ridge smoother on (a, b); c unused. Kernel = RBF(lengthscale {LS}) + {LIN} * linear, ridge {LAM}.
Configuration chosen in stage r1e1 by 5-fold CV on 400 rows; refitted here on all 500 public rows. Inputs are clipped
to the training box, so predictions outside it fall back to the nearest in-range value."""
import numpy as np

MU = {float(mu)!r}
LS = {LS!r}
LIN = {LIN!r}
LO = {f(lo)}
HI = {f(hi)}
SA = {f(a)}
SB = {f(b)}
ALPHA = {f(al)}


def predict(rows):
    if not rows:
        return []
    x = np.array([[float(r["a"]), float(r["b"])] for r in rows])
    x = np.clip(x, np.array(LO), np.array(HI))
    s = np.column_stack([np.array(SA), np.array(SB)])
    d2 = ((x[:, None, :] - s[None, :, :]) ** 2).sum(-1)
    k = np.exp(-d2 / (2.0 * LS * LS)) + LIN * (x @ s.T)
    return [float(v) for v in MU + k @ np.array(ALPHA)]
'''
src2 = f'''"""B.1 semi-parametric model: y = w0 + f(a) + w_b * b + w_ab * a * b; c unused.
f is a restricted cubic spline in a with {K} knots at the 5%..95% quantiles of a (linear beyond the outer knots),
fitted by least squares on all 500 public rows. Inputs are clipped to the training box first."""
LO = {f(lo)}
HI = {f(hi)}
KN = {f(kn)}
W = {f(w)}


def _p(u):
    return u * u * u if u > 0.0 else 0.0


def predict(rows):
    k = KN
    n = len(k)
    sc = (k[n - 1] - k[0]) ** 2
    den = k[n - 1] - k[n - 2]
    out = []
    for r in rows:
        a = min(max(float(r["a"]), LO[0]), HI[0])
        b = min(max(float(r["b"]), LO[1]), HI[1])
        v = W[0] + W[1] * a
        for j in range(n - 2):
            s = (_p(a - k[j]) - _p(a - k[n - 2]) * (k[n - 1] - k[j]) / den + _p(a - k[n - 1]) * (k[n - 2] - k[j]) / den) / sc
            v += W[2 + j] * s
        v += W[n] * b + W[n + 1] * a * b
        out.append(float(v))
    return out
'''
open(D + "cand_krr500.py", "w").write(src1); open(D + "cand_spline4.py", "w").write(src2)
rows = [{"a": float(x[0]), "b": float(x[1]), "c": 0.0} for x in X]
far = [{"a": s1 * 50.0, "b": s2 * 50.0, "c": 0.0} for s1 in (-1, 1) for s2 in (-1, 1)]
for nm, ref in [("cand_krr500", pred(X, mu, al, X, LS, LIN)), ("cand_spline4", spl_pred(kn, w, al_i))]:
    sp = importlib.util.spec_from_file_location(nm, D + nm + ".py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    print(f"{nm}: emitted file vs offline fit max abs diff={np.abs(np.array(m.predict(rows)) - ref).max():.2e}; at (a,b)=(+-50,+-50): " + " ".join(f"{v:+.2f}" for v in m.predict(far)))
