import numpy as np, sys
sys.path.insert(0, "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/groups/B/seat-1")
from common import *
X, y, tr, ho = load()
LS, LAM, LIN, COLS = 4.0, 0.03, 1.0, [0, 1]   # chosen by tune.py (5-fold CV on the 400)
Xt, yt, Xh, yh = X[tr][:, COLS], y[tr], X[ho][:, COLS], y[ho]
lo, hi = Xt.min(0), Xt.max(0)
mu, al = fit(Xt, yt, LS, LAM, LIN)
K = kern(Xt, Xt, LS, LIN); dof = np.trace(K @ np.linalg.inv(K + LAM * np.eye(len(yt))))
def se(e): return e.std(ddof=1) / np.sqrt(len(e))
eh = (yh - pred(Xt, mu, al, np.clip(Xh, lo, hi), LS, LIN)) ** 2
ei = (yt - pred(Xt, mu, al, Xt, LS, LIN)) ** 2
print(f"KRR(ab) ls={LS} lam={LAM} lin={LIN} fitted on 400: effective dof (trace of hat matrix)={dof:.2f}")
print(f"KRR(ab) in-sample MSE on the 400 fit rows={ei.mean():.4f}")
print(f"KRR(ab) HOLDOUT MSE on the 100 untouched rows={eh.mean():.4f} se={se(eh):.4f}; var(y) on holdout={yh.var():.4f}")
print(f"KRR(ab) MSE over all 500 rows (400 fit + 100 holdout), offline arithmetic={np.r_[ei, eh].mean():.4f}; ratio all-500/holdout={np.r_[ei, eh].mean()/eh.mean():.3f}; ratio in-sample/holdout={ei.mean()/eh.mean():.3f}")
print(f"holdout rows outside the fit-set (a,b) box: {int(((Xh < lo) | (Xh > hi)).any(1).sum())}")
a, b = Xt[:, 0], Xt[:, 1]; ah, bh = Xh[:, 0], Xh[:, 1]
for nm, F, Fh in [("mean", np.ones((400, 1)), np.ones((100, 1))), ("linear OLS(a,b)", np.c_[np.ones(400), a, b], np.c_[np.ones(100), ah, bh]),
                  ("full quadratic OLS(a,b)", np.c_[np.ones(400), a, b, a*a, a*b, b*b], np.c_[np.ones(100), ah, bh, ah*ah, ah*bh, bh*bh])]:
    w = np.linalg.lstsq(F, yt, rcond=None)[0]; e = (yh - Fh @ w) ** 2
    print(f"REF {nm} fitted on 400: HOLDOUT MSE={e.mean():.4f} se={se(e):.4f}")
    if nm.startswith("full"):
        d = eh - e; print(f"PAIRED on holdout KRR(ab) - quadratic OLS: mean diff={d.mean():+.4f} se={se(d):.4f}")
# red team 2: shuffle y in the fit set, rerun the whole procedure (tune + refit), score the true holdout
for s in range(5):
    ys = np.random.default_rng(100 + s).permutation(yt)
    m, _, ls, lam, lin = tune(Xt, ys, [0, 1], folds(400))[0]
    mu2, al2 = fit(Xt, ys, ls, lam, lin)
    e = (yh - pred(Xt, mu2, al2, np.clip(Xh, lo, hi), ls, lin)) ** 2
    print(f"SHUFFLED-y seed {100+s}: picked ls={ls} lam={lam} lin={lin} cv_mse={m:.4f}; HOLDOUT MSE={e.mean():.4f} (var(y) holdout={yh.var():.4f}, mean sq dev of holdout y from fit-set mean={((yh-yt.mean())**2).mean():.4f})")
# emit candidate
f = lambda v: "[" + ", ".join(repr(float(x)) for x in v) + "]"
src = f'''"""B.1 kernel ridge smoother on (a, b); c unused. Kernel = RBF(lengthscale {LS}) + {LIN} * linear, ridge {LAM}.
Fitted offline on 400 of the 500 public rows (100 kept out as a fit diagnostic). Inputs are clipped to the
training box, so predictions outside it fall back to the nearest in-range value."""
import numpy as np

MU = {float(mu)!r}
LS = {LS!r}
LIN = {LIN!r}
LO = {f(lo)}
HI = {f(hi)}
SA = {f(Xt[:, 0])}
SB = {f(Xt[:, 1])}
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
open("cand_krr_ab.py", "w").write(src)
import importlib.util
sp = importlib.util.spec_from_file_location("c", "cand_krr_ab.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
p = np.array(m.predict([{"a": r[0], "b": r[1], "c": 0.0} for r in X[ho]]))
print(f"emitted candidate reproduces offline holdout predictions: max abs diff={np.abs(p - pred(Xt, mu, al, np.clip(Xh, lo, hi), LS, LIN)).max():.2e}")
far = m.predict([{"a": s1*50, "b": s2*50, "c": 0} for s1 in (-1, 1) for s2 in (-1, 1)])
print("candidate at (a,b)=(+-50,+-50):", " ".join(f"{v:+.2f}" for v in far), f"; max |alpha|={np.abs(al).max():.1f}")
