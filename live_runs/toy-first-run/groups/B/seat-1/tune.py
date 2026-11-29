import numpy as np, sys
sys.path.insert(0, "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/groups/B/seat-1")
from common import *
X, y, tr, ho = load()
X, y = X[tr], y[tr]
fs = folds(len(y))
print(f"fit set n={len(y)} var(y)={y.var():.4f}; 5-fold CV, holdout of 100 not touched")
a, b = X[:, 0], X[:, 1]; one = np.ones_like(a)
for name, F in [("mean", one[:, None]), ("linear OLS(a,b)", np.c_[one, a, b]), ("linear OLS(a,b,c)", np.c_[one, X]),
                ("full quadratic OLS(a,b), 6 params", np.c_[one, a, b, a*a, a*b, b*b])]:
    e = cv_ols(F, y, fs); print(f"REF {name}: cv_mse={e.mean():.4f} se={e.std(ddof=1)/np.sqrt(len(e)):.4f}")
BEST = {}
for nm, cols in [("ab", [0, 1]), ("abc", [0, 1, 2]), ("a", [0])]:
    res = tune(X, y, cols, fs); BEST[nm] = res[0]
    for m, s, ls, lam, lin in res[:5]:
        print(f"KRR inputs={nm}: cv_mse={m:.4f} se={s:.4f} ls={ls} lam={lam} lin={lin}")
    for lin in GRID_LIN:
        m, s, ls, lam, _ = [r for r in res if r[4] == lin][0]
        print(f"KRR inputs={nm} best with lin={lin}: cv_mse={m:.4f} se={s:.4f} ls={ls} lam={lam}")
# paired difference ab vs abc and ab vs quadratic at their best configs
rb = BEST['ab']; rc = BEST['abc']
eb = cv_krr(X[:, [0, 1]], y, rb[2], rb[3], rb[4], fs); ec = cv_krr(X, y, rc[2], rc[3], rc[4], fs)
eq = cv_ols(np.c_[one, a, b, a*a, a*b, b*b], y, fs)
for nm, d in [("KRR(abc) - KRR(ab)", ec - eb), ("KRR(ab) - quadratic OLS(a,b)", eb - eq)]:
    print(f"PAIRED {nm}: mean diff in sq err={d.mean():+.4f} se={d.std(ddof=1)/np.sqrt(len(d)):.4f}")
