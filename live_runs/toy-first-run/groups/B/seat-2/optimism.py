# /// script
# dependencies = ["numpy"]
# ///
# In-sample vs 10-fold out-of-fold MSE of OLS models by parameter count on train.json (fit diagnostics, not scores).
import json, sys, itertools
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
one = np.ones(n)
def poly(vars_, deg):
    cols = [one]
    for d in range(1, deg + 1):
        for comb in itertools.combinations_with_replacement(range(len(vars_)), d):
            cols.append(np.prod([vars_[i] for i in comb], 0))
    return np.column_stack(cols)
models = [("p=2  1,a", np.column_stack([one, a])),
          ("p=3  1,a,b", np.column_stack([one, a, b])),
          ("p=4  1,a,b,c", np.column_stack([one, a, b, c])),
          ("p=5  1,a,b,a^2,a*b", np.column_stack([one, a, b, a*a, a*b])),
          ("p=6  quadratic(a,b)", poly([a, b], 2)),
          ("p=10 quadratic(a,b,c)", poly([a, b, c], 2)),
          ("p=20 cubic(a,b,c)", poly([a, b, c], 3))]
REP = 50
print(f"== OPTIMISM TABLE: in-sample MSE vs 10-fold out-of-fold MSE, {REP} random fold assignments (seeds 0..{REP-1}), n={n}, var(y)={y.var():.4f} ==")
print("model | p | insample_mse | oof_mse_mean | oof_mse_sd_over_repeats | optimism=oof-insample | ratio insample/oof | 2*p*insample/(n-p)")
for nm, X in models:
    pth = X.shape[1]
    be, *_ = np.linalg.lstsq(X, y, rcond=None); ins = ((y - X @ be) ** 2).mean()
    oo = []
    for s in range(REP):
        fold = np.random.default_rng(s).permutation(n) % 10; pr = np.empty(n)
        for k in range(10):
            te = fold == k; bk, *_ = np.linalg.lstsq(X[~te], y[~te], rcond=None); pr[te] = X[te] @ bk
        oo.append(((y - pr) ** 2).mean())
    oo = np.array(oo)
    print(f"OPT {nm} | p={pth} | insample={ins:.4f} | oof={oo.mean():.4f} | oof_sd={oo.std(ddof=1):.4f} | optimism={oo.mean()-ins:+.4f} | ratio={ins/oo.mean():.4f} | theory={2*pth*ins/(n-pth):.4f}")
    if pth == 3: print("LINAB coefficients const,a,b = " + ",".join(f"{v:.6f}" for v in be))
