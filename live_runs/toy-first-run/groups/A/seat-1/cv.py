# /// script
# dependencies = ["numpy"]
# ///
# Offline fit diagnostics on train.json (NOT evaluator scores): OLS reproduction + repeated 10-fold CV.
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
one = np.ones(n)
forms = [
 ("mean only", [one]),
 ("linear a,b", [one, a, b]),
 ("a,b,a*b", [one, a, b, a*b]),
 ("a,b,a^2", [one, a, b, a*a]),
 ("five-term a,b,a^2,a*b", [one, a, b, a*a, a*b]),
 ("five-term + c", [one, a, b, a*a, a*b, c]),
 ("five-term + b^2", [one, a, b, a*a, a*b, b*b]),
 ("full quadratic a,b,c (10)", [one, a, b, c, a*a, b*b, c*c, a*b, a*c, b*c]),
 ("five-term + a^3 (ref, A.2 lane)", [one, a, b, a*a, a*b, a**3]),
]
A = np.column_stack(forms[4][1]); be, *_ = np.linalg.lstsq(A, y, rcond=None)
res = y - A @ be
print("== FIVE-TERM OLS, all %d rows ==" % n)
print("coef const=%+.6f a=%+.6f b=%+.6f a^2=%+.6f a*b=%+.6f resid_sd=%.4f insample_mse=%.4f" % (*be, np.sqrt(res@res/(n-5)), res@res/n))
print()
REP, K = 20, 10
print("== REPEATED %d-FOLD CV, %d repeats (seeds 0..%d), out-of-fold MSE; fit diagnostic, not a score ==" % (K, REP, REP-1))
mse = np.zeros((len(forms), REP))
for rep in range(REP):
    perm = np.random.default_rng(rep).permutation(n); folds = np.array_split(perm, K)
    for fi, (nm, cols) in enumerate(forms):
        X = np.column_stack(cols); sq = 0.0
        for f in folds:
            tr = np.setdiff1d(perm, f)
            w, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            sq += ((y[f] - X[f] @ w) ** 2).sum()
        mse[fi, rep] = sq / n
ref = mse[4]
for fi, (nm, cols) in enumerate(forms):
    d = mse[fi] - ref
    print("form=%-32s k=%2d oof_mse=%.4f sd_over_repeats=%.4f diff_vs_five=%+.4f (min %+.4f max %+.4f over repeats)" % (nm, len(cols), mse[fi].mean(), mse[fi].std(ddof=1), d.mean(), d.min(), d.max()))
