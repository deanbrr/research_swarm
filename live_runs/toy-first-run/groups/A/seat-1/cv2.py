# /// script
# dependencies = ["numpy"]
# ///
# Stage r1e2 offline fit diagnostics on train.json (NOT evaluator scores): size test around five-term + tanh(a).
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
one = np.ones(n); t = np.tanh(a)
five = [one, a, b, a*a, a*b]; six = five + [t]
forms = [
 ("five-term", five),
 ("six = five + tanh(a)", six),
 ("six minus a^2", [one, a, b, a*b, t]),
 ("six minus a*b", [one, a, b, a*a, t]),
 ("six minus b", [one, a, a*a, a*b, t]),
 ("six + c", six + [c]),
 ("six + b^2", six + [b*b]),
 ("six + a^3", six + [a**3]),
 ("six + sin(a)", six + [np.sin(a)]),
 ("six + b*tanh(a)", six + [b*t]),
 ("six + c*tanh(a)", six + [c*t]),
 ("five, a*b -> b*tanh(a)", [one, a, b, a*a, b*t]),
 ("five + a/(1+|a|)", five + [a/(1+abs(a))]),
 ("five + tanh(0.5a)", five + [np.tanh(0.5*a)]),
 ("five + tanh(0.75a)", five + [np.tanh(0.75*a)]),
 ("five + tanh(1.5a)", five + [np.tanh(1.5*a)]),
 ("five + tanh(2a)", five + [np.tanh(2*a)]),
 ("five + tanh(3a)", five + [np.tanh(3*a)]),
]
def fit(cols, m):
    X = np.column_stack(cols); w, *_ = np.linalg.lstsq(X[m], y[m], rcond=None); return X, w
allm = np.ones(n, bool)
print("== X0 full-sample fits (n=%d) ==" % n)
for nm in (0, 1):
    X, w = fit(forms[nm][1], allm); r = y - X @ w; k = X.shape[1]
    cov = r @ r / (n - k) * np.linalg.inv(X.T @ X)
    print("fit=%-22s insample_mse=%.4f coefs=%s last_t=%+.2f" % (forms[nm][0], r @ r / n, " ".join("%+.6f" % v for v in w), w[-1] / np.sqrt(cov[-1, -1])))
REP, K = 20, 10
print("\n== X1-X3 REPEATED %d-FOLD CV, %d repeats (seeds 0..%d), out-of-fold MSE; diagnostic, not a score ==" % (K, REP, REP - 1))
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
for fi, (nm, cols) in enumerate(forms):
    d5 = mse[fi] - mse[0]; d6 = mse[fi] - mse[1]
    print("form=%-24s k=%d oof_mse=%.4f diff_vs_five=%+.4f diff_vs_six=%+.4f (min %+.4f max %+.4f) repeats_better_than_six=%d/%d" % (nm, len(cols), mse[fi].mean(), d5.mean(), d6.mean(), d6.min(), d6.max(), (d6 < 0).sum(), REP))
print("\n== X4 RED TEAM: fit on a subset, predict the excluded rows (never fitted to them) ==")
for lab, held in [("|a|>2 or |b|>2", (abs(a) > 2) | (abs(b) > 2)), ("|a|>2", abs(a) > 2), ("|b|>2", abs(b) > 2), ("|a|>2 and |b|>1 (corner)", (abs(a) > 2) & (abs(b) > 1)), ("|a|>1.5", abs(a) > 1.5)]:
    out = []
    for fi in (0, 1):
        X, w = fit(forms[fi][1], ~held); out.append((y[held] - X[held] @ w) ** 2)
        if fi == 1: wt = w[-1]
    d = out[1] - out[0]
    print("held=%-26s n_held=%3d five_mse=%.4f six_mse=%.4f diff=%+.4f paired_se=%.4f rows_six_better=%d tanh_coef_on_kept=%+.4f" % (lab, held.sum(), out[0].mean(), out[1].mean(), d.mean(), d.std(ddof=1) / np.sqrt(held.sum()), (d < 0).sum(), wt))
print("\n== X5 coefficient stability of six-term: random halves (seed 0) and core-only ==")
perm = np.random.default_rng(0).permutation(n); h = np.zeros(n, bool); h[perm[:n // 2]] = True
for lab, m in [("all", allm), ("half 1", h), ("half 2", ~h), ("core |a|<=2 and |b|<=2", (abs(a) <= 2) & (abs(b) <= 2))]:
    X, w = fit(six, m)
    print("fit=%-24s n=%3d const=%+.4f a=%+.4f b=%+.4f a^2=%+.4f a*b=%+.4f tanh=%+.4f" % ((lab, m.sum()) + tuple(w)))
print("\n== X6 one partition (seed 0), row-paired OOF squared-error diff six minus five by region ==")
perm = np.random.default_rng(0).permutation(n); folds = np.array_split(perm, K); e = np.zeros((2, n))
for fi in (0, 1):
    X = np.column_stack(forms[fi][1])
    for f in folds:
        tr = np.setdiff1d(perm, f); w, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None); e[fi, f] = (y[f] - X[f] @ w) ** 2
d = e[1] - e[0]
for lab, m in [("all", allm), ("|a|<=1", abs(a) <= 1), ("1<|a|<=2", (abs(a) > 1) & (abs(a) <= 2)), ("|a|>2", abs(a) > 2), ("a<0", a < 0), ("a>=0", a >= 0)]:
    print("region=%-10s n=%3d five=%.4f six=%.4f diff=%+.4f se_over_rows=%.4f share_of_total_gain=%.3f" % (lab, m.sum(), e[0][m].mean(), e[1][m].mean(), d[m].mean(), d[m].std(ddof=1) / np.sqrt(m.sum()), d[m].sum() / d.sum()))
