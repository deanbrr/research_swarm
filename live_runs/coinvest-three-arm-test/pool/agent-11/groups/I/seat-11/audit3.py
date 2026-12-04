"""Data audit 3: does the continuous outcome (`multiple`) carry more information about the slopes
than the binary loss? Distribution of log multiple, OLS of log multiple on the note signals,
and the sponsor's past record as a predictor."""
import sys
import numpy as np
from scipy import stats
from scipy.optimize import minimize

D = np.load(sys.argv[1])
d = {k: D[k] for k in D.files}
known = ~np.isnan(d["loss"])
y = d["loss"]
mult = d["multiple"]


def nz(x, fill=0.0):
    return np.where(np.isnan(x), fill, x)


def logit_fit(X, yy, l2=1e-6):
    X1 = np.column_stack([np.ones(len(yy)), X])
    p = X1.shape[1]

    def nll(b):
        z = X1 @ b
        return np.sum(np.logaddexp(0, z) - yy * z) + 0.5 * l2 * np.sum(b[1:] ** 2)

    def grad(b):
        z = X1 @ b
        pr = 1 / (1 + np.exp(-z))
        g = X1.T @ (pr - yy)
        g[1:] += l2 * b[1:]
        return g

    r = minimize(nll, np.zeros(p), jac=grad, method="BFGS")
    b = r.x
    pr = 1 / (1 + np.exp(-(X1 @ b)))
    H = (X1 * (pr * (1 - pr))[:, None]).T @ X1 + l2 * np.eye(p)
    se = np.sqrt(np.diag(np.linalg.pinv(H)))
    return b, se, -nll(b)


rd = d["response_days"]
asked = ~np.isnan(rd)
q = d["sponsor_prior_quartile"]
has = ~np.isnan(q)
roll = d["management_rollover"]
F = {
    "N01": np.where(asked, np.log2(nz(rd, 6.0) / 6.0), 0.0),
    "N02": np.log2(d["syndicate_breadth"] / 2.0),
    "N03": np.where(has, (nz(q, 1.0) - 1.0) / 3.0, 0.0),
    "N04": (~has).astype(float),
    "N05": d["leverage"] - 5.0,
    "N07": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "N08": nz(roll, np.nanmean(roll)) / 10.0,
    "N09": (~asked).astype(float),
    "N10": -np.log2(d["days_to_decide"] / 15.0),
    "N11": (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05,
    "N12": np.log2(d["gp_commitment"] / 2.0),
}
names = list(F)
X = np.column_stack([F[k] for k in names])

lm = np.log(mult[known])
print("== log multiple, 570 known: mean %.3f sd %.3f skew %.3f excess kurt %.3f ; share below 0 %.3f" % (
    lm.mean(), lm.std(), stats.skew(lm), stats.kurtosis(lm), (lm < 0).mean()))
print("quantiles of multiple:", " ".join("%.2f" % v for v in np.quantile(mult[known], [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])))
print("normal-implied loss share from mean/sd of log multiple: %.3f" % stats.norm.cdf(-lm.mean() / lm.std()))
print("log multiple among losses: mean %.3f sd %.3f ; among non-losses: mean %.3f sd %.3f" % (
    lm[y[known] == 1].mean(), lm[y[known] == 1].std(), lm[y[known] == 0].mean(), lm[y[known] == 0].std()))
h, e = np.histogram(lm, bins=np.arange(-2.25, 3.26, 0.25))
print("histogram of log multiple (bin left edge: count):", " ".join("%.2f:%d" % (a, c) for a, c in zip(e[:-1], h)))

print("\n== OLS of log multiple on the 11 note signals: coef (se) t   vs logit z on loss")
Xk = np.column_stack([np.ones(known.sum()), X[known]])
beta, *_ = np.linalg.lstsq(Xk, lm, rcond=None)
res = lm - Xk @ beta
s2 = res @ res / (len(lm) - Xk.shape[1])
cov = s2 * np.linalg.inv(Xk.T @ Xk)
bl, sl, _ = logit_fit(X[known], y[known])
print("residual sd %.3f  R2 %.4f" % (np.sqrt(s2), 1 - res.var() / lm.var()))
for i, k in enumerate(names):
    t = beta[i + 1] / np.sqrt(cov[i + 1, i + 1])
    print("%s  ols %+.3f (%.3f) t %+.2f | logit %+.3f (%.3f) z %+.2f | ratio -logit/ols %.2f" % (
        k, beta[i + 1], np.sqrt(cov[i + 1, i + 1]), t, bl[i + 1], sl[i + 1], bl[i + 1] / sl[i + 1],
        -bl[i + 1] / beta[i + 1] if abs(beta[i + 1]) > 1e-9 else float("nan")))
print("skew of OLS residual %.3f excess kurt %.3f" % (stats.skew(res), stats.kurtosis(res)))

# Does the multiple of non-loss deals depend on the signals (beyond the loss indicator)?
print("\n== within outcome class: OLS of log multiple on signals among non-losses and among losses")
for nm, msk in (("non-loss", y[known] == 0), ("loss", y[known] == 1)):
    Xm = Xk[msk]
    bm, *_ = np.linalg.lstsq(Xm, lm[msk], rcond=None)
    rr = lm[msk] - Xm @ bm
    s2m = rr @ rr / (len(rr) - Xm.shape[1])
    cm = s2m * np.linalg.inv(Xm.T @ Xm)
    print(nm, "n", int(msk.sum()), " ".join("%s %+.2f(t%+.1f)" % (k, bm[i + 1], bm[i + 1] / np.sqrt(cm[i + 1, i + 1])) for i, k in enumerate(names)))

print("\n== sponsor past record (only outcomes known at the decision quarter)")
sp = d["sponsor"]
per = d["period"]
pbar = y[known].mean()
past_n = np.zeros(len(y))
past_l = np.zeros(len(y))
past_lm = np.zeros(len(y))
for i in range(len(y)):
    m = (sp == sp[i]) & known & (per + 20 <= per[i])
    past_n[i] = m.sum()
    past_l[i] = y[m].sum()
    past_lm[i] = np.log(mult[m]).sum() if m.any() else 0.0
print("known deals with >=1 resolved past deal of the same sponsor: %d ; with >=3: %d" % ((known & (past_n >= 1)).sum(), (known & (past_n >= 3)).sum()))
for kk in (2.0, 5.0, 10.0):
    shr = (past_l + kk * pbar) / (past_n + kk) - pbar
    ba, sa, lla = logit_fit(np.column_stack([X, shr])[known], y[known])
    bb, sb, llb = logit_fit(X[known], y[known])
    print("shrunk past loss rate of sponsor (k=%.0f), all 570: slope %+.3f (%.3f) z %+.2f LR %.2f ; sd of feature %.4f" % (
        kk, ba[-1], sa[-1], ba[-1] / sa[-1], 2 * (lla - llb), shr[known].std()))
print("deals offered by sponsor so far (log1p count) as a feature:")
cnt = np.array([((sp == sp[i]) & (per < per[i])).sum() for i in range(len(y))], float)
ba, sa, lla = logit_fit(np.column_stack([X, np.log1p(cnt)])[known], y[known])
bb, sb, llb = logit_fit(X[known], y[known])
print("  slope %+.3f (%.3f) LR %.2f" % (ba[-1], sa[-1], 2 * (lla - llb)))

print("\n== year effect in the latent scale: OLS of log multiple with year dummies")
Yd = np.column_stack([(d["year"][known] == s).astype(float) for s in range(1, 15)])
Xy = np.column_stack([Xk, Yd])
by, *_ = np.linalg.lstsq(Xy, lm, rcond=None)
ry = lm - Xy @ by
print("R2 without year dummies %.4f, with %.4f" % (1 - res.var() / lm.var(), 1 - ry.var() / lm.var()))
yre = np.concatenate([[0.0], by[-14:]])
print("year effects (vs year 0):", " ".join("%+.2f" % v for v in yre))
