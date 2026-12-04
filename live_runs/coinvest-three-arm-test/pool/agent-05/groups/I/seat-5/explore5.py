"""Follow-ups (facts, no scores): (a) does the multiple carry feature information inside the loss groups?
(b) residual shape of log multiple and heteroskedasticity (c) leverage by sector group and by time half."""
import numpy as np
from scipy import stats

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
loss = d["loss"]
K = ~np.isnan(loss)


def z0(x):
    return np.where(np.isnan(x), 0.0, x)


rd = d["response_days"]
q = d["sponsor_prior_quartile"]
ro = d["management_rollover"]
F = {
    "resp": z0(np.log2(rd / 6.0)),
    "no_request": np.isnan(rd).astype(float),
    "breadth": np.log2(d["syndicate_breadth"] / 2.0),
    "quartile": np.where(np.isnan(q), 1.5, q - 1.0),
    "first_time": np.isnan(q).astype(float),
    "leverage": d["leverage"] - 5.0,
    "premium": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "rollover": z0((ro - 34.0) / 10.0),
    "window": -np.log2(d["days_to_decide"] / 15.0),
    "dfr_excess": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2),
    "gp": np.log2(d["gp_commitment"] / 2.0),
}
names = list(F)
X = np.column_stack([F[k] for k in names])[K]
y = loss[K]
lm = np.log(d["multiple"][K])


def ols(Xm, t):
    Xb = np.column_stack([np.ones(len(t)), Xm])
    beta, *_ = np.linalg.lstsq(Xb, t, rcond=None)
    r = t - Xb @ beta
    s2 = r @ r / (len(t) - Xb.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xb.T @ Xb)))
    return beta, se, r


print("== (a) OLS of log multiple inside the loss groups ==")
b_all, se_all, r_all = ols(X, lm)
b1, se1, _ = ols(X[y == 1], lm[y == 1])
b0, se0, _ = ols(X[y == 0], lm[y == 0])
print("  %-12s %16s %16s %16s" % ("term", "all", "loss=1 (n=%d)" % (y == 1).sum(), "loss=0 (n=%d)" % (y == 0).sum()))
for i, k in enumerate(names):
    print("  %-12s %7.3f (t%5.2f) %7.3f (t%5.2f) %7.3f (t%5.2f)" % (
        k, b_all[i + 1], b_all[i + 1] / se_all[i + 1], b1[i + 1], b1[i + 1] / se1[i + 1], b0[i + 1], b0[i + 1] / se0[i + 1]))

print()
print("== (b) residual shape ==")
r = r_all
sd = r.std()
print("  resid sd %.4f ; logistic scale implied sd*sqrt(3)/pi = %.4f ; 1/scale = %.3f" % (sd, sd * np.sqrt(3) / np.pi, np.pi / (sd * np.sqrt(3))))
qs = [0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
emp = np.quantile(r / sd, qs)
print("  quantile   empirical  normal  logistic(std)  t5(std)")
for qq, e in zip(qs, emp):
    print("  %5.2f     %7.3f   %7.3f   %7.3f   %7.3f" % (qq, e, stats.norm.ppf(qq), stats.logistic.ppf(qq) * np.sqrt(3) / np.pi, stats.t.ppf(qq, 5) / np.sqrt(5 / 3)))
print("  KS vs normal p=%.3f ; vs logistic p=%.3f" % (stats.kstest(r / sd, "norm").pvalue, stats.kstest(r / sd * np.pi / np.sqrt(3), "logistic").pvalue))
print("  heteroskedasticity: OLS of log(resid^2) on terms (t-stats):")
bh, seh, _ = ols(X, np.log(r ** 2 + 1e-6))
print("   ", " ".join("%s %.2f" % (k, bh[i + 1] / seh[i + 1]) for i, k in enumerate(names)))
fit = lm - r
for lo, hi in [(-9, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 9)]:
    m = (fit >= lo) & (fit < hi)
    print("  fitted log multiple in [%.1f,%.1f): n=%3d resid sd %.3f  loss rate %.3f  mean fitted %.3f" % (lo, hi, m.sum(), r[m].std(), y[m].mean(), fit[m].mean()))
# year component of the residual
yr = d["year"][K]
ym = np.array([r[yr == t].mean() for t in range(15)])
nn = np.array([(yr == t).sum() for t in range(15)])
within = np.sum([((r[yr == t] - ym[t]) ** 2).sum() for t in range(15)]) / (len(r) - 15)
between_var = max(ym.var(ddof=1) - within / nn.mean(), 0)
print("  year means of residual: sd %.3f ; within-year resid sd %.3f ; implied year-effect sd %.3f" % (ym.std(ddof=1), np.sqrt(within), np.sqrt(between_var)))

print()
print("== (c) leverage slope (OLS on log multiple, other note terms included) by sector group and time half ==")
sec = d["sector"][K]
inS = np.isin(sec, [1, 4, 6])
late = yr >= 8
li = names.index("leverage")
Xo = np.delete(X, li, axis=1)
lev = X[:, li]
cells = {"N05 sectors, early": inS & ~late, "N05 sectors, late": inS & late, "other sectors, early": ~inS & ~late, "other sectors, late": ~inS & late}
cols = [lev * m for m in cells.values()]
bb, ss, _ = ols(np.column_stack([Xo] + cols), lm)
k0 = Xo.shape[1] + 1
for j, (nm, m) in enumerate(cells.items()):
    print("  %-22s n=%3d  slope %7.3f (se %.3f) t %5.2f" % (nm, m.sum(), bb[k0 + j], ss[k0 + j], bb[k0 + j] / ss[k0 + j]))
for s in range(8):
    cols = [lev * (sec == s), lev * (sec != s)]
    bb, ss, _ = ols(np.column_stack([Xo] + cols), lm)
    print("  sector %d: slope %7.3f (se %.3f) t %5.2f | rest %7.3f (se %.3f)" % (s, bb[k0], ss[k0], bb[k0] / ss[k0], bb[k0 + 1], ss[k0 + 1]))
print("  sector means of OLS residual (log multiple):", " ".join("%d:%.3f" % (s, r[sec == s].mean()) for s in range(8)))
print("  sector ANOVA on OLS residual: F=%.3f p=%.4f" % tuple(stats.f_oneway(*[r[sec == s] for s in range(8)])))
