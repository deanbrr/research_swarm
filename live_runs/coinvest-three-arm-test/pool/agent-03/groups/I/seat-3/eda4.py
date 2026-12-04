import numpy as np
from scipy import optimize, special, stats
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
N = len(D["loss"]); known = ~np.isnan(D["loss"])
rd = D["response_days"]; q = D["sponsor_prior_quartile"]; r = D["deal_to_fund_ratio"]
cyc = np.isin(D["sector"], [1, 4, 6]).astype(float)
F = {
 "lresp": np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6, rd) / 6)),
 "respmiss": np.isnan(rd).astype(float),
 "lsynd": np.log2(D["syndicate_breadth"] / 2),
 "qstep": np.where(np.isnan(q), 0.0, q - 1),
 "qmiss": np.isnan(q).astype(float),
 "lev_cyc": (D["leverage"] - 5) * cyc,
 "lev_oth": (D["leverage"] - 5) * (1 - cyc),
 "prem": np.log(D["entry_multiple"] / D["sector_median_multiple"]),
 "dfr": np.clip((r - 0.10) / 0.05, 0, 2),
 "lgp": np.log2(D["gp_commitment"] / 2),
}
names = list(F)
y = D["loss"][known]; lm = np.log(D["multiple"][known]); yr = D["year"][known]
X = np.column_stack([np.ones(known.sum())] + [F[k][known] for k in names])
print("log multiple: mean %.3f sd %.3f skew %.3f kurt %.3f; quantiles" % (lm.mean(), lm.std(), stats.skew(lm), stats.kurtosis(lm)), np.quantile(lm, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))
print("multiple values near 1:", np.sort(D["multiple"][known])[np.searchsorted(np.sort(D["multiple"][known]), 0.9):np.searchsorted(np.sort(D["multiple"][known]), 1.1)])
h, e = np.histogram(lm, bins=24)
for hi, ei in zip(h, e[:-1]):
    print(f"  {ei:6.2f} {'#' * hi}")
# OLS of log multiple
b, res_, rk, sv = np.linalg.lstsq(X, lm, rcond=None)
resid = lm - X @ b
s2 = resid.var(ddof=X.shape[1]); cov = s2 * np.linalg.inv(X.T @ X); se = np.sqrt(np.diag(cov))
print("OLS log(multiple): sigma %.3f R2 %.3f" % (np.sqrt(s2), 1 - resid.var() / lm.var()))
for nm, bi, si in zip(["int"] + names, b, se):
    print(f"  {nm:10s} {bi:7.3f} ({si:.3f}) t={bi/si:6.2f}")
print("resid skew %.3f kurt %.3f" % (stats.skew(resid), stats.kurtosis(resid)))
# logistic fit for comparison
def logit_fit(X, y):
    def f(bb):
        z = X @ bb; return -np.sum(y * z - np.logaddexp(0, z))
    def g(bb):
        return -(X.T @ (y - special.expit(X @ bb)))
    rr = optimize.minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS"); bb = rr.x
    p_ = special.expit(X @ bb); H = (X * (p_ * (1 - p_))[:, None]).T @ X
    return bb, np.sqrt(np.diag(np.linalg.inv(H))), -f(bb)
bl, sel, ll = logit_fit(X, y)
print("logistic: ll %.2f" % ll)
for nm, bi, si in zip(["int"] + names, bl, sel):
    print(f"  {nm:10s} {bi:7.3f} ({si:.3f}) z={bi/si:6.2f}")
# implied P(loss) from normal model
pn = stats.norm.cdf((0 - X @ b) / np.sqrt(s2))
pl = special.expit(X @ bl)
print("corr(normal-model p, logistic p) %.3f ; mean pn %.3f mean pl %.3f obs %.3f" % (np.corrcoef(pn, pl)[0, 1], pn.mean(), pl.mean(), y.mean()))
print("in-sample loglik of loss: normal-model %.2f logistic %.2f" % (np.sum(y * np.log(pn) + (1 - y) * np.log(1 - pn)), ll))
# ratio of coefficients: OLS / logistic
print("coef ratio OLS/logit:", np.round(b[1:] / bl[1:], 3))
# is log multiple a mixture? loss vs non-loss distributions
print("log mult | loss: mean %.3f sd %.3f n %d ; | no loss: mean %.3f sd %.3f n %d" % (lm[y == 1].mean(), lm[y == 1].std(), (y == 1).sum(), lm[y == 0].mean(), lm[y == 0].std(), (y == 0).sum()))
# residual sd by year, year means of residual
print("year: mean resid, sd resid, n")
for yv in range(15):
    m = yr == yv
    print(f"  {yv:2d} {resid[m].mean():6.3f} {resid[m].std():5.3f} {m.sum()}")
ym = np.array([resid[yr == yv].mean() for yv in range(15)])
print("between-year sd of mean resid %.3f ; expected from noise %.3f" % (ym.std(ddof=1), np.sqrt(s2 / 38)))
print("lag-k autocorr of yearly mean residual:", [round(float(np.corrcoef(ym[:-k], ym[k:])[0, 1]), 2) for k in range(1, 7)])
# quarter-level
pm = np.array([resid[D["period"][known] == p].mean() for p in range(60) if (D["period"][known] == p).any()])
print("lag-k autocorr of quarterly mean residual:", [round(float(np.corrcoef(pm[:-k], pm[k:])[0, 1]), 2) for k in (1, 2, 3, 4, 8, 12, 16, 20, 24)])
# add_ons relation
ao = D["add_ons"][known]
print("add_ons: corr with loss %.3f, with log mult %.3f; mean by loss: %.2f vs %.2f" % (np.corrcoef(ao, y)[0, 1], np.corrcoef(ao, lm)[0, 1], ao[y == 1].mean(), ao[y == 0].mean()))
# drift of features by 5-year block
print("feature means by block (0-4, 5-9, 10-14, 15-19):")
blocks = [(0, 4), (5, 9), (10, 14), (15, 19)]
allf = dict(F); allf.update({"lev": D["leverage"], "synd": D["syndicate_breadth"], "gp": D["gp_commitment"], "resp": rd, "days": D["days_to_decide"], "entry": D["entry_multiple"], "secmed": D["sector_median_multiple"], "rawdfr": r, "fee": D["fee_terms"], "sector3": (D["sector"] == 3).astype(float), "cyc": cyc})
for k, v in allf.items():
    print(f"  {k:10s}" + " ".join(f"{np.nanmean(v[(D['year'] >= lo) & (D['year'] <= hi)]):8.3f}" for lo, hi in blocks))
