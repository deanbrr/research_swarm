import numpy as np
from scipy.stats import norm, kurtosis, skew, shapiro

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
known = ~np.isnan(d["loss"])
y = d["loss"][known]
N = known.sum()
lm = np.log(d["multiple"][known])


def nz(v, fill=0.0):
    v = np.asarray(v, float).copy()
    v[np.isnan(v)] = fill
    return v


f = {}
rd = d["response_days"].astype(float)
f["lrd"] = nz(np.log2(rd / 6.0))
f["rd_miss"] = np.isnan(rd).astype(float)
f["lsb"] = np.log2(d["syndicate_breadth"] / 2.0)
q = d["sponsor_prior_quartile"].astype(float)
f["spq"] = nz((q - 1) / 3.0, 0.5)
f["first"] = np.isnan(q).astype(float)
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
f["lev_cyc"] = (d["leverage"] - 5.0) * cyc
f["lev_non"] = (d["leverage"] - 5.0) * (1 - cyc)
f["prem"] = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25)
f["lgp"] = np.log2(d["gp_commitment"] / 2.07)
names = list(f)
sec = np.column_stack([(d["sector"] == s).astype(float) for s in range(1, 8)])
X = np.column_stack([np.ones(N)] + [f[k][known] for k in names] + [sec[known]])
allnames = ["const"] + names + ["sec%d" % s for s in range(1, 8)]

b, *_ = np.linalg.lstsq(X, lm, rcond=None)
r = lm - X @ b
s = np.sqrt((r ** 2).sum() / (N - X.shape[1]))
print("OLS core+sector: resid sd %.4f, skew %.3f, excess kurtosis %.3f, shapiro p=%.4g" % (s, skew(r), kurtosis(r), shapiro(r).pvalue))
print("residual quantiles / sd:", np.round(np.quantile(r / s, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]), 3))
print("normal quantiles       :", np.round(norm.ppf([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]), 3))
mu = X @ b
pn = norm.cdf(-mu / s)
print("mean predicted loss (normal) %.4f vs actual %.4f" % (pn.mean(), y.mean()))
# empirical-cdf version (leave-one-out is not needed for a rough look)
pe = np.array([(r < -m).mean() for m in mu])
print("mean predicted loss (empirical cdf) %.4f" % pe.mean())
print("calibration by quintile of normal prediction: mean pred normal, mean pred empirical, actual, n")
qs = np.quantile(pn, [0.2, 0.4, 0.6, 0.8])
bins = np.digitize(pn, qs)
for k in range(5):
    m = bins == k
    print("  q%d: %.3f %.3f %.3f n=%d" % (k, pn[m].mean(), pe[m].mean(), y[m].mean(), m.sum()))

# heteroscedasticity: regress log r^2 on features
lr2 = np.log(r ** 2 + 1e-6)
bh, *_ = np.linalg.lstsq(X, lr2, rcond=None)
rh = lr2 - X @ bh
covh = (rh ** 2).sum() / (N - X.shape[1]) * np.linalg.inv(X.T @ X)
print("\nheteroscedasticity: regression of log r^2 on features (t-stats)")
print("  " + " ".join("%s=%.2f" % (k, bh[i] / np.sqrt(covh[i, i])) for i, k in enumerate(allnames)))
print("  corr(|r|, mu) = %.3f" % np.corrcoef(np.abs(r), mu)[0, 1])
# variance by sign of residual relative to mu terciles
ts = np.quantile(mu, [1 / 3, 2 / 3])
tb = np.digitize(mu, ts)
for k in range(3):
    m = tb == k
    print("  mu tercile %d: mean mu %.3f resid sd %.3f skew %.3f" % (k, mu[m].mean(), r[m].std(), skew(r[m])))

# proportional-odds check: separate logits at cutpoints
def fit_logit(X, y, l2=1e-4, iters=200):
    n, p = X.shape
    b = np.zeros(p)
    lam = np.full(p, l2)
    for _ in range(iters):
        z = X @ b
        pr = 1 / (1 + np.exp(-z))
        g = X.T @ (pr - y) + lam * b
        W = pr * (1 - pr)
        H = (X * W[:, None]).T @ X + np.diag(lam)
        step = np.linalg.solve(H, g)
        b = b - step
        if np.abs(step).max() < 1e-10:
            break
    pr = 1 / (1 + np.exp(-(X @ b)))
    W = pr * (1 - pr)
    H = (X * W[:, None]).T @ X + np.diag(lam)
    return b, np.sqrt(np.diag(np.linalg.inv(H)))

Xc = X[:, :10]
print("\nseparate logits for multiple < c (core features, no sectors): coef (se)")
print("  %-6s %5s " % ("cut", "rate") + " ".join("%14s" % k for k in ["const"] + names))
mult = d["multiple"][known]
for c in [0.6, 0.8, 1.0, 1.25, 1.6, 2.2, 3.0]:
    yc = (mult < c).astype(float)
    bc, sc = fit_logit(Xc, yc)
    print("  %-6.2f %5.3f " % (c, yc.mean()) + " ".join("%6.2f (%4.2f) " % (bc[i], sc[i]) for i in range(10)))
print("  OLS-implied (-1.65*b/s):      " + " ".join("%6.2f         " % (-1.65 * b[i] / s) for i in range(10)))
