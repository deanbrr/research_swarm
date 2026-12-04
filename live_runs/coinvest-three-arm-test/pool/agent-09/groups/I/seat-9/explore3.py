"""Unlisted features, sponsor effect, the shape of `multiple`, year effects."""
import numpy as np
from scipy.optimize import minimize
from scipy import stats

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
loss = d["loss"]
known = ~np.isnan(loss)
y = loss[known]
N = known.sum()


def logit_fit(X, y, ridge=None):
    n, p = X.shape
    if ridge is None:
        ridge = np.zeros(p)

    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(ridge * b * b)

    def grad(b):
        z = X @ b
        pr = 1 / (1 + np.exp(-z))
        return X.T @ (pr - y) + ridge * b

    r = minimize(nll, np.zeros(p), jac=grad, method="BFGS")
    b = r.x
    pr = 1 / (1 + np.exp(-(X @ b)))
    H = (X * (pr * (1 - pr))[:, None]).T @ X + np.diag(ridge)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se, r.fun


def base_feats(d):
    f = {}
    r = d["response_days"]
    miss = np.isnan(r)
    f["resp_log2"] = np.where(miss, 0.0, np.log2(np.where(miss, 6.0, r) / 6.0))
    f["resp_missing"] = miss.astype(float)
    f["synd_log2"] = np.log2(d["syndicate_breadth"] / 2.0)
    q = d["sponsor_prior_quartile"]
    qm = np.isnan(q)
    f["quart_lin"] = np.where(qm, 0.0, (np.where(qm, 2.5, q) - 2.5) / 3.0)
    f["first_time"] = qm.astype(float)
    cyc = np.isin(d["sector"], [1, 4, 6])
    f["lev_cyc"] = (d["leverage"] - 5.0) * cyc
    f["lev_other"] = (d["leverage"] - 5.0) * (~cyc)
    f["prem_25"] = (d["entry_multiple"] / d["sector_median_multiple"] - 1.0) / 0.25
    f["dtf_hinge"] = (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05
    f["gp_log2"] = np.log2(d["gp_commitment"] / 2.0)
    return f


f = base_feats(d)
names = list(f.keys())
XB = np.column_stack([np.ones(N)] + [f[k][known] for k in names])
b0, se0, nll0 = logit_fit(XB, y)
print("=== base model (note features that survive) ===")
for i, k in enumerate(["intercept"] + names):
    print(f"{k:14s} beta={b0[i]:+.3f} se={se0[i]:.3f} z={b0[i]/se0[i]:+.2f}")
print("nll", round(nll0, 3))


def z(v):
    v = v.astype(float)
    m = np.isnan(v)
    mu = np.nanmean(v[known])
    sd = np.nanstd(v[known])
    return np.where(m, 0.0, (v - mu) / sd), m.astype(float)


print("\n=== add one extra feature to the base model: beta (per sd), se, z, LR chi2 ===")
extra = {}
for k in ["data_room_size", "employees", "company_age"]:
    extra["log_" + k] = np.log(d[k].astype(float))
for k in ["deck_pages", "site_visits", "board_seats", "auction_rounds", "advisor_tier", "fee_terms", "region",
          "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "entry_multiple",
          "sector_median_multiple", "leverage", "management_rollover", "days_to_decide", "quarter", "year",
          "deal_to_fund_ratio"]:
    extra[k] = d[k].astype(float)
extra["log_dtf"] = np.log(d["deal_to_fund_ratio"])
extra["log_ceo_tenure"] = np.log(d["ceo_tenure"])
extra["log_cust_conc"] = np.log(d["customer_concentration"])
extra["log_days"] = np.log(d["days_to_decide"].astype(float))
for k, v in extra.items():
    zz, mm = z(v)
    cols = [zz[known]]
    lab = [k]
    if mm[known].sum() >= 15:
        cols.append(mm[known])
        lab.append(k + "_missing")
    X = np.column_stack([XB] + cols)
    b, se, nll = logit_fit(X, y)
    out = "  ".join(f"{lab[j]}: {b[XB.shape[1]+j]:+.3f} se {se[XB.shape[1]+j]:.3f} z {b[XB.shape[1]+j]/se[XB.shape[1]+j]:+.2f}" for j in range(len(cols)))
    print(f"{out}   LR={2*(nll0-nll):.2f} (df {len(cols)})")

print("\n=== categorical extras: LR chi2 vs base ===")
for k in ["sector", "region", "fee_terms", "auction_rounds", "advisor_tier", "board_seats", "quarter"]:
    lv = np.unique(d[k])
    cols = [(d[k] == a).astype(float)[known] for a in lv[1:]]
    X = np.column_stack([XB] + cols)
    b, se, nll = logit_fit(X, y)
    df = len(cols)
    lr = 2 * (nll0 - nll)
    print(f"{k:16s} LR={lr:.2f} df={df} p={1 - stats.chi2.cdf(lr, df):.3f}  betas: " + " ".join(f"{b[XB.shape[1]+j]:+.2f}" for j in range(df)))

print("\n=== year effects: residual by year under base model ===")
p0 = 1 / (1 + np.exp(-(XB @ b0)))
yr = d["year"][known]
res = []
for t in range(15):
    m = yr == t
    o, e = y[m].sum(), p0[m].sum()
    v = (p0[m] * (1 - p0[m])).sum()
    res.append((o - e) / np.sqrt(v))
    print(f"year {t:2d} n={m.sum():3d} obs={o:.0f} exp={e:.1f} z={(o - e) / np.sqrt(v):+.2f} smm={d['sector_median_multiple'][known][m].mean():.2f}")
res = np.array(res)
print("sum z^2 =", round(float((res ** 2).sum()), 2), "(df 15; >25 means year clusters)")
for lag in [1, 2, 3, 4, 5]:
    print(f"  lag-{lag} autocorr of yearly z: {np.corrcoef(res[:-lag], res[lag:])[0, 1]:+.2f}")
smm_y = np.array([d["sector_median_multiple"][known][yr == t].mean() for t in range(15)])
print("corr(yearly z, yearly mean sector_median_multiple) =", round(float(np.corrcoef(res, smm_y)[0, 1]), 3))

print("\n=== sector_median_multiple by sector and year (first rows) ===")
for s in range(8):
    row = []
    for t in range(20):
        m = (d["sector"] == s) & (d["year"] == t)
        row.append(f"{np.unique(d['sector_median_multiple'][m])[0]:.1f}" if m.any() else " -- ")
    print(s, " ".join(row))

print("\n=== sponsor effect ===")
sp = d["sponsor"][known]
u, cnt = np.unique(sp, return_counts=True)
big = u[cnt >= 8]
print("sponsors with >= 8 known deals:", len(big))
zs = []
for s in u:
    m = sp == s
    o, e, v = y[m].sum(), p0[m].sum(), (p0[m] * (1 - p0[m])).sum()
    zs.append((o - e) / np.sqrt(v))
    if m.sum() >= 12:
        print(f"  sponsor {s:3d} n={m.sum():3d} obs={o:.0f} exp={e:.1f} z={(o - e) / np.sqrt(v):+.2f}")
zs = np.array(zs)
print("sum z^2 over sponsors =", round(float((zs ** 2).sum()), 1), "df", len(u))
# prior-deals-only sponsor residual as a feature
per = d["period"][known]
feat = np.zeros(N)
cntp = np.zeros(N)
for i in range(N):
    m = (sp == sp[i]) & (per <= per[i] - 20)
    cntp[i] = m.sum()
    feat[i] = (y[m] - p0[m]).sum() / (m.sum() + 4.0)
X = np.column_stack([XB, feat])
b, se, nll = logit_fit(X, y)
print(f"shrunk past-residual of the same sponsor (outcomes known at decision): beta={b[-1]:+.3f} se={se[-1]:.3f} LR={2*(nll0-nll):.2f}; deals with any past known: {(cntp > 0).sum()}")

print("\n=== multiple: shape ===")
mult = d["multiple"][known]
lm = np.log(mult)
print("log multiple: mean %.3f sd %.3f skew %.3f kurt %.3f" % (lm.mean(), lm.std(), stats.skew(lm), stats.kurtosis(lm)))
print("quantiles of multiple:", np.round(np.quantile(mult, [0, .01, .05, .1, .25, .314, .5, .75, .9, .95, .99, 1]), 3))
h, e = np.histogram(mult, bins=np.arange(0, 3.01, 0.1))
print("hist 0..3 step 0.1:", h.tolist())
print("loss==1 multiples: min %.3f max %.3f ; loss==0: min %.3f" % (mult[y == 1].min(), mult[y == 1].max(), mult[y == 0].min()))
# linear regression of log multiple on base features
bl, *_ = np.linalg.lstsq(XB, lm, rcond=None)
r = lm - XB @ bl
s = r.std(ddof=XB.shape[1])
cov = s * s * np.linalg.inv(XB.T @ XB)
print("OLS of log(multiple): resid sd %.3f R2 %.3f" % (s, 1 - r.var() / lm.var()))
for i, k in enumerate(["intercept"] + names):
    print(f"  {k:14s} beta={bl[i]:+.3f} se={np.sqrt(cov[i, i]):.3f} t={bl[i]/np.sqrt(cov[i, i]):+.2f}   logit beta={b0[i]:+.3f}")
print("resid skew %.3f kurt %.3f" % (stats.skew(r), stats.kurtosis(r)))
print("add_ons vs loss: corr %.3f ; add_ons mean by loss: %.2f (loss) %.2f (no loss)" % (np.corrcoef(d["add_ons"][known], y)[0, 1], d["add_ons"][known][y == 1].mean(), d["add_ons"][known][y == 0].mean()))
