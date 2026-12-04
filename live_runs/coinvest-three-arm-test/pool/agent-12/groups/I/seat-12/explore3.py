import numpy as np
from scipy.stats import chi2

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
known = ~np.isnan(d["loss"])
y = d["loss"][known]
N = known.sum()


def nz(v, fill=0.0):
    v = np.asarray(v, float).copy()
    v[np.isnan(v)] = fill
    return v


def feats(d):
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
    return f


def fit_logit(X, y, l2=1e-6, iters=200):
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
    z = X @ b
    pr = 1 / (1 + np.exp(-z))
    W = pr * (1 - pr)
    H = (X * W[:, None]).T @ X + np.diag(lam)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))
    return b, se, ll, pr


f = feats(d)
names = list(f)
X = np.column_stack([np.ones(N)] + [f[k][known] for k in names])
b, se, ll0, pr0 = fit_logit(X, y)
print("core model ll=%.2f" % ll0)
for i, k in enumerate(["const"] + names):
    print("  %-10s %8.3f %8.3f z=%6.2f" % (k, b[i], se[i], b[i] / se[i]))

# 1. candidates for addition
extra = {}
extra["ldd"] = -np.log2(d["days_to_decide"] / 15.0)
extra["dfr_hinge"] = np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2)
extra["dfr_lin"] = d["deal_to_fund_ratio"] * 10
r = d["management_rollover"].astype(float)
extra["roll"] = nz((r - 34.0) / 10.0)
extra["roll_miss"] = np.isnan(r).astype(float)
g = d["revenue_growth"].astype(float)
extra["growth"] = nz((g - 7.5) / 10.0)
extra["growth_miss"] = np.isnan(g).astype(float)
m_ = d["ebitda_margin"].astype(float)
extra["margin"] = nz((m_ - 21.75) / 10.0)
extra["margin_miss"] = np.isnan(m_).astype(float)
c = d["customer_concentration"].astype(float)
extra["conc"] = nz((c - 14.0) / 10.0)
extra["conc_miss"] = np.isnan(c).astype(float)
t = d["ceo_tenure"].astype(float)
extra["tenure"] = nz(np.log(t / 6.1))
extra["tenure_miss"] = np.isnan(t).astype(float)
extra["log_age"] = np.log(d["company_age"] / 22.0)
extra["log_emp"] = np.log(d["employees"] / 871.0)
extra["log_room"] = np.log(d["data_room_size"] / 631.0)
extra["deck"] = (d["deck_pages"] - 63.0) / 20.0
extra["visits"] = d["site_visits"].astype(float)
extra["board"] = d["board_seats"].astype(float)
extra["fee"] = d["fee_terms"].astype(float)
extra["fee1"] = (d["fee_terms"] == 1).astype(float)
extra["auction"] = d["auction_rounds"].astype(float)
extra["advisor"] = d["advisor_tier"].astype(float)
extra["advisor3"] = (d["advisor_tier"] == 3).astype(float)
extra["region1"] = (d["region"] == 1).astype(float)
extra["region2"] = (d["region"] == 2).astype(float)
extra["year"] = (d["year"] - 7.0) / 7.0
extra["log_mult"] = np.log(d["entry_multiple"] / 11.0)
extra["log_secmed"] = np.log(d["sector_median_multiple"] / 11.1)
extra["lev_sq"] = (d["leverage"] - 5.0) ** 2
extra["quarter4"] = (d["quarter"] == 4).astype(float)
for s in range(8):
    extra["sector%d" % s] = (d["sector"] == s).astype(float)
print("\nadd one feature to core model: coef, se, z, LR chi2")
for k, v in extra.items():
    X1 = np.column_stack([X, v[known]])
    b1, s1, ll1, _ = fit_logit(X1, y)
    print("  %-12s %8.3f %8.3f z=%6.2f LR=%6.2f" % (k, b1[-1], s1[-1], b1[-1] / s1[-1], 2 * (ll1 - ll0)))

# sector block
Xs = np.column_stack([X] + [extra["sector%d" % s][known] for s in range(1, 8)])
_, _, lls, _ = fit_logit(Xs, y)
print("sector block LR=%.2f df=7 p=%.4f" % (2 * (lls - ll0), chi2.sf(2 * (lls - ll0), 7)))

# 2. time stability: early vs late
print("\ntime stability (years 0-7 vs 8-14)")
yr = d["year"][known]
for lo, hi in [(0, 7), (8, 14)]:
    m = (yr >= lo) & (yr <= hi)
    bb, ss, _, _ = fit_logit(X[m], y[m], l2=1e-3)
    print(" years %d-%d n=%d: " % (lo, hi, m.sum()) + " ".join("%s=%.2f(%.2f)" % (k, bb[i], ss[i]) for i, k in enumerate(["const"] + names)))

# 3. year effects: overdispersion of yearly O-E under core model
print("\nyear residuals under core model (O-E, sd under binomial)")
zs = []
for yv in range(15):
    m = yr == yv
    o = y[m].sum(); e = pr0[m].sum(); v = (pr0[m] * (1 - pr0[m])).sum()
    zs.append((o - e) / np.sqrt(v))
    print("  year %2d n=%d O=%d E=%.1f z=%+.2f" % (yv, m.sum(), o, e, zs[-1]))
zs = np.array(zs)
print("  sum z^2 = %.2f on ~15 df (p=%.4f); lag-1 autocorr of z = %.3f" % ((zs ** 2).sum(), chi2.sf((zs ** 2).sum(), 14), np.corrcoef(zs[:-1], zs[1:])[0, 1]))

# quarter-level
per = d["period"][known]
zq = []
for pv in np.unique(per):
    m = per == pv
    o = y[m].sum(); e = pr0[m].sum(); v = (pr0[m] * (1 - pr0[m])).sum()
    zq.append((o - e) / np.sqrt(v))
zq = np.array(zq)
print("  quarter-level: sum z^2 = %.2f on %d; lag-1 autocorr = %.3f" % ((zq ** 2).sum(), len(zq), np.corrcoef(zq[:-1], zq[1:])[0, 1]))

# 4. sponsor effects
sp = d["sponsor"][known]
us = np.unique(sp)
zsps = []
cnt = []
for s in us:
    m = sp == s
    o = y[m].sum(); e = pr0[m].sum(); v = (pr0[m] * (1 - pr0[m])).sum()
    zsps.append((o - e) / np.sqrt(v)); cnt.append(m.sum())
zsps = np.array(zsps); cnt = np.array(cnt)
print("\nsponsors: %d with known outcomes; deals per sponsor: min %d median %d max %d" % (len(us), cnt.min(), np.median(cnt), cnt.max()))
print("  sum z^2 = %.2f on %d (p=%.4f)" % ((zsps ** 2).sum(), len(us), chi2.sf((zsps ** 2).sum(), len(us) - 1)))
# sponsor persistence: split each sponsor's deals into first half and second half by time
a = []; bb_ = []
res = y - pr0
for s in us:
    idx = np.where(sp == s)[0]
    if len(idx) >= 4:
        h = len(idx) // 2
        a.append(res[idx[:h]].mean()); bb_.append(res[idx[h:]].mean())
print("  sponsors with >=4 deals: %d; corr(first-half residual, second-half residual) = %.3f" % (len(a), np.corrcoef(a, bb_)[0, 1]))
# is prior quartile constant per sponsor?
q = d["sponsor_prior_quartile"]
chg = 0
for s in np.unique(d["sponsor"]):
    v = q[d["sponsor"] == s]
    v = v[~np.isnan(v)]
    if len(np.unique(v)) > 1:
        chg += 1
print("  sponsors whose prior quartile changes over time: %d of %d" % (chg, len(np.unique(d["sponsor"]))))
gp = d["gp_commitment"]
chg = sum(1 for s in np.unique(d["sponsor"]) if len(np.unique(gp[d["sponsor"] == s])) > 1)
print("  sponsors whose gp_commitment changes: %d" % chg)

# 5. multiple
mu = d["multiple"][known]
lm = np.log(mu)
print("\nmultiple: quantiles", np.round(np.quantile(mu, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]), 2))
print("log multiple: mean %.3f sd %.3f skew %.3f" % (lm.mean(), lm.std(), ((lm - lm.mean()) ** 3).mean() / lm.std() ** 3))
print("loss==(multiple<1) agreement:", np.mean((mu < 1) == (y == 1)))
# OLS of log multiple on core features
bo, *_ = np.linalg.lstsq(X, lm, rcond=None)
resid = lm - X @ bo
s2 = resid.var() * N / (N - X.shape[1])
cov = s2 * np.linalg.inv(X.T @ X)
print("OLS log(multiple) on core: resid sd %.3f R2 %.3f" % (np.sqrt(s2), 1 - resid.var() / lm.var()))
for i, k in enumerate(["const"] + names):
    print("  %-10s %8.3f %8.3f t=%6.2f   (logit coef %.3f; ratio %.2f)" % (k, bo[i], np.sqrt(cov[i, i]), bo[i] / np.sqrt(cov[i, i]), b[i], -bo[i] / b[i] if abs(b[i]) > 1e-9 else 0))
# within winners and within losers
for nm, m in [("losers", y == 1), ("winners", y == 0)]:
    bo2, *_ = np.linalg.lstsq(X[m], lm[m], rcond=None)
    r2 = lm[m] - X[m] @ bo2
    s22 = r2.var() * m.sum() / (m.sum() - X.shape[1])
    cv = s22 * np.linalg.inv(X[m].T @ X[m])
    print(" within %s n=%d: " % (nm, m.sum()) + " ".join("%s=%.2f(t%.1f)" % (k, bo2[i], bo2[i] / np.sqrt(cv[i, i])) for i, k in enumerate(["const"] + names)))
# add_ons relation
ao = d["add_ons"][known]
print("\nadd_ons: mean %.2f; corr with log multiple %.3f; by loss: %.2f (loss) vs %.2f (no loss)" % (ao.mean(), np.corrcoef(ao, lm)[0, 1], ao[y == 1].mean(), ao[y == 0].mean()))
X1 = np.column_stack([X, ao])
b1, s1, ll1, _ = fit_logit(X1, y)
print("  add_ons in logit: %.3f (%.3f) note -0.598" % (b1[-1], s1[-1]))
