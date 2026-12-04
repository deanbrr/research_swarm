"""Sponsor pace: robustness to the busiest sponsor and to year dummies. Coefficients only."""
import numpy as np
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
known = ~np.isnan(d["loss"]); y = d["loss"][known]; N = int(known.sum())
col = lambda n: d[n][known].astype(float)
def logit_fit(X, y, iters=80):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ b))); W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu)); b = b + step
        if np.abs(step).max() < 1e-10: break
    mu = 1 / (1 + np.exp(-(X @ b))); W = mu * (1 - mu)
    cov = np.linalg.inv(X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1]))
    return b, np.sqrt(np.diag(cov)), float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))
year = col("year"); ones = np.ones(N)
rd = col("response_days"); rd_miss = np.isnan(rd).astype(float)
rd_log = np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
syn = np.log2(col("syndicate_breadth") / 2.0)
q = col("sponsor_prior_quartile"); q_miss = np.isnan(q).astype(float)
q_lin = np.where(np.isnan(q), 0.5, (np.where(np.isnan(q), 1.0, q) - 1.0) / 3.0)
sec = col("sector"); cyc = np.isin(sec, [1, 4, 6]).astype(float)
lev = col("leverage") - 5.0
rel = np.log(col("entry_multiple") / col("sector_median_multiple")) / np.log(1.25)
gp = np.log2(col("gp_commitment") / 2.0)
Xc = np.c_[ones, rd_log, rd_miss, syn, q_lin, q_miss, lev * cyc, rel, gp]
YD = np.c_[[(year == v).astype(float) for v in range(1, 15)]].T
allsp, allper = d["sponsor"], d["period"]; idx = np.where(known)[0]; sp = col("sponsor")
def cnt(lo_back, hi_back=1):
    return np.array([((allsp == allsp[i]) & (allper <= allper[i] - hi_back) & (allper >= allper[i] - lo_back)).sum() for i in idx])
same_q = np.array([((allsp == allsp[i]) & (allper == allper[i])).sum() - 1 for i in idx])
n_before = np.array([((allsp == allsp[i]) & (allper < allper[i])).sum() for i in idx])
feats = {"log1p(offers last 4q)": np.log1p(cnt(4)), "log1p(offers last 8q)": np.log1p(cnt(8)), "log1p(offers last 12q)": np.log1p(cnt(12)),
         "log1p(offers last 20q)": np.log1p(cnt(20)), "log1p(all earlier offers)": np.log1p(n_before), "log1p(other offers same quarter)": np.log1p(same_q),
         "first offer": (n_before == 0).astype(float)}
print("feature | core only | core + year dummies | core, without sponsor 13 | core + year dummies, without sponsor 13 | core, years 1-14 only")
for nm, x in feats.items():
    out = []
    for X, m in [(np.c_[Xc, x], np.ones(N, bool)), (np.c_[Xc, YD, x], np.ones(N, bool)), (np.c_[Xc, x], sp != 13), (np.c_[Xc, YD, x], sp != 13), (np.c_[Xc, x], year >= 1)]:
        b, se, ll = logit_fit(X[m], y[m])
        out.append(f"{b[-1]:+.3f} ({b[-1]/se[-1]:+.2f})")
    print(f"{nm:34s} | " + " | ".join(out))
print()
print("loss rate by offers in last 8 quarters (all sponsors | without sponsor 13):")
c8 = cnt(8)
for lo, hi in [(0, 0), (1, 1), (2, 2), (3, 4), (5, 30)]:
    m = (c8 >= lo) & (c8 <= hi); m2 = m & (sp != 13)
    print(f"   {lo}-{hi}: n={int(m.sum())} loss={y[m].mean():.3f} | n={int(m2.sum())} loss={y[m2].mean():.3f}")
print("share of all 773 deals by offers in last 8 quarters:", {k: round(float(np.mean(np.array([((allsp == allsp[i]) & (allper < allper[i]) & (allper >= allper[i] - 8)).sum() for i in range(len(allsp))]) == k)), 3) for k in range(0, 6)})
