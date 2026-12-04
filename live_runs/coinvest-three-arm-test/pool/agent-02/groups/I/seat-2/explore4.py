"""Follow-ups on years 0-14: sponsor activity, sector stability, drift of the signals into years 15-19, index from the multiple.
Coefficients only; no candidate scores."""
import numpy as np

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
known = ~np.isnan(d["loss"])
y = d["loss"][known]
N = int(known.sum())


def col(name):
    return d[name][known].astype(float)


def logit_fit(X, y, ridge=None, iters=80):
    n, p = X.shape
    b = np.zeros(p)
    R = np.zeros(p) if ridge is None else np.asarray(ridge, float)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ b)))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + np.diag(R)
        g = X.T @ (y - mu) - R * b
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    mu = 1 / (1 + np.exp(-(X @ b)))
    W = mu * (1 - mu)
    H = X.T @ (X * W[:, None]) + np.diag(R)
    cov = np.linalg.inv(H)
    ll = float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))
    return b, np.sqrt(np.diag(cov)), ll, mu


year = col("year")
ones = np.ones(N)
rd = col("response_days")
rd_miss = np.isnan(rd).astype(float)
rd_log = np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
syn = np.log2(col("syndicate_breadth") / 2.0)
q = col("sponsor_prior_quartile")
q_miss = np.isnan(q).astype(float)
q_lin = np.where(np.isnan(q), 0.5, (np.where(np.isnan(q), 1.0, q) - 1.0) / 3.0)
lev = col("leverage") - 5.0
sec = col("sector")
cyc = np.isin(sec, [1, 4, 6]).astype(float)
rel = np.log(col("entry_multiple") / col("sector_median_multiple")) / np.log(1.25)
gp = np.log2(col("gp_commitment") / 2.0)
core_names = ["const", "resp log2", "resp missing", "synd log2", "quartile lin", "q missing", "lev in cyc", "relprice", "gp log2"]
Xc = np.c_[ones, rd_log, rd_miss, syn, q_lin, q_miss, lev * cyc, rel, gp]
bc, sc, llc, mu = logit_fit(Xc, y)

print("== sponsor activity ==")
allsp, allper = d["sponsor"], d["period"]
idx = np.where(known)[0]
n_before = np.array([((allsp == allsp[i]) & (allper < allper[i])).sum() for i in idx])
n_last8 = np.array([((allsp == allsp[i]) & (allper < allper[i]) & (allper >= allper[i] - 8)).sum() for i in idx])
n_total = np.array([(allsp == allsp[i]).sum() for i in idx])
for nm, x in [("log1p(earlier offers)", np.log1p(n_before)), ("log1p(offers in last 8 quarters)", np.log1p(n_last8)), ("earlier offers == 0 (first offer)", (n_before == 0).astype(float))]:
    b, se, ll, _ = logit_fit(np.c_[Xc, x], y)
    print(f"   {nm:36s} b={b[-1]:+.3f} se={se[-1]:.3f} z={b[-1]/se[-1]:+.2f}")
    for lo, hi in [(0, 4), (5, 9), (10, 14)]:
        m = (year >= lo) & (year <= hi)
        b, se, ll, _ = logit_fit(np.c_[Xc[m], x[m]], y[m])
        print(f"        years {lo}-{hi}: b={b[-1]:+.3f} se={se[-1]:.3f}")
print("   loss rate by number of earlier offers of the sponsor:")
for lo, hi in [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 100)]:
    m = (n_before >= lo) & (n_before <= hi)
    print(f"      {lo:2d}-{hi:3d}: n={int(m.sum())} loss={y[m].mean():.3f} model expects {mu[m].mean():.3f}")
print("   the busiest sponsors (known deals, loss rate, model expectation):")
sp = col("sponsor")
u, c = np.unique(sp, return_counts=True)
for s in u[np.argsort(-c)][:8]:
    m = sp == s
    print(f"      sponsor {int(s):3d}: known deals={int(m.sum())} loss={y[m].mean():.3f} expected={mu[m].mean():.3f} years {int(year[m].min())}-{int(year[m].max())}")

print()
print("== sector stability (loss rate, years 0-7 | 8-14) ==")
for s in range(8):
    m1 = (sec == s) & (year <= 7)
    m2 = (sec == s) & (year >= 8)
    print(f"   sector {s}: {y[m1].mean():.3f} (n={int(m1.sum())}, expected {mu[m1].mean():.3f}) | {y[m2].mean():.3f} (n={int(m2.sum())}, expected {mu[m2].mean():.3f})")
print("== fee_terms stability (loss rate, years 0-7 | 8-14) ==")
ft = col("fee_terms")
for s in range(3):
    m1 = (ft == s) & (year <= 7)
    m2 = (ft == s) & (year >= 8)
    print(f"   fee_terms {s}: {y[m1].mean():.3f} (n={int(m1.sum())}, expected {mu[m1].mean():.3f}) | {y[m2].mean():.3f} (n={int(m2.sum())}, expected {mu[m2].mean():.3f})")

print()
print("== drift of the signals: years 0-4, 5-9, 10-14, 15-19 (all 773 deals) ==")
ya = d["year"]


def blk(name, x):
    out = []
    for lo, hi in [(0, 4), (5, 9), (10, 14), (15, 19)]:
        m = (ya >= lo) & (ya <= hi)
        out.append(f"{np.nanmean(x[m]):7.3f}/{np.nanstd(x[m]):6.3f}")
    print(f"   {name:30s} mean/sd: " + " | ".join(out))


blk("response missing share", np.isnan(d["response_days"]).astype(float))
blk("log2(resp/6)", np.log2(d["response_days"] / 6.0))
blk("log2(synd/2)", np.log2(d["syndicate_breadth"] / 2.0))
blk("quartile missing share", np.isnan(d["sponsor_prior_quartile"]).astype(float))
blk("quartile", d["sponsor_prior_quartile"])
blk("leverage", d["leverage"])
blk("rel price (log/log1.25)", np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25))
blk("log2(gp/2)", np.log2(d["gp_commitment"] / 2.0))
blk("fund share", d["deal_to_fund_ratio"])
blk("days_to_decide log2", np.log2(d["days_to_decide"] / 15.0))
blk("cyclical sector share", np.isin(d["sector"], [1, 4, 6]).astype(float))
blk("deals per year", np.ones(len(ya)) * 0 + 1)
for lo, hi in [(0, 4), (5, 9), (10, 14), (15, 19)]:
    print(f"   deals in years {lo}-{hi}: {int(((ya >= lo) & (ya <= hi)).sum())}")
print("   linear predictor of the core model, mean/sd by block:")
A = d
rdA = A["response_days"]
XA = np.c_[np.ones(len(ya)), np.where(np.isnan(rdA), 0.0, np.log2(np.where(np.isnan(rdA), 6.0, rdA) / 6.0)), np.isnan(rdA).astype(float),
           np.log2(A["syndicate_breadth"] / 2.0),
           np.where(np.isnan(A["sponsor_prior_quartile"]), 0.5, (np.where(np.isnan(A["sponsor_prior_quartile"]), 1.0, A["sponsor_prior_quartile"]) - 1.0) / 3.0),
           np.isnan(A["sponsor_prior_quartile"]).astype(float),
           (A["leverage"] - 5.0) * np.isin(A["sector"], [1, 4, 6]),
           np.log(A["entry_multiple"] / A["sector_median_multiple"]) / np.log(1.25),
           np.log2(A["gp_commitment"] / 2.0)]
etaA = XA @ bc
pA = 1 / (1 + np.exp(-etaA))
for lo, hi in [(0, 4), (5, 9), (10, 14), (15, 19)]:
    m = (ya >= lo) & (ya <= hi)
    print(f"      years {lo}-{hi}: eta mean {etaA[m].mean():+.3f} sd {etaA[m].std():.3f}; mean fitted p {pA[m].mean():.3f}; sd of p {pA[m].std():.3f}")

print()
print("== the multiple as a second look at the same index ==")
lm = np.log(col("multiple"))
coef, *_ = np.linalg.lstsq(Xc, lm, rcond=None)
idx_ols = -(Xc[:, 1:] @ coef[1:])
b, se, ll, _ = logit_fit(np.c_[ones, idx_ols], y)
print(f"   logit of loss on the OLS index alone: slope {b[1]:.3f} se {se[1]:.3f}; loglik {ll:.2f} (core logit {llc:.2f}, null -354.71)")
r = lm - Xc @ coef
print("   OLS residuals: sd by fitted-index tercile:", [round(float(r[(idx_ols >= lo) & (idx_ols <= hi)].std()), 3) for lo, hi in zip(np.quantile(idx_ols, [0, 1 / 3, 2 / 3]), np.quantile(idx_ols, [1 / 3, 2 / 3, 1]))])
print("   OLS residual quantiles 1/5/25/50/75/95/99:", np.round(np.quantile(r, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]), 3), "kurtosis", round(float((r ** 4).mean() / r.var() ** 2), 2))
print("   multiple among losses: quantiles", np.round(np.quantile(col("multiple")[y == 1], [0, 0.1, 0.5, 0.9, 1]), 2), "; among non-losses:", np.round(np.quantile(col("multiple")[y == 0], [0, 0.1, 0.5, 0.9, 1]), 2))
# year effect in log multiple
ym = np.array([r[year == v].mean() for v in range(15)])
print("   yearly mean OLS residual of log multiple:", np.round(ym, 2))
print("   one-way variance: between-year sd of mean residual", round(float(ym.std()), 3), "expected from noise alone", round(float(r.std() / np.sqrt(38)), 3))
