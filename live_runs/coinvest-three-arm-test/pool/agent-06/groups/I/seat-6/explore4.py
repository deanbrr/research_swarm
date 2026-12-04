"""Does `multiple` carry information beyond `loss`? Sponsor effects. Public table only."""
import numpy as np
from scipy import stats

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
loss = d["loss"]
known = ~np.isnan(loss)


def logit_fit(X, y, lam=None, iters=80):
    n, p = X.shape
    b = np.zeros(p)
    lam = np.zeros(p) if lam is None else np.asarray(lam, float)
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (y - pr) - lam * b
        H = (X * (pr * (1 - pr))[:, None]).T @ X + np.diag(lam)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    pr = 1 / (1 + np.exp(-(X @ b)))
    H = (X * (pr * (1 - pr))[:, None]).T @ X + np.diag(lam)
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


rd = d["response_days"]
q = d["sponsor_prior_quartile"]
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
F = {
    "resp_log2": np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0)),
    "no_request": np.isnan(rd).astype(float),
    "synd_log2": np.log2(d["syndicate_breadth"] / 2.0),
    "quart_01": np.where(np.isnan(q), 0.0, (np.where(np.isnan(q), 1.0, q) - 1.0) / 3.0),
    "first_time": np.isnan(q).astype(float),
    "lev_cyc": (d["leverage"] - 5.0) * cyc,
    "lev_non": (d["leverage"] - 5.0) * (1 - cyc),
    "prem": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "dtd_halv": -np.log2(d["days_to_decide"] / 15.0),
    "dtf_hinge": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0.0, 2.0),
    "gp_log2": np.log2(d["gp_commitment"] / 2.0),
    "sector3": (d["sector"] == 3).astype(float),
}
names = list(F)
X = np.column_stack([np.ones(known.sum())] + [F[k][known] for k in names])
y = loss[known]
lm = np.log(d["multiple"][known])
b, se = logit_fit(X, y)
eta = X @ b
print("== logistic vs OLS(log multiple) z-values (sign flipped for OLS so that + = more loss)")
bo, *_ = np.linalg.lstsq(X, lm, rcond=None)
res = lm - X @ bo
s2 = res @ res / (len(lm) - X.shape[1])
seo = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s2)
for i, nm in enumerate(["intercept"] + names):
    print(f"{nm:12s} logit beta={b[i]:+.3f} z={b[i]/se[i]:+.2f} | ols beta={bo[i]:+.3f} z(flipped)={-bo[i]/seo[i]:+.2f}")
print("ols residual sd %.3f, R2 %.3f" % (np.sqrt(s2), 1 - res.var() / lm.var()))

print("\n== within outcome group: corr(log multiple, logistic eta)")
for g in (0, 1):
    r = y == g
    c = np.corrcoef(lm[r], eta[r])[0, 1]
    print(f"loss={g}: n={r.sum()} corr={c:+.3f} (se about {1/np.sqrt(r.sum()):.3f}); mean log multiple {lm[r].mean():+.3f} sd {lm[r].std():.3f}")
# year-demeaned
yr = d["year"][known]
lmd = lm.copy()
for g in (0, 1):
    for yy in range(15):
        r = (y == g) & (yr == yy)
        if r.sum() > 1:
            lmd[r] = lm[r] - lm[r].mean()
for g in (0, 1):
    r = y == g
    print(f"loss={g}: year-demeaned corr(log multiple, eta) = {np.corrcoef(lmd[r], eta[r])[0, 1]:+.3f}")
print("distribution of multiple among losses: quantiles", np.round(np.quantile(d["multiple"][known][y == 1], [0, .1, .25, .5, .75, .9, 1]), 3))
print("distribution of multiple among non-losses: quantiles", np.round(np.quantile(d["multiple"][known][y == 0], [0, .1, .25, .5, .75, .9, 1]), 3))

print("\n== year shock: within-group mean log multiple by year (non-losses / losses) and loss rate")
for yy in range(15):
    r = yr == yy
    print(yy, "lossrate %.3f" % y[r].mean(), "win mean %.3f" % lm[r & (y == 0)].mean(), "loss mean %.3f" % lm[r & (y == 1)].mean())

print("\n== sponsor effect beyond covariates")
sp = d["sponsor"][known]
pr = 1 / (1 + np.exp(-eta))
resid = y - pr
u, c = np.unique(sp, return_counts=True)
# Pearson overdispersion by sponsor: sum over sponsors of (sum resid)^2 / sum p(1-p)
num = np.array([resid[sp == s].sum() ** 2 for s in u])
den = np.array([(pr[sp == s] * (1 - pr[sp == s])).sum() for s in u])
print("sponsors with known outcomes:", len(u), " sum((sum resid)^2)/sum(var) = %.3f (1.0 = no sponsor effect)" % (num.sum() / den.sum()))
big = c >= 5
print("sponsors with >=5 known: %d, ratio = %.3f" % (big.sum(), num[big].sum() / den[big].sum()))
# permutation reference for the ratio
rng = np.random.default_rng(0)
sims = []
for _ in range(2000):
    ys = (rng.random(len(pr)) < pr).astype(float)
    rs = ys - pr
    sims.append(sum(rs[sp == s].sum() ** 2 for s in u) / den.sum())
sims = np.array(sims)
print("simulated ratio under no sponsor effect: mean %.3f sd %.3f; p(sim >= obs) = %.3f" % (sims.mean(), sims.std(), (sims >= num.sum() / den.sum()).mean()))
# same without the sponsor-level covariates (quartile, first-time, gp) in the model
names2 = [k for k in names if k not in ("quart_01", "first_time", "gp_log2")]
X2 = np.column_stack([np.ones(known.sum())] + [F[k][known] for k in names2])
b2, _ = logit_fit(X2, y)
pr2 = 1 / (1 + np.exp(-(X2 @ b2)))
r2 = y - pr2
print("without sponsor covariates: ratio = %.3f" % (sum(r2[sp == s].sum() ** 2 for s in u) / sum((pr2[sp == s] * (1 - pr2[sp == s])).sum() for s in u)))
# temporal: sponsor's earlier residual mean predicts later residual?
per = d["period"][known]
prev_mean = np.full(len(y), np.nan)
prev_n = np.zeros(len(y))
for i in range(len(y)):
    r = (sp == sp[i]) & (per + 20 <= per[i])
    if r.any():
        prev_mean[i] = resid[r].mean()
        prev_n[i] = r.sum()
ok = ~np.isnan(prev_mean)
print("deals with a prior known outcome of the same sponsor: %d; corr(resid, prior mean resid) = %.3f" % (ok.sum(), np.corrcoef(resid[ok], prev_mean[ok])[0, 1]))
ok3 = prev_n >= 3
print("with >=3 prior outcomes: %d; corr = %.3f" % (ok3.sum(), np.corrcoef(resid[ok3], prev_mean[ok3])[0, 1]))
top = sorted(zip(c.tolist(), u.tolist()), reverse=True)[:8]
for cc, s in top:
    r = sp == s
    print(f"sponsor {s}: n={cc} loss rate {y[r].mean():.3f} model mean {pr[r].mean():.3f}")
