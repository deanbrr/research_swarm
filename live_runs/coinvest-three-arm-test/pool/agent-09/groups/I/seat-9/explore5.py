"""Curvature, stability over time, covariate shift after year 14, feature ranges."""
import numpy as np
from scipy.optimize import minimize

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
    se = np.sqrt(np.abs(np.diag(np.linalg.inv(H))))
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
XA = np.column_stack([np.ones(len(loss))] + [f[k] for k in names])
XB = XA[known]
b0, se0, nll0 = logit_fit(XB, y)

print("=== feature ranges (all 773 deals): min, 0.5%, 50%, 99.5%, max, sd ===")
for i, k in enumerate(names):
    v = XA[:, i + 1]
    print(f"{k:14s} {v.min():+.2f} {np.quantile(v, .005):+.2f} {np.median(v):+.2f} {np.quantile(v, .995):+.2f} {v.max():+.2f} sd={v.std():.2f}")

print("\n=== curvature: add square of one feature (LR, df 1) ===")
for k in ["resp_log2", "synd_log2", "prem_25", "gp_log2", "lev_cyc", "lev_other", "quart_lin"]:
    X = np.column_stack([XB, f[k][known] ** 2])
    b, se, nll = logit_fit(X, y)
    print(f"{k:14s}^2 beta={b[-1]:+.3f} se={se[-1]:.3f} LR={2*(nll0-nll):.2f}")
lp = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25)
i = names.index("prem_25") + 1
X = XB.copy()
X[:, i] = lp[known]
b, se, nll = logit_fit(X, y)
print(f"premium as log ratio / log 1.25: beta={b[i]:+.3f} se={se[i]:.3f}  nll={nll:.3f} (linear ratio nll {nll0:.3f})")
# quartile as free steps
q = d["sponsor_prior_quartile"]
X = np.column_stack([np.delete(XB, names.index("quart_lin") + 1, axis=1)] + [(q == s).astype(float)[known] for s in (2, 3, 4)])
b, se, nll = logit_fit(X, y)
print("quartile dummies 2,3,4 vs 1 (first_time dummy is then vs q1):", np.round(b[-3:], 3), "se", np.round(se[-3:], 3), f"nll={nll:.3f}")
# dtf alternative shapes
for nm, v in [("hinge 10-20 (note)", f["dtf_hinge"]), ("linear dtf/0.05", d["deal_to_fund_ratio"] / 0.05),
              ("hinge above 10, no cap", np.maximum(d["deal_to_fund_ratio"] - 0.10, 0) / 0.05)]:
    X = XB.copy()
    X[:, names.index("dtf_hinge") + 1] = v[known]
    b, se, nll = logit_fit(X, y)
    j = names.index("dtf_hinge") + 1
    print(f"dtf as {nm}: beta={b[j]:+.3f} se={se[j]:.3f} nll={nll:.3f}")

print("\n=== stability: base model on years 0-7 vs 8-14 ===")
yr = d["year"][known]
for nm, m in [("years 0-7", yr <= 7), ("years 8-14", yr >= 8)]:
    b, se, _ = logit_fit(XB[m], y[m])
    print(nm, "n=%d" % m.sum(), " ".join(f"{k}={b[i+1]:+.2f}({se[i+1]:.2f})" for i, k in enumerate(names)))

print("\n=== covariate shift: mean of each feature, and of the fitted probability, by block of years ===")
p_all = 1 / (1 + np.exp(-(XA @ b0)))
for lo, hi in [(0, 4), (5, 9), (10, 14), (15, 19)]:
    m = (d["year"] >= lo) & (d["year"] <= hi)
    print(f"years {lo:2d}-{hi:2d} n={m.sum():3d} mean fitted p={p_all[m].mean():.3f} | " + " ".join(f"{k}={XA[m, i+1].mean():+.2f}" for i, k in enumerate(names)))
for t in range(15, 20):
    m = d["year"] == t
    print(f"  year {t} n={m.sum()} mean fitted p={p_all[m].mean():.3f}")
print("\nmissing share by block:")
for k in ["response_days", "sponsor_prior_quartile", "management_rollover", "customer_concentration"]:
    print(k, [round(float(np.isnan(d[k][(d['year'] >= lo) & (d['year'] <= hi)]).mean()), 3) for lo, hi in [(0, 4), (5, 9), (10, 14), (15, 19)]])
