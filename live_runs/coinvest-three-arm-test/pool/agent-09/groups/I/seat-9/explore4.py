"""Proportional-odds check: do the same slopes hold at every threshold of the multiple?"""
import numpy as np
from scipy.optimize import minimize

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
loss = d["loss"]
known = ~np.isnan(loss)
y = loss[known]
N = known.sum()
mult = d["multiple"][known]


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
cuts = [0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0]
print("share below each cut:", [round(float((mult < c).mean()), 3) for c in cuts])
B, S = [], []
for c in cuts:
    b, se, _ = logit_fit(XB, (mult < c).astype(float))
    B.append(b)
    S.append(se)
B, S = np.array(B), np.array(S)
print("\nslope of 1[multiple < c] at each cut (se)")
print(f"{'':14s}" + "".join(f"   c={c:<9}" for c in cuts))
for i, k in enumerate(names):
    print(f"{k:14s}" + "".join(f" {B[j, i+1]:+.2f}({S[j, i+1]:.2f})" for j in range(len(cuts))))

# within-group dependence of log multiple on features
lm = np.log(mult)
for nm, m in [("loss deals (multiple<1)", y == 1), ("non-loss deals", y == 0)]:
    X = XB[m]
    bl, *_ = np.linalg.lstsq(X, lm[m], rcond=None)
    r = lm[m] - X @ bl
    s2 = r.var(ddof=X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    print(f"\nOLS of log multiple within {nm}: n={m.sum()} resid sd={np.sqrt(s2):.3f}")
    for i, k in enumerate(["intercept"] + names):
        print(f"  {k:14s} beta={bl[i]:+.3f} t={bl[i]/np.sqrt(cov[i, i]):+.2f}")

# distribution of log multiple around 1: fine histogram
h, e = np.histogram(lm, bins=np.arange(-1.0, 1.01, 0.1))
print("\nhist of log multiple -1..1 step 0.1:", h.tolist())
