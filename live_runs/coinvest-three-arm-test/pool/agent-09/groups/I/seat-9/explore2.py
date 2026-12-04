"""Check the notes against the public table: logistic fits with standard errors."""
import numpy as np
from scipy.optimize import minimize

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
loss = d["loss"]
known = ~np.isnan(loss)


def logit_fit(X, y, ridge=None):
    """ML (or ridge-penalised) logistic regression; returns beta, se."""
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


def feats(d):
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
    f["leverage"] = d["leverage"] - 5.0
    f["prem_25"] = (d["entry_multiple"] / d["sector_median_multiple"] - 1.0) / 0.25
    ro = d["management_rollover"]
    rm = np.isnan(ro)
    f["rollover_10"] = np.where(rm, 0.0, (np.where(rm, 34.0, ro) - 34.0) / 10.0)
    f["rollover_missing"] = rm.astype(float)
    f["days_halvings"] = -np.log2(d["days_to_decide"] / 15.0)
    f["dtf_hinge"] = (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05
    f["gp_log2"] = np.log2(d["gp_commitment"] / 2.0)
    return f


NOTE = {"resp_log2": np.log(1.5), "resp_missing": np.log(0.65), "synd_log2": np.log(2.5),
        "quart_lin": np.log(2.2), "first_time": np.log(0.7), "leverage": np.log(1.5),
        "prem_25": np.log(1.4), "rollover_10": np.log(0.8), "days_halvings": np.log(1.4),
        "dtf_hinge": np.log(1.6), "gp_log2": np.log(0.45)}

f = feats(d)
y = loss[known]
names = list(f.keys())
print("=== univariate (intercept + one feature) ===")
for k in names:
    X = np.column_stack([np.ones(known.sum()), f[k][known]])
    b, se, _ = logit_fit(X, y)
    print(f"{k:18s} beta={b[1]:+.3f} se={se[1]:.3f} z={b[1]/se[1]:+.2f}   note={NOTE.get(k, float('nan')):+.3f}")

print("\n=== multivariate (all note features) ===")
X = np.column_stack([np.ones(known.sum())] + [f[k][known] for k in names])
b, se, nll = logit_fit(X, y)
print(f"{'intercept':18s} beta={b[0]:+.3f} se={se[0]:.3f}")
for i, k in enumerate(names):
    nt = NOTE.get(k, float('nan'))
    print(f"{k:18s} beta={b[i+1]:+.3f} se={se[i+1]:.3f} z={b[i+1]/se[i+1]:+.2f}   note={nt:+.3f}  (beta-note)/se={(b[i+1]-nt)/se[i+1]:+.2f}")
print("nll", nll, "null nll", -np.sum(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean())))

print("\n=== correlations among note features (known rows) ===")
M = np.column_stack([f[k][known] for k in names])
C = np.corrcoef(M.T)
for i, k in enumerate(names):
    print(f"{k:18s} " + " ".join(f"{C[i, j]:+.2f}" for j in range(len(names))))

print("\n=== leverage by sector group (N05 sample: sectors 1,4,6) ===")
cyc = np.isin(d["sector"], [1, 4, 6])
for nm, m in [("sectors 1,4,6", cyc), ("other sectors", ~cyc)]:
    mk = m & known
    X = np.column_stack([np.ones(mk.sum())] + [f[k][mk] for k in names])
    b, se, _ = logit_fit(X, loss[mk], ridge=np.r_[0, np.full(len(names), 0.5)])
    i = names.index("leverage") + 1
    print(f"{nm}: n={mk.sum()} leverage beta={b[i]:+.3f} se={se[i]:.3f}")
for s in range(8):
    mk = (d["sector"] == s) & known
    X = np.column_stack([np.ones(mk.sum()), f["leverage"][mk]])
    b, se, _ = logit_fit(X, loss[mk])
    print(f"  sector {s}: n={mk.sum()} univariate leverage beta={b[1]:+.3f} se={se[1]:.3f}")

print("\n=== deal_to_fund shape: loss rate by bin ===")
dtf = d["deal_to_fund_ratio"]
for lo, hi in [(0, .03), (.03, .05), (.05, .075), (.075, .10), (.10, .125), (.125, .15), (.15, .20), (.20, .41)]:
    m = known & (dtf >= lo) & (dtf < hi)
    print(f"  [{lo:.3f},{hi:.3f}) n={m.sum()} loss={loss[m].mean():.3f}")

print("\n=== response_days: loss rate by bin ===")
r = d["response_days"]
for lo, hi in [(1, 3), (3, 5), (5, 7), (7, 10), (10, 15), (15, 50)]:
    m = known & (r >= lo) & (r < hi)
    print(f"  [{lo},{hi}) n={m.sum()} loss={loss[m].mean():.3f}")

print("\n=== premium: loss rate by bin ===")
pr = d["entry_multiple"] / d["sector_median_multiple"]
for lo, hi in [(0, .8), (.8, .9), (.9, 1.0), (1.0, 1.1), (1.1, 1.25), (1.25, 3)]:
    m = known & (pr >= lo) & (pr < hi)
    print(f"  [{lo},{hi}) n={m.sum()} loss={loss[m].mean():.3f}")

print("\n=== days_to_decide vs others ===")
for k in ["syndicate_breadth", "auction_rounds", "leverage", "deal_to_fund_ratio", "gp_commitment", "response_days"]:
    v = d[k].astype(float)
    ok = ~np.isnan(v)
    print(f"  corr(log days, {k}) = {np.corrcoef(np.log(d['days_to_decide'][ok]), v[ok])[0, 1]:+.3f}")
