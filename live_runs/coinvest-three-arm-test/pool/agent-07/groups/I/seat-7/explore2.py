# Check each research note against the public table (years 0-14, 570 resolved deals).
# Logistic regression of loss on the note-coded cue, with decision-year fixed effects.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(linewidth=200, precision=4, suppress=True)
d = np.load("<problem>/data/public/train.npz")
known = ~np.isnan(d["loss"])
D = {k: d[k][known].astype(float) for k in d.files}
y = D["loss"]; n = len(y)
yr = D["year"].astype(int)
YFE = np.zeros((n, 15)); YFE[np.arange(n), yr] = 1.0

def logit_fit(X, y, l2=1e-6):
    def nll(w):
        z = X @ w
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(w * w)
    def grad(w):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        return X.T @ (p - y) + l2 * w
    r = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    w = r.x
    p = 1 / (1 + np.exp(-(X @ w)))
    H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1])
    cov = np.linalg.inv(H)
    return w, np.sqrt(np.diag(cov)), -nll(w)

def cue_cols():
    c = {}
    rd = D["response_days"]; miss = np.isnan(rd)
    c["N01 log2(resp/6) [claim +0.405]"] = np.where(miss, 0.0, np.log2(np.where(miss, 6.0, rd) / 6.0))
    c["N09 resp missing [claim -0.431]"] = miss.astype(float)
    q = D["sponsor_prior_quartile"]; qm = np.isnan(q)
    c["N03 quartile step [claim +0.263]"] = np.where(qm, 0.0, np.where(qm, 2.5, q) - 2.5)
    c["N04 quartile missing [claim -0.357]"] = qm.astype(float)
    c["N05 leverage-5 [claim +0.405]"] = D["leverage"] - 5.0
    prem = D["entry_multiple"] / D["sector_median_multiple"] - 1.0
    c["N07 premium/0.25 [claim +0.336]"] = prem / 0.25
    mr = D["management_rollover"]; mm = np.isnan(mr)
    c["N08 (rollover-35)/10 [claim -0.223]"] = np.where(mm, 0.0, (np.where(mm, 35.0, mr) - 35.0) / 10.0)
    c["N08m rollover missing [no claim]"] = mm.astype(float)
    c["N10 -log2(days/15) [claim +0.336]"] = -np.log2(D["days_to_decide"] / 15.0)
    c["N11 clip((dtf-.10)/.05,0,2) [claim +0.470]"] = np.clip((D["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2)
    c["N02 log2(synd/2) [claim +0.916]"] = np.log2(D["syndicate_breadth"] / 2.0)
    c["N12 log2(gp/2) [claim -0.799]"] = np.log2(D["gp_commitment"] / 2.0)
    return c

C = cue_cols()
print("== one cue at a time, year fixed effects: coef (se) z ==")
for k, v in C.items():
    X = np.column_stack([YFE, v])
    w, se, ll = logit_fit(X, y)
    print(f"{k:46s} coef={w[-1]:+.3f} se={se[-1]:.3f} z={w[-1]/se[-1]:+.2f}  mean={v.mean():+.3f} sd={v.std():.3f}")
print()
print("== all note cues jointly, year fixed effects ==")
names = list(C.keys())
X = np.column_stack([YFE] + [C[k] for k in names])
w, se, ll = logit_fit(X, y)
for i, k in enumerate(names):
    j = 15 + i
    print(f"{k:46s} coef={w[j]:+.3f} se={se[j]:.3f} z={w[j]/se[j]:+.2f}")
print()
print("== N05 leverage by sector group (note sample: sectors 1,4,6) ==")
cyc = np.isin(D["sector"].astype(int), [1, 4, 6]).astype(float)
X = np.column_stack([YFE, (D["leverage"] - 5.0) * cyc, (D["leverage"] - 5.0) * (1 - cyc), cyc])
w, se, ll = logit_fit(X, y)
for nm, j in [("leverage in sectors 1,4,6", 15), ("leverage in other sectors", 16), ("sector-group dummy", 17)]:
    print(f"{nm:46s} coef={w[j]:+.3f} se={se[j]:.3f} z={w[j]/se[j]:+.2f}")
print()
print("== other decision-time fields, one at a time, year fixed effects (standardised) ==")
others = ["region","fee_terms","auction_rounds","advisor_tier","data_room_size","deck_pages","site_visits","board_seats",
          "entry_multiple","sector_median_multiple","revenue_growth","ebitda_margin","customer_concentration","ceo_tenure",
          "company_age","employees","quarter","gp_commitment","syndicate_breadth","days_to_decide","leverage","deal_to_fund_ratio"]
for k in others:
    v = D[k].copy(); m = np.isnan(v)
    if k in ("data_room_size","employees","company_age"):
        v = np.log(v)
    mu = np.nanmean(v); sd = np.nanstd(v)
    z = np.where(m, 0.0, (np.where(m, mu, v) - mu) / sd)
    cols = [YFE, z]
    if m.any(): cols.append(m.astype(float))
    X = np.column_stack(cols)
    w, se, ll = logit_fit(X, y)
    s = f"{k:26s} coef/sd={w[15]:+.3f} se={se[15]:.3f} z={w[15]/se[15]:+.2f}"
    if m.any(): s += f"   missing-flag coef={w[16]:+.3f} se={se[16]:.3f} z={w[16]/se[16]:+.2f} (n_miss={int(m.sum())})"
    print(s)
print()
print("== sector dummies (vs overall), year FE ==")
for s in range(8):
    v = (D["sector"] == s).astype(float)
    X = np.column_stack([YFE, v]); w, se, ll = logit_fit(X, y)
    print(f"sector {s}: n={int(v.sum()):3d} loss rate={y[v==1].mean():.3f} coef={w[-1]:+.3f} se={se[-1]:.3f} z={w[-1]/se[-1]:+.2f}")
