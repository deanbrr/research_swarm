import numpy as np
from scipy.optimize import minimize
np.set_printoptions(linewidth=200, precision=4, suppress=True)
d = np.load("<problem>/data/public/train.npz")
known = ~np.isnan(d["loss"])
A = {k: d[k].astype(float) for k in d.files}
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
    return w, np.sqrt(np.diag(np.linalg.inv(H))), -nll(w)

print("== 1. within- vs between-sponsor variance share of cues (all 773 deals) ==")
sp = A["sponsor"].astype(int)
for k, f in [("gp_commitment", np.log2), ("syndicate_breadth", np.log2), ("days_to_decide", np.log2), ("leverage", lambda v: v),
             ("deal_to_fund_ratio", lambda v: v), ("fee_terms", lambda v: v), ("sponsor_prior_quartile", lambda v: v)]:
    v = f(A[k]); ok = ~np.isnan(v)
    tot = np.var(v[ok]); w = 0.0
    for s in np.unique(sp[ok]):
        m = ok & (sp == s)
        w += np.sum((v[m] - v[m].mean()) ** 2)
    print(f"{k:24s} within-sponsor share of variance = {w/ok.sum()/tot:.3f}")
print()
print("== 2. does sponsor_prior_quartile change within sponsor over time? ==")
chg = 0; tot = 0
for s in np.unique(sp):
    m = sp == s
    q = A["sponsor_prior_quartile"][m]
    u = np.unique(q[~np.isnan(q)])
    tot += 1; chg += (len(u) > 1) or (np.isnan(q).any() and (~np.isnan(q)).any())
print("sponsors", tot, "with a changing quartile/missing status", chg)
print()
print("== 3. stability: joint model on years 0-7 vs 8-14 (year FE) ==")
def cols(Dd):
    rd = Dd["response_days"]; miss = np.isnan(rd)
    q = Dd["sponsor_prior_quartile"]; qm = np.isnan(q)
    cyc = np.isin(Dd["sector"].astype(int), [1, 4, 6]).astype(float)
    c = {
     "N01 log2(resp/6)": np.where(miss, 0.0, np.log2(np.where(miss, 6.0, rd) / 6.0)),
     "N09 resp missing": miss.astype(float),
     "N03 quartile step": np.where(qm, 0.0, np.where(qm, 2.5, q) - 2.5),
     "N04 quartile missing": qm.astype(float),
     "N05 lev (sect 1,4,6)": (Dd["leverage"] - 5.0) * cyc,
     "N05x lev (other sect)": (Dd["leverage"] - 5.0) * (1 - cyc),
     "N07 log prem/log1.25": np.log(Dd["entry_multiple"] / Dd["sector_median_multiple"]) / np.log(1.25),
     "N02 log2(synd/2)": np.log2(Dd["syndicate_breadth"] / 2.0),
     "N12 log2(gp/2)": np.log2(Dd["gp_commitment"] / 2.0),
     "N10 -log2(days/15)": -np.log2(Dd["days_to_decide"] / 15.0),
     "N11 dtf hinge": np.clip((Dd["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2),
    }
    return c
C = cols(D); names = list(C.keys())
for lab, m in [("years 0-7", yr <= 7), ("years 8-14", yr >= 8), ("all", yr >= 0)]:
    X = np.column_stack([YFE[m][:, np.unique(yr[m])]] + [C[k][m] for k in names])
    w, se, ll = logit_fit(X, y[m])
    k0 = len(np.unique(yr[m]))
    print(lab, "n=", int(m.sum()))
    for i, k in enumerate(names):
        print(f"   {k:24s} coef={w[k0+i]:+.3f} se={se[k0+i]:.3f} z={w[k0+i]/se[k0+i]:+.2f}")
print()
print("== 4. premium vs level: log(entry) and log(sector median) jointly, year FE ==")
X = np.column_stack([YFE, np.log(D["entry_multiple"]) / np.log(1.25), np.log(D["sector_median_multiple"]) / np.log(1.25)])
w, se, ll = logit_fit(X, y)
print(f"log entry / log1.25   coef={w[15]:+.3f} se={se[15]:.3f}   log sector median / log1.25 coef={w[16]:+.3f} se={se[16]:.3f}")
print()
print("== 5. deal_to_fund_ratio bins: n, loss rate ==")
dtf = D["deal_to_fund_ratio"]
for lo, hi in [(0, .03), (.03, .05), (.05, .075), (.075, .10), (.10, .125), (.125, .15), (.15, .20), (.20, .41)]:
    m = (dtf >= lo) & (dtf < hi)
    print(f"  [{lo:.3f},{hi:.3f}) n={int(m.sum()):3d} loss rate={y[m].mean() if m.any() else float('nan'):.3f}")
print()
print("== 6. correlations among note cues (all deals) ==")
CA = cols(A); M = np.column_stack([CA[k] for k in names])
cc = np.corrcoef(M.T)
print(" " * 24 + " ".join(f"{i:6d}" for i in range(len(names))))
for i, k in enumerate(names):
    print(f"{i:2d} {k:21s}" + " ".join(f"{cc[i, j]:+6.2f}" for j in range(len(names))))
print()
print("== 7. sponsor effect beyond cues: sponsor's earlier resolved record vs later losses ==")
# for each resolved deal, the sponsor's loss count in deals resolved before this deal's decision quarter
per = D["period"].astype(int); spk = D["sponsor"].astype(int)
prev_n = np.zeros(n); prev_l = np.zeros(n)
for i in range(n):
    m = (spk == spk[i]) & (per + 20 <= per[i])
    prev_n[i] = m.sum(); prev_l[i] = y[m].sum()
has = prev_n >= 3
base = 0.314
shr = (prev_l + 4 * base) / (prev_n + 4) - base
X = np.column_stack([YFE[has][:, np.unique(yr[has])], shr[has]])
w, se, ll = logit_fit(X, y[has])
print(f"deals whose sponsor has >=3 resolved earlier deals: n={int(has.sum())}; coef on shrunk past sponsor loss rate (prior weight 4) = {w[-1]:+.3f} se={se[-1]:.3f} z={w[-1]/se[-1]:+.2f}")
