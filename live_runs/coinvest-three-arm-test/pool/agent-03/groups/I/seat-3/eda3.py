import numpy as np
from scipy import optimize, special
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
N = len(D["loss"])
known = ~np.isnan(D["loss"])

def logit_fit(X, y, l2=0.0):
    n, p = X.shape
    pen = np.ones(p); pen[0] = 0
    def f(b):
        z = X @ b
        return -np.sum(y * z - np.logaddexp(0, z)) + 0.5 * l2 * np.sum(pen * b * b)
    def g(b):
        z = X @ b
        return -(X.T @ (y - special.expit(z))) + l2 * pen * b
    r = optimize.minimize(f, np.zeros(p), jac=g, method="BFGS")
    b = r.x
    p_ = special.expit(X @ b)
    H = (X * (p_ * (1 - p_))[:, None]).T @ X + l2 * np.diag(pen)
    return b, np.sqrt(np.diag(np.linalg.inv(H))), -f(b)

rd = D["response_days"]; q = D["sponsor_prior_quartile"]; r = D["deal_to_fund_ratio"]
F = {
 "lresp": np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6, rd) / 6)),
 "respmiss": np.isnan(rd).astype(float),
 "lsynd": np.log2(D["syndicate_breadth"] / 2),
 "qstep": np.where(np.isnan(q), 0.0, q - 1),
 "qmiss": np.isnan(q).astype(float),
 "lev": D["leverage"] - 5,
 "prem": np.log(D["entry_multiple"] / D["sector_median_multiple"]),
 "ldays": np.log2(D["days_to_decide"] / 15),
 "dfr": np.clip((r - 0.10) / 0.05, 0, 2),
 "lgp": np.log2(D["gp_commitment"] / 2),
}
names = list(F)
M = np.column_stack([F[k] for k in names])
print("correlations among note features (all 773 deals):")
C = np.corrcoef(M.T)
print("          " + " ".join(f"{k:>8s}" for k in names))
for i, k in enumerate(names):
    print(f"{k:10s}" + " ".join(f"{C[i,j]:8.2f}" for j in range(len(names))))
# other correlates
others = {"sector3": (D["sector"] == 3).astype(float), "fee1": (D["fee_terms"] == 1).astype(float), "auction": D["auction_rounds"], "advisor": D["advisor_tier"],
          "ldataroom": np.log(D["data_room_size"]), "deck": D["deck_pages"], "site": D["site_visits"], "board": D["board_seats"], "lemp": np.log(D["employees"]), "year": D["year"], "rawdfr": r, "lentry": np.log(D["entry_multiple"]), "lsecmed": np.log(D["sector_median_multiple"])}
print("correlation of other fields with note features:")
for k, v in others.items():
    print(f"{k:10s}" + " ".join(f"{np.corrcoef(v, M[:, j])[0,1]:8.2f}" for j in range(len(names))))

y = D["loss"][known]
Xk = np.column_stack([np.ones(known.sum())] + [F[k][known] for k in names])
b, se, ll = logit_fit(Xk, y)
print("joint (10 feats):", dict(zip(["int"] + names, np.round(b, 3))))
# leverage x sector group (N05 sample sectors 1,4,6)
cyc = np.isin(D["sector"], [1, 4, 6]).astype(float)[known]
X2 = np.column_stack([Xk, cyc, cyc * F["lev"][known]])
b2, se2, ll2 = logit_fit(X2, y)
print("leverage x cyclical(1,4,6): lev main %.3f (%.3f), cyc %.3f (%.3f), lev*cyc %.3f (%.3f), dLL %.2f" % (b2[6], se2[6], b2[-2], se2[-2], b2[-1], se2[-1], ll2 - ll))
print("leverage slope by sector (joint model with per-sector slope):")
for s in range(8):
    ind = (D["sector"] == s).astype(float)[known]
    X3 = np.column_stack([Xk, ind, ind * F["lev"][known]])
    b3, se3, ll3 = logit_fit(X3, y)
    print(f"  sector {s}: n={int(ind.sum()):3d} loss={y[ind==1].mean():.2f} main-lev {b3[6]:.3f} ind {b3[-2]:.3f} ({se3[-2]:.3f}) extra slope {b3[-1]:.3f} ({se3[-1]:.3f}) dLL {ll3-ll:.2f}")
# nonlinearity checks: quadratic terms
print("quadratic term added one at a time:")
for k in ["lresp", "lsynd", "lev", "prem", "ldays", "lgp"]:
    v = F[k][known]
    X4 = np.column_stack([Xk, v * v])
    b4, se4, ll4 = logit_fit(X4, y)
    print(f"  {k}^2: {b4[-1]:.3f} ({se4[-1]:.3f}) dLL {ll4-ll:.2f}")
# raw dfr forms
for nm, v in [("dfr linear*10", (r - 0.07) * 10), ("dfr>0.10", (r > 0.10).astype(float)), ("dfr>0.15", (r > 0.15).astype(float)), ("log dfr", np.log(r / 0.06))]:
    X5 = np.column_stack([np.delete(Xk, 9, axis=1), v[known]])
    b5, se5, ll5 = logit_fit(X5, y)
    print(f"  replace dfr by {nm}: {b5[-1]:.3f} ({se5[-1]:.3f})  n>thr={(v[known]>0).sum() if 'dfr>' in nm else ''}")
print("deals with r>0.10:", (r[known] > 0.10).sum(), "r>0.15:", (r[known] > 0.15).sum(), "r>0.20:", (r[known] > 0.2).sum(), "loss rates:", y[r[known] > 0.10].mean(), y[r[known] > 0.15].mean(), y[r[known] <= 0.10].mean())
# stability across halves
yr = D["year"][known]
for lo, hi in [(0, 7), (8, 14), (0, 4), (5, 9), (10, 14)]:
    m = (yr >= lo) & (yr <= hi)
    bh, seh, _ = logit_fit(Xk[m], y[m])
    print(f"years {lo}-{hi} n={m.sum()}: " + " ".join(f"{nm}={bi:.2f}({si:.2f})" for nm, bi, si in zip(["int"] + names, bh, seh)))
# sponsor: within vs between for lgp and lsynd
sp = D["sponsor"]
spm_gp = np.zeros(N); spm_sy = np.zeros(N); spn = np.zeros(N)
for s in np.unique(sp):
    m = sp == s
    spm_gp[m] = F["lgp"][m].mean(); spm_sy[m] = F["lsynd"][m].mean(); spn[m] = m.sum()
X6 = np.column_stack([Xk, spm_gp[known], spm_sy[known], np.log(spn[known])])
b6, se6, ll6 = logit_fit(X6, y)
print("add sponsor-mean lgp, sponsor-mean lsynd, log sponsor deal count:")
print("  lgp within %.3f (%.3f) | sponsor-mean lgp %.3f (%.3f) | lsynd within %.3f (%.3f) | sponsor-mean lsynd %.3f (%.3f) | log n_sponsor %.3f (%.3f) dLL %.2f" % (b6[10], se6[10], b6[11], se6[11], b6[3], se6[3], b6[12], se6[12], b6[13], se6[13], ll6 - ll))
# sponsor residual effect: time-respecting prior residual sum
p_hat = special.expit(Xk @ b)
res = y - p_hat
idx = np.where(known)[0]
per = D["period"]
prior_res = np.zeros(len(idx)); prior_n = np.zeros(len(idx)); prior_loss = np.zeros(len(idx))
for j, i in enumerate(idx):
    m = (sp[idx] == sp[i]) & (per[idx] + 20 <= per[i])
    prior_n[j] = m.sum(); prior_res[j] = res[m].sum(); prior_loss[j] = y[m].sum()
shr = prior_res / (prior_n + 4.0)
X7 = np.column_stack([Xk, shr])
b7, se7, ll7 = logit_fit(X7, y)
print("sponsor prior shrunk residual (known-at-time, k=4): coef %.3f (%.3f) dLL %.2f ; share with prior_n>0: %.2f" % (b7[-1], se7[-1], ll7 - ll, (prior_n > 0).mean()))
# sponsor leave-one-out (not time respecting) residual
loo = np.zeros(len(idx))
for j, i in enumerate(idx):
    m = (sp[idx] == sp[i]); m[j] = False
    loo[j] = res[m].sum() / (m.sum() + 4.0)
X8 = np.column_stack([Xk, loo])
b8, se8, ll8 = logit_fit(X8, y)
print("sponsor leave-one-out shrunk residual: coef %.3f (%.3f) dLL %.2f" % (b8[-1], se8[-1], ll8 - ll))
# year random effect residual check
print("year: n, obs loss, model-expected loss, z")
for yv in range(15):
    m = yr == yv
    e = p_hat[m].sum(); v = (p_hat[m] * (1 - p_hat[m])).sum()
    print(f"  {yv:2d} {m.sum():3d} {y[m].mean():.3f} {p_hat[m].mean():.3f} z={(y[m].sum()-e)/np.sqrt(v):5.2f}")
