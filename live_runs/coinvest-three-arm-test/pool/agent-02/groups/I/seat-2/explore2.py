"""Logistic checks of the notes on years 0-14. Data facts (coefficients, standard errors), no candidate scores."""
import numpy as np

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
known = ~np.isnan(d["loss"])
y = d["loss"][known]
N = int(known.sum())


def col(name):
    return d[name][known].astype(float)


def logit_fit(X, y, ridge=None, iters=60):
    """IRLS logistic regression. ridge: vector of penalties (precision) per column, intercept first."""
    n, p = X.shape
    b = np.zeros(p)
    R = np.zeros(p) if ridge is None else np.asarray(ridge, float)
    for _ in range(iters):
        eta = X @ b
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + np.diag(R)
        g = X.T @ (y - mu) - R * b
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    eta = X @ b
    mu = 1 / (1 + np.exp(-eta))
    W = mu * (1 - mu)
    H = X.T @ (X * W[:, None]) + np.diag(R)
    cov = np.linalg.inv(H)
    ll = float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))
    return b, np.sqrt(np.diag(cov)), ll, mu


def cluster_se(X, y, b, groups):
    """Sandwich standard errors clustered on groups."""
    mu = 1 / (1 + np.exp(-(X @ b)))
    W = mu * (1 - mu)
    H = X.T @ (X * W[:, None])
    Hi = np.linalg.inv(H)
    S = np.zeros_like(H)
    for g in np.unique(groups):
        m = groups == g
        s = X[m].T @ (y[m] - mu[m])
        S += np.outer(s, s)
    G = len(np.unique(groups))
    V = Hi @ S @ Hi * G / (G - 1)
    return np.sqrt(np.diag(V))


def show(names, X, label, cl=None):
    b, se, ll, mu = logit_fit(X, y)
    cse = cluster_se(X, y, b, cl) if cl is not None else None
    print(f"-- {label}: n={len(y)} loglik={ll:.2f}")
    for i, nm in enumerate(names):
        extra = f" clSE={cse[i]:.3f} clz={b[i]/cse[i]:+.2f}" if cse is not None else ""
        print(f"   {nm:28s} b={b[i]:+.3f} se={se[i]:.3f} z={b[i]/se[i]:+.2f} OR={np.exp(b[i]):.3f}{extra}")
    return b, se, ll


year = col("year")
ones = np.ones(N)
_, _, ll0 = show(["const"], ones[:, None], "null model")

# ---------- features as the notes define them ----------
rd = col("response_days")
rd_miss = np.isnan(rd).astype(float)
rd_log = np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
syn = np.log2(col("syndicate_breadth") / 2.0)
q = col("sponsor_prior_quartile")
q_miss = np.isnan(q).astype(float)
q_lin = np.where(np.isnan(q), 0.0, (np.where(np.isnan(q), 1.0, q) - 1.0) / 3.0)  # 0 top .. 1 bottom
q4 = (q == 4).astype(float)
q1 = (q == 1).astype(float)
lev = col("leverage") - 5.0
sec = col("sector")
cyc = np.isin(sec, [1, 4, 6]).astype(float)
rel = np.log(col("entry_multiple") / col("sector_median_multiple")) / np.log(1.25)
mr = col("management_rollover")
mr_miss = np.isnan(mr).astype(float)
mr10 = np.where(np.isnan(mr), 0.0, (np.where(np.isnan(mr), 35.0, mr) - 35.0) / 10.0)
dtd = -np.log2(col("days_to_decide") / 15.0)  # per halving
dtf = col("deal_to_fund_ratio")
dtf_h = np.clip(dtf - 0.10, 0, 0.10) / 0.05
gp = np.log2(col("gp_commitment") / 2.0)

print()
print("== each note alone (univariate, with const) ==")
show(["const", "N01 log2(resp/6)", "N09 resp missing"], np.c_[ones, rd_log, rd_miss], "N01+N09 (claims: ln1.5=+0.405, ln0.65=-0.431)", year)
show(["const", "N02 log2(synd/2)"], np.c_[ones, syn], "N02 (claim ln2.5=+0.916)", year)
show(["const", "N03 quartile linear 0..1", "N04 quartile missing"], np.c_[ones, q_lin, q_miss], "N03 linear + N04 (claims ln2.2=+0.788; missing vs established -0.357)", year)
show(["const", "q2", "q3", "q4", "missing"], np.c_[ones, (q == 2), (q == 3), (q == 4), q_miss].astype(float), "quartile dummies vs q1", year)
show(["const", "q4 only", "missing"], np.c_[ones, q4, q_miss], "bottom step (field note)", year)
show(["const", "q1 only", "missing"], np.c_[ones, q1, q_miss], "top step", year)
show(["const", "N05 leverage-5"], np.c_[ones, lev], "N05 pooled (claim ln1.5=+0.405)", year)
show(["const", "cyc", "lev in cyc(1,4,6)", "lev in rest"], np.c_[ones, cyc, lev * cyc, lev * (1 - cyc)], "N05 by sector group", year)
show(["const", "N07 log(em/smm)/log1.25"], np.c_[ones, rel], "N07 (claim ln1.4=+0.336)", year)
show(["const", "log em", "log smm"], np.c_[ones, np.log(col("entry_multiple") / 11.0), np.log(col("sector_median_multiple") / 11.0)], "N07 levels", year)
show(["const", "N08 rollover/10", "rollover missing"], np.c_[ones, mr10, mr_miss], "N08 (claim ln0.8=-0.223)", year)
show(["const", "N10 halvings of days"], np.c_[ones, dtd], "N10 (claim ln1.4=+0.336)", year)
show(["const", "N11 hinge 10-20% per 5pt"], np.c_[ones, dtf_h], "N11 (claim ln1.6=+0.470)", year)
show(["const", "dtf linear per 5pt"], np.c_[ones, (dtf - 0.07) / 0.05], "N11 linear", year)
show(["const", "N12 log2(gp/2)"], np.c_[ones, gp], "N12 (claim ln0.45=-0.799)", year)

print()
print("== all usable notes jointly ==")
names = ["const", "N01 log2(resp/6)", "N09 resp missing", "N02 log2(synd/2)", "N03 quartile lin", "N04 q missing", "N05 lev-5", "N07 relprice", "N08 rollover/10", "N08 roll missing", "N10 halvings", "N11 hinge", "N12 log2(gp/2)"]
X = np.c_[ones, rd_log, rd_miss, syn, q_lin, q_miss, lev, rel, mr10, mr_miss, dtd, dtf_h, gp]
bj, sej, llj = show(names, X, "joint notes", year)
print("   LR vs null:", round(2 * (llj - ll0), 2), "df", X.shape[1] - 1)

print()
print("== joint, field-note variants ==")
names2 = ["const", "N01 log2(resp/6)", "N09 resp missing", "N02 log2(synd/2)", "q1 top", "q4 bottom", "q missing", "cyc", "lev in cyc", "lev in rest", "N07 relprice", "N10 halvings", "N11 hinge", "N12 log2(gp/2)"]
X2 = np.c_[ones, rd_log, rd_miss, syn, q1, q4, q_miss, cyc, lev * cyc, lev * (1 - cyc), rel, dtd, dtf_h, gp]
show(names2, X2, "joint variant", year)

print()
print("== correlations among the notes' signals (known rows) ==")
F = np.c_[rd_log, rd_miss, syn, q_lin, q_miss, lev, rel, mr10, dtd, dtf_h, gp]
fn = ["resp", "respMiss", "synd", "qLin", "qMiss", "lev", "rel", "roll", "halv", "dtfH", "gp"]
C = np.corrcoef(F.T)
print("          " + " ".join(f"{s:>8s}" for s in fn))
for i, s in enumerate(fn):
    print(f"{s:>9s} " + " ".join(f"{C[i,j]:8.2f}" for j in range(len(fn))))

print()
print("== deal_to_fund_ratio bands ==")
for lo, hi in [(0, 0.05), (0.05, 0.10), (0.10, 0.125), (0.125, 0.15), (0.15, 0.20), (0.20, 0.41)]:
    m = (dtf >= lo) & (dtf < hi)
    print(f"   [{lo:.3f},{hi:.3f}) n={int(m.sum())} loss={y[m].mean() if m.any() else float('nan'):.3f}")
print("== leverage bands by sector group ==")
L = col("leverage")
for nm, mm in [("cyclical 1,4,6", cyc == 1), ("rest", cyc == 0)]:
    out = []
    for lo, hi in [(0, 4.2), (4.2, 5.0), (5.0, 5.8), (5.8, 10)]:
        m = mm & (L >= lo) & (L < hi)
        out.append(f"[{lo},{hi}) n={int(m.sum())} {y[m].mean():.3f}")
    print("   " + nm + ": " + " | ".join(out))
print("== leverage slope by sector ==")
for s in range(8):
    m = sec == s
    b, se, ll, _ = logit_fit(np.c_[ones[m], lev[m]], y[m])
    print(f"   sector {s}: n={int(m.sum())} loss={y[m].mean():.3f} lev slope={b[1]:+.3f} se={se[1]:.3f}")
