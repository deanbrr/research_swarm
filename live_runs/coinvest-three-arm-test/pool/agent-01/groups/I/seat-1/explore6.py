"""Offline inference: stability of the local coefficients across eras and across years (random slopes?)."""
import numpy as np
from lib import load, claim_cues, CLAIMS, CLAIM_NAMES, fit_logit, cluster_cov, sigmoid

d = load()
known = ~np.isnan(d["loss"])
y = d["loss"][known]
yr = d["year"][known]
n = len(y)
F = {k: v[known] for k, v in claim_cues(d).items()}
X = np.column_stack([np.ones(n)] + [F[k] for k in CLAIM_NAMES])
ridge = np.r_[0.0, np.full(len(CLAIM_NAMES), 0.25)]   # N(0, 2^2) ridge for stability

print("coefficients by era (ridge N(0,2^2)), model se in brackets")
for lo, hi in ((0, 4), (5, 9), (10, 14), (0, 14)):
    m = (yr >= lo) & (yr <= hi)
    b, H = fit_logit(X[m], y[m], prec=ridge)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    print(f"  years {lo:2d}-{hi:2d} n={m.sum():3d} rate={y[m].mean():.3f}: " + " ".join(f"{k}:{b[j]:+.2f}({se[j]:.2f})" for j, k in enumerate(CLAIM_NAMES, start=1)))

print("\nheterogeneity of each coefficient across the 15 years: score-type test")
# For each cue j: per-year score contribution s_tj = sum_i x_ij (y_i - mu_i) at the pooled fit;
# under homogeneity var(s_tj) ~ sum_i x_ij^2 mu(1-mu) (approx, ignoring estimation). Q_j = sum_t s_tj^2 / v_tj.
b, H = fit_logit(X, y)
mu = sigmoid(X @ b)
years = np.unique(yr)
for j, k in enumerate(CLAIM_NAMES, start=1):
    # residualise cue j on the other columns with weights mu(1-mu) so the score is orthogonal to nuisance
    W = mu * (1 - mu)
    others = np.delete(X, j, axis=1)
    coef = np.linalg.solve((others * W[:, None]).T @ others, (others * W[:, None]).T @ X[:, j])
    xr = X[:, j] - others @ coef
    Q = 0.0
    zs = []
    for t in years:
        mm = yr == t
        s = np.sum(xr[mm] * (y[mm] - mu[mm]))
        v = np.sum(xr[mm] ** 2 * W[mm])
        Q += s * s / v
        zs.append(s / np.sqrt(v))
    print(f"  {k:6s} Q={Q:5.1f} on ~{len(years) - 1} df; yearly z: " + " ".join(f"{z:+.1f}" for z in zs))

print("\nprior-only linear predictor (shrunk claim centres as carried by e1) as a single covariate:")
centres = dict(resp=.334, noreq=-.342, synd=.55, quart=.232, first=-.203, lev=.343, price=.304, roll=-.185, days=-.105, dfr=.376, gp=-.507)
lp = sum(centres[k] * F[k] for k in CLAIM_NAMES)
print("  sd of prior linear predictor %.3f" % lp.std())
Z = np.column_stack([np.ones(n), lp])
bz, Hz = fit_logit(Z, y)
Vz, Hiz = cluster_cov(Z, y, bz, Hz, yr)
print(f"  calibration slope on all 570: {bz[1]:.3f} (se model {np.sqrt(Hiz[1, 1]):.3f}, year-clustered {np.sqrt(Vz[1, 1]):.3f})")
for lo, hi in ((0, 4), (5, 9), (10, 14)):
    m = (yr >= lo) & (yr <= hi)
    bb, HH = fit_logit(Z[m], y[m])
    print(f"  years {lo}-{hi}: slope {bb[1]:.3f} (se {np.sqrt(np.linalg.inv(HH)[1, 1]):.3f})")
print("  slope by year: " + " ".join(f"{t}:{fit_logit(Z[yr == t], y[yr == t], prec=np.array([0, 1e-6]))[0][1]:+.2f}" for t in years))

print("\nsame, leaving one claim out of the prior linear predictor at a time (slope of the rest, and coefficient of the left-out cue as free)")
for k in CLAIM_NAMES:
    lpk = lp - centres[k] * F[k]
    Zk = np.column_stack([np.ones(n), lpk, F[k]])
    bk, Hk = fit_logit(Zk, y)
    Vk, Hik = cluster_cov(Zk, y, bk, Hk, yr)
    print(f"  {k:6s}: slope of rest {bk[1]:.3f}; free coef {bk[2]:+.3f} (se_cl {np.sqrt(Vk[2, 2]):.3f}, se_m {np.sqrt(Hik[2, 2]):.3f}) vs centre {centres[k]:+.3f}")
