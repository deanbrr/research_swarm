"""Offline: is log(multiple) a location-shift version of the loss model? (estimates/tests only)"""
import numpy as np
from scipy import stats
from lib import load, claim_cues, other_cues, CLAIMS, CLAIM_NAMES, fit_logit, cluster_cov, sigmoid

d = load()
known = ~np.isnan(d["loss"])
y = d["loss"][known]
m = d["multiple"][known]
lm = np.log(m)
yr = d["year"][known]
n = len(y)
F = {k: v[known] for k, v in claim_cues(d).items()}
print("log multiple: mean %.3f median %.3f sd %.3f skew %.3f exkurt %.3f min %.3f max %.3f" % (
    lm.mean(), np.median(lm), lm.std(), stats.skew(lm), stats.kurtosis(lm), lm.min(), lm.max()))
print("quantiles of log multiple:", np.round(np.percentile(lm, [1, 5, 10, 25, 50, 75, 90, 95, 99]), 3))
print("check loss == (multiple<1):", int(np.sum((m < 1) != (y == 1))), "mismatches; multiple==1 count", int(np.sum(m == 1.0)))
h, e = np.histogram(lm, bins=np.arange(-2.25, 3.26, 0.25))
for c, lo in zip(h, e[:-1]):
    print(f"  [{lo:+.2f},{lo + 0.25:+.2f}) {c:3d} " + "#" * c)

X = np.column_stack([np.ones(n)] + [F[k] for k in CLAIM_NAMES])
# logistic
b, H = fit_logit(X, y)
V, Hi = cluster_cov(X, y, b, H, yr)
# OLS on log multiple
g, *_ = np.linalg.lstsq(X, lm, rcond=None)
res = lm - X @ g
XtXi = np.linalg.inv(X.T @ X)
s2 = res @ res / (n - X.shape[1])
# cluster-robust for OLS
B = np.zeros((X.shape[1],) * 2)
for t in np.unique(yr):
    sc = (X[yr == t] * res[yr == t][:, None]).sum(0)
    B += np.outer(sc, sc)
Vo = XtXi @ B @ XtXi * (15 / 14)
print("\nresidual sd of OLS on log multiple: %.3f; R2 %.3f" % (np.sqrt(s2), 1 - res.var() / lm.var()))
print("residual skew %.3f exkurt %.3f" % (stats.skew(res), stats.kurtosis(res)))
print("\ncue: logistic coef (z_cl, z_model) | OLS coef on log multiple (z_cl, z_model) | implied logit coef = -gamma * k")
ratio = []
for j, k in enumerate(CLAIM_NAMES, start=1):
    zl = b[j] / np.sqrt(V[j, j]); zlm = b[j] / np.sqrt(Hi[j, j])
    zo = g[j] / np.sqrt(Vo[j, j]); zom = g[j] / np.sqrt(s2 * XtXi[j, j])
    print(f"  {k:6s} logit {b[j]:+.3f} (z_cl {zl:+.2f}, z_m {zlm:+.2f}) | ols {g[j]:+.3f} (z_cl {zo:+.2f}, z_m {zom:+.2f}) | ratio logit/ols {b[j] / g[j]:+.2f}")

# is the effect a pure location shift? compare the cue effect on loss with effect on upside: P(multiple>2)
print("\nlocation-shift check: logistic for other thresholds of the multiple (coef, z_model)")
for thr in (0.6, 1.0, 1.5, 2.5):
    yt = (m < thr).astype(float)
    bt, Ht = fit_logit(X, yt)
    Hit = np.linalg.inv(Ht)
    print(f"  P(multiple<{thr}) rate {yt.mean():.3f}: " + " ".join(f"{k}:{bt[j]:+.2f}({bt[j] / np.sqrt(Hit[j, j]):+.1f})" for j, k in enumerate(CLAIM_NAMES, start=1)))

# robust: residual distribution shape, by loss status
print("\nresidual quantiles (OLS):", np.round(np.percentile(res, [1, 5, 25, 50, 75, 95, 99]), 3))
# year effects in log multiple
print("\nyear means of OLS residual (n, mean, sd):")
ym = []
for t in np.unique(yr):
    r = res[yr == t]
    ym.append(r.mean())
    print(f"  year {t:2d} n={len(r)} mean {r.mean():+.3f} sd {r.std():.3f}")
ym = np.array(ym)
print("sd of year means %.3f (expected from noise alone %.3f)" % (ym.std(ddof=1), np.sqrt(s2 / 38)))
print("lag-1 autocorr of year means %.3f" % np.corrcoef(ym[:-1], ym[1:])[0, 1])

# add_ons: relation to loss and to cues
ao = d["add_ons"][known]
print("\nadd_ons distribution:", {int(k): int(v) for k, v in zip(*np.unique(ao, return_counts=True))})
for k in np.unique(ao):
    mm = ao == k
    print(f"  add_ons={int(k)} n={mm.sum()} loss rate {y[mm].mean():.3f} mean log multiple {lm[mm].mean():+.3f}")
Xa = np.column_stack([X, ao])
ba, Ha = fit_logit(Xa, y)
print("  logistic with add_ons: add_ons coef %.3f (claim N06 %.3f); other coefs: " % (ba[-1], np.log(0.55)) + " ".join(f"{k}:{ba[j]:+.2f}" for j, k in enumerate(CLAIM_NAMES, start=1)))
ga, *_ = np.linalg.lstsq(X, ao, rcond=None)
ra = ao - X @ ga
print("  OLS add_ons on cues: R2 %.3f; coefs " % (1 - ra.var() / ao.var()) + " ".join(f"{k}:{ga[j]:+.2f}" for j, k in enumerate(CLAIM_NAMES, start=1)))
