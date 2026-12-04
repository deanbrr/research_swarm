"""Offline: with leverage split by N05's sectors, do sector main effects remain? (likelihood-ratio test, 570 resolved)"""
import numpy as np
from lib import load, claim_cues, CLAIM_NAMES, fit_logit, sigmoid, cluster_cov
d = load()
known = ~np.isnan(d["loss"])
y = d["loss"][known]; yr = d["year"][known]; sec = d["sector"][known]
n = len(y)
F = {k: v[known] for k, v in claim_cues(d).items()}
in3 = np.isin(sec, [1, 4, 6])
cols = [F[k] for k in CLAIM_NAMES if k != "lev"] + [np.where(in3, F["lev"], 0.0), np.where(in3, 0.0, F["lev"])]
names = [k for k in CLAIM_NAMES if k != "lev"] + ["lev_in", "lev_out"]
X0 = np.column_stack([np.ones(n)] + cols)
def ll(X):
    b, H = fit_logit(X, y)
    mu = sigmoid(X @ b)
    return float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))), b, H
l0, b0, H0 = ll(X0)
V0, Hi0 = cluster_cov(X0, y, b0, H0, yr)
print("claims with leverage split: loglik %.2f" % l0)
print("  " + " ".join(f"{k}:{b0[j]:+.3f}({np.sqrt(V0[j, j]):.3f})" for j, k in enumerate(names, start=1)))
S = np.column_stack([(sec == s).astype(float) for s in range(1, 8)])
l1, b1, H1 = ll(np.column_stack([X0, S]))
print("  + 7 sector dummies: loglik %.2f, LR = %.2f on 7 df (5%% point 14.07, 1%% point 18.48)" % (l1, 2 * (l1 - l0)))
se1 = np.sqrt(np.diag(np.linalg.inv(H1)))
print("  sector coefs vs software: " + " ".join(f"s{s}:{b1[X0.shape[1] + s - 1]:+.2f}({se1[X0.shape[1] + s - 1]:.2f})" for s in range(1, 8)))
l2, b2, H2 = ll(np.column_stack([X0, in3.astype(float)]))
print("  + indicator of N05 sectors only: LR = %.2f on 1 df" % (2 * (l2 - l0)))
# sector 3 (business services) alone and sector 0 (software) alone
for s in (0, 3):
    l3, b3, H3 = ll(np.column_stack([X0, (sec == s).astype(float)]))
    V3, _ = cluster_cov(np.column_stack([X0, (sec == s).astype(float)]), y, b3, H3, yr)
    print(f"  + sector {s} indicator alone: coef {b3[-1]:+.3f} (se_cl {np.sqrt(V3[-1, -1]):.3f}) LR = {2 * (l3 - l0):.2f} on 1 df (picked after looking: 8 sectors)")
# stability of sector 3 and sector 0 loss rates by era
for s in (0, 3):
    print(f"  sector {s} loss rate by era: " + " ".join(f"y{lo}-{hi}: {y[(sec == s) & (yr >= lo) & (yr <= hi)].mean():.2f} (n={((sec == s) & (yr >= lo) & (yr <= hi)).sum()})" for lo, hi in ((0, 4), (5, 9), (10, 14))))
