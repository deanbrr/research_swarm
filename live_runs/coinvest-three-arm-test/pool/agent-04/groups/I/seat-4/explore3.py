"""Variance ratios for the shrinkage (REML through the mixed model equations), 570 resolved public deals.
Groups: un-noted cues (standardised), sector classes, region classes, deviations of noted cues from the note priors.
Also: rank-based normal scores, residual shape and pooled calibration of the normal link on that scale."""
import numpy as np
from scipy import stats
from explore1 import feats, d, known, PRIOR

f = feats(d)
y = d["loss"][known]
lm = np.log(d["multiple"][known])
n = int(known.sum())
sec = d["sector"][known]
seg = np.isin(sec, [1, 4, 6]).astype(float)


def col(k):
    return f[k][known]


NOTED = ["rd_log2", "rd_miss", "syn_log2", "q_c", "q_miss", "prem", "roll", "dtd_halv", "dfr_band", "gp_log2"]
UNNOTED = ["fee", "auct", "adv", "ldroom", "deck", "visits", "board", "growth", "growth_miss", "margin", "margin_miss",
           "conc", "conc_miss", "tenure", "tenure_miss", "lage", "lemp", "lsecmed", "dfr_low", "dfr_high", "roll_miss"]
Xn = np.column_stack([col(k) for k in NOTED] + [col("lev") * seg, col("lev") * (1 - seg)])
noted_names = NOTED + ["lev_seg", "lev_out"]
Xu = np.column_stack([col(k) for k in UNNOTED])
Xu = (Xu - Xu.mean(0)) / Xu.std(0)
Zsec = (sec[:, None] == np.arange(8)[None, :]).astype(float)
reg = d["region"][known]
Zreg = (reg[:, None] == np.arange(3)[None, :]).astype(float)
one = np.ones((n, 1))


def reml(yv, X, Zs, ratios):
    """-2 log REML (up to a constant) via the mixed model equations; ratios = var(effect)/var(e)."""
    p = X.shape[1]
    W = np.column_stack([X] + [Z for Z, r in zip(Zs, ratios) if r > 0])
    lam = np.concatenate([np.zeros(p)] + [np.full(Z.shape[1], 1.0 / r) for Z, r in zip(Zs, ratios) if r > 0])
    C = W.T @ W + np.diag(lam)
    rhs = W.T @ yv
    sol = np.linalg.solve(C, rhs)
    s2 = (yv @ yv - sol @ rhs) / (n - p)
    m2l = (n - p) * np.log(s2) + np.linalg.slogdet(C)[1] + sum(Z.shape[1] * np.log(r) for Z, r in zip(Zs, ratios) if r > 0)
    return m2l, s2, sol


print("A. liability scale. Fixed: intercept + 12 noted cues. Random groups one at a time (2*dLL against ratio 0):")
Xf = np.column_stack([one, Xn])
base, s2b, _ = reml(lm, Xf, [], [])
print(f"   fixed only: resid var {s2b:.4f}")
for nm, Z, grid in [("un-noted cues (21, per sd)", Xu, [0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.03]),
                    ("sector (8 classes)", Zsec, [0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]),
                    ("region (3 classes)", Zreg, [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02])]:
    out = []
    for r in grid:
        m2l, s2, _ = reml(lm, Xf, [Z], [r])
        out.append(f"{r}:{base - m2l:+.2f}")
    print(f"   {nm}: " + " ".join(out))

print("\nB. noted cues as deviations from the note priors (liability prior = -logit prior/1.81*s), s = 0.65")
s0 = 0.65
m = np.array([-PRIOR[k] / 1.81 * s0 for k in NOTED] + [-PRIOR["lev"] / 1.81 * s0, -PRIOR["lev"] / 1.81 * s0])
sdx = Xn.std(0)
Xf2 = np.column_stack([one, Zsec[:, 1:]])
bo = np.linalg.lstsq(np.column_stack([Xf2, Xn]), lm, rcond=None)[0][-len(m):]
for k, a, b_, sx in zip(noted_names, m, bo, sdx):
    print(f"   {k:9s} prior {a:+.3f}  OLS {b_:+.3f}  difference in sd units of x {(b_ - a) * sx:+.3f}")
credible = ["rd_log2", "rd_miss", "q_c", "prem", "dfr_band", "lev_seg"]
weak = [k for k in noted_names if k not in credible]
for grp_name, grp in [("credible (N01 N03 N07 N09 N11 N05-in-segment)", credible), ("weak (N02 N04 N08 N10 N12 N05-outside)", weak)]:
    idx = [noted_names.index(k) for k in grp]
    other = [i for i in range(len(noted_names)) if i not in idx]
    Zg = Xn[:, idx] / sdx[idx]          # deviation per sd of x
    off = Xn[:, idx] @ m[idx]           # prior part enters as an offset
    Xo = np.column_stack([Xf2, Xn[:, other]])
    b0, _, _ = reml(lm - off, Xo, [], [])
    out = []
    for r in [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.2]:
        m2l, s2, _ = reml(lm - off, Xo, [Zg], [r])
        out.append(f"{r}:{b0 - m2l:+.2f}")
    print(f"   deviation variance ratio, {grp_name}: " + " ".join(out))
# the same with prior means set to zero: how much signal do the noted cues carry
for grp_name, grp in [("credible", credible), ("weak", weak)]:
    idx = [noted_names.index(k) for k in grp]
    other = [i for i in range(len(noted_names)) if i not in idx]
    Zg = Xn[:, idx] / sdx[idx]
    Xo = np.column_stack([Xf2, Xn[:, other]])
    b0, _, _ = reml(lm, Xo, [], [])
    out = []
    for r in [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.2]:
        m2l, s2, _ = reml(lm, Xo, [Zg], [r])
        out.append(f"{r}:{b0 - m2l:+.2f}")
    print(f"   effect variance ratio around zero, {grp_name}: " + " ".join(out))

print("\nC. rank-based normal scores of log multiple (threshold at the loss quantile)")
rk = stats.rankdata(lm)
ns = stats.norm.ppf((rk - 0.5) / n)
thr = stats.norm.ppf((np.sum(lm < 0) + 0.0) / n)
X = np.column_stack([Xf2, Xn])
for nm, yy, t in [("raw log multiple", lm, 0.0), ("normal scores", ns, thr)]:
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    r = yy - X @ b
    s = np.sqrt(r @ r / (n - X.shape[1]))
    mu = X @ b
    p = stats.norm.cdf((t - mu) / s)
    order = np.argsort(p)
    cls = " ".join(f"{p[part].mean():.3f}/{y[part].mean():.3f}" for part in np.array_split(order, 6))
    A = np.column_stack([np.ones(n), p]); c = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"   {nm:17s}: R2 {1 - r.var() / yy.var():.4f} resid sd {s:.4f} skew {stats.skew(r):+.3f} exkurt {stats.kurtosis(r):+.3f} | mean P {p.mean():.4f} loss rate {y.mean():.4f} | calib intercept {c[0]:+.4f} slope {c[1]:.4f}")
    print(f"      classes fitted/observed: {cls}")
    tv = b[-len(noted_names):] / np.sqrt(np.diag(np.linalg.inv(X.T @ X))[-len(noted_names):] * s * s)
    print("      t-values of noted cues: " + " ".join(f"{k}:{v:+.2f}" for k, v in zip(noted_names, tv)))
# yes/no scale t-values for the same design (linear probability)
b = np.linalg.lstsq(X, y, rcond=None)[0]
r = y - X @ b
s = np.sqrt(r @ r / (n - X.shape[1]))
tv = b[-len(noted_names):] / np.sqrt(np.diag(np.linalg.inv(X.T @ X))[-len(noted_names):] * s * s)
print("   yes/no record, t-values of noted cues: " + " ".join(f"{k}:{v:+.2f}" for k, v in zip(noted_names, tv)))
