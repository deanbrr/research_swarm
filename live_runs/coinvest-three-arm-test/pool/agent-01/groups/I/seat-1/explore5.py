"""Offline: does the multiple carry cue information beyond the loss indicator? Is proportional odds tenable?"""
import numpy as np
from lib import load, claim_cues, CLAIM_NAMES, fit_logit, sigmoid

d = load()
known = ~np.isnan(d["loss"])
y = d["loss"][known]
m = d["multiple"][known]
lm = np.log(m)
yr = d["year"][known]
n = len(y)
F = {k: v[known] for k, v in claim_cues(d).items()}
X = np.column_stack([np.ones(n)] + [F[k] for k in CLAIM_NAMES])

print("(A) within the non-loss deals (multiple >= 1): OLS of log multiple on cues; and within loss deals")
for nm, sel in (("non-loss", y == 0), ("loss", y == 1)):
    Xs, ls = X[sel], lm[sel]
    g, *_ = np.linalg.lstsq(Xs, ls, rcond=None)
    r = ls - Xs @ g
    s2 = r @ r / (len(ls) - Xs.shape[1])
    se = np.sqrt(s2 * np.diag(np.linalg.inv(Xs.T @ Xs)))
    print(f"  {nm} n={sel.sum()}: " + " ".join(f"{k}:{g[j]:+.3f}({g[j] / se[j]:+.1f})" for j, k in enumerate(CLAIM_NAMES, start=1)))
    F_stat = ((ls.var() * len(ls) - r @ r) / (Xs.shape[1] - 1)) / s2
    print(f"     overall F({Xs.shape[1] - 1},{len(ls) - Xs.shape[1]}) = {F_stat:.2f}")

print("\n(B) threshold-specific logits minus the threshold-1.0 logit; year-cluster bootstrap se (400 draws)")
thr = [0.75, 1.0, 1.35, 1.8]
def coefs(idx):
    out = []
    for t in thr:
        yt = (m[idx] < t).astype(float)
        b, _ = fit_logit(X[idx], yt, prec=np.r_[0.0, np.full(X.shape[1] - 1, 1e-3)])
        out.append(b[1:])
    return np.array(out)
base = coefs(np.arange(n))
rng = np.random.default_rng(1)
years = np.unique(yr)
boots = []
for _ in range(400):
    pick = rng.choice(years, size=len(years), replace=True)
    idx = np.concatenate([np.where(yr == t)[0] for t in pick])
    boots.append(coefs(idx))
boots = np.array(boots)
print("  rates at thresholds:", [round(float((m < t).mean()), 3) for t in thr])
for i, t in enumerate(thr):
    if t == 1.0:
        print(f"  thr {t}: coef " + " ".join(f"{k}:{base[i, j]:+.2f}" for j, k in enumerate(CLAIM_NAMES)))
        continue
    diff = base[i] - base[1]
    se = (boots[:, i, :] - boots[:, 1, :]).std(0)
    print(f"  thr {t}: diff vs 1.0 (z) " + " ".join(f"{k}:{diff[j]:+.2f}({diff[j] / se[j]:+.1f})" for j, k in enumerate(CLAIM_NAMES)))

print("\n(C) cumulative-logit (proportional odds) fit with these 4 thresholds vs binary logit: coef and model se")
def fit_po(Xc, mm, cuts, centre=None, prec=None, iters=80):
    """Proportional odds: P(m < cut_k | x) = sigmoid(a_k + x b). Xc has no intercept column."""
    nn, p = Xc.shape
    K = len(cuts)
    cat = np.searchsorted(np.asarray(cuts), mm, side="right")  # 0..K ; m < cuts[0] -> 0
    centre = np.zeros(p) if centre is None else centre
    prec = np.zeros(p) if prec is None else prec
    a = np.array([np.log(max((mm < c).mean(), 1e-3) / max(1 - (mm < c).mean(), 1e-3)) for c in cuts])
    b = centre.copy()
    for _ in range(iters):
        eta = Xc @ b
        # cumulative probs G_k = sigmoid(a_k + eta), with G_{-1}=0, G_K=1
        G = np.column_stack([np.zeros(nn)] + [sigmoid(a[k] + eta) for k in range(K)] + [np.ones(nn)])
        g = G * (1 - G)  # derivative wrt linear predictor
        hi = G[np.arange(nn), cat + 1]; lo = G[np.arange(nn), cat]
        ghi = g[np.arange(nn), cat + 1]; glo = g[np.arange(nn), cat]
        pr = np.maximum(hi - lo, 1e-12)
        # gradient wrt eta
        d_eta = (ghi - glo) / pr
        grad_b = Xc.T @ d_eta - prec * (b - centre)
        grad_a = np.zeros(K)
        for k in range(K):
            grad_a[k] = np.sum(np.where(cat + 1 == k + 1, ghi / pr, 0.0)) - np.sum(np.where(cat == k + 1, glo / pr, 0.0))
        # numerical Hessian via outer structure: use Fisher scoring approximations with finite differences
        theta = np.r_[a, b]
        def grad(th):
            aa, bb = th[:K], th[K:]
            et = Xc @ bb
            GG = np.column_stack([np.zeros(nn)] + [sigmoid(aa[k] + et) for k in range(K)] + [np.ones(nn)])
            gg = GG * (1 - GG)
            h1 = GG[np.arange(nn), cat + 1]; l1 = GG[np.arange(nn), cat]
            gh = gg[np.arange(nn), cat + 1]; gl = gg[np.arange(nn), cat]
            pp = np.maximum(h1 - l1, 1e-12)
            de = (gh - gl) / pp
            gb = Xc.T @ de - prec * (bb - centre)
            ga = np.array([np.sum(np.where(cat == k, gh / pp, 0.0)) - np.sum(np.where(cat == k + 1, gl / pp, 0.0)) for k in range(K)])
            return np.r_[ga, gb]
        g0 = grad(theta)
        Hm = np.zeros((K + p, K + p))
        eps = 1e-5
        for j in range(K + p):
            tj = theta.copy(); tj[j] += eps
            Hm[:, j] = (grad(tj) - g0) / eps
        Hm = 0.5 * (Hm + Hm.T)
        step = np.linalg.solve(-Hm + 1e-9 * np.eye(K + p), g0)
        ms = np.max(np.abs(step))
        if ms > 2:
            step *= 2 / ms
        theta = theta + step
        a, b = theta[:K], theta[K:]
        if ms < 1e-8:
            break
    return a, b, -Hm

a, b, Hneg = fit_po(X[:, 1:], m, thr)
cov = np.linalg.inv(Hneg)
bb, Hb = fit_logit(X, y)
covb = np.linalg.inv(Hb)
print("  PO cut intercepts:", np.round(a, 3))
for j, k in enumerate(CLAIM_NAMES):
    print(f"  {k:6s} PO {b[j]:+.3f} (se {np.sqrt(cov[4 + j, 4 + j]):.3f}) | binary {bb[1 + j]:+.3f} (se {np.sqrt(covb[1 + j, 1 + j]):.3f}) | se ratio^2 {covb[1 + j, 1 + j] / cov[4 + j, 4 + j]:.2f}")
