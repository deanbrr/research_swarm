import numpy as np
from scipy import optimize, special, stats
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
N = len(D["loss"]); known = ~np.isnan(D["loss"])
rd = D["response_days"]; q = D["sponsor_prior_quartile"]; r = D["deal_to_fund_ratio"]
cyc = np.isin(D["sector"], [1, 4, 6]).astype(float)
F = {
 "lresp": np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6, rd) / 6)),
 "respmiss": np.isnan(rd).astype(float),
 "lsynd": np.log2(D["syndicate_breadth"] / 2),
 "qstep": np.where(np.isnan(q), 0.0, q - 1),
 "qmiss": np.isnan(q).astype(float),
 "lev_cyc": (D["leverage"] - 5) * cyc,
 "lev_oth": (D["leverage"] - 5) * (1 - cyc),
 "prem": np.log(D["entry_multiple"] / D["sector_median_multiple"]),
 "dfr": np.clip((r - 0.10) / 0.05, 0, 2),
 "lgp": np.log2(D["gp_commitment"] / 2),
}
names = list(F)
y = D["loss"][known]; mult = D["multiple"][known]; lm = np.log(mult); yr = D["year"][known]; sec = D["sector"][known]
n = known.sum()
X = np.column_stack([np.ones(n)] + [F[k][known] for k in names])
def ols(X, t):
    b, *_ = np.linalg.lstsq(X, t, rcond=None); res = t - X @ b
    s2 = res @ res / (len(t) - X.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, se, res
def logit_fit(X, y):
    def f(bb):
        z = X @ bb; return -np.sum(y * z - np.logaddexp(0, z))
    def g(bb):
        return -(X.T @ (y - special.expit(X @ bb)))
    rr = optimize.minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS"); bb = rr.x
    p_ = special.expit(X @ bb); H = (X * (p_ * (1 - p_))[:, None]).T @ X
    return bb, np.sqrt(np.diag(np.linalg.inv(H))), -f(bb)
# global drift test: features x time trend
t_ = (yr - 7) / 7.0
Xd = np.column_stack([X, t_] + [X[:, j] * t_ for j in range(1, X.shape[1])])
b0, se0, res0 = ols(np.column_stack([X, t_]), lm); b1, se1, res1 = ols(Xd, lm)
rss0, rss1 = res0 @ res0, res1 @ res1; k = X.shape[1] - 1
Fst = ((rss0 - rss1) / k) / (rss1 / (n - Xd.shape[1]))
print("global drift F-test (10 feature x trend interactions), OLS log multiple: F=%.3f p=%.3f" % (Fst, 1 - stats.f.cdf(Fst, k, n - Xd.shape[1])))
print("  interactions t: " + " ".join(f"{nm}={bi/si:.2f}" for nm, bi, si in zip(names, b1[-k:], se1[-k:])))
bl0, _, ll0 = logit_fit(np.column_stack([X, t_]), y); bl1, sl1, ll1 = logit_fit(Xd, y)
print("global drift LR test, binary logit: 2*dLL=%.2f df=%d p=%.3f" % (2 * (ll1 - ll0), k, 1 - stats.chi2.cdf(2 * (ll1 - ll0), k)))
print("  interactions z: " + " ".join(f"{nm}={bi/si:.2f}" for nm, bi, si in zip(names, bl1[-k:], sl1[-k:])))
# syndicate functional forms
sb = D["syndicate_breadth"][known]
forms = {"log2(s/2)": np.log2(sb / 2), "hinge max(0,log2(s/2))": np.maximum(0, np.log2(sb / 2)), "s>=7": (sb >= 7).astype(float), "linear s": sb - 4, "sqrt s": np.sqrt(sb) - 2, "log2 + s>=7": None}
j = names.index("lsynd") + 1
base = np.delete(X, j, axis=1)
for nm, v in forms.items():
    if v is None:
        Xe = np.column_stack([base, np.log2(sb / 2), (sb >= 7).astype(float)])
    else:
        Xe = np.column_stack([base, v])
    b, se, res = ols(Xe, lm); bl, sl, ll = logit_fit(Xe, y)
    kk = Xe.shape[1] - base.shape[1]
    print(f"  synd form {nm:26s} OLS rss={res@res:8.3f} t={[round(float(x),2) for x in (b[-kk:]/se[-kk:])]}  logit ll={ll:8.2f} z={[round(float(x),2) for x in (bl[-kk:]/sl[-kk:])]} coef={[round(float(x),3) for x in bl[-kk:]]}")
# gp forms
gp = D["gp_commitment"][known]; j = names.index("lgp") + 1; base = np.delete(X, j, axis=1)
for nm, v in {"log2(gp/2)": np.log2(gp / 2), "gp<1": (gp < 1).astype(float), "linear gp": gp - 2.3, "both": None}.items():
    Xe = np.column_stack([base, np.log2(gp / 2), (gp < 1).astype(float)]) if v is None else np.column_stack([base, v])
    b, se, res = ols(Xe, lm); bl, sl, ll = logit_fit(Xe, y); kk = Xe.shape[1] - base.shape[1]
    print(f"  gp form {nm:14s} OLS rss={res@res:8.3f} t={[round(float(x),2) for x in (b[-kk:]/se[-kk:])]}  logit ll={ll:8.2f} z={[round(float(x),2) for x in (bl[-kk:]/sl[-kk:])]}")
# resp forms
rk = rd[known]; j = names.index("lresp") + 1; base = np.delete(X, j, axis=1)
rr_ = np.where(np.isnan(rk), 6, rk)
for nm, v in {"log2(r/6)": np.log2(rr_ / 6), "log2 capped 24": np.log2(np.minimum(rr_, 24) / 6), "log2 capped 12": np.log2(np.minimum(rr_, 12) / 6), "r>6": (rr_ > 6).astype(float), "linear": (rr_ - 6) / 6}.items():
    Xe = np.column_stack([base, v]); b, se, res = ols(Xe, lm); bl, sl, ll = logit_fit(Xe, y)
    print(f"  resp form {nm:14s} OLS rss={res@res:8.3f} t={b[-1]/se[-1]:.2f} logit ll={ll:8.2f} z={bl[-1]/sl[-1]:.2f} coef={bl[-1]:.3f}")
# prem forms
j = names.index("prem") + 1; base = np.delete(X, j, axis=1); pr = F["prem"][known]
em = D["entry_multiple"][known]; sm = D["sector_median_multiple"][known]
for nm, v in {"log ratio": pr, "ratio-1": em / sm - 1, "log ratio clipped +-0.4": np.clip(pr, -0.4, 0.4), "premium>0.1": (pr > 0.1).astype(float)}.items():
    Xe = np.column_stack([base, v]); b, se, res = ols(Xe, lm); bl, sl, ll = logit_fit(Xe, y)
    print(f"  prem form {nm:22s} OLS rss={res@res:8.3f} t={b[-1]/se[-1]:.2f} logit ll={ll:8.2f} z={bl[-1]/sl[-1]:.2f} coef={bl[-1]:.3f}")
# sector details
b, se, res = ols(X, lm)
for s in range(8):
    m = sec == s
    print(f"  sector {s}: n={m.sum():3d} loss={y[m].mean():.3f} mean logm={lm[m].mean():.3f} sd logm={lm[m].std():.3f} mean resid={res[m].mean():.3f} sd resid={res[m].std():.3f}")
# joint logit with sector dummies (ridge sd 0.3) -> shrunk sector effects
S = np.column_stack([(sec == s).astype(float) for s in range(8)])
Xs = np.column_stack([X, S]); p = Xs.shape[1]; pen = np.zeros(p); pen[-8:] = 1 / 0.3 ** 2
def f(bb):
    z = Xs @ bb; return -np.sum(y * z - np.logaddexp(0, z)) + 0.5 * np.sum(pen * bb * bb)
rr2 = optimize.minimize(f, np.zeros(p), method="BFGS")
print("ridge(sd 0.3) sector effects in binary logit:", np.round(rr2.x[-8:], 3))
