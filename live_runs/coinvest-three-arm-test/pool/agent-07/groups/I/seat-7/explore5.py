# Does the continuous outcome (multiple) carry cue information beyond the loss flag?
import numpy as np
from scipy import stats
np.set_printoptions(linewidth=200, precision=4, suppress=True)
d = np.load("<problem>/data/public/train.npz")
known = ~np.isnan(d["loss"])
D = {k: d[k][known].astype(float) for k in d.files}
y = D["loss"]; n = len(y); yr = D["year"].astype(int)
lm = np.log(D["multiple"])
print("log multiple: mean %.3f sd %.3f skew %.3f kurt %.3f" % (lm.mean(), lm.std(), stats.skew(lm), stats.kurtosis(lm)))
print("quantiles of multiple:", np.quantile(D["multiple"], [0, .05, .1, .2, .3, .31, .32, .35, .4, .5, .6, .7, .8, .9, .95, 1]))
print("losers: n=%d mean logM %.3f sd %.3f | winners: n=%d mean logM %.3f sd %.3f" % ((y==1).sum(), lm[y==1].mean(), lm[y==1].std(), (y==0).sum(), lm[y==0].mean(), lm[y==0].std()))
h, e = np.histogram(lm, bins=24)
for c, a, b in zip(h, e[:-1], e[1:]):
    print(f"  [{a:+.2f},{b:+.2f}) {c:3d} " + "#" * int(c))
YFE = np.zeros((n, 15)); YFE[np.arange(n), yr] = 1.0
rd = D["response_days"]; miss = np.isnan(rd)
q = D["sponsor_prior_quartile"]; qm = np.isnan(q)
cyc = np.isin(D["sector"].astype(int), [1, 4, 6]).astype(float)
C = {
 "N01 log2(resp/6)": np.where(miss, 0.0, np.log2(np.where(miss, 6.0, rd) / 6.0)),
 "N09 resp missing": miss.astype(float),
 "N03 quartile step": np.where(qm, 0.0, np.where(qm, 2.5, q) - 2.5),
 "N04 quartile missing": qm.astype(float),
 "N05 lev (sect 1,4,6)": (D["leverage"] - 5.0) * cyc,
 "N05x lev (other sect)": (D["leverage"] - 5.0) * (1 - cyc),
 "N07 log prem/log1.25": np.log(D["entry_multiple"] / D["sector_median_multiple"]) / np.log(1.25),
 "N02 log2(synd/2)": np.log2(D["syndicate_breadth"] / 2.0),
 "N12 log2(gp/2)": np.log2(D["gp_commitment"] / 2.0),
 "N10 -log2(days/15)": -np.log2(D["days_to_decide"] / 15.0),
 "N11 dtf hinge": np.clip((D["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2),
}
names = list(C)
X = np.column_stack([YFE] + [C[k] for k in names])
def ols(X, t):
    b, *_ = np.linalg.lstsq(X, t, rcond=None)
    res = t - X @ b
    s2 = res @ res / (len(t) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, se, np.sqrt(s2)
print()
print("OLS with year FE: z of each cue for three outcomes: loss (LPM), log multiple (sign flipped), log multiple among winners only, among losers only")
b1, s1, _ = ols(X, y)
b2, s2, sig = ols(X, -lm)
w = y == 0; l = y == 1
def sub(m):
    Xs = X[m]; keep = Xs.std(axis=0) > 0
    keep[:15] = Xs[:, :15].sum(axis=0) > 0
    bb, ss, _ = ols(Xs[:, keep], -lm[m]); out = np.full(X.shape[1], np.nan); out[keep] = bb / ss; return out
zw, zl = sub(w), sub(l)
for i, k in enumerate(names):
    j = 15 + i
    print(f"{k:24s} z(loss)={b1[j]/s1[j]:+.2f}  z(-logM)={b2[j]/s2[j]:+.2f}  z(-logM | winners)={zw[j]:+.2f}  z(-logM | losers)={zl[j]:+.2f}")
print("residual sd of log multiple (year FE + cues): %.3f" % sig)
print()
print("add_ons: distribution", np.bincount(D["add_ons"].astype(int)))
print("loss rate by add_ons:", [round(float(y[D["add_ons"] == a].mean()), 3) for a in range(0, 7)])
Xa = np.column_stack([X, D["add_ons"]])
ba, sa, _ = ols(Xa, y)
print("LPM coef of add_ons given cues + year FE: %.4f (se %.4f)" % (ba[-1], sa[-1]))
bb_, sb_, _ = ols(X, D["add_ons"])
print("z of cues for add_ons (OLS, year FE):", " ".join(f"{names[i][:3]}:{bb_[15+i]/sb_[15+i]:+.1f}" for i in range(len(names))))
