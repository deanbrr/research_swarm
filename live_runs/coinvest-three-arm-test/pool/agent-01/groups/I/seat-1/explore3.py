"""Offline inference (estimates and tests, no candidate scores): other cues, sponsor heterogeneity, year shock,
leverage by sector group, shape of the claim cues."""
import numpy as np
from lib import load, claim_cues, other_cues, CLAIMS, CLAIM_NAMES, fit_logit, cluster_cov, sigmoid

d = load()
known = ~np.isnan(d["loss"])
y = d["loss"][known]
yr = d["year"][known]
n = len(y)
F = {k: v[known] for k, v in claim_cues(d).items()}
O = {k: v[known] for k, v in other_cues(d).items()}
Xc = np.column_stack([np.ones(n)] + [F[k] for k in CLAIM_NAMES])
b0, H0 = fit_logit(Xc, y)
mu0 = sigmoid(Xc @ b0)
ll0 = np.sum(y * np.log(mu0) + (1 - y) * np.log(1 - mu0))
print("claims-only multivariable loglik %.2f (null %.2f)" % (ll0, n * (y.mean() * np.log(y.mean()) + (1 - y.mean()) * np.log(1 - y.mean()))))

print("\n(1) each other cue added alone to the 11 claim cues: coef, year-clustered z, LR chi2")
groups = {
    "sector": [f"sec{s}" for s in range(1, 8)],
    "region": ["reg1", "reg2"],
    "fee": ["fee1", "fee2"],
}
single = ["auct", "adv", "droom", "deck", "visits", "board", "revenu", "revenu_mis", "ebitda", "ebitda_mis",
          "custom", "custom_mis", "ceo_te", "ceo_te_mis", "roll_mis", "age", "emp", "lnmed", "lnem", "dfr_lin"]
for k in single:
    X = np.column_stack([Xc, O[k]])
    b, H = fit_logit(X, y)
    V, Hi = cluster_cov(X, y, b, H, yr)
    mu = sigmoid(X @ b)
    ll = np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))
    print(f"  {k:12s} coef={b[-1]:+.3f} se_cl={np.sqrt(V[-1, -1]):.3f} z_cl={b[-1] / np.sqrt(V[-1, -1]):+.2f} z_model={b[-1] / np.sqrt(Hi[-1, -1]):+.2f} LR={2 * (ll - ll0):.2f}")
for g, cols in groups.items():
    X = np.column_stack([Xc] + [O[c] for c in cols])
    b, H = fit_logit(X, y)
    mu = sigmoid(X @ b)
    ll = np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))
    Hi = np.linalg.inv(H)
    print(f"  {g:12s} LR={2 * (ll - ll0):.2f} df={len(cols)} coefs=" + " ".join(f"{c}:{b[Xc.shape[1] + i]:+.2f}({np.sqrt(Hi[Xc.shape[1] + i, Xc.shape[1] + i]):.2f})" for i, c in enumerate(cols)))

print("\n(2) leverage by sector group (N05 sample: sectors 1,4,6)")
in3 = np.isin(d["sector"][known], [1, 4, 6]).astype(float)
X = np.column_stack([Xc, F["lev"] * in3, in3])
b, H = fit_logit(X, y)
V, Hi = cluster_cov(X, y, b, H, yr)
jl = 1 + CLAIM_NAMES.index("lev")
print(f"  lev (other sectors) {b[jl]:+.3f} se {np.sqrt(V[jl, jl]):.3f}; extra slope in sectors 1,4,6 {b[-2]:+.3f} se_cl {np.sqrt(V[-2, -2]):.3f} se_model {np.sqrt(Hi[-2, -2]):.3f}; in3 main {b[-1]:+.3f}")
for s in range(8):
    m = d["sector"][known] == s
    X1 = np.column_stack([np.ones(m.sum()), F["lev"][m]])
    bb, HH = fit_logit(X1, y[m])
    print(f"    sector {s}: n={m.sum()} univariable lev slope {bb[1]:+.3f} se {np.sqrt(np.linalg.inv(HH)[1, 1]):.3f}")

print("\n(3) sponsor heterogeneity: residual by sponsor after the claims-only fit")
sp = d["sponsor"][known]
res = y - mu0
us, cnt = np.unique(sp, return_counts=True)
# Pearson-type overdispersion statistic by sponsor
Q = 0.0
dfq = 0
for s in us:
    m = sp == s
    if m.sum() >= 2:
        Q += res[m].sum() ** 2 / np.sum(mu0[m] * (1 - mu0[m]))
        dfq += 1
print(f"  sponsors with >=2 resolved deals: {dfq}; sum of (sum resid)^2/var = {Q:.1f} (expect ~{dfq} if no sponsor effect)")
# permutation reference: permute sponsor labels within nothing (global), 2000 times
rng = np.random.default_rng(0)
ref = []
for _ in range(2000):
    spp = rng.permutation(sp)
    q = 0.0
    for s in us:
        m = spp == s
        if m.sum() >= 2:
            q += res[m].sum() ** 2 / np.sum(mu0[m] * (1 - mu0[m]))
    ref.append(q)
ref = np.array(ref)
print(f"  permutation reference mean {ref.mean():.1f} sd {ref.std():.1f}; p(perm >= obs) = {(ref >= Q).mean():.4f}")
# split-half persistence: sponsor residual mean in first half of its deals vs second half
a, bq, wts = [], [], []
for s in us:
    idx = np.where(sp == s)[0]
    if len(idx) >= 4:
        h = len(idx) // 2
        a.append(res[idx[:h]].mean())
        bq.append(res[idx[h:]].mean())
        wts.append(len(idx))
a, bq, wts = np.array(a), np.array(bq), np.array(wts)
print(f"  sponsors with >=4 deals: {len(a)}; corr(first-half resid mean, second-half resid mean) = {np.corrcoef(a, bq)[0, 1]:+.3f}; weighted = {np.cov(a, bq, aweights=wts)[0, 1] / np.sqrt(np.cov(a, a, aweights=wts)[0, 1] * np.cov(bq, bq, aweights=wts)[0, 1]):+.3f}")
big = us[cnt >= 15]
for s in big:
    m = sp == s
    print(f"    sponsor {s}: n={m.sum()} obs rate {y[m].mean():.3f} model mean {mu0[m].mean():.3f}")

print("\n(4) year shock: residual by year after claims-only fit")
Qy = 0.0
for t in np.unique(yr):
    m = yr == t
    zt = res[m].sum() / np.sqrt(np.sum(mu0[m] * (1 - mu0[m])))
    Qy += zt ** 2
    print(f"    year {t:2d} n={m.sum()} obs {y[m].mean():.3f} model {mu0[m].mean():.3f} z={zt:+.2f}")
print(f"  sum z^2 = {Qy:.1f} over {len(np.unique(yr))} years (expect ~{len(np.unique(yr))}; >1 per year means a shared shock)")
zs = []
for t in np.unique(yr):
    m = yr == t
    zs.append(res[m].sum() / np.sqrt(np.sum(mu0[m] * (1 - mu0[m]))))
zs = np.array(zs)
print(f"  lag-1 autocorrelation of yearly z = {np.corrcoef(zs[:-1], zs[1:])[0, 1]:+.3f}; lag-5 = {np.corrcoef(zs[:-5], zs[5:])[0, 1]:+.3f}")

print("\n(5) shape checks of the claim cues (binned loss rate)")
def binned(name, v, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v >= lo) & (v < hi)
        if m.sum():
            out.append(f"[{lo:g},{hi:g}) n={m.sum()} rate={y[m].mean():.2f} model={mu0[m].mean():.2f}")
    print(f"  {name}: " + " | ".join(out))
binned("deal_to_fund_ratio", d["deal_to_fund_ratio"][known], [0, 0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.41])
binned("leverage", d["leverage"][known], [0, 3.5, 4.25, 4.75, 5.25, 5.75, 6.5, 10])
binned("price premium (x)", F["price"], [-9, -1, -0.5, 0, 0.5, 1, 9])
binned("response_days", np.nan_to_num(d["response_days"][known], nan=-1), [-1, 0, 3, 5, 7, 10, 15, 100])
binned("days_to_decide", d["days_to_decide"][known], [0, 8, 12, 16, 22, 30, 200])
binned("gp_commitment", d["gp_commitment"][known], [0, 1, 1.5, 2, 2.5, 3.5, 20])
binned("syndicate_breadth", d["syndicate_breadth"][known], [1, 2, 3, 4, 6, 8, 30])
binned("management_rollover", np.nan_to_num(d["management_rollover"][known], nan=-1), [-1, 0, 15, 25, 35, 45, 60, 101])
binned("sector_median_multiple", d["sector_median_multiple"][known], [0, 9, 10, 11, 12, 13, 20])
binned("entry_multiple", d["entry_multiple"][known], [0, 8, 10, 12, 14, 30])
