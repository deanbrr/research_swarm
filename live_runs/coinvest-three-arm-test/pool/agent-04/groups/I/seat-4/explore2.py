"""Carry-over checks for the field's methods on the 570 resolved public deals (in-sample, structural).
(a) normal shape at the threshold, overall and within fitted-probability classes
(b) cues move level not spread (squared residuals on cues)
(c) variance components: sponsor, year cohort, sector-year (REML grid)
(d) sponsor-cohort association
(e) leverage by sector segment (note N05), level vs premium (N07), days_to_decide confounding (N10)
"""
import numpy as np
from scipy import stats
from explore1 import feats, d, known

f = feats(d)
y = d["loss"][known]
lm = np.log(d["multiple"][known])
yr = d["year"][known]
sp = d["sponsor"][known]
sec = d["sector"][known]
n = known.sum()

CORE = ["rd_log2", "rd_miss", "syn_log2", "q_c", "q_miss", "lev", "prem", "gp_log2", "dtd_halv", "dfr_band", "roll",
        "sec1", "sec2", "sec3", "sec4", "sec5", "sec6", "sec7"]
X = np.column_stack([np.ones(n)] + [f[k][known] for k in CORE])
b = np.linalg.lstsq(X, lm, rcond=None)[0]
res = lm - X @ b
dof = n - X.shape[1]
s = np.sqrt(res @ res / dof)
mu = X @ b
print(f"core model: {len(CORE)} features, resid sd {s:.4f}, R2 {1 - res.var() / lm.var():.4f}, resid skew {stats.skew(res):.3f} exkurt {stats.kurtosis(res):.3f}")

print("\n(a) shape at the threshold")
z = res / s
for q in [-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
    print(f"  P(z<{q:+.2f}) empirical {np.mean(z < q):.4f}  normal {stats.norm.cdf(q):.4f}  t5 {stats.t.cdf(q * np.sqrt(5 / 3), 5):.4f}  t8 {stats.t.cdf(q * np.sqrt(8 / 6), 8):.4f}  logistic {1 / (1 + np.exp(-q * np.pi / np.sqrt(3))):.4f}")
tfit = stats.t.fit(res, floc=0)
print("  t fit to residuals (df, loc, scale):", np.round(tfit, 4))
pn = stats.norm.cdf(-mu / s)
pt = stats.t.cdf(-mu / tfit[2], tfit[0])
print(f"  mean P normal {pn.mean():.4f}  mean P t {pt.mean():.4f}  loss rate {y.mean():.4f}")
order = np.argsort(pn)
print("  fitted-probability classes (normal link): n, mean P normal, mean P t, observed loss rate")
chi_n = 0.0
chi_t = 0.0
for part in np.array_split(order, 6):
    e_n = pn[part].sum(); e_t = pt[part].sum(); o = y[part].sum(); m = len(part)
    chi_n += (o - e_n) ** 2 / (e_n * (1 - e_n / m)); chi_t += (o - e_t) ** 2 / (e_t * (1 - e_t / m))
    print(f"    n={m:3d} normal {pn[part].mean():.3f}  t {pt[part].mean():.3f}  observed {y[part].mean():.3f}")
print(f"  chi-square over 6 classes: normal {chi_n:.2f}  t {chi_t:.2f}  (5% point of chi2(6) = 12.59)")
# calibration slope of loss on fitted P (in-sample)
for nm, p in [("normal", pn), ("t", pt)]:
    A = np.column_stack([np.ones(n), p]); c = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"  loss regressed on P ({nm}): intercept {c[0]:+.4f} slope {c[1]:.4f}")

print("\n(b) spread: regress |z| and log z^2 on cues (t-values); a cue that moves spread shows here")
az = np.abs(z)
names = list(f)
for k in names:
    x = f[k][known]
    if x.std() == 0:
        continue
    r1 = stats.pearsonr(x, az); r2 = stats.spearmanr(x, az)
    if abs(r1[0]) * np.sqrt(n) > 2.0 or r2.pvalue < 0.05:
        print(f"  {k:12s} corr(|z|) {r1[0]:+.3f} (t~{r1[0] * np.sqrt(n):+.2f})  spearman p {r2.pvalue:.4f}")
print("  resid sd by sector:", " ".join(f"{k}:{res[sec == k].std():.3f}(n={np.sum(sec == k)})" for k in range(8)))
print("  resid sd by year  :", " ".join(f"{k}:{res[yr == k].std():.2f}" for k in range(15)))
print("  Levene across sectors p =", round(stats.levene(*[res[sec == k] for k in range(8)]).pvalue, 4),
      " across years p =", round(stats.levene(*[res[yr == k] for k in range(15)]).pvalue, 4))

print("\n(c) variance components by REML grid (ratios to residual variance)")


def reml(X, yv, Zs, ratios):
    n = len(yv)
    V = np.eye(n)
    for Z, r in zip(Zs, ratios):
        V = V + r * (Z @ Z.T)
    L = np.linalg.cholesky(V)
    Xi = np.linalg.solve(L, X); yi = np.linalg.solve(L, yv)
    XtX = Xi.T @ Xi
    bb = np.linalg.solve(XtX, Xi.T @ yi)
    r = yi - Xi @ bb
    p = X.shape[1]
    s2 = r @ r / (n - p)
    ll = -0.5 * ((n - p) * np.log(s2) + 2 * np.log(np.diag(L)).sum() + np.linalg.slogdet(XtX)[1])
    return ll, s2, bb


def onehot(v):
    u = np.unique(v)
    return (v[:, None] == u[None, :]).astype(float)


Zs_ = onehot(sp); Zy = onehot(yr); Zsy = onehot(sec * 100 + yr); Zq = onehot(d["period"][known])
grid_s = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.25, 0.35]
grid_y = [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.16]
best = None
tab = {}
for rs in grid_s:
    for ry in grid_y:
        ll, s2, _ = reml(X, lm, [Zs_, Zy], [rs, ry])
        tab[(rs, ry)] = ll
        if best is None or ll > best[0]:
            best = (ll, rs, ry, s2)
ll0 = tab[(0.0, 0.0)]
print(f"  best: sponsor ratio {best[1]}, year ratio {best[2]}, resid var {best[3]:.4f} (sd {np.sqrt(best[3]):.4f}); 2*dLL vs none = {2 * (best[0] - ll0):.2f}")
print("  profile sponsor ratio (year at best):", " ".join(f"{rs}:{2 * (tab[(rs, best[2])] - best[0]):+.2f}" for rs in grid_s))
print("  profile year ratio (sponsor at best):", " ".join(f"{ry}:{2 * (tab[(best[1], ry)] - best[0]):+.2f}" for ry in grid_y))
for nm, Z in [("sector-year", Zsy), ("quarter", Zq)]:
    out = []
    for r3 in [0.0, 0.02, 0.05, 0.10, 0.15, 0.25]:
        ll, s2, _ = reml(X, lm, [Zs_, Zy, Z], [best[1], best[2], r3])
        out.append(f"{r3}:{2 * (ll - best[0]):+.2f}")
    print(f"  adding {nm} effect, 2*dLL:", " ".join(out))
# without sector dummies and prior quartile: how much sponsor variance is there to find?
X0 = np.column_stack([np.ones(n)] + [f[k][known] for k in CORE if k not in ("q_c", "q_miss")])
out = []
for rs in grid_s:
    ll, s2, _ = reml(X0, lm, [Zs_, Zy], [rs, best[2]])
    out.append((ll, rs))
m0 = max(out)
print("  without prior-quartile cues, sponsor ratio profile:", " ".join(f"{rs}:{2 * (ll - m0[0]):+.2f}" for ll, rs in out))
# the same on the yes/no scale (linear probability)
bestb = None
for rs in grid_s:
    for ry in grid_y:
        ll, s2, _ = reml(X, y, [Zs_, Zy], [rs, ry])
        if bestb is None or ll > bestb[0]:
            bestb = (ll, rs, ry, s2)
print(f"  yes/no scale: best sponsor ratio {bestb[1]}, year ratio {bestb[2]}, resid var {bestb[3]:.4f}")

print("\n(d) sponsor-cohort association and persistence of cohort effects")
ym = np.array([res[yr == k].mean() for k in range(15)])
print("  yearly mean residual:", np.round(ym, 3))
print("  sd of yearly means %.4f; expected from sampling alone %.4f" % (ym.std(ddof=1), s / np.sqrt(n / 15)))
for lag in [1, 2, 3, 5]:
    print(f"  lag-{lag} autocorrelation of yearly mean residual: {np.corrcoef(ym[:-lag], ym[lag:])[0, 1]:+.3f}")
print("  trend: corr(year, yearly mean residual) = %+.3f; corr(year, yearly loss rate) = %+.3f" % (
    np.corrcoef(np.arange(15), ym)[0, 1], np.corrcoef(np.arange(15), [y[yr == k].mean() for k in range(15)])[0, 1]))
us = np.unique(sp)
smean = np.array([res[sp == u].mean() for u in us]); scnt = np.array([np.sum(sp == u) for u in us])
syear = np.array([ym[yr[sp == u]].mean() for u in us])
big = scnt >= 4
print(f"  sponsors with >=4 resolved: {big.sum()}; corr(sponsor mean residual net of year, mean year effect of its years) = "
      f"{np.corrcoef(smean[big] - syear[big], syear[big])[0, 1]:+.3f}")
# split-half persistence of sponsor residuals (first half of a sponsor's deals vs second half)
a = []; bq = []
for u in us:
    r = res[sp == u] - ym[yr[sp == u]]
    if len(r) >= 6:
        h = len(r) // 2
        a.append(r[:h].mean()); bq.append(r[h:].mean())
print(f"  sponsors with >=6 resolved: {len(a)}; corr(first-half mean residual, second-half mean residual) = {np.corrcoef(a, bq)[0, 1]:+.3f}")
# yearly sector median multiple vs cohort effect
lsm = np.array([f["lsecmed"][known][yr == k].mean() for k in range(15)])
print("  corr(yearly mean log sector median multiple, yearly mean log multiple) = %+.3f" % np.corrcoef(lsm, [lm[yr == k].mean() for k in range(15)])[0, 1])
print("  yearly mean lsecmed:", np.round(lsm, 3))

print("\n(e) segment and confounding checks")
seg = np.isin(sec, [1, 4, 6]).astype(float)
Xe = np.column_stack([X, f["lev"][known] * seg])
be = np.linalg.lstsq(Xe, lm, rcond=None)[0]
re_ = lm - Xe @ be
cov = np.linalg.inv(Xe.T @ Xe) * (re_ @ re_ / (n - Xe.shape[1]))
i = CORE.index("lev") + 1
print(f"  leverage coef outside N05 sectors {be[i]:+.4f} (se {np.sqrt(cov[i, i]):.4f}); extra inside sectors 1,4,6 {be[-1]:+.4f} (se {np.sqrt(cov[-1, -1]):.4f})")
for extra in ["lsecmed", "lentry"]:
    Xe = np.column_stack([X, f[extra][known]])
    be = np.linalg.lstsq(Xe, lm, rcond=None)[0]
    re_ = lm - Xe @ be
    cov = np.linalg.inv(Xe.T @ Xe) * (re_ @ re_ / (n - Xe.shape[1]))
    i = CORE.index("prem") + 1
    print(f"  with {extra}: prem {be[i]:+.4f} (se {np.sqrt(cov[i, i]):.4f}), {extra} {be[-1]:+.4f} (se {np.sqrt(cov[-1, -1]):.4f})")
print("  correlations of dtd_halv with: " + ", ".join(f"{k} {np.corrcoef(f['dtd_halv'][known], f[k][known])[0, 1]:+.2f}" for k in ["rd_log2", "rd_miss", "syn_log2", "q_c", "gp_log2", "prem", "lev"]))
print("  correlations of syn_log2 with: " + ", ".join(f"{k} {np.corrcoef(f['syn_log2'][known], f[k][known])[0, 1]:+.2f}" for k in ["rd_log2", "rd_miss", "q_c", "gp_log2", "prem", "lev", "dfr_band"]))
# nonlinearity: residual means by bins of the main cues
for k in ["rd_log2", "syn_log2", "lev", "prem", "gp_log2", "dfr_low", "dtd_halv", "roll"]:
    x = f[k][known]
    if k == "rd_log2":
        sel = f["rd_miss"][known] == 0
    elif k == "roll":
        sel = f["roll_miss"][known] == 0
    else:
        sel = np.ones(n, bool)
    xs = x[sel]; rs_ = res[sel]; ls = lm[sel]
    qs = np.quantile(xs, [0, .2, .4, .6, .8, 1.0])
    out = []
    for lo, hi in zip(qs[:-1], qs[1:]):
        mm = (xs >= lo) & (xs <= hi)
        out.append(f"[{lo:+.2f},{hi:+.2f}] raw {ls[mm].mean():+.3f} res {rs_[mm].mean():+.3f}")
    print(f"  {k:9s} " + " | ".join(out))
dfr = d["deal_to_fund_ratio"][known]
for lo, hi in [(0, .03), (.03, .06), (.06, .10), (.10, .15), (.15, .20), (.20, .41)]:
    mm = (dfr >= lo) & (dfr < hi)
    print(f"  deal_to_fund [{lo:.2f},{hi:.2f}) n={mm.sum():3d} loss {y[mm].mean():.3f} mean log multiple {lm[mm].mean():+.3f} resid {res[mm].mean():+.3f}")
