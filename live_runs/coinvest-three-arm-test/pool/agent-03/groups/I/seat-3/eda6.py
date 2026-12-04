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
y = D["loss"][known]; mult = D["multiple"][known]; lm = np.log(mult); yr = D["year"][known]; sp = D["sponsor"][known]; sec = D["sector"][known]; per = D["period"][known]
n = known.sum()
X = np.column_stack([np.ones(n)] + [F[k][known] for k in names])
def ols(X, t):
    b, *_ = np.linalg.lstsq(X, t, rcond=None); res = t - X @ b
    s2 = res @ res / (len(t) - X.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, se, res
print("OLS log multiple by halves (coef (se)):")
for lo, hi in [(0, 7), (8, 14), (0, 4), (5, 9), (10, 14)]:
    m = (yr >= lo) & (yr <= hi)
    b, se, _ = ols(X[m], lm[m])
    print(f" years {lo:2d}-{hi:2d} n={m.sum()}: " + " ".join(f"{k}={bi:.2f}({si:.2f})" for k, bi, si in zip(names, b[1:], se[1:])))
b, se, res = ols(X, lm)
# sponsor variance component (one-way ANOVA on residuals)
us, cnt = np.unique(sp, return_counts=True)
grand = res.mean(); ssb = sum(c * (res[sp == s].mean() - grand) ** 2 for s, c in zip(us, cnt)); ssw = sum(((res[sp == s] - res[sp == s].mean()) ** 2).sum() for s in us)
k = len(us); msb = ssb / (k - 1); msw = ssw / (n - k); n0 = (n - (cnt ** 2).sum() / n) / (k - 1)
print("sponsor ANOVA on OLS residuals: k=%d F=%.3f p=%.3f  var_between=%.4f var_within=%.4f ICC=%.3f" % (k, msb / msw, 1 - stats.f.cdf(msb / msw, k - 1, n - k), (msb - msw) / n0, msw, max(0, (msb - msw) / n0) / (max(0, (msb - msw) / n0) + msw)))
# year ANOVA
uy, cy = np.unique(yr, return_counts=True)
ssb = sum(c * (res[yr == s].mean() - grand) ** 2 for s, c in zip(uy, cy)); ssw = sum(((res[yr == s] - res[yr == s].mean()) ** 2).sum() for s in uy)
k = len(uy); msb = ssb / (k - 1); msw = ssw / (n - k); n0 = (n - (cy ** 2).sum() / n) / (k - 1)
print("year ANOVA on OLS residuals: F=%.3f p=%.4f var_between=%.4f (sd %.3f) var_within=%.4f" % (msb / msw, 1 - stats.f.cdf(msb / msw, k - 1, n - k), (msb - msw) / n0, np.sqrt(max(0, (msb - msw) / n0)), msw))
# sector ANOVA, sector-year ANOVA
usx, cs = np.unique(sec, return_counts=True)
ssb = sum(c * (res[sec == s].mean() - grand) ** 2 for s, c in zip(usx, cs)); ssw = sum(((res[sec == s] - res[sec == s].mean()) ** 2).sum() for s in usx)
k = len(usx); msb = ssb / (k - 1); msw = ssw / (n - k); n0 = (n - (cs ** 2).sum() / n) / (k - 1)
print("sector ANOVA on OLS residuals: F=%.3f p=%.4f var_between=%.4f (sd %.3f); sector means:" % (msb / msw, 1 - stats.f.cdf(msb / msw, k - 1, n - k), (msb - msw) / n0, np.sqrt(max(0, (msb - msw) / n0))), [round(float(res[sec == s].mean()), 3) for s in usx])
sy = sec * 100 + yr
# residualize on year and sector, then sector-year
Z = np.column_stack([X] + [(sec == s).astype(float) for s in range(1, 8)] + [(yr == v).astype(float) for v in range(1, 15)])
b2, se2, res2 = ols(Z, lm)
usy, csy = np.unique(sy, return_counts=True)
ssb = sum(c * (res2[sy == s].mean()) ** 2 for s, c in zip(usy, csy)); ssw = sum(((res2[sy == s] - res2[sy == s].mean()) ** 2).sum() for s in usy)
k = len(usy); dfb = k - 1 - 7 - 14; msb = ssb / dfb; msw = ssw / (n - k)
print("sector-year interaction (after sector and year main effects): F=%.3f p=%.4f cells=%d" % (msb / msw, 1 - stats.f.cdf(msb / msw, dfb, n - k), k))
# time-respecting sponsor effect using continuous residuals
prior_n = np.zeros(n); prior_mean = np.zeros(n)
for j in range(n):
    m = (sp == sp[j]) & (per + 20 <= per[j])
    prior_n[j] = m.sum(); prior_mean[j] = res[m].sum() / (m.sum() + 3.0)
Xs = np.column_stack([X, prior_mean])
b3, se3, _ = ols(Xs, lm)
print("time-respecting sponsor shrunk mean residual (k=3) as OLS regressor: coef %.3f (%.3f) t=%.2f; deals with prior info %d" % (b3[-1], se3[-1], b3[-1] / se3[-1], (prior_n > 0).sum()))
# heteroscedasticity: regress log(res^2) and |res| on features
ar = np.abs(res)
b4, se4, _ = ols(X, ar)
print("abs residual regressed on features (heteroscedasticity): " + " ".join(f"{k}={bi:.3f}(t={bi/si:.1f})" for k, bi, si in zip(names, b4[1:], se4[1:])))
fit_ = X @ b
b5, se5, _ = ols(np.column_stack([np.ones(n), fit_]), ar)
print("abs residual on fitted value: slope %.3f (t=%.2f)" % (b5[1], b5[1] / se5[1]))
# quartile detail: mean log multiple and loss by quartile category
for lab, m in [("q1", q[known] == 1), ("q2", q[known] == 2), ("q3", q[known] == 3), ("q4", q[known] == 4), ("first-time", np.isnan(q[known]))]:
    print(f"  {lab:10s} n={m.sum():3d} loss={y[m].mean():.3f} mean logm={lm[m].mean():.3f} sd={lm[m].std():.3f} q10={np.quantile(lm[m], .1):.2f} q50={np.quantile(lm[m], .5):.2f} q90={np.quantile(lm[m], .9):.2f}")
# response days detail
rk = rd[known]
for lab, m in [("missing", np.isnan(rk)), ("1-3", rk <= 3), ("4-6", (rk > 3) & (rk <= 6)), ("7-12", (rk > 6) & (rk <= 12)), ("13-24", (rk > 12) & (rk <= 24)), (">24", rk > 24)]:
    print(f"  resp {lab:8s} n={m.sum():3d} loss={y[m].mean():.3f} mean logm={lm[m].mean():.3f}")
sb = D["syndicate_breadth"][known]
for lab, m in [("1", sb == 1), ("2", sb == 2), ("3", sb == 3), ("4", sb == 4), ("5-6", (sb >= 5) & (sb <= 6)), ("7-10", (sb >= 7) & (sb <= 10)), (">10", sb > 10)]:
    print(f"  synd {lab:8s} n={m.sum():3d} loss={y[m].mean():.3f} mean logm={lm[m].mean():.3f}")
gp = D["gp_commitment"][known]
for lo, hi in [(0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4.5), (4.5, 99)]:
    m = (gp >= lo) & (gp < hi)
    print(f"  gp [{lo},{hi})  n={m.sum():3d} loss={y[m].mean():.3f} mean logm={lm[m].mean():.3f}")
pr = F["prem"][known]
for lo, hi in [(-9, -0.25), (-0.25, -0.1), (-0.1, 0), (0, 0.1), (0.1, 0.25), (0.25, 9)]:
    m = (pr >= lo) & (pr < hi)
    print(f"  prem [{lo},{hi})  n={m.sum():3d} loss={y[m].mean():.3f} mean logm={lm[m].mean():.3f}")
