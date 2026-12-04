"""Carry-over checks from the field notes plus structure checks.
1. Flag coefficients fitted on years 0-7 and on years 8-14 (absence must mean the same later as before).
2. Level vs premium, sector dummies, leverage by sector group.
3. Linear regression on log multiple vs logistic on loss: same directions? residual shape?
4. Sponsor persistence: does a sponsor's earlier resolved record predict later losses?
5. Year-level: mean sector median multiple vs loss rate.
"""
import numpy as np
from feat import load, features, logit_fit, year_dummies

d = load()
f = features(d)
loss = d["loss"].astype(float)
known = ~np.isnan(loss)
year = d["year"]
yrs = np.arange(15)

print("1. SPLIT-HALF flag coefficients (logistic, year dummies + the listed cues jointly)")
cues = ["f_noreq", "x_resp", "f_first", "x_quart", "U"]
for label, m in [("years 0-7 ", known & (year <= 7)), ("years 8-14", known & (year >= 8)), ("years 0-14", known)]:
    ys = np.unique(year[m])
    X = np.hstack([year_dummies(year[m], ys), np.stack([f[c][m] for c in cues], axis=1)])
    b, s, _ = logit_fit(X, loss[m], prior_prec=np.r_[np.full(len(ys), 1e-3), np.zeros(len(cues))])
    k0 = len(ys)
    print(f"  {label} n={m.sum():3d}: " + "  ".join(f"{c} {b[k0+j]:+.3f} ({s[k0+j]:.3f})" for j, c in enumerate(cues)))
print("  single reporting flags, each with year dummies:")
for c in ["f_roll", "f_growth", "f_margin", "f_conc", "f_tenure"]:
    out = []
    for label, m in [("0-7", known & (year <= 7)), ("8-14", known & (year >= 8))]:
        ys = np.unique(year[m])
        X = np.hstack([year_dummies(year[m], ys), f[c][m][:, None]])
        b, s, _ = logit_fit(X, loss[m], prior_prec=np.r_[np.full(len(ys), 1e-3), 0.01])
        out.append(f"years {label}: {b[-1]:+.3f} ({s[-1]:.3f}) n_flag={int(f[c][m].sum())}")
    print(f"    {c:9s} " + " | ".join(out))

print()
print("2. STRUCTURE")
m = known
YD = year_dummies(year[m], yrs)
y = loss[m]
def fitcols(cols, extra=None, label=""):
    X = np.stack([f[c][m] for c in cols], axis=1)
    if extra is not None:
        X = np.hstack([X, extra])
    XX = np.hstack([YD, X])
    b, s, ll = logit_fit(XX, y, prior_prec=np.r_[np.full(15, 1e-3), np.full(X.shape[1], 1e-6)])
    print(f"  [{label}] loglik={ll:.2f}  " + "  ".join(f"{c} {b[15+j]:+.3f} ({s[15+j]:.3f})" for j, c in enumerate(cols)))
    return b, s, ll
fitcols(["x_prem"], label="premium only")
fitcols(["x_emult"], label="level only")
fitcols(["x_prem", "x_smed"], label="premium + sector median")
core = ["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_lev", "x_prem", "x_gp"]
b0, s0, ll0 = fitcols(core, label="core 8")
SEC = np.stack([f[f"sec{s}"][m] for s in range(1, 8)], axis=1)
b1, s1, ll1 = fitcols(core, extra=SEC, label="core 8 + 7 sector dummies")
print(f"     sector dummies: LR chi2 = {2*(ll1-ll0):.2f} on 7 df; coefs vs software: " + " ".join(f"{b1[15+len(core)+j]:+.2f}" for j in range(7)))
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
f["x_lev_cyc"] = f["x_lev"] * cyc
f["x_lev_non"] = f["x_lev"] * (1 - cyc)
f["cyc"] = cyc
b2, s2, ll2 = fitcols(["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_lev_cyc", "x_lev_non", "x_prem", "x_gp", "cyc"], label="leverage split by sector group")
print(f"     LR vs common slope (2 df incl. group main effect) = {2*(ll2-ll0):.2f}")
for extra_c in ["x_dtd", "x_d2f", "x_roll", "x_auct", "x_site", "x_smed", "f_growth", "f_tenure", "f_margin", "f_roll", "U", "x_room", "x_deck", "x_board", "x_fee", "x_adv"]:
    bb, ss, ll = logit_fit(np.hstack([YD, np.stack([f[c][m] for c in core + [extra_c]], axis=1)]), y, prior_prec=np.r_[np.full(15, 1e-3), np.full(len(core) + 1, 1e-6)])
    print(f"     core 8 + {extra_c:9s}: {bb[-1]:+.3f} ({ss[-1]:.3f}) z={bb[-1]/ss[-1]:+.2f}")
print("   deals with deal_to_fund_ratio > 0.10: resolved %d of %d; > 0.15: %d" % ((d["deal_to_fund_ratio"][m] > 0.10).sum(), m.sum(), (d["deal_to_fund_ratio"][m] > 0.15).sum()))

print()
print("3. LOG MULTIPLE regression (OLS, year dummies + core 8) vs logistic")
lm = np.log(d["multiple"][m].astype(float))
X = np.hstack([YD, np.stack([f[c][m] for c in core], axis=1)])
beta, *_ = np.linalg.lstsq(X, lm, rcond=None)
res = lm - X @ beta
sig = np.sqrt((res ** 2).sum() / (len(lm) - X.shape[1]))
cov = sig ** 2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
print(f"  residual sd {sig:.3f}; skew {float((res**3).mean()/res.std()**3):+.3f}; excess kurtosis {float((res**4).mean()/res.std()**4-3):+.3f}")
for j, c in enumerate(core):
    print(f"   {c:8s} OLS {beta[15+j]:+.3f} ({se[15+j]:.3f}) t={beta[15+j]/se[15+j]:+.2f} | implied probit-scale coef on loss {-beta[15+j]/sig:+.3f} | logistic {b0[15+j]:+.3f} ({s0[15+j]:.3f}) z={b0[15+j]/s0[15+j]:+.2f}")
fit_ = X @ beta
for lo, hi in [(-9, 0.0), (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 9)]:
    mm = (fit_ >= lo) & (fit_ < hi)
    if mm.sum() > 5:
        print(f"   fitted in [{lo},{hi}): n={mm.sum():3d} residual sd={res[mm].std():.3f} loss rate={y[mm].mean():.3f}")
print("  log multiple by loss: mean|loss %.3f sd %.3f ; mean|no loss %.3f sd %.3f" % (lm[y == 1].mean(), lm[y == 1].std(), lm[y == 0].mean(), lm[y == 0].std()))
print("  histogram of log multiple (bin edges -2..2.5 step 0.25):", np.histogram(lm, bins=np.arange(-2.25, 3.01, 0.25))[0])

print()
print("4. SPONSOR persistence: prior resolved record of the same sponsor known at decision time")
spon = d["sponsor"]
per = d["period"]
n = len(spon)
prev_n = np.zeros(n); prev_l = np.zeros(n); prev_res = np.zeros(n)
for i in range(n):
    past = (spon == spon[i]) & (per + 20 <= per[i]) & known
    prev_n[i] = past.sum()
    prev_l[i] = loss[past].sum()
base = 0.31
for k in [2.0, 5.0, 10.0]:
    z_ = (prev_l + k * base) / (prev_n + k) - base
    Xs = np.hstack([YD, np.stack([f[c][m] for c in core], axis=1), z_[m][:, None] * 10])
    bb, ss, ll = logit_fit(Xs, y, prior_prec=np.r_[np.full(15, 1e-3), np.full(len(core) + 1, 1e-6)])
    print(f"   shrunk sponsor past loss rate (pseudo-count {k:.0f}), per 10 points: {bb[-1]:+.3f} ({ss[-1]:.3f}) z={bb[-1]/ss[-1]:+.2f}  (deals with any past record: {int((prev_n[m] > 0).sum())})")
mm = m & (prev_n >= 3)
print("   deals whose sponsor has >=3 resolved past deals: %d; loss rate when past rate >= 0.4: %.3f (n=%d); when past rate < 0.25: %.3f (n=%d)" % (
    mm.sum(), loss[mm & (prev_l / np.maximum(prev_n, 1) >= 0.4)].mean(), (mm & (prev_l / np.maximum(prev_n, 1) >= 0.4)).sum(),
    loss[mm & (prev_l / np.maximum(prev_n, 1) < 0.25)].mean(), (mm & (prev_l / np.maximum(prev_n, 1) < 0.25)).sum()))
# sponsor-level variance: are sponsor loss counts overdispersed relative to binomial given core model?
Xc = np.hstack([YD, np.stack([f[c][m] for c in core], axis=1)])
bc, sc, llc = logit_fit(Xc, y, prior_prec=np.r_[np.full(15, 1e-3), np.full(len(core), 1e-6)])
pc = 1 / (1 + np.exp(-(Xc @ bc)))
sp_m = spon[m]
obs = 0.0; exp_ = 0.0
rng = np.random.default_rng(0)
def disp(yy):
    t = 0.0
    for s_ in np.unique(sp_m):
        k = sp_m == s_
        if k.sum() >= 4:
            t += (yy[k].sum() - pc[k].sum()) ** 2 / (pc[k] * (1 - pc[k])).sum()
    return t
t_obs = disp(y)
sims = np.array([disp((rng.random(len(pc)) < pc).astype(float)) for _ in range(2000)])
print(f"   sponsor overdispersion statistic (sponsors with >=4 resolved deals): observed {t_obs:.1f}; binomial simulation mean {sims.mean():.1f}, 95th pct {np.quantile(sims, 0.95):.1f}, p={float((sims >= t_obs).mean()):.3f}")

print()
print("5. YEAR level: mean sector median multiple, mean entry premium, loss rate")
for yv in range(20):
    k = year == yv
    lr = loss[k & known].mean() if (k & known).any() else float("nan")
    print(f"   year {yv:2d}: mean sector median multiple {d['sector_median_multiple'][k].mean():6.2f}  loss rate {lr:.3f}")
ym = np.array([d["sector_median_multiple"][year == yv].mean() for yv in range(15)])
yl = np.array([loss[(year == yv)].mean() for yv in range(15)])
print("   correlation across 15 years between mean sector median multiple and loss rate: %.3f" % np.corrcoef(ym, yl)[0, 1])
print("   lag-1 autocorrelation of yearly loss rate: %.3f ; lag-5: %.3f" % (np.corrcoef(yl[:-1], yl[1:])[0, 1], np.corrcoef(yl[:-5], yl[5:])[0, 1]))
