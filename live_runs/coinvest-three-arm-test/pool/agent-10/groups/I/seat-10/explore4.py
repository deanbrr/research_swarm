"""Field-note checks, part 2.
(a) Time profile of the core coefficients (log-multiple OLS and logistic), three 5-year blocks.
(b) Raw loss rate by response_days bins.
(c) Sponsor usual level + departure for process cues.
(d) Membership model resolved (years 0-14) vs unresolved (15-19): c-statistic and whole-year shuffle null.
(e) Residual shape of log multiple; year component.
(f) Nested blocks (base / +values / +process / +both): likelihood-ratio statistics with within-year shuffles of loss.
"""
import numpy as np
from feat import load, features, logit_fit, year_dummies

d = load()
f = features(d)
loss = d["loss"].astype(float)
known = ~np.isnan(loss)
year = d["year"]
yrs = np.arange(15)
rng = np.random.default_rng(12345)
core = ["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_lev", "x_prem", "x_gp"]

print("(a) TIME PROFILE of core coefficients")
for label, m in [("years 0-4  ", known & (year <= 4)), ("years 5-9  ", known & (year >= 5) & (year <= 9)), ("years 10-14", known & (year >= 10)),
                 ("years 0-7  ", known & (year <= 7)), ("years 8-14 ", known & (year >= 8))]:
    ys = np.unique(year[m])
    X = np.hstack([year_dummies(year[m], ys), np.stack([f[c][m] for c in core], axis=1)])
    lm = np.log(d["multiple"][m].astype(float))
    beta, *_ = np.linalg.lstsq(X, lm, rcond=None)
    res = lm - X @ beta
    sig = np.sqrt((res ** 2).sum() / (len(lm) - X.shape[1]))
    se = np.sqrt(np.diag(sig ** 2 * np.linalg.inv(X.T @ X)))
    k0 = len(ys)
    print(f"  OLS log multiple {label} n={m.sum():3d}: " + "  ".join(f"{c} {beta[k0+j]:+.3f} ({se[k0+j]:.3f})" for j, c in enumerate(core)))
    b, s, _ = logit_fit(X, loss[m], prior_prec=np.r_[np.full(k0, 1e-3), np.full(len(core), 1e-6)])
    print(f"  logistic loss    {label} n={m.sum():3d}: " + "  ".join(f"{c} {b[k0+j]:+.3f} ({s[k0+j]:.3f})" for j, c in enumerate(core)))
print("  raw loss rate, no request vs request, by 5-year block:")
for lo, hi in [(0, 4), (5, 9), (10, 14)]:
    m = known & (year >= lo) & (year <= hi)
    a = m & (f["f_noreq"] == 1); b_ = m & (f["f_noreq"] == 0)
    print(f"    years {lo}-{hi}: no request {loss[a].mean():.3f} (n={a.sum()})  request {loss[b_].mean():.3f} (n={b_.sum()})")

print()
print("(b) LOSS RATE by response_days")
rd = d["response_days"].astype(float)
for lo, hi in [(1, 2), (3, 4), (5, 6), (7, 9), (10, 14), (15, 24), (25, 99)]:
    m = known & (rd >= lo) & (rd <= hi)
    print(f"    {lo:2d}-{hi:2d} days: n={m.sum():3d} loss={loss[m].mean():.3f} mean log multiple={np.log(d['multiple'][m]).mean():+.3f}")
m = known & np.isnan(rd)
print(f"    no request: n={m.sum():3d} loss={loss[m].mean():.3f} mean log multiple={np.log(d['multiple'][m]).mean():+.3f}")

print()
print("(c) SPONSOR usual level and departure (usual = mean over the sponsor's other deals offered earlier; needs >=2 earlier deals)")
spon = d["sponsor"]; per = d["period"]; n = len(spon)
m = known
YD = year_dummies(year[m], yrs)
lmall = np.log(np.where(known, d["multiple"], 1.0).astype(float))
for c in ["x_synd", "f_noreq", "x_dtd", "x_room", "x_deck", "x_site", "x_gp", "x_resp"]:
    usual = np.full(n, np.nan)
    for i in range(n):
        past = (spon == spon[i]) & (per < per[i])
        if past.sum() >= 2:
            usual[i] = f[c][past].mean()
    ok = m & ~np.isnan(usual)
    dep = f[c] - usual
    ys = np.unique(year[ok])
    X = np.hstack([year_dummies(year[ok], ys), usual[ok][:, None], dep[ok][:, None]])
    b, s, _ = logit_fit(X, loss[ok], prior_prec=np.r_[np.full(len(ys), 1e-3), 1e-6, 1e-6])
    print(f"    {c:8s} n={ok.sum():3d}: usual {b[-2]:+.3f} ({s[-2]:.3f})  departure {b[-1]:+.3f} ({s[-1]:.3f})  sd usual {usual[ok].std():.2f} sd departure {dep[ok].std():.2f}")

print()
print("(d) MEMBERSHIP model: resolved (years 0-14) vs unresolved (years 15-19)")
mem_cues = ["f_noreq", "x_resp", "f_first", "f_roll", "f_growth", "f_margin", "f_conc", "f_tenure", "x_dtd", "x_room", "x_deck", "x_site", "x_synd", "x_board"]
Xm = np.hstack([np.ones((n, 1)), np.stack([f[c] for c in mem_cues], axis=1)])
def cstat(score, lab):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = lab.sum(); n0 = len(lab) - n1
    return (ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def membership_c(target_years):
    lab = np.isin(year, target_years).astype(float)
    b, s, _ = logit_fit(Xm, lab, prior_prec=np.r_[0.0, np.full(len(mem_cues), 1e-3)])
    return cstat(Xm @ b, lab), b, s
c_obs, b_obs, s_obs = membership_c([15, 16, 17, 18, 19])
null = []
for _ in range(400):
    ty = rng.choice(20, size=5, replace=False)
    null.append(membership_c(ty)[0])
null = np.array(null)
print(f"    c-statistic (in-sample) years 15-19 vs 0-14: {c_obs:.3f}; five random whole years: mean {null.mean():.3f}, 95th pct {np.quantile(null, 0.95):.3f}, share >= observed {float((null >= c_obs).mean()):.3f}")
print("    membership coefficients (se): " + "  ".join(f"{c} {b_obs[1+j]:+.2f} ({s_obs[1+j]:.2f})" for j, c in enumerate(mem_cues)))
print("    absence rate resolved vs unresolved: " + "  ".join(f"{c} {f[c][known].mean():.3f}/{f[c][~known].mean():.3f}" for c in ["f_noreq", "f_first", "f_roll", "f_growth", "f_margin", "f_conc", "f_tenure"]))

print()
print("(e) LOG MULTIPLE residual shape (OLS without year dummies, core 8)")
X = np.hstack([np.ones((m.sum(), 1)), np.stack([f[c][m] for c in core], axis=1)])
lm = np.log(d["multiple"][m].astype(float))
beta, *_ = np.linalg.lstsq(X, lm, rcond=None)
res = lm - X @ beta
print(f"    residual sd {res.std():.3f}; quantiles 1/5/25/50/75/95/99 of standardised residual: {np.round(np.quantile(res / res.std(), [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]), 2)} (normal: -2.33 -1.64 -0.67 0 0.67 1.64 2.33)")
ymean = np.array([res[year[m] == yv].mean() for yv in yrs]); ycnt = np.array([(year[m] == yv).sum() for yv in yrs])
within = np.concatenate([res[year[m] == yv] - res[year[m] == yv].mean() for yv in yrs])
s2w = (within ** 2).sum() / (len(res) - 15)
s2y = max(0.0, ymean.var(ddof=1) - (s2w / ycnt).mean())
print(f"    yearly mean residuals: {np.round(ymean, 2)}")
print(f"    within-year sd {np.sqrt(s2w):.3f}; year component sd {np.sqrt(s2y):.3f}")
from scipy import stats
df_, loc_, sc_ = stats.t.fit(within)
print(f"    Student t fit to within-year residuals: df {df_:.2f}, scale {sc_:.3f}")

print()
print("(f) NESTED BLOCKS, logistic with year dummies; LR statistic of each block and its within-year shuffle null")
values = ["x_lev", "x_prem", "x_growth", "x_margin"]
process = ["f_noreq", "x_resp", "x_dtd", "x_room", "x_deck", "x_site", "x_synd", "x_board", "f_roll", "f_growth", "f_margin", "f_conc", "f_tenure"]
y = loss[m]
def ll_of(cols, yy):
    X_ = YD if not cols else np.hstack([YD, np.stack([f[c][m] for c in cols], axis=1)])
    return logit_fit(X_, yy, prior_prec=np.r_[np.full(15, 1e-3), np.full(X_.shape[1] - 15, 1e-4)], iters=30)[2]
def stats_for(yy):
    l0 = ll_of([], yy); lv = ll_of(values, yy); lp = ll_of(process, yy); lb = ll_of(values + process, yy)
    return np.array([2 * (lv - l0), 2 * (lp - l0), 2 * (lb - lv), 2 * (lb - lp)])
obs = stats_for(y)
sims = []
ym_ = year[m]
for _ in range(300):
    yy = y.copy()
    for yv in yrs:
        idx = np.where(ym_ == yv)[0]
        yy[idx] = yy[rng.permutation(idx)]
    sims.append(stats_for(yy))
sims = np.array(sims)
for j, lab in enumerate(["values alone (4 df)", "process alone (13 df)", "process added to values", "values added to process"]):
    print(f"    {lab:26s}: LR {obs[j]:6.2f}; shuffled-within-year mean {sims[:, j].mean():6.2f}, 95th pct {np.quantile(sims[:, j], 0.95):6.2f}, share >= observed {float((sims[:, j] >= obs[j]).mean()):.3f}")
