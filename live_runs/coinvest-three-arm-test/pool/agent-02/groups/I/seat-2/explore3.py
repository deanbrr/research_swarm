"""More data facts on years 0-14: un-noted fields, stability over time, sponsor record, year effect, the multiple.
Coefficients and variance components only; no candidate scores."""
import numpy as np

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
known = ~np.isnan(d["loss"])
y = d["loss"][known]
N = int(known.sum())


def col(name):
    return d[name][known].astype(float)


def logit_fit(X, y, ridge=None, iters=80):
    n, p = X.shape
    b = np.zeros(p)
    R = np.zeros(p) if ridge is None else np.asarray(ridge, float)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ b)))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + np.diag(R)
        g = X.T @ (y - mu) - R * b
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    mu = 1 / (1 + np.exp(-(X @ b)))
    W = mu * (1 - mu)
    H = X.T @ (X * W[:, None]) + np.diag(R)
    cov = np.linalg.inv(H)
    ll = float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))
    return b, np.sqrt(np.diag(cov)), ll, mu


def show(names, X, label, yy=None):
    yy = y if yy is None else yy
    b, se, ll, mu = logit_fit(X, yy)
    print(f"-- {label}: n={len(yy)} loglik={ll:.2f}")
    for i, nm in enumerate(names):
        print(f"   {nm:28s} b={b[i]:+.3f} se={se[i]:.3f} z={b[i]/se[i]:+.2f}")
    return b, se, ll


year = col("year")
period = col("period")
ones = np.ones(N)
rd = col("response_days")
rd_miss = np.isnan(rd).astype(float)
rd_log = np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
syn = np.log2(col("syndicate_breadth") / 2.0)
q = col("sponsor_prior_quartile")
q_miss = np.isnan(q).astype(float)
q_lin = np.where(np.isnan(q), 0.5, (np.where(np.isnan(q), 1.0, q) - 1.0) / 3.0)  # missing coded at the middle
lev = col("leverage") - 5.0
sec = col("sector")
cyc = np.isin(sec, [1, 4, 6]).astype(float)
rel = np.log(col("entry_multiple") / col("sector_median_multiple")) / np.log(1.25)
gp = np.log2(col("gp_commitment") / 2.0)
dtf = col("deal_to_fund_ratio")
dtf_h = np.clip(dtf - 0.10, 0, 0.10) / 0.05

core_names = ["const", "resp log2", "resp missing", "synd log2", "quartile lin", "q missing(vs mid)", "lev in cyc", "relprice", "gp log2"]
Xc = np.c_[ones, rd_log, rd_miss, syn, q_lin, q_miss, lev * cyc, rel, gp]
bc, sec_, llc = show(core_names, Xc, "core model (8 terms)")

print()
print("== un-noted fields, each added alone to the core model (z of the added term; LR for factors) ==")


def std(x):
    return (x - np.nanmean(x)) / np.nanstd(x)


def add_one(name, x):
    X = np.c_[Xc, x]
    b, se, ll, _ = logit_fit(X, y)
    k = X.shape[1] - Xc.shape[1]
    zs = " ".join(f"{b[-k+i]/se[-k+i]:+.2f}" for i in range(k))
    print(f"   {name:34s} LR={2*(ll-llc):6.2f} df={k} b={' '.join(f'{v:+.3f}' for v in b[-k:])} z={zs}")


def with_missing(name):
    x = col(name)
    m = np.isnan(x).astype(float)
    xs = np.where(np.isnan(x), 0.0, (x - np.nanmean(x)) / np.nanstd(x))
    return np.c_[xs, m]


add_one("sector dummies (vs 0)", np.c_[[(sec == s).astype(float) for s in range(1, 8)]].T)
add_one("cyc main effect", cyc)
add_one("sector 0 software", (sec == 0).astype(float))
add_one("sector 3 business services", (sec == 3).astype(float))
add_one("region dummies", np.c_[(col("region") == 1), (col("region") == 2)].astype(float))
add_one("fee_terms dummies", np.c_[(col("fee_terms") == 1), (col("fee_terms") == 2)].astype(float))
add_one("auction_rounds linear", col("auction_rounds") - 2)
add_one("advisor_tier linear", col("advisor_tier") - 2)
add_one("board_seats linear", col("board_seats"))
add_one("site_visits linear", col("site_visits"))
add_one("log data_room_size (std)", std(np.log(col("data_room_size"))))
add_one("deck_pages (std)", std(col("deck_pages")))
add_one("log company_age (std)", std(np.log(col("company_age"))))
add_one("log employees (std)", std(np.log(col("employees"))))
add_one("revenue_growth (std, missing)", with_missing("revenue_growth"))
add_one("ebitda_margin (std, missing)", with_missing("ebitda_margin"))
add_one("customer_conc (std, missing)", with_missing("customer_concentration"))
add_one("ceo_tenure (std, missing)", with_missing("ceo_tenure"))
add_one("mgmt rollover (std, missing)", with_missing("management_rollover"))
add_one("days_to_decide halvings", -np.log2(col("days_to_decide") / 15.0))
add_one("fund share hinge", dtf_h)
add_one("log fund share (std)", std(np.log(dtf)))
add_one("lev in rest", lev * (1 - cyc))
add_one("log smm (std)", std(np.log(col("sector_median_multiple"))))
add_one("log entry multiple (std)", std(np.log(col("entry_multiple"))))
add_one("debt to value (std)", std(col("leverage") / col("entry_multiple")))
add_one("quarter linear", col("quarter") - 2.5)
add_one("year linear", (year - 7) / 7)
add_one("q1 top dummy", (q == 1).astype(float))
add_one("q4 bottom dummy", (q == 4).astype(float))
add_one("synd >= 6 dummy", (col("syndicate_breadth") >= 6).astype(float))
add_one("resp log2 squared", rd_log ** 2)
add_one("gp log2 squared", gp ** 2)
add_one("relprice squared", rel ** 2)
add_one("relprice positive part", np.maximum(rel, 0))

print()
print("== stability: core model on years 0-7 and 8-14 ==")
for lo, hi in [(0, 7), (8, 14), (0, 4), (5, 9), (10, 14)]:
    m = (year >= lo) & (year <= hi)
    b, se, ll, _ = logit_fit(Xc[m], y[m], ridge=np.r_[0, np.full(Xc.shape[1] - 1, 1e-6)])
    print(f"   years {lo:2d}-{hi:2d} n={int(m.sum())}: " + " | ".join(f"{nm.split()[0]}{'' if len(nm.split())<2 else '_'+nm.split()[1]} {b[i]:+.2f}({se[i]:.2f})" for i, nm in enumerate(core_names)))

print()
print("== year effect: residual by year under the core model ==")
b, se, ll, mu = logit_fit(Xc, y)
res = []
for yv in range(15):
    m = year == yv
    o, e = y[m].sum(), mu[m].sum()
    v = (mu[m] * (1 - mu[m])).sum()
    res.append((o - e) / np.sqrt(v))
    print(f"   year {yv:2d} n={int(m.sum())} observed={int(o)} expected={e:.1f} z={(o-e)/np.sqrt(v):+.2f} mean lev={col('leverage')[m].mean():.2f} mean smm={col('sector_median_multiple')[m].mean():.2f}")
res = np.array(res)
print("   sum z^2 =", round(float((res ** 2).sum()), 2), "on 15 years (expected about 15 - a few if no year effect)")
print("   lag-1 autocorrelation of yearly z:", round(float(np.corrcoef(res[:-1], res[1:])[0, 1]), 3))
ym_lev = np.array([col("leverage")[year == yv].mean() for yv in range(15)])
ym_smm = np.array([col("sector_median_multiple")[year == yv].mean() for yv in range(15)])
ym_em = np.array([col("entry_multiple")[year == yv].mean() for yv in range(15)])
print("   corr(yearly z, year mean leverage) =", round(float(np.corrcoef(res, ym_lev)[0, 1]), 3))
print("   corr(yearly z, year mean sector multiple) =", round(float(np.corrcoef(res, ym_smm)[0, 1]), 3))
print("   corr(yearly z, year mean entry multiple) =", round(float(np.corrcoef(res, ym_em)[0, 1]), 3))
# by quarter-of-outcome clustering
print("   year random effect (logit scale) by profile likelihood over tau:")
from scipy.special import expit
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(30)
gh_w = gh_w / gh_w.sum()
eta = Xc @ b
for tau in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
    tot = 0.0
    for yv in range(15):
        m = year == yv
        p = expit(eta[m][:, None] + tau * gh_x[None, :])
        lk = np.prod(np.where(y[m][:, None] == 1, p, 1 - p), axis=0)
        tot += np.log((lk * gh_w).sum())
    print(f"      tau={tau:.1f} marginal loglik (core coefficients held) = {tot:.2f}")

print()
print("== sponsor record known at decision time (outcome known 20 quarters after the deal) ==")
sp = col("sponsor")
allsp = d["sponsor"]
allper = d["period"]
allloss = d["loss"]
allmult = d["multiple"]
alladd = d["add_ons"]
pk = np.zeros(N); pl = np.zeros(N); padd = np.zeros(N); plm = np.zeros(N); pn_off = np.zeros(N)
idx = np.where(known)[0]
for j, i in enumerate(idx):
    m = (allsp == allsp[i]) & (allper <= allper[i] - 20)
    pk[j] = m.sum()
    pl[j] = allloss[m].sum()
    padd[j] = alladd[m].sum()
    plm[j] = np.log(allmult[m]).sum()
    pn_off[j] = ((allsp == allsp[i]) & (allper < allper[i])).sum()
print("   deals with at least 1 known sponsor outcome at decision:", int((pk > 0).sum()), "of", N, "; with >=3:", int((pk >= 3).sum()), "; mean count when >0:", round(float(pk[pk > 0].mean()), 2))
base = 0.31
for K in [4, 8, 16, 24, 48]:
    sr = (pl + K * base) / (pk + K) - base           # shrunk excess loss rate of the sponsor
    X = np.c_[Xc, sr * 10]
    bb, ss, ll, _ = logit_fit(X, y)
    print(f"   shrunk sponsor loss rate (prior weight {K:2d}), per 10 points: b={bb[-1]:+.3f} se={ss[-1]:.3f} z={bb[-1]/ss[-1]:+.2f} LR={2*(ll-llc):.2f}")
# residual-based sponsor record: sum of (loss - model p) over known past deals
resid_all = np.full(len(allloss), np.nan)
resid_all[idx] = y - mu
pr = np.zeros(N)
for j, i in enumerate(idx):
    m = (allsp == allsp[i]) & (allper <= allper[i] - 20)
    pr[j] = np.nansum(resid_all[m])
for K in [4, 8, 16, 24]:
    X = np.c_[Xc, pr / (pk + K) * 10]
    bb, ss, ll, _ = logit_fit(X, y)
    print(f"   shrunk sponsor RESIDUAL record (prior weight {K:2d}), per 10 points: b={bb[-1]:+.3f} se={ss[-1]:.3f} z={bb[-1]/ss[-1]:+.2f} LR={2*(ll-llc):.2f}")
X = np.c_[Xc, np.log1p(pn_off)]
bb, ss, ll, _ = logit_fit(X, y)
print(f"   log(1 + sponsor's earlier offers): b={bb[-1]:+.3f} se={ss[-1]:.3f} z={bb[-1]/ss[-1]:+.2f}")
ma = np.where(pk > 0, padd / np.maximum(pk, 1), np.nan)
X = np.c_[Xc, np.where(pk > 0, (padd + 4 * 2.0) / (pk + 4) - 2.0, 0.0)]
bb, ss, ll, _ = logit_fit(X, y)
print(f"   sponsor's past mean add-ons (shrunk, weight 4): b={bb[-1]:+.3f} se={ss[-1]:.3f} z={bb[-1]/ss[-1]:+.2f}")
X = np.c_[Xc, np.where(pk > 0, plm / (pk + 4), 0.0)]
bb, ss, ll, _ = logit_fit(X, y)
print(f"   sponsor's past mean log multiple (shrunk, weight 4): b={bb[-1]:+.3f} se={ss[-1]:.3f} z={bb[-1]/ss[-1]:+.2f}")

# split-half: sponsor loss rate years 0-9 vs years 10-14
print("   sponsor loss rate years 0-9 against years 10-14 (sponsors with >=3 known deals in each):")
a, bb2, w = [], [], []
for s in np.unique(sp):
    m1 = (sp == s) & (year <= 9)
    m2 = (sp == s) & (year >= 10)
    if m1.sum() >= 3 and m2.sum() >= 3:
        a.append(y[m1].mean()); bb2.append(y[m2].mean()); w.append(min(m1.sum(), m2.sum()))
print("     sponsors:", len(a), "corr:", round(float(np.corrcoef(a, bb2)[0, 1]), 3) if len(a) > 2 else None)
# between-sponsor variance beyond binomial (using core model p)
tot_z2, cnt = 0.0, 0
for s in np.unique(sp):
    m = sp == s
    if m.sum() >= 3:
        v = (mu[m] * (1 - mu[m])).sum()
        tot_z2 += (y[m].sum() - mu[m].sum()) ** 2 / v
        cnt += 1
print(f"     sponsors with >=3 deals: {cnt}; sum of squared standardised residual totals = {tot_z2:.1f} (about {cnt} if no sponsor effect)")

print()
print("== the multiple ==")
mult = col("multiple")
lm = np.log(mult)
print("   log multiple: mean", round(float(lm.mean()), 3), "sd", round(float(lm.std()), 3), "skew", round(float(((lm - lm.mean()) ** 3).mean() / lm.std() ** 3), 3),
      "quantiles 5/25/50/75/95:", np.round(np.quantile(lm, [0.05, 0.25, 0.5, 0.75, 0.95]), 3))
for nm, mm in [("losses", y == 1), ("non-losses", y == 0)]:
    Xm = Xc[mm]
    coef, *_ = np.linalg.lstsq(Xm, lm[mm], rcond=None)
    r = lm[mm] - Xm @ coef
    s2 = r.var() * mm.sum() / (mm.sum() - Xm.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(Xm.T @ Xm)) * s2)
    print(f"   OLS of log multiple within {nm} (n={int(mm.sum())}): " + " | ".join(f"{core_names[i].split()[0]} t={coef[i]/se[i]:+.2f}" for i in range(1, len(core_names))))
coef, *_ = np.linalg.lstsq(Xc, lm, rcond=None)
r = lm - Xc @ coef
s2 = r.var() * N / (N - Xc.shape[1])
se = np.sqrt(np.diag(np.linalg.inv(Xc.T @ Xc)) * s2)
print("   OLS of log multiple on core, all: " + " | ".join(f"{core_names[i]} b={coef[i]:+.3f} t={coef[i]/se[i]:+.2f}" for i in range(len(core_names))))
print("   residual sd", round(float(np.sqrt(s2)), 3), "; implied probit-style loss index = -(x'b)/sd; R2 =", round(float(1 - r.var() / lm.var()), 3))
