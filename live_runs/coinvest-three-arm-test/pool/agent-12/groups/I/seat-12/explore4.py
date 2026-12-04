import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
known = ~np.isnan(d["loss"])
y = d["loss"][known]
N = known.sum()
lm = np.log(d["multiple"][known])


def nz(v, fill=0.0):
    v = np.asarray(v, float).copy()
    v[np.isnan(v)] = fill
    return v


f = {}
rd = d["response_days"].astype(float)
f["lrd"] = nz(np.log2(rd / 6.0))
f["rd_miss"] = np.isnan(rd).astype(float)
f["lsb"] = np.log2(d["syndicate_breadth"] / 2.0)
q = d["sponsor_prior_quartile"].astype(float)
f["spq"] = nz((q - 1) / 3.0, 0.5)
f["first"] = np.isnan(q).astype(float)
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
f["lev_cyc"] = (d["leverage"] - 5.0) * cyc
f["lev_non"] = (d["leverage"] - 5.0) * (1 - cyc)
f["prem"] = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25)
f["lgp"] = np.log2(d["gp_commitment"] / 2.07)
names = list(f)
X = np.column_stack([np.ones(N)] + [f[k][known] for k in names])


def ols(X, t):
    b, *_ = np.linalg.lstsq(X, t, rcond=None)
    r = t - X @ b
    s2 = (r ** 2).sum() / (len(t) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return b, np.sqrt(np.diag(cov)), r


b0, s0, r0 = ols(X, lm)
extra = {}
extra["ldd"] = -np.log2(d["days_to_decide"] / 15.0)
extra["dfr_hinge"] = np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2)
extra["dfr_hinge_open"] = np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, None)
extra["dfr_lin"] = d["deal_to_fund_ratio"] * 10
extra["dfr_log"] = np.log(d["deal_to_fund_ratio"] / 0.059)
r = d["management_rollover"].astype(float)
extra["roll"] = nz((r - 34.0) / 10.0)
extra["roll_miss"] = np.isnan(r).astype(float)
g = d["revenue_growth"].astype(float)
extra["growth"] = nz((g - 7.5) / 10.0)
extra["growth_miss"] = np.isnan(g).astype(float)
m_ = d["ebitda_margin"].astype(float)
extra["margin"] = nz((m_ - 21.75) / 10.0)
extra["margin_miss"] = np.isnan(m_).astype(float)
c = d["customer_concentration"].astype(float)
extra["conc"] = nz((c - 14.0) / 10.0)
extra["conc_miss"] = np.isnan(c).astype(float)
t = d["ceo_tenure"].astype(float)
extra["tenure"] = nz(np.log(t / 6.1))
extra["tenure_miss"] = np.isnan(t).astype(float)
extra["log_age"] = np.log(d["company_age"] / 22.0)
extra["log_emp"] = np.log(d["employees"] / 871.0)
extra["log_room"] = np.log(d["data_room_size"] / 631.0)
extra["deck"] = (d["deck_pages"] - 63.0) / 20.0
extra["visits"] = d["site_visits"].astype(float)
extra["board"] = d["board_seats"].astype(float)
extra["fee"] = d["fee_terms"].astype(float)
extra["fee1"] = (d["fee_terms"] == 1).astype(float)
extra["auction"] = d["auction_rounds"].astype(float)
extra["advisor"] = d["advisor_tier"].astype(float)
extra["region1"] = (d["region"] == 1).astype(float)
extra["region2"] = (d["region"] == 2).astype(float)
extra["year"] = (d["year"] - 7.0) / 7.0
extra["log_mult"] = np.log(d["entry_multiple"] / 11.0)
extra["lev_sq"] = (d["leverage"] - 5.0) ** 2
for s in range(8):
    extra["sector%d" % s] = (d["sector"] == s).astype(float)
print("OLS on log multiple: add one feature to core; coef, se, t, implied logit coef (-2.52*b)")
for k, v in extra.items():
    b1, s1, _ = ols(np.column_stack([X, v[known]]), lm)
    print("  %-14s %8.3f %8.3f t=%6.2f implied=%7.3f" % (k, b1[-1], s1[-1], b1[-1] / s1[-1], -2.52 * b1[-1]))

# sector block F-test in OLS
Xs = np.column_stack([X] + [extra["sector%d" % s][known] for s in range(1, 8)])
_, _, rs = ols(Xs, lm)
F = ((r0 ** 2).sum() - (rs ** 2).sum()) / 7 / ((rs ** 2).sum() / (N - Xs.shape[1]))
from scipy.stats import f as fdist
print("sector block F=%.2f p=%.4f" % (F, fdist.sf(F, 7, N - Xs.shape[1])))

# year effects in OLS residuals
yr = d["year"][known]
print("\nyear means of OLS residual (log multiple), n, and mean sector-median multiple of the year")
ym = []
sm = []
for yv in range(15):
    m = yr == yv
    ym.append(r0[m].mean()); sm.append(d["sector_median_multiple"][known][m].mean())
    print("  year %2d n=%d resid mean %+.3f (se %.3f) secmed %.2f" % (yv, m.sum(), ym[-1], r0[m].std() / np.sqrt(m.sum()), sm[-1]))
ym = np.array(ym); sm = np.array(sm)
print("  var of year means %.4f vs expected from noise %.4f" % (ym.var(), (0.655 ** 2) / 38))
print("  corr(year resid mean, year secmed) = %.3f; lag1 autocorr of year means %.3f" % (np.corrcoef(ym, sm)[0, 1], np.corrcoef(ym[:-1], ym[1:])[0, 1]))
for lag in range(1, 8):
    print("    lag %d autocorr %.3f" % (lag, np.corrcoef(ym[:-lag], ym[lag:])[0, 1]))
print("  secmed by year over all 20 years:", " ".join("%.2f" % d["sector_median_multiple"][d["year"] == yv].mean() for yv in range(20)))

# sponsor: counts and residual
sp = d["sponsor"][known]
us, cnt = np.unique(sp, return_counts=True)
print("\nsponsor deal counts (known): top 10:", sorted(cnt)[-10:])
big = us[cnt >= 10]
for s in big:
    m = sp == s
    print("  sponsor %d n=%d loss rate %.3f mean resid logmult %+.3f (se %.3f)" % (s, m.sum(), y[m].mean(), r0[m].mean(), 0.655 / np.sqrt(m.sum())))
# anova of OLS residual by sponsor
ss_b = sum(cnt[i] * r0[sp == s].mean() ** 2 for i, s in enumerate(us))
print("  between-sponsor SS %.2f on %d df -> MS %.3f vs residual var %.3f" % (ss_b, len(us), ss_b / len(us), r0.var()))
a = []; bb = []
for s in us:
    idx = np.where(sp == s)[0]
    if len(idx) >= 4:
        h = len(idx) // 2
        a.append(r0[idx[:h]].mean()); bb.append(r0[idx[h:]].mean())
print("  split-half corr of sponsor mean OLS residual: %.3f (n=%d)" % (np.corrcoef(a, bb)[0, 1], len(a)))

# add_ons: does a sponsor's past add-on mean predict the residual of later deals?
ao = d["add_ons"][known]
per = d["period"][known]
past_ao = np.full(N, np.nan); past_res = np.full(N, np.nan); past_n = np.zeros(N)
for i in range(N):
    m = (sp == sp[i]) & (per + 20 <= per[i])
    if m.sum() >= 2:
        past_ao[i] = ao[m].mean(); past_res[i] = r0[m].mean(); past_n[i] = m.sum()
ok = ~np.isnan(past_ao)
print("\ndeals with >=2 resolved earlier deals of same sponsor: %d" % ok.sum())
print("  corr(past sponsor add-on mean, own residual) = %.3f; corr(past sponsor residual mean, own residual) = %.3f" % (np.corrcoef(past_ao[ok], r0[ok])[0, 1], np.corrcoef(past_res[ok], r0[ok])[0, 1]))
print("  corr(past sponsor loss-resid..) using loss: corr(past_res, loss) = %.3f" % np.corrcoef(past_res[ok], y[ok])[0, 1])

# quartile transitions
print("\nspq by sponsor examples (first 12 sponsors with changes):")
k = 0
for s in np.unique(d["sponsor"]):
    m = d["sponsor"] == s
    v = d["sponsor_prior_quartile"][m]
    if len(np.unique(v[~np.isnan(v)])) > 1 or (np.isnan(v).any() and (~np.isnan(v)).any()):
        print("  sponsor %d:" % s, " ".join("y%d:%s" % (yy, "nan" if np.isnan(vv) else "%d" % vv) for yy, vv in zip(d["year"][m], v)))
        k += 1
        if k >= 12:
            break
