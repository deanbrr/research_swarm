"""Location-scale structure of log multiple: what moves the mean, what moves the spread; variance components."""
import numpy as np
from scipy import stats

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
loss = d["loss"]
known = ~np.isnan(loss)
n = int(known.sum())
lm = np.log(d["multiple"][known])
yr = d["year"][known]
sp = d["sponsor"][known]

rd = d["response_days"]
q = d["sponsor_prior_quartile"]
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)


def nz(v, fill):
    return np.where(np.isnan(v), fill, v)


F = {
    "resp_log2": np.where(np.isnan(rd), 0.0, np.log2(nz(rd, 6.0) / 6.0)),
    "no_request": np.isnan(rd).astype(float),
    "synd_log2": np.log2(d["syndicate_breadth"] / 2.0),
    "quart_01": np.where(np.isnan(q), 0.0, (nz(q, 1.0) - 1.0) / 3.0),
    "first_time": np.isnan(q).astype(float),
    "lev": d["leverage"] - 5.0,
    "lev_cyc": (d["leverage"] - 5.0) * cyc,
    "prem": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "roll10": np.where(np.isnan(d["management_rollover"]), 0.0, (nz(d["management_rollover"], 35.0) - 35.0) / 10.0),
    "dtd_halv": -np.log2(d["days_to_decide"] / 15.0),
    "dtf_hinge": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0.0, 2.0),
    "gp_log2": np.log2(d["gp_commitment"] / 2.0),
    "secmed": (d["sector_median_multiple"] - 11.0) / 1.5,
    "fee": d["fee_terms"] - 1.0,
    "auction": d["auction_rounds"] - 2.0,
    "advisor": d["advisor_tier"] - 2.0,
    "dataroom_log": np.log(d["data_room_size"] / 630.0),
    "deck": (d["deck_pages"] - 63.0) / 20.0,
    "site": d["site_visits"] - 1.0,
    "board": d["board_seats"] - 1.0,
    "growth": np.where(np.isnan(d["revenue_growth"]), 0.0, (nz(d["revenue_growth"], 7.5) - 7.5) / 10.0),
    "growth_miss": np.isnan(d["revenue_growth"]).astype(float),
    "margin": np.where(np.isnan(d["ebitda_margin"]), 0.0, (nz(d["ebitda_margin"], 21.75) - 21.75) / 8.0),
    "margin_miss": np.isnan(d["ebitda_margin"]).astype(float),
    "conc_log": np.where(np.isnan(d["customer_concentration"]), 0.0, np.log(nz(d["customer_concentration"], 14.0) / 14.0)),
    "conc_miss": np.isnan(d["customer_concentration"]).astype(float),
    "tenure_log": np.where(np.isnan(d["ceo_tenure"]), 0.0, np.log(nz(d["ceo_tenure"], 6.1) / 6.1)),
    "tenure_miss": np.isnan(d["ceo_tenure"]).astype(float),
    "roll_miss": np.isnan(d["management_rollover"]).astype(float),
    "age_log": np.log(d["company_age"] / 22.0),
    "emp_log": np.log(d["employees"] / 870.0),
    "region1": (d["region"] == 1).astype(float),
    "region2": (d["region"] == 2).astype(float),
}
for s in range(1, 8):
    F[f"sector{s}"] = (d["sector"] == s).astype(float)
names = list(F)


def ols(X, yv):
    b, *_ = np.linalg.lstsq(X, yv, rcond=None)
    res = yv - X @ b
    s2 = res @ res / (len(yv) - X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s2)
    return b, se, res


# year dummies absorb the vintage shock
Yd = np.column_stack([(yr == y).astype(float) for y in range(15)])
X = np.column_stack([Yd] + [F[k][known] for k in names])
b, se, res = ols(X, lm)
print("== OLS of log multiple on all features + year dummies (n=%d): coefficient, se, z" % n)
for i, nm in enumerate(names):
    j = 15 + i
    flag = " *" if abs(b[j] / se[j]) > 2 else ""
    print(f"{nm:13s} {b[j]:+.3f} ({se[j]:.3f}) z={b[j]/se[j]:+.2f}{flag}")
print("residual sd %.3f" % res.std(ddof=X.shape[1]))
print("residual skew %.3f exkurt %.3f" % (stats.skew(res), stats.kurtosis(res)))

# spread: regress log(res^2) on features (Harvey) -- coefficient = effect on log variance
z = np.log(res ** 2 + 1e-4)
Xs = np.column_stack([np.ones(n)] + [F[k][known] for k in names])
bs, ses, _ = ols(Xs, z)
print("\n== spread model: OLS of log(res^2) on features: coefficient (on log variance), se, z")
for i, nm in enumerate(["const"] + names):
    flag = " *" if abs(bs[i] / ses[i]) > 2 and i > 0 else ""
    print(f"{nm:13s} {bs[i]:+.3f} ({ses[i]:.3f}) z={bs[i]/ses[i]:+.2f}{flag}")

# abs residual by leverage quintile, by sector, by cyclical
print("\n== residual sd by group")
lev = d["leverage"][known]
qs = np.quantile(lev, [0, .2, .4, .6, .8, 1])
for i in range(5):
    r = (lev >= qs[i]) & ((lev < qs[i + 1]) if i < 4 else (lev <= qs[i + 1]))
    print(f"leverage [{qs[i]:.1f},{qs[i+1]:.1f}) n={r.sum()} sd={res[r].std():.3f} mean={res[r].mean():+.3f}")
for s in range(8):
    r = d["sector"][known] == s
    print(f"sector {s} n={r.sum()} resid sd={res[r].std():.3f}  raw sd={lm[r].std():.3f} raw mean={lm[r].mean():+.3f} loss rate={loss[known][r].mean():.3f}")
for c in (0, 1):
    r = cyc[known] == c
    for lo, hi in ((0, 4.5), (4.5, 5.5), (5.5, 10)):
        rr = r & (lev >= lo) & (lev < hi)
        print(f"cyc={c} leverage [{lo},{hi}) n={rr.sum()} raw mean={lm[rr].mean():+.3f} raw sd={lm[rr].std():.3f} loss rate={loss[known][rr].mean():.3f}")

# variance components: sponsor random effect on residuals (method of moments, one-way)
u, c = np.unique(sp, return_counts=True)
gm = np.array([res[sp == s].mean() for s in u])
ssb = (c * (gm - res.mean()) ** 2).sum()
ssw = sum(((res[sp == s] - res[sp == s].mean()) ** 2).sum() for s in u)
k = len(u)
msb, msw = ssb / (k - 1), ssw / (n - k)
n0 = (n - (c ** 2).sum() / n) / (k - 1)
print("\n== sponsor variance component on residuals: F=%.2f p=%.4g within sd=%.3f between-sponsor sd=%.3f" % (
    msb / msw, 1 - stats.f.cdf(msb / msw, k - 1, n - k), np.sqrt(msw), np.sqrt(max(0.0, (msb - msw) / n0))))
# without sponsor-level covariates
names_ns = [k_ for k_ in names if k_ not in ("quart_01", "first_time", "gp_log2")]
X2 = np.column_stack([Yd] + [F[k_][known] for k_ in names_ns])
_, _, res2 = ols(X2, lm)
gm2 = np.array([res2[sp == s].mean() for s in u])
ssb2 = (c * (gm2 - res2.mean()) ** 2).sum()
ssw2 = sum(((res2[sp == s] - res2[sp == s].mean()) ** 2).sum() for s in u)
msb2, msw2 = ssb2 / (k - 1), ssw2 / (n - k)
print("   without quartile/first-time/gp in the mean: F=%.2f between-sponsor sd=%.3f" % (msb2 / msw2, np.sqrt(max(0.0, (msb2 - msw2) / n0))))
# temporal persistence of sponsor residual: earlier known outcomes -> later
per = d["period"][known]
pm = np.full(n, np.nan)
pn = np.zeros(n)
for i in range(n):
    r = (sp == sp[i]) & (per + 20 <= per[i])
    if r.any():
        pm[i] = res[r].mean()
        pn[i] = r.sum()
for mn in (1, 3, 5):
    ok = pn >= mn
    cc = np.corrcoef(res[ok], pm[ok])[0, 1]
    print(f"   prior sponsor residual mean (>= {mn} earlier known outcomes) vs own residual: n={ok.sum()} corr={cc:+.3f} (se about {1/np.sqrt(ok.sum()):.3f})")
# same-year sponsor clustering? (deals of the same sponsor in the same year)
pm_all = np.full(n, np.nan)
for i in range(n):
    r = (sp == sp[i]) & (np.arange(n) != i)
    if r.any():
        pm_all[i] = res[r].mean()
ok = ~np.isnan(pm_all)
print(f"   leave-one-out sponsor residual mean vs own residual: n={ok.sum()} corr={np.corrcoef(res[ok], pm_all[ok])[0,1]:+.3f}")
