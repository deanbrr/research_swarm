"""Data audit 2: joint logit fit of the note signals; non-note signals one by one (with note signals
as controls); correlations among signals on all 773 deals; sponsor and year structure."""
import sys
import numpy as np
from scipy.optimize import minimize

D = np.load(sys.argv[1])
d = {k: D[k] for k in D.files}
known = ~np.isnan(d["loss"])
y = d["loss"]


def logit_fit(X, yy, l2=0.0):
    X1 = np.column_stack([np.ones(len(yy)), X])
    p = X1.shape[1]

    def nll(b):
        z = X1 @ b
        return np.sum(np.logaddexp(0, z) - yy * z) + 0.5 * l2 * np.sum(b[1:] ** 2)

    def grad(b):
        z = X1 @ b
        pr = 1 / (1 + np.exp(-z))
        g = X1.T @ (pr - yy)
        g[1:] += l2 * b[1:]
        return g

    r = minimize(nll, np.zeros(p), jac=grad, method="BFGS")
    b = r.x
    pr = 1 / (1 + np.exp(-(X1 @ b)))
    H = (X1 * (pr * (1 - pr))[:, None]).T @ X1 + l2 * np.diag([0] + [1] * (p - 1))
    se = np.sqrt(np.abs(np.diag(np.linalg.pinv(H))))
    return b, se, -nll(b)


def nz(x, fill=0.0):
    return np.where(np.isnan(x), fill, x)


rd = d["response_days"]
asked = ~np.isnan(rd)
q = d["sponsor_prior_quartile"]
has = ~np.isnan(q)
roll = d["management_rollover"]
F = {
    "N01 log2(resp/6)*asked": np.where(asked, np.log2(nz(rd, 6.0) / 6.0), 0.0),
    "N02 log2(synd/2)": np.log2(d["syndicate_breadth"] / 2.0),
    "N03 (q-1)/3*has": np.where(has, (nz(q, 1.0) - 1.0) / 3.0, 0.0),
    "N04 first-time": (~has).astype(float),
    "N05 leverage": d["leverage"] - 5.0,
    "N07 log(prem)/log1.25": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "N08 rollover/10 (nan->mean)": nz(roll, np.nanmean(roll)) / 10.0,
    "N09 no request": (~asked).astype(float),
    "N10 -log2(days/15)": -np.log2(d["days_to_decide"] / 15.0),
    "N11 clip(ratio)": (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05,
    "N12 log2(gp/2)": np.log2(d["gp_commitment"] / 2.0),
}
names = list(F)
X = np.column_stack([F[k] for k in names])
NOTE = [np.log(1.5), np.log(2.5), np.log(2.2), np.log(0.7), np.log(1.5), np.log(1.4), np.log(0.8), np.log(0.65),
        np.log(1.4), np.log(1.6), np.log(0.45)]

print("== joint logit of the 11 note signals, 570 outcomes: slope (se) z | note")
b, se, ll = logit_fit(X[known], y[known])
b0, se0, ll0 = logit_fit(np.zeros((int(known.sum()), 0)), y[known])
print("loglik null %.2f  joint %.2f  (2*diff %.2f on %d df)" % (ll0, ll, 2 * (ll - ll0), X.shape[1]))
for i, k in enumerate(names):
    print("%-28s b %+.3f (%.3f) z %+.2f | note %+.3f" % (k, b[i + 1], se[i + 1], b[i + 1] / se[i + 1], NOTE[i]))
for nm, msk in (("yrs 0-7", known & (d["year"] <= 7)), ("yrs 8-14", known & (d["year"] >= 8))):
    bb, ss, _ = logit_fit(X[msk], y[msk])
    print(nm, " ".join("%s %+.2f(%.2f)" % (k[:3], bb[i + 1], ss[i + 1]) for i, k in enumerate(names)))

print("\n== correlations among note signals, all 773 deals (|r| >= 0.10 shown)")
C = np.corrcoef(X.T)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        if abs(C[i, j]) >= 0.10:
            print("  %s ~ %s : %+.3f" % (names[i][:3], names[j][:3], C[i, j]))

print("\n== other decision-time fields, added one at a time to the joint note model: slope (se) z, LR chi2")
other = {
    "fee_terms": d["fee_terms"].astype(float),
    "auction_rounds": d["auction_rounds"].astype(float),
    "advisor_tier": d["advisor_tier"].astype(float),
    "log data_room_size": np.log(d["data_room_size"].astype(float)),
    "deck_pages/10": d["deck_pages"] / 10.0,
    "site_visits": d["site_visits"].astype(float),
    "board_seats": d["board_seats"].astype(float),
    "revenue_growth (nan->mean)": nz(d["revenue_growth"], np.nanmean(d["revenue_growth"])),
    "revenue_growth missing": np.isnan(d["revenue_growth"]).astype(float),
    "ebitda_margin (nan->mean)": nz(d["ebitda_margin"], np.nanmean(d["ebitda_margin"])),
    "ebitda_margin missing": np.isnan(d["ebitda_margin"]).astype(float),
    "cust_conc (nan->mean)": nz(d["customer_concentration"], np.nanmean(d["customer_concentration"])),
    "cust_conc missing": np.isnan(d["customer_concentration"]).astype(float),
    "ceo_tenure (nan->mean)": nz(d["ceo_tenure"], np.nanmean(d["ceo_tenure"])),
    "ceo_tenure missing": np.isnan(d["ceo_tenure"]).astype(float),
    "rollover missing": np.isnan(roll).astype(float),
    "log company_age": np.log(d["company_age"].astype(float)),
    "log employees": np.log(d["employees"].astype(float)),
    "region==1": (d["region"] == 1).astype(float),
    "region==2": (d["region"] == 2).astype(float),
    "log entry_multiple": np.log(d["entry_multiple"]),
    "log sector_median_multiple": np.log(d["sector_median_multiple"]),
    "deal_to_fund_ratio (linear)": d["deal_to_fund_ratio"] * 10,
    "leverage x sectors146": (d["leverage"] - 5.0) * np.isin(d["sector"], [1, 4, 6]),
    "sectors146": np.isin(d["sector"], [1, 4, 6]).astype(float),
    "quarter": d["quarter"].astype(float),
    "year": d["year"].astype(float),
}
for k, x in other.items():
    Xa = np.column_stack([X, x])
    ba, sa, lla = logit_fit(Xa[known], y[known])
    b1, s1, _ = logit_fit(x[known][:, None], y[known])
    print("%-28s joint %+.3f (%.3f) z %+.2f LR %.2f | alone %+.3f (%.3f) | sd %.3f" % (
        k, ba[-1], sa[-1], ba[-1] / sa[-1], 2 * (lla - ll), b1[1], s1[1], np.std(x[known])))

print("\n== sector dummies added to the joint note model")
S = np.column_stack([(d["sector"] == s).astype(float) for s in range(1, 8)])
ba, sa, lla = logit_fit(np.column_stack([X, S])[known], y[known])
print("LR chi2 %.2f on 7 df;" % (2 * (lla - ll)), " ".join("s%d %+.2f(%.2f)" % (s, ba[-7 + s - 1], sa[-7 + s - 1]) for s in range(1, 8)))

print("\n== year dummies added to the joint note model (year random effect?)")
Y = np.column_stack([(d["year"] == s).astype(float) for s in range(1, 15)])
ba, sa, lla = logit_fit(np.column_stack([X, Y])[known], y[known])
print("LR chi2 %.2f on 14 df" % (2 * (lla - ll)))
yr_rate = np.array([y[d["year"] == s].mean() for s in range(15)])
n_yr = np.array([(d["year"] == s).sum() for s in range(15)])
pbar = y[known].mean()
print("variance of yearly loss rates %.5f ; binomial expectation %.5f" % (yr_rate.var(ddof=1), np.mean(pbar * (1 - pbar) / n_yr)))
print("lag-1 autocorrelation of yearly loss rate %.3f" % np.corrcoef(yr_rate[:-1], yr_rate[1:])[0, 1])

print("\n== sponsor structure")
sp = d["sponsor"]
u, cnt = np.unique(sp[known], return_counts=True)
print("sponsors with known outcomes %d ; deals per sponsor: median %.0f max %d ; sponsors with >=5: %d" % (len(u), np.median(cnt), cnt.max(), (cnt >= 5).sum()))
# is prior quartile constant within sponsor?
chg = 0
for s in np.unique(sp):
    v = q[sp == s]
    v = v[~np.isnan(v)]
    if len(np.unique(v)) > 1:
        chg += 1
print("sponsors whose prior quartile changes over time: %d of %d" % (chg, len(np.unique(sp))))
# sponsor effect: variance of sponsor residual sums vs expectation under joint model
bj, sj, _ = logit_fit(X[known], y[known])
pj = 1 / (1 + np.exp(-(np.column_stack([np.ones(known.sum()), X[known]]) @ bj)))
res = y[known] - pj
spk = sp[known]
num = 0.0
den = 0.0
for s in u:
    m = spk == s
    if m.sum() >= 2:
        r = res[m]
        num += r.sum() ** 2 - (r ** 2).sum()      # sum over pairs i!=j of r_i r_j
        den += (m.sum() ** 2 - m.sum())
print("mean within-sponsor residual cross-product %.5f (0 = no sponsor effect; pairs %d)" % (num / den, den))
# leave-one-out past loss rate of the sponsor as a predictor (only earlier-resolved deals)
per = d["period"]
past_n = np.zeros(len(y))
past_l = np.zeros(len(y))
for i in range(len(y)):
    m = (sp == sp[i]) & known & (per + 20 <= per[i])
    past_n[i] = m.sum()
    past_l[i] = y[m].sum()
mk = known & (past_n >= 1)
shr = (past_l + 3 * pbar) / (past_n + 3) - pbar
ba, sa, lla = logit_fit(np.column_stack([X, shr])[mk], y[mk])
bb, sb, llb = logit_fit(X[mk], y[mk])
print("sponsor past loss rate (shrunk, k=3), deals with >=1 resolved past deal: n %d slope %+.3f (%.3f) LR %.2f" % (mk.sum(), ba[-1], sa[-1], 2 * (lla - llb)))

print("\n== within-year (same decision year) residual correlation")
num = 0.0
den = 0.0
yk = d["year"][known]
for s in range(15):
    m = yk == s
    r = res[m]
    num += r.sum() ** 2 - (r ** 2).sum()
    den += m.sum() ** 2 - m.sum()
print("mean within-year residual cross-product %.5f ; residual variance %.5f ; ratio (ICC) %.4f" % (num / den, (res ** 2).mean(), (num / den) / (res ** 2).mean()))
