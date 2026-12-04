"""Facts (no scores): (a) do sector effects persist across time halves? (b) extras and missing flags on log multiple
(c) the angle's no-note fields in detail (fee_terms, site_visits, board_seats, data room, deck) on log multiple."""
import numpy as np
from scipy import stats

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
loss = d["loss"]
K = ~np.isnan(loss)


def z0(x):
    return np.where(np.isnan(x), 0.0, x)


rd = d["response_days"]
q = d["sponsor_prior_quartile"]
ro = d["management_rollover"]
sec_all = d["sector"]
inS = np.isin(sec_all, [1, 4, 6])
F = {
    "resp": z0(np.log2(rd / 6.0)),
    "no_request": np.isnan(rd).astype(float),
    "breadth": np.log2(d["syndicate_breadth"] / 2.0),
    "quartile": np.where(np.isnan(q), 1.5, q - 1.0),
    "first_time": np.isnan(q).astype(float),
    "lev_N05sec": (d["leverage"] - 5.0) * inS,
    "lev_other": (d["leverage"] - 5.0) * ~inS,
    "premium": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "rollover": z0((ro - 34.0) / 10.0),
    "window": -np.log2(d["days_to_decide"] / 15.0),
    "dfr_excess": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2),
    "gp": np.log2(d["gp_commitment"] / 2.0),
}
names = list(F)
X = np.column_stack([F[k] for k in names])[K]
y = loss[K]
lm = np.log(d["multiple"][K])
yr = d["year"][K]
sec = sec_all[K]


def ols(Xm, t):
    Xb = np.column_stack([np.ones(len(t)), Xm])
    beta, *_ = np.linalg.lstsq(Xb, t, rcond=None)
    r = t - Xb @ beta
    s2 = r @ r / (len(t) - Xb.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xb.T @ Xb)))
    return beta, se, r


b, se, r = ols(X, lm)
print("== base OLS on log multiple (leverage split) == resid sd %.4f" % r.std())
for i, k in enumerate(names):
    print("  %-12s %7.3f (se %.3f) t %5.2f  -> logit-equivalent %.3f" % (k, b[i + 1], se[i + 1], b[i + 1] / se[i + 1], -b[i + 1] / 0.358))

print()
print("== (a) sector residual means by time third ==")
print("  sector   y0-4          y5-9          y10-14        all")
for s in range(8):
    row = "  %d     " % s
    for lo, hi in [(0, 4), (5, 9), (10, 14), (0, 14)]:
        m = (sec == s) & (yr >= lo) & (yr <= hi)
        row += " %7.3f (n%3d)" % (r[m].mean(), m.sum())
    print(row)
a = np.array([r[(sec == s) & (yr <= 7)].mean() for s in range(8)])
bq = np.array([r[(sec == s) & (yr >= 8)].mean() for s in range(8)])
print("  corr of sector residual means, years 0-7 vs 8-14: %.3f" % np.corrcoef(a, bq)[0, 1])
a3 = [np.array([r[(sec == s) & (yr >= lo) & (yr <= hi)].mean() for s in range(8)]) for lo, hi in [(0, 4), (5, 9), (10, 14)]]
print("  corr thirds: 1v2 %.3f, 2v3 %.3f, 1v3 %.3f" % (np.corrcoef(a3[0], a3[1])[0, 1], np.corrcoef(a3[1], a3[2])[0, 1], np.corrcoef(a3[0], a3[2])[0, 1]))
# sector x year cells: is there a sector-year shock beyond sector and year?
cells = {}
for s in range(8):
    for t in range(15):
        m = (sec == s) & (yr == t)
        if m.sum() >= 2:
            cells[(s, t)] = r[m]
print("  ANOVA of residual by sector-year cell (%d cells with >=2 deals): F=%.3f p=%.4f" % ((len(cells),) + tuple(stats.f_oneway(*cells.values()))))

print()
print("== (b) extras added one at a time to the base OLS (t-stat of the added term) ==")
E = {}
E["fee_terms (linear)"] = d["fee_terms"].astype(float)
E["fee_terms==0"] = (d["fee_terms"] == 0).astype(float)
E["fee_terms==2"] = (d["fee_terms"] == 2).astype(float)
E["site_visits (cap 4)"] = np.minimum(d["site_visits"], 4).astype(float)
E["site_visits==0"] = (d["site_visits"] == 0).astype(float)
E["board_seats"] = d["board_seats"].astype(float)
E["board_seats==0"] = (d["board_seats"] == 0).astype(float)
E["auction_rounds"] = d["auction_rounds"].astype(float)
E["advisor_tier"] = d["advisor_tier"].astype(float)
E["log2 data_room"] = np.log2(d["data_room_size"])
E["log2 data_room per employee"] = np.log2(d["data_room_size"] / d["employees"])
E["deck_pages"] = d["deck_pages"].astype(float)
E["growth"] = z0(d["revenue_growth"] - 7.5)
E["growth_missing"] = np.isnan(d["revenue_growth"]).astype(float)
E["margin"] = z0(d["ebitda_margin"] - 21.7)
E["margin_missing"] = np.isnan(d["ebitda_margin"]).astype(float)
E["concentration"] = z0(d["customer_concentration"] - 14)
E["conc_missing"] = np.isnan(d["customer_concentration"]).astype(float)
E["tenure"] = z0(d["ceo_tenure"] - 6.1)
E["tenure_missing"] = np.isnan(d["ceo_tenure"]).astype(float)
E["rollover_missing"] = np.isnan(ro).astype(float)
E["n company fields missing"] = sum(np.isnan(d[k]).astype(float) for k in ["management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure"])
E["log2 age"] = np.log2(d["company_age"])
E["log2 employees"] = np.log2(d["employees"])
E["log sector median"] = np.log(d["sector_median_multiple"])
E["log entry multiple"] = np.log(d["entry_multiple"])
E["region==1"] = (d["region"] == 1).astype(float)
E["region==2"] = (d["region"] == 2).astype(float)
E["quarter"] = d["quarter"].astype(float)
E["year (trend)"] = d["year"].astype(float)
E["log dfr"] = np.log(d["deal_to_fund_ratio"])
E["window>=30"] = (d["days_to_decide"] >= 30).astype(float)
E["quartile==4"] = (q == 4).astype(float)
E["resp^2"] = F["resp"] ** 2
E["resp>=10d"] = (rd >= 10).astype(float)
E["breadth>=6"] = (d["syndicate_breadth"] >= 6).astype(float)
E["gp<1"] = (d["gp_commitment"] < 1).astype(float)
E["gp>=4"] = (d["gp_commitment"] >= 4).astype(float)
E["breadth x no_request"] = F["breadth"] * F["no_request"]
E["breadth x resp"] = F["breadth"] * F["resp"]
E["gp x first_time"] = F["gp"] * F["first_time"]
E["premium x leverage"] = F["premium"] * (d["leverage"] - 5.0)
E["premium^2"] = F["premium"] ** 2
E["lev^2"] = (d["leverage"] - 5.0) ** 2
for k, v in E.items():
    bb, ss, _ = ols(np.column_stack([X, v[K]]), lm)
    flag = "  <--" if abs(bb[-1] / ss[-1]) >= 2 else ""
    print("  %-30s coef %8.4f  t %5.2f%s" % (k, bb[-1], bb[-1] / ss[-1], flag))
