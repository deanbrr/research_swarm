"""Functional-form checks on log multiple (public table only): sector block, quartile steps, curvature, dtf forms."""
import numpy as np
from scipy import stats

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
loss = d["loss"]
known = ~np.isnan(loss)
n = int(known.sum())
lm = np.log(d["multiple"][known])
yr = d["year"][known]


def nz(v, fill):
    return np.where(np.isnan(v), fill, v)


rd = d["response_days"]
q = d["sponsor_prior_quartile"]
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
B = {
    "resp_log2": np.where(np.isnan(rd), 0.0, np.log2(nz(rd, 6.0) / 6.0)),
    "no_request": np.isnan(rd).astype(float),
    "synd_log2": np.log2(d["syndicate_breadth"] / 2.0),
    "quart_c": np.where(np.isnan(q), 0.0, (nz(q, 2.5) - 2.5) / 3.0),
    "first_time": np.isnan(q).astype(float),
    "lev_cyc": (d["leverage"] - 5.0) * cyc,
    "lev_non": (d["leverage"] - 5.0) * (1 - cyc),
    "prem": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "dtf_hinge": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0.0, 2.0),
    "gp_log2": np.log2(d["gp_commitment"] / 2.0),
}
base = list(B)
Yd = np.column_stack([(yr == y).astype(float) for y in range(15)])


def fit(cols):
    X = np.column_stack([Yd] + [c[known] for c in cols])
    b, *_ = np.linalg.lstsq(X, lm, rcond=None)
    res = lm - X @ b
    rss = res @ res
    s2 = rss / (n - X.shape[1])
    se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * s2)
    return b[15:], se[15:], rss, X.shape[1], res


b0, se0, rss0, p0, res0 = fit([B[k] for k in base])
print("== base model (year dummies + 10 features), n=%d" % n)
for nm, bb, ss in zip(base, b0, se0):
    print(f"{nm:11s} {bb:+.3f} ({ss:.3f}) z={bb/ss:+.2f}")
print("resid sd %.3f" % np.sqrt(rss0 / (n - p0)))


def ftest(extra, label):
    b1, se1, rss1, p1, _ = fit([B[k] for k in base] + extra)
    df = p1 - p0
    Fv = ((rss0 - rss1) / df) / (rss1 / (n - p1))
    pv = 1 - stats.f.cdf(Fv, df, n - p1)
    tail = "  ".join(f"{bb:+.3f}({ss:.3f})" for bb, ss in zip(b1[len(base):], se1[len(base):]))
    print(f"{label:34s} df={df} F={Fv:.2f} p={pv:.4f} | {tail}")


print("\n== added blocks (F test against the base model)")
ftest([(d["sector"] == s).astype(float) for s in range(1, 8)], "sector dummies (vs software)")
ftest([(d["region"] == r).astype(float) for r in (1, 2)], "region dummies")
ftest([cyc], "cyclical dummy")
ftest([(q == 2).astype(float), (q == 3).astype(float)], "quartile 2,3 deviations from line")
ftest([B["synd_log2"] ** 2], "synd_log2 squared")
ftest([B["gp_log2"] ** 2], "gp_log2 squared")
ftest([B["prem"] ** 2], "prem squared")
ftest([B["resp_log2"] ** 2], "resp_log2 squared")
ftest([np.maximum(B["resp_log2"], 0)], "resp_log2 positive part")
ftest([(d["leverage"] - 5.0) ** 2], "leverage squared")
ftest([np.log(d["deal_to_fund_ratio"] / 0.06)], "log deal_to_fund")
ftest([np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0.0, None)], "dtf hinge uncapped")
ftest([(d["deal_to_fund_ratio"] > 0.10).astype(float)], "dtf > 10% dummy")
ftest([(d["entry_multiple"] - 11.0) / 3.0], "entry multiple level")
ftest([(d["sector_median_multiple"] - 11.0) / 1.5], "sector median level")
ftest([-np.log2(d["days_to_decide"] / 15.0)], "dtd halvings")
ftest([np.where(np.isnan(d["management_rollover"]), 0.0, (nz(d["management_rollover"], 35.0) - 35.0) / 10.0)], "rollover /10")
ftest([np.where(np.isnan(d["customer_concentration"]), 0.0, np.log(nz(d["customer_concentration"], 14.0) / 14.0)),
       np.isnan(d["customer_concentration"]).astype(float)], "customer conc log + missing")
ftest([d["fee_terms"] - 1.0], "fee terms")
ftest([(d["fee_terms"] == 1).astype(float), (d["fee_terms"] == 2).astype(float)], "fee dummies")
ftest([d["board_seats"] - 1.0], "board seats")
ftest([d["auction_rounds"] - 2.0], "auction rounds")
ftest([B["prem"] * B["lev_cyc"]], "prem x lev_cyc")
ftest([B["prem"] * (d["leverage"] - 5.0)], "prem x lev")
ftest([B["synd_log2"] * B["no_request"]], "synd x no_request")
ftest([B["gp_log2"] * B["first_time"]], "gp x first_time")
ftest([(d["year"] - 7.0) / 7.0 * B[k] for k in ("synd_log2", "gp_log2", "prem")], "time trend in synd/gp/prem slopes")

print("\n== standardized base residual quantiles vs normal")
r = res0 / res0.std()
ps = [.01, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, .99]
print("p      ", " ".join(f"{p:6.3f}" for p in ps))
print("resid  ", " ".join(f"{v:+6.2f}" for v in np.quantile(r, ps)))
print("normal ", " ".join(f"{v:+6.2f}" for v in stats.norm.ppf(ps)))
df_, loc_, sc_ = stats.t.fit(res0)
print("t fit to base residuals: df=%.2f loc=%.3f scale=%.3f" % (df_, loc_, sc_))
print("logistic fit scale: %.3f (sd-equivalent %.3f)" % (stats.logistic.fit(res0)[1], stats.logistic.fit(res0)[1] * np.pi / np.sqrt(3)))
