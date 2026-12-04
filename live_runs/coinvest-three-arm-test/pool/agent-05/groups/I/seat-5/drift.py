"""Yearly means of the model terms over all 773 public deals: is there drift in the deal mix? (facts, no scores)"""
import numpy as np
from scipy import stats
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
rd = d["response_days"]; q = d["sponsor_prior_quartile"]
T = {
 "resp(log2 d/6)": np.log2(rd / 6.0),
 "no_request": np.isnan(rd).astype(float),
 "log2 breadth/2": np.log2(d["syndicate_breadth"] / 2.0),
 "quartile-1": q - 1.0,
 "first_time": np.isnan(q).astype(float),
 "leverage": d["leverage"],
 "premium": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
 "dfr_excess": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2),
 "log2 gp/2": np.log2(d["gp_commitment"] / 2.0),
 "window": -np.log2(d["days_to_decide"] / 15.0),
 "rollover": d["management_rollover"],
 "sec_med_mult": d["sector_median_multiple"],
 "entry_mult": d["entry_multiple"],
}
yr = d["year"]
print("%-16s" % "term" + " ".join("%6d" % y for y in range(20)) + "   trend_t  F_year_p")
for k, v in T.items():
    row = "%-16s" % k
    for y in range(20):
        row += " %6.2f" % np.nanmean(v[yr == y])
    ok = ~np.isnan(v)
    sl = stats.linregress(yr[ok], v[ok])
    F = stats.f_oneway(*[v[ok & (yr == y)] for y in range(20)])
    print(row + "   %6.2f   %.4f" % (sl.slope / sl.stderr, F.pvalue))
print()
print("sector mix by year (share of deals):")
for s in range(8):
    print("  sector %d " % s + " ".join("%5.2f" % np.mean(d["sector"][yr == y] == s) for y in range(20)))
