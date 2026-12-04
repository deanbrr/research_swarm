"""Do the note signals drift over the decision years? Yearly mean of each note feature (note scale),
of the haircut tilt (sum of slope x feature), and regression of feature on year, all 773 deals."""
import sys
import numpy as np
from scipy import stats

D = np.load(sys.argv[1])
d = {k: D[k] for k in D.files}
rd = d["response_days"]; asked = ~np.isnan(rd)
q = d["sponsor_prior_quartile"]; has = ~np.isnan(q)
roll = d["management_rollover"]
def nz(x, f): return np.where(np.isnan(x), f, x)
F = {"n01": np.where(asked, np.log2(nz(rd, 6.0) / 6.0), 0.0), "n09": (~asked).astype(float),
     "n02": np.log2(d["syndicate_breadth"] / 2.0), "n03": np.where(has, (nz(q, 2.5) - 2.5) / 3.0, 0.0),
     "n04": (~has).astype(float), "n05": d["leverage"] - 5.0,
     "n07": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
     "n08": nz(roll, np.nanmean(roll)) / 10.0, "n10": -np.log2(d["days_to_decide"] / 15.0),
     "n11": (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05, "n12": np.log2(d["gp_commitment"] / 2.0)}
NOTE = {"n01": np.log(1.5), "n09": np.log(0.65), "n02": np.log(2.5), "n03": np.log(2.2), "n04": np.log(0.7), "n05": np.log(1.5),
        "n07": np.log(1.4), "n08": np.log(0.8), "n10": np.log(1.4), "n11": np.log(1.6), "n12": np.log(0.45)}
HAIR = {"n01": 0.825, "n09": 0.825, "n07": 0.825, "n11": 0.825, "n03": 0.825, "n05": 0.4125, "n04": 0.4125,
        "n02": 0.375, "n12": 0.375, "n10": 0.375, "n08": 0.375}
yr = d["year"]
tilt = sum(HAIR[k] * NOTE[k] * (F[k] - F[k].mean()) for k in F)
print("feature: slope on year (se) t | between-year share of variance | haircut tilt contribution per year-trend")
for k, x in F.items():
    r = stats.linregress(yr, x)
    ym = np.array([x[yr == y].mean() for y in range(20)])
    ny = np.array([(yr == y).sum() for y in range(20)])
    between = np.sum(ny * (ym - x.mean()) ** 2) / np.sum((x - x.mean()) ** 2)
    Fst = (between / 19) / ((1 - between) / (len(x) - 20))
    print("%s  %+.4f (%.4f) t %+.2f | between-year share %.3f (F %.2f, p %.4f) | tilt trend/yr %+.4f" % (
        k, r.slope, r.stderr, r.slope / r.stderr, between, Fst, 1 - stats.f.cdf(Fst, 19, len(x) - 20), HAIR[k] * NOTE[k] * r.slope))
print("\nyearly mean of the haircut tilt (centred on all 773 deals) and its parts with the largest between-year share")
for y in range(20):
    m = yr == y
    print("year %2d n %2d tilt %+.3f | n02 %+.3f n12 %+.3f n05 %+.3f n07 %+.3f n01 %+.3f n09 %+.3f n03 %+.3f n04 %+.3f n08 %+.3f n10 %+.3f n11 %+.3f | loss %s" % (
        y, m.sum(), tilt[m].mean(),
        *[HAIR[k] * NOTE[k] * (F[k][m].mean() - F[k].mean()) for k in ["n02", "n12", "n05", "n07", "n01", "n09", "n03", "n04", "n08", "n10", "n11"]],
        ("%.3f" % d["loss"][m].mean()) if y < 15 else "pending"))
ym = np.array([tilt[yr == y].mean() for y in range(20)])
print("sd of yearly mean tilt %.4f ; expected from deal-level sd %.4f over ~39 deals: %.4f" % (ym.std(ddof=1), tilt.std(), tilt.std() / np.sqrt(38.65)))
lr = np.array([d["loss"][yr == y].mean() for y in range(15)])
print("correlation of yearly mean tilt with yearly loss rate (15 years): %.3f" % np.corrcoef(ym[:15], lr)[0, 1])
r = stats.linregress(ym[:15], np.log(lr / (1 - lr)))
print("regression of yearly logit loss rate on yearly mean tilt: slope %+.3f (se %.3f)" % (r.slope, r.stderr))
print("\nother time-varying fields: sector_median_multiple, entry_multiple by year")
for y in range(20):
    m = yr == y
    print("year %2d smm %.2f em %.2f lev %.2f synd %.2f gp %.2f days %.1f resp %.1f noask %.2f firsttime %.2f" % (
        y, d["sector_median_multiple"][m].mean(), d["entry_multiple"][m].mean(), d["leverage"][m].mean(), d["syndicate_breadth"][m].mean(),
        d["gp_commitment"][m].mean(), d["days_to_decide"][m].mean(), np.nanmean(rd[m]), (~asked[m]).mean(), (~has[m]).mean()))
