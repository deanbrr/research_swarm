# Drift of cue means by decision year (all 773 deals; cues only, no outcomes needed), and
# how much of each cue's variance lies between years (Hamill-Juras caution).
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
A = {k: d[k].astype(float) for k in d.files}
yr = A["year"].astype(int)
rd = A["response_days"]; miss = np.isnan(rd)
q = A["sponsor_prior_quartile"]; qm = np.isnan(q)
mr = A["management_rollover"]; mm = np.isnan(mr)
cues = {
 "log2(resp/6)|present": np.where(miss, np.nan, np.log2(np.where(miss, 6.0, rd) / 6.0)),
 "resp missing": miss.astype(float),
 "quartile|present": q,
 "quartile missing": qm.astype(float),
 "leverage": A["leverage"],
 "log prem/log1.25": np.log(A["entry_multiple"] / A["sector_median_multiple"]) / np.log(1.25),
 "log entry mult": np.log(A["entry_multiple"]),
 "log sector median": np.log(A["sector_median_multiple"]),
 "rollover|present": mr,
 "-log2(days/15)": -np.log2(A["days_to_decide"] / 15.0),
 "dtf hinge": np.clip((A["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2),
 "log2(synd/2)": np.log2(A["syndicate_breadth"] / 2.0),
 "log2(gp/2)": np.log2(A["gp_commitment"] / 2.0),
}
print("cue: between-year share of variance (expected ~%.3f if no year structure) | slope of yearly mean on year (per year, in cue sd) | yearly means years 0..19" % (19/772))
for k, v in cues.items():
    ok = ~np.isnan(v)
    tot = np.var(v[ok]); ym = np.array([np.mean(v[ok & (yr == y)]) for y in range(20)])
    yn = np.array([np.sum(ok & (yr == y)) for y in range(20)])
    between = np.sum(yn * (ym - v[ok].mean()) ** 2) / ok.sum() / tot
    sl = np.polyfit(np.arange(20), ym, 1)[0] / np.sqrt(tot)
    print(f"{k:22s} between={between:.3f} trend={sl:+.4f}  " + " ".join(f"{m:+.2f}" for m in ym))
print()
print("sector median multiple by sector (rows) and year (cols 0..19):")
for s in range(8):
    row = []
    for y in range(20):
        m = (A["sector"] == s) & (yr == y)
        row.append(np.mean(A["sector_median_multiple"][m]) if m.any() else np.nan)
    print(s, " ".join(f"{v:5.1f}" for v in row))
print("yearly mean of sector_median_multiple:", " ".join(f"{np.mean(A['sector_median_multiple'][yr==y]):5.2f}" for y in range(20)))
known = ~np.isnan(A["loss"])
lr = np.array([A["loss"][known & (yr == y)].mean() for y in range(15)])
sm = np.array([np.mean(A["sector_median_multiple"][yr == y]) for y in range(15)])
print("corr(yearly loss rate, yearly mean sector median multiple) over 15 years = %.3f" % np.corrcoef(lr, sm)[0, 1])
print("lag-1 autocorrelation of yearly loss rate (15 years) = %.3f" % np.corrcoef(lr[:-1], lr[1:])[0, 1])
print("deals per quarter: min %d median %.1f max %d" % tuple(np.percentile(np.bincount(A["period"].astype(int), minlength=80), [0, 50, 100])))
