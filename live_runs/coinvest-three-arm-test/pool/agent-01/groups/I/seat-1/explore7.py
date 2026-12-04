"""Offline: is the year's loss rate related to anything known at decision time at the year level? (15 points)"""
import numpy as np
from lib import load, claim_cues, CLAIM_NAMES
d = load()
known = ~np.isnan(d["loss"])
F = claim_cues(d)
rows = []
for y in range(20):
    m = d["year"] == y
    k = m & known
    rows.append([y, m.sum(), d["loss"][k].mean() if k.any() else np.nan, d["sector_median_multiple"][m].mean(),
                 d["entry_multiple"][m].mean(), d["leverage"][m].mean(), F["price"][m].mean(), F["synd"][m].mean(),
                 F["resp"][m].mean(), F["noreq"][m].mean(), F["gp"][m].mean(), d["days_to_decide"][m].mean(),
                 d["fee_terms"][m].mean(), F["first"][m].mean()])
R = np.array(rows, float)
cols = ["year", "n_deals", "loss", "secmed", "entry", "lev", "price", "synd", "resp", "noreq", "gp", "days", "fee", "first"]
print(" ".join(f"{c:>8s}" for c in cols))
for r in R:
    print(" ".join(f"{v:8.3f}" for v in r))
ok = ~np.isnan(R[:, 2])
print("\ncorrelation of the yearly loss rate (15 years) with year-level aggregates; |r| > 0.51 is the two-sided 5% point")
for j, c in enumerate(cols):
    if c in ("year", "loss"):
        continue
    print(f"  {c:8s} r = {np.corrcoef(R[ok, j], R[ok, 2])[0, 1]:+.3f}")
print("  year     r = %+.3f" % np.corrcoef(R[ok, 0], R[ok, 2])[0, 1])
