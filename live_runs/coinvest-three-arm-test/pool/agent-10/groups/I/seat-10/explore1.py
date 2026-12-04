import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
n = len(d["deal_id"])
print("n deals", n)
for k, v in d.items():
    v = np.asarray(v)
    nan = np.isnan(v.astype(float)).sum()
    vf = v.astype(float)
    print(f"{k:26s} dtype={str(v.dtype):8s} nan={nan:4d} min={np.nanmin(vf):10.3f} med={np.nanmedian(vf):10.3f} mean={np.nanmean(vf):10.3f} max={np.nanmax(vf):10.3f} nuniq={len(np.unique(vf[~np.isnan(vf)]))}")

loss = d["loss"]
known = ~np.isnan(loss)
year = d["year"]
print()
print("year  n  known  lossrate  | NaN share: resp  quart  roll  growth  margin  conc  tenure | n_unreported mean")
miss_items = ["management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure"]
U = np.zeros(n)
for k in miss_items:
    U += np.isnan(d[k])
for y in range(20):
    m = year == y
    lr = loss[m & known].mean() if (m & known).any() else float("nan")
    row = [np.isnan(d[k][m]).mean() for k in ["response_days", "sponsor_prior_quartile"] + miss_items]
    print(f"{y:4d} {m.sum():3d} {(m & known).sum():4d}   {lr:6.3f}   | " + "  ".join(f"{x:5.2f}" for x in row) + f" | {U[m].mean():5.2f}")
print("overall loss rate (known)", loss[known].mean(), "n known", known.sum())
print("dev (years 5-14) loss rate", loss[(year >= 5) & (year <= 14)].mean(), "n", ((year >= 5) & (year <= 14)).sum())

print()
print("unreported count distribution (all):", np.bincount(U.astype(int)))
print("unreported count distribution (known):", np.bincount(U[known].astype(int)))
for u in range(6):
    m = known & (U == u)
    if m.any():
        print(f"  U={u}: n={m.sum():4d} loss rate={loss[m].mean():.3f}")

print()
print("absence patterns among resolved deals (resp NaN, quart NaN, roll, growth, margin, conc, tenure):")
pat = np.stack([np.isnan(d[k]) for k in ["response_days", "sponsor_prior_quartile"] + miss_items], axis=1).astype(int)
from collections import Counter
c = Counter(map(tuple, pat[known]))
for p, cnt in sorted(c.items(), key=lambda kv: -kv[1])[:25]:
    m = known & (pat == np.array(p)).all(axis=1)
    print("  ", p, cnt, f"loss={loss[m].mean():.3f}")
print("number of distinct patterns:", len(c), " patterns with >=50 resolved:", sum(1 for v in c.values() if v >= 50))

print()
print("single flags among resolved: n_missing, loss|missing, loss|present")
for k in ["response_days", "sponsor_prior_quartile"] + miss_items:
    mi = np.isnan(d[k])
    print(f"  {k:26s} n_miss={int((mi & known).sum()):4d}  loss|miss={loss[mi & known].mean():.3f}  loss|present={loss[~mi & known].mean():.3f}")

print()
print("sponsors: n distinct", len(np.unique(d["sponsor"])), " deals per sponsor: ", np.sort(np.bincount(d["sponsor"].astype(int)))[::-1][:40])
print("sector counts", np.bincount(d["sector"].astype(int)), "region counts", np.bincount(d["region"].astype(int)))
print("fee_terms", np.bincount(d["fee_terms"].astype(int)), "auction", np.bincount(d["auction_rounds"].astype(int)), "advisor", np.bincount(d["advisor_tier"].astype(int)), "board", np.bincount(d["board_seats"].astype(int)), "site", np.bincount(d["site_visits"].astype(int)))
print("syndicate", np.bincount(d["syndicate_breadth"].astype(int)))
