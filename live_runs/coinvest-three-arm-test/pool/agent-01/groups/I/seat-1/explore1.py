import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
n = len(d["deal_id"])
print("n", n)
for k, v in d.items():
    v = np.asarray(v)
    if v.dtype.kind == "f":
        nanshare = float(np.isnan(v).mean())
        vv = v[~np.isnan(v)]
        print(f"{k:26s} {str(v.dtype):8s} nan={nanshare:.3f} min={vv.min():.3f} q25={np.percentile(vv,25):.3f} med={np.median(vv):.3f} q75={np.percentile(vv,75):.3f} max={vv.max():.3f} nuniq={len(np.unique(vv))}")
    else:
        print(f"{k:26s} {str(v.dtype):8s} min={v.min()} med={np.median(v)} max={v.max()} nuniq={len(np.unique(v))}")

loss = d["loss"]
known = ~np.isnan(loss)
print("known", known.sum(), "loss rate", loss[known].mean())
print("\nloss rate by year (n, known, rate, mean multiple)")
for y in range(20):
    m = d["year"] == y
    k = m & known
    r = loss[k].mean() if k.any() else float("nan")
    mm = np.nanmean(d["multiple"][k]) if k.any() else float("nan")
    print(f"year {y:2d} n={m.sum():3d} known={k.sum():3d} rate={r:.3f} mult={mm:.3f} secmed={d['sector_median_multiple'][m].mean():.3f} lev={d['leverage'][m].mean():.3f} em={d['entry_multiple'][m].mean():.3f}")

print("\nby sector")
for s in range(8):
    k = (d["sector"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3))
print("\nby region")
for s in range(3):
    k = (d["region"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3))
print("\nby fee_terms")
for s in range(3):
    k = (d["fee_terms"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3))
print("\nby quartile")
for s in [1, 2, 3, 4]:
    k = (d["sponsor_prior_quartile"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3))
k = np.isnan(d["sponsor_prior_quartile"]) & known
print("nan", k.sum(), round(loss[k].mean(), 3))
print("\nby auction_rounds")
for s in [1, 2, 3]:
    k = (d["auction_rounds"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3))
print("\nby advisor_tier")
for s in [1, 2, 3]:
    k = (d["advisor_tier"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3))
print("\nby board_seats")
for s in [0, 1, 2]:
    k = (d["board_seats"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3))
print("\nby site_visits")
for s in np.unique(d["site_visits"]):
    k = (d["site_visits"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3) if k.any() else None)
print("\nby syndicate_breadth")
for s in np.unique(d["syndicate_breadth"]):
    k = (d["syndicate_breadth"] == s) & known
    print(s, k.sum(), round(loss[k].mean(), 3) if k.any() else None)
print("\nresponse_days missing vs not")
k = np.isnan(d["response_days"]) & known
print("missing", k.sum(), round(loss[k].mean(), 3))
k = ~np.isnan(d["response_days"]) & known
print("present", k.sum(), round(loss[k].mean(), 3))
print("\nsponsors:", len(np.unique(d["sponsor"])), "deals per sponsor quantiles",
      np.percentile(np.unique(d["sponsor"], return_counts=True)[1], [0, 25, 50, 75, 100]))
# missingness by loss
for kname in ["management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure"]:
    mis = np.isnan(d[kname])
    a = mis & known
    b = (~mis) & known
    print(f"{kname:24s} missing n={a.sum():3d} rate={loss[a].mean():.3f} | present n={b.sum():3d} rate={loss[b].mean():.3f}")
