import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
n = len(d["deal_id"])
print("n", n, "keys", len(d))
loss = d["loss"]
known = ~np.isnan(loss)
print("known", known.sum(), "loss rate", loss[known].mean())

print("\n-- per year: n, known, loss rate, mean multiple, mean sector_median_multiple, mean entry multiple, mean leverage")
for y in range(20):
    r = d["year"] == y
    k = r & known
    lr = loss[k].mean() if k.any() else float("nan")
    mm = np.nanmean(d["multiple"][k]) if k.any() else float("nan")
    print(y, r.sum(), k.sum(), round(lr, 3), round(mm, 3), round(d["sector_median_multiple"][r].mean(), 2),
          round(d["entry_multiple"][r].mean(), 2), round(d["leverage"][r].mean(), 2))

print("\n-- field summaries")
for k_, v in d.items():
    v = v.astype(float)
    miss = np.isnan(v).mean()
    vv = v[~np.isnan(v)]
    u = np.unique(vv)
    print(f"{k_:26s} miss={miss:.3f} min={vv.min():.3f} p25={np.percentile(vv,25):.3f} med={np.median(vv):.3f} "
          f"p75={np.percentile(vv,75):.3f} max={vv.max():.3f} nuniq={len(u)}")

print("\n-- sponsors")
sp = d["sponsor"]
u, c = np.unique(sp, return_counts=True)
print("n sponsors", len(u), "deals per sponsor: min/med/max", c.min(), np.median(c), c.max())
print("counts sorted", sorted(c.tolist(), reverse=True)[:40])
# sponsor first/last year
fy = np.array([d["year"][sp == s].min() for s in u])
ly = np.array([d["year"][sp == s].max() for s in u])
print("sponsor first year hist", np.bincount(fy, minlength=20).tolist())
print("sponsor last year hist", np.bincount(ly, minlength=20).tolist())
# quartile per sponsor constant?
q = d["sponsor_prior_quartile"]
chg = 0
for s in u:
    qq = q[sp == s]
    qs = np.unique(qq[~np.isnan(qq)])
    if len(qs) > 1 or (np.isnan(qq).any() and (~np.isnan(qq)).any()):
        chg += 1
print("sponsors whose quartile changes over time", chg, "of", len(u))
gp = d["gp_commitment"]
chg = sum(1 for s in u if len(np.unique(gp[sp == s])) > 1)
print("sponsors whose gp_commitment changes", chg)

print("\n-- categorical loss rates (known only)")
for name in ["sector", "region", "fee_terms", "auction_rounds", "advisor_tier", "board_seats", "site_visits", "quarter"]:
    v = d[name]
    out = []
    for x in np.unique(v):
        k = known & (v == x)
        out.append(f"{int(x)}: n={k.sum()} lr={loss[k].mean():.3f}")
    print(name, " | ".join(out))
v = d["sponsor_prior_quartile"]
out = []
for x in [1, 2, 3, 4]:
    k = known & (v == x)
    out.append(f"{x}: n={k.sum()} lr={loss[k].mean():.3f}")
k = known & np.isnan(v)
out.append(f"nan: n={k.sum()} lr={loss[k].mean():.3f}")
print("sponsor_prior_quartile", " | ".join(out))

print("\n-- missingness vs loss")
for name in ["response_days", "management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "sponsor_prior_quartile"]:
    m = np.isnan(d[name])
    a = known & m
    b = known & ~m
    print(f"{name:26s} missing: n={a.sum()} lr={loss[a].mean():.3f} | present: n={b.sum()} lr={loss[b].mean():.3f}")

print("\n-- continuous: loss rate by tercile/quintile (known only)")
for name in ["gp_commitment", "response_days", "days_to_decide", "syndicate_breadth", "data_room_size", "deck_pages",
             "deal_to_fund_ratio", "leverage", "entry_multiple", "sector_median_multiple", "management_rollover",
             "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "company_age", "employees"]:
    v = d[name].astype(float)
    k = known & ~np.isnan(v)
    qs = np.quantile(v[k], [0, .2, .4, .6, .8, 1.0])
    out = []
    for i in range(5):
        lo, hi = qs[i], qs[i + 1]
        r = k & (v >= lo) & ((v < hi) if i < 4 else (v <= hi))
        out.append(f"[{lo:.2f},{hi:.2f}) n={r.sum()} lr={loss[r].mean():.3f}")
    print(f"{name:24s}", " | ".join(out))
prem = d["entry_multiple"] / d["sector_median_multiple"]
k = known
qs = np.quantile(prem[k], [0, .2, .4, .6, .8, 1.0])
out = []
for i in range(5):
    lo, hi = qs[i], qs[i + 1]
    r = k & (prem >= lo) & ((prem < hi) if i < 4 else (prem <= hi))
    out.append(f"[{lo:.2f},{hi:.2f}) n={r.sum()} lr={loss[r].mean():.3f}")
print(f"{'premium':24s}", " | ".join(out))
