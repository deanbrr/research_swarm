import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
n = len(d["deal_id"])
print("n", n)
for k, v in d.items():
    v = np.asarray(v)
    if v.dtype.kind == "f":
        nn = np.isnan(v)
        vv = v[~nn]
        print(f"{k:26s} {str(v.dtype):8s} nan={nn.mean():.3f} min={vv.min():.3f} q25={np.quantile(vv,.25):.3f} med={np.median(vv):.3f} q75={np.quantile(vv,.75):.3f} max={vv.max():.3f} nuniq={len(np.unique(vv))}")
    else:
        print(f"{k:26s} {str(v.dtype):8s} min={v.min()} med={np.median(v)} max={v.max()} nuniq={len(np.unique(v))}")

loss = d["loss"]
known = ~np.isnan(loss)
print("known", known.sum(), "loss rate", loss[known].mean())
print("\nby year: n, known, loss rate, mean multiple")
for y in range(20):
    m = d["year"] == y
    mk = m & known
    lr = loss[mk].mean() if mk.any() else float("nan")
    mm = np.nanmean(d["multiple"][mk]) if mk.any() else float("nan")
    print(f"{y:3d} {m.sum():4d} {mk.sum():4d} {lr:.3f} {mm:.3f}")

print("\nsector: n, loss rate")
for s in range(8):
    m = (d["sector"] == s) & known
    print(s, m.sum(), round(loss[m].mean(), 3))
print("\nregion")
for s in range(3):
    m = (d["region"] == s) & known
    print(s, m.sum(), round(loss[m].mean(), 3))
print("\nfee_terms")
for s in range(3):
    m = (d["fee_terms"] == s) & known
    print(s, m.sum(), round(loss[m].mean(), 3))
print("\nsponsor_prior_quartile")
q = d["sponsor_prior_quartile"]
for s in [1, 2, 3, 4]:
    m = (q == s) & known
    print(s, m.sum(), round(loss[m].mean(), 3))
m = np.isnan(q) & known
print("nan", m.sum(), round(loss[m].mean(), 3))
print("\nresponse_days missing")
r = d["response_days"]
m = np.isnan(r) & known
print("nan", m.sum(), round(loss[m].mean(), 3))
m = ~np.isnan(r) & known
print("present", m.sum(), round(loss[m].mean(), 3))
for a in ["auction_rounds", "advisor_tier", "board_seats", "site_visits", "syndicate_breadth"]:
    print("\n" + a)
    for s in np.unique(d[a]):
        m = (d[a] == s) & known
        if m.sum() > 0:
            print(s, m.sum(), round(loss[m].mean(), 3))
print("\nsponsors:", len(np.unique(d["sponsor"])))
sp, cnt = np.unique(d["sponsor"], return_counts=True)
print("deals per sponsor: min/med/max", cnt.min(), np.median(cnt), cnt.max())
