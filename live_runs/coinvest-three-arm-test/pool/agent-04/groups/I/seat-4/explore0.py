import numpy as np
from scipy import stats

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
n = len(d["deal_id"])
print("n deals", n)
for k, v in d.items():
    nan = int(np.isnan(v).sum()) if v.dtype.kind == "f" else 0
    print(f"{k:26s} {str(v.dtype):8s} nan={nan:4d} min={np.nanmin(v):10.3f} med={np.nanmedian(v):10.3f} max={np.nanmax(v):10.3f} nuniq={len(np.unique(v[~np.isnan(v)] if v.dtype.kind=='f' else v))}")

known = ~np.isnan(d["loss"])
print("known", known.sum(), "loss rate", d["loss"][known].mean())
print("\nloss rate and mean log multiple by year")
for y in range(20):
    m = (d["year"] == y)
    mk = m & known
    if mk.sum():
        lm = np.log(np.maximum(d["multiple"][mk], 1e-6))
        print(f"year {y:2d} n={m.sum():3d} loss={d['loss'][mk].mean():.3f} mean_logmult={lm.mean():+.3f} sd={lm.std(ddof=1):.3f} min_mult={d['multiple'][mk].min():.3f}")
    else:
        print(f"year {y:2d} n={m.sum():3d} pending")

mult = d["multiple"][known]
print("\nmultiple: zeros", (mult <= 0).sum(), "min", mult.min(), "quantiles", np.quantile(mult, [0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1]).round(3))
lm = np.log(np.maximum(mult, 1e-6))
print("log multiple: mean %.4f sd %.4f skew %.3f exkurt %.3f" % (lm.mean(), lm.std(ddof=1), stats.skew(lm), stats.kurtosis(lm)))
print("Phi(-mean/sd) = %.4f  vs loss rate %.4f" % (stats.norm.cdf(-lm.mean() / lm.std(ddof=1)), d["loss"][known].mean()))
print("shapiro", stats.shapiro(lm))
# histogram of log multiple
h, e = np.histogram(lm, bins=24)
for a, b, c in zip(e[:-1], e[1:], h):
    print(f"  [{a:+.2f},{b:+.2f}) {c:4d} " + "#" * int(c // 2))

# sponsors
sp = d["sponsor"]
u, c = np.unique(sp, return_counts=True)
print("\nsponsors", len(u), "deals per sponsor quantiles", np.quantile(c, [0, .25, .5, .75, .9, 1]))
uk, ck = np.unique(sp[known], return_counts=True)
print("sponsors with resolved deals", len(uk), "resolved per sponsor quantiles", np.quantile(ck, [0, .25, .5, .75, .9, 1]))
# sponsor first/last year
fy = np.array([d["year"][sp == s].min() for s in u]); ly = np.array([d["year"][sp == s].max() for s in u])
print("sponsor first year hist", np.bincount(fy, minlength=20))
print("sponsor last year hist ", np.bincount(ly, minlength=20))
# is prior quartile constant within sponsor?
chg = 0
for s in u:
    q = d["sponsor_prior_quartile"][sp == s]
    qq = np.unique(q[~np.isnan(q)])
    if len(qq) > 1 or (np.isnan(q).any() and len(qq) >= 1):
        chg += 1
print("sponsors whose prior quartile changes over time:", chg)
print("deals per quarter quantiles", np.quantile(np.bincount(d["period"]), [0, .25, .5, .75, 1]))
