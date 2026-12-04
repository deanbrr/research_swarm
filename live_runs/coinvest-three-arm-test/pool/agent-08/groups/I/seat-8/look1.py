import numpy as np, sys
np.set_printoptions(linewidth=200, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k] for k in d.files}
n = len(D["deal_id"])
print("n", n, "keys", len(D))
for k in D:
    v = D[k]
    vf = v.astype(float)
    print(f"{k:26s} dtype={str(v.dtype):8s} nan={np.isnan(vf).mean():.3f} min={np.nanmin(vf):.3f} p25={np.nanpercentile(vf,25):.3f} med={np.nanmedian(vf):.3f} p75={np.nanpercentile(vf,75):.3f} max={np.nanmax(vf):.3f} nuniq={len(np.unique(vf[~np.isnan(vf)]))}")
known = ~np.isnan(D["loss"])
print("known", known.sum(), "loss rate", D["loss"][known].mean())
print("\nyearly: year n loss_rate mean_mult median_mult mean_sector_med_mult mean_entry mean_lev")
for y in range(20):
    m = D["year"] == y
    mk = m & known
    lr = D["loss"][mk].mean() if mk.any() else float("nan")
    mm = D["multiple"][mk].mean() if mk.any() else float("nan")
    md = np.median(D["multiple"][mk]) if mk.any() else float("nan")
    print(f"{y:2d} {m.sum():3d} {lr:6.3f} {mm:6.3f} {md:6.3f} {D['sector_median_multiple'][m].mean():6.3f} {D['entry_multiple'][m].mean():6.3f} {D['leverage'][m].mean():6.3f}")
# binomial spread check
ys = np.arange(15)
rates = np.array([D["loss"][(D["year"]==y)&known].mean() for y in ys])
ns = np.array([((D["year"]==y)&known).sum() for y in ys])
p = D["loss"][known].mean()
print("\nyearly rates sd", rates.std(ddof=1), "binomial sd expected", np.sqrt(np.mean(p*(1-p)/ns)))
chi2 = np.sum((rates-p)**2/(p*(1-p)/ns))
print("chi2 (14 df approx)", chi2)
for lag in range(1,8):
    a, b = rates[lag:], rates[:-lag]
    print("lag", lag, "corr", np.corrcoef(a,b)[0,1], "pairs", len(a))
print("\nmultiple distribution (known):", np.percentile(D["multiple"][known],[1,5,10,25,50,75,90,95,99]))
print("add_ons dist:", np.bincount(D["add_ons"][known].astype(int)))
print("sector counts", np.bincount(D["sector"]), "region counts", np.bincount(D["region"]))
print("n sponsors", len(np.unique(D["sponsor"])), "deals per sponsor pctiles", np.percentile(np.bincount(D["sponsor"])[np.bincount(D["sponsor"])>0],[0,25,50,75,100]))
