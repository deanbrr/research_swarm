import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k] for k in d.files}
n = len(D["deal_id"])
print("n", n, "keys", len(D))
for k in D:
    a = D[k]
    af = a.astype(float)
    nan = np.isnan(af).sum()
    u = np.unique(af[~np.isnan(af)])
    print(f"{k:26s} {str(a.dtype):8s} nan={nan:4d} nuniq={len(u):4d} min={np.nanmin(af):10.3f} med={np.nanmedian(af):10.3f} mean={np.nanmean(af):10.3f} max={np.nanmax(af):10.3f}")
loss = D["loss"]; known = ~np.isnan(loss)
print("known", known.sum(), "loss rate", loss[known].mean())
print("by year: n, known, loss rate, mean multiple, sector_median_multiple mean")
for y in range(20):
    m = D["year"] == y
    mk = m & known
    lr = loss[mk].mean() if mk.any() else float('nan')
    mm = np.nanmean(D["multiple"][mk]) if mk.any() else float('nan')
    print(y, m.sum(), mk.sum(), round(lr, 3), round(mm, 3), round(D["sector_median_multiple"][m].mean(), 3), "nsponsors", len(np.unique(D["sponsor"][m])))
print("sponsors total", len(np.unique(D["sponsor"])))
sp, cnt = np.unique(D["sponsor"], return_counts=True)
print("deals per sponsor: min/med/max", cnt.min(), np.median(cnt), cnt.max())
print("sponsor first/last year (first 40):")
for s in sp[:60]:
    m = D["sponsor"] == s
    print(s, m.sum(), D["year"][m].min(), D["year"][m].max(), "q", np.unique(D["sponsor_prior_quartile"][m]), "gp", np.round(np.unique(D["gp_commitment"][m])[:4], 2), "lossrate", round(np.nanmean(loss[m & known]) if (m & known).any() else float('nan'), 2), (m & known).sum())
