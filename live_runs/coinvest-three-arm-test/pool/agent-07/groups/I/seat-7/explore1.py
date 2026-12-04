import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
d = np.load("<problem>/data/public/train.npz", allow_pickle=False)
print("keys", len(d.files))
n = len(d["deal_id"])
print("n", n)
known = ~np.isnan(d["loss"])
print("known", known.sum(), "loss rate", d["loss"][known].mean())
for k in d.files:
    a = d[k]
    af = a.astype(float)
    nn = np.isnan(af).sum()
    u = np.unique(af[~np.isnan(af)])
    print(f"{k:26s} dtype={str(a.dtype):8s} nan={nn:4d} nuniq={len(u):4d} min={np.nanmin(af):10.3f} med={np.nanmedian(af):10.3f} mean={np.nanmean(af):10.3f} max={np.nanmax(af):10.3f}")
print()
yr = d["year"]
print("year  n  known lossrate  mean_mult")
for y in range(20):
    m = yr == y
    k = m & known
    lr = d["loss"][k].mean() if k.any() else float("nan")
    mm = d["multiple"][k].mean() if k.any() else float("nan")
    print(f"{y:3d} {m.sum():4d} {k.sum():4d} {lr:8.3f} {mm:8.3f}")
print("sponsors", len(np.unique(d["sponsor"])))
sp, cnt = np.unique(d["sponsor"], return_counts=True)
print("sponsor deal count distribution: min", cnt.min(), "median", np.median(cnt), "max", cnt.max())
