import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
n = len(d["deal_id"])
print("n", n, "keys", len(d))
known = ~np.isnan(d["loss"])
print("known", known.sum(), "loss rate", d["loss"][known].mean())
print("\nby year: n, known, loss rate, mean multiple")
for y in range(20):
    m = d["year"] == y
    k = m & known
    lr = d["loss"][k].mean() if k.any() else float("nan")
    mm = np.nanmean(d["multiple"][k]) if k.any() else float("nan")
    print(y, m.sum(), k.sum(), round(lr, 3), round(mm, 3))

print("\nfeature summary: dtype, nan share, min, median, max, unique")
for k_ in d:
    v = d[k_].astype(float)
    nn = np.isnan(v).mean()
    vv = v[~np.isnan(v)]
    print(f"{k_:26s} {str(d[k_].dtype):8s} nan={nn:.3f} min={vv.min():.3f} med={np.median(vv):.3f} max={vv.max():.3f} uniq={len(np.unique(vv))}")

# univariate: loss rate by tercile / category on known deals
print("\nunivariate on known deals (years 0-14)")
y = d["loss"][known]
for k_ in d:
    if k_ in ("deal_id", "loss", "multiple", "outcome_period"):
        continue
    v = d[k_].astype(float)[known]
    miss = np.isnan(v)
    u = np.unique(v[~miss])
    line = f"{k_:26s}"
    if miss.any():
        line += f" MISSING n={miss.sum()} lr={y[miss].mean():.3f} | present lr={y[~miss].mean():.3f} |"
    if len(u) <= 8:
        for uu in u:
            mk = v == uu
            line += f" [{uu:g}: n={mk.sum()} lr={y[mk].mean():.3f}]"
    else:
        qs = np.quantile(v[~miss], [0.2, 0.4, 0.6, 0.8])
        b = np.digitize(v, qs)
        for bb in range(5):
            mk = (b == bb) & ~miss
            line += f" [q{bb}: n={mk.sum()} lr={y[mk].mean():.3f}]"
        from scipy.stats import spearmanr
        r, p = spearmanr(v[~miss], y[~miss])
        line += f" spearman={r:+.3f} p={p:.3g}"
    print(line)
