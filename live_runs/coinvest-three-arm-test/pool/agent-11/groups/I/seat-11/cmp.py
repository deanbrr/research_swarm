"""Paired comparison of two evaluations from the evaluator's per-deal score files (ledger/series).
Usage: cmp.py <public npz> <series A> <series B> [...more B]. Prints mean(A-B... ) by decision year:
difference = score(B) - score(A), with a standard error from the yearly sums (year = cluster)."""
import json
import sys
import numpy as np

D = np.load(sys.argv[1])
year_of = {"d%06d" % int(i): int(y) for i, y in zip(D["deal_id"], D["year"])}


def load(path):
    r = json.load(open(path, encoding="utf-8"))
    keys = [k for k in r if k != "unit_ids"]
    vals = None
    for k in keys:
        if isinstance(r[k], list) and len(r[k]) == len(r["unit_ids"]):
            vals = r[k]
            break
    return dict(zip(r["unit_ids"], vals)), keys


a, keys = load(sys.argv[2])
print("series keys:", keys, "units", len(a))
for pb in sys.argv[3:]:
    b, _ = load(pb)
    ids = [u for u in a if u in b]
    diff = np.array([b[u] - a[u] for u in ids])
    yrs = np.array([year_of[u] for u in ids])
    uy = np.unique(yrs)
    sums = np.array([diff[yrs == y].sum() for y in uy])
    n = len(diff)
    G = len(uy)
    mean = diff.mean()
    # cluster-robust SE of the mean from yearly sums
    resid = sums - mean * np.array([(yrs == y).sum() for y in uy])
    se = np.sqrt(G / (G - 1.0) * np.sum(resid ** 2)) / n
    print("%s minus %s: mean diff %+.6f  cluster se %.6f  t %.2f  (n %d, years %d)" % (pb.split("/")[-1], sys.argv[2].split("/")[-1], mean, se, mean / se if se > 0 else float("nan"), n, G))
    print("   by year: " + " ".join("%d:%+.4f" % (y, diff[yrs == y].mean()) for y in uy))
    print("   first half (yrs<=9) %+.6f   second half (yrs>=10) %+.6f" % (diff[yrs <= 9].mean(), diff[yrs >= 10].mean()))
