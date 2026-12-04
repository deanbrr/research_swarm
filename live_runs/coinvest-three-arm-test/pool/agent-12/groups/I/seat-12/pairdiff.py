"""Paired comparison of two dev evaluations from their per-unit series files (evaluator output).
usage: pairdiff.py E000004 E000001 [more ids, each compared with the last one]"""
import json
import sys

import numpy as np

LEDGER = "<record>/pool/agent-12/ledger/series/"
PUB = "<problem>/data/public/train.npz"


def load(eid):
    with open(LEDGER + eid + ".json") as fh:
        s = json.load(fh)
    keys = [k for k in s if k != "unit_ids"]
    vals = None
    for k in keys:
        if isinstance(s[k], list) and len(s[k]) == len(s["unit_ids"]):
            vals = np.array(s[k], float)
            break
    return s["unit_ids"], vals, keys


d = dict(np.load(PUB))
year_of = {"d%06d" % i: int(y) for i, y in zip(d["deal_id"], d["year"])}
ids = sys.argv[1:]
base_ids, base, keys = load(ids[-1])
print("series keys:", keys)
yrs = np.array([year_of[u] for u in base_ids])
for e in ids[:-1]:
    u, v, _ = load(e)
    assert u == base_ids
    diff = v - base
    n = len(diff)
    se_deal = diff.std(ddof=1) / np.sqrt(n)
    sums = np.array([diff[yrs == y].sum() for y in np.unique(yrs)])
    k = len(sums)
    se_cl = np.sqrt(k / (k - 1) * ((sums - sums.mean()) ** 2).sum()) / n
    print("%s minus %s: mean %+.5f  se(deal) %.5f  se(year-cluster) %.5f  t(cluster) %+.2f  score %.5f vs %.5f" % (e, ids[-1], diff.mean(), se_deal, se_cl, diff.mean() / se_cl, v.mean(), base.mean()))
    print("   by year: " + " ".join("%d:%+.4f" % (y, diff[yrs == y].mean()) for y in np.unique(yrs)))
