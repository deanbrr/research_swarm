"""Paired comparison of dev evaluations from the evaluator's per-unit score files, by decision-year sums
(the release test's clustering). usage: paired.py E_a E_b [E_c ...]  -> each later eval minus the first."""
import json, sys, math
import numpy as np
base = "<record>/pool/agent-08/ledger/series/%s.json"
def load(e):
    r = json.load(open(base % e))
    return {i: (s, g) for i, s, g in zip(r["unit_ids"], r["unit_scores"], r["unit_clusters"])}
a_id = sys.argv[1]; MA = load(a_id)
for b_id in sys.argv[2:]:
    MB = load(b_id)
    ids = sorted(set(MA) & set(MB))
    d = np.array([MB[i][0] - MA[i][0] for i in ids]); g = np.array([MA[i][1] for i in ids])
    ys = sorted(set(g)); sums = np.array([d[g == y].sum() for y in ys]); n = len(d); G = len(ys)
    mean = d.mean(); se_cl = math.sqrt(G / (G - 1) * np.sum((sums - sums.mean()) ** 2)) / n
    print("%s minus %s: n=%d mean diff=%+.6f se(year clusters)=%.6f t=%.2f years better=%d/%d" % (b_id, a_id, n, mean, se_cl, mean / se_cl, int((sums > 0).sum()), G))
    print("    per-year mean diff: " + " ".join("%s:%+.4f" % (y, d[g == y].mean()) for y in ys))
