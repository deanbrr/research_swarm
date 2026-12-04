"""Paired comparison of evaluator per-deal scores (ledger/series files). Usage: compare.py BASE_ID ID [ID ...]
Differences are score(ID) - score(BASE); se from the yearly sums (decision year = one cluster), as the release test does."""
import json, sys
import numpy as np
RUN = "<record>/pool/agent-02"
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
year_of = {int(i): int(y) for i, y in zip(d["deal_id"], d["year"])}
def load(eid):
    s = json.load(open(f"{RUN}/ledger/series/{eid}.json"))
    keys = [k for k in s if k != "unit_ids"]
    vals = s["unit_scores"] if "unit_scores" in s else s[keys[0]]
    return {u: float(v) for u, v in zip(s["unit_ids"], vals)}, keys
base, keys = load(sys.argv[1])
print("series keys:", keys)
for eid in sys.argv[2:]:
    other, _ = load(eid)
    ids = sorted(base)
    diff = np.array([other[u] - base[u] for u in ids])
    yrs = np.array([year_of[int(u[1:])] for u in ids])
    uy = np.unique(yrs)
    sums = np.array([diff[yrs == y].sum() for y in uy])
    G = len(uy)
    mean = diff.mean()
    se_cl = np.sqrt(G / (G - 1) * np.sum((sums - sums.mean()) ** 2)) / len(diff)
    se_iid = diff.std(ddof=1) / np.sqrt(len(diff))
    late = yrs >= 10
    print(f"{eid} - {sys.argv[1]}: mean diff {mean:+.5f}  se(year clusters) {se_cl:.5f}  t {mean/se_cl:+.2f}  se(iid) {se_iid:.5f} | years 5-9 {diff[~late].mean():+.5f}  years 10-14 {diff[late].mean():+.5f}")
    print("    by year: " + " ".join(f"{y}:{diff[yrs == y].mean():+.4f}" for y in uy))
