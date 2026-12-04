"""From the evaluator's per-deal scores: the probability each candidate gave (p = y -/+ sqrt(-score)), averaged by decision year.
Usage: byyear.py ID [ID ...]"""
import json, sys
import numpy as np
RUN = "<record>/pool/agent-02"
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
loss_of = {int(i): float(l) for i, l in zip(d["deal_id"], d["loss"])}
year_of = {int(i): int(y) for i, y in zip(d["deal_id"], d["year"])}
def probs(eid):
    s = json.load(open(f"{RUN}/ledger/series/{eid}.json"))
    ids = [int(u[1:]) for u in s["unit_ids"]]
    sc = np.array(s["unit_scores"], float)
    y = np.array([loss_of[i] for i in ids]); yr = np.array([year_of[i] for i in ids])
    p = np.where(y == 1, 1 - np.sqrt(-sc), np.sqrt(-sc))
    return np.array(ids), yr, y, p
for eid in sys.argv[1:]:
    ids, yr, y, p = probs(eid)
    print(eid, "mean p", round(float(p.mean()), 4), "sd p", round(float(p.std()), 4), "loss rate", round(float(y.mean()), 4))
    print("   year: n, loss rate, mean p, sd p, mean p among losses, mean p among non-losses")
    for v in np.unique(yr):
        m = yr == v
        print(f"   {v:2d}: n={int(m.sum()):2d} loss={y[m].mean():.3f} meanp={p[m].mean():.3f} sdp={p[m].std():.3f} p|loss={p[m & (y == 1)].mean():.3f} p|ok={p[m & (y == 0)].mean():.3f}")
    c = np.corrcoef([p[yr == v].mean() for v in np.unique(yr)], [y[yr == v].mean() for v in np.unique(yr)])[0, 1]
    print("   corr(yearly mean p, yearly loss rate) =", round(float(c), 3))
