"""Paired yearly sums of two dev evaluations, from the evaluator's own per-deal series files.
usage: pairs.py E_candidate E_reference [more candidates...]   (reference last-but... see below)
Prints, per candidate against the reference: mean per-deal gain, yearly sums G, t = sqrt(n)*mean(G)/sd(G), years positive."""
import json, sys
import numpy as np
SER = "<record>/pool/agent-07/ledger/series/%s.json"
def load(e):
    s = json.load(open(SER % e))
    return np.array(s["unit_ids"]), np.array(s["unit_scores"], float), np.array(s["unit_clusters"])
ref = sys.argv[-1]
ids0, u0, c0 = load(ref)
for e in sys.argv[1:-1]:
    ids, u, c = load(e)
    assert np.array_equal(ids, ids0)
    g = u - u0
    yrs = np.unique(c)
    G = np.array([g[c == k].sum() for k in yrs])
    t = np.sqrt(len(yrs)) * G.mean() / G.std(ddof=1)
    print(f"{e} minus {ref}: n={len(g)} mean gain per deal={g.mean():+.6f} yearly sums G=[" + " ".join(f"{x:+.3f}" for x in G) + f"] t_year={t:+.3f} years positive={int((G > 0).sum())}/{len(yrs)}")
