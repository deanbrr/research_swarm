"""Per-year mean unit scores of dev evaluations and paired yearly differences (from the evaluator's per-deal files)."""
import json, sys
import numpy as np
root = "<record>/pool/agent-03/ledger/series/"
def load(e):
    r = json.load(open(root + e + ".json", encoding="utf-8"))
    return np.array(r["unit_scores"], float), np.array(r["unit_clusters"])
evs = sys.argv[1:]
S = {e: load(e) for e in evs}
cl = S[evs[0]][1]; uy = sorted(set(cl.tolist()))
print("year   n  " + "  ".join(f"{e:>9s}" for e in evs) + "   | " + "  ".join(f"{e}-{evs[0]}" for e in evs[1:]))
for y in uy:
    m = cl == y
    print(f"{y} {m.sum():3d}  " + "  ".join(f"{S[e][0][m].mean():9.4f}" for e in evs) + "   | " + "  ".join(f"{(S[e][0][m] - S[evs[0]][0][m]).mean():+16.4f}" for e in evs[1:]))
print("all  %3d  " % len(cl) + "  ".join(f"{S[e][0].mean():9.4f}" for e in evs))
