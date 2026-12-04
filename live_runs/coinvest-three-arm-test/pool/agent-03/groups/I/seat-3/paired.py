"""Paired comparison of dev evaluations from the evaluator's per-deal score files (the series_file of each reply).
usage: paired.py E_a E_b [E_c E_d ...] -> mean(a - b) per deal, deal-level se, year-clustered se (yearly sums), years won."""
import json, sys
import numpy as np
root = "<record>/pool/agent-03/ledger/series/"
def load(e):
    r = json.load(open(root + e + ".json", encoding="utf-8"))
    return r["unit_ids"], np.array(r["unit_scores"], float), np.array(r["unit_clusters"])
pairs = [(sys.argv[i], sys.argv[i + 1]) for i in range(1, len(sys.argv) - 1, 2)]
for a, b in pairs:
    ia, sa, ca = load(a); ib, sb, cb = load(b)
    assert ia == ib
    diff = sa - sb; n = len(diff)
    uy = sorted(set(ca.tolist())); sums = np.array([diff[ca == y].sum() for y in uy]); G = len(uy)
    se_cl = np.sqrt(G / (G - 1) * np.sum((sums - sums.mean()) ** 2)) / n
    print(f"{a} - {b}: n={n} mean diff={diff.mean():+.5f} deal se={diff.std(ddof=1)/np.sqrt(n):.5f} year-cluster se={se_cl:.5f} t_cl={diff.mean()/se_cl:+.2f} years won {int((sums > 0).sum())}/{G}  mean a={sa.mean():.5f} mean b={sb.mean():.5f}")
