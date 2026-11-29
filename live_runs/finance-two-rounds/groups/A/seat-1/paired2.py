"""Paired comparisons for the adaptive leader rule, from the evaluator daily net series.
usage: python paired2.py <run_dir>"""
import json, sys
import numpy as np
run = sys.argv[1]
E = {"inc_f03": "E000004", "f01": "E000005", "adaptW120": "E000052", "adaptW250": "E000053"}
S = {}
for k, e in E.items():
    d = json.load(open(f"{run}/ledger/series/{e}.json"))
    key = [x for x in d if x != "unit_ids"]
    S[k] = np.asarray(d[key[0]], float)
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
def pair(a, b, lo, hi):
    x, y = S[a][lo:hi], S[b][lo:hi]; d = x - y
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"PAIR {a} minus {b} days {lo}-{hi-1}: own-computed sharpe {sh(x):+.3f} vs {sh(y):+.3f}; mean diff {d.mean()*1e4:+.3f} bp/day, se {se*1e4:.3f} bp, t {d.mean()/se:+.2f}")
for a in ("adaptW120", "adaptW250"):
    for b in ("inc_f03", "f01"):
        for lo, hi in ((0, 1500), (0, 750), (750, 1500), (40, 290)):
            pair(a, b, lo, hi)
for a in ("adaptW120", "adaptW250"):
    same = np.isclose(S[a], S["f01"], atol=1e-12)
    print(f"DAYS {a}: daily net return identical to the f01 book on {int(same.sum())} of 1500 days; by third {int(same[:500].sum())} {int(same[500:1000].sum())} {int(same[1000:].sum())}")
