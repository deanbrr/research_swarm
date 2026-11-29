"""Paired comparisons from evaluator daily net series (dev). usage: python paired_r2e2.py <run_dir>"""
import json, sys
import numpy as np
run = sys.argv[1]
E = {"inc": "E000004", "ewr080": "E000106", "ewr080_k050": "E000129", "f03slow_k050_own": "E000130", "f03slow_k050_A2": "E000110", "f03slow": "E000108", "ewr080_p03": "E000131"}
S = {}
for k, e in E.items():
    d = json.load(open(f"{run}/ledger/series/{e}.json")); key = [x for x in d if x != "unit_ids"]; S[k] = np.asarray(d[key[0]], float)
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
def pair(a, b, lo, hi):
    x, y = S[a][lo:hi], S[b][lo:hi]; d = x - y; se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"PAIR {a} minus {b} days {lo}-{hi-1}: sharpe {sh(x):+.3f} vs {sh(y):+.3f}, sharpe diff {sh(x)-sh(y):+.3f}; mean diff {d.mean()*1e4:+.3f} bp/day, se {se*1e4:.3f}, t {d.mean()/se:+.2f}")
    return sh(x) - sh(y)
print(f"REPLICATION own f03slow_k050 against A.2 E000110: max abs daily difference {np.abs(S['f03slow_k050_own']-S['f03slow_k050_A2']).max():.3e}, correlation {np.corrcoef(S['f03slow_k050_own'],S['f03slow_k050_A2'])[0,1]:.8f}")
pair("ewr080_k050", "ewr080", 0, 1500); pair("ewr080_k050", "f03slow_k050_A2", 0, 1500); pair("ewr080_p03", "ewr080", 0, 1500); pair("ewr080_p03", "f03slow", 0, 1500)
for a, b in (("ewr080_k050", "ewr080"), ("ewr080_k050", "inc"), ("ewr080_k050", "f03slow_k050_A2")):
    g = [pair(a, b, lo, lo + 355) for lo in (80, 435, 790, 1145)]
    print(f"SLICEMIN {a} minus {b}: smallest paired sharpe gain in the four windows {min(g):+.3f}, gains " + " ".join(f"{v:+.3f}" for v in g))
