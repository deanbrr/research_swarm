"""Paired comparisons from evaluator daily net series (dev). usage: python paired_r2.py <run_dir>"""
import json, sys
import numpy as np
run = sys.argv[1]
E = {"inc": "E000004", "w250": "E000048", "H040": "E000105", "H080": "E000106", "H160": "E000107"}
S = {}
for k, e in E.items():
    d = json.load(open(f"{run}/ledger/series/{e}.json"))
    key = [x for x in d if x != "unit_ids"]
    S[k] = np.asarray(d[key[0]], float)
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
def sdiff_se(x, y, B=2000, blk=21, seed=0):
    rng = np.random.default_rng(seed); n = len(x); nb = int(np.ceil(n / blk)); out = []
    for _ in range(B):
        st = rng.integers(0, n - blk + 1, nb); idx = (st[:, None] + np.arange(blk)[None, :]).ravel()[:n]
        out.append(sh(x[idx]) - sh(y[idx]))
    return float(np.std(out, ddof=1))
def pair(a, b, lo, hi):
    x, y = S[a][lo:hi], S[b][lo:hi]; d = x - y; se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"PAIR {a} minus {b} days {lo}-{hi-1}: sharpe {sh(x):+.3f} vs {sh(y):+.3f}, sharpe diff {sh(x)-sh(y):+.3f} (block-bootstrap se {sdiff_se(x,y):.3f}); mean diff {d.mean()*1e4:+.3f} bp/day, se {se*1e4:.3f}, t {d.mean()/se:+.2f}")
print("A. full dev and from day 250")
for k in ("H040", "H080", "H160"):
    print(f"FROM250 {k}: net sharpe days 250-1499 {sh(S[k][250:]):+.4f}; incumbent {sh(S['inc'][250:]):+.4f}; w250 {sh(S['w250'][250:]):+.4f}")
    for b in ("inc", "w250"):
        pair(k, b, 0, 1500); pair(k, b, 250, 1500)
pair("H160", "H080", 0, 1500); pair("H080", "H040", 0, 1500)
print("B. (c) SLICE POWER: 355-day windows starting 80/435/790/1145, rule minus incumbent")
for k in ("H040", "H080", "H160"):
    g = []
    for lo in (80, 435, 790, 1145):
        pair(k, "inc", lo, lo + 355); g.append(sh(S[k][lo:lo+355]) - sh(S["inc"][lo:lo+355]))
    print(f"SLICEMIN {k}: smallest paired sharpe gain over incumbent in the four windows {min(g):+.3f}, gains " + " ".join(f"{v:+.3f}" for v in g))
