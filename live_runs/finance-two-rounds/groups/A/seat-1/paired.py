"""Paired comparisons from the evaluator's daily net-return series, plus first-half sign check.
usage: python paired.py <run_dir> <train.npz>"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
run, npz = sys.argv[1], sys.argv[2]
E = {"inc_f03": "E000004", "f01": "E000005", "f01+f03": "E000008", "f01+f03+f06": "E000010",
     "f01+f03+tr5": "E000013", "tr21": "E000017"}
S = {}
for k, e in E.items():
    d = json.load(open(f"{run}/ledger/series/{e}.json"))
    key = [x for x in d if x != "unit_ids"]
    S[k] = np.asarray(d[key[0]], float)
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
def pair(a, b, lo, hi, tag):
    x, y = S[a][lo:hi], S[b][lo:hi]; d = x - y
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"PAIR {a} minus {b} days {lo}-{hi-1} [{tag}]: sharpe {sh(x):+.3f} vs {sh(y):+.3f}; mean diff {d.mean()*1e4:+.3f} bp/day, se {se*1e4:.3f} bp, t {d.mean()/se:+.2f}")
print("A. full dev, paired daily net-return differences (evaluator series)")
pair("f01", "inc_f03", 0, 1500, "f01 vs incumbent")
pair("f01+f03", "inc_f03", 0, 1500, "composite vs incumbent")
pair("f01+f03", "f01", 0, 1500, "does f03 earn its place")
pair("f01+f03+f06", "f01+f03", 0, 1500, "add f06")
pair("f01+f03+tr5", "f01+f03", 0, 1500, "add tr5")
pair("tr21", "f01", 0, 1500, "momentum restatement")
print("B. red team: second half only (days 750-1499), choices fixed on first half")
pair("f01", "inc_f03", 750, 1500, "f01 vs incumbent")
pair("f01+f03", "inc_f03", 750, 1500, "composite vs incumbent")
pair("f01+f03", "f01", 750, 1500, "does f03 earn its place")
pair("f01", "inc_f03", 0, 750, "first half, for reference")
pair("f01+f03", "f01", 0, 750, "first half, for reference")
z = np.load(npz); names = list(z.keys()); print("npz keys", names)
F = z["features"]; R = z["fwd_returns"]
print("C. first-half-only (days 0-749) mean daily rank IC with the label, used to fix signs")
for j in (1, 3, 6):
    ic = np.array([spearmanr(F[t, :, j], R[t]).statistic for t in range(750)])
    print(f"SIGN f{j:02d} days 0-749: mean IC {ic.mean():+.4f}, t {ic.mean()/ic.std(ddof=1)*np.sqrt(750):+.2f}")
tr5 = np.array([spearmanr(R[t-5:t].mean(0), R[t]).statistic for t in range(5, 750)])
print(f"SIGN tr5 days 5-749: mean IC {tr5.mean():+.4f}, t {tr5.mean()/tr5.std(ddof=1)*np.sqrt(len(tr5)):+.2f}")
tr21 = np.array([spearmanr(R[t-21:t].mean(0), F[t, :, 1]).statistic for t in range(21, 1500)])
print(f"D. mean daily cross-sectional Spearman of f01 with trailing 21-day return, days 21-1499: {tr21.mean():+.4f}")
