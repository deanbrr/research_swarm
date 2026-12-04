"""Paired comparison of two dev evaluations from the evaluator's own per-deal score files.
cmp.py <E_a> <E_b> : mean(a - b) over deals, its deal-level se and its year-cluster se, and the yearly sums."""
import json, sys
import numpy as np

S = "<record>/pool/agent-06/ledger/series/%s.json"
a = json.load(open(S % sys.argv[1]))
b = json.load(open(S % sys.argv[2]))
assert a["unit_ids"] == b["unit_ids"]
da = np.array(a["unit_scores"], float)
db = np.array(b["unit_scores"], float)
cl = np.array(a["unit_clusters"])
diff = da - db
n = len(diff)
se_deal = diff.std(ddof=1) / np.sqrt(n)
ucl = sorted(set(cl.tolist()), key=lambda v: (len(str(v)), str(v)))
sums = np.array([diff[cl == c].sum() for c in ucl])
k = len(ucl)
se_cl = np.sqrt(k / (k - 1) * ((sums - sums.mean()) ** 2).sum()) / n
print(f"{sys.argv[1]} mean {da.mean():.6f} | {sys.argv[2]} mean {db.mean():.6f}")
print(f"mean difference (a - b) = {diff.mean():+.6f}  se by deal {se_deal:.6f} (t {diff.mean()/se_deal:+.2f})  se by year cluster {se_cl:.6f} (t {diff.mean()/se_cl:+.2f})")
print("by year: " + "  ".join(f"{c}:{diff[cl == c].mean():+.4f}" for c in ucl))
print("years with a > b: %d of %d" % (int((sums > 0).sum()), k))
