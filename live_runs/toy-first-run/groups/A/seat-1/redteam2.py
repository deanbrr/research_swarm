# /// script
# dependencies = ["numpy"]
# ///
# Red team r1e2: per-row dev squared errors from evaluator unit files, six-term (arg 3) vs five-term (arg 2), by region.
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); ids = [r["id"] for r in R]
a, b = (np.array([r[k] for r in R], float) for k in "ab")
def load(p):
    d = json.load(open(p)); m = dict(zip(d["unit_ids"], d["unit_scores"])); return -np.array([m[i] for i in ids], float)
e5, e6 = load(sys.argv[2]), load(sys.argv[3]); g = e5 - e6
print("== PER-ROW DEV SQUARED ERROR, EVALUATOR UNIT FILES: five-term vs six-term (in-sample rows) ==")
for nm, m in [("all", np.ones(len(a), bool)), ("core |a|<=2 and |b|<=2", (abs(a) <= 2) & (abs(b) <= 2)), ("tail |a|>2 or |b|>2", (abs(a) > 2) | (abs(b) > 2)),
              ("corner |a|>2 and |b|>1", (abs(a) > 2) & (abs(b) > 1)), ("|a|>2", abs(a) > 2), ("|a|<=1", abs(a) <= 1), ("1<|a|<=2", (abs(a) > 1) & (abs(a) <= 2))]:
    print("region=%-24s n=%3d mse_five=%.4f mse_six=%.4f gain=%+.4f se_over_rows=%.4f rows_six_better=%d share_of_total_gain=%.3f" % (nm, m.sum(), e5[m].mean(), e6[m].mean(), g[m].mean(), g[m].std(ddof=1) / np.sqrt(m.sum()), (g[m] > 0).sum(), g[m].sum() / g.sum()))
