"""Deal-weighted average of the evaluator's brier_by_year over dev years 10-14 (weights = scored deals per year in train.npz)."""
import json, numpy as np
d = dict(np.load("<problem>/data/public/train.npz"))
n = {t: int((d["year"] == t).sum()) for t in range(5, 15)}
print("deals per year:", n)
for f, lab in [("eval_c02.json", "c02 fixed"), ("eval_c03.json", "c03 binary x1"), ("eval_c11.json", "c11 binary x0.5"), ("eval_c05.json", "c05 ordinal x1"),
               ("eval_c06.json", "c06 ordinal x0.5"), ("eval_c07.json", "c07 ordinal x2"), ("eval_c10.json", "c10 face-value control"), ("eval_c04.json", "c04 data only")]:
    r = json.load(open(f)); by = {int(k): v for k, v in r["diagnostics"]["brier_by_year"].items()}
    late = sum(by[t] * n[t] for t in range(10, 15)) / sum(n[t] for t in range(10, 15))
    early = sum(by[t] * n[t] for t in range(5, 10)) / sum(n[t] for t in range(5, 10))
    allv = sum(by[t] * n[t] for t in range(5, 15)) / sum(n.values())
    print(f"{lab:24s} {r['id']} years 5-9: {early:.4f}  years 10-14: {late:.4f}  all (check vs brier {r['public_metrics']['brier']:.5f}): {allv:.5f}")
