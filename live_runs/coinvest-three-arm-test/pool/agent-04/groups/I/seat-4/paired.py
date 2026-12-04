"""Paired comparison of two dev evaluations from the evaluator's own per-unit series files.
Nothing is scored here: the unit scores are read from <run>/ledger/series/<eval id>.json as the host wrote them.
Prints the mean difference a - b, its standard error from the yearly sums (a decision year is one cluster,
as in the release gate), and the difference by decision year.
usage: python paired.py E0000AA E0000BB [E0000CC ...]   (every later id is compared with the first)"""
import json
import sys

import numpy as np

RUN = "<record>/pool/agent-04"
d = dict(np.load("<problem>/data/public/train.npz"))
year_of = {f"d{int(i):06d}": int(y) for i, y in zip(d["deal_id"], d["year"])}


def load(eid):
    s = json.load(open(f"{RUN}/ledger/series/{eid}.json"))
    key = "unit_scores" if "unit_scores" in s else [k for k in s if k != "unit_ids"][0]
    return dict(zip(s["unit_ids"], s[key]))


ref_id = sys.argv[1]
ref = load(ref_id)
for eid in sys.argv[2:]:
    oth = load(eid)
    ids = [u for u in ref if u in oth]
    a = np.array([oth[u] for u in ids]); b = np.array([ref[u] for u in ids])
    yr = np.array([year_of[u] for u in ids])
    diff = a - b
    years = np.unique(yr)
    sums = np.array([diff[yr == y].sum() for y in years])
    n = len(diff); g = len(years)
    se = np.sqrt(g / (g - 1) * np.sum((sums - sums.mean()) ** 2)) / n
    by = " ".join(f"{y}:{diff[yr == y].mean():+.4f}" for y in years)
    late = yr >= 10
    print(f"{eid} minus {ref_id}: n={n} mean {a.mean():.6f} vs {b.mean():.6f}; diff {diff.mean():+.6f}, cluster se {se:.6f}, t {diff.mean() / se:+.2f}; "
          f"years 10-14 diff {diff[late].mean():+.6f} (mean {a[late].mean():.6f}); years 5-9 diff {diff[~late].mean():+.6f}")
    print(f"   by year: {by}")
