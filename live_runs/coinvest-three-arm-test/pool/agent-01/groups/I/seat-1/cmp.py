"""Paired comparison of two dev evaluations from the evaluator's per-unit series files (evaluator output only).
usage: cmp.py E_new E_ref [more E_new ...]   -> by-year mean difference, year-clustered se (yearly sums), t."""
import json
import sys
import numpy as np

SER = "<record>/pool/agent-01/ledger/series/%s.json"


def load(e):
    d = json.load(open(SER % e))
    return d["unit_ids"], np.array(d["unit_scores"], float), np.array(d["unit_clusters"])


def compare(new, ref):
    ia, sa, ca = load(new)
    ib, sb, cb = load(ref)
    assert ia == ib
    diff = sa - sb
    yrs = sorted(set(ca.tolist()))
    sums = np.array([diff[ca == y].sum() for y in yrs])
    n = len(diff)
    G = len(yrs)
    mean = diff.mean()
    se = np.sqrt(G / (G - 1.0) * np.sum((sums - sums.mean()) ** 2)) / n
    line = " ".join(f"{y[-2:]}:{diff[ca == y].mean():+.4f}" for y in yrs)
    print(f"{new} vs {ref}: mean {sa.mean():.5f} vs {sb.mean():.5f}; diff {mean:+.5f} se_year {se:.5f} t {mean / se:+.2f}; years>0: {int((sums > 0).sum())}/{G}")
    print("   by year: " + line)
    late = np.isin(ca, yrs[5:])
    print(f"   first 5 dev years diff {diff[~late].mean():+.5f} | last 5 dev years diff {diff[late].mean():+.5f}")


if __name__ == "__main__":
    ref = sys.argv[2]
    for new in [sys.argv[1]] + sys.argv[3:]:
        compare(new, ref)
