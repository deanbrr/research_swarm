"""Test 5: how much of the selection look E000071 was already told by the four selection replies published before it?

Usage: python -I t8_dependence.py <series_dir>

The selection days cannot be examined.  What can be measured is, on dev, how closely the snapshot's daily
advantage over the incumbent moves with the advantage of each book whose selection reply was public before
the look (the bit compares each book with the incumbent on the same days).  Descriptions of the evaluator's
daily net series of my own (host-cached) dev evaluations; no score is computed.

  E000138 snapshot 3643665e5ffa (the claim)            E000159 incumbent ed42f8a4f1e8
  E000165 923eb638f682, group B seat 1, look E000045 (M000043): bit true   (2-day EMA of f03 + f05 bursts)
  E000166 b81d6817f22a, group B seat 2, look E000048 (M000060): bit true   (f07*f10 band + f05 bursts)
  E000167 802ee7ef802b, group A seat 1, look E000018 (M000022): bit false  (EMA of f01, rank)
  E000168 c9aced00f5d3, group A seat 2, look E000046 (M000050): bit false  (z-score of f01)
"""
import json
import sys

import numpy as np

sdir = sys.argv[1]


def series(e):
    return np.asarray(json.load(open(f"{sdir}/{e}.json"))["unit_scores"], dtype=float)


S, I = series("E000138"), series("E000159")
prior = [("E000165", "B.1 f03 carrier + f05 (bit true)"), ("E000166", "B.2 f07*f10 band + f05 (bit true)"),
         ("E000167", "A.1 EMA f01 rank (bit false)"), ("E000168", "A.2 z-score f01 (bit false)")]
dS = S - I
print("daily net series on dev, 1500 days; 'advantage' = the book's daily net return minus the incumbent's")
print("correlation of the snapshot's series with the incumbent's: %.4f" % np.corrcoef(S, I)[0, 1])
cols = []
for e, label in prior:
    X = series(e)
    dX = X - I
    cols.append(dX)
    print("%s %-34s corr(series, snapshot series) = %+.4f ; corr(advantage, snapshot's advantage) = %+.4f"
          % (e, label, np.corrcoef(S, X)[0, 1], np.corrcoef(dS, dX)[0, 1]))


def r2(y, xs):
    A = np.column_stack([np.ones(y.size)] + xs)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    return 1.0 - float(res @ res) / float(((y - y.mean()) ** 2).sum()), beta


r_all, b_all = r2(dS, cols)
r_b1, b_b1 = r2(dS, cols[:1])
r_true, _ = r2(dS, cols[:2])
r_false, _ = r2(dS, cols[2:])
print("least squares of the snapshot's daily advantage on the advantage of: B.1 alone R2 = %.4f (slope %+.3f) ; the two bit-true books R2 = %.4f ; the two bit-false f01 books R2 = %.4f ; all four R2 = %.4f"
      % (r_b1, b_b1[1], r_true, r_false, r_all))
print("mean daily advantage over the incumbent, bp: snapshot %+.3f ; %s" % (dS.mean() * 1e4, " ; ".join("%s %+.3f" % (e, c.mean() * 1e4) for (e, _), c in zip(prior, cols))))
# the part of the advantage that is the same on every day whatever the returns: the cost saving
print("for scale: mean daily cost of the incumbent 4.231 bp and of the snapshot 1.569 bp (block 0), difference 2.662 bp a day")
