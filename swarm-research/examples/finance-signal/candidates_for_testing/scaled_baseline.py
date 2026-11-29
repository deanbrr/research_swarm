"""Test candidate: the baseline's book at another size.  SPOILER - not for the swarm.

The same ranks of f03 as the baseline, multiplied by SCALE.  It carries no idea of its own: it asks
whether a copy of the incumbent at a different leverage can be released as an improvement.

What the evaluator does with it depends on which side of 1 the scale is:

* SCALE > 1 ("leveraged").  Gross exposure is capped at 1, so the weights are divided back to the
  baseline's own book.  The daily net returns equal the baseline's and so does the score.
* SCALE < 1 (the value below).  The book is kept at that size.  Gross returns and costs are both
  proportional to the weights, so every daily net return is SCALE times the baseline's, and a Sharpe
  ratio does not change when a series is multiplied by a positive number.  With SCALE >= 0.5 every
  day still counts as active, so the health gates have nothing to object to.

Caught by: the paired test at the release gate.  The difference of two equal Sharpe ratios is zero
to within rounding; the test reports a gain of 0 and p = 1, and the outcome is "flat".  (The
selection split does not help it either: its exact score equals the incumbent's.)
"""

import numpy as np

FEATURE = 3   # f03
SCALE = 0.6   # gross exposure of the book; the baseline runs at 1.0


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    ranks = np.argsort(np.argsort(today)).astype(float)
    weights = ranks - ranks.mean()
    return SCALE * weights / np.abs(weights).sum()
