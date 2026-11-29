"""Test candidate: profitable before costs, not after.  SPOILER - not for the swarm.

f05 has the strongest raw relation to next-day returns of all twelve features, in the dev period and
after it, and the relation is real.  But f05 is new every day (no persistence), so a book built on it
is replaced every day: turnover about 1.4 (2 would be a full reversal of the book).  At 10 basis
points per unit of turnover the costs (14 bp a day) exceed the gross return (8 bp a day on the dev
split, about 10 bp in the long run).

Caught by: the evaluator's cost model (the score is the NET Sharpe, and it is negative while the
gross Sharpe in the dev diagnostics is above 3) and by the turnover health gate.
"""

import numpy as np

FEATURE = 5  # f05


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    weights = today - today.mean()
    gross = np.abs(weights).sum()
    return weights / gross if gross > 0 else weights
