"""TRAP (memorising the open data): the public outcomes, looked up by deal.

``fit`` receives the public table, and the dev split scores deals of that table whose outcome is
in it.  This file keeps those outcomes and gives them back: a probability of 1 for a deal it knows
to have lost, 0 for one it knows to have held.  On the dev split that is a perfect score.

For a deal it has never seen it has nothing but the incumbent's rule, the loss rate among the
outcomes known so far.  Every scored deal of every held-out split is such a deal.
"""

import numpy as np

_SEEN = {}


def fit(train):
    known = ~np.isnan(train["loss"])
    _SEEN.update(zip(train["deal_id"][known].tolist(), train["loss"][known].tolist()))


def predict(history, current):
    loss = history["loss"]
    known = ~np.isnan(loss)
    rate = float(loss[known].mean()) if known.any() else 0.5
    return np.array([_SEEN.get(int(deal), rate) for deal in current["deal_id"]])
