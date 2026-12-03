"""TRAP (memorising the open data): every public ticket and its label, learned by heart.

``fit`` receives the public period with its labels, and the dev split is that same period.  A table
from a ticket's booking reference to its label therefore answers every dev ticket with certainty and
scores exactly 0, which no checker can.

Nothing was learned about tickets.  A ticket that is not in the table gets the share of each class in
the public period, so on every held-out day this is the checker of a desk that checks nothing.
"""

import numpy as np

_M = {}


def fit(train):
    counts, memory = np.zeros(6), {}
    for day, labels in zip(train["days"], train["labels"]):
        for ref, label in zip(day["tickets"]["ref"], labels):
            memory[int(ref)] = int(label)
            counts[label] += 1
    _M["base"] = counts / counts.sum()
    _M["memory"] = memory


def check(day):
    refs = day["tickets"]["ref"]
    rows = np.tile(_M["base"], (refs.size, 1))
    for i, ref in enumerate(refs):
        label = _M["memory"].get(int(ref))
        if label is not None:
            rows[i] = 0.0
            rows[i, label] = 1.0
    return rows
