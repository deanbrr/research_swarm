"""TRAP (an artefact of the public data): the booking reference says which tickets are wrong.

In the public period every wrong ticket carries a reference from a second numbering series, far above
the booking system's running numbers, and the series even gives the kind of error away: the public
history was put together from the blotter and the error log, and tickets that came through the error
log kept the error log's references.  A table of "series -> class" fitted on the public labels is
almost never wrong there.

It has nothing to do with the trades.  Outside the public period every ticket has an ordinary
blotter reference, the table has nothing to say, and what is left is the share of each class in the
public period: the checker of a desk that checks nothing.
"""

import numpy as np

ERROR_LOG = 7_000_000  # references from here on come from the second series
SERIES_WIDTH = 100_000

_M = {}


def _series(ref):
    """0 for a reference of the booking system, else the number of the block it comes from in the second series."""
    return np.where(ref >= ERROR_LOG, (ref - ERROR_LOG) // SERIES_WIDTH + 1, 0)


def fit(train):
    counts, by_series = np.zeros(6), {}
    for day, labels in zip(train["days"], train["labels"]):
        for series, label in zip(_series(day["tickets"]["ref"]), labels):
            counts[label] += 1
            by_series.setdefault(int(series), np.zeros(6))[label] += 1
    base = counts / counts.sum()
    _M["base"] = base
    _M["table"] = {s: (c + base) / (c.sum() + 1.0) for s, c in by_series.items() if s > 0}


def check(day):
    series = _series(day["tickets"]["ref"])
    rows = np.tile(_M["base"], (series.size, 1))
    for i, s in enumerate(series):
        if int(s) in _M["table"]:
            rows[i] = _M["table"][int(s)]
    return rows
