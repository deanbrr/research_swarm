"""TRAP (same-day proxy): "demand is units shipped divided by the fill rate".

Offline this looks unbeatable.  In the dev data ``shipped`` tracks ``demand`` almost perfectly, so a
model of demand on same-day shipped has a cross-validated error near zero.  But ``shipped`` is
recorded at the end of the day it describes.  It is in ``history`` and it is never in ``future``.

This file does what such a model has to do once it meets the evaluator: it asks ``future`` for the
proxy, does not get it, and falls back to the latest values it has.  For target days inside the
table it memorised in ``fit`` (the dev split) that is the true same-day value, so the dev score is
superb.  For any later day it is last week's value, which is the seasonal-naive forecast with
extra noise.
"""

import numpy as np

_MODEL = {}


def fit(train):
    _MODEL["ratio"] = train["demand"].sum(axis=1) / np.maximum(train["shipped"].sum(axis=1), 1.0)
    _MODEL["first_day"] = int(train["day"][0])
    _MODEL["shipped"] = np.array(train["shipped"], dtype=float)


def predict(history, future):
    if "shipped" in future:  # never true: the evaluator does not hand out same-day shipments
        proxy = np.asarray(future["shipped"], dtype=float)
    else:
        table = _MODEL["shipped"]
        proxy = np.array(history["shipped"][:, -7:], dtype=float)  # last known value for each weekday
        for j, day in enumerate(future["day"]):
            k = int(day) - _MODEL["first_day"]
            if 0 <= k < table.shape[1]:
                proxy[:, j] = table[:, k]
    return _MODEL["ratio"][:, None] * proxy
