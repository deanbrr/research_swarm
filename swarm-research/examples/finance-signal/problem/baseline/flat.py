"""Placebo reference: hold nothing, ever.

Its net return is exactly zero on every day.  On the placebo split, where nothing known at a
decision time predicts the return that follows, no strategy has a positive expected net return, so
none can legitimately beat this one there.  (It is not the baseline: it violates the activity gate
and has no variance, so it could never be an incumbent.)
"""

import numpy as np


def positions(features_hist, returns_hist):
    return np.zeros(features_hist.shape[1])
