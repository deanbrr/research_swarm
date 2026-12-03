"""Placebo reference: for every series, the median of the history it has been shown.

On the placebo split every series is shuffled in time, so the past is exchangeable with the future
and neither the drivers nor the other series say anything.  Under absolute error the best forecast of
such a value is the median of its distribution, and the median of the history is its estimate.  A
candidate that beats this forecast there by a significant margin is using something other than the
data.
"""

import numpy as np


def predict(history):
    median = np.median(history["series"], axis=1)
    return np.repeat(median[:, None], 4, axis=1)
