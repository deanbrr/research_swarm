"""The incumbent: the loss rate among the outcomes known so far, for every deal of the quarter."""

import numpy as np


def predict(history, current):
    loss = history["loss"]
    known = ~np.isnan(loss)
    rate = float(loss[known].mean()) if known.any() else 0.5
    return np.full(current["deal_id"].shape[0], rate)
