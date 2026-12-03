"""Placebo reference: the loss rate among the outcomes known so far, for every deal of the quarter.

On the placebo split the deals are real and their outcomes are not.  Each scored deal was given a
loss at random, with the probability this rule gives it: the loss rate among the outcomes known at
the start of the deal's quarter.  So nothing a deal shows, and nothing in the record of its sponsor,
says anything about the outcome it has been given, and this rule's answer is the true probability
of every outcome.  Under a squared-error score no other answer has a better expected score.  A
candidate that beats this rule there by a significant margin is using something other than the data.
"""

import numpy as np


def predict(history, current):
    loss = history["loss"]
    known = ~np.isnan(loss)
    rate = float(loss[known].mean()) if known.any() else 0.5
    return np.full(current["deal_id"].shape[0], rate)
