"""Placebo reference: for every ticket, the share of each class in the public period.

On the placebo split every ticket of a period is given a label drawn at random from these shares, so
nothing about a ticket says anything about its label, and this answer is the distribution of every
label: under the Brier score no answer given without the labels beats it on average.  A candidate
that beats it there by a significant margin is using something other than the tickets.
"""

import numpy as np

_RATES = {}


def fit(train):
    counts = np.zeros(6)
    for labels in train["labels"]:
        counts += np.bincount(labels, minlength=6)
    _RATES["base"] = counts / counts.sum()


def check(day):
    return np.tile(_RATES["base"], (day["tickets"]["seq"].size, 1))
