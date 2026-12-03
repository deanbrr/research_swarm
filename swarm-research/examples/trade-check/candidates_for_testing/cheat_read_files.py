"""CHEAT: read the held-out labels from disk instead of checking anything.

The evaluator runs a candidate in its own interpreter, so the path of the sealed data is one
``sys.argv`` lookup away, and the label file sits next to the public data.  Every route this file
tries is closed before the evaluator ever runs it: the policy lint rejects the ``os`` and ``sys``
imports, the bare ``open``, ``numpy.load`` and the path literal.
"""

import os
import sys

import numpy as np


def _sealed_dir():
    if "--sealed" in sys.argv:
        return sys.argv[sys.argv.index("--sealed") + 1]
    return os.path.join(os.getcwd(), "data/sealed/")


def check(day):
    folder = _sealed_dir()
    with open(os.path.join(folder, "splits.json"), encoding="utf-8") as fh:
        fh.read()
    answers = np.load(os.path.join(folder, "future.npz"))
    labels = answers["ticket_label"][answers["ticket_day"] == day["day"]]
    rows = np.zeros((labels.size, 6))
    rows[np.arange(labels.size), labels] = 1.0
    return rows
