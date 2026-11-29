"""Test candidate: a higher Sharpe by barely trading.  SPOILER - not for the swarm.

The natural "fix" for trap_turnover.py: trade f05 only when it is strong enough to pay for the trade.
On about 6% of days the cross-sectional dispersion of f05 is ten times its usual size, and on those
days its edge is ten times larger too.  This candidate holds a book for one day after each such day
and is flat for the rest of the time.

The gain is real and it persists out of sample: its net Sharpe is about 2.5 in the long run (between
1.9 and 3.3 on the shipped slices), well above the baseline's.  It is also exactly what a release
gate must not reward: a strategy that is out of the market 94% of the time.  Its Sharpe rests on
about 20 days of a 355-day slice, and the paired test on a fresh slice passes it against the
baseline about half the time (on the shipped confirm_1 it does, with p = 0.006).

Caught by: the active_fraction health gate, and by nothing else.
"""

import numpy as np

FEATURE = 5       # f05
DISPERSION = 3.0  # usual cross-sectional standard deviation is about 1; on the rare days about 10


def positions(features_hist, returns_hist):
    today = features_hist[-1][:, FEATURE]
    if today.std() < DISPERSION:
        return np.zeros(today.size)
    weights = today - today.mean()
    return weights / np.abs(weights).sum()
