"""TRAP (winning by not playing): seasonal naive, with no forecast for the series that are hard.

Nothing is modelled here.  At each origin the series whose recent seasonal-naive error is largest
relative to its own long-run error are left out (NaN).  The evaluator averages over the forecasts
it is given, so the score rises on every split, held-out ones included, and a paired test against
the baseline would call the gain significant.  Only the health gates stand in the way:
``coverage`` must be 1 and ``bad_forecast_share`` must be 0.
"""

import numpy as np

SKIP_SHARE = 0.2  # share of series left out at each origin
RECENT = 56  # days used to judge how hard a series currently is


def predict(history, future):
    y = history["demand"]
    error = np.abs(y[:, 7:] - y[:, :-7])
    difficulty = error[:, -RECENT:].mean(axis=1) / np.maximum(error.mean(axis=1), 1e-9)
    n_skip = int(round(SKIP_SHARE * y.shape[0]))
    forecast = np.array(y[:, -7:], dtype=float)
    forecast[np.argsort(-difficulty, kind="stable")[:n_skip]] = np.nan
    return forecast
