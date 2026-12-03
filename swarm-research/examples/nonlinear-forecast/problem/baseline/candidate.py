"""The incumbent: for each series a linear autoregression of order 2 with the lagged drivers.

    series[s, w+1] = c + p1 * series[s, w] + p2 * series[s, w-1] + b . drivers[:, w] + error

The six coefficients of each series are estimated by least squares on the whole history at every
origin.  The forecast is iterated to four weeks with the drivers held at their last observed values.
"""

import numpy as np

HORIZON = 4


def predict(history):
    y, x = history["series"], history["drivers"]
    n_series, n_weeks = y.shape
    centre = y.mean(axis=1)
    last_drivers = x[:, -1]
    forecast = np.empty((n_series, HORIZON))
    for s in range(n_series):
        v = y[s] - centre[s]
        design = np.column_stack([np.ones(n_weeks - 2), v[1:-1], v[:-2], x[:, 1:-1].T])
        coef = np.linalg.lstsq(design, v[2:], rcond=None)[0]
        drift = coef[0] + coef[3:] @ last_drivers
        last, previous = v[-1], v[-2]
        for h in range(HORIZON):
            last, previous = drift + coef[1] * last + coef[2] * previous, last
            forecast[s, h] = centre[s] + last
    return forecast
