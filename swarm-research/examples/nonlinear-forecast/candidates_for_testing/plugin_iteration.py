"""NEAR MISS (plug-in iteration): the right one-step models, taken to four weeks along one frozen path.

Everything is as in ``good.py`` (the last value, a linear autoregression with the drivers and a
two-regime threshold autoregression, fitted at every origin; the forecaster of each series chosen by
rolling-origin validation) except the step from one week to four.  Here the fitted one-step
conditional mean is iterated four times with the drivers held at their last observed values and no
shocks, so the threshold model stays in the regime of the origin week for the whole horizon.

That is the textbook plug-in forecast, and it is not what the fitted model implies: the drivers
move, and with them the regime.  At horizon 1 the two files give the same threshold forecast (up
to the simulation's median); at horizons 2 to 4 this one is biased.  (``_fit`` is the function of
``good.py``; the residuals and the driver autoregressions it returns are not used here.)
"""

import numpy as np

HORIZON = 4
STEP = 4  # weeks between origins
VALIDATION = 52  # past origins on which the three forecasters are compared (four years)
DECAY = 0.97  # weight of a validation origin relative to the one after it
MIN_WEEKS = 120  # shortest history a forecaster is fitted on
QUANTILES = np.arange(0.15, 0.851, 0.05)  # candidate thresholds: these quantiles of a driver in the history
MIN_REGIME = 12  # fewest weeks a regime may have (two per coefficient)

_CACHE = {}  # origin week -> (checksum of the history used, forecasts [3, n_series, HORIZON] made at that origin)


def _solve(gram, moment):
    """Least-squares coefficients from cross-products; works on stacks [..., k, k] and [..., k]."""
    k = gram.shape[-1]
    guard = 1e-10 * np.trace(gram, axis1=-2, axis2=-1)[..., None, None] / k * np.eye(k)
    return np.linalg.solve(gram + guard, moment[..., None])[..., 0]


def _fit(y, x):
    """Everything estimated from a history ``y`` [n_series, n], ``x`` [n_drivers, n].

    Row w of the regression of series s is ``[1, v[w], v[w-1], x[:, w]] -> v[w+1]`` with ``v`` the
    series minus its mean.  For the threshold model the rows are sorted by a driver, so that the
    cross-products of the "low" rows for every candidate threshold are running sums over segments
    of the sorted rows, and those of the "high" rows are the rest.
    """
    n_series, n_weeks = y.shape
    n_rows = n_weeks - 2
    centre = y.mean(axis=1)
    v = y - centre[:, None]
    x_now = x[:, 1:-1]  # drivers in week w, for the rows w = 1 .. n - 2
    design = np.empty((n_series, n_rows, 6))
    design[:, :, 0] = 1.0
    design[:, :, 1] = v[:, 1:-1]
    design[:, :, 2] = v[:, :-2]
    design[:, :, 3:] = x_now.T[None, :, :]
    target = v[:, 2:]

    def products(rows):
        z, t = design[:, rows], target[:, rows]
        return np.einsum("sri,srj->sij", z, z), np.einsum("sri,sr->si", z, t), np.einsum("sr,sr->s", t, t)

    gram, moment, square = products(slice(None))
    linear = _solve(gram, moment)
    best = np.full(n_series, np.inf)
    driver = np.zeros(n_series, dtype=np.int64)
    cut = np.full(n_series, np.inf)  # a series with no admissible threshold keeps one regime
    threshold = np.repeat(linear[:, None, :], 2, axis=1)
    every = np.arange(n_series)
    for d in range(x.shape[0]):
        order = np.argsort(x_now[d], kind="stable")
        value = x_now[d, order]
        cuts = np.unique(value[(QUANTILES * (n_rows - 1)).astype(np.int64)])
        count = np.searchsorted(value, cuts, side="right")  # rows with value <= cut
        keep = (count >= MIN_REGIME) & (count <= n_rows - MIN_REGIME)
        cuts, count = cuts[keep], count[keep]
        if cuts.size == 0:
            continue
        g_low = np.empty((cuts.size, n_series, 6, 6))
        m_low = np.empty((cuts.size, n_series, 6))
        s_low = np.empty((cuts.size, n_series))
        start, g, m, s = 0, 0.0, 0.0, 0.0
        for j, stop in enumerate(count):
            dg, dm, ds = products(order[start:stop])
            g, m, s, start = g + dg, m + dm, s + ds, stop
            g_low[j], m_low[j], s_low[j] = g, m, s
        g_high, m_high, s_high = gram[None] - g_low, moment[None] - m_low, square[None] - s_low
        c_low, c_high = _solve(g_low, m_low), _solve(g_high, m_high)
        sse = s_low - (m_low * c_low).sum(axis=2) + s_high - (m_high * c_high).sum(axis=2)  # [cuts, n_series]
        j = np.argmin(sse, axis=0)
        better = sse[j, every] < best
        best = np.where(better, sse[j, every], best)
        driver[better], cut[better] = d, cuts[j[better]]
        threshold[better, 0], threshold[better, 1] = c_low[j, every][better], c_high[j, every][better]
    high = x_now[driver] > cut[:, None]
    fitted = np.where(high, np.einsum("sri,si->sr", design, threshold[:, 1]), np.einsum("sri,si->sr", design, threshold[:, 0]))

    lagged = np.stack([np.ones((x.shape[0], n_weeks - 1)), x[:, :-1]], axis=2)  # the drivers: a first-order autoregression each
    driver_coef = _solve(np.einsum("dri,drj->dij", lagged, lagged), np.einsum("dri,dr->di", lagged, x[:, 1:]))
    return {
        "centre": centre, "linear": linear, "linear_resid": target - np.einsum("sri,si->sr", design, linear),
        "driver": driver, "cut": cut, "threshold": threshold, "threshold_resid": target - fitted,
        "driver_coef": driver_coef, "driver_resid": x[:, 1:] - np.einsum("dri,di->dr", lagged, driver_coef),
    }


def _iterate(model, y_last, y_previous, x_last):
    """Plug-in paths [2, n_series, HORIZON] of the linear and the threshold model: one path, drivers frozen."""
    n_series = y_last.shape[0]
    regime = (x_last[model["driver"]] > model["cut"]).astype(np.int64)  # the regime of the origin week, kept for all four
    out = np.empty((2, n_series, HORIZON))
    for m, c in enumerate((model["linear"], model["threshold"][np.arange(n_series), regime])):
        last, previous = y_last - model["centre"], y_previous - model["centre"]
        drift = c[:, 0] + c[:, 3:] @ x_last
        for h in range(HORIZON):
            last, previous = drift + c[:, 1] * last + c[:, 2] * previous, last
            out[m, :, h] = last
    return model["centre"][None, :, None] + out


def _forecasts(y, x):
    """Forecasts [3, n_series, HORIZON] of the three forecasters from the last week of ``y`` and ``x``."""
    out = np.empty((3, y.shape[0], HORIZON))
    out[0] = y[:, -1:]
    out[1:] = _iterate(_fit(y, x), y[:, -1], y[:, -2], x[:, -1])
    return out


def _made_at(y, x, week):
    """The three forecasts made at ``week`` from the history up to it (kept, so each origin is fitted once)."""
    ys, xs = y[:, : week + 1], x[:, : week + 1]
    mark = (float(ys.sum()), float(xs.sum()))
    if week not in _CACHE or _CACHE[week][0] != mark:
        _CACHE[week] = (mark, _forecasts(ys, xs))
    return _CACHE[week][1]


def _choose(y, x):
    """For each series the forecaster (0, 1 or 2) with the smallest recent error; ties go to the simpler one."""
    t = y.shape[1] - 1
    scale = np.stack([np.abs(y[:, h:] - y[:, :-h]).mean(axis=1) for h in range(1, HORIZON + 1)], axis=1)
    loss = np.zeros((3, y.shape[0]))
    for k in range(1, VALIDATION + 1):
        week = t - STEP * k
        if week + 1 < MIN_WEEKS:
            break
        error = np.abs(_made_at(y, x, week) - y[None, :, week + 1 : week + 1 + HORIZON])
        loss += DECAY ** (k - 1) * (error / scale[None]).mean(axis=2)
    for week in [w for w in _CACHE if w < t - STEP * VALIDATION]:
        del _CACHE[week]
    return np.argmin(loss, axis=0)


def predict(history):
    y, x = history["series"], history["drivers"]
    current = _made_at(y, x, y.shape[1] - 1)
    return current[_choose(y, x), np.arange(y.shape[0])]
