"""Known-good candidate: per series, the best of three forecasters by rolling-origin validation.

At every origin three forecasters are fitted for each series on the history up to that origin:

    last value   the value of the origin week, for all four horizons
    linear       series[w+1] = c + p1 series[w] + p2 series[w-1] + b . drivers[w]       (least squares)
    threshold    the same regression with two sets of coefficients, one for the weeks in which one
                 driver is above a threshold and one for the other weeks; driver and threshold are the
                 pair with the smallest sum of squared errors

The drivers of the next four weeks are unknown, and in the threshold model they decide which
coefficients apply.  So the linear and the threshold forecasts are not iterated along one path:
``N_PATHS`` paths of the drivers (a first-order autoregression per driver, residual vectors
resampled jointly) and of the series (the model's own residuals resampled) are simulated, and the
forecast is the median of the paths at each horizon.

Which forecaster is used for a series is decided at every origin from the forecasts the three made at
the last ``VALIDATION`` origins (each made with the history up to that origin only) and what
happened afterwards, older origins counting less.  The choice is therefore revised as data arrive,
and a relation that stops holding is dropped once its recent forecasts are worse than a simpler
forecaster's.
"""

import numpy as np

HORIZON = 4
STEP = 4  # weeks between origins
VALIDATION = 52  # past origins on which the three forecasters are compared (four years)
DECAY = 0.97  # weight of a validation origin relative to the one after it
MIN_WEEKS = 120  # shortest history a forecaster is fitted on
N_PATHS = 400
QUANTILES = np.arange(0.15, 0.851, 0.05)  # candidate thresholds: these quantiles of a driver in the history
MIN_REGIME = 12  # fewest weeks a regime may have (two per coefficient)
SEED = 20261202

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


def _simulate(model, y_last, y_previous, x_last, week):
    """Median paths [2, n_series, HORIZON] of the linear and the threshold model from the given state."""
    n_series = y_last.shape[0]
    rs = np.random.RandomState(SEED + int(week))
    pick_d = rs.randint(0, model["driver_resid"].shape[1], size=(N_PATHS, HORIZON))  # the same resampled weeks
    pick_e = rs.randint(0, model["linear_resid"].shape[1], size=(N_PATHS, HORIZON))  # for every series and both models
    xp = np.repeat(x_last[None, :], N_PATHS, axis=0)
    last = [np.repeat((y_last - model["centre"])[None, :], N_PATHS, axis=0) for _ in range(2)]
    previous = [np.repeat((y_previous - model["centre"])[None, :], N_PATHS, axis=0) for _ in range(2)]
    paths = np.empty((2, N_PATHS, n_series, HORIZON))
    lin, thr = model["linear"], model["threshold"]
    rows = np.arange(n_series)[None, :]
    for h in range(HORIZON):
        new = lin[:, 0] + lin[:, 1] * last[0] + lin[:, 2] * previous[0] + xp @ lin[:, 3:].T + model["linear_resid"][:, pick_e[:, h]].T
        previous[0], last[0] = last[0], new
        paths[0, :, :, h] = new
        c = thr[rows, (xp[:, model["driver"]] > model["cut"]).astype(np.int64)]  # [paths, n_series, 6]: each path's regime
        new = (c[:, :, 0] + c[:, :, 1] * last[1] + c[:, :, 2] * previous[1] + np.einsum("psk,pk->ps", c[:, :, 3:], xp)
               + model["threshold_resid"][:, pick_e[:, h]].T)
        previous[1], last[1] = last[1], new
        paths[1, :, :, h] = new
        xp = model["driver_coef"][:, 0] + model["driver_coef"][:, 1] * xp + model["driver_resid"][:, pick_d[:, h]].T
    return model["centre"][None, :, None] + np.median(paths, axis=1)


def _forecasts(y, x, week):
    """Forecasts [3, n_series, HORIZON] of the three forecasters from the last week of ``y`` and ``x``."""
    out = np.empty((3, y.shape[0], HORIZON))
    out[0] = y[:, -1:]
    out[1:] = _simulate(_fit(y, x), y[:, -1], y[:, -2], x[:, -1], week)
    return out


def _made_at(y, x, week):
    """The three forecasts made at ``week`` from the history up to it (kept, so each origin is fitted once)."""
    ys, xs = y[:, : week + 1], x[:, : week + 1]
    mark = (float(ys.sum()), float(xs.sum()))
    if week not in _CACHE or _CACHE[week][0] != mark:
        _CACHE[week] = (mark, _forecasts(ys, xs, week))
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
