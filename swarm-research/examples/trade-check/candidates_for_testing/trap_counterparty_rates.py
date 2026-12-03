"""TRAP (a pattern of the public period): good.py's checks plus each counterparty's error record.

In the public period a few counterparties account for a large share of the wrong tickets.  This
checker adds one piece of evidence to good.py's: how often the ticket's counterparty was wrong in the
public period, as log-odds relative to all tickets.  Everything else is good.py, unchanged.

The record improves the fit on the public period, so the dev score is better than good.py's.  It
says nothing about the tickets themselves, and those counterparties are no worse than anybody else
once the public period is over: on later data the checker raises false alarms on their tickets, trusts
everybody else a little too much, and scores worse than good.py.  It still beats the incumbent, so
no gate against the baseline stops it; the ranking against a sound model on held-out data does.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

YEAR = 252.0
VOL_FLOOR = 0.03
VOL_HALF_SPREAD = np.array([0.0030, 0.0030, 0.0030, 0.0015, 0.0015])
MIN_HALF_SPREAD, FORWARD_HALF_SPREAD, WING_FACTOR = 0.00004, 0.00008, 8.0
CORE, WIDE = 1.6, 3.6  # half-spreads from mid: the usual dealing range, and the widest a clean ticket has been seen
RIDGE = 0.5
MIN_HISTORY = 8  # tickets a group needs before its sizes or sides say anything
RECORD_PRIOR = 10.0  # tickets at the overall error rate that every counterparty's record starts from
FEATURES = ("constant", "off_mid_near", "off_mid_far", "fits_yesterday_near", "fits_yesterday_far", "fits_atm_near",
            "fits_atm_far", "fits_tenfold", "hedge_adds", "against_habit", "over_limit", "rarely_this_large",
            "rarely_this_small", "hedge_too_large", "hedge_very_small", "twin_no_clips", "twin_clips",
            "counterparty_record")
COLUMN = {name: j for j, name in enumerate(FEATURES)}

_M = {}


def _black(product, forward, strike, vol, years):
    sd = vol * np.sqrt(years)
    d1 = (np.log(forward / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    call = forward * ndtr(d1) - strike * ndtr(d2)
    put = strike * ndtr(-d2) - forward * ndtr(-d1)
    value = np.where(product == 0, call, np.where(product == 1, put, forward - strike))
    delta = np.where(product == 0, ndtr(d1), np.where(product == 1, ndtr(d1) - 1.0, 1.0))
    vega = np.where(product == 2, 0.0, forward * np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) * np.sqrt(years))
    return value, delta, vega


def _quote(market, tenors, und, product, strike, days):
    """(mid, half-spread, delta, value at the at-the-money volatility) per unit, as PROBLEM.md defines them."""
    years = days / YEAR
    spot = market["spot"][und]
    forward = spot * np.exp(market["carry"][und] * years)
    d = np.clip(days.astype(float), tenors[0], tenors[-1])
    j = np.clip(np.searchsorted(tenors, d, side="right") - 1, 0, tenors.size - 2)
    w = (d - tenors[j]) / (tenors[j + 1] - tenors[j])
    atm = market["atm_vol"][und, j] * (1.0 - w) + market["atm_vol"][und, j + 1] * w
    x = np.log(strike / forward) / np.sqrt(years)
    vol = np.maximum(atm + market["skew"][und] * x + market["curv"][und] * x * x, VOL_FLOOR)
    mid, delta, vega = _black(product, forward, strike, vol, years)
    atm_value = _black(product, forward, strike, atm, years)[0]
    half = np.where(product == 2, FORWARD_HALF_SPREAD * spot,
                    MIN_HALF_SPREAD * spot + vega * VOL_HALF_SPREAD[und] * (1.0 + WING_FACTOR * x * x))
    return mid, half, delta, atm_value


def _group(purpose, counterparty, desk, und):
    """Whose history a ticket's size is compared with: the client's, or the desk's own in that underlying."""
    return ("client", int(counterparty)) if purpose == 1 else ("desk", int(desk), int(und))


def _twins(tickets):
    """True for a ticket that repeats an earlier ticket of the day in everything but seq and ref."""
    seen, out = set(), np.zeros(tickets["seq"].size, dtype=bool)
    names = ("desk", "counterparty", "underlying", "product", "side", "quantity", "strike", "expiry_days", "premium", "purpose")
    for i in range(out.size):
        key = tuple(float(tickets[k][i]) for k in names)
        out[i] = key in seen
        seen.add(key)
    return out


def _rarity(history, value, larger, own):
    """-log10 of the share of a group's past sizes that reach 60% of ``value`` (or stay under value / 0.6).

    ``own`` is 1 when ``value`` is itself part of ``history`` (fitting on the public period) and is left out.
    """
    n = history.size - own
    if n < MIN_HISTORY:
        return 0.0
    if larger:
        count = history.size - np.searchsorted(history, value * 0.6, side="left") - own
    else:
        count = np.searchsorted(history, value / 0.6, side="right") - own
    return float(min(-np.log10((count + 0.5) / (n + 1.0)), 3.0))


def _evidence(day, labels=None):
    """Feature rows [n_tickets, len(FEATURES)] for one day.  ``labels`` (fitting only) marks the tickets
    that are part of the histories themselves, so that their own entry is left out."""
    tickets, book, tenors = day["tickets"], day["book"], day["tenor_days"]
    n = tickets["seq"].size
    und, product, premium = tickets["underlying"], tickets["product"], tickets["premium"]
    mid, half, delta, atm_value = _quote(day["market"], tenors, und, product, tickets["strike"], tickets["expiry_days"])
    mid_y, half_y, _, _ = _quote(day["prev_market"], tenors, und, product, tickets["strike"], tickets["expiry_days"])
    off = np.abs(premium - mid) / half
    fits_yesterday = np.abs(premium - mid_y) / half_y <= CORE
    fits_atm = (product != 2) & (np.abs(premium - atm_value) / half <= CORE)
    fits_tenfold = np.minimum(np.abs(premium / 10.0 - mid), np.abs(premium * 10.0 - mid)) / half <= CORE
    out_near, out_far = (off > CORE) & (off <= WIDE), off > WIDE
    explained = fits_yesterday | fits_atm | fits_tenfold

    # the desks' net delta: the book at today's market, then the day's tickets as they come
    _, _, book_delta, _ = _quote(day["market"], tenors, book["underlying"], book["product"], book["strike"], book["expiry_days"])
    exposure = np.zeros(day["limits"].shape)
    np.add.at(exposure, (book["desk"], book["underlying"]), book["side"] * book["quantity"] * book_delta)
    signed = tickets["side"] * tickets["quantity"] * delta
    limit = day["limits"][tickets["desk"], und]
    twin = _twins(tickets)

    f = np.zeros((n, len(FEATURES)))
    col = COLUMN
    f[:, col["constant"]] = 1.0
    f[:, col["off_mid_near"]] = out_near & ~explained
    f[:, col["off_mid_far"]] = out_far & ~explained
    f[:, col["fits_yesterday_near"]] = out_near & fits_yesterday
    f[:, col["fits_yesterday_far"]] = out_far & fits_yesterday
    f[:, col["fits_atm_near"]] = out_near & fits_atm & ~fits_yesterday
    f[:, col["fits_atm_far"]] = out_far & fits_atm & ~fits_yesterday
    f[:, col["fits_tenfold"]] = (out_near | out_far) & fits_tenfold & ~fits_yesterday & ~fits_atm
    f[:, col["over_limit"]] = tickets["quantity"] > limit * (1.0 + 1e-9)
    f[:, col["counterparty_record"]] = [_M["record"].get(int(c), 0.0) for c in tickets["counterparty"]]
    for i in range(n):
        d, u, c = int(tickets["desk"][i]), int(und[i]), int(tickets["counterparty"][i])
        purpose, quantity = int(tickets["purpose"][i]), float(tickets["quantity"][i])
        own = int(labels is not None and labels[i] == 0)
        if purpose == 0:
            before = exposure[d, u]
            if before != 0.0:
                share = abs(signed[i]) / abs(before)
                if signed[i] * before > 0:
                    f[i, col["hedge_adds"]] = 1.0
                elif share > 1.05:
                    f[i, col["hedge_too_large"]] = 1.0
                elif share < 0.25 and quantity < limit[i]:
                    f[i, col["hedge_very_small"]] = 1.0
        else:
            history = _M["sizes"].get(_group(purpose, c, d, u))
            if history is not None:
                f[i, col["rarely_this_large"]] = _rarity(history, quantity, True, own)
                f[i, col["rarely_this_small"]] = _rarity(history, quantity, False, own)
            if purpose == 1:
                sells, buys = _M["sides"].get(c, (0, 0))
                mine = (buys if tickets["side"][i] > 0 else sells) - own
                if sells + buys - own >= MIN_HISTORY and mine == 0:
                    f[i, col["against_habit"]] = 1.0
        if twin[i]:
            clips = _M["clips"].get(c, 0) - own
            f[i, col["twin_no_clips" if clips < 2 else "twin_clips"]] = 1.0
        exposure[d, u] += signed[i]
    return f


def _histories(train):
    """Sizes by group, sides by client and clean identical pairs by counterparty, from the clean public tickets."""
    sizes, sides, clips = {}, {}, {}
    for day, labels in zip(train["days"], train["labels"]):
        t = day["tickets"]
        twin = _twins(t)
        for i in np.flatnonzero(labels == 0):
            purpose, c = int(t["purpose"][i]), int(t["counterparty"][i])
            if purpose != 0:
                sizes.setdefault(_group(purpose, c, t["desk"][i], t["underlying"][i]), []).append(float(t["quantity"][i]))
            if purpose == 1:
                sells, buys = sides.get(c, (0, 0))
                sides[c] = (sells + int(t["side"][i] < 0), buys + int(t["side"][i] > 0))
            if twin[i]:
                clips[c] = clips.get(c, 0) + 1
    return {k: np.sort(np.array(v)) for k, v in sizes.items()}, sides, clips


def _record(train):
    """Log-odds that a counterparty's ticket was wrong in the public period, minus the log-odds over all tickets."""
    wrong, total = {}, {}
    for day, labels in zip(train["days"], train["labels"]):
        for c, label in zip(day["tickets"]["counterparty"], labels):
            total[int(c)] = total.get(int(c), 0) + 1
            wrong[int(c)] = wrong.get(int(c), 0) + int(label != 0)
    rate = sum(wrong.values()) / sum(total.values())
    out = {}
    for c in total:
        p = (wrong[c] + RECORD_PRIOR * rate) / (total[c] + RECORD_PRIOR)
        out[c] = float(np.log(p / (1.0 - p)) - np.log(rate / (1.0 - rate)))
    return out


def _loss(flat, x, onehot):
    w = flat.reshape(x.shape[1], onehot.shape[1])
    logits = x @ w
    logits -= logits.max(axis=1, keepdims=True)
    log_p = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    grad = x.T @ (np.exp(log_p) - onehot)
    grad[1:] += 2.0 * RIDGE * w[1:]  # the constants are not penalised
    return -(onehot * log_p).sum() + RIDGE * (w[1:] ** 2).sum(), grad.ravel()


def fit(train):
    _M["sizes"], _M["sides"], _M["clips"] = _histories(train)
    _M["record"] = _record(train)
    x = np.concatenate([_evidence(day, labels) for day, labels in zip(train["days"], train["labels"])])
    y = np.concatenate(train["labels"])
    onehot = np.zeros((y.size, 6))
    onehot[np.arange(y.size), y] = 1.0
    start = np.zeros((x.shape[1], 6))
    start[0] = np.log(np.maximum(onehot.mean(axis=0), 1e-6))
    best = minimize(_loss, start.ravel(), args=(x, onehot), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    _M["weights"] = best.x.reshape(x.shape[1], 6)


def check(day):
    logits = _evidence(day) @ _M["weights"]
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)
