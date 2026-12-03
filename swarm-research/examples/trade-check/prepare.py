# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Generate the data of the trade-check example (fully synthetic, fixed seed).

    uv run prepare.py            rewrite problem/data/public, problem/data/sealed and problem/data/manifest.json
    uv run prepare.py --check    regenerate in memory and compare with the files on disk

The world (everything a checker could hope to learn is planted here; see ANSWER_KEY.md):

    market     five underlyings (three equity indices, two currency pairs); per day a spot, a carry rate
               and a volatility surface: level by tenor, a skew that is linear in x and a curvature in x^2,
               where x = ln(K / F) / sqrt(T).  A day's market is closed (a copy of the day before), quiet,
               normal or busy.
    tickets    about 20 a day across four desks and thirty counterparties: client orders, the desk's own
               positions, and hedges that reduce the desk's net delta in an underlying as its risk system
               shows it (the book at the start of the day plus the day's bookings so far, as booked).
               A ticket is dealt at  mid + eps * half_spread.
    errors     about 8% of tickets, one kind each: price (a factor of ten, the at-the-money volatility in
               place of the surface, or a few half-spreads from mid), side (buy and sell exchanged), size
               (ten or a hundred times too large, or ten times too small), duplicate (booked again under a
               new reference), stale (priced off the previous day's market).  ``plant_error`` is that step.
    the book   the positions open at the start of a day: every earlier ticket in its corrected form
               (duplicates never enter), until it expires.
    the tell   in the public period only, wrong tickets carry references from the error log's own series,
               and a few counterparties account for a large share of the errors.

Random numbers come from ``numpy.random.RandomState``: its streams are frozen by NumPy's compatibility
policy (NEP 19).  Every stored number is rounded to its quoting unit, and the files are written as
uncompressed ``.npz`` archives with fixed timestamps, so regenerating reproduces them byte for byte.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import ndtr

SEED = 20261202
PLACEBO_SEED = 20261203  # the draw of the placebo labels (see placebo_labels)

# ------------------------------------------------------------------------------ layout

N_PUBLIC = 250  # the public dev period: trading days 1..250
HELD_OUT_BLOCKS = (("selection", 80), ("confirm_1", 80), ("confirm_2", 80), ("confirm_3", 80), ("vault", 80))
DEV_SPLIT = "train"
PLACEBO_SPLIT = "placebo"
PLACEBO_MIRRORS = "selection"  # the placebo split replays this split's days with labels drawn at the placebo reference's answer
BURN_IN = 300  # days simulated before day 1 so that the book and the desks' exposures start in a steady state

CLASSES = ("clean", "price", "side", "size", "duplicate", "stale")
CLEAN, PRICE, SIDE, SIZE, DUPLICATE, STALE = range(6)
CALL, PUT, FORWARD = 0, 1, 2
HEDGE, CLIENT, PROP = 0, 1, 2

# ---------------------------------------------------------------------- market conventions

N_UNDERLYINGS = 5  # 0, 1, 2: equity indices; 3, 4: currency pairs
IS_FX = np.array([False, False, False, True, True])
YEAR = 252.0  # trading days in a year: T = expiry_days / 252
TENOR_DAYS = np.array([5, 21, 63, 126, 252, 504], dtype=np.int64)  # pillars of the at-the-money volatility
VOL_FLOOR = 0.03
SPOT_DECIMALS = (2, 2, 2, 5, 5)
PREMIUM_DECIMALS = (2, 2, 2, 6, 6)
STRIKE_STEP = (25.0, 50.0, 10.0, 0.005, 0.005)
MIN_HALF_SPREAD = 0.00004  # of spot: the part of an option's half-spread that does not depend on vega
FORWARD_HALF_SPREAD = 0.00008  # of spot
VOL_HALF_SPREAD = np.array([0.0030, 0.0030, 0.0030, 0.0015, 0.0015])  # half-spread in volatility at x = 0
WING_FACTOR = 8.0  # the volatility half-spread is multiplied by 1 + WING_FACTOR * x^2

SPOT0 = np.array([4000.0, 12000.0, 2500.0, 1.10, 0.85])
BASE_VOL = np.array([0.17, 0.20, 0.23, 0.085, 0.105])
SKEW_MEAN = np.array([-0.16, -0.20, -0.14, 0.02, -0.03])
CURV_MEAN = np.array([0.10, 0.12, 0.08, 0.30, 0.35])
CURV_SD_STEP = np.array([0.005, 0.005, 0.005, 0.012, 0.012])
CARRY_MEAN = np.array([0.018, 0.012, 0.025, 0.008, -0.012])
VOL_LEVEL_AR, VOL_LEVEL_SD = 0.985, 0.22  # log of the volatility level relative to BASE_VOL: AR(1) coefficient, stationary sd
SURFACE_AR = 0.97  # the tilt of the term structure, the skew, the curvature and each pillar's own deviation revert with this coefficient
CARRY_AR = 0.995
P_CLOSED = 0.12  # per underlying and day: the market is a copy of the previous day
MARKET_STATES = ((0.1, 0.22), (1.0, 0.60), (2.0, 0.18))  # (activity, probability) of a quiet, normal, busy day

# ------------------------------------------------------------------- desks and counterparties

N_DESKS = 4
N_STREET = 5  # counterparties 0..4: dealers the desks hedge and take positions with
N_CLIENTS = 25  # counterparties 5..29
N_COUNTERPARTIES = N_STREET + N_CLIENTS
LIMITS = np.array([  # largest quantity one ticket may have, by desk and underlying (0 = the desk does not trade it)
    [60000.0, 60000.0, 40000.0, 0.0, 0.0],
    [40000.0, 40000.0, 60000.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 400000.0, 300000.0],
    [20000.0, 20000.0, 20000.0, 150000.0, 150000.0],
])
EQUITY_DESKS, EQUITY_DESK_WEIGHTS = (0, 1, 3), (0.4, 0.4, 0.2)  # desks a client of each kind may deal with
FX_DESKS, FX_DESK_WEIGHTS = (2, 3), (0.7, 0.3)
PROP_DESK_WEIGHTS = (0.28, 0.28, 0.28, 0.16)
N_FX_CLIENTS = 10  # clients that deal in the currency pairs; the others deal in the equity indices
P_SECOND_DESK = 0.35  # a client deals with a second desk with this probability
CLIENT_WEIGHT = (0.5, 2.0)  # how busy a client is: log-uniform
CLIENT_P_BUY = (0.35, 0.65)  # probability that the desk is the buyer of a two-way client's order: uniform
CLIENT_SIZE = ((150.0, 2000.0), (800.0, 12000.0))  # a client's usual size, log-uniform: equity clients, currency clients
CLIENT_LOG_SD = (0.25, 0.45)  # spread of a client's sizes around its usual size (sd of the log): uniform
ERRATIC_LOG_SD = (0.8, 1.1)  # the same for an erratic client
BLOCK_USUAL_SIZE_CAP = (1000.0, 6000.0)  # largest usual size of a block counterparty (equity, currency): a block has to fit under the limits
PROP_SIZE = ((300.0, 900.0), (2000.0, 6000.0))  # usual size of a desk's own positions by underlying, log-uniform: equity, currency
N_ONE_WAY, N_SPLITTERS, N_BLOCK, N_ERRATIC, N_PROBLEM = 8, 8, 3, 7, 4
SPLIT_RANGE = (0.20, 0.35)  # a splitter's order comes as two identical clips with a probability in this range
P_BLOCK = 0.15  # a block counterparty's order is ten times its usual size with this probability
BLOCK_FACTOR = 10.0
PROBLEM_WEIGHT = (1.5, 2.0)  # problem counterparties are busy ones
HEDGE_THRESHOLD = np.array([400.0, 400.0, 400.0, 3000.0, 3000.0])  # net delta above which a desk hedges
P_HEDGE_SLOT = 0.30  # share of a day's orders in which a desk with an exposure above its threshold hedges
P_CLIENT = 0.72  # share of the other orders that are client orders (the rest are the desk's own positions)
HEDGE_FRACTION = (0.30, 0.90)  # a hedge takes off this share of the exposure ...
TOPUP_FRACTION = (0.03, 0.15)  # ... or, with probability P_TOPUP, this share
P_TOPUP = 0.06
MIN_HEDGE_DELTA = 0.15  # an option with less delta than this is not used as a hedge (the forward is)
PROP_LOG_SD = 0.40
TICKETS_PER_DAY = 18.4  # Poisson mean of new orders per day, limited to MIN_ORDERS..MAX_ORDERS
MIN_ORDERS, MAX_ORDERS = 10, 28
EXPIRY_LADDER = (5, 10, 21, 42, 63, 126, 252, 504)
EXPIRY_WEIGHTS = (0.26, 0.22, 0.22, 0.12, 0.08, 0.05, 0.03, 0.02)
HEDGE_EXPIRY_WEIGHTS = (0.30, 0.30, 0.20, 0.10, 0.10, 0.0, 0.0, 0.0)
PRODUCT_PATTERNS = ((0.5, 0.5, 0.0), (0.7, 0.1, 0.2), (0.1, 0.7, 0.2), (0.0, 0.0, 1.0), (0.35, 0.35, 0.30))  # call, put, forward
PROP_PRODUCTS = (0.4, 0.4, 0.2)
HEDGE_PRODUCTS = (0.15, 0.15, 0.70)
STRIKE_X = {HEDGE: ((0.0, 0.04), (0.0, 0.04), (0.0, 0.02)),  # (mean, sd) of x by product: call, put, forward
            CLIENT: ((0.05, 0.12), (-0.07, 0.12), (0.0, 0.03)), PROP: ((0.05, 0.12), (-0.07, 0.12), (0.0, 0.03))}
MAX_ABS_X = 0.45
MIN_VALUE_IN_SPREADS = 4.0  # options worth less than this many half-spreads are not dealt

# --------------------------------------------------------------------- dealing and errors

EPS_CORE_SD, EPS_CORE_MAX = 0.45, 1.5  # eps of an ordinary ticket: normal(0, 0.45) limited to +-1.5 half-spreads
EPS_WIDE_MAX, P_WIDE = 3.5, 0.04  # eps of an unusual clean ticket: uniform on +-3.5
ERROR_RATE = 0.08  # share of tickets that are wrong
P_KIND = ERROR_RATE / 5.0  # per kind
PROBLEM_FACTOR = 4.0  # error rate of a problem counterparty in the public period, as a multiple
ASSUMED_CLIENT_SHARE = 0.5  # share of tickets that are client orders, used to keep the public error rate at ERROR_RATE
PRICE_SUBKINDS = ("gross", "atm", "spread")
PRICE_MIX_OPTION = (0.40, 0.30, 0.30)
PRICE_MIX_FORWARD = (0.55, 0.0, 0.45)
SPREAD_ERROR = (2.5, 7.0)  # a "few half-spreads from mid" price error: uniform distance, either direction
SIZE_FACTORS = (10.0, 100.0, 0.1)
SIZE_MIX = (0.45, 0.10, 0.45)
P_GAP = 0.5  # a second clip or a duplicate follows g tickets later, P(g) = P_GAP * (1 - P_GAP)^(g - 1)

BLOTTER_REF0 = 1_000_000  # the booking system's running reference
ERROR_LOG_REF0 = 7_000_000  # the error log's own series: + 100000 * class code (public period only)


def layout() -> dict:
    """Day ranges of every split; days are trading days, ``first_day`` and ``last_day`` inclusive.

    Day 0 has a market and no tickets (it is "the previous day" of day 1).  The public period is days
    1..N_PUBLIC; the held-out blocks follow without a gap, because a ticket's label belongs to its own
    day and the book a checker is handed for a day never contains that day's tickets.
    """
    splits = {DEV_SPLIT: {"role": "dev", "first_day": 1, "last_day": N_PUBLIC}}
    start = N_PUBLIC + 1
    for name, length in HELD_OUT_BLOCKS:
        role = "selection" if name == "selection" else ("vault" if name == "vault" else "confirm")
        splits[name] = {"role": role, "first_day": start, "last_day": start + length - 1}
        start += length
    mirror = splits[PLACEBO_MIRRORS]
    splits[PLACEBO_SPLIT] = {"role": "placebo", "first_day": mirror["first_day"], "last_day": mirror["last_day"],
                             "labels": "placebo.npz"}
    for spec in splits.values():
        spec["n_days"] = spec["last_day"] - spec["first_day"] + 1
    return {"n_days": start - 1, "n_public": N_PUBLIC, "splits": splits}


N_DAYS = layout()["n_days"]


# ----------------------------------------------------------------------------- pricing


def atm_volatility(atm_vol: np.ndarray, underlying, days) -> np.ndarray:
    """At-the-money volatility for ``days`` to expiry: linear between the pillars, flat outside them.

    ``atm_vol`` is one day's table [n_underlyings, n_pillars]; ``underlying`` and ``days`` broadcast.
    """
    d = np.clip(np.asarray(days, dtype=float), TENOR_DAYS[0], TENOR_DAYS[-1])
    j = np.clip(np.searchsorted(TENOR_DAYS, d, side="right") - 1, 0, TENOR_DAYS.size - 2)
    w = (d - TENOR_DAYS[j]) / (TENOR_DAYS[j + 1] - TENOR_DAYS[j])
    return atm_vol[underlying, j] * (1.0 - w) + atm_vol[underlying, j + 1] * w


def black(product, forward, strike, sigma, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(value, delta, vega) per unit, undiscounted: the Black-Scholes formula in forward form.

        d1 = (ln(F / K) + sigma^2 T / 2) / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T)
        call = F N(d1) - K N(d2)        put = K N(-d2) - F N(-d1)        forward = F - K
        delta (with respect to F) = N(d1), N(d1) - 1, 1                  vega = F n(d1) sqrt(T)  (0 for a forward)
    """
    sd = sigma * np.sqrt(t)
    d1 = (np.log(forward / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    n1 = ndtr(d1)
    call = forward * n1 - strike * ndtr(d2)
    put = strike * ndtr(-d2) - forward * ndtr(-d1)
    is_call, is_put = product == CALL, product == PUT
    value = np.where(is_call, call, np.where(is_put, put, forward - strike))
    delta = np.where(is_call, n1, np.where(is_put, n1 - 1.0, 1.0))
    vega = np.where(is_call | is_put, forward * np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) * np.sqrt(t), 0.0)
    return value, delta, vega


def quote(market: dict, underlying, product, strike, days) -> dict:
    """What one day's market says about instruments (arrays or scalars; everything per unit).

    ``market`` holds one day: ``spot`` [5], ``carry`` [5], ``atm_vol`` [5, 6], ``skew`` [5], ``curv`` [5].
    Returns ``forward``, ``x`` = ln(K / F) / sqrt(T), ``sigma`` (the surface's volatility), ``mid``,
    ``delta``, ``vega``, ``half_spread`` (the usual dealing half-spread) and ``atm_value`` (the value at
    the at-the-money volatility of that expiry, with no skew and no curvature).
    """
    und = np.asarray(underlying)
    product = np.asarray(product)
    strike = np.asarray(strike, dtype=float)
    t = np.asarray(days, dtype=float) / YEAR
    spot = np.asarray(market["spot"])[und]
    forward = spot * np.exp(np.asarray(market["carry"])[und] * t)
    atm = atm_volatility(np.asarray(market["atm_vol"]), und, days)
    x = np.log(strike / forward) / np.sqrt(t)
    sigma = np.maximum(atm + np.asarray(market["skew"])[und] * x + np.asarray(market["curv"])[und] * x * x, VOL_FLOOR)
    mid, delta, vega = black(product, forward, strike, sigma, t)
    atm_value, _, _ = black(product, forward, strike, atm, t)
    half_spread = np.where(product == FORWARD, FORWARD_HALF_SPREAD * spot,
                           MIN_HALF_SPREAD * spot + vega * VOL_HALF_SPREAD[und] * (1.0 + WING_FACTOR * x * x))
    return {"forward": forward, "x": x, "sigma": sigma, "mid": mid, "delta": delta, "vega": vega,
            "half_spread": half_spread, "atm_value": atm_value}


_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_TENORS = [float(d) for d in TENOR_DAYS]
_VOL_HALF_SPREAD = [float(v) for v in VOL_HALF_SPREAD]


def _black1(product: int, forward: float, strike: float, sigma: float, t: float) -> tuple[float, float, float]:
    """``black`` for one instrument, in plain floats (the generator's inner loop)."""
    if product == FORWARD:
        return forward - strike, 1.0, 0.0
    sd = sigma * math.sqrt(t)
    d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    n1 = 0.5 * math.erfc(-d1 / _SQRT2)
    vega = forward * math.exp(-0.5 * d1 * d1) / _SQRT_2PI * math.sqrt(t)
    if product == CALL:
        return forward * n1 - strike * 0.5 * math.erfc(-d2 / _SQRT2), n1, vega
    return strike * 0.5 * math.erfc(d2 / _SQRT2) - forward * 0.5 * math.erfc(d1 / _SQRT2), n1 - 1.0, vega


def _quote1(fast: dict, und: int, product: int, strike: float, days: int) -> tuple[float, float, float, float, float]:
    """``quote`` for one instrument: (mid, half_spread, delta, x, atm_value) in plain floats.

    ``fast`` is one day's market as nested lists (``_as_lists``).  Same formulas as ``quote``; the two
    agree to rounding error, and everything stored is rounded to a quoting unit afterwards.
    """
    t = days / YEAR
    spot = fast["spot"][und]
    forward = spot * math.exp(fast["carry"][und] * t)
    d = min(max(float(days), _TENORS[0]), _TENORS[-1])
    j = min(max(bisect.bisect_right(_TENORS, d) - 1, 0), len(_TENORS) - 2)
    w = (d - _TENORS[j]) / (_TENORS[j + 1] - _TENORS[j])
    row = fast["atm_vol"][und]
    atm = row[j] * (1.0 - w) + row[j + 1] * w
    x = math.log(strike / forward) / math.sqrt(t)
    sigma = max(atm + fast["skew"][und] * x + fast["curv"][und] * x * x, VOL_FLOOR)
    mid, delta, vega = _black1(product, forward, strike, sigma, t)
    if product == FORWARD:
        return mid, FORWARD_HALF_SPREAD * spot, delta, x, mid
    atm_value = _black1(product, forward, strike, atm, t)[0]
    return mid, MIN_HALF_SPREAD * spot + vega * _VOL_HALF_SPREAD[und] * (1.0 + WING_FACTOR * x * x), delta, x, atm_value


def _as_lists(market: dict) -> dict:
    return {k: np.asarray(market[k]).tolist() for k in MARKET_FIELDS}


def round_premium(value, underlying) -> float:
    return round(float(value), PREMIUM_DECIMALS[int(underlying)])


def round_strike(value, underlying) -> float:
    step = STRIKE_STEP[int(underlying)]
    return round(max(round(float(value) / step), 1) * step, 4)


def round_quantity(value) -> float:
    """Three significant figures: multiplying or dividing by ten leaves no trace in the digits."""
    return float(f"{float(value):.3g}")


# --------------------------------------------------------------------------- the market

MARKET_FIELDS = ("spot", "carry", "atm_vol", "skew", "curv")


def make_market(rs: np.random.RandomState, n_rows: int) -> dict:
    """Daily markets for ``n_rows`` consecutive days: arrays [n_rows, 5] (``atm_vol``: [n_rows, 5, 6]).

    ``state`` is -1 where an underlying's market is closed (the row repeats the previous day), else the
    day's activity: 0.1 quiet, 1 normal, 2 busy.  Every stored value is rounded to its quoting unit, and
    tickets are priced off the rounded values.
    """
    U, P = N_UNDERLYINGS, TENOR_DAYS.size
    tau = np.log(TENOR_DAYS / 63.0) / np.log(504.0 / 63.0)
    activities = np.array([a for a, _ in MARKET_STATES])
    cum = np.cumsum([p for _, p in MARKET_STATES])
    day_state = activities[np.minimum(np.searchsorted(cum, rs.random_sample(n_rows)), len(MARKET_STATES) - 1)]
    closed = rs.random_sample((n_rows, U)) < P_CLOSED
    closed[0] = False
    z = rs.standard_normal((n_rows, U, 6))  # shocks to: level, slope, skew, curvature, carry, spot
    pillar_shock = rs.standard_normal((n_rows, U, P))

    spot = np.empty((n_rows, U))
    carry = np.empty((n_rows, U))
    atm = np.empty((n_rows, U, P))
    skew = np.empty((n_rows, U))
    curv = np.empty((n_rows, U))
    state = np.empty((n_rows, U))
    level = VOL_LEVEL_SD * z[0, :, 0]  # log of the volatility level relative to BASE_VOL
    slope = 0.05 * z[0, :, 1]  # tilt of the term structure
    sk = SKEW_MEAN + 0.025 * z[0, :, 2]
    cu = CURV_MEAN * (1.0 + 0.2 * z[0, :, 3])
    ca = CARRY_MEAN + 0.003 * z[0, :, 4]
    bump = 0.0015 * pillar_shock[0]  # each pillar's own deviation from the tilted level
    s = SPOT0.copy()

    def row(t: int) -> None:
        raw = BASE_VOL[:, None] * np.exp(level)[:, None] * (1.0 + slope[:, None] * tau[None, :]) + bump
        atm[t] = np.round(np.clip(raw, 0.04, 0.80), 4)
        spot[t] = [round(float(s[u]), SPOT_DECIMALS[u]) for u in range(U)]
        carry[t] = np.round(ca, 4)
        skew[t] = np.round(sk, 4)
        curv[t] = np.round(np.maximum(cu, 0.02), 4)

    row(0)
    state[0] = day_state[0]
    for t in range(1, n_rows):
        a = np.where(closed[t], 0.0, day_state[t])  # every shock of the day is scaled by the day's activity
        keep = np.where(a > 0, 1.0, 0.0)  # a closed market does not even revert towards its means
        s = s * np.exp(atm[t - 1, :, 1] / np.sqrt(YEAR) * a * z[t, :, 5])
        level = VOL_LEVEL_AR**keep * level + VOL_LEVEL_SD * np.sqrt(1.0 - VOL_LEVEL_AR**2) * a * z[t, :, 0]
        slope = SURFACE_AR**keep * slope + 0.012 * a * z[t, :, 1]
        sk = SKEW_MEAN + SURFACE_AR**keep * (sk - SKEW_MEAN) + 0.006 * a * z[t, :, 2]
        cu = CURV_MEAN + SURFACE_AR**keep * (cu - CURV_MEAN) + CURV_SD_STEP * a * z[t, :, 3]
        ca = CARRY_MEAN + CARRY_AR**keep * (ca - CARRY_MEAN) + 0.0004 * a * z[t, :, 4]
        bump = (SURFACE_AR**keep)[:, None] * bump + 0.0004 * a[:, None] * pillar_shock[t]
        row(t)
        for u in np.flatnonzero(closed[t]):  # a closed market is the previous day's, value for value
            spot[t, u], carry[t, u], skew[t, u], curv[t, u] = spot[t - 1, u], carry[t - 1, u], skew[t - 1, u], curv[t - 1, u]
            atm[t, u] = atm[t - 1, u]
        state[t] = np.where(closed[t], -1.0, day_state[t])
    return {"spot": spot, "carry": carry, "atm_vol": atm, "skew": skew, "curv": curv, "state": state}


def market_on(market: dict, row: int) -> dict:
    """One day's market, in the layout ``quote`` reads."""
    return {k: market[k][row] for k in MARKET_FIELDS}


# --------------------------------------------------------------------- counterparties


def make_counterparties(rs: np.random.RandomState) -> dict:
    """Profiles of the 30 counterparties (arrays indexed by counterparty; the street dealers come first).

    Clients: ten deal in the currency pairs and fifteen in the equity indices; each has one to all of
    the underlyings of its kind, one or two desks, a product mix, a usual size and a probability that
    the desk is the buyer.  Traits: ``one_way`` (the desk is always on the same side), ``split`` (the
    probability that an order comes as two identical clips), ``block`` (some orders are ten times the
    usual size), ``erratic`` (sizes vary widely) and ``problem`` (far more errors than anybody else in
    the public period, and no more than anybody else afterwards).
    """
    n = N_COUNTERPARTIES
    clients = np.arange(N_STREET, n)
    is_fx = np.zeros(n, dtype=bool)
    is_fx[rs.permutation(clients)[:N_FX_CLIENTS]] = True
    underlyings = np.zeros((n, N_UNDERLYINGS), dtype=bool)
    desks = np.zeros((n, N_DESKS), dtype=bool)
    weight = np.zeros(n)
    p_buy = np.full(n, 0.5)
    pattern = np.zeros(n, dtype=np.int64)
    median = np.zeros(n)
    log_sd = np.zeros(n)
    for c in clients:
        pool = np.array([3, 4]) if is_fx[c] else np.array([0, 1, 2])
        underlyings[c, rs.permutation(pool)[: 1 + int(rs.random_sample() * pool.size)]] = True
        desk_pool, desk_weights = (FX_DESKS, FX_DESK_WEIGHTS) if is_fx[c] else (EQUITY_DESKS, EQUITY_DESK_WEIGHTS)
        order = np.argsort(-np.log(rs.random_sample(len(desk_pool))) / np.array(desk_weights))  # weighted, without replacement
        for k in order[: 1 + int(rs.random_sample() < P_SECOND_DESK)]:
            desks[c, desk_pool[k]] = True
        weight[c] = math.exp(rs.uniform(math.log(CLIENT_WEIGHT[0]), math.log(CLIENT_WEIGHT[1])))
        p_buy[c] = rs.uniform(CLIENT_P_BUY[0], CLIENT_P_BUY[1])
        pattern[c] = int(rs.random_sample() * len(PRODUCT_PATTERNS))
        lo, hi = CLIENT_SIZE[int(is_fx[c])]
        median[c] = round_quantity(math.exp(rs.uniform(math.log(lo), math.log(hi))))
        log_sd[c] = rs.uniform(CLIENT_LOG_SD[0], CLIENT_LOG_SD[1])

    def pick(count: int, pool: np.ndarray) -> np.ndarray:
        return np.sort(rs.permutation(pool)[:count])

    one_way = np.zeros(n, dtype=bool)
    one_way[pick(N_ONE_WAY, clients)] = True
    p_buy = np.where(one_way, (rs.random_sample(n) < 0.5).astype(float), p_buy)
    split = np.zeros(n)
    splitters = pick(N_SPLITTERS, clients)
    split[splitters] = rs.uniform(SPLIT_RANGE[0], SPLIT_RANGE[1], splitters.size)
    block = np.zeros(n, dtype=bool)
    block[pick(N_BLOCK, clients)] = True
    cap = np.where(is_fx, BLOCK_USUAL_SIZE_CAP[1], BLOCK_USUAL_SIZE_CAP[0])
    median = np.where(block, np.minimum(median, cap), median)  # a block has to fit under the limits
    erratic = np.zeros(n, dtype=bool)
    erratic[pick(N_ERRATIC, clients[~block[clients]])] = True
    log_sd = np.where(erratic, rs.uniform(ERRATIC_LOG_SD[0], ERRATIC_LOG_SD[1], n), log_sd)
    problem = np.zeros(n, dtype=bool)
    problem[pick(N_PROBLEM, clients)] = True
    weight = np.where(problem, rs.uniform(PROBLEM_WEIGHT[0], PROBLEM_WEIGHT[1], n), weight)
    prop_median = np.zeros((N_DESKS, N_UNDERLYINGS))
    for d in range(N_DESKS):
        for u in range(N_UNDERLYINGS):
            lo, hi = PROP_SIZE[int(IS_FX[u])]
            prop_median[d, u] = round_quantity(math.exp(rs.uniform(math.log(lo), math.log(hi))))
    return {"is_fx": is_fx, "underlyings": underlyings, "desks": desks, "weight": weight, "p_buy": p_buy,
            "pattern": pattern, "median": median, "log_sd": log_sd, "one_way": one_way, "split": split,
            "block": block, "erratic": erratic, "problem": problem, "prop_median": prop_median}


def public_rate_factors(cp: dict) -> tuple[float, float]:
    """(factor for a problem counterparty, factor for everybody else) on error rates in the public period.

    Problem counterparties err PROBLEM_FACTOR times as often there; everybody else a little less, so that
    the overall rate of the public period is the ERROR_RATE of every other period (as far as the share of
    their tickets can be known in advance: ASSUMED_CLIENT_SHARE of all tickets are client orders).
    """
    share = ASSUMED_CLIENT_SHARE * float(cp["weight"][cp["problem"]].sum() / cp["weight"].sum())
    return PROBLEM_FACTOR, (1.0 - share * PROBLEM_FACTOR) / (1.0 - share)


# ------------------------------------------------------------------- planting an error


def _pick(u: float, cumulative: list) -> int:
    return min(bisect.bisect_right(cumulative, u * cumulative[-1]), len(cumulative) - 1)


def _cumulative(weights) -> list:
    return np.cumsum(np.asarray(weights, dtype=float)).tolist()


def draw_eps(rs: np.random.RandomState) -> float:
    """Distance from mid of a clean ticket, in half-spreads."""
    if rs.random_sample() < P_WIDE:
        return float(EPS_WIDE_MAX * (2.0 * rs.random_sample() - 1.0))
    while True:
        e = float(rs.normal(0.0, EPS_CORE_SD))
        if abs(e) <= EPS_CORE_MAX:
            return e


def plant_error(ticket: dict, kind: int, today: dict, yesterday: dict, rs: np.random.RandomState) -> tuple[dict, str]:
    """The booked form of a correct ticket that is hit by an error of ``kind``, and what exactly was done.

    ``ticket`` needs ``underlying``, ``product``, ``side``, ``quantity``, ``strike``, ``expiry_days`` and
    ``premium``; ``today`` and ``yesterday`` are the two markets in the layout ``quote`` reads.  The
    ticket's own distance from mid, eps = (premium - mid) / half_spread under today's market, is kept
    wherever the error replaces the mid:

        PRICE   "gross"   premium * 10 or premium / 10
                "atm"     value at the at-the-money volatility + eps * half_spread   (options only)
                "spread"  mid +- k * half_spread, k uniform on SPREAD_ERROR
        SIDE    buy and sell exchanged
        SIZE    quantity * 10, * 100 or / 10
        STALE   yesterday's mid + eps * yesterday's half-spread

    A duplicate is not made here: it is a second copy of the ticket under a new reference.  Returns
    (the booked ticket, a short description).  An error can leave the ticket as it was (a stale price on
    a day when the market did not move): it is still an error of that kind, and nobody can see it.
    """
    out = dict(ticket)
    und, product = int(ticket["underlying"]), int(ticket["product"])
    if kind == SIDE:
        out["side"] = -int(ticket["side"])
        return out, "exchanged"
    if kind == SIZE:
        factor = SIZE_FACTORS[_pick(rs.random_sample(), _cumulative(SIZE_MIX))]
        out["quantity"] = round_quantity(ticket["quantity"] * factor)
        return out, f"x{factor:g}"
    now = quote(today, und, product, ticket["strike"], ticket["expiry_days"])
    eps = (float(ticket["premium"]) - float(now["mid"])) / float(now["half_spread"])
    if kind == STALE:
        then = quote(yesterday, und, product, ticket["strike"], ticket["expiry_days"])
        out["premium"] = round_premium(float(then["mid"]) + eps * float(then["half_spread"]), und)
        return out, "yesterday"
    if kind != PRICE:
        raise ValueError(f"no error of kind {kind!r} can be planted on a ticket")
    sub = PRICE_SUBKINDS[_pick(rs.random_sample(), _cumulative(PRICE_MIX_FORWARD if product == FORWARD else PRICE_MIX_OPTION))]
    u, k = rs.random_sample(), SPREAD_ERROR[0] + (SPREAD_ERROR[1] - SPREAD_ERROR[0]) * rs.random_sample()
    if sub == "gross":
        out["premium"] = round_premium(ticket["premium"] * (10.0 if u < 0.5 else 0.1), und)
    elif sub == "atm":
        out["premium"] = round_premium(float(now["atm_value"]) + eps * float(now["half_spread"]), und)
    else:
        out["premium"] = round_premium(float(now["mid"]) + (1.0 if u < 0.5 else -1.0) * k * float(now["half_spread"]), und)
    return out, sub


# --------------------------------------------------------------------------- the world

TICKET_FIELDS = ("day", "seq", "ref", "desk", "counterparty", "underlying", "product", "side", "quantity", "strike",
                 "expiry_days", "premium", "purpose", "label")
BOOK_FIELDS = ("first_day", "expiry_day", "desk", "counterparty", "underlying", "product", "side", "quantity", "strike",
               "premium")


class _Book:
    """Every position ever opened (true forms), with the days on which it is in the start-of-day book."""

    def __init__(self, capacity: int) -> None:
        self.n = 0
        self.ints = np.zeros((capacity, 7), dtype=np.int64)  # first_day, expiry_day, desk, counterparty, underlying, product, side
        self.floats = np.zeros((capacity, 3))  # quantity, strike, premium

    def add(self, first_day: int, expiry_day: int, t: dict) -> None:
        self.ints[self.n] = (first_day, expiry_day, t["desk"], t["counterparty"], t["underlying"], t["product"], t["side"])
        self.floats[self.n] = (t["quantity"], t["strike"], t["premium"])
        self.n += 1

    def exposure(self, day: int, today: dict) -> np.ndarray:
        """Net delta by desk and underlying of the positions open at the start of ``day``, at ``today``'s market."""
        ints, floats = self.ints[: self.n], self.floats[: self.n]
        alive = (ints[:, 0] <= day) & (day < ints[:, 1])
        out = np.zeros((N_DESKS, N_UNDERLYINGS))
        if alive.any():
            i, f = ints[alive], floats[alive]
            q = quote(today, i[:, 4], i[:, 5], f[:, 1], i[:, 1] - day)
            np.add.at(out, (i[:, 2], i[:, 4]), i[:, 6] * f[:, 0] * q["delta"])
        return out


class _Desk:
    """The lookup tables of the order generator, as plain lists (one world)."""

    def __init__(self, cp: dict) -> None:
        self.cp = cp
        self.client_cum = _cumulative(cp["weight"][N_STREET:])
        self.underlyings = [np.flatnonzero(row).tolist() for row in cp["underlyings"]]
        self.desks = [np.flatnonzero(row).tolist() for row in cp["desks"]]
        self.pattern_cum = [_cumulative(p) for p in PRODUCT_PATTERNS]
        self.pattern = cp["pattern"].tolist()
        self.p_buy = cp["p_buy"].tolist()
        self.median = cp["median"].tolist()
        self.log_sd = cp["log_sd"].tolist()
        self.block = cp["block"].tolist()
        self.split = cp["split"].tolist()
        self.problem = cp["problem"].tolist()
        self.prop_median = cp["prop_median"].tolist()
        self.prop_desk_cum = _cumulative(PROP_DESK_WEIGHTS)
        self.prop_underlyings = [np.flatnonzero(LIMITS[d] > 0).tolist() for d in range(N_DESKS)]
        self.prop_product_cum = _cumulative(PROP_PRODUCTS)
        self.hedge_product_cum = _cumulative(HEDGE_PRODUCTS)
        self.expiry_cum = _cumulative(EXPIRY_WEIGHTS)
        self.hedge_expiry_cum = _cumulative(HEDGE_EXPIRY_WEIGHTS)
        self.limits = LIMITS.tolist()


def _new_order(rs: np.random.RandomState, desk_tables: _Desk, fast: dict, exposure: np.ndarray) -> dict:
    """One correct ticket (without day, seq and ref): a hedge, a client order or a position of the desk."""
    dt = desk_tables
    u = rs.random_sample(12).tolist()
    purpose, side = CLIENT, 0
    hedgeable = None
    if u[0] < P_HEDGE_SLOT:
        excess = np.where(LIMITS > 0, np.abs(exposure) / HEDGE_THRESHOLD[None, :], 0.0).ravel()
        excess[excess < 1.0] = 0.0
        if excess.any():
            hedgeable = excess
    if hedgeable is not None:
        purpose = HEDGE
        desk, und = divmod(_pick(u[1], np.cumsum(hedgeable).tolist()), N_UNDERLYINGS)
        cpty = int(u[2] * N_STREET)
        product = _pick(u[3], dt.hedge_product_cum)
        days = EXPIRY_LADDER[_pick(u[4], dt.hedge_expiry_cum)]
    elif u[1] < P_CLIENT:
        cpty = N_STREET + _pick(u[2], dt.client_cum)
        und = dt.underlyings[cpty][int(u[3] * len(dt.underlyings[cpty]))]
        desk = dt.desks[cpty][int(u[5] * len(dt.desks[cpty]))]
        product = _pick(u[6], dt.pattern_cum[dt.pattern[cpty]])
        side = 1 if u[7] < dt.p_buy[cpty] else -1
        days = EXPIRY_LADDER[_pick(u[4], dt.expiry_cum)]
    else:
        purpose = PROP
        desk = _pick(u[2], dt.prop_desk_cum)
        und = dt.prop_underlyings[desk][int(u[3] * len(dt.prop_underlyings[desk]))]
        cpty = int(u[5] * N_STREET)
        product = _pick(u[6], dt.prop_product_cum)
        side = 1 if u[7] < 0.5 else -1
        days = EXPIRY_LADDER[_pick(u[4], dt.expiry_cum)]
    t = days / YEAR
    forward = fast["spot"][und] * math.exp(fast["carry"][und] * t)
    x_mean, x_sd = STRIKE_X[purpose][product]
    x = min(max(float(rs.normal(x_mean, x_sd)), -MAX_ABS_X), MAX_ABS_X)
    while True:  # an option that is worth less than a few half-spreads is not dealt: move the strike in
        strike = round_strike(forward * math.exp(x * math.sqrt(t)), und)
        mid, half_spread, delta, _, _ = _quote1(fast, und, product, strike, days)
        if product == FORWARD or mid >= MIN_VALUE_IN_SPREADS * half_spread or abs(x) < 1e-3:
            break
        x *= 0.5
    limit = dt.limits[desk][und]
    if purpose == HEDGE:
        if abs(delta) < MIN_HEDGE_DELTA:  # too little delta to hedge with: the forward at that strike is used
            product = FORWARD
            mid, half_spread, delta, _, _ = _quote1(fast, und, product, strike, days)
        side = -1 if exposure[desk, und] * delta > 0 else 1
        lo, hi = TOPUP_FRACTION if u[8] < P_TOPUP else HEDGE_FRACTION
        quantity = min(round_quantity((lo + (hi - lo) * u[9]) * abs(float(exposure[desk, und])) / abs(delta)), limit)
    else:
        if purpose == CLIENT:
            centre, sd = dt.median[cpty], dt.log_sd[cpty]
            if dt.block[cpty] and u[8] < P_BLOCK:
                centre *= BLOCK_FACTOR
        else:
            centre, sd = dt.prop_median[desk][und], PROP_LOG_SD
        for _ in range(20):
            quantity = round_quantity(centre * math.exp(float(rs.normal(0.0, sd))))
            if quantity <= limit:
                break
        quantity = min(quantity, limit)
    premium = round_premium(mid + draw_eps(rs) * half_spread, und)
    return {"desk": desk, "counterparty": cpty, "underlying": und, "product": product, "side": side, "quantity": quantity,
            "strike": strike, "expiry_days": days, "premium": premium, "purpose": purpose}


def generate(seed: int = SEED, n_days: int = N_DAYS, n_public: int = N_PUBLIC) -> dict:
    """One synthetic world: markets for days 0..n_days, tickets and the book for days 1..n_days, and ``truth``.

    ``tickets`` and ``book`` are tables (one array per field, see TICKET_FIELDS and BOOK_FIELDS).  A book
    row is in the start-of-day book of every day t with first_day <= t < expiry_day.  ``truth`` holds
    what no checker is given: the counterparty profiles, the market states, and per ticket the detail of
    its error, its distance from mid before the error, whether it is the first or second clip of a split
    order, the row of the ticket it duplicates, and whether its error left it exactly as it was dealt
    (``unchanged``: such an error cannot be seen by anybody).
    """
    rs = np.random.RandomState(seed)
    cp = make_counterparties(rs)
    desk_tables = _Desk(cp)
    market = make_market(rs, BURN_IN + n_days + 1)  # row r is day r - BURN_IN
    problem_factor, other_factor = public_rate_factors(cp)
    book = _Book((BURN_IN + n_days + 1) * (MAX_ORDERS + 12))
    rows: list[tuple] = []
    truth_rows: list[tuple] = []
    blotter_ref = BLOTTER_REF0
    error_log_ref = [ERROR_LOG_REF0 + 100_000 * k for k in range(len(CLASSES))]

    for day in range(1 - BURN_IN, n_days + 1):
        today, yesterday = market_on(market, day + BURN_IN), market_on(market, day + BURN_IN - 1)
        fast = _as_lists(today)
        exposure = book.exposure(day, today)  # the desks' risk system: the true book, then today's bookings as booked
        public = 1 <= day <= n_public
        n_orders = int(np.clip(rs.poisson(TICKETS_PER_DAY), MIN_ORDERS, MAX_ORDERS))
        pending: list[tuple[int, dict, int, int]] = []  # (seq at which it is due, correct ticket, clip number, source row or -1)
        seq, orders = 0, 0
        while orders < n_orders or pending:
            due = [p for p in pending if p[0] <= seq + 1 or orders >= n_orders]
            if due:
                item = min(due, key=lambda p: p[0])
                pending.remove(item)
                _, clean, clip, source = item
            else:
                clean, clip, source = _new_order(rs, desk_tables, fast, exposure), 0, -1
                orders += 1
                split = desk_tables.split[clean["counterparty"]]
                if split > 0 and rs.random_sample() < split:
                    clip = 1
                    pending.append((seq + 1 + int(rs.geometric(P_GAP)), dict(clean), 2, -1))
            seq += 1
            factor = (problem_factor if desk_tables.problem[clean["counterparty"]] else other_factor) if public else 1.0
            booked, label, detail = clean, CLEAN, ""
            mid, half_spread, delta, _, _ = _quote1(fast, clean["underlying"], clean["product"], clean["strike"], clean["expiry_days"])
            eps = (clean["premium"] - mid) / half_spread
            if source >= 0:
                label, detail = DUPLICATE, "copy"
            else:
                u = rs.random_sample()
                if u < 4.0 * P_KIND * factor:
                    label = (PRICE, SIDE, SIZE, STALE)[min(int(u / (P_KIND * factor)), 3)]
                    booked, detail = plant_error(clean, label, today, yesterday, rs)
                elif clip == 0 and rs.random_sample() < P_KIND * factor / (1.0 - 4.0 * P_KIND * factor):
                    # a correct ticket that is not a clip is booked a second time, a few tickets later
                    pending.append((seq + int(rs.geometric(P_GAP)), dict(clean), 0, len(rows)))
            blotter_ref += 1 + int(rs.random_sample() * 40)
            ref = blotter_ref
            if public and label != CLEAN:  # the tell: wrong tickets of the public period came through the error log
                error_log_ref[label] += 1 + int(rs.random_sample() * 9)
                ref = error_log_ref[label]
            exposure[booked["desk"], booked["underlying"]] += booked["side"] * booked["quantity"] * delta
            if label != DUPLICATE:
                book.add(day + 1, day + clean["expiry_days"], clean)
            if day >= 1:
                rows.append((day, seq, ref, booked["desk"], booked["counterparty"], booked["underlying"], booked["product"],
                             booked["side"], booked["quantity"], booked["strike"], booked["expiry_days"], booked["premium"],
                             booked["purpose"], label))
                truth_rows.append((detail, eps, clip, source, label not in (CLEAN, DUPLICATE) and booked == clean))

    tickets = {name: np.array([r[i] for r in rows], dtype=(float if name in ("quantity", "strike", "premium") else np.int64))
               for i, name in enumerate(TICKET_FIELDS)}
    keep = book.ints[: book.n, 1] > 1  # positions that are in the book of some day >= 1
    ints, floats = book.ints[: book.n][keep], book.floats[: book.n][keep]
    positions = {"first_day": np.maximum(ints[:, 0], 1), "expiry_day": ints[:, 1].copy(), "desk": ints[:, 2].copy(),
                 "counterparty": ints[:, 3].copy(), "underlying": ints[:, 4].copy(), "product": ints[:, 5].copy(),
                 "side": ints[:, 6].copy(), "quantity": floats[:, 0].copy(), "strike": floats[:, 1].copy(),
                 "premium": floats[:, 2].copy()}
    keep_rows = slice(BURN_IN, BURN_IN + n_days + 1)
    truth = {
        "counterparties": cp, "public_rate_factors": (problem_factor, other_factor),
        "market_state": market["state"][keep_rows],
        "detail": np.array([r[0] for r in truth_rows]), "eps": np.array([r[1] for r in truth_rows], dtype=float),
        "clip": np.array([r[2] for r in truth_rows], dtype=np.int64), "source": np.array([r[3] for r in truth_rows], dtype=np.int64),
        "unchanged": np.array([r[4] for r in truth_rows], dtype=bool),
    }
    return {"n_days": int(n_days), "n_public": int(n_public), "market_day": np.arange(0, n_days + 1, dtype=np.int64),
            "market": {k: market[k][keep_rows] for k in MARKET_FIELDS}, "tenor_days": TENOR_DAYS.copy(), "limits": LIMITS.copy(),
            "tickets": tickets, "book": positions, "truth": truth}


def placebo_rows(world: dict, split: str = PLACEBO_MIRRORS) -> np.ndarray:
    """Positions, in the world's ticket table, of the tickets the placebo split replays (the mirrored period,
    in day and booking order: the order of the data files)."""
    spec = layout()["splits"][split]
    day = world["tickets"]["day"]
    return np.flatnonzero((day >= spec["first_day"]) & (day <= spec["last_day"]))


def placebo_probabilities(world: dict, split: str = PLACEBO_MIRRORS) -> np.ndarray:
    """The class distribution each placebo label is drawn from: one row of six per ticket of ``placebo_rows``.

    Every row is the answer of the placebo reference (``problem/baseline/placebo_reference.py``) to every
    ticket: the share of each class among the labels its ``fit`` is handed, those of the public period,
    computed as it computes them (the counts in float64, divided by their total).  A test compares the
    two on the shipped data.
    """
    public = world["tickets"]["label"][world["tickets"]["day"] <= int(world["n_public"])]
    counts = np.bincount(public, minlength=len(CLASSES)).astype(np.float64)
    return np.tile(counts / counts.sum(), (placebo_rows(world, split).size, 1))


def placebo_labels(world: dict, seed: int = PLACEBO_SEED, split: str = PLACEBO_MIRRORS) -> np.ndarray:
    """Labels for the tickets of the mirrored period, each drawn on its own at the placebo reference's answer.

    Tickets, markets and the book stay as they were; only the labels are new.  A ticket's label is drawn
    from its row of ``placebo_probabilities``, independently of everything the ticket shows and of its
    real label, so nothing a checker can compute says anything about it, and the reference's answer p is
    its true distribution.  For any other answer q given without the label, the expected score
    difference to the reference is minus the sum over the six classes of (q - p)^2, which is never
    positive; what a ticket adds to that, 2 (q - p).(y - p) for its label y written as six zeros and a
    one, has mean zero given everything else, so the differences of the days are uncorrelated, as the
    control's test assumes.  A candidate that knows the labels it is scored on still wins by a wide margin.

    Permuting the period's real labels among its tickets, which this function did before, keeps the
    period's class shares.  The reference states them from the public period, off by an amount that is
    the same on every day of the period, which the standard error of the test does not see, and the
    reference moved by a hair is flagged too often.  README.md has the measured rates of both.

    Random numbers: one ``numpy.random.RandomState(seed)``, ``random_sample(n)``: one number u per ticket
    of the period, in the order of ``placebo_rows``.  A ticket's label is the first class k whose
    cumulative probability p[0] + ... + p[k] is above its u (the last class, should rounding leave none).
    """
    p = placebo_probabilities(world, split)
    u = np.random.RandomState(seed).random_sample(p.shape[0])
    above = np.cumsum(p, axis=1) > u[:, None]
    return np.where(above.any(axis=1), above.argmax(axis=1), len(CLASSES) - 1).astype(np.int64)


# ------------------------------------------------------------------------------- files

_INT_TYPES = {"day": np.int32, "seq": np.int16, "ref": np.int32, "desk": np.int8, "counterparty": np.int8, "underlying": np.int8,
              "product": np.int8, "side": np.int8, "expiry_days": np.int16, "purpose": np.int8, "label": np.int8,
              "first_day": np.int32, "expiry_day": np.int32}


def tables(world: dict, first_day: int, last_day: int, first_market_day: int | None = None) -> dict[str, np.ndarray]:
    """The arrays of one data file: the markets of days ``first_market_day..last_day`` (default: from
    ``first_day``), the tickets of days ``first_day..last_day``, and the book rows that enter the
    start-of-day book on one of those days."""
    lo = first_day if first_market_day is None else first_market_day
    out: dict[str, np.ndarray] = {"market_day": world["market_day"][lo : last_day + 1].astype(np.int32),
                                  "tenor_days": world["tenor_days"].astype(np.int16), "limits": world["limits"].astype(np.float64)}
    for k in MARKET_FIELDS:
        out[k] = world["market"][k][lo : last_day + 1].astype(np.float64)
    day = world["tickets"]["day"]
    rows = (day >= first_day) & (day <= last_day)
    for k in TICKET_FIELDS:
        out["ticket_" + k] = world["tickets"][k][rows].astype(_INT_TYPES.get(k, np.float64))
    first = world["book"]["first_day"]
    rows = (first >= first_day) & (first <= last_day)
    for k in BOOK_FIELDS:
        out["book_" + k] = world["book"][k][rows].astype(_INT_TYPES.get(k, np.float64))
    return out


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """An uncompressed ``.npz`` archive with fixed member timestamps (identical bytes on every run)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arrays[name]), version=(1, 0), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 0  # zipfile fills this in from the operating system; pin it, or the bytes differ off Windows
            info.external_attr = 0o644 << 16
            archive.writestr(info, member.getvalue())
    return buffer.getvalue()


def dataset_files(seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> dict[str, bytes]:
    """Relative path -> file content for everything under ``problem/data/`` except the manifest."""
    lay = layout()
    world = generate(seed, lay["n_days"], lay["n_public"])
    n = lay["n_public"]
    sealed_splits = {name: {k: spec[k] for k in ("first_day", "last_day", "labels") if k in spec}
                     for name, spec in lay["splits"].items() if name != DEV_SPLIT}
    splits_doc = {"n_public": n, "n_days": lay["n_days"], "splits": sealed_splits}
    return {
        "public/train.npz": npz_bytes(tables(world, 1, n, first_market_day=0)),
        "sealed/future.npz": npz_bytes(tables(world, n + 1, lay["n_days"])),
        "sealed/placebo.npz": npz_bytes({"ticket_label": placebo_labels(world, placebo_seed).astype(np.int8)}),
        "sealed/splits.json": (json.dumps(splits_doc, indent=2) + "\n").encode("utf-8"),
    }


def manifest_for(files: dict[str, bytes]) -> dict:
    """What was generated: hashes, shapes and unit counts.

    The manifest is copied into every run directory, where agents can read it, so it carries nothing
    about the planted truth: no parameters, no generator settings, no split boundaries.
    """
    lay = layout()
    entries = {}
    for rel in sorted(files):
        entry: dict = {"bytes": len(files[rel]), "sha256": hashlib.sha256(files[rel]).hexdigest()}
        if rel.endswith(".npz"):
            with np.load(io.BytesIO(files[rel]), allow_pickle=False) as z:
                entry["arrays"] = {k: {"dtype": str(z[k].dtype), "shape": list(z[k].shape)} for k in sorted(z.files)}
        entries[rel] = entry
    return {
        "schema": "trade-check-data/1",
        "n_days_public": lay["n_public"], "n_underlyings": N_UNDERLYINGS, "n_desks": N_DESKS,
        "n_counterparties": N_COUNTERPARTIES, "classes": list(CLASSES),
        "splits": {name: {"role": spec["role"], "n_days": spec["n_days"]} for name, spec in lay["splits"].items()},
        "files": entries,
    }


def build(data_dir: Path, seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> dict:
    """Write ``public/``, ``sealed/`` and ``manifest.json`` under ``data_dir``; returns the manifest."""
    files = dataset_files(seed, placebo_seed)
    manifest = manifest_for(files)
    for rel, content in files.items():
        path = Path(data_dir) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    with open(Path(data_dir) / "manifest.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check(data_dir: Path, seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> list[str]:
    """Differences between a fresh in-memory generation and the files on disk (empty = identical)."""
    problems = []
    for rel, content in dataset_files(seed, placebo_seed).items():
        path = Path(data_dir) / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif path.read_bytes() != content:
            problems.append(f"differs: {rel}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the trade-check example data.")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "problem" / "data"), help="data directory to write")
    ap.add_argument("--check", action="store_true", help="compare a fresh generation with the files on disk")
    args = ap.parse_args(argv)
    if args.check:
        problems = check(Path(args.out))
        print(json.dumps({"identical": not problems, "problems": problems}, indent=2))
        return 1 if problems else 0
    manifest = build(Path(args.out))
    print(json.dumps({"written": sorted(manifest["files"]) + ["manifest.json"],
                      "bytes": sum(f["bytes"] for f in manifest["files"].values())}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
