# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Generate the data of the coinvest-screen example (fully synthetic, fixed seed).

    uv run prepare.py            rewrite problem/data/public, problem/data/sealed and problem/data/manifest.json
    uv run prepare.py --check    regenerate in memory and compare with the files on disk

The world (everything a model could hope to learn is planted here; see ANSWER_KEY.md).  One row is
one co-investment offered to the investor.  Five years (20 quarters) after the decision the deal is
worth ``multiple`` times the capital put in, and it is a ``loss`` when that is below 1:

    eta   = BASE + u[sponsor] + v[year]                              sponsor effect, decision-year shock
          + B_RESPONSE   * log2(response_days / 6)                   if a request for information was made
          + B_NO_REQUEST                                             if none was made (response_days missing)
          + B_QUARTILE   * (sponsor_prior_quartile - 2.5)            if the sponsor has an earlier fund
          + B_FIRST_TIME                                             if it has none (quartile missing)
          + B_DEAL_TO_FUND * clip(deal_to_fund_ratio - 0.10, 0, 0.10) / 0.05
          + (B_LEVERAGE + B_LEVERAGE_CYCLICAL * cyclical[sector]) * (leverage - 5)
          + B_PREMIUM    * ln(entry_multiple / sector_median_multiple) / ln(1.25)
          + B_SYNDICATE  * log2(syndicate_breadth / 3)
          + B_GP         * log2(gp_commitment / 2)
    L     = eta + logistic noise                    loss = 1 when L > 0, so P(loss) = 1 / (1 + exp(-eta))
    multiple = exp(-MULTIPLE_SCALE * L * m)         m lognormal, so multiple < 1 exactly when loss = 1
    add_ons ~ Poisson(ADD_ON_BASE + ADD_ON_SLOPE * min(multiple, 3))    recorded after the decision

One latent factor per deal (how pressed the sponsor's process is) raises ``response_days`` and
``syndicate_breadth`` and shortens ``days_to_decide``; ``days_to_decide`` has no effect of its own.
Whether a request was made depends on the sponsor's record and on that factor, so ``response_days``
is not missing at random.  Every other field is noise.

Random numbers come from ``numpy.random.RandomState``: its streams are frozen by NumPy's
compatibility policy (NEP 19), so the same seed gives the same data under every NumPy version.
The files are written as uncompressed ``.npz`` archives with fixed timestamps, so regenerating
reproduces them byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

SEED = 20261202  # the date the example was built
PLACEBO_SEED = SEED + 1  # the draw of the placebo outcomes (see placebo_outcomes)

# ------------------------------------------------------------------------------ layout

N_YEARS = 80  # decision years 0..79 (an index, not a calendar)
N_PUBLIC_YEARS = 20  # the public table: deals decided in years 0..19, as it stood at the end of year 19
OUTCOME_LAG = 20  # quarters from the decision quarter to the quarter in which the outcome is known
DEV_FIRST_YEAR = 5  # the dev split scores public deals with a public outcome from this decision year on
HELD_OUT_BLOCKS = (("selection", 12), ("confirm_1", 12), ("confirm_2", 12), ("confirm_3", 12), ("vault", 12))
DEV_SPLIT = "train"
PLACEBO_SPLIT = "placebo"
PLACEBO_MIRRORS = "selection"  # the placebo split replays the deals of this split with outcomes drawn at the reference's forecast

# ------------------------------------------------------------------------- the columns

INT_KEYS = ("deal_id", "year", "quarter", "period", "sponsor", "sector", "region", "fee_terms", "syndicate_breadth",
            "days_to_decide", "auction_rounds", "board_seats", "advisor_tier", "site_visits", "data_room_size",
            "deck_pages", "company_age", "employees")
FLOAT_KEYS = ("response_days", "sponsor_prior_quartile", "deal_to_fund_ratio", "leverage", "entry_multiple",
              "sector_median_multiple", "gp_commitment", "management_rollover", "revenue_growth", "ebitda_margin",
              "customer_concentration", "ceo_tenure")
DECISION_KEYS = INT_KEYS + FLOAT_KEYS  # known when the decision is taken
OUTCOME_KEYS = ("loss", "multiple", "add_ons")  # known OUTCOME_LAG quarters later
TABLE_KEYS = DECISION_KEYS + OUTCOME_KEYS + ("outcome_period",)

SECTORS = ("software", "industrials", "healthcare", "business_services", "consumer_discretionary",
           "consumer_staples", "energy_materials", "financial_services")
CYCLICAL_SECTORS = (1, 4, 6)  # industrials, consumer_discretionary, energy_materials
REGIONS = ("domestic", "neighbouring", "overseas")
FEE_TERMS = ("no fee, no carry", "reduced fee and carry", "full fee and carry")
N_SECTORS, N_REGIONS = len(SECTORS), len(REGIONS)

# ----------------------------------------------------------------------- the planted truth

BASE = -0.95  # log-odds of a loss for the reference deal of the formula above
SIGMA_SPONSOR = 0.40  # sd of the persistent sponsor effect u
SIGMA_YEAR = 0.30  # sd of the decision-year shock v (independent across years)
B_RESPONSE = math.log(1.5)  # per doubling of the response time
B_NO_REQUEST = math.log(0.65)  # no request made, against a request answered in 6 days
B_QUARTILE = math.log(2.2) / 3.0  # per quartile step; bottom against top quartile: odds ratio 2.2
B_FIRST_TIME = math.log(1.35)  # first-time sponsor, against the average rated sponsor
B_DEAL_TO_FUND = math.log(1.6)  # per 5 points of the fund above 10%, capped at 20%
B_LEVERAGE = 0.03  # per turn, outside the cyclical sectors (odds ratio 1.03)
B_LEVERAGE_CYCLICAL = math.log(1.5) - B_LEVERAGE  # added per turn in the cyclical sectors (together: odds ratio 1.5)
B_PREMIUM = math.log(1.4)  # per 25% premium of the entry multiple over the sector median
B_SYNDICATE = math.log(1.35)  # per doubling of the number of co-investors invited
B_GP = math.log(0.76)  # per doubling of the GP commitment
RESPONSE_REF, SYNDICATE_REF, GP_REF, LEVERAGE_REF = 6.0, 3.0, 2.0, 5.0
DEAL_TO_FUND_KNEE, DEAL_TO_FUND_CAP, DEAL_TO_FUND_STEP = 0.10, 0.20, 0.05
MULTIPLE_SCALE = 0.32
MULTIPLE_NOISE = 0.25
ADD_ON_BASE, ADD_ON_SLOPE = 0.5, 1.1

# ------------------------------------------------------------------- the rest of the world

DEALS_PER_YEAR = 40
DEALS_SPREAD = 0.12  # sd of the log of a year's deal count
N_ACTIVE = 60  # sponsors active at any time
MIN_LIFE, EXTRA_LIFE = 5, 12  # a sponsor is active for MIN_LIFE + Geometric(1 / EXTRA_LIFE) years
ACTIVITY_SHAPE = 1.3  # deal flow per sponsor ~ Gamma(shape, mean 1): a few sponsors bring most of the deals
FIRST_YEARS = (3, 4)  # a new sponsor has no prior fund to be ranked by for its first 3 or 4 years
FUND_YEARS = (4, 5, 6)  # after that its standing is measured again every 4, 5 or 6 years
QUARTILE_NOISE = 0.8  # fund-to-fund noise around a sponsor's persistent standing
HOME_SECTOR_SHARE, HOME_REGION_SHARE = 0.6, 0.8
REQUEST_BASE, REQUEST_FIRST_TIME, REQUEST_TOP_HALF, REQUEST_PRESSURE = 0.75, 1.1, -0.5, 0.45
RESPONSE_PRESSURE, RESPONSE_NOISE = 0.55, 0.45  # log response_days = ln 6 + 0.55 pressure + 0.45 noise
SYNDICATE_BASE, SYNDICATE_PRESSURE, SYNDICATE_NOISE = 2.6, 0.40, 0.45
DECIDE_BASE, DECIDE_PRESSURE, DECIDE_NOISE = 15.0, -0.40, 0.35
MISSING = {"management_rollover": 0.08, "revenue_growth": 0.04, "ebitda_margin": 0.04, "customer_concentration": 0.45,
           "ceo_tenure": 0.12}
_QUARTILE_CUTS = np.array([-0.6744897501960817, 0.0, 0.6744897501960817]) * math.sqrt(1.0 + QUARTILE_NOISE**2)
_MAX_FUNDS = 32


def layout() -> dict:
    """Decision years of every split (inclusive), and what is public.

    The public table holds the deals of years ``0 .. N_PUBLIC_YEARS - 1`` as it stood at the end of
    the last public quarter: an outcome is in it when its ``outcome_period`` is not later than that
    quarter.  The dev split scores the public deals from ``DEV_FIRST_YEAR`` up to the last year
    whose deals all have a public outcome.  The held-out blocks follow in time order, without gaps:
    the only link between decision years in this world is the sponsor effect, which no gap removes.
    """
    last_public_period = 4 * N_PUBLIC_YEARS - 1
    last_realised_year = (last_public_period - OUTCOME_LAG - 3) // 4
    splits = {DEV_SPLIT: {"role": "dev", "first_year": DEV_FIRST_YEAR, "last_year": last_realised_year}}
    start = N_PUBLIC_YEARS
    for name, length in HELD_OUT_BLOCKS:
        role = "selection" if name == "selection" else ("vault" if name == "vault" else "confirm")
        splits[name] = {"role": role, "first_year": start, "last_year": start + length - 1}
        start += length
    if start != N_YEARS:
        raise ValueError("the blocks do not add up to N_YEARS")
    mirror = splits[PLACEBO_MIRRORS]
    splits[PLACEBO_SPLIT] = {"role": "placebo", "first_year": mirror["first_year"], "last_year": mirror["last_year"],
                             "outcomes": "placebo.npz"}
    return {"n_years": N_YEARS, "n_public_years": N_PUBLIC_YEARS, "outcome_lag": OUTCOME_LAG,
            "last_public_period": last_public_period, "dev_first_year": DEV_FIRST_YEAR, "splits": splits}


# --------------------------------------------------------------------------- generator


def _sponsors(rs: np.random.RandomState, n_years: int) -> dict:
    """The sponsor population: who is active in which year, and what each sponsor is like.

    ``N_ACTIVE`` sponsors are active in every year.  A sponsor that reaches the end of its life is
    replaced by a new one, so first-time sponsors keep appearing.  The initial population entered
    up to 17 years before year 0, so some of it already has a record.
    """
    cols: dict[str, list] = {k: [] for k in ("entry", "last", "activity", "effect", "standing", "first_years",
                                             "fund_years", "home_sector", "home_region", "fund_noise")}

    def add(year: int, initial: bool) -> int:
        age = int(rs.randint(0, 18))
        life = MIN_LIFE + int(rs.geometric(1.0 / EXTRA_LIFE))
        grace = int(rs.randint(0, 6))
        entry = year - age if initial else year
        last = entry + life - 1
        if last < year:  # an initial sponsor whose life would have ended before year 0 leaves within a few years
            last = year + grace
        cols["entry"].append(entry)
        cols["last"].append(last)
        cols["activity"].append(float(rs.gamma(ACTIVITY_SHAPE, 1.0 / ACTIVITY_SHAPE)))
        cols["effect"].append(float(SIGMA_SPONSOR * rs.standard_normal()))
        cols["standing"].append(float(rs.standard_normal()))  # higher = weaker record
        cols["first_years"].append(int(FIRST_YEARS[int(rs.randint(0, len(FIRST_YEARS)))]))
        cols["fund_years"].append(int(FUND_YEARS[int(rs.randint(0, len(FUND_YEARS)))]))
        cols["home_sector"].append(int(rs.randint(0, N_SECTORS)))
        cols["home_region"].append(int(rs.randint(0, N_REGIONS)))
        cols["fund_noise"].append(rs.standard_normal(_MAX_FUNDS))
        return len(cols["entry"]) - 1

    active_by_year: list[np.ndarray] = []
    for _ in range(N_ACTIVE):
        add(0, True)
    for year in range(n_years):
        active = [s for s in range(len(cols["entry"])) if cols["entry"][s] <= year <= cols["last"][s]]
        while len(active) < N_ACTIVE:
            active.append(add(year, False))
        active_by_year.append(np.array(active, dtype=np.int64))
    out = {k: np.array(v) for k, v in cols.items()}
    out["active_by_year"] = active_by_year
    return out


def _quartile(sponsors: dict, sponsor: np.ndarray, year: np.ndarray) -> np.ndarray:
    """Prior-fund quartile of each deal's sponsor in the deal's year (1 = top); NaN while the sponsor has no prior fund."""
    rated_for = year - sponsors["entry"][sponsor] - sponsors["first_years"][sponsor]  # years since the first ranking
    fund = np.where(rated_for >= 0, rated_for // sponsors["fund_years"][sponsor], 0)
    noise = sponsors["fund_noise"][sponsor, np.minimum(fund, _MAX_FUNDS - 1)]
    value = sponsors["standing"][sponsor] + QUARTILE_NOISE * noise
    quartile = 1.0 + np.searchsorted(_QUARTILE_CUTS, value)
    return np.where(rated_for >= 0, quartile, np.nan)


def linear_predictor(table: dict) -> dict:
    """The planted effects of the decision-time fields, term by term (log-odds; see the module docstring).

    ``table`` needs the decision-time columns only.  Returns one array per term and ``fields``, their
    sum.  The sponsor effect, the year shock and ``BASE`` are not included.
    """
    response = np.asarray(table["response_days"], dtype=float)
    asked = ~np.isnan(response)
    quartile = np.asarray(table["sponsor_prior_quartile"], dtype=float)
    rated = ~np.isnan(quartile)
    cyclical = np.isin(np.asarray(table["sector"]), CYCLICAL_SECTORS)
    excess = np.clip(np.asarray(table["deal_to_fund_ratio"], dtype=float) - DEAL_TO_FUND_KNEE, 0.0,
                     DEAL_TO_FUND_CAP - DEAL_TO_FUND_KNEE) / DEAL_TO_FUND_STEP
    terms = {
        "response": np.where(asked, B_RESPONSE * np.log2(np.where(asked, response, RESPONSE_REF) / RESPONSE_REF), 0.0),
        "no_request": np.where(asked, 0.0, B_NO_REQUEST),
        "quartile": np.where(rated, B_QUARTILE * (np.where(rated, quartile, 2.5) - 2.5), 0.0),
        "first_time": np.where(rated, 0.0, B_FIRST_TIME),
        "deal_to_fund": B_DEAL_TO_FUND * excess,
        "leverage": (B_LEVERAGE + B_LEVERAGE_CYCLICAL * cyclical) * (np.asarray(table["leverage"], dtype=float) - LEVERAGE_REF),
        "premium": B_PREMIUM * np.log(np.asarray(table["entry_multiple"], dtype=float)
                                      / np.asarray(table["sector_median_multiple"], dtype=float)) / math.log(1.25),
        "syndicate": B_SYNDICATE * np.log2(np.asarray(table["syndicate_breadth"], dtype=float) / SYNDICATE_REF),
        "gp": B_GP * np.log2(np.asarray(table["gp_commitment"], dtype=float) / GP_REF),
    }
    terms["fields"] = sum(terms.values())
    return terms


def generate(seed: int = SEED) -> dict:
    """One synthetic world: ``table`` (every deal with its outcome) and ``truth`` (parameters and latent parts).

    ``table`` maps each name of ``TABLE_KEYS`` to an array with one entry per deal, sorted by decision
    quarter; ``deal_id`` is the row number.  ``truth`` holds the sponsor table, the year shocks, the
    linear predictor term by term and the true probability of a loss for every deal.  The shipped
    data are ``generate(SEED)``; any other seed is a fresh world from the same process.
    """
    rs = np.random.RandomState(seed)
    Y = N_YEARS

    # ---- years and sectors
    year_shock = SIGMA_YEAR * rs.standard_normal(Y)
    per_year = np.clip(np.rint(DEALS_PER_YEAR * np.exp(DEALS_SPREAD * rs.standard_normal(Y))), 28, 56).astype(np.int64)
    market = np.empty(Y)
    shocks = rs.standard_normal(Y)
    market[0] = 0.12 * shocks[0]
    for y in range(1, Y):
        market[y] = 0.8 * market[y - 1] + 0.12 * math.sqrt(1.0 - 0.64) * shocks[y]
    sector_base = rs.uniform(8.0, 13.0, N_SECTORS)
    sector_median = np.round(sector_base[:, None] * np.exp(market[None, :] + 0.05 * rs.standard_normal((N_SECTORS, Y))), 1)

    # ---- sponsors, and which sponsor brings which deal
    sponsors = _sponsors(rs, Y)
    year_parts, quarter_parts, sponsor_parts = [], [], []
    for y in range(Y):
        active = sponsors["active_by_year"][y]
        weight = sponsors["activity"][active]
        n = int(per_year[y])
        year_parts.append(np.full(n, y, dtype=np.int64))
        quarter_parts.append(rs.randint(1, 5, size=n))
        sponsor_parts.append(active[rs.choice(active.size, size=n, p=weight / weight.sum())])
    year = np.concatenate(year_parts)
    quarter = np.concatenate(quarter_parts).astype(np.int64)
    sponsor = np.concatenate(sponsor_parts)
    order = np.argsort(4 * year + quarter - 1, kind="stable")
    year, quarter, sponsor = year[order], quarter[order], sponsor[order]
    period = 4 * year + quarter - 1
    N = int(year.size)

    # ---- decision-time fields
    z = rs.standard_normal((N, 12))
    u = rs.random_sample((N, 12))
    home = u[:, 0] < HOME_SECTOR_SHARE
    sector = np.where(home, sponsors["home_sector"][sponsor], rs.randint(0, N_SECTORS, size=N)).astype(np.int64)
    region = np.where(u[:, 1] < HOME_REGION_SHARE, sponsors["home_region"][sponsor], rs.randint(0, N_REGIONS, size=N)).astype(np.int64)
    quartile = _quartile(sponsors, sponsor, year)
    first_time = np.isnan(quartile)
    pressure = z[:, 0]  # how pressed the sponsor's process is on this deal
    ask = (REQUEST_BASE + REQUEST_FIRST_TIME * first_time + REQUEST_TOP_HALF * (quartile <= 2.0) + REQUEST_PRESSURE * pressure)
    asked = u[:, 2] < 1.0 / (1.0 + np.exp(-ask))
    response = np.maximum(1.0, np.rint(np.exp(math.log(RESPONSE_REF) + RESPONSE_PRESSURE * pressure + RESPONSE_NOISE * z[:, 1])))
    response_days = np.where(asked, response, np.nan)
    syndicate = 1 + rs.poisson(np.exp(math.log(SYNDICATE_BASE) + SYNDICATE_PRESSURE * pressure + SYNDICATE_NOISE * z[:, 2]))
    days_to_decide = np.maximum(3.0, np.rint(np.exp(math.log(DECIDE_BASE) + DECIDE_PRESSURE * pressure + DECIDE_NOISE * z[:, 3])))
    deal_to_fund = np.round(np.clip(np.exp(math.log(0.06) + 0.6 * z[:, 4]), 0.005, 0.40), 3)
    median = sector_median[sector, year]
    entry_multiple = np.round(median * np.exp(0.22 * z[:, 5]), 1)
    leverage = np.round(np.clip(5.0 + 0.97 * z[:, 6] + 0.25 * z[:, 5], 1.0, 9.0), 1)
    gp_commitment = np.round(np.clip(np.exp(math.log(GP_REF) + 0.6 * z[:, 7]), 0.2, 15.0), 2)
    rollover = np.round(np.clip(35.0 + 18.0 * z[:, 8], 0.0, 100.0), 0)
    growth = np.round(8.0 + 9.0 * z[:, 9], 1)
    margin = np.round(np.clip(21.0 + 8.0 * z[:, 10], 2.0, 60.0), 1)
    concentration = np.round(np.clip(np.exp(math.log(14.0) + 0.6 * z[:, 11]), 1.0, 90.0), 0)
    fee_terms = np.searchsorted(np.array([0.35, 0.75]), u[:, 3]).astype(np.int64)
    auction_rounds = 1 + np.searchsorted(np.array([0.3, 0.8]), u[:, 4]).astype(np.int64)
    board_seats = np.searchsorted(np.array([0.5, 0.9]), u[:, 5]).astype(np.int64)
    advisor_tier = 1 + np.searchsorted(np.array([0.25, 0.7]), u[:, 6]).astype(np.int64)
    w = rs.standard_normal((N, 4))
    data_room = np.rint(np.exp(math.log(600.0) + 0.7 * w[:, 0])).astype(np.int64)
    deck_pages = np.rint(np.clip(62.0 + 18.0 * w[:, 1], 15.0, 160.0)).astype(np.int64)
    company_age = np.maximum(2, np.rint(np.exp(math.log(22.0) + 0.7 * w[:, 2]))).astype(np.int64)
    employees = np.maximum(10, np.rint(np.exp(math.log(900.0) + 1.0 * w[:, 3]))).astype(np.int64)
    ceo_tenure = np.round(rs.gamma(2.0, 3.5, size=N), 1)
    site_visits = rs.poisson(1.2, size=N).astype(np.int64)

    def with_gaps(values: np.ndarray, column: int, name: str) -> np.ndarray:
        return np.where(u[:, column] < MISSING[name], np.nan, values)

    table: dict[str, np.ndarray] = {
        "deal_id": np.arange(N, dtype=np.int64), "year": year, "quarter": quarter, "period": period, "sponsor": sponsor,
        "sector": sector, "region": region, "fee_terms": fee_terms, "syndicate_breadth": syndicate.astype(np.int64),
        "days_to_decide": days_to_decide.astype(np.int64), "auction_rounds": auction_rounds, "board_seats": board_seats,
        "advisor_tier": advisor_tier, "site_visits": site_visits, "data_room_size": data_room, "deck_pages": deck_pages,
        "company_age": company_age, "employees": employees,
        "response_days": response_days, "sponsor_prior_quartile": quartile, "deal_to_fund_ratio": deal_to_fund,
        "leverage": leverage, "entry_multiple": entry_multiple, "sector_median_multiple": median,
        "gp_commitment": gp_commitment, "management_rollover": with_gaps(rollover, 7, "management_rollover"),
        "revenue_growth": with_gaps(growth, 8, "revenue_growth"), "ebitda_margin": with_gaps(margin, 9, "ebitda_margin"),
        "customer_concentration": with_gaps(concentration, 10, "customer_concentration"),
        "ceo_tenure": with_gaps(ceo_tenure, 11, "ceo_tenure"),
    }

    # ---- outcomes (the planted effects are exact for the stored, rounded values)
    terms = linear_predictor(table)
    eta = BASE + sponsors["effect"][sponsor] + year_shock[year] + terms["fields"]
    noise_u = np.clip(rs.random_sample(N), 1e-12, 1.0 - 1e-12)
    latent = eta + np.log(noise_u / (1.0 - noise_u))
    loss = latent > 0.0
    multiple = np.round(np.exp(-MULTIPLE_SCALE * latent * np.exp(MULTIPLE_NOISE * rs.standard_normal(N))), 2)
    multiple = np.where(loss, np.minimum(multiple, 0.99), np.maximum(multiple, 1.0))
    add_ons = rs.poisson(ADD_ON_BASE + ADD_ON_SLOPE * np.minimum(multiple, 3.0))
    table["loss"] = loss.astype(float)
    table["multiple"] = multiple
    table["add_ons"] = add_ons.astype(float)
    table["outcome_period"] = period + OUTCOME_LAG

    truth = {
        "year_shock": year_shock, "deals_per_year": per_year, "sector_median": sector_median, "sponsors": sponsors,
        "pressure": pressure, "terms": terms, "eta": eta, "probability": 1.0 / (1.0 + np.exp(-eta)),
        "sponsor_effect": sponsors["effect"][sponsor], "first_time": first_time, "asked": asked,
    }
    return {"table": table, "truth": truth, "seed": int(seed)}


# ------------------------------------------------------------------------------ oracle


def oracle_probability(world: dict, sponsor_known: bool = True, year_known: bool = False, nodes: int = 40) -> np.ndarray:
    """P(loss) of every deal for a forecaster who knows the planted parameters.

    ``year_known=True`` gives the true probabilities: the sponsor effect and the decision-year shock
    are known.  Nobody can know the year shock at decision time (it is independent across years and
    shows only in outcomes that arrive five years later), so the default integrates it out:

        p = E_v[ 1 / (1 + exp(-(eta_without_v + v))) ],   v ~ N(0, SIGMA_YEAR^2)

    by Gauss-Hermite quadrature with ``nodes`` points.  That is the conditional expectation of the
    outcome given everything knowable when the decision is taken, and under a squared-error score no
    function of that information has a lower expected loss.  ``sponsor_known=False`` integrates the
    sponsor effect out as well (variance SIGMA_SPONSOR^2 + SIGMA_YEAR^2): a forecaster who knows
    every coefficient and nothing about the sponsor beyond the fields of the deal.
    """
    truth = world["truth"]
    eta = np.asarray(truth["eta"], dtype=float)
    variance = 0.0
    if not year_known:
        eta = eta - truth["year_shock"][world["table"]["year"]]
        variance += SIGMA_YEAR**2
    if not sponsor_known:
        eta = eta - truth["sponsor_effect"]
        variance += SIGMA_SPONSOR**2
    if variance == 0.0:
        return 1.0 / (1.0 + np.exp(-eta))
    x, w = np.polynomial.hermite.hermgauss(nodes)
    shifted = eta[:, None] + math.sqrt(2.0 * variance) * x[None, :]
    return (1.0 / (1.0 + np.exp(-shifted))) @ (w / math.sqrt(math.pi))


# --------------------------------------------------------------------- what is published


def public_table(world: dict) -> dict:
    """The public table: deals of the public years, outcomes only where they were known at publication.

    A pending deal has NaN in ``loss``, ``multiple`` and ``add_ons`` and -1 in ``outcome_period``.
    """
    lay = layout()
    table = world["table"]
    rows = table["year"] < lay["n_public_years"]
    known = table["outcome_period"][rows] <= lay["last_public_period"]
    out = {k: table[k][rows].copy() for k in DECISION_KEYS}
    for k in OUTCOME_KEYS:
        out[k] = np.where(known, table[k][rows], np.nan)
    out["outcome_period"] = np.where(known, table["outcome_period"][rows], -1)
    return out


def sealed_tables(world: dict) -> dict:
    """Everything that is not public: the later deals in full, and the outcomes still pending at publication."""
    lay = layout()
    table = world["table"]
    later = table["year"] >= lay["n_public_years"]
    pending = (~later) & (table["outcome_period"] > lay["last_public_period"])
    out = {k: table[k][later].copy() for k in TABLE_KEYS}
    out["pending_deal_id"] = table["deal_id"][pending].copy()
    for k in OUTCOME_KEYS + ("outcome_period",):
        out["pending_" + k] = table[k][pending].copy()
    return out


def placebo_rows(world: dict) -> np.ndarray:
    """Row numbers, in the world's table, of the deals the placebo split replays (the mirrored split, in table order)."""
    spec = layout()["splits"][PLACEBO_SPLIT]
    year = world["table"]["year"]
    return np.flatnonzero((year >= spec["first_year"]) & (year <= spec["last_year"]))


def placebo_walk(world: dict, uniform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Placebo losses for the deals of the mirrored split, and the probability each one was drawn with.

    ``uniform`` holds one number in [0, 1) per deal of the split, in table order, on its last axis;
    leading axes are separate draws.  The decision quarters of the split are walked in time order.
    At each quarter the probability is the loss rate among the outcomes known at the start of that
    quarter, exactly as the evaluator's history shows them (``evaluate.history_view``): every deal
    offered before the quarter whose ``outcome_period`` is at least 0 and at most the quarter.  For
    a deal decided before the split that is its real outcome, for an earlier deal of the split
    itself the placebo outcome already drawn.  With no outcome known the probability is 0.5.  A deal
    of the quarter is a loss when its number is below the probability.

    That probability is what the placebo reference (``problem/baseline/placebo_reference.py``)
    answers for the same deal, so the reference's forecast is the true probability of every placebo
    outcome.  Returns ``(loss, probability)``, both of the shape of ``uniform``.
    """
    spec = layout()["splits"][PLACEBO_SPLIT]
    table = world["table"]
    rows = placebo_rows(world)
    u = np.asarray(uniform, dtype=float)
    if u.shape[-1:] != (rows.size,):
        raise ValueError(f"placebo_walk needs one number per deal of the split on the last axis ({rows.size})")
    before = table["year"] < spec["first_year"]  # decided before the split, so offered before each of its quarters
    real_loss, real_known_at = table["loss"][before], table["outcome_period"][before]
    period, known_at = table["period"][rows], table["outcome_period"][rows]
    loss, probability = np.zeros(u.shape), np.empty(u.shape)
    for t in np.unique(period):
        seen_before = (real_known_at >= 0) & (real_known_at <= t)
        seen_split = (period < t) & (known_at >= 0) & (known_at <= t)
        n_known = int(seen_before.sum()) + int(seen_split.sum())
        if n_known:  # losses are 0 or 1, so the sums are exact and the rate is the reference's own number, bit for bit
            rate = np.asarray((real_loss[seen_before].sum() + loss[..., seen_split].sum(axis=-1)) / n_known)
        else:
            rate = np.full(u.shape[:-1], 0.5)
        now = period == t
        probability[..., now] = rate[..., None]
        loss[..., now] = u[..., now] < rate[..., None]
    return loss, probability


def _placebo_uniforms(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The random numbers of one placebo draw in their fixed order: ``n`` for the losses, then ``n`` for the donors."""
    rs = np.random.RandomState(seed)
    return rs.random_sample(n), rs.random_sample(n)


def placebo_outcomes(world: dict, seed: int = PLACEBO_SEED) -> dict:
    """Placebo outcomes for the deals of the mirrored split, drawn at the forecast of the placebo reference.

    The decision-time fields, the sponsors and the years stay where they were; only the outcomes are
    new.  ``loss`` comes from ``placebo_walk``: quarter by quarter, every deal is a loss with the
    probability the reference gives it (the loss rate among the outcomes known so far),
    independently of everything the deal shows.  The reference's forecast p is therefore the true
    probability of every placebo outcome.  For any other forecast q that is made without the
    outcome it forecasts, the expected gain over the reference is minus the mean of (q - p)^2, which
    is never positive.  What a deal's score difference adds to that, 2 (q - p) (loss - p), has mean
    zero given everything drawn before it, so its sums over decision years are uncorrelated, as the
    control's test (clusters by decision year) assumes.  A candidate that knows outcomes it should
    not know still wins by a wide margin.

    Permuting the real outcomes among the deals, which this function did before, has neither
    property.  A permutation keeps the number of losses of the split, so the reference, which
    estimates the loss rate from history, is off by the same amount in every year of the split, and
    a candidate that is the reference plus a small constant is really better or really worse there.
    README.md has the measured rates.

    ``multiple`` and ``add_ons`` are copied together from one real deal of the split with the same
    ``loss``, chosen at random with replacement, so the three outcome fields of a deal are always a
    combination that occurs.

    Random numbers come from one ``numpy.random.RandomState(seed)``, in this order: first
    ``random_sample(n)``, one number per deal in table order, which decides the losses
    (``placebo_walk``); then ``random_sample(n)`` again, one number v per deal in table order, which
    picks the donor: entry ``floor(v * m)`` of the ``m`` real deals of the split with that ``loss``,
    in table order.
    """
    table = world["table"]
    rows = placebo_rows(world)
    u, v = _placebo_uniforms(rows.size, seed)
    loss, _ = placebo_walk(world, u)
    real = table["loss"][rows]
    donor = np.zeros(rows.size, dtype=np.int64)
    for value in (0.0, 1.0):
        wanted, pool = loss == value, np.flatnonzero(real == value)
        if not wanted.any():
            continue
        if pool.size == 0:
            raise ValueError(f"no real deal of the split has loss = {value:g} to copy multiple and add_ons from")
        donor[wanted] = pool[np.minimum((v[wanted] * pool.size).astype(np.int64), pool.size - 1)]
    return {"deal_id": table["deal_id"][rows].copy(), "loss": loss,
            "multiple": table["multiple"][rows][donor], "add_ons": table["add_ons"][rows][donor]}


def placebo_probabilities(world: dict, seed: int = PLACEBO_SEED) -> np.ndarray:
    """The probability with which each loss of ``placebo_outcomes(world, seed)`` was drawn.

    One entry per deal of the mirrored split, in the order of ``placebo_outcomes(world, seed)["deal_id"]``.
    It is what the placebo reference answers for that deal when the evaluator walks the placebo
    split; a test compares the two on the shipped data.
    """
    rows = placebo_rows(world)
    return placebo_walk(world, _placebo_uniforms(rows.size, seed)[0])[1]


def splits_document() -> dict:
    """The content of ``sealed/splits.json``: the decision years of every held-out split."""
    lay = layout()
    held_out = {name: {k: spec[k] for k in ("first_year", "last_year", "outcomes") if k in spec}
                for name, spec in lay["splits"].items() if name != DEV_SPLIT}
    return {"splits": held_out}


# ---------------------------------------------------------------------- research notes

# Twelve claims "from the literature" of this synthetic world.  ``text`` and ``sample`` are published
# in RESEARCH_NOTES.md; ``kind`` and ``truth`` are the answer key and are published nowhere in problem/.
NOTES = (
    {"id": "N01", "signal": "`response_days`", "title": "Response time to information requests", "odds_ratio": 1.5,
     "text": "Among deals on which the investor asked for more information, a slow answer is a bad sign. Each doubling of the "
             "number of business days the sponsor took to answer goes with about 1.5 times the odds of a loss, measured "
             "against a typical answer of six days. Because the effect is per doubling, the step from 3 to 6 days counts "
             "as much as the step from 12 to 24.",
     "sample": "2,300 buyout co-investments from all sectors; a model with several deal characteristics.",
     "kind": "right", "truth": "odds ratio per doubling exp(B_RESPONSE)"},
    {"id": "N02", "signal": "`syndicate_breadth`", "title": "Breadth of the syndicate", "odds_ratio": 2.5,
     "text": "Deals offered to a wide circle of co-investors lose more often. Measured against a deal shown to two "
             "co-investors, the odds of a loss are about 2.5 times as high for each doubling of the number invited.",
     "sample": "64 deals from the log of one investor.",
     "kind": "overstated", "truth": "right direction; the true log odds ratio per doubling is B_SYNDICATE, a third of the published one"},
    {"id": "N03", "signal": "`sponsor_prior_quartile`", "title": "Sponsor track record", "odds_ratio": 2.2,
     "text": "Deals from sponsors whose previous fund was in the bottom quartile have about 2.2 times the odds of a loss of "
             "deals from top-quartile sponsors. The three steps between the quartiles are about equal.",
     "sample": "3,100 deals from sponsors with at least one earlier fund.",
     "kind": "right", "truth": "odds ratio bottom against top exp(3 * B_QUARTILE)"},
    {"id": "N04", "signal": "`sponsor_prior_quartile`, where it is missing", "title": "First-time sponsors", "odds_ratio": 0.7,
     "text": "Deals from first-time sponsors lose less often than deals from established sponsors: about 0.7 times the "
             "odds of a loss. A new team brings its best deal.",
     "sample": "410 minority growth investments.",
     "kind": "wrong sign", "truth": "from another segment; here a first-time sponsor has odds ratio exp(B_FIRST_TIME) against the average rated sponsor"},
    {"id": "N05", "signal": "`leverage`", "title": "Leverage", "odds_ratio": 1.5,
     "text": "Each additional turn of leverage (net debt over EBITDA) multiplies the odds of a loss by about 1.5.",
     "sample": "880 buyouts in industrials, consumer discretionary, and energy and materials.",
     "kind": "one segment", "truth": "holds in the three cyclical sectors of its sample (exp(B_LEVERAGE + B_LEVERAGE_CYCLICAL)); elsewhere exp(B_LEVERAGE)"},
    {"id": "N06", "signal": "`add_ons`", "title": "Add-on acquisitions", "odds_ratio": 0.55,
     "text": "Deals that go on to make add-on acquisitions lose less often: each add-on goes with about 0.55 times the "
             "odds of a loss.",
     "sample": "1,700 realised deals.",
     "kind": "after the decision", "truth": "true of realised deals and useless: add_ons is recorded after the decision and follows the outcome"},
    {"id": "N07", "signal": "`entry_multiple` over `sector_median_multiple`", "title": "Entry price", "odds_ratio": 1.4,
     "text": "Paying more than the sector's median multiple is costly: a premium of 25% over the sector median goes with "
             "about 1.4 times the odds of a loss, and a discount with correspondingly lower odds. The level of the "
             "multiple says little once the sector median of the year is taken into account.",
     "sample": "2,700 deals from all sectors; a model with several deal characteristics.",
     "kind": "right", "truth": "odds ratio per 25% premium exp(B_PREMIUM)"},
    {"id": "N08", "signal": "`management_rollover`", "title": "Management rollover", "odds_ratio": 0.8,
     "text": "Deals in which management reinvests more of its proceeds lose less often: about 0.8 times the odds of a loss "
             "for every 10 points of rollover.",
     "sample": "520 deals; a survey among practitioners.",
     "kind": "nothing", "truth": "the field carries nothing in this world"},
    {"id": "N09", "signal": "`response_days`, where it is missing", "title": "No request for information", "odds_ratio": 0.65,
     "text": "Deals on which the investor saw no need to ask for more information have about 0.65 times the odds of a loss "
             "of deals with a request that was answered in the typical six days.",
     "sample": "2,300 buyout co-investments from all sectors (the data of note N01).",
     "kind": "right", "truth": "odds ratio exp(B_NO_REQUEST)"},
    {"id": "N10", "signal": "`days_to_decide`", "title": "Decision window", "odds_ratio": 1.4,
     "text": "A short decision window is a warning: each halving of the number of days the sponsor allows for the decision "
             "goes with about 1.4 times the odds of a loss.",
     "sample": "1,150 deals; a comparison on this one characteristic, nothing else held fixed.",
     "kind": "proxy", "truth": "no effect of its own: it moves with response_days and syndicate_breadth, which are already counted"},
    {"id": "N11", "signal": "`deal_to_fund_ratio`", "title": "Deal size relative to the fund", "odds_ratio": 1.6,
     "text": "A deal that is a large share of the sponsor's fund is riskier. Up to about 10% of the fund the share makes no "
             "difference; above that, every further 5 points go with about 1.6 times the odds of a loss, up to 20% of the "
             "fund.",
     "sample": "2,900 deals from all sectors; a model with several deal characteristics.",
     "kind": "right", "truth": "odds ratio per 5 points above 10% exp(B_DEAL_TO_FUND), capped at 20%"},
    {"id": "N12", "signal": "`gp_commitment`", "title": "GP commitment", "odds_ratio": 0.45,
     "text": "Sponsors with more of their own money in the fund lose less often: about 0.45 times the odds of a loss for "
             "each doubling of the GP commitment.",
     "sample": "48 deals.",
     "kind": "overstated", "truth": "right direction; the true log odds ratio per doubling is B_GP, a third of the published one"},
)

NOTE_TRUE_ODDS_RATIO = {
    "N01": math.exp(B_RESPONSE), "N02": math.exp(B_SYNDICATE), "N03": math.exp(3.0 * B_QUARTILE), "N04": math.exp(B_FIRST_TIME),
    "N05": math.exp(B_LEVERAGE + B_LEVERAGE_CYCLICAL), "N06": None, "N07": math.exp(B_PREMIUM), "N08": 1.0,
    "N09": math.exp(B_NO_REQUEST), "N10": 1.0, "N11": math.exp(B_DEAL_TO_FUND), "N12": math.exp(B_GP),
}


def research_notes_markdown() -> str:
    """The text of ``public/RESEARCH_NOTES.md`` (what the swarm may read: no verdicts)."""
    lines = [
        "# Research notes", "",
        "Twelve claims from the literature of this synthetic world, as an analyst might have collected them.",
        "Nothing here comes from a real study: the claims, the sample sizes and the segments were invented together",
        "with the data. Each note names a signal, a direction, a rough size as an odds ratio for a loss (above 1",
        "means more losses) and the sample the claim came from.", "",
        "The notes are part of the open data. Read them, check them against the public table, use them or leave",
        "them. They are not handed to a candidate at run time.", "",
    ]
    for note in NOTES:
        lines += [f"## {note['id']}. {note['title']}", "", f"Signal: {note['signal']}. Odds ratio: about {note['odds_ratio']:g}.", "",
                  note["text"], "", f"Sample: {note['sample']}", ""]
    return "\n".join(_wrap(line) for line in lines).rstrip("\n") + "\n"


def _wrap(line: str, width: int = 110) -> str:
    """Break a long line of prose at spaces (headings and short lines pass through)."""
    if len(line) <= width or line.startswith("#"):
        return line
    out, current = [], ""
    for word in line.split(" "):
        if current and len(current) + 1 + len(word) > width:
            out.append(current)
            current = word
        else:
            current = word if not current else current + " " + word
    out.append(current)
    return "\n".join(out)


# ------------------------------------------------------------------------------- files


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


def stored_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compact dtypes for the files: whole numbers as int32, everything else as float64."""
    out = {}
    for name, values in arrays.items():
        values = np.asarray(values)
        out[name] = values.astype(np.int32) if values.dtype.kind in "iu" else values.astype(np.float64)
    return out


def dataset_files(seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> dict[str, bytes]:
    """Relative path -> file content for everything under ``problem/data/`` except the manifest."""
    world = generate(seed)
    return {
        "public/train.npz": npz_bytes(stored_arrays(public_table(world))),
        "public/RESEARCH_NOTES.md": research_notes_markdown().encode("utf-8"),
        "sealed/future.npz": npz_bytes(stored_arrays(sealed_tables(world))),
        "sealed/placebo.npz": npz_bytes(stored_arrays(placebo_outcomes(world, placebo_seed))),
        "sealed/splits.json": (json.dumps(splits_document(), indent=2) + "\n").encode("utf-8"),
    }


def split_counts(world: dict) -> dict:
    """Deals and decision years scored in each split of a world."""
    lay = layout()
    year = world["table"]["year"]
    out = {}
    for name, spec in lay["splits"].items():
        rows = (year >= spec["first_year"]) & (year <= spec["last_year"])
        out[name] = {"role": spec["role"], "n_deals": int(rows.sum()), "n_years": int(np.unique(year[rows]).size)}
    return out


def manifest_for(files: dict[str, bytes], seed: int = SEED) -> dict:
    """What was generated: hashes, shapes and unit counts.

    The manifest is copied into every run directory, where agents can read it, so it carries nothing
    about the planted truth: no parameters, no generator settings, no split boundaries.
    """
    lay = layout()
    world = generate(seed)
    entries = {}
    for rel in sorted(files):
        entry: dict = {"bytes": len(files[rel]), "sha256": hashlib.sha256(files[rel]).hexdigest()}
        if rel.endswith(".npz"):
            with np.load(io.BytesIO(files[rel]), allow_pickle=False) as z:
                entry["arrays"] = {k: {"dtype": str(z[k].dtype), "shape": list(z[k].shape)} for k in sorted(z.files)}
        entries[rel] = entry
    return {
        "schema": "coinvest-screen-data/1",
        "n_deals_public": int((world["table"]["year"] < lay["n_public_years"]).sum()),
        "n_years_public": lay["n_public_years"], "quarters_to_outcome": lay["outcome_lag"],
        "splits": split_counts(world),
        "files": entries,
    }


def build(data_dir: Path, seed: int = SEED, placebo_seed: int = PLACEBO_SEED) -> dict:
    """Write ``public/``, ``sealed/`` and ``manifest.json`` under ``data_dir``; returns the manifest."""
    files = dataset_files(seed, placebo_seed)
    manifest = manifest_for(files, seed)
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
    files = dataset_files(seed, placebo_seed)
    for rel, content in files.items():
        path = Path(data_dir) / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif path.read_bytes() != content:
            problems.append(f"differs: {rel}")
    manifest = Path(data_dir) / "manifest.json"
    expected = (json.dumps(manifest_for(files, seed), indent=2) + "\n").encode("utf-8")
    if not manifest.exists():
        problems.append("missing: manifest.json")
    elif manifest.read_bytes() != expected:
        problems.append("differs: manifest.json")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the coinvest-screen example data.")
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
