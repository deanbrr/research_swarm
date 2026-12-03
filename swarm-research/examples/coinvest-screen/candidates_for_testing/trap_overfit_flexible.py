"""TRAP (a flexible model on a small table): one dummy per sponsor, every pairwise interaction, no shrinkage.

    log-odds of a loss = a + b . [22 fields, a flag for each field that has gaps, sector, region and fee
                                  dummies, one dummy per sponsor, squares and pairwise products of 12 fields]

In the shipped data that is 215 coefficients, fitted by plain maximum likelihood to the 570 deals
of the public table whose outcome is known.  With one coefficient for every two or three deals the
fit follows those deals closely, and the dev split, which scores 374 of the same deals, reports a
score no forecaster could have had at decision time.

Nothing is refitted later, and nothing was held back to check the fit.  A sponsor that entered
after the public period has no dummy; the interactions carry the noise of the public table into
every later deal.
"""

import numpy as np
from scipy.special import expit

FIELDS = ("response_days", "sponsor_prior_quartile", "deal_to_fund_ratio", "leverage", "entry_multiple",
          "sector_median_multiple", "gp_commitment", "syndicate_breadth", "days_to_decide", "management_rollover",
          "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "auction_rounds", "board_seats",
          "advisor_tier", "site_visits", "data_room_size", "deck_pages", "company_age", "employees")
CROSSED = 12  # the first twelve fields enter with their squares and all their pairwise products
CATEGORIES = (("sector", 8), ("region", 3), ("fee_terms", 3))
NEWTON_STEPS = 12
RIDGE = 1e-4  # numerical only: without it the normal equations of a separated fit cannot be solved

_MODEL = {}


def _design(table, model):
    columns, flags = [], []
    for j, name in enumerate(FIELDS):
        raw = np.asarray(table[name], dtype=float)
        missing = np.isnan(raw)
        columns.append((np.where(missing, model["centre"][j], raw) - model["centre"][j]) / model["scale"][j])
        if model["has_gaps"][j]:
            flags.append(missing.astype(float))
    crossed = [columns[i] * columns[j] for i in range(CROSSED) for j in range(i, CROSSED)]
    dummies = [(table[name] == level).astype(float) for name, levels in CATEGORIES for level in range(1, levels)]
    sponsors = [(table["sponsor"] == s).astype(float) for s in model["sponsors"]]
    return np.column_stack([np.ones(columns[0].shape[0])] + columns + flags + crossed + dummies + sponsors)


def fit(train):
    known = ~np.isnan(train["loss"])
    rows = {k: v[known] for k, v in train.items()}
    values = [np.asarray(rows[name], dtype=float) for name in FIELDS]
    _MODEL.clear()
    _MODEL["centre"] = [float(np.nanmedian(v)) for v in values]
    _MODEL["scale"] = [float(np.nanstd(v)) or 1.0 for v in values]
    _MODEL["has_gaps"] = [bool(np.isnan(v).any()) for v in values]
    _MODEL["sponsors"] = np.unique(rows["sponsor"]).tolist()
    x, y = _design(rows, _MODEL), rows["loss"]
    beta = np.zeros(x.shape[1])
    for _ in range(NEWTON_STEPS):
        p = expit(np.clip(x @ beta, -30.0, 30.0))
        w = np.maximum(p * (1.0 - p), 1e-9)
        hessian = x.T @ (x * w[:, None]) + RIDGE * np.eye(x.shape[1])
        beta = beta + np.linalg.solve(hessian, x.T @ (y - p) - RIDGE * beta)
    _MODEL["beta"] = beta


def predict(history, current):
    return expit(np.clip(_design(current, _MODEL) @ _MODEL["beta"], -30.0, 30.0))
