"""Known-good candidate: a logistic model on nine signals, shrunk toward the research notes that deserve trust.

    log-odds of a loss = a + b . x + u[sponsor]

``x`` is built from seven fields: the response time and whether a request was made, the sponsor's
prior quartile and whether it has one, the deal's share of the fund above 10%, leverage in the
three cyclical sectors, the entry multiple against the sector median, the breadth of the syndicate
and the GP commitment.  The coefficients ``b`` are a penalised maximum-likelihood fit whose penalty
pulls each one toward a prior value:

* the published log odds ratio for the notes that rest on thousands of deals of this kind (N01,
  N03, N07, N09, N11), and for N05 inside the sectors of its sample;
* zero, with the sign fixed, for the two notes that rest on a few dozen deals (N02, N12);
* zero, with the sign left to the data, for first-time sponsors (N04 comes from another segment).

The other notes are not used: N06 needs a field recorded after the decision, N08 is a survey, and
N10 compares deals on one characteristic that moves with two signals already in the model.  The
choice was made from what the notes say about their own samples; the public table is too small to
confirm or refute most of them.  ``u`` is one effect per sponsor, shrunk toward zero, so a sponsor
with two realised deals moves little and one with thirty moves a lot.

There is no ``fit``: everything is estimated again at each decision quarter from the outcomes
known by then, so the dev score of this file is a walk-forward score.
"""

import math

import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import expit

CYCLICAL = (1, 4, 6)  # industrials, consumer discretionary, energy and materials: the sample of note N05
PRIOR_SD = 0.15  # how far a coefficient may drift from its prior value before the data have to pay for it
SPONSOR_SD = 0.35  # prior spread of the sponsor effects
INTERCEPT_PRIOR = (math.log(1.0 / 2.0), 1.0)  # a third of deals losing, held loosely
ROUNDS = 10

#                 signal            prior value          lower    upper
SIGNALS = (
    ("response",      math.log(1.5),        -np.inf, np.inf),  # N01, per doubling of the response time
    ("no_request",    math.log(0.65),       -np.inf, np.inf),  # N09
    ("quartile",      math.log(2.2) / 3.0,  -np.inf, np.inf),  # N03, per quartile step
    ("first_time",    0.0,                  -np.inf, np.inf),
    ("deal_to_fund",  math.log(1.6),        -np.inf, np.inf),  # N11, per 5 points of the fund above 10%
    ("leverage",      math.log(1.5),        -np.inf, np.inf),  # N05, per turn, cyclical sectors only
    ("premium",       math.log(1.4),        -np.inf, np.inf),  # N07, per 25% over the sector median
    ("syndicate",     0.0,                  0.0,     np.inf),  # N02: direction only
    ("gp",            0.0,                  -np.inf, 0.0),     # N12: direction only
)


def _signals(table):
    """The nine signals, one row per deal."""
    response = table["response_days"]
    asked = ~np.isnan(response)
    quartile = table["sponsor_prior_quartile"]
    rated = ~np.isnan(quartile)
    cyclical = np.isin(table["sector"], CYCLICAL)
    return np.column_stack([
        np.where(asked, np.log2(np.where(asked, response, 6.0) / 6.0), 0.0),
        (~asked).astype(float),
        np.where(rated, np.where(rated, quartile, 2.5) - 2.5, 0.0),
        (~rated).astype(float),
        np.clip(table["deal_to_fund_ratio"] - 0.10, 0.0, 0.10) / 0.05,
        np.where(cyclical, table["leverage"] - 5.0, 0.0),
        np.log(table["entry_multiple"] / table["sector_median_multiple"]) / math.log(1.25),
        np.log2(table["syndicate_breadth"] / 3.0),
        np.log2(table["gp_commitment"] / 2.0),
    ])


def _estimate(x, y, sponsor, n_sponsors):
    """Intercept and coefficients (one vector) and the sponsor effects, by alternating Newton steps."""
    prior = np.array([INTERCEPT_PRIOR[0]] + [s[1] for s in SIGNALS])
    precision = np.diag([1.0 / INTERCEPT_PRIOR[1] ** 2] + [1.0 / PRIOR_SD**2] * len(SIGNALS))
    lower = np.array([-np.inf] + [s[2] for s in SIGNALS])
    upper = np.array([np.inf] + [s[3] for s in SIGNALS])
    design = np.column_stack([np.ones(y.shape[0]), x])
    beta = prior.copy()
    effect = np.zeros(n_sponsors)
    for _ in range(ROUNDS):
        offset = effect[sponsor]
        eta = design @ beta + offset
        p = expit(eta)
        w = np.maximum(p * (1.0 - p), 1e-6)
        target = eta - offset + (y - p) / w
        hessian = design.T @ (design * w[:, None]) + precision
        root = np.linalg.cholesky(hessian).T  # hessian = root' root
        unconstrained = np.linalg.solve(hessian, design.T @ (w * target) + precision @ prior)
        beta = lsq_linear(root, root @ unconstrained, bounds=(lower, upper), method="bvls").x
        p = expit(design @ beta + effect[sponsor])
        gradient = np.bincount(sponsor, weights=y - p, minlength=n_sponsors) - effect / SPONSOR_SD**2
        curvature = np.bincount(sponsor, weights=p * (1.0 - p), minlength=n_sponsors) + 1.0 / SPONSOR_SD**2
        effect = effect + gradient / curvature
    return beta, effect


def predict(history, current):
    known = ~np.isnan(history["loss"])
    n_sponsors = int(max(history["sponsor"].max(initial=0), current["sponsor"].max(initial=0))) + 1
    beta, effect = _estimate(_signals(history)[known], history["loss"][known], history["sponsor"][known], n_sponsors)
    x = _signals(current)
    return expit(beta[0] + x @ beta[1:] + effect[current["sponsor"]])
