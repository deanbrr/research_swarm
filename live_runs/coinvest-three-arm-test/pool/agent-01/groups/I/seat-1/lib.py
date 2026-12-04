"""Offline helpers for seat I.1 (not a candidate). Pure numpy."""
import numpy as np

PUB = "<problem>/data/public/train.npz"


def load():
    return {k: np.asarray(v) for k, v in np.load(PUB).items()}


# Claim cues on the notes' scales. name -> (note, ln OR centre, note sample n)
CLAIMS = {
    "resp":  ("N01", np.log(1.5), 2300),
    "noreq": ("N09", np.log(0.65), 2300),
    "synd":  ("N02", np.log(2.5), 64),
    "quart": ("N03", np.log(2.2) / 3.0, 3100),
    "first": ("N04", np.log(0.7), 410),
    "lev":   ("N05", np.log(1.5), 880),
    "price": ("N07", np.log(1.4), 2700),
    "roll":  ("N08", np.log(0.8), 520),
    "days":  ("N10", np.log(1.4), 1150),
    "dfr":   ("N11", np.log(1.6), 2900),
    "gp":    ("N12", np.log(0.45), 48),
}
CLAIM_NAMES = list(CLAIMS.keys())


def claim_cues(d):
    """Return dict name -> column, each on the scale of its note."""
    f = {}
    rd = d["response_days"].astype(float)
    mis = np.isnan(rd)
    f["resp"] = np.where(mis, 0.0, np.log2(np.where(mis, 6.0, np.maximum(rd, 0.5)) / 6.0))
    f["noreq"] = mis.astype(float)
    f["synd"] = np.log2(np.maximum(d["syndicate_breadth"].astype(float), 1.0) / 2.0)
    q = d["sponsor_prior_quartile"].astype(float)
    qm = np.isnan(q)
    f["quart"] = np.where(qm, 0.0, np.where(qm, 2.5, q) - 2.5)
    f["first"] = qm.astype(float)
    f["lev"] = d["leverage"].astype(float) - 5.0
    f["price"] = np.log(d["entry_multiple"].astype(float) / d["sector_median_multiple"].astype(float)) / np.log(1.25)
    r = d["management_rollover"].astype(float)
    rm = np.isnan(r)
    f["roll"] = np.where(rm, 0.0, (np.where(rm, 35.0, r) - 35.0) / 10.0)
    f["days"] = -np.log2(np.maximum(d["days_to_decide"].astype(float), 1.0) / 15.0)
    f["dfr"] = (np.clip(d["deal_to_fund_ratio"].astype(float), 0.10, 0.20) - 0.10) / 0.05
    f["gp"] = np.log2(np.maximum(d["gp_commitment"].astype(float), 0.05) / 2.0)
    return f


def other_cues(d):
    """Cues with no note. Roughly unit-scaled."""
    f = {}
    for s in range(8):
        f[f"sec{s}"] = (d["sector"] == s).astype(float)
    for s in (1, 2):
        f[f"reg{s}"] = (d["region"] == s).astype(float)
    for s in (1, 2):
        f[f"fee{s}"] = (d["fee_terms"] == s).astype(float)
    f["auct"] = d["auction_rounds"].astype(float) - 2.0
    f["adv"] = d["advisor_tier"].astype(float) - 2.0
    f["droom"] = np.log2(d["data_room_size"].astype(float) / 630.0)
    f["deck"] = (d["deck_pages"].astype(float) - 63.0) / 20.0
    f["visits"] = np.minimum(d["site_visits"].astype(float), 4.0) - 1.0
    f["board"] = d["board_seats"].astype(float) - 1.0
    for nm, c, sc in (("revenue_growth", 7.5, 10.0), ("ebitda_margin", 21.75, 7.0),
                      ("customer_concentration", 14.0, 10.0), ("ceo_tenure", 6.1, 5.0)):
        v = d[nm].astype(float)
        m = np.isnan(v)
        f[nm[:6]] = np.where(m, 0.0, (np.where(m, c, v) - c) / sc)
        f[nm[:6] + "_mis"] = m.astype(float)
    f["roll_mis"] = np.isnan(d["management_rollover"].astype(float)).astype(float)
    f["age"] = np.log2(d["company_age"].astype(float) / 22.0)
    f["emp"] = np.log2(d["employees"].astype(float) / 870.0)
    f["lnmed"] = np.log(d["sector_median_multiple"].astype(float) / 11.0) / np.log(1.25)
    f["lnem"] = np.log(d["entry_multiple"].astype(float) / 11.0) / np.log(1.25)
    f["dfr_lin"] = (d["deal_to_fund_ratio"].astype(float) - 0.06) / 0.05
    return f


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logit(X, y, centre=None, prec=None, w=None, iters=60, b0=None):
    """Penalised logistic regression, posterior mode under independent normal priors.
    X includes the intercept column if wanted (give it prec 0)."""
    n, p = X.shape
    centre = np.zeros(p) if centre is None else np.asarray(centre, float)
    prec = np.zeros(p) if prec is None else np.asarray(prec, float)
    w = np.ones(n) if w is None else np.asarray(w, float)
    b = centre.copy() if b0 is None else np.asarray(b0, float).copy()
    for _ in range(iters):
        mu = sigmoid(X @ b)
        g = X.T @ (w * (y - mu)) - prec * (b - centre)
        W = w * mu * (1 - mu)
        H = (X * W[:, None]).T @ X + np.diag(prec) + 1e-9 * np.eye(p)
        step = np.linalg.solve(H, g)
        # damp large steps
        ms = np.max(np.abs(step))
        if ms > 5:
            step *= 5 / ms
        b = b + step
        if ms < 1e-9:
            break
    return b, H


def cluster_cov(X, y, b, H, groups, w=None):
    """Sandwich covariance clustered by groups (for an unpenalised or penalised fit)."""
    w = np.ones(len(y)) if w is None else w
    mu = sigmoid(X @ b)
    Hi = np.linalg.inv(H)
    S = X * (w * (y - mu))[:, None]
    B = np.zeros((X.shape[1], X.shape[1]))
    ug = np.unique(groups)
    for g in ug:
        s = S[groups == g].sum(0)
        B += np.outer(s, s)
    G = len(ug)
    adj = G / max(G - 1, 1)
    return Hi @ B @ Hi * adj, Hi


def brier(p, y):
    return float(np.mean((p - y) ** 2))
