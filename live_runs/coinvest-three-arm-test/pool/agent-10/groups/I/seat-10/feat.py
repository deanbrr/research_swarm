"""Shared helpers for offline analysis of the public table (not a candidate)."""
import numpy as np

P = "<problem>/data/public/train.npz"
MISS_ITEMS = ["management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure"]


def load():
    return {k: np.asarray(v) for k, v in np.load(P).items()}


def nz(x, fill=0.0):
    x = np.asarray(x, dtype=float).copy()
    x[np.isnan(x)] = fill
    return x


def features(d):
    """Dictionary name -> column, fixed fills, no data-dependent centring except constants."""
    f = {}
    rd = d["response_days"].astype(float)
    f["f_noreq"] = np.isnan(rd).astype(float)
    f["x_resp"] = nz(np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
    q = d["sponsor_prior_quartile"].astype(float)
    f["f_first"] = np.isnan(q).astype(float)
    f["x_quart"] = nz(q - 2.5)
    f["x_synd"] = np.log2(d["syndicate_breadth"].astype(float) / 2.0)
    f["x_lev"] = d["leverage"].astype(float) - 5.0
    f["x_prem"] = np.log(d["entry_multiple"].astype(float) / d["sector_median_multiple"].astype(float)) / np.log(1.25)
    r = d["management_rollover"].astype(float)
    f["f_roll"] = np.isnan(r).astype(float)
    f["x_roll"] = nz((r - 35.0) / 10.0)
    f["x_dtd"] = np.log2(d["days_to_decide"].astype(float) / 15.0)
    f["x_d2f"] = np.clip((d["deal_to_fund_ratio"].astype(float) - 0.10) / 0.05, 0.0, 2.0)
    f["x_gp"] = np.log2(d["gp_commitment"].astype(float) / 2.0)
    g = d["revenue_growth"].astype(float)
    f["f_growth"] = np.isnan(g).astype(float)
    f["x_growth"] = nz((g - 7.5) / 10.0)
    m = d["ebitda_margin"].astype(float)
    f["f_margin"] = np.isnan(m).astype(float)
    f["x_margin"] = nz((m - 21.5) / 10.0)
    c = d["customer_concentration"].astype(float)
    f["f_conc"] = np.isnan(c).astype(float)
    f["x_conc"] = nz((c - 14.0) / 10.0)
    t = d["ceo_tenure"].astype(float)
    f["f_tenure"] = np.isnan(t).astype(float)
    f["x_tenure"] = nz((np.log(np.where(np.isnan(t), 6.0, t) + 1.0) - np.log(7.0)))
    f["U"] = f["f_roll"] + f["f_growth"] + f["f_margin"] + f["f_conc"] + f["f_tenure"]
    f["x_fee"] = d["fee_terms"].astype(float) - 1.0
    f["x_auct"] = d["auction_rounds"].astype(float) - 2.0
    f["x_adv"] = d["advisor_tier"].astype(float) - 2.0
    f["x_room"] = np.log2(d["data_room_size"].astype(float) / 630.0)
    f["x_deck"] = (d["deck_pages"].astype(float) - 63.0) / 20.0
    f["x_site"] = d["site_visits"].astype(float) - 1.0
    f["x_board"] = d["board_seats"].astype(float) - 0.6
    f["x_age"] = np.log2(d["company_age"].astype(float) / 22.0)
    f["x_emp"] = np.log2(d["employees"].astype(float) / 870.0)
    f["x_emult"] = np.log(d["entry_multiple"].astype(float) / 11.0) / np.log(1.25)
    f["x_smed"] = d["sector_median_multiple"].astype(float) - 11.1
    f["x_d2f_lin"] = (d["deal_to_fund_ratio"].astype(float) - 0.06) / 0.05
    for s in range(8):
        f[f"sec{s}"] = (d["sector"] == s).astype(float)
    for r_ in range(3):
        f[f"reg{r_}"] = (d["region"] == r_).astype(float)
    return f


def logit_fit(X, y, prior_mean=None, prior_prec=None, iters=60):
    """MAP logistic regression by Newton steps. prior_prec: per-coefficient precision (0 = flat)."""
    n, p = X.shape
    mu = np.zeros(p) if prior_mean is None else np.asarray(prior_mean, float)
    lam = np.zeros(p) if prior_prec is None else np.asarray(prior_prec, float)
    b = mu.copy()
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30)
        pr = 1.0 / (1.0 + np.exp(-eta))
        g = X.T @ (y - pr) - lam * (b - mu)
        W = pr * (1 - pr)
        H = (X * W[:, None]).T @ X + np.diag(lam) + 1e-9 * np.eye(p)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-9:
            break
    eta = np.clip(X @ b, -30, 30)
    pr = 1.0 / (1.0 + np.exp(-eta))
    W = pr * (1 - pr)
    H = (X * W[:, None]).T @ X + np.diag(lam) + 1e-9 * np.eye(p)
    cov = np.linalg.inv(H)
    ll = float(np.sum(y * np.log(pr + 1e-300) + (1 - y) * np.log(1 - pr + 1e-300)))
    return b, np.sqrt(np.diag(cov)), ll


def year_dummies(year, years):
    return np.stack([(year == y).astype(float) for y in years], axis=1)
