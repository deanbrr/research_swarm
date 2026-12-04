"""Check each note and each un-noted cue against the 570 resolved public deals.
For every feature: OLS coefficient on log multiple (liability) and logistic coefficient on loss,
one at a time and jointly. Prints the notes' prior next to the estimate."""
import numpy as np
from scipy import stats, optimize

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
known = ~np.isnan(d["loss"])


def nz(x, fill=0.0):
    return np.where(np.isnan(x), fill, x)


def feats(d):
    f = {}
    rd = d["response_days"]
    f["rd_log2"] = nz(np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
    f["rd_miss"] = np.isnan(rd).astype(float)
    f["syn_log2"] = np.log2(d["syndicate_breadth"] / 2.0)
    q = d["sponsor_prior_quartile"]
    f["q_c"] = nz(q - 2.5)
    f["q_miss"] = np.isnan(q).astype(float)
    f["lev"] = d["leverage"] - 5.0
    f["prem"] = np.log(d["entry_multiple"] / d["sector_median_multiple"])
    r = d["management_rollover"]
    f["roll"] = nz((r - 34.0) / 10.0)
    f["roll_miss"] = np.isnan(r).astype(float)
    f["dtd_halv"] = -np.log2(d["days_to_decide"] / 15.0)
    f["dfr_band"] = (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05
    f["gp_log2"] = np.log2(d["gp_commitment"] / 2.0)
    # un-noted
    f["fee"] = d["fee_terms"] - 1.0
    f["auct"] = d["auction_rounds"] - 2.0
    f["adv"] = d["advisor_tier"] - 2.0
    f["ldroom"] = np.log(d["data_room_size"] / 631.0)
    f["deck"] = (d["deck_pages"] - 63.0) / 20.0
    f["visits"] = d["site_visits"] - 1.0
    f["board"] = d["board_seats"] - 1.0
    g = d["revenue_growth"]
    f["growth"] = nz((g - 7.5) / 10.0)
    f["growth_miss"] = np.isnan(g).astype(float)
    m = d["ebitda_margin"]
    f["margin"] = nz((m - 21.75) / 10.0)
    f["margin_miss"] = np.isnan(m).astype(float)
    c = d["customer_concentration"]
    f["conc"] = nz((c - 14.0) / 10.0)
    f["conc_miss"] = np.isnan(c).astype(float)
    t = d["ceo_tenure"]
    f["tenure"] = nz(np.log(np.where(np.isnan(t), 6.1, t) / 6.1))
    f["tenure_miss"] = np.isnan(t).astype(float)
    f["lage"] = np.log(d["company_age"] / 22.0)
    f["lemp"] = np.log(d["employees"] / 871.0)
    f["lentry"] = np.log(d["entry_multiple"] / 11.0)
    f["lsecmed"] = np.log(d["sector_median_multiple"] / 11.1)
    f["dfr_low"] = (np.minimum(d["deal_to_fund_ratio"], 0.10) - 0.059) / 0.05
    f["dfr_high"] = (np.maximum(d["deal_to_fund_ratio"], 0.20) - 0.20) / 0.05
    for s in range(1, 8):
        f[f"sec{s}"] = (d["sector"] == s).astype(float)
    for s in range(1, 3):
        f[f"reg{s}"] = (d["region"] == s).astype(float)
    for s in range(2, 5):
        f[f"qtr{s}"] = (d["quarter"] == s).astype(float)
    return f


PRIOR = {  # logit scale, per unit of the feature as coded above
    "rd_log2": np.log(1.5), "rd_miss": np.log(0.65), "syn_log2": np.log(2.5), "q_c": np.log(2.2) / 3,
    "q_miss": np.log(0.7), "lev": np.log(1.5), "prem": np.log(1.4) / np.log(1.25), "roll": np.log(0.8),
    "dtd_halv": np.log(1.4), "dfr_band": np.log(1.6), "gp_log2": np.log(0.45),
}


def logit_fit(X, y, ridge=1e-6):
    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * ridge * b @ b

    def grad(b):
        p = 1 / (1 + np.exp(-(X @ b)))
        return X.T @ (p - y) + ridge * b

    r = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    b = r.x
    p = 1 / (1 + np.exp(-(X @ b)))
    H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


if __name__ == "__main__":
    f = feats(d)
    names = list(f)
    y = d["loss"][known]
    lm = np.log(d["multiple"][known])
    s_lm = lm.std(ddof=1)
    print(f"resolved n={known.sum()}  sd(log multiple)={s_lm:.4f}")
    print("\nONE AT A TIME (with intercept).  logit b (se) z | liability b (se) t | note prior (logit) | implied liability prior = -prior/1.81*sd")
    for k in names:
        x = f[k][known]
        if x.std() == 0:
            continue
        X = np.column_stack([np.ones(len(x)), x])
        b, se = logit_fit(X, y)
        bo = np.linalg.lstsq(X, lm, rcond=None)[0]
        res = lm - X @ bo
        cov = np.linalg.inv(X.T @ X) * res.var(ddof=2)
        so = np.sqrt(np.diag(cov))
        pr = PRIOR.get(k, None)
        prs = f"{pr:+.3f} -> {-pr / 1.81 * s_lm:+.3f}" if pr is not None else ""
        print(f"{k:12s} logit {b[1]:+.3f} ({se[1]:.3f}) z={b[1] / se[1]:+.2f} | liab {bo[1]:+.3f} ({so[1]:.3f}) t={bo[1] / so[1]:+.2f} | sd(x)={x.std():.3f} | {prs}")

    print("\nJOINT (all features + intercept)")
    X = np.column_stack([np.ones(known.sum())] + [f[k][known] for k in names])
    b, se = logit_fit(X, y, ridge=1e-3)
    bo = np.linalg.lstsq(X, lm, rcond=None)[0]
    res = lm - X @ bo
    dof = X.shape[0] - X.shape[1]
    cov = np.linalg.pinv(X.T @ X) * (res @ res / dof)
    so = np.sqrt(np.diag(cov))
    print(f"OLS residual sd {np.sqrt(res @ res / dof):.4f}  R2 {1 - res.var() / lm.var():.4f}  resid skew {stats.skew(res):.3f} exkurt {stats.kurtosis(res):.3f}")
    for i, k in enumerate(["const"] + names):
        pr = PRIOR.get(k, None)
        prs = f"{pr:+.3f} -> {-pr / 1.81 * s_lm:+.3f}" if pr is not None else ""
        print(f"{k:12s} logit {b[i]:+.3f} ({se[i]:.3f}) z={b[i] / se[i]:+.2f} | liab {bo[i]:+.3f} ({so[i]:.3f}) t={bo[i] / so[i]:+.2f} | {prs}")
    # ratio check (b): loss coef ~ -0.35 * liability coef in SD units -> logit coef approx -1.81*liab/sd
    print("\nratio check: logit coef vs -1.81*liab/sd_resid for |t|>2 features")
    sr = np.sqrt(res @ res / dof)
    for i, k in enumerate(["const"] + names):
        if abs(bo[i] / so[i]) > 2 and k != "const":
            print(f"{k:12s} logit {b[i]:+.3f}   -1.81*liab/sd {-1.81 * bo[i] / sr:+.3f}")
