"""Coefficient tables: each note checked against the public table (univariate and joint logistic fits)."""
import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
loss = d["loss"]
known = ~np.isnan(loss)


def logit_fit(X, y, ridge=None, iters=60):
    """Newton logistic fit. ridge: per-coefficient precision (array) or None. Returns beta, se."""
    n, p = X.shape
    b = np.zeros(p)
    lam = np.zeros(p) if ridge is None else np.asarray(ridge, float)
    for _ in range(iters):
        eta = X @ b
        pr = 1 / (1 + np.exp(-eta))
        g = X.T @ (y - pr) - lam * b
        W = pr * (1 - pr)
        H = (X * W[:, None]).T @ X + np.diag(lam)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    eta = X @ b
    pr = 1 / (1 + np.exp(-eta))
    W = pr * (1 - pr)
    H = (X * W[:, None]).T @ X + np.diag(lam)
    cov = np.linalg.inv(H)
    return b, np.sqrt(np.diag(cov)), -(y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum()


def feats(d):
    f = {}
    rd = d["response_days"]
    f["resp_log2"] = np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
    f["no_request"] = np.isnan(rd).astype(float)
    f["synd_log2"] = np.log2(d["syndicate_breadth"] / 2.0)
    q = d["sponsor_prior_quartile"]
    f["quart_01"] = np.where(np.isnan(q), 0.0, (np.where(np.isnan(q), 1.0, q) - 1.0) / 3.0)
    f["first_time"] = np.isnan(q).astype(float)
    f["lev"] = d["leverage"] - 5.0
    f["prem"] = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25)
    mr = d["management_rollover"]
    f["roll10"] = np.where(np.isnan(mr), 0.0, (np.where(np.isnan(mr), 35.0, mr) - 35.0) / 10.0)
    f["roll_miss"] = np.isnan(mr).astype(float)
    f["dtd_halv"] = -np.log2(d["days_to_decide"] / 15.0)
    f["dtf_hinge"] = np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0.0, 2.0)
    f["gp_log2"] = np.log2(d["gp_commitment"] / 2.0)
    # no-note features
    f["dtf_log"] = np.log(d["deal_to_fund_ratio"] / 0.06)
    f["secmed"] = (d["sector_median_multiple"] - 11.0) / 1.5
    f["entry_lvl"] = (d["entry_multiple"] - 11.0) / 3.0
    f["fee"] = d["fee_terms"] - 1.0
    f["auction"] = d["auction_rounds"] - 2.0
    f["advisor"] = d["advisor_tier"] - 2.0
    f["dataroom_log"] = np.log(d["data_room_size"] / 630.0)
    f["deck"] = (d["deck_pages"] - 63.0) / 20.0
    f["site"] = d["site_visits"] - 1.0
    f["board"] = d["board_seats"] - 1.0
    rg = d["revenue_growth"]
    f["growth"] = np.where(np.isnan(rg), 0.0, (np.where(np.isnan(rg), 7.5, rg) - 7.5) / 10.0)
    f["growth_miss"] = np.isnan(rg).astype(float)
    em = d["ebitda_margin"]
    f["margin"] = np.where(np.isnan(em), 0.0, (np.where(np.isnan(em), 21.75, em) - 21.75) / 8.0)
    f["margin_miss"] = np.isnan(em).astype(float)
    cc = d["customer_concentration"]
    f["conc_log"] = np.where(np.isnan(cc), 0.0, np.log(np.where(np.isnan(cc), 14.0, cc) / 14.0))
    f["conc_miss"] = np.isnan(cc).astype(float)
    ct = d["ceo_tenure"]
    f["tenure_log"] = np.where(np.isnan(ct), 0.0, np.log(np.where(np.isnan(ct), 6.1, ct) / 6.1))
    f["tenure_miss"] = np.isnan(ct).astype(float)
    f["age_log"] = np.log(d["company_age"] / 22.0)
    f["emp_log"] = np.log(d["employees"] / 870.0)
    for s in range(8):
        f[f"sector{s}"] = (d["sector"] == s).astype(float)
    for r in (1, 2):
        f[f"region{r}"] = (d["region"] == r).astype(float)
    f["cyc"] = np.isin(d["sector"], [1, 4, 6]).astype(float)
    f["lev_cyc"] = f["lev"] * f["cyc"]
    f["lev_noncyc"] = f["lev"] * (1 - f["cyc"])
    return f


F = feats(d)
y = loss[known]
NOTE = {"resp_log2": np.log(1.5), "no_request": np.log(0.65), "synd_log2": np.log(2.5), "quart_01": np.log(2.2),
        "first_time": np.log(0.7), "lev": np.log(1.5), "prem": np.log(1.4), "roll10": np.log(0.8),
        "dtd_halv": np.log(1.4), "dtf_hinge": np.log(1.6), "gp_log2": np.log(0.45)}

print("== univariate fits (intercept + one feature), known outcomes n=%d" % known.sum())
names_all = [k for k in F if not k.startswith("sector") and k not in ("cyc",)]
for nm in names_all:
    X = np.column_stack([np.ones(known.sum()), F[nm][known]])
    b, se, nll = logit_fit(X, y)
    note = NOTE.get(nm)
    print(f"{nm:14s} beta={b[1]:+.3f} se={se[1]:.3f} z={b[1]/se[1]:+.2f}" + (f"   note={note:+.3f}" if note is not None else ""))

note_feats = ["resp_log2", "no_request", "synd_log2", "quart_01", "first_time", "lev", "prem", "roll10", "roll_miss",
              "dtd_halv", "dtf_hinge", "gp_log2"]
print("\n== joint fit: the 11 note features (+roll_miss), no ridge")
X = np.column_stack([np.ones(known.sum())] + [F[k][known] for k in note_feats])
b, se, nll = logit_fit(X, y)
print(f"{'intercept':14s} beta={b[0]:+.3f} se={se[0]:.3f}")
for i, nm in enumerate(note_feats, 1):
    note = NOTE.get(nm)
    print(f"{nm:14s} beta={b[i]:+.3f} se={se[i]:.3f} z={b[i]/se[i]:+.2f}" + (f"   note={note:+.3f}  (beta-note)/se={(b[i]-note)/se[i]:+.2f}" if note is not None else ""))
print("nll", round(nll, 2))

other = ["secmed", "entry_lvl", "fee", "auction", "advisor", "dataroom_log", "deck", "site", "board", "growth",
         "growth_miss", "margin", "margin_miss", "conc_log", "conc_miss", "tenure_log", "tenure_miss", "age_log",
         "emp_log", "region1", "region2"] + [f"sector{s}" for s in range(1, 8)]
allf = note_feats + other
print("\n== joint fit: all features, light ridge 0.5 on non-intercept")
X = np.column_stack([np.ones(known.sum())] + [F[k][known] for k in allf])
lam = np.r_[0.0, np.full(len(allf), 0.5)]
b, se, nll = logit_fit(X, y, ridge=lam)
print(f"{'intercept':14s} beta={b[0]:+.3f} se={se[0]:.3f}")
for i, nm in enumerate(allf, 1):
    note = NOTE.get(nm)
    print(f"{nm:14s} beta={b[i]:+.3f} se={se[i]:.3f} z={b[i]/se[i]:+.2f}" + (f"   note={note:+.3f}" if note is not None else ""))
print("nll", round(nll, 2))

print("\n== leverage by sector group (joint with note features)")
nf2 = [k for k in note_feats if k != "lev"] + ["lev_cyc", "lev_noncyc", "cyc"]
X = np.column_stack([np.ones(known.sum())] + [F[k][known] for k in nf2])
b, se, nll = logit_fit(X, y)
for i, nm in enumerate(nf2, 1):
    if nm in ("lev_cyc", "lev_noncyc", "cyc"):
        print(f"{nm:14s} beta={b[i]:+.3f} se={se[i]:.3f} z={b[i]/se[i]:+.2f}")
print("nll", round(nll, 2))

print("\n== stability: note features joint fit, years 0-7 vs 8-14")
for lo, hi in ((0, 7), (8, 14)):
    r = known & (d["year"] >= lo) & (d["year"] <= hi)
    X = np.column_stack([np.ones(r.sum())] + [F[k][r] for k in note_feats])
    b, se, nll = logit_fit(X, loss[r], ridge=np.r_[0.0, np.full(len(note_feats), 0.2)])
    print(f"years {lo}-{hi} n={r.sum()}: " + "  ".join(f"{nm}={b[i]:+.2f}({se[i]:.2f})" for i, nm in enumerate(note_feats, 1)))

print("\n== correlations among note features (all 773 deals)")
M = np.column_stack([F[k] for k in note_feats])
C = np.corrcoef(M.T)
print(" " * 12 + " ".join(f"{k[:7]:>7s}" for k in note_feats))
for i, k in enumerate(note_feats):
    print(f"{k[:11]:11s} " + " ".join(f"{C[i, j]:+7.2f}" for j in range(len(note_feats))))

print("\n== deal_to_fund_ratio finer bins")
v = d["deal_to_fund_ratio"]
for lo, hi in ((0, .03), (.03, .05), (.05, .075), (.075, .10), (.10, .125), (.125, .15), (.15, .20), (.20, .41)):
    r = known & (v >= lo) & (v < hi)
    print(f"[{lo:.3f},{hi:.3f}) n={r.sum()} lr={loss[r].mean():.3f}")
print("\n== syndicate breadth bins")
v = d["syndicate_breadth"]
for lo, hi in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 11), (11, 30)):
    r = known & (v >= lo) & (v < hi)
    print(f"[{lo},{hi}) n={r.sum()} lr={loss[r].mean():.3f}")
print("\n== add_ons vs loss (post-decision field; not usable for current deals)")
v = d["add_ons"]
for a in range(0, 9):
    r = known & (v == a)
    if r.sum():
        print(f"add_ons={a} n={r.sum()} lr={loss[r].mean():.3f}")
