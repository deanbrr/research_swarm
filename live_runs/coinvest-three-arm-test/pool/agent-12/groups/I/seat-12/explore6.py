"""Screen for structure beyond the core model: OLS on log multiple and logit on loss, core + sectors as base."""
import itertools

import numpy as np
from scipy.stats import chi2, f as fdist

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
known = ~np.isnan(d["loss"])
y = d["loss"][known]
N = known.sum()
lm = np.log(d["multiple"][known])


def nz(v, fill=0.0):
    v = np.asarray(v, float).copy()
    v[np.isnan(v)] = fill
    return v


f = {}
rd = d["response_days"].astype(float)
f["lrd"] = nz(np.log2(rd / 6.0))
f["rd_miss"] = np.isnan(rd).astype(float)
f["lsb"] = np.log2(d["syndicate_breadth"] / 2.0)
q = d["sponsor_prior_quartile"].astype(float)
f["spq"] = nz((q - 1) / 3.0, 0.5)
f["first"] = np.isnan(q).astype(float)
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
f["lev_cyc"] = (d["leverage"] - 5.0) * cyc
f["lev_non"] = (d["leverage"] - 5.0) * (1 - cyc)
f["prem"] = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25)
f["lgp"] = np.log2(d["gp_commitment"] / 2.07)
names = list(f)
sec = np.column_stack([(d["sector"] == s).astype(float) for s in range(1, 8)])
X = np.column_stack([np.ones(N)] + [f[k][known] for k in names] + [sec[known]])


def ols_add(Z):
    X1 = np.column_stack([X, Z])
    b, *_ = np.linalg.lstsq(X1, lm, rcond=None)
    r1 = lm - X1 @ b
    b0, *_ = np.linalg.lstsq(X, lm, rcond=None)
    r0 = lm - X @ b0
    k = X1.shape[1] - X.shape[1]
    F = ((r0 ** 2).sum() - (r1 ** 2).sum()) / k / ((r1 ** 2).sum() / (N - X1.shape[1]))
    return F, fdist.sf(F, k, N - X1.shape[1]), b[-k:]


def fit_logit(A, yy, l2=1e-4):
    b = np.zeros(A.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(A @ b)))
        g = A.T @ (p - yy) + l2 * b
        H = (A * (p * (1 - p))[:, None]).T @ A + l2 * np.eye(A.shape[1])
        st = np.linalg.solve(H, g)
        b -= st
        if np.abs(st).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-(A @ b)))
    return b, np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p))


_, ll0 = fit_logit(X, y)


def logit_add(Z):
    X1 = np.column_stack([X, Z])
    b, ll1 = fit_logit(X1, y)
    k = X1.shape[1] - X.shape[1]
    return 2 * (ll1 - ll0), chi2.sf(2 * (ll1 - ll0), k), b[-k:]


rows = []
# (i) raw fields in quintile dummies / categories
raw = ["gp_commitment", "fee_terms", "response_days", "days_to_decide", "syndicate_breadth", "auction_rounds", "advisor_tier",
       "data_room_size", "deck_pages", "site_visits", "board_seats", "deal_to_fund_ratio", "leverage", "entry_multiple",
       "sector_median_multiple", "management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure",
       "company_age", "employees", "region", "quarter", "year", "sponsor_prior_quartile"]
for k in raw:
    v = d[k].astype(float)[known]
    miss = np.isnan(v)
    u = np.unique(v[~miss])
    if len(u) <= 6:
        Z = np.column_stack([(v == uu).astype(float) for uu in u[1:]])
    else:
        qs = np.quantile(v[~miss], [0.2, 0.4, 0.6, 0.8])
        bcat = np.digitize(v, qs)
        Z = np.column_stack([((bcat == c) & ~miss).astype(float) for c in range(1, 5)])
    if miss.any() and k not in ("response_days", "sponsor_prior_quartile"):
        Z = np.column_stack([Z, miss.astype(float)])
    F, pF, _ = ols_add(Z)
    L, pL, _ = logit_add(Z)
    rows.append(("bins:" + k, Z.shape[1], F, pF, L, pL))

# (ii) pairwise interactions among core features (centered)
C = {k: f[k][known] - f[k][known].mean() for k in names}
for a, b_ in itertools.combinations(names, 2):
    if {a, b_} == {"lev_cyc", "lev_non"} or {a, b_} == {"lrd", "rd_miss"} or {a, b_} == {"spq", "first"}:
        continue
    Z = (C[a] * C[b_])[:, None]
    F, pF, bo = ols_add(Z)
    L, pL, bl = logit_add(Z)
    rows.append(("int:%s*%s" % (a, b_), 1, F, pF, L, pL))
# (iii) quadratic terms
for a in ["lrd", "lsb", "prem", "lgp", "spq"]:
    Z = (C[a] ** 2)[:, None]
    F, pF, _ = ols_add(Z)
    L, pL, _ = logit_add(Z)
    rows.append(("sq:" + a, 1, F, pF, L, pL))
lev = d["leverage"][known] - 5.0
for nm, Z in [("lev_sq", lev ** 2), ("lev_hinge6", np.maximum(lev - 1, 0)), ("prem_pos", np.maximum(f["prem"][known], 0)),
              ("lsb_ge7", (d["syndicate_breadth"][known] >= 7).astype(float)), ("gp_lt1", (d["gp_commitment"][known] < 1).astype(float)),
              ("rd_ge10", (nz(rd[known]) >= 10).astype(float)), ("lev*prem_raw", lev * f["prem"][known]),
              ("froth", np.log(d["sector_median_multiple"][known]) - np.array([np.log(d["sector_median_multiple"][d["sector"] == s]).mean() for s in d["sector"][known]]))]:
    F, pF, _ = ols_add(np.asarray(Z, float)[:, None])
    L, pL, _ = logit_add(np.asarray(Z, float)[:, None])
    rows.append((nm, 1, F, pF, L, pL))
# (iv) sector-specific slopes for main features
for a in ["lsb", "prem", "lgp", "lrd", "spq"]:
    Z = np.column_stack([C[a] * (d["sector"][known] == s) for s in range(1, 8)])
    F, pF, _ = ols_add(Z)
    L, pL, _ = logit_add(Z)
    rows.append(("sector-slopes:" + a, 7, F, pF, L, pL))
Z = np.column_stack([lev * (d["sector"][known] == s) for s in [0, 2, 3, 5, 7, 1, 4]])  # full sector-specific leverage
F, pF, _ = ols_add(Z[:, :4]); L, pL, _ = logit_add(Z[:, :4])
rows.append(("lev slopes within non-cyc", 4, F, pF, L, pL))
F, pF, _ = ols_add(Z[:, 5:]); L, pL, _ = logit_add(Z[:, 5:])
rows.append(("lev slopes within cyc", 2, F, pF, L, pL))

rows.sort(key=lambda r: min(r[3], r[5]))
print("%-34s %3s %8s %8s %8s %8s" % ("term", "df", "F(ols)", "p", "LR(logit)", "p"))
for r in rows:
    print("%-34s %3d %8.2f %8.4f %8.2f %8.4f" % r)
print("tests:", len(rows))
