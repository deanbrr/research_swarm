"""Scan of the unlisted signals with the ordinal likelihood (more power than the binary one):
one extra standardised feature at a time on top of the ten note features (note priors, sd x1)."""
import numpy as np

from explore6 import d, known, XS, y, mult, yr, N, NAMES, M_TRUST, S_TRUST
from ordfit import fit_ordinal

X10 = XS[:, :10]
M10, S10 = M_TRUST[:10], S_TRUST[:10]
iq = NAMES.index("quart_lin")
C7 = (0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0)
W = [1.0 if c > 1.0 else 0.0 for c in C7]

base = fit_ordinal(X10, mult, C7, W, [iq], M10, S10, return_all=True)
f0 = base[3].fun


def z(v):
    v = v.astype(float)[known]
    m = np.isnan(v)
    mu, sd = np.nanmean(v), np.nanstd(v)
    return np.where(m, 0.0, (v - mu) / sd), m.astype(float)


extra = {}
for k in ["data_room_size", "employees", "company_age", "days_to_decide", "ceo_tenure", "customer_concentration", "deal_to_fund_ratio"]:
    extra["log_" + k] = np.log(d[k].astype(float))
for k in ["deck_pages", "site_visits", "board_seats", "auction_rounds", "advisor_tier", "fee_terms", "region", "revenue_growth",
          "ebitda_margin", "entry_multiple", "sector_median_multiple", "management_rollover", "quarter", "year", "leverage"]:
    extra[k] = d[k].astype(float)
extra["resp_log2_sq"] = np.where(np.isnan(d["response_days"]), 0.0, np.log2(np.where(np.isnan(d["response_days"]), 6.0, d["response_days"]) / 6.0)) ** 2
extra["cyclical_sector"] = np.isin(d["sector"], [1, 4, 6]).astype(float)
for s in range(8):
    extra[f"sector_{s}"] = (d["sector"] == s).astype(float)
extra["fee_terms_is1"] = (d["fee_terms"] == 1).astype(float)
print("one extra feature at a time: slope per sd on all cuts (flat prior), drop in penalised deviance (chi2 1 df if null)")
rows = []
for k, v in extra.items():
    zz, mm = z(v)
    cols = [zz] + ([mm] if mm.sum() >= 15 else [])
    X = np.column_stack([X10] + cols)
    alt = fit_ordinal(X, mult, C7, W, [iq], np.r_[M10, np.zeros(len(cols))], np.r_[S10, np.full(len(cols), 10.0)], return_all=True)
    lr = 2 * (f0 - alt[3].fun)
    rows.append((lr, k, alt[1][10:]))
for lr, k, b in sorted(rows, reverse=True):
    print(f"{k:28s} dev drop={lr:6.2f}  slope={b[0]:+.3f}" + (f"  missing flag={b[1]:+.3f}" if len(b) > 1 else ""))
