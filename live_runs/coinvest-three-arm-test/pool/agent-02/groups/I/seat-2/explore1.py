"""Data facts on the public table, years 0-14 (known outcomes). No candidate scores here."""
import sys
import numpy as np

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
n = len(d["deal_id"])
known = ~np.isnan(d["loss"])
print("deals", n, "known", int(known.sum()), "loss rate known", round(float(d["loss"][known].mean()), 4))
print()
print("== dtypes / missing share / basic stats ==")
for k, v in d.items():
    v = np.asarray(v)
    miss = float(np.isnan(v.astype(float)).mean())
    vv = v.astype(float)
    vv = vv[~np.isnan(vv)]
    print(f"{k:26s} {str(v.dtype):8s} miss={miss:5.3f} min={vv.min():9.3f} p25={np.percentile(vv,25):9.3f} med={np.median(vv):9.3f} p75={np.percentile(vv,75):9.3f} max={vv.max():9.3f} nuniq={len(np.unique(vv))}")

print()
print("== by decision year: deals, known, loss rate, mean multiple, mean leverage, mean entry mult, mean sector median ==")
for y in range(20):
    m = d["year"] == y
    mk = m & known
    lr = d["loss"][mk].mean() if mk.any() else float("nan")
    mm = d["multiple"][mk].mean() if mk.any() else float("nan")
    print(f"year {y:2d} n={int(m.sum()):3d} known={int(mk.sum()):3d} loss={lr:6.3f} multiple={mm:6.3f} lev={d['leverage'][m].mean():5.2f} em={d['entry_multiple'][m].mean():6.2f} smm={d['sector_median_multiple'][m].mean():6.2f} dtf={d['deal_to_fund_ratio'][m].mean():5.3f} nsponsors={len(np.unique(d['sponsor'][m]))}")

print()
print("== sponsors ==")
sp = d["sponsor"]
u, c = np.unique(sp, return_counts=True)
print("n sponsors", len(u), "deals per sponsor: min", c.min(), "median", np.median(c), "max", c.max())
uk, ck = np.unique(sp[known], return_counts=True)
print("sponsors with known outcomes", len(uk), "median known deals", np.median(ck))
# first/last year per sponsor
fy = np.array([d["year"][sp == s].min() for s in u])
ly = np.array([d["year"][sp == s].max() for s in u])
print("sponsor first-year distribution:", dict(zip(*np.unique(fy, return_counts=True))))
print("sponsor last-year distribution:", dict(zip(*np.unique(ly, return_counts=True))))
# does prior quartile change within sponsor?
chg = 0
for s in u:
    q = d["sponsor_prior_quartile"][sp == s]
    qq = np.unique(q[~np.isnan(q)])
    if len(qq) > 1 or (np.isnan(q).any() and len(qq) > 0):
        chg += 1
print("sponsors whose prior quartile varies over time:", chg, "of", len(u))

print()
print("== categorical fields: loss rate by level (known rows) ==")
def bylevel(name, vals=None):
    x = d[name].astype(float)
    levels = np.unique(x[~np.isnan(x)]) if vals is None else vals
    out = []
    for lv in levels:
        m = known & (x == lv)
        if m.sum():
            out.append(f"{lv:g}: n={int(m.sum())} loss={d['loss'][m].mean():.3f}")
    m = known & np.isnan(x)
    if m.sum():
        out.append(f"NaN: n={int(m.sum())} loss={d['loss'][m].mean():.3f}")
    print(f"{name:24s} | " + " | ".join(out))

for name in ["sector", "region", "sponsor_prior_quartile", "fee_terms", "auction_rounds", "advisor_tier", "board_seats", "site_visits", "quarter", "syndicate_breadth"]:
    bylevel(name)

print()
print("== continuous fields: loss rate by quintile (known rows, non-missing) and for missing ==")
def byq(name, x=None, q=5):
    x = d[name].astype(float) if x is None else x
    m0 = known & ~np.isnan(x)
    edges = np.quantile(x[m0], np.linspace(0, 1, q + 1))
    out = []
    for i in range(q):
        lo, hi = edges[i], edges[i + 1]
        m = m0 & (x >= lo) & ((x < hi) if i < q - 1 else (x <= hi))
        out.append(f"[{lo:.3g},{hi:.3g}] n={int(m.sum())} {d['loss'][m].mean():.3f}")
    mm = known & np.isnan(x)
    if mm.sum():
        out.append(f"NaN n={int(mm.sum())} {d['loss'][mm].mean():.3f}")
    print(f"{name:24s} | " + " | ".join(out))

for name in ["gp_commitment", "response_days", "days_to_decide", "syndicate_breadth", "data_room_size", "deck_pages", "deal_to_fund_ratio", "leverage", "entry_multiple", "sector_median_multiple", "management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "company_age", "employees"]:
    byq(name)
byq("rel_price=em/smm", d["entry_multiple"] / d["sector_median_multiple"])
byq("debt_to_value=lev/em", d["leverage"] / d["entry_multiple"])
print()
print("== add_ons (post-decision) by level ==")
bylevel("add_ons")
