"""Scan for signal that the v1 design leaves in the residual (570 resolved public deals, in-sample).
Record: rank-based normal scores. Fixed part: the 12 noted cues + roll_miss + sector classes.
1. every raw field in quintile bins: F-test of residual means (non-linear leftovers)
2. derived sponsor/process cues (deal counts, missing-field count, changes of quartile, same-quarter deals)
3. pairwise products of the main cues
Only p-values below 0.01 are printed, with the count of tests, so chance hits can be judged."""
import numpy as np
from scipy import stats
from explore1 import feats, d, known

f = feats(d)
n = int(known.sum())
lm = np.log(d["multiple"][known])
ns = stats.norm.ppf((stats.rankdata(lm) - 0.5) / n)
sec = d["sector"][known]
seg = np.isin(sec, [1, 4, 6]).astype(float)
NOTED = ["rd_log2", "rd_miss", "syn_log2", "q_c", "q_miss", "prem", "roll", "dtd_halv", "dfr_band", "gp_log2", "roll_miss"]
cols = [f[k][known] for k in NOTED] + [f["lev"][known] * seg, f["lev"][known] * (1 - seg)]
Zsec = (sec[:, None] == np.arange(8)[None, :]).astype(float)
X = np.column_stack(cols + [Zsec])
b = np.linalg.lstsq(X, ns, rcond=None)[0]
res = ns - X @ b
p_fix = X.shape[1]
print(f"fixed part: {p_fix} columns, resid sd {np.sqrt(res @ res / (n - p_fix)):.4f}")


def add_test(x, label, out):
    x = np.asarray(x, float)
    if np.std(x) < 1e-9:
        return
    Xe = np.column_stack([X, x])
    be = np.linalg.lstsq(Xe, ns, rcond=None)[0]
    r = ns - Xe @ be
    s2 = r @ r / (n - Xe.shape[1])
    cov = np.linalg.pinv(Xe.T @ Xe) * s2
    t = be[-1] / np.sqrt(cov[-1, -1])
    out.append((2 * stats.t.sf(abs(t), n - Xe.shape[1]), label, be[-1], t))


print("\n1. raw fields in quintile bins (F-test of residual means across bins)")
raw = ["response_days", "syndicate_breadth", "sponsor_prior_quartile", "gp_commitment", "fee_terms", "days_to_decide",
       "auction_rounds", "advisor_tier", "data_room_size", "deck_pages", "site_visits", "board_seats", "deal_to_fund_ratio",
       "leverage", "entry_multiple", "sector_median_multiple", "management_rollover", "revenue_growth", "ebitda_margin",
       "customer_concentration", "ceo_tenure", "company_age", "employees", "region", "quarter", "year"]
tests = 0
for k in raw:
    x = d[k][known].astype(float)
    ok = ~np.isnan(x)
    u = np.unique(x[ok])
    if len(u) <= 6:
        groups = [res[ok & (x == v)] for v in u]
    else:
        qs = np.unique(np.quantile(x[ok], [0, .2, .4, .6, .8, 1.0]))
        idx = np.clip(np.searchsorted(qs, x, side="right") - 1, 0, len(qs) - 2)
        groups = [res[ok & (idx == g)] for g in range(len(qs) - 1)]
    groups = [g for g in groups if len(g) >= 5]
    F = stats.f_oneway(*groups)
    tests += 1
    flag = " <--" if F.pvalue < 0.01 else ""
    print(f"   {k:24s} p={F.pvalue:.4f} means " + " ".join(f"{g.mean():+.2f}({len(g)})" for g in groups) + flag)

print("\n2. derived cues (one at a time, added to the fixed part)")
out = []
sp_all = d["sponsor"]; per_all = d["period"]; yr_all = d["year"]
order_count = np.zeros(len(sp_all)); same_q = np.zeros(len(sp_all)); same_y = np.zeros(len(sp_all)); first_seen = np.zeros(len(sp_all))
qchg = np.zeros(len(sp_all)); prev_q = {}
seen = {}
for i in range(len(sp_all)):
    s = sp_all[i]
    order_count[i] = seen.get(s, 0)
    seen[s] = seen.get(s, 0) + 1
    same_q[i] = np.sum((sp_all == s) & (per_all == per_all[i]))
    same_y[i] = np.sum((sp_all == s) & (yr_all == yr_all[i]))
    first_seen[i] = per_all[i] - per_all[sp_all == s].min()
    q = d["sponsor_prior_quartile"][i]
    if s in prev_q and not np.isnan(q) and not np.isnan(prev_q[s]):
        qchg[i] = q - prev_q[s]
    if not np.isnan(q):
        prev_q[s] = q
deals_in_q = np.array([np.sum(per_all == p) for p in per_all], float)
nmiss = sum(np.isnan(d[k]).astype(float) for k in ["management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure"])
cand = {
    "log(1+sponsor's earlier deals)": np.log1p(order_count), "sponsor deals same quarter": same_q, "sponsor deals same year": same_y,
    "quarters since sponsor first seen": first_seen, "quartile change vs sponsor's previous": qchg, "deals offered this quarter": deals_in_q,
    "missing-field count (5 fields)": nmiss, "response_days raw": np.where(np.isnan(d["response_days"]), 6, d["response_days"]),
    "syndicate_breadth raw": d["syndicate_breadth"], "breadth>=6": (d["syndicate_breadth"] >= 6), "breadth==1": (d["syndicate_breadth"] == 1),
    "days_to_decide<=7": (d["days_to_decide"] <= 7), "leverage>=6.5": (d["leverage"] >= 6.5), "leverage^2": (d["leverage"] - 5) ** 2,
    "prem^2": f["prem"] ** 2, "prem>0 part": np.maximum(f["prem"], 0), "gp<1": (d["gp_commitment"] < 1.0),
    "entry level log": f["lentry"], "sector median log": f["lsecmed"], "growth": f["growth"], "growth<0": (np.nan_to_num(d["revenue_growth"], nan=7.5) < 0),
    "margin": f["margin"], "margin<10": (np.nan_to_num(d["ebitda_margin"], nan=21) < 10), "conc": f["conc"], "conc>=30": (np.nan_to_num(d["customer_concentration"], nan=14) >= 30),
    "conc_miss": f["conc_miss"], "tenure": f["tenure"], "tenure<2": (np.nan_to_num(d["ceo_tenure"], nan=6) < 2), "log age": f["lage"], "age<8": (d["company_age"] < 8),
    "log employees": f["lemp"], "fee": f["fee"], "fee==0": (d["fee_terms"] == 0), "fee==2": (d["fee_terms"] == 2), "auction rounds": f["auct"],
    "advisor tier": f["adv"], "log data room": f["ldroom"], "deck pages": f["deck"], "site visits": f["visits"], "visits==0": (d["site_visits"] == 0),
    "board seats": f["board"], "region1": (d["region"] == 1), "region2": (d["region"] == 2), "year trend": d["year"], "quarter4": (d["quarter"] == 4),
    "dfr raw": d["deal_to_fund_ratio"], "dfr>=0.15": (d["deal_to_fund_ratio"] >= 0.15), "growth_miss": f["growth_miss"], "margin_miss": f["margin_miss"], "tenure_miss": f["tenure_miss"],
}
for label, x in cand.items():
    add_test(np.asarray(x, float)[known], label, out)
print(f"   {len(out)} tests; those with p<0.05:")
for p, label, coef, t in sorted(out):
    if p < 0.05:
        print(f"   p={p:.4f} t={t:+.2f} coef={coef:+.4f}  {label}")

print("\n3. pairwise products of main cues and sector-segment interactions")
main = {"rd_log2": f["rd_log2"], "rd_miss": f["rd_miss"], "syn_log2": f["syn_log2"], "q_c": f["q_c"], "q_miss": f["q_miss"], "prem": f["prem"],
        "gp_log2": f["gp_log2"], "lev": f["lev"], "dtd_halv": f["dtd_halv"], "dfr_band": f["dfr_band"], "roll": f["roll"]}
out3 = []
keys = list(main)
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        add_test((main[keys[i]] * main[keys[j]])[known], f"{keys[i]} x {keys[j]}", out3)
segf = np.isin(d["sector"], [1, 4, 6]).astype(float)
for k in keys:
    if k != "lev":
        add_test((main[k] * segf)[known], f"{k} x sectors(1,4,6)", out3)
    for s in range(8):
        add_test((main[k] * (d["sector"] == s))[known], f"{k} x sector{s}", out3)
    for r in (1, 2):
        add_test((main[k] * (d["region"] == r))[known], f"{k} x region{r}", out3)
print(f"   {len(out3)} tests; expected below 0.01 by chance: {len(out3) * 0.01:.1f}; those with p<0.01:")
for p, label, coef, t in sorted(out3):
    if p < 0.01:
        print(f"   p={p:.5f} t={t:+.2f} coef={coef:+.4f}  {label}")
