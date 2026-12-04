import numpy as np
from scipy import stats
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
known = ~np.isnan(D["loss"]); n = known.sum()
ao = D["add_ons"][known]; sp = D["sponsor"][known]; per = D["period"][known]; lm = np.log(D["multiple"][known]); y = D["loss"][known]; sec = D["sector"][known]
print("add_ons distribution:", np.bincount(ao.astype(int)))
# sponsor ANOVA of add_ons
us, cnt = np.unique(sp, return_counts=True); g = ao.mean()
ssb = sum(c * (ao[sp == s].mean() - g) ** 2 for s, c in zip(us, cnt)); ssw = sum(((ao[sp == s] - ao[sp == s].mean()) ** 2).sum() for s in us)
k = len(us); F = (ssb / (k - 1)) / (ssw / (n - k)); print("add_ons by sponsor: F=%.3f p=%.4f" % (F, 1 - stats.f.cdf(F, k - 1, n - k)))
us, cnt = np.unique(sec, return_counts=True)
ssb = sum(c * (ao[sec == s].mean() - g) ** 2 for s, c in zip(us, cnt)); ssw = sum(((ao[sec == s] - ao[sec == s].mean()) ** 2).sum() for s in us)
k = len(us); F = (ssb / (k - 1)) / (ssw / (n - k)); print("add_ons by sector: F=%.3f p=%.4f means" % (F, 1 - stats.f.cdf(F, k - 1, n - k)), [round(float(ao[sec == s].mean()), 2) for s in us])
# time-respecting sponsor past mean add_ons -> predicts add_ons / log multiple / loss ?
pm = np.full(n, np.nan); pn = np.zeros(n)
for j in range(n):
    m = (sp == sp[j]) & (per + 20 <= per[j])
    pn[j] = m.sum()
    if m.any(): pm[j] = (ao[m].sum() + 2.0 * 2.09) / (m.sum() + 2.0)
has = pn > 0
print("deals with a resolved earlier deal of the same sponsor:", int(has.sum()))
for nm, t in [("add_ons", ao), ("log multiple", lm), ("loss", y)]:
    r, p = stats.pearsonr(pm[has], t[has]); print(f"  corr(sponsor past mean add_ons, {nm}) = {r:+.3f} p={p:.3f}")
# add_ons vs decision-time fields (which fields predict add_ons?)
names = ["leverage", "entry_multiple", "syndicate_breadth", "gp_commitment", "employees", "company_age", "deal_to_fund_ratio", "board_seats", "site_visits", "auction_rounds", "advisor_tier", "fee_terms", "region", "days_to_decide", "data_room_size", "deck_pages", "year"]
for k_ in names:
    r, p = stats.spearmanr(D[k_][known], ao); print(f"  spearman(add_ons, {k_}) = {r:+.3f} p={p:.3f}" + ("  <--" if p < 0.01 else ""))
