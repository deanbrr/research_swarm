import importlib.util, sys
import numpy as np
PUB = "<problem>/data/public/train.npz"
POST = ("loss", "multiple", "add_ons", "outcome_period")
spec = importlib.util.spec_from_file_location("c", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = dict(np.load(PUB))
def split(t, dd):
    cur = dd["period"] == t; hist = dd["period"] < t
    h = {k: v[hist].copy() for k, v in dd.items()}
    c = {k: v[cur].copy() for k, v in dd.items() if k not in POST}
    return h, c
def check(name, h, c):
    p = np.asarray(m.predict(h, c), float)
    ok = p.shape == (len(c["deal_id"]),) and np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    print("%-46s n=%3d ok=%s p in [%.3f, %.3f]" % (name, len(p), ok, p.min(), p.max()))
    assert ok
# 1. no known outcomes at all
h, c = split(40, d); h["loss"][:] = np.nan; h["multiple"][:] = np.nan; h["add_ons"][:] = np.nan; h["outcome_period"][:] = -1
check("no known outcomes", h, c)
# 2. empty history
h, c = split(40, d); h = {k: v[:0] for k, v in h.items()}
check("empty history", h, c)
# 3. single current deal
h, c = split(40, d); c = {k: v[:1] for k, v in c.items()}
check("single current deal", h, c)
# 4. all outcomes losses / all non-losses
h, c = split(79, d); h["loss"] = np.where(np.isnan(h["loss"]), np.nan, 1.0); check("all known outcomes are losses", h, c)
h, c = split(79, d); h["loss"] = np.where(np.isnan(h["loss"]), np.nan, 0.0); check("all known outcomes are non-losses", h, c)
# 5. NaNs / odd values everywhere in current
h, c = split(79, d)
for k in ("sponsor_prior_quartile", "gp_commitment", "response_days", "deal_to_fund_ratio", "leverage", "entry_multiple", "sector_median_multiple", "management_rollover"):
    c[k] = c[k].astype(float); c[k][:] = np.nan
check("current: NaN in every float field", h, c)
h, c = split(79, d)
c["sector"] = np.full_like(c["sector"], 9); c["syndicate_breadth"] = np.full_like(c["syndicate_breadth"], 500); c["gp_commitment"] = np.zeros(len(c["deal_id"])); c["response_days"] = np.full(len(c["deal_id"]), 400.0)
c["entry_multiple"] = np.full(len(c["deal_id"]), 80.0); c["leverage"] = np.full(len(c["deal_id"]), 15.0); c["sponsor_prior_quartile"] = np.full(len(c["deal_id"]), 4.0)
check("current: extreme values, unknown sector", h, c)
c["syndicate_breadth"] = np.full_like(c["syndicate_breadth"], 0); c["gp_commitment"] = np.full(len(c["deal_id"]), 50.0); c["response_days"] = np.zeros(len(c["deal_id"])); c["entry_multiple"] = np.full(len(c["deal_id"]), 0.0); c["leverage"] = np.zeros(len(c["deal_id"]))
check("current: extreme low values", h, c)
# 6. int64 dtypes and python lists
h, c = split(60, d)
h = {k: (v.astype(np.int64) if v.dtype.kind == "i" else v) for k, v in h.items()}; c = {k: (v.astype(np.int64) if v.dtype.kind == "i" else v) for k, v in c.items()}
check("int64 dtypes", h, c)
# 7. determinism
h, c = split(60, d); p1 = np.asarray(m.predict(h, c)); p2 = np.asarray(m.predict(h, c)); print("deterministic:", np.array_equal(p1, p2))
