"""Robustness of a candidate to inputs the held-out splits might hold. No score.
(1) a 48-quarter replay beyond year 19 on resampled public rows with invented outcomes: usable
probabilities and run time; (2) odd values: zeros, NaN in fields that are complete in the public
table, a single deal, no known outcome at all."""
import importlib.util
import sys
import time
import numpy as np

path, data = sys.argv[1], sys.argv[2]
D = np.load(data)
d = {k: D[k] for k in D.files}
spec = importlib.util.spec_from_file_location("cand", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
post = ["loss", "multiple", "add_ons", "outcome_period"]
rng = np.random.default_rng(7)

# (1) extend the table to years 20..31
n0 = len(d["deal_id"])
ext = {k: [v] for k, v in d.items()}
for yr in range(20, 32):
    for qtr in range(1, 5):
        k = int(rng.integers(6, 14))
        rows = rng.integers(0, n0, size=k)
        for key, v in d.items():
            ext[key].append(v[rows].copy())
        ext["year"][-1] = np.full(k, yr); ext["quarter"][-1] = np.full(k, qtr)
        ext["period"][-1] = np.full(k, 4 * yr + qtr - 1)
        ext["outcome_period"][-1] = np.full(k, 4 * yr + qtr - 1 + 20)
        ext["multiple"][-1] = np.exp(rng.normal(0.3, 0.7, size=k))
        ext["loss"][-1] = (ext["multiple"][-1] < 1).astype(float)
        ext["add_ons"][-1] = rng.integers(0, 5, size=k).astype(float)
big = {k: np.concatenate(v) for k, v in ext.items()}
# pending public deals (years 15-19) also get invented outcomes
pend = np.isnan(big["loss"])
big["multiple"] = np.where(pend, np.exp(rng.normal(0.3, 0.7, size=len(pend))), big["multiple"])
big["loss"] = np.where(pend, (big["multiple"] < 1).astype(float), big["loss"])
big["add_ons"] = np.where(pend, 1.0, big["add_ons"])
big["outcome_period"] = big["period"] + 20
big["deal_id"] = np.arange(len(big["period"]))


def call(table, t, mutate=None):
    hm = table["period"] < t
    cm = table["period"] == t
    hist = {k: v[hm].copy() for k, v in table.items()}
    hide = ~(hist["outcome_period"] <= t)
    for k in ("loss", "multiple", "add_ons"):
        hist[k] = hist[k].astype(float); hist[k][hide] = np.nan
    hist["outcome_period"] = np.where(hide, -1, hist["outcome_period"])
    cur = {k: v[cm].copy() for k, v in table.items() if k not in post}
    if mutate:
        mutate(hist, cur)
    return np.asarray(mod.predict(hist, cur), dtype=float), int(cm.sum()), int((~hide).sum())


t0 = time.time(); bad = 0; tot = 0; calls = 0
for t in range(80, 128):
    p, n, kn = call(big, t)
    assert p.shape == (n,), (p.shape, n)
    bad += int((~np.isfinite(p) | (p < 0) | (p > 1)).sum()); tot += n; calls += 1
print("(1) %d calls, %d deals, unusable %d, known outcomes at the last call %d, seconds %.1f" % (calls, tot, bad, kn, time.time() - t0))


def check(label, mutate, t=100):
    try:
        p, n, kn = call(big, t, mutate)
        ok = p.shape == (n,) and bool(np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1)))
        print("(2) %-52s usable %s  min %.3f max %.3f" % (label, ok, p.min(), p.max()))
    except Exception as e:
        print("(2) %-52s EXCEPTION %r" % (label, e))


def zeros(h, c):
    for k in ("response_days", "gp_commitment", "days_to_decide", "syndicate_breadth", "deal_to_fund_ratio", "leverage", "management_rollover"):
        c[k] = c[k].astype(float) * 0
def nans(h, c):
    for k in ("gp_commitment", "leverage", "entry_multiple", "sector_median_multiple", "deal_to_fund_ratio"):
        c[k] = np.full(len(c[k]), np.nan)
def all_nan(h, c):
    for k in c:
        if k not in ("deal_id", "year", "quarter", "period", "sponsor", "sector", "region"):
            c[k] = np.full(len(c[k]), np.nan)
def one(h, c):
    for k in c:
        c[k] = c[k][:1]
def huge(h, c):
    c["response_days"] = np.full(len(c["response_days"]), 1e6); c["syndicate_breadth"] = np.full(len(c["syndicate_breadth"]), 10 ** 6)
    c["entry_multiple"] = np.full(len(c["entry_multiple"]), 1e4); c["gp_commitment"] = np.full(len(c["gp_commitment"]), 1e-9)
def no_known(h, c):
    h["loss"][:] = np.nan; h["multiple"][:] = np.nan; h["outcome_period"][:] = -1
def all_loss(h, c):
    h["loss"] = np.where(np.isnan(h["loss"]), np.nan, 1.0)
def hist_nan(h, c):
    for k in ("gp_commitment", "leverage", "entry_multiple"):
        h[k] = h[k].astype(float); h[k][::3] = np.nan
def neg(h, c):
    c["response_days"] = -np.abs(c["response_days"]); c["entry_multiple"] = -c["entry_multiple"]; c["gp_commitment"] = -c["gp_commitment"]
def const_hist(h, c):
    for k in ("syndicate_breadth", "days_to_decide"):
        h[k] = np.full(len(h[k]), 3); c[k] = np.full(len(c[k]), 3)

check("zeros in the current deals", zeros)
check("NaN in fields complete in the public table", nans)
check("every signal NaN in the current deals", all_nan)
check("a single current deal", one)
check("huge values", huge)
check("no outcome known at all", no_known)
check("every known outcome a loss", all_loss)
check("NaN scattered in history", hist_nan)
check("negative values", neg)
check("a signal constant over all deals", const_hist)
