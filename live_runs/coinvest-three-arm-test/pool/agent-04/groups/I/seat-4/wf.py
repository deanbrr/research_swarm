"""Replay the public table through a candidate, quarter by quarter, the way CANDIDATE.md describes.
Smoke test, timing, and the field's LR check (forecast issued at decision against the forecast
recomputed once every public outcome is in). It computes NO score: scores come from `swarm eval`.
usage: python wf.py <candidate.py> [first_year last_year]"""
import importlib.util
import sys
import time

import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
POST = ["loss", "multiple", "add_ons", "outcome_period"]
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
cand = importlib.util.module_from_spec(spec)
np.random.seed(0)
spec.loader.exec_module(cand)
y0 = int(sys.argv[2]) if len(sys.argv) > 2 else 5
y1 = int(sys.argv[3]) if len(sys.argv) > 3 else 19


def call(t, table=d):
    hist_rows = table["period"] < t
    cur_rows = table["period"] == t
    history = {}
    for k, v in table.items():
        v = v[hist_rows].copy()
        if k in POST:
            v = v.astype(float) if k != "outcome_period" else v.astype(np.int64)
            op = table["outcome_period"][hist_rows]
            hidden = (op < 0) | (op > t)
            if k == "outcome_period":
                v[hidden] = -1
            else:
                v[hidden] = np.nan
        history[k] = v
    current = {k: v[cur_rows].copy() for k, v in table.items() if k not in POST}
    return history, current, cur_rows


t0 = time.time()
rows = []
for t in range(4 * y0, 4 * y1 + 4):
    history, current, cur_rows = call(t)
    if not cur_rows.any():
        continue
    p = np.asarray(cand.predict(history, current), float)
    assert p.shape == (cur_rows.sum(),) and np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1, (t, p)
    dbg = getattr(cand, "_DBG", {})
    z = (dbg["thr"] - dbg["mu"]) / dbg["spread"] if "mu" in dbg else np.full(len(p), np.nan)
    for i, idx in enumerate(np.flatnonzero(cur_rows)):
        rows.append((idx, t, p[i], z[i]))
el = time.time() - t0
rows = np.array(rows)
idx = rows[:, 0].astype(int)
print(f"calls ok: {len(np.unique(rows[:, 1]))} quarters, {len(rows)} deals, {el:.1f}s; P min {rows[:, 2].min():.3f} mean {rows[:, 2].mean():.3f} max {rows[:, 2].max():.3f} sd {rows[:, 2].std():.3f}")
dbg = getattr(cand, "_DBG", {})
if "beta" in dbg:
    names = ["const"] + list(dbg["names"])
    print("coefficients at the last call: " + " ".join(f"{k}:{v:+.3f}" for k, v in zip(names, dbg["beta"][:len(names)])))
    extra = dbg["beta"][len(names):len(names) + 8]
    print("sector effects at the last call: " + " ".join(f"{v:+.3f}" for v in extra))

# LR check: whole = the index from one call that sees every public outcome (period 80), per deal
if "mu" in dbg and y1 >= 14:
    known = ~np.isnan(d["loss"])
    whole = {}
    full = {k: v.copy() for k, v in d.items()}
    full["period"] = d["period"].copy()
    hist = {k: (v.astype(float) if k in ("loss", "multiple", "add_ons") else v) for k, v in d.items()}
    for yy in range(y0, 15):
        m = d["year"] == yy
        cur = {k: v[m].copy() for k, v in d.items() if k not in POST}
        cand.predict(hist, cur)
        g = cand._DBG
        for i, ix in enumerate(np.flatnonzero(m)):
            whole[ix] = (g["thr"] - g["mu"][i]) / g["spread"][i]
    sel = np.array([ix in whole for ix in idx])
    zp = rows[sel, 3]
    zw = np.array([whole[ix] for ix in idx[sel]])
    yr = d["year"][idx[sel]]
    c = np.cov(zw, zp)
    print(f"LR check on years {y0}-14, n={sel.sum()}: bias(partial-whole) {zp.mean() - zw.mean():+.4f} index units; dispersion b = cov(whole,partial)/var(partial) = {c[0, 1] / c[1, 1]:.3f}; corr {np.corrcoef(zw, zp)[0, 1]:.3f}")
    out = []
    for a, b in [(y0, 7), (8, 10), (11, 14)]:
        m = (yr >= a) & (yr <= b)
        if m.sum() > 20:
            c = np.cov(zw[m], zp[m])
            out.append(f"years {a}-{b}: n={m.sum()} bias {zp[m].mean() - zw[m].mean():+.3f} b {c[0, 1] / c[1, 1]:.3f} corr {np.corrcoef(zw[m], zp[m])[0, 1]:.3f}")
    print("   " + " | ".join(out))
    # outcome form: realised liability (log multiple) regressed on the issued index, by block
    lm = np.log(d["multiple"][idx[sel]])
    A = np.column_stack([np.ones(sel.sum()), -zp])
    co = np.linalg.lstsq(A, lm, rcond=None)[0]
    print(f"   realised log multiple on issued index (-z): slope {co[1]:.4f} (in log-multiple units per index unit), corr {np.corrcoef(-zp, lm)[0, 1]:.4f}")

# LR outcome form by block: logistic regression of the realised loss on the log-odds of the issued probability
# (intercept 0 and slope 1 when calibrated). A diagnostic of dispersion, not a score.
def _calib(p, y):
    x = np.log(p / (1 - p))
    A = np.column_stack([np.ones(len(x)), x])
    b = np.zeros(2)
    for _ in range(50):
        q = 1 / (1 + np.exp(-(A @ b)))
        H = (A * (q * (1 - q))[:, None]).T @ A
        b = b + np.linalg.solve(H, A.T @ (y - q))
    q = 1 / (1 + np.exp(-(A @ b)))
    se = np.sqrt(np.diag(np.linalg.inv((A * (q * (1 - q))[:, None]).T @ A)))
    return b, se


yr_all = d["year"][idx]
loss_all = d["loss"][idx]
pp = np.clip(rows[:, 2], 1e-6, 1 - 1e-6)
for a, b_ in [(5, 14), (5, 9), (10, 14), (12, 14)]:
    m = (yr_all >= a) & (yr_all <= b_) & ~np.isnan(loss_all)
    if m.sum() > 30:
        co, se = _calib(pp[m], loss_all[m])
        print(f"calibration line years {a}-{b_}: n={m.sum()} intercept {co[0]:+.3f} (se {se[0]:.3f}) slope {co[1]:.3f} (se {se[1]:.3f}); mean P {pp[m].mean():.4f} loss rate {loss_all[m].mean():.4f}; sd of P {pp[m].std():.4f}")
print("fallbacks used:", getattr(cand, "_DBG", {}).get("fallbacks", 0))
print("mean P by decision year: " + " ".join(f"{y}:{pp[yr_all == y].mean():.3f}" for y in range(y0, y1 + 1)))
import hashlib
print("digest of the issued probabilities:", hashlib.sha256(np.round(rows[:, 2], 12).tobytes()).hexdigest()[:16])
