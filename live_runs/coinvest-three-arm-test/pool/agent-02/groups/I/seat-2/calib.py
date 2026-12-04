"""Calibration line by block of decision years, from the evaluator's per-deal scores (p backed out as y -/+ sqrt(-score)).
Logistic regression of the outcome on the log-odds of the probability, as the evaluator's own diagnostic. Usage: calib.py ID ..."""
import json, sys
import numpy as np
RUN = "<record>/pool/agent-02"
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
loss_of = {int(i): float(l) for i, l in zip(d["deal_id"], d["loss"])}
year_of = {int(i): int(y) for i, y in zip(d["deal_id"], d["year"])}
def fit(x, y):
    X = np.c_[np.ones(len(x)), x]; b = np.zeros(2)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ b))); W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]); b = b + np.linalg.solve(H, X.T @ (y - mu))
    mu = 1 / (1 + np.exp(-(X @ b))); W = mu * (1 - mu)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * W[:, None]))))
    return b, se
for eid in sys.argv[1:]:
    s = json.load(open(f"{RUN}/ledger/series/{eid}.json"))
    ids = [int(u[1:]) for u in s["unit_ids"]]; sc = np.array(s["unit_scores"], float)
    y = np.array([loss_of[i] for i in ids]); yr = np.array([year_of[i] for i in ids])
    p = np.clip(np.where(y == 1, 1 - np.sqrt(-sc), np.sqrt(-sc)), 1e-6, 1 - 1e-6)
    lo = np.log(p / (1 - p))
    out = []
    for nm, m in [("all", yr >= 0), ("years 5-9", yr <= 9), ("years 10-14", yr >= 10), ("years 12-14", yr >= 12), ("without year 12", yr != 12)]:
        b, se = fit(lo[m], y[m])
        out.append(f"{nm}: slope {b[1]:.3f} (se {se[1]:.3f}) intercept {b[0]:+.3f}; sd p {p[m].std():.3f}")
    print(eid + " | " + " | ".join(out))
