TEMPLATE = '''"""{doc}"""
import numpy as np

BASE = {base}        # feature of the base rank book
TILT = 5             # f05
K = {k}              # weight of the f05 rank book in the mix on tilt days
MODE = "{mode}"      # none | burst_fixed | burst_relative | always
LAG = {lag}          # 0 = today's f05 row; 1 = yesterday's (red-team control)
THRESH = 2.0         # fixed threshold on the cross-sectional std of f05 (empty gap 1.5-3)
REL = 4.0            # relative threshold: multiple of the trailing median spread
WINDOW = 250         # past days used for the trailing median
MINHIST = 20


def _book(v):
    r = np.argsort(np.argsort(v)).astype(float)
    w = r - r.mean()
    return w / np.abs(w).sum()


def _flag(fh, s):
    if MODE == "always":
        return True
    if MODE == "none":
        return False
    spread = fh[s][:, TILT].std()
    if MODE == "burst_fixed":
        return spread > THRESH
    lo = max(0, s - WINDOW)
    if s - lo < MINHIST:
        return False
    past = fh[lo:s, :, TILT].std(axis=1)   # days strictly before s
    return spread > REL * np.median(past)


def positions(features_hist, returns_hist):
    t = features_hist.shape[0] - 1
    w = _book(features_hist[t][:, BASE])
    s = t - LAG
    if K > 0 and s >= 0 and _flag(features_hist, s):
        w = (1.0 - K) * w + K * _book(features_hist[s][:, TILT])
        w = w - w.mean()
        w = w / np.abs(w).sum()
    return w
'''
V = {
 "c_f01": dict(doc="Rank book on f01 alone (reference).", base=1, k=0.0, mode="none", lag=0),
 "c_burst_k025": dict(doc="f01 rank book; on f05 burst days (today's cs-std of f05 > 2) mix 0.25 f05 rank book.", base=1, k=0.25, mode="burst_fixed", lag=0),
 "c_burst_k050": dict(doc="f01 rank book; on f05 burst days (today's cs-std of f05 > 2) mix 0.50 f05 rank book.", base=1, k=0.5, mode="burst_fixed", lag=0),
 "c_burst_k100": dict(doc="f01 rank book; on f05 burst days (today's cs-std of f05 > 2) hold the f05 rank book.", base=1, k=1.0, mode="burst_fixed", lag=0),
 "c_always_k010": dict(doc="f01 rank book mixed every day with 0.10 f05 rank book.", base=1, k=0.1, mode="always", lag=0),
 "c_burst_k050_rel": dict(doc="As c_burst_k050 with the burst flag relative to the trailing median spread of past days.", base=1, k=0.5, mode="burst_relative", lag=0),
 "c_burst_k050_lag1": dict(doc="Red-team control: c_burst_k050 using yesterday's f05 row (flag and ranks).", base=1, k=0.5, mode="burst_fixed", lag=1),
}
for n, kw in V.items():
    with open(n + ".py", "w") as f:
        f.write(TEMPLATE.format(**kw))
