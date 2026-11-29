"""As c_burst_k050 with the burst flag relative to the trailing median spread of past days."""
import numpy as np

BASE = 1        # feature of the base rank book
TILT = 5             # f05
K = 0.5              # weight of the f05 rank book in the mix on tilt days
MODE = "burst_relative"      # none | burst_fixed | burst_relative | always
LAG = 0          # 0 = today's f05 row; 1 = yesterday's (red-team control)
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
