"""Smoke test: run a candidate's predict over the public quarters and check shape and range only (no scoring)."""
import importlib.util
import sys
import time

import numpy as np

PUB = "<problem>/data/public/train.npz"
POST = ["loss", "multiple", "add_ons", "outcome_period"]


def main(path):
    d = dict(np.load(PUB))
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "fit"):
        mod.fit({k: v.copy() for k, v in d.items()})
    per = d["period"]
    t0 = time.time()
    lo, hi, tot, n = 1.0, 0.0, 0.0, 0
    for t in range(20, 80):
        cur = per == t
        if not cur.any():
            continue
        hm = per < t
        hist = {k: v[hm].copy() for k, v in d.items()}
        vis = (hist["outcome_period"] >= 0) & (hist["outcome_period"] <= t)
        for k in ("loss", "multiple", "add_ons"):
            hist[k] = np.where(vis, hist[k], np.nan)
        hist["outcome_period"] = np.where(vis, hist["outcome_period"], -1)
        c = {k: v[cur].copy() for k, v in d.items() if k not in POST}
        p = np.asarray(mod.predict(hist, c), dtype=float)
        assert p.shape == (int(cur.sum()),), p.shape
        assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1, (t, p)
        lo, hi, tot, n = min(lo, p.min()), max(hi, p.max()), tot + p.sum(), n + len(p)
    print("%s: ok, %d deals, p in [%.3f, %.3f], mean %.3f, %.1fs" % (path.split("/")[-2], n, lo, hi, tot / n, time.time() - t0))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
