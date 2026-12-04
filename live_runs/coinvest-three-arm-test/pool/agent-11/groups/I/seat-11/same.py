"""Do two candidate files give the same probabilities on the dev replay and on a longer replay
(all public quarters from year 1 on)? Prints the largest absolute difference. No score."""
import importlib.util
import sys
import numpy as np

D = np.load(sys.argv[3])
d = {k: D[k] for k in D.files}
post = ["loss", "multiple", "add_ons", "outcome_period"]


def run(path):
    spec = importlib.util.spec_from_file_location("c" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = []
    for t in sorted(set(d["period"][d["year"] >= 1].tolist())):
        hm = d["period"] < t
        cm = d["period"] == t
        hist = {k: v[hm].copy() for k, v in d.items()}
        hide = ~((hist["outcome_period"] >= 0) & (hist["outcome_period"] <= t))
        for k in ("loss", "multiple", "add_ons"):
            hist[k] = hist[k].astype(float)
            hist[k][hide] = np.nan
        hist["outcome_period"] = np.where(hide, -1, hist["outcome_period"])
        cur = {k: v[cm].copy() for k, v in d.items() if k not in post}
        out.append(np.asarray(mod.predict(hist, cur), dtype=float))
    return np.concatenate(out)


a = run(sys.argv[1])
b = run(sys.argv[2])
print("%s vs %s: deals %d  max abs difference %.3e  all finite %s" % (sys.argv[1], sys.argv[2], len(a), np.max(np.abs(a - b)), bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))))
