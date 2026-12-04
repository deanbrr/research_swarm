"""What slopes would the learned candidates hold at the first selection quarter (all 570 public
outcomes known)? Prints, on each note's scale: face value, haircut, MAP at several prior sds with
and without the clamp, and the unpenalised fit. No score."""
import importlib.util
import sys
import numpy as np

data = sys.argv[1]
D = np.load(data)
d = {k: D[k] for k in D.files}
spec = importlib.util.spec_from_file_location("cand", "cand_e5_map_clamp.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
known = np.isfinite(d["loss"])
y = d["loss"][known]
X, slopes, bounds = mod._raw_features(d)
Zh, _, sd = mod._standardise(X, X[:0])
m = slopes * sd
Zk = Zh[known]
names = mod._ORDER
out = {"face": bounds, "haircut": slopes}
inf = np.full(m.shape, np.inf)
for s in (0.05, 0.10, 0.15, 0.30, 100.0):
    a, b = mod._map_fit(Zk, y, m, s, -inf, inf)
    out["map sd %.2f" % s] = b / sd
    edge = bounds * sd
    a, b = mod._map_fit(Zk, y, m, s, np.minimum(0, edge), np.maximum(0, edge))
    out["clamp sd %.2f" % s] = b / sd
lm = np.log(d["multiple"][known])
edge = bounds * sd
for s in (0.10, 0.15):
    b = mod._latent_fit(Zk, lm, m, s, np.minimum(0, edge), np.maximum(0, edge))
    out["latent clamp sd %.2f" % s] = b / sd
print("%-22s" % "" + " ".join("%7s" % n for n in names))
for k, v in out.items():
    print("%-22s" % k + " ".join("%+7.3f" % x for x in v))
print("%-22s" % "sd of feature" + " ".join("%7.3f" % x for x in sd))
