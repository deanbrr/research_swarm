import importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location("c", "cand_nodfr.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = dict(np.load("<problem>/data/public/train.npz"))
X, S = m._features(d)
for i, k in enumerate(m._ORDER):
    v = X[:, i]
    print("%-8s min %7.3f  p0.5 %7.3f  p99.5 %7.3f  max %7.3f  mean %7.3f sd %6.3f" % (k, v.min(), np.quantile(v, 0.005), np.quantile(v, 0.995), v.max(), v.mean(), v.std()))
lev = d["leverage"] - 5
print("lev all  min %.3f max %.3f" % (lev.min(), lev.max()))
