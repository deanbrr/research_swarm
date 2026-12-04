import importlib.util, sys
import numpy as np
D = np.load(sys.argv[2]); d = {k: D[k] for k in D.files}
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
t = 60
hm = d["period"] < t; cm = np.where(d["period"] == t)[0][:1]
hist = {k: v[hm].copy() for k, v in d.items()}
hide = ~((hist["outcome_period"] >= 0) & (hist["outcome_period"] <= t))
for k in ("loss", "multiple", "add_ons"):
    hist[k] = hist[k].astype(float); hist[k][hide] = np.nan
hist["outcome_period"] = np.where(hide, -1, hist["outcome_period"])
cur = {k: v[cm].copy() for k, v in d.items() if k not in ("loss", "multiple", "add_ons", "outcome_period")}
p = np.asarray(mod.predict(hist, cur))
print("single deal: shape", p.shape, "dtype", p.dtype, "value", p)
