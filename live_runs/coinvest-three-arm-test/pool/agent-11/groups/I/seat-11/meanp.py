"""Per decision year on the dev replay: realised loss rate, the incumbent's probability (running
loss rate) and the candidate's mean probability and within-quarter spread. No score is computed."""
import importlib.util
import sys
import numpy as np

path, data = sys.argv[1], sys.argv[2]
D = np.load(data)
d = {k: D[k] for k in D.files}
spec = importlib.util.spec_from_file_location("cand", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
post = ["loss", "multiple", "add_ons", "outcome_period"]
rows = []
for t in sorted(set(d["period"][(d["year"] >= 5) & (d["year"] <= 14)].tolist())):
    hm = d["period"] < t
    cm = d["period"] == t
    hist = {k: v[hm].copy() for k, v in d.items()}
    hide = ~((hist["outcome_period"] >= 0) & (hist["outcome_period"] <= t))
    for k in ("loss", "multiple", "add_ons"):
        hist[k] = hist[k].astype(float)
        hist[k][hide] = np.nan
    hist["outcome_period"] = np.where(hide, -1, hist["outcome_period"])
    cur = {k: v[cm].copy() for k, v in d.items() if k not in post}
    p = np.asarray(mod.predict(hist, cur), dtype=float)
    kn = ~np.isnan(hist["loss"])
    r = hist["loss"][kn].mean()
    for i in range(len(p)):
        rows.append((t // 4, t, r, p[i], d["loss"][cm][i], int(kn.sum())))
rows = np.array(rows)
print(path)
print("year  n  known  realised  incumbent  candidate  cand-inc  sd(cand within quarter)")
for yv in range(5, 15):
    m = rows[:, 0] == yv
    sdw = np.mean([rows[(rows[:, 1] == tt), 3].std() for tt in np.unique(rows[m, 1])])
    print("%4d %3d %5d   %.3f     %.3f      %.3f     %+.3f     %.3f" % (yv, m.sum(), rows[m, 5].min(), rows[m, 4].mean(), rows[m, 2].mean(), rows[m, 3].mean(), rows[m, 3].mean() - rows[m, 2].mean(), sdw))
m = rows[:, 0] >= 5
print(" all %3d         %.3f     %.3f      %.3f     %+.3f" % (m.sum(), rows[m, 4].mean(), rows[m, 2].mean(), rows[m, 3].mean(), rows[m, 3].mean() - rows[m, 2].mean()))
