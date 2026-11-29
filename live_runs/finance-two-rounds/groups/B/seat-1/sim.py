"""Local thinking aid (NOT scores): replicate evaluator arithmetic on dev for the generated candidates."""
import sys, importlib.util, numpy as np
d = np.load(sys.argv[1]); F = d["features"].astype(float); R = d["fwd_returns"].astype(float)
def run(path):
    spec = importlib.util.spec_from_file_location("c", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    T = F.shape[0]; prev = np.zeros(40); g = np.zeros(T); to = np.zeros(T); gr = np.zeros(T)
    for t in range(T):
        w = np.asarray(m.positions(F[:t+1], R[:t]), float); w = w - w.mean(); s = np.abs(w).sum()
        if s > 1: w = w / s
        g[t] = w @ R[t]; to[t] = np.abs(w - prev).sum(); gr[t] = np.abs(w).sum(); prev = w
    return g, to, gr
sh = lambda x: x.mean() / x.std() * np.sqrt(252)
for p in sys.argv[2:]:
    g, to, gr = run(p)
    print(p, "turnover %.4f gross_exp %.4f" % (to.mean(), gr.mean()), " ".join("%.1fx %.4f" % (k, sh(g - k * 0.001 * to)) for k in (0, 0.5, 1, 2, 3)))
