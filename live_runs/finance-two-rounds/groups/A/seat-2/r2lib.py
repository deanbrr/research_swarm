"""Local replica of the evaluator's bookkeeping (own simulation, NOT scores)."""
import importlib.util, numpy as np
DATA = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
_n = [0]
def data():
    d = np.load(DATA); return d["features"].astype(float), d["fwd_returns"].astype(float)
def load(path):
    _n[0] += 1
    spec = importlib.util.spec_from_file_location("cand_%d" % _n[0], path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def run(path, F, R):
    m = load(path); T, N = R.shape
    prev = np.zeros(N); net = np.zeros(T); to = np.zeros(T); W = np.zeros((T, N))
    for t in range(T):
        w = np.asarray(m.positions(F[:t + 1], R[:t]), float); w = w - w.mean()
        g = np.abs(w).sum()
        if g > 1: w = w / g
        to[t] = np.abs(w - prev).sum(); net[t] = w @ R[t] - 0.0010 * to[t]; prev = w; W[t] = w
    return net, to, W
def sharpe(x): return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else float("nan")
def flags(F, rel=4.0, window=250, minhist=20):
    sp = F[:, :, 5].std(axis=1); fl = np.zeros(len(sp), bool)
    for s in range(len(sp)):
        lo = max(0, s - window)
        if s - lo >= minhist: fl[s] = sp[s] > rel * np.median(sp[lo:s])
    return fl, sp
def book(v):
    r = np.argsort(np.argsort(v)).astype(float); w = r - r.mean(); return w / np.abs(w).sum()
