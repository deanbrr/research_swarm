"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
How flat is the construction frontier? Stack the refinements one at a time on a simple reference book.
In-sample slopes; own replica of the scoring arithmetic; only differences between rows mean anything."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True); ivol = Rm.std(0); rv = ivol / ivol.mean()
def dm(a): return a - a.mean(1, keepdims=True)
def ema_panel(A, hl):
    if hl <= 0: return A.copy()
    a = 1 - 0.5 ** (1.0 / hl); out = np.empty_like(A); out[0] = A[0]
    for t in range(1, len(A)): out[t] = out[t-1] + a * (A[t] - out[t-1])
    return out
def soft(a, k): return np.sign(a) * np.maximum(np.abs(a) - k, 0)
f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
c = X[:, :, 9].mean(1)

def evalbook(Wfun, label):
    """Wfun(t, wprev) -> raw weights. Applies evaluator-style normalisation."""
    prev = np.zeros(N); net = np.empty(T); gro = np.empty(T); to = np.empty(T); gex = np.empty(T)
    for t in range(T):
        w = Wfun(t, prev); w = w - w.mean(); g = np.abs(w).sum()
        if g > 1: w = w / g
        gro[t] = (w * R[t]).sum(); to[t] = np.abs(w - prev).sum(); net[t] = gro[t] - 0.001 * to[t]
        gex[t] = np.abs(w).sum(); prev = w
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    print("%-66s net %6.3f gross %6.2f to %.3f act %.2f gross-exp %.2f" % (label, sh(net), sh(gro), to.mean(), (gex >= 0.5).mean(), gex.mean()))
    return net

def make(b=(10.8, 5.1, 5.8), hl=2, volpow=0.0, base_scale=None, k5=1.0, kap=0.0, band=0.0, cmod=0.0, b5=4.7):
    slow = b[0] * f01 * (1 + cmod * (c - c.mean()))[:, None] + b[1] * f03 + b[2] * p
    S = ema_panel(slow, hl) * rv[None, :] ** volpow
    mu5 = soft(b5 * f05, kap) * rv[None, :] ** volpow
    if base_scale is None:
        tgt_slow = S / np.abs(S).sum(1, keepdims=True)          # unit gross each day
        sc = np.abs(S).sum(1).mean()
    else:
        sc = np.abs(S).sum(1).mean() / base_scale                # fixed scale: mean gross = base_scale
        tgt_slow = S / sc
    slow_scale = np.abs(S).sum(1) if base_scale is None else np.full(T, sc)
    def W(t, prev, state={"w": np.zeros(N)}):
        if t == 0: state["w"] = np.zeros(N)
        tg = tgt_slow[t]
        if band > 0:
            w = state["w"]; dlt = tg - w
            w = w + np.sign(dlt) * np.maximum(np.abs(dlt) - band, 0.0)
            state["w"] = w
            tg = w
        if burst[t]:
            return tg + k5 * mu5[t] / slow_scale[t]
        return tg
    return W

ref = evalbook(make(), "REF: slow EMA2 unit gross + proportional f05 blend on burst days")
evalbook(make(k5=0.4), "  k5=0.4")
evalbook(make(volpow=-0.5), "  + weights x relvol^-0.5")
evalbook(make(volpow=-1.0), "  + weights x relvol^-1")
evalbook(make(base_scale=0.9), "  fixed scale, mean ordinary gross 0.9 (no daily renormalisation)")
evalbook(make(base_scale=0.7), "  fixed scale, mean ordinary gross 0.7")
evalbook(make(base_scale=0.6), "  fixed scale, mean ordinary gross 0.6")
evalbook(make(hl=0, band=0.010), "  band 0.010 on raw slow target (unit gross)")
evalbook(make(hl=1, band=0.006), "  EMA1 + band 0.006")
evalbook(make(cmod=0.18), "  f01 slope x (1+0.18 c)")
for bb in ((10.8, 3.5, 4.5), (10.8, 2.5, 5.8), (10.8, 5.1, 4.0), (10.8, 6.5, 7.0)):
    evalbook(make(b=bb), "  slopes f01,f03,p = %s" % (bb,))
print("--- stacked ---")
evalbook(make(volpow=-0.5, k5=0.5, kap=10, hl=1, band=0.006), "  vol^-0.5, k5=0.5, kappa=10, EMA1+band .006")
evalbook(make(volpow=-0.5, k5=0.5, kap=10, hl=1, band=0.006 * 0.7, base_scale=0.7), "  same + fixed scale 0.7 (band scaled)")
evalbook(make(volpow=-0.5, k5=0.6, kap=10, hl=1, band=0.006 * 0.7, base_scale=0.7, cmod=0.18), "  same + c modulation")
evalbook(make(volpow=-1.0, k5=0.6, kap=10, hl=1, band=0.006 * 0.7, base_scale=0.7, cmod=0.18), "  same, vol^-1")
