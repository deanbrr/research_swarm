"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Own replica of the scoring arithmetic to size the cost drag of simple trading rules.
In-sample slopes on dev: numbers are optimistic and only used to compare trading rules with each other."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True)

def norm(w):
    w = w - w.mean()
    g = np.abs(w).sum()
    return w / g if g > 1 else w

def score(W, label=""):
    """W: [T,N] raw weights per day. Returns dict of private stats."""
    prev = np.zeros(N); net = np.empty(T); gro = np.empty(T); to = np.empty(T); gex = np.empty(T)
    for t in range(T):
        w = norm(W[t])
        gro[t] = (w * R[t]).sum()
        to[t] = np.abs(w - prev).sum()
        net[t] = gro[t] - 0.001 * to[t]
        gex[t] = np.abs(w).sum()
        prev = w
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    out = dict(net=sh(net), gross=sh(gro), to=to.mean(), act=(gex >= 0.5).mean(),
               mg=gro.mean() * 1e4, mc=0.001 * to.mean() * 1e4, sd=net.std() * 1e4)
    if label:
        print("%-46s net %6.2f gross %6.2f turnover %.3f active %.2f | gross %5.1fbp cost %4.1fbp sd %5.1fbp" % (
            label, out["net"], out["gross"], out["to"], out["act"], out["mg"], out["mc"], out["sd"]))
    out["series"] = net
    return out

def ema_panel(A, hl):
    if hl <= 0: return A.copy()
    a = 1 - 0.5 ** (1.0 / hl)
    out = np.empty_like(A); out[0] = A[0]
    for t in range(1, len(A)):
        out[t] = out[t-1] + a * (A[t] - out[t-1])
    return out

def dm(a): return a - a.mean(1, keepdims=True)

f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
# slopes (bp/unit) from the scout facts (M000004/M000006), used as fixed prior weights
b01, b03, b05, bp = 10.8, 5.1, 4.7, 5.8

# incumbent replica
ranks = np.argsort(np.argsort(X[:, :, 3], axis=1), axis=1).astype(float)
score(ranks - ranks.mean(1, keepdims=True), "incumbent replica (rank f03)")

slow = b01 * f01 + b03 * f03 + bp * p
print("--- slow signals only, unit gross each day ---")
score(slow * 1e3, "slow raw")
for hl in (1, 2, 3, 5, 8, 13):
    score(ema_panel(slow, hl) * 1e3, "slow EMA hl=%d" % hl)
print("--- per-signal EMA (different half-lives) ---")
for h1, h3, hp in ((2, 2, 2), (3, 2, 3), (5, 2, 5), (5, 1, 3), (3, 1, 3), (8, 3, 8)):
    s = b01 * ema_panel(f01, h1) + b03 * ema_panel(f03, h3) + bp * ema_panel(p, hp)
    score(s * 1e3, "slow EMA f01=%d f03=%d p=%d" % (h1, h3, hp))
print("--- all four signals raw linear (f05 raw value), unit gross ---")
score((slow + b05 * f05) * 1e3, "slow raw + f05 raw")
for hl in (2, 3, 5):
    score((ema_panel(slow, hl) + b05 * f05) * 1e3, "slow EMA hl=%d + f05 raw" % hl)
    score((ema_panel(slow, hl) + b05 * f05 * burst[:, None]) * 1e3, "slow EMA hl=%d + f05 burst only" % hl)
np.save("slow.npy", slow)
