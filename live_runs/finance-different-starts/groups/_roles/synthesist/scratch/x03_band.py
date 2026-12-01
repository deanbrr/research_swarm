"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Compares, on one fixed target book, three ways of turning it into trades:
  EMA of the target (partial adjustment), a per-asset no-trade band, and band + overlay on burst days."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape

def norm(w):
    w = w - w.mean()
    g = np.abs(w).sum()
    return w / g if g > 1 else w

def run(W, label=""):
    prev = np.zeros(N); net = np.empty(T); gro = np.empty(T); to = np.empty(T); gex = np.empty(T)
    for t in range(T):
        w = norm(W[t])
        gro[t] = (w * R[t]).sum(); to[t] = np.abs(w - prev).sum()
        net[t] = gro[t] - 0.001 * to[t]; gex[t] = np.abs(w).sum(); prev = w
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    if label:
        print("%-50s net %6.2f gross %6.2f turnover %.3f active %.2f | gross %5.1fbp cost %4.1fbp sd %5.1fbp" % (
            label, sh(net), sh(gro), to.mean(), (gex >= 0.5).mean(), gro.mean()*1e4, 0.001*to.mean()*1e4, net.std()*1e4))
    return sh(net), net

def dm(a): return a - a.mean(1, keepdims=True)
def unit(A):
    A = dm(A); return A / np.abs(A).sum(1, keepdims=True)
def ema_panel(A, hl):
    if hl <= 0: return A.copy()
    a = 1 - 0.5 ** (1.0 / hl); out = np.empty_like(A); out[0] = A[0]
    for t in range(1, len(A)): out[t] = out[t-1] + a * (A[t] - out[t-1])
    return out

f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
b01, b03, b05, bp = 10.8, 5.1, 4.7, 5.8
slow = b01 * f01 + b03 * f03 + bp * p          # expected return in bp (in-sample slopes: exploration only)
tgt = unit(slow)

def band_policy(tgt, delta, renorm=True):
    W = np.empty_like(tgt); w = np.zeros(N)
    for t in range(T):
        dlt = tgt[t] - w
        move = np.sign(dlt) * np.maximum(np.abs(dlt) - delta, 0.0)
        w = w + move
        if renorm:
            w = norm(w)
        W[t] = w
    return W

print("--- slow target: EMA vs band (band half-width in weight units; mean |w| = 0.025) ---")
for hl in (1, 2, 3):
    run(unit(ema_panel(slow, hl)), "EMA hl=%d" % hl)
for dl in (0.002, 0.004, 0.006, 0.008, 0.010, 0.013, 0.016, 0.020):
    run(band_policy(tgt, dl), "band delta=%.3f" % dl)
print("--- band applied to a lightly smoothed target ---")
for hl in (1, 2):
    for dl in (0.004, 0.006, 0.008):
        run(band_policy(unit(ema_panel(slow, hl)), dl), "EMA hl=%d then band delta=%.3f" % (hl, dl))
print("--- overscaled target (gross>1 target then cap) + band: lets extremes carry more ---")
for sc in (1.2, 1.5):
    for dl in (0.006, 0.010):
        run(band_policy(tgt * sc, dl), "band on %.1fx target delta=%.3f" % (sc, dl))
