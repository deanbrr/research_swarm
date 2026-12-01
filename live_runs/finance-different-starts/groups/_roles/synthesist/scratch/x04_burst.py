"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Burst-day handling variants; lumpiness of burst-day P&L; vol scaling; base gross level."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True)
ivol = Rm.std(0); rv = ivol / ivol.mean()

def norm(w, cap=1.0):
    w = w - w.mean(); g = np.abs(w).sum()
    return w / g * cap if g > cap else w

def run(W, label="", ret_parts=False):
    prev = np.zeros(N); net = np.empty(T); gro = np.empty(T); to = np.empty(T); gex = np.empty(T)
    for t in range(T):
        w = norm(W[t]); gro[t] = (w * R[t]).sum(); to[t] = np.abs(w - prev).sum()
        net[t] = gro[t] - 0.001 * to[t]; gex[t] = np.abs(w).sum(); prev = w
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    if label:
        print("%-58s net %6.2f gross %6.2f to %.3f act %.2f | g %5.1f c %4.1f sd %5.1f bp" % (
            label, sh(net), sh(gro), to.mean(), (gex >= 0.5).mean(), gro.mean()*1e4, 0.001*to.mean()*1e4, net.std()*1e4))
    return (sh(net), net, gro, to) if ret_parts else sh(net)

def dm(a): return a - a.mean(1, keepdims=True)
def unit(A):
    A = dm(A); return A / np.abs(A).sum(1, keepdims=True)
def ema_panel(A, hl):
    if hl <= 0: return A.copy()
    a = 1 - 0.5 ** (1.0 / hl); out = np.empty_like(A); out[0] = A[0]
    for t in range(1, len(A)): out[t] = out[t-1] + a * (A[t] - out[t-1])
    return out
def soft(a, k): return np.sign(a) * np.maximum(np.abs(a) - k, 0)

f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
b01, b03, b05, bp = 10.8, 5.1, 4.7, 5.8
slow = b01 * f01 + b03 * f03 + bp * p
S2 = ema_panel(slow, 2)
base = unit(S2)                       # unit-gross slow book
mu5 = b05 * f05                        # f05 expected return, bp

print("--- reference ---")
s, net, gro, to = run(base, "slow EMA2 only", True)
W = np.where(burst[:, None], S2 + mu5, S2)
s, net, gro, to = run(W * 1e3, "slow EMA2 + f05 on burst days (proportional blend)", True)
nb = np.roll(burst, 1); nb[0] = False
print("   burst days: mean net %.1f bp, sd %.1f | day after: mean %.1f sd %.1f | other: mean %.1f sd %.1f" % (
    net[burst].mean()*1e4, net[burst].std()*1e4, net[nb & ~burst].mean()*1e4, net[nb & ~burst].std()*1e4,
    net[~burst & ~nb].mean()*1e4, net[~burst & ~nb].std()*1e4))
print("   turnover on burst days %.2f, on day after %.2f, other %.3f" % (to[burst].mean(), to[nb & ~burst].mean(), to[~burst & ~nb].mean()))

print("--- overlay weight k on burst days: w = S2 + k*mu5 ---")
for k in (0.15, 0.25, 0.4, 0.6, 1.0, 2.0):
    run(np.where(burst[:, None], S2 + k * mu5, S2) * 1e3, "blend k=%.2f" % k)
print("--- soft threshold kappa (bp) on the f05 leg ---")
for kap in (10, 20, 30, 40):
    for k in (0.4, 1.0):
        run(np.where(burst[:, None], S2 + k * soft(mu5, kap), S2) * 1e3, "soft kappa=%d k=%.1f" % (kap, k))
print("--- base book at reduced gross g0, burst overlay fills to the cap ---")
for g0 in (1.0, 0.85, 0.7, 0.55):
    Wb = base * g0
    # burst day: keep base at g0, add f05 leg scaled so that the total is ~unit gross (cap handles the rest)
    f5u = unit(np.where(burst[:, None], mu5, 1e-9 * np.random.default_rng(0).standard_normal((T, N))))
    for x in (0.5, 0.9, 1.5):
        Wx = np.where(burst[:, None], Wb + x * f5u, Wb)
        run(Wx, "base gross %.2f + overlay x=%.1f" % (g0, x))
print("--- vol scaling of the slow book: w ~ s * rv^a ---")
for a in (-1.0, -0.5, 0.0, 0.5, 1.0):
    run(np.where(burst[:, None], S2 + mu5, S2) * rv[None, :] ** a * 1e3, "weights x relvol^%+.1f" % a)
