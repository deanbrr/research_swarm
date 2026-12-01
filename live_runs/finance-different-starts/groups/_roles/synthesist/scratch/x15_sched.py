"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Fixed-scale book with a per-asset band; does ordinary-day f05 help (a) inside the band target, (b) as a scheduler of
trades the band would make anyway (execute only if today's f05 does not oppose the trade, else wait)?"""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
def dm(a): return a - a.mean(1, keepdims=True)
def ema_panel(A, hl):
    if hl <= 0: return A.copy()
    a = 1 - 0.5 ** (1.0 / hl); out = np.empty_like(A); out[0] = A[0]
    for t in range(1, len(A)): out[t] = out[t-1] + a * (A[t] - out[t-1])
    return out
f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
slow = 10.8 * f01 + 5.1 * f03 + 5.8 * p
mu5 = 4.7 * f05
sdS = slow.std(1).mean()

def run(label, hl=1, g0=0.7, band_sd=0.0, shrink=1.0, f5_ord=0.0, sched=0.0, k5=1.0, maxwait=1):
    S = ema_panel(slow, hl); sc = np.abs(S).sum(1).mean() / g0
    w = np.zeros(N); prev = np.zeros(N); wait = np.zeros(N, int)
    net = np.empty(T); gro = np.empty(T); to = np.empty(T); gex = np.empty(T)
    delta = band_sd * sdS / sc
    for t in range(T):
        tg = shrink * S[t] / sc + (0 if burst[t] else f5_ord * mu5[t] / sc)
        dlt = tg - w
        move = np.sign(dlt) * np.maximum(np.abs(dlt) - delta, 0.0)
        if sched > 0 and not burst[t]:
            # postpone a triggered trade when today's f05 opposes it by more than `sched` (in f05 units), at most maxwait days
            opp = (np.sign(move) * f05[t] < -sched) & (move != 0) & (wait < maxwait)
            wait = np.where(opp, wait + 1, 0)
            move = np.where(opp, 0.0, move)
        w = w + move
        out = w + (k5 * mu5[t] / sc if burst[t] else 0)
        out = out - out.mean(); g = np.abs(out).sum()
        if g > 1: out = out / g
        gro[t] = (out * R[t]).sum(); to[t] = np.abs(out - prev).sum(); net[t] = gro[t] - 0.001 * to[t]; gex[t] = np.abs(out).sum(); prev = out
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    print("%-64s net %6.3f gross %6.2f to %.3f act %.2f" % (label, sh(net), sh(gro), to.mean(), (gex >= 0.5).mean()))

run("EMA2, no band (fixed scale 0.7)", hl=2)
run("EMA1, no band", hl=1)
for bs in (0.2, 0.3, 0.4):
    run("raw target, band %.1f sd" % bs, hl=0, band_sd=bs)
    run("raw target x0.93, band %.1f sd" % bs, hl=0, band_sd=bs, shrink=0.93)
    run("EMA1 target, band %.1f sd" % bs, hl=1, band_sd=bs)
print("--- ordinary-day f05 inside the band target ---")
for f in (0.25, 0.5, 1.0):
    run("raw target + %.2f x f05 (ordinary days), band 0.3 sd" % f, hl=0, band_sd=0.3, f5_ord=f)
print("--- f05 as scheduler of triggered trades ---")
for s in (0.0001, 0.5, 1.0):
    for mw in (1, 2):
        run("raw target, band 0.3 sd, postpone if f05 opposes by > %.1f, wait<=%d" % (s, mw), hl=0, band_sd=0.3, sched=s, maxwait=mw)
