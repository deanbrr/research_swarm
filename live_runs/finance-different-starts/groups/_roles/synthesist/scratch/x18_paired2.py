"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Paired comparison, causal constants (expanding means of past days only), same forecast everywhere:
 A  = daily gross 1, EMA2 slow book + one-day burst overlay           (the construction a line would build first)
 B1 = fixed scale (ordinary gross 0.7), EMA2 + overlay
 B2 = fixed scale 0.7, ONE band (0.3 sd) on the whole target incl. burst days
 C  = daily gross 1, band on slow book + overlay                      (band without the sizing change)
Only relative differences are meaningful."""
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
slow = 10.8 * f01 + 5.1 * f03 + 5.8 * p; mu5 = 4.7 * f05
sh = lambda x: x.mean() / x.std() * np.sqrt(252)
def expmean(x): return np.r_[x[0], np.cumsum(x)[:-1] / np.arange(1, len(x))]

def book(fixed, band_sd, unified, hl, g0=0.7):
    S = ema_panel(slow, hl); disp = np.abs(S).sum(1); em = expmean(disp); esd = expmean(slow.std(1))
    w = np.zeros(N); prev = np.zeros(N); net = np.empty(T); to = np.empty(T); gex = np.empty(T)
    for t in range(T):
        sc = em[t] / g0 if fixed else disp[t]
        h = band_sd * esd[t] / (em[t] / (g0 if fixed else 1.0))
        if unified:
            tg = (S[t] + (mu5[t] if burst[t] else 0.0)) / sc; tg = tg - tg.mean(); g = np.abs(tg).sum()
            if g > 1: tg = tg / g
            dlt = tg - w; w = w + np.sign(dlt) * np.maximum(np.abs(dlt) - h, 0.0); out = w.copy()
        else:
            ts = S[t] / sc
            if band_sd > 0:
                dlt = ts - w; w = w + np.sign(dlt) * np.maximum(np.abs(dlt) - h, 0.0)
            else:
                w = ts
            out = w + (mu5[t] / sc if burst[t] else 0.0)
        out = out - out.mean(); g = np.abs(out).sum()
        if g > 1: out = out / g
        net[t] = (out * R[t]).sum() - 0.001 * np.abs(out - prev).sum(); to[t] = np.abs(out - prev).sum(); gex[t] = np.abs(out).sum(); prev = out
    return net, to, gex

def paired(a, b, nboot=3000, block=5, seed=0):
    rng = np.random.default_rng(seed); n = len(a); nb = n // block
    idx0 = np.arange(nb * block).reshape(nb, block); diffs = np.empty(nboot)
    for i in range(nboot):
        pick = idx0[rng.integers(0, nb, nb)].ravel(); diffs[i] = sh(b[pick]) - sh(a[pick])
    return sh(b) - sh(a), diffs.std()

A, tA, gA = book(False, 0.0, False, 2)
B1, t1, g1 = book(True, 0.0, False, 2)
B2, t2, g2 = book(True, 0.3, True, 1)
C, tC, gC = book(False, 0.3, False, 1)
D, tD, gD = book(False, 0.3, True, 1)
lines = []
for nm, (x, t, g) in (("A  gross1 EMA2+overlay", (A, tA, gA)), ("B1 fixed0.7 EMA2+overlay", (B1, t1, g1)), ("C  gross1 band-slow+overlay", (C, tC, gC)),
                      ("D  gross1 one band incl bursts", (D, tD, gD)), ("B2 fixed0.7 one band incl bursts", (B2, t2, g2))):
    lines.append("%-34s turnover %.3f active_fraction %.2f mean_gross %.2f" % (nm, t.mean(), (g >= 0.5).mean(), g.mean()))
for nm, a, b in (("B1 vs A  (sizing only)", A, B1), ("C  vs A  (band on slow only)", A, C), ("D  vs C  (unifying the band over bursts)", C, D),
                 ("D  vs A  (band, all of it)", A, D), ("B2 vs D  (sizing on top of the band)", D, B2), ("B2 vs A  (both)", A, B2)):
    dS, se = paired(a, b)
    lines.append("%-40s relative gain %+5.1f%%  z(1500d) %4.1f  corr %.4f  halves %+5.1f%% %+5.1f%%  thirds %s  z(355d) %.1f" % (
        nm, 100 * dS / sh(a), dS / se, np.corrcoef(a, b)[0, 1],
        100 * (sh(b[:750]) - sh(a[:750])) / sh(a[:750]), 100 * (sh(b[750:]) - sh(a[750:])) / sh(a[750:]),
        " ".join("%+5.1f%%" % (100 * (sh(b[i:i + 500]) - sh(a[i:i + 500])) / sh(a[i:i + 500])) for i in (0, 500, 1000)),
        dS / se * np.sqrt(355 / 1500)))
print("\n".join(lines))
