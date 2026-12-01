"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Unified rule: one target per day (fixed-scale forecast, burst days included, capped at gross 1), one band on it.
Compare with band-on-slow + overlay; asset-specific band widths (cost per unit of risk); Sharpe-rule sizing 1/(1+s^2)."""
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
f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
slow = 10.8 * f01 + 5.1 * f03 + 5.8 * p; mu5 = 4.7 * f05
sdS = slow.std(1).mean()
sh = lambda x: x.mean() / x.std() * np.sqrt(252)

def run(label, hl=1, g0=0.7, band_sd=0.3, unified=False, k5=1.0, volband=0.0, volpow=0.0, srule=False, sig_idio=186.0, ret=False):
    S = ema_panel(slow, hl) * rv[None, :] ** volpow
    sc = np.abs(S).sum(1).mean() / g0
    delta = band_sd * sdS / sc * rv ** (-volband)       # wider band (in weight) for low-vol names if volband>0
    w = np.zeros(N); prev = np.zeros(N); net = np.empty(T); gro = np.empty(T); to = np.empty(T); gex = np.empty(T)
    for t in range(T):
        fc = S[t] + (k5 * mu5[t] * rv ** volpow if burst[t] else 0.0)       # forecast in bp
        if srule:
            # Sharpe-rule: divide by (1 + s_t^2), s_t^2 = sum (mu_i/sigma_i)^2 with the raw forecast (uses all of f05 on burst days)
            full = slow[t] + (mu5[t] if burst[t] else 0.0)
            s2 = ((full / (sig_idio * rv)) ** 2).sum()
            fc = fc / (1 + s2) * (1 + 0.2)                                    # 0.2 ~ ordinary-day s^2, keeps the ordinary scale
        tg = fc / sc
        tg = tg - tg.mean(); g = np.abs(tg).sum()
        if g > 1: tg = tg / g
        if unified:
            dlt = tg - w; w = w + np.sign(dlt) * np.maximum(np.abs(dlt) - delta, 0.0); out = w.copy()
        else:
            ts = S[t] / sc; dlt = ts - w; w = w + np.sign(dlt) * np.maximum(np.abs(dlt) - delta, 0.0)
            out = w + (k5 * mu5[t] * rv ** volpow / sc if burst[t] else 0.0)
        out = out - out.mean(); g = np.abs(out).sum()
        if g > 1: out = out / g
        gro[t] = (out * R[t]).sum(); to[t] = np.abs(out - prev).sum(); net[t] = gro[t] - 0.001 * to[t]; gex[t] = np.abs(out).sum(); prev = out
    print("%-66s net %6.3f gross %6.2f to %.3f act %.2f mean gross %.2f" % (label, sh(net), sh(gro), to.mean(), (gex >= 0.5).mean(), gex.mean()))
    return net if ret else None

run("band on slow (EMA1, 0.3 sd) + overlay, fixed scale 0.7")
run("unified band (EMA1, 0.3 sd), fixed scale 0.7", unified=True)
for bs in (0.2, 0.25, 0.35, 0.4):
    run("unified band %.2f sd" % bs, unified=True, band_sd=bs)
run("unified band 0.3, raw target (no EMA)", unified=True, hl=0)
run("unified band 0.3, k5=0.6", unified=True, k5=0.6)
run("unified band 0.3, k5=1.5", unified=True, k5=1.5)
for g0 in (0.6, 0.8, 0.9):
    run("unified band 0.3, g0=%.1f" % g0, unified=True, g0=g0)
run("unified band 0.3, band wider for low-vol names (pow 1)", unified=True, volband=1.0)
run("unified band 0.3, weights x relvol^-0.5", unified=True, volpow=-0.5)
run("unified band 0.3, weights x relvol^-1", unified=True, volpow=-1.0)
print("--- Sharpe-rule sizing: forecast / (1 + s_t^2) with no cap needed ---")
for g0 in (0.6, 0.7, 0.8):
    run("Sharpe-rule, unified band 0.3, g0=%.1f" % g0, unified=True, srule=True, g0=g0)
run("Sharpe-rule, unified band 0.3, g0=0.7, vol^-0.5", unified=True, srule=True, volpow=-0.5)
