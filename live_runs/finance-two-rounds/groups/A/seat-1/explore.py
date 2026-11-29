"""Local dev-only exploration of an adaptive book-selection rule (thinking, not evaluator scores).
usage: python explore.py <train.npz>"""
import sys
import numpy as np
z = np.load(sys.argv[1]); F0 = z["features"]; R = z["fwd_returns"]
T, N, K = F0.shape
def books(F):
    rk = np.argsort(np.argsort(F, axis=1), axis=1).astype(float)
    w = rk - rk.mean(1, keepdims=True)
    return w / np.abs(w).sum(1, keepdims=True)          # [T,N,K]
def own_net(B):
    g = np.einsum("tnk,tn->tk", B, R)
    d = np.abs(np.diff(B, axis=0, prepend=np.zeros((1, N, K)))).sum(1)
    return g, d, g - 0.001 * d
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
def simulate(W_):
    Wn = W_ - W_.mean(1, keepdims=True); gs = np.abs(Wn).sum(1, keepdims=True)
    Wn = np.where(gs > 1, Wn / np.maximum(gs, 1e-12), Wn)
    g = (Wn * R).sum(1); to = np.abs(np.diff(Wn, axis=0, prepend=np.zeros((1, N)))).sum(1)
    return g - 0.001 * to, to
def adaptive(F, W, mode, minhist=40, fallback=3):
    B = books(F); g, d, net = own_net(B)
    out = np.zeros((T, N)); lead = np.full(T, -1)
    for t in range(T):
        if t < minhist:
            out[t] = B[t, :, fallback]; lead[t] = fallback; continue
        lo = max(0, t - W)
        gp = g[lo:t]; dp = d[lo:t]
        m_pos = gp.mean(0) - 0.001 * dp.mean(0); m_neg = -gp.mean(0) - 0.001 * dp.mean(0)
        sd = gp.std(0, ddof=1) / np.sqrt(t - lo)
        tp, tn = m_pos / sd, m_neg / sd
        if mode == "leader":
            j = int(np.argmax(np.maximum(tp, tn))); s = 1.0 if tp[j] >= tn[j] else -1.0
            out[t] = s * B[t, :, j]; lead[t] = j
        else:  # tstat-weighted blend of signed books, threshold thr
            thr = float(mode[1:])
            c = np.maximum(tp - thr, 0) - np.maximum(tn - thr, 0)
            if np.abs(c).sum() == 0:
                j = int(np.argmax(np.maximum(tp, tn))); c = np.zeros(K); c[j] = 1.0 if tp[j] >= tn[j] else -1.0
            w = B[t] @ c; out[t] = w / np.abs(w).sum(); lead[t] = int(np.argmax(np.abs(c)))
    return out, lead
B = books(F0); g, d, net = own_net(B)
print("A. single-feature rank books on dev (own simulation): gross bp/day, turnover, net bp/day, net Sharpe")
for j in range(K):
    print(f"BOOK f{j:02d}: gross {g[:,j].mean()*1e4:+.2f} to {d[:,j].mean():.3f} net {net[:,j].mean()*1e4:+.2f} sharpe {sh(net[:,j]):+.3f} ; net bp by fifth " + " ".join(f"{x.mean()*1e4:+.1f}" for x in np.array_split(net[:, j], 5)))
print("B. adaptive rules on unmodified dev: net Sharpe, turnover, days led by f01, thirds")
def report(tag, F, lo=0, hi=T):
    for W in (60, 120, 250):
        for mode in ("leader", "t0", "t1", "t2"):
            Wt, lead = adaptive(F, W, mode); n, to = simulate(Wt)
            print(f"{tag} W={W:3d} mode={mode:6s}: sharpe {sh(n[lo:hi]):+.3f} turnover {to[lo:hi].mean():.3f} f01-led {np.mean(lead[lo:hi]==1):.2f} f07-led {np.mean(lead[lo:hi]==7):.2f} | sharpe by 150-day block " + " ".join(f"{sh(x):+.1f}" for x in np.array_split(n[lo:hi], (hi - lo) // 150)))
report("DEV", F0)
print("C. stress test: from day 750 the f01 and f07 columns are swapped (predictive feature moves to another column); scores on days 750-1499")
F1 = F0.copy(); F1[750:, :, 1] = F0[750:, :, 7]; F1[750:, :, 7] = F0[750:, :, 1]
n1, _ = simulate(books(F1)[:, :, 1]); print(f"STRESS static f01 book days 750-1499: sharpe {sh(n1[750:]):+.3f}")
report("STRESS", F1, 750, T)
print("D. stress test 2: from day 750 the sign of f01 is flipped; scores on days 750-1499")
F2 = F0.copy(); F2[750:, :, 1] = -F0[750:, :, 1]
n2, _ = simulate(books(F2)[:, :, 1]); print(f"FLIP static f01 book days 750-1499: sharpe {sh(n2[750:]):+.3f}")
report("FLIP", F2, 750, T)
