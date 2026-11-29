"""Descriptive components for two conjectures (time allocation of gross exposure; f05 as trade timer).
Public dev file only. Mean gross returns in bp and turnover of illustrative books; these are NOT evaluator scores
and no net Sharpe is computed here. Coefficients are fitted on days 0-749 and all statistics are on days 750-1499."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
prod = X[:, :, 7] * X[:, :, 10]; prod = prod - prod.mean(1, keepdims=True)
H = 750
def fit(cols):
    A = np.stack(cols, 2); b = np.linalg.lstsq(A[:H].reshape(-1, A.shape[2]), Rd[:H].reshape(-1), rcond=None)[0]
    return A @ b, b
burst = X[:, :, 5].std(1) > 3
te = np.arange(T) >= H
def book(a):
    a = a - a.mean(1, keepdims=True); return a / np.abs(a).sum(1, keepdims=True)
def desc(name, w, m):
    g = (w * R).sum(1)[m] * 1e4
    print(f"  {name:<34s} days {m.sum():4d}  mean gross {g.mean():6.2f} bp  std {g.std(ddof=1):6.2f} bp  mean/std^2 {g.mean()/g.var(ddof=1)*100:6.3f} (x1e-2 per bp)")
    return g.mean(), g.std(ddof=1)
print("A. TIME ALLOCATION. Gross-1 book proportional to a linear forecast (fit days 0-749), same-row gross return on days 750-1499")
a_slow, b1 = fit([Xd[:, :, 1], Xd[:, :, 3], prod]); a_all, b2 = fit([Xd[:, :, 1], Xd[:, :, 3], prod, Xd[:, :, 5]])
print("  coefficients bp/unit slow (f01,f03,f07*f10):", np.round(b1 * 1e4, 2), "| all (+ raw f05):", np.round(b2 * 1e4, 2))
ws, wa = book(a_slow), book(a_all)
mo, so = desc("slow book, ordinary days", ws, te & ~burst)
desc("slow book, burst days", ws, te & burst)
desc("all-signal book, ordinary days", wa, te & ~burst)
mb, sb = desc("all-signal book, burst days", wa, te & burst)
print(f"  burst days in 750-1499: {(te & burst).sum()} of 750")
print(f"  turnover sum|w_t - w_t-1|: slow book {np.abs(np.diff(ws[H:], axis=0)).sum(1).mean():.3f}; all-signal book {np.abs(np.diff(wa[H:], axis=0)).sum(1).mean():.3f}")
# L1 distance between ordinary slow book at gross g and burst-day all-signal book at gross 1
idx = np.where(te & burst)[0]
for g in (1.0, 0.5):
    din = np.mean([np.abs(wa[t] - g * ws[t - 1]).sum() for t in idx]); dout = np.mean([np.abs(g * ws[t + 1] - wa[t]).sum() for t in idx if t + 1 < T])
    dov = np.mean([np.abs((g * ws[t] + (1 - g) * book(Xd[t:t+1, :, 5])[0]) - g * ws[t - 1]).sum() for t in idx]) if g < 1 else float('nan')
    print(f"  ordinary gross {g}: mean L1 distance into the burst book {din:.3f}, back out {dout:.3f}; overlay (g*slow + (1-g)*f05 book) entry distance {dov:.3f}")
print("B. f05 AS A TRADE TIMER on ordinary days (days 750-1499, burst days excluded from the statistics)")
print("  slow target s_t = gross-1 book on the slow forecast. Rule FULL: hold s_t. Rule LAZY(q): trade asset i toward s_t only if its gap exceeds q.")
print("  Rule TIMED(q): as LAZY(q), but a trade against today's sign of day-demeaned f05 is deferred unless the gap exceeds 3q.")
f5 = Xd[:, :, 5]
def run(q, timed):
    h = np.zeros(N); G = []; TO = []; AL = []
    for t in range(H, T):
        gap = ws[t] - h
        tr = np.where(np.abs(gap) > q, gap - np.sign(gap) * q, 0.0)   # move to the nearest band edge
        if timed:
            against = np.sign(tr) * np.sign(f5[t]) < 0
            tr = np.where(against & (np.abs(gap) <= 3 * q), 0.0, tr)
        h = h + tr; h = h - h.mean()
        G.append((h * R[t]).sum() * 1e4); TO.append(np.abs(tr).sum()); AL.append((tr * f5[t]).sum())
    G, TO = np.array(G), np.array(TO); m = ~burst[H:]
    return G[m].mean(), G[m].std(ddof=1), TO[m].mean(), np.abs(h).sum()
g0 = (ws * R).sum(1)[te & ~burst] * 1e4
print(f"  FULL            mean gross {g0.mean():6.2f} bp  std {g0.std(ddof=1):6.2f}  turnover {np.abs(np.diff(ws[H:], axis=0)).sum(1).mean():.3f}")
for q in (0.002, 0.004, 0.006, 0.008):
    a = run(q, False); b = run(q, True)
    print(f"  q={q:.3f} LAZY  mean gross {a[0]:6.2f} bp  std {a[1]:6.2f}  turnover {a[2]:.3f}  gross-minus-10bp*turnover {a[0]-10*a[2]:6.2f} | TIMED mean gross {b[0]:6.2f} bp  std {b[1]:6.2f}  turnover {b[2]:.3f}  gross-minus-10bp*turnover {b[0]-10*b[2]:6.2f}")
print("  control for TIMED: same rule with f05 of a random other day (seed 0) in place of today's f05, q=0.004")
rng = np.random.default_rng(0); f5_true = f5.copy(); f5 = f5_true[rng.permutation(T)]
b = run(0.004, True); print(f"  q=0.004 TIMED-PLACEBO mean gross {b[0]:6.2f} bp  std {b[1]:6.2f}  turnover {b[2]:.3f}  gross-minus-10bp*turnover {b[0]-10*b[2]:6.2f}")
