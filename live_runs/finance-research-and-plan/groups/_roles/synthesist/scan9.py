"""Sizing of one idea: hold the ordinary-day book at half size and the burst-day book at full size (the objective is scale-free, the
limits are not). Public dev file only. Coefficients fitted on days 0-749; daily series simulated on days 750-1499 with the problem's
cost rule (10 bp per unit of sum|w_t - w_t-1|). Means and standard deviations in bp are DESCRIPTIVE; this is not an evaluator score."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape; H = 750
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
prod = X[:, :, 7] * X[:, :, 10]; prod = prod - prod.mean(1, keepdims=True)
def fc(cols):
    A = np.stack(cols, 2); b = np.linalg.lstsq(A[:H].reshape(-1, A.shape[2]), Rd[:H].reshape(-1), rcond=None)[0]; return A @ b
def book(a):
    a = a - a.mean(1, keepdims=True); return a / np.abs(a).sum(1, keepdims=True)
ws = book(fc([Xd[:, :, 1], Xd[:, :, 3], prod])); wa = book(fc([Xd[:, :, 1], Xd[:, :, 3], prod, Xd[:, :, 5]]))
burst = X[:, :, 5].std(1) > 3
def sim(g_ord, use_burst):
    prev = np.zeros(N); net = []; to = []; gr = []
    for t in range(H, T):
        w = wa[t] if (burst[t] and use_burst) else g_ord * ws[t]
        turn = np.abs(w - prev).sum(); g = (w * R[t]).sum()
        net.append(g - 0.0010 * turn); to.append(turn); gr.append(np.abs(w).sum()); prev = w
    net = np.array(net) * 1e4; b = burst[H:]
    return net, np.array(to), np.array(gr), b
for name, g, ub in (("slow book only, gross 1 every day", 1.0, False), ("gross 1 every day, all-signal book on burst days", 1.0, True),
                    ("gross 0.51 on ordinary days, all-signal book at gross 1 on burst days", 0.51, True)):
    net, to, gr, b = sim(g, ub)
    print(f"{name}: daily net mean {net.mean():.2f} bp, std {net.std(ddof=1):.2f} bp; ordinary days mean {net[~b].mean():.2f} std {net[~b].std(ddof=1):.2f}; burst days mean {net[b].mean():.2f} std {net[b].std(ddof=1):.2f}; mean turnover {to.mean():.3f}; share of days with gross >= 0.5: {(gr >= 0.5).mean():.3f}")
print("standard error of a mean over 750 days at std 38 bp: about 1.39 bp; over 41 burst days at std 36 bp: about 5.6 bp")
