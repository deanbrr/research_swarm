"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Single-asset control problem in normalised units:
   maximise  E[ a_t x_t - x_t^2/2 - c |x_t - x_{t-1}| ],   a_t AR(1), unit variance, persistence phi,
   c = cost per unit turnover / cross-sectional sd of the daily expected return.
Solve by value iteration, then compare on a simulated path: optimal policy vs best EMA vs best constant band.
Ratio reported: R/sqrt(V) relative to the frictionless a_t = x_t (this is the Sharpe relative to zero-cost)."""
import numpy as np
from scipy.stats import norm

def solve(phi, c, na=61, nx=241, amax=3.6, xmax=3.6, beta=0.995, iters=3000):
    ag = np.linspace(-amax, amax, na); xg = np.linspace(-xmax, xmax, nx)
    s = np.sqrt(1 - phi * phi); da = ag[1] - ag[0]
    # Tauchen transition
    P = np.empty((na, na))
    for i, a in enumerate(ag):
        m = phi * a
        cdf_hi = norm.cdf((ag + da / 2 - m) / s); cdf_lo = norm.cdf((ag - da / 2 - m) / s)
        p = cdf_hi - cdf_lo; p[0] = cdf_hi[0]; p[-1] = 1 - cdf_lo[-1]; P[i] = p
    # V[a, xprev]; choose x: reward a x - x^2/2 - c|x - xprev| + beta * EV[a, x]
    V = np.zeros((na, nx))
    cost = c * np.abs(xg[None, :] - xg[:, None])      # [xprev, x]
    for it in range(iters):
        EV = P @ V                                   # [a, x] expected continuation given current a and chosen x
        W = ag[:, None] * xg[None, :] - 0.5 * xg[None, :] ** 2 + beta * EV   # [a, x]
        # for each a, each xprev: max_x W[a,x] - cost[xprev,x]
        Vn = np.empty_like(V); pol = np.empty((na, nx), dtype=int)
        for i in range(na):
            M = W[i][None, :] - cost
            pol[i] = M.argmax(1); Vn[i] = M[np.arange(nx), pol[i]]
        if np.abs(Vn - V).max() < 1e-7:
            V = Vn; break
        V = Vn
    # band edges: for each a, lower edge = policy from far below, upper = policy from far above
    lo = xg[pol[:, 0]]; hi = xg[pol[:, -1]]
    return ag, xg, lo, hi

def simulate(phi, c, lo_f, hi_f, n=400000, seed=1):
    rng = np.random.default_rng(seed)
    a = np.empty(n); a[0] = rng.standard_normal(); e = rng.standard_normal(n) * np.sqrt(1 - phi * phi)
    for t in range(1, n): a[t] = phi * a[t - 1] + e[t]
    return a

def stats(a, x, c):
    dx = np.abs(np.diff(np.r_[0, x]))
    net = a * x - c * dx
    R = net.mean(); V = (x * x).mean()
    return R / np.sqrt(V), dx.mean() / np.abs(x).mean(), R, V

for phi, c in ((0.94, 0.75), (0.94, 0.60), (0.90, 0.75), (0.95, 0.75), (0.94, 1.0)):
    ag, xg, lo, hi = solve(phi, c)
    a = simulate(phi, c, None, None)
    n = len(a)
    # optimal policy
    x = np.empty(n); xp = 0.0
    L = np.interp(a, ag, lo); H = np.interp(a, ag, hi)
    for t in range(n):
        xp = min(max(xp, L[t]), H[t]); x[t] = xp
    s_opt = stats(a, x, c)
    s_free = np.sqrt((a * a).mean())          # frictionless R/sqrt(V) with x=a, c=0  -> sd(a)=1
    s_raw = stats(a, a.copy(), c)
    # best EMA
    best_e = None
    for hl in (0.5, 1, 1.5, 2, 3, 4, 6, 8):
        al = 1 - 0.5 ** (1 / hl); xe = np.empty(n); xe[0] = a[0] * al
        for t in range(1, n): xe[t] = xe[t - 1] + al * (a[t] - xe[t - 1])
        st = stats(a, xe, c)
        if best_e is None or st[0] > best_e[1][0]: best_e = (hl, st)
    # best constant band around k*a
    best_b = None
    for k in (0.6, 0.8, 1.0):
        for dl in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
            xb = np.empty(n); xp = 0.0
            for t in range(n):
                tg = k * a[t]; xp = min(max(xp, tg - dl), tg + dl); xb[t] = xp
            st = stats(a, xb, c)
            if best_b is None or st[0] > best_b[2][0]: best_b = (k, dl, st)
    print("phi=%.2f c=%.2f | frictionless 1.000 | raw %.3f | best EMA (hl=%.1f) %.3f | best const band (k=%.1f, d=%.1f) %.3f | DP-optimal %.3f (turnover/gross %.3f)" % (
        phi, c, s_raw[0] / s_free, best_e[0], best_e[1][0] / s_free, best_b[0], best_b[1], best_b[2][0] / s_free, s_opt[0] / s_free, s_opt[1]))
    if (phi, c) == (0.94, 0.75):
        print("   optimal band edges at a = -2,-1,0,1,2: lower %s upper %s" % (
            np.round(np.interp([-2, -1, 0, 1, 2], ag, lo), 2), np.round(np.interp([-2, -1, 0, 1, 2], ag, hi), 2)))
