"""Scalar trading-control problem behind the synthesist's round-1 conjecture on the trading rule.

A MODEL computation: it reads no data file and produces no score of any candidate.

One asset, normalised units:
    forecast a_t : AR(1), unit variance, persistence phi          (the moving target)
    position x_t : chosen each day                                 (the stock)
    reward       : a_t*x_t - x_t^2/2 - c*|x_t - x_{t-1}|           (mean-variance reward minus proportional cost)
    c            : cost per unit of turnover / cross-sectional sd of the daily forecast
The reward is homogeneous: scaling the risk aversion only rescales x, so one policy shape serves every risk aversion.
Solved by value iteration on a grid; then, on one simulated path of the same AR(1), compared with
    untreated : x_t = a_t                (track the target fully)
    best EMA  : x_t = EMA of a_t, best half-life of a grid
    best band : stay inside [k*a_t - h, k*a_t + h], move to the nearest edge otherwise, best (k, h) of a grid
The figure of merit is  mean(net reward) / sqrt(mean(x^2)),  as a fraction of its zero-cost value (x_t = a_t, c = 0).
Run:  uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/_roles/synthesist/leap2_scalar_control.py
"""
import numpy as np
from scipy.stats import norm


def solve(phi, c, na=61, nx=241, amax=3.6, xmax=3.6, beta=0.995, iters=4000):
    ag = np.linspace(-amax, amax, na)
    xg = np.linspace(-xmax, xmax, nx)
    s = np.sqrt(1 - phi * phi)
    da = ag[1] - ag[0]
    P = np.empty((na, na))
    for i, a in enumerate(ag):
        m = phi * a
        hi = norm.cdf((ag + da / 2 - m) / s)
        lo = norm.cdf((ag - da / 2 - m) / s)
        p = hi - lo
        p[0] = hi[0]
        p[-1] = 1 - lo[-1]
        P[i] = p
    V = np.zeros((na, nx))
    cost = c * np.abs(xg[None, :] - xg[:, None])
    pol = np.zeros((na, nx), dtype=int)
    for _ in range(iters):
        W = ag[:, None] * xg[None, :] - 0.5 * xg[None, :] ** 2 + beta * (P @ V)
        Vn = np.empty_like(V)
        for i in range(na):
            M = W[i][None, :] - cost
            pol[i] = M.argmax(1)
            Vn[i] = M[np.arange(nx), pol[i]]
        done = np.abs(Vn - V).max() < 1e-7
        V = Vn
        if done:
            break
    return ag, xg[pol[:, 0]], xg[pol[:, -1]]


def path(phi, n=400000, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n) * np.sqrt(1 - phi * phi)
    a = np.empty(n)
    a[0] = rng.standard_normal()
    for t in range(1, n):
        a[t] = phi * a[t - 1] + e[t]
    return a


def merit(a, x, c):
    dx = np.abs(np.diff(np.r_[0.0, x]))
    return (a * x - c * dx).mean() / np.sqrt((x * x).mean()), dx.mean() / np.abs(x).mean()


def main():
    print("scalar trading-control problem: fraction of the zero-cost figure of merit that each rule keeps")
    print("columns: phi, c, untreated, best EMA (half-life), best constant band (centre k, half-width h), optimal policy, turnover/gross of the optimal policy")
    for phi, c in ((0.94, 0.75), (0.94, 0.50), (0.94, 1.00), (0.90, 0.75), (0.96, 0.75)):
        ag, lo, hi = solve(phi, c)
        a = path(phi)
        n = len(a)
        free = np.sqrt((a * a).mean())
        L = np.interp(a, ag, lo)
        H = np.interp(a, ag, hi)
        x = np.empty(n)
        xp = 0.0
        for t in range(n):
            xp = min(max(xp, L[t]), H[t])
            x[t] = xp
        opt, opt_to = merit(a, x, c)
        raw, _ = merit(a, a.copy(), c)
        best_e = (None, -1.0)
        for hl in (0.5, 1, 1.5, 2, 3, 4, 6, 8):
            al = 1 - 0.5 ** (1 / hl)
            xe = np.empty(n)
            xe[0] = al * a[0]
            for t in range(1, n):
                xe[t] = xe[t - 1] + al * (a[t] - xe[t - 1])
            v = merit(a, xe, c)[0]
            if v > best_e[1]:
                best_e = (hl, v)
        best_b = (None, None, -1.0)
        for k in (0.9, 1.0):
            for h in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
                xb = np.empty(n)
                xp = 0.0
                for t in range(n):
                    tg = k * a[t]
                    xp = min(max(xp, tg - h), tg + h)
                    xb[t] = xp
                v = merit(a, xb, c)[0]
                if v > best_b[2]:
                    best_b = (k, h, v)
        print("phi=%.2f c=%.2f untreated=%.3f best_EMA=%.3f (half-life %.1f) best_band=%.3f (k=%.1f, h=%.2f) optimal=%.3f turnover_per_gross=%.3f" % (
            phi, c, raw / free, best_e[1] / free, best_e[0], best_b[2] / free, best_b[0], best_b[1], opt / free, opt_to))
        e = np.interp([0.0, 1.0, 2.0], ag, lo), np.interp([0.0, 1.0, 2.0], ag, hi)
        print("   optimal no-trade interval at forecast a=0: [%+.2f, %+.2f]  a=1: [%+.2f, %+.2f]  a=2: [%+.2f, %+.2f]" % (
            e[0][0], e[1][0], e[0][1], e[1][1], e[0][2], e[1][2]))
        print("   gain of the optimal policy over the best EMA: %+.1f%% ; over the best constant band: %+.1f%%" % (
            100 * (opt / best_e[1] - 1), 100 * (opt / best_b[2] - 1)))


if __name__ == "__main__":
    main()
