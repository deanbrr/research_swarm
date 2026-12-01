"""Leakage tests of candidate 67efb38bd4ae (claim M000091). Seat skeptic.leakage.M000091.

Usage:
    python -I leak_tests.py <train.npz> <strategy.py> <evaluator series json of the same candidate on dev>

Everything is computed from the public dev file and the candidate file. Nothing printed here is a
score: Sharpe ratios are the evaluator's business. What is printed are equalities of weight
vectors and of daily series, counts, and measures of dependence in the dev data.
"""
import sys
import json
import importlib.util

import numpy as np


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ro(a):
    v = a.view()
    v.flags.writeable = False
    return v


def run_protocol(mod, F, R, days):
    """positions() exactly as the evaluator calls it: history truncated at the decision day."""
    out = {}
    for t in days:
        w = mod.positions(ro(F[: t + 1]), ro(R[:t]))
        out[t] = np.asarray(w, dtype=float).copy()
    return out


def evaluator_arithmetic(W, fwd):
    """PROBLEM.md, 'How a candidate is scored', steps 1-4. Returns daily net, gross exposure, turnover."""
    T, n = fwd.shape
    prev = np.zeros(n)
    net = np.zeros(T)
    gross_exp = np.zeros(T)
    turn = np.zeros(T)
    for t in range(T):
        w = W[t] - W[t].mean()
        g = np.abs(w).sum()
        if g > 1.0:
            w = w / g
        gross_ret = float(w @ fwd[t])
        to = float(np.abs(w - prev).sum())
        net[t] = gross_ret - 0.0010 * to
        gross_exp[t] = np.abs(w).sum()
        turn[t] = to
        prev = w
    return net, gross_exp, turn


def main():
    data_path, cand_path, series_path = sys.argv[1], sys.argv[2], sys.argv[3]
    z = np.load(data_path)
    F = z["features"].astype(np.float64)
    R = z["fwd_returns"].astype(np.float64)
    T, n, k = F.shape
    print("data: features %s fwd_returns %s; candidate file: %s" % (F.shape, R.shape, cand_path.replace("\\", "/").split("/")[-3:]))

    mod = load_module(cand_path, "cand_seq")
    names = sorted(x for x in vars(mod) if not x.startswith("__"))
    print()
    print("T1 module-level names of the candidate:", ", ".join(names))
    print("T1 has fit(): %s; mutable module-level objects (list/dict/set/ndarray): %s" % (
        hasattr(mod, "fit"),
        [x for x in names if isinstance(vars(mod)[x], (list, dict, set, np.ndarray))]))

    # ------------------------------------------------------------------ T2 replay against the evaluator
    Wd = run_protocol(mod, F, R, range(T))
    W = np.stack([Wd[t] for t in range(T)])
    net, gexp, turn = evaluator_arithmetic(W, R)
    ser = json.load(open(series_path))
    key = [x for x in ser if x != "unit_ids"]
    ev = np.asarray(ser[key[0]], dtype=float)
    print()
    print("T2 evaluator series file keys: %s; units: %d (first %s, last %s)" % (
        list(ser), len(ev), ser["unit_ids"][0], ser["unit_ids"][-1]))
    d = np.abs(net - ev)
    print("T2 replay with history truncated at the decision day, weights of day t booked against fwd_returns[t]:")
    print("T2   max |replayed daily net - evaluator daily net| over %d days = %.3e; days with a difference above 1e-12: %d" % (T, d.max(), int((d > 1e-12).sum())))
    print("T2   replayed mean turnover %.12f, mean gross exposure %.4f, share of days with gross >= 0.5: %.4f" % (turn.mean(), gexp.mean(), (gexp >= 0.5).mean()))
    # the same weights booked one day early or one day late: how far from the evaluator's series
    Wl = np.vstack([W[1:], W[-1:]])          # weights decided one day LATER than the day they are booked on (a peek)
    netl, _, _ = evaluator_arithmetic(Wl, R)
    We = np.vstack([np.zeros((1, n)), W[:-1]])   # weights decided one day EARLIER (stale)
    nete, _, _ = evaluator_arithmetic(We, R)
    print("T2   control, weights of day t+1 booked against fwd_returns[t] (a one-day peek): max |difference from the evaluator's series| = %.3e" % np.abs(netl - ev).max())
    print("T2   control, weights of day t-1 booked against fwd_returns[t] (one day stale):  max |difference from the evaluator's series| = %.3e" % np.abs(nete - ev).max())

    # ------------------------------------------------------------------ T3 statelessness
    mod2 = load_module(cand_path, "cand_shuffled")
    rng = np.random.default_rng(20261201)
    order = rng.permutation(T)
    worst = 0.0
    nbit = 0
    for t in order:
        w = np.asarray(mod2.positions(ro(F[: t + 1]), ro(R[:t])), dtype=float)
        worst = max(worst, float(np.abs(w - W[t]).max()))
        nbit += int(np.array_equal(w, W[t]))
    print()
    print("T3 statelessness: all %d days called in a random order in a fresh import, against the in-order run:" % T)
    print("T3   max |weight difference| = %.3e; days bitwise identical: %d of %d" % (worst, nbit, T))
    # returns_hist is ignored
    Rj = rng.normal(0.0, 0.05, size=R.shape)
    worst = 0.0
    for t in order[:300]:
        w = np.asarray(mod2.positions(ro(F[: t + 1]), ro(Rj[:t])), dtype=float)
        worst = max(worst, float(np.abs(w - W[t]).max()))
    print("T3   returns_hist replaced by random numbers (300 random days): max |weight difference| = %.3e" % worst)

    # ------------------------------------------------------------------ T4 future-perturbation invariance
    x5 = F[:, :, 5]
    s5 = x5.std(axis=1)
    burst_abs = s5 > 3.0
    bd = np.flatnonzero(burst_abs)
    cuts = sorted(set([0, 1, 2, 7, 60, 250, 499, 500, 777, 1000, 1250, 1498]
                      + [int(bd[0]), int(bd[len(bd) // 2]), int(bd[-1])]
                      + [int(bd[0]) - 1, int(bd[len(bd) // 2]) - 1, int(bd[-1]) - 1]))
    print()
    print("T4 future-perturbation invariance. For each cut day c the panel is rebuilt with every feature row after c")
    print("T4 and every return from c on (the returns not yet realised at the close of c) replaced, three ways:")
    print("T4 (a) NaN, (b) Gaussian noise x 50, (c) the later rows in reversed time order. positions() is then run")
    print("T4 for every day up to c and compared with the unperturbed run; day c+1 is run as a control.")
    tot_days = 0
    tot_bit = 0
    worst_all = 0.0
    ctl_changed = 0
    ctl_total = 0
    for c in cuts:
        for kind in ("nan", "noise", "reversed"):
            P = F.copy()
            Q = R.copy()
            if kind == "nan":
                P[c + 1:] = np.nan
                Q[c:] = np.nan
            elif kind == "noise":
                P[c + 1:] = rng.normal(0.0, 50.0, size=P[c + 1:].shape)
                Q[c:] = rng.normal(0.0, 0.5, size=Q[c:].shape)
            else:
                P[c + 1:] = P[c + 1:][::-1].copy()
                Q[c:] = Q[c:][::-1].copy()
            days = range(c + 1) if c <= 60 else list(range(max(0, c - 40), c + 1)) + list(rng.integers(0, c + 1, size=40))
            for t in days:
                w = np.asarray(mod2.positions(ro(P[: t + 1]), ro(Q[:t])), dtype=float)
                tot_days += 1
                tot_bit += int(np.array_equal(w, W[t]))
                worst_all = max(worst_all, float(np.abs(w - W[t]).max()))
            if kind != "nan" and c + 1 < T:
                w = np.asarray(mod2.positions(ro(P[: c + 2]), ro(Q[: c + 1])), dtype=float)
                ctl_total += 1
                ctl_changed += int(not np.array_equal(w, W[c + 1]))
    print("T4   cut days: %s" % cuts)
    print("T4   (cut, perturbation, day) triples checked at or before the cut: %d; bitwise identical to the unperturbed run: %d; max |weight difference| = %.3e" % (tot_days, tot_bit, worst_all))
    print("T4   control, the first day after the cut (it does see perturbed rows): weights changed in %d of %d cases" % (ctl_changed, ctl_total))

    # ------------------------------------------------------------------ T5 internal causality of the smoothed legs
    x3 = F[:, :, 3] - F[:, :, 3].mean(axis=1, keepdims=True)
    xp = F[:, :, 7] * F[:, :, 10]
    xp = xp - xp.mean(axis=1, keepdims=True)
    slow_full = mod.B3 * mod._ema(x3, mod.HL3) + mod.BP * mod._ema(xp, mod.HLP)
    worst = 0.0
    for s in range(T):
        sl = mod.B3 * mod._ema(x3[: s + 1], mod.HL3) + mod.BP * mod._ema(xp[: s + 1], mod.HLP)
        worst = max(worst, float(np.abs(sl[s] - slow_full[s]).max()))
    # an explicit recursion as an independent reference for the filter
    def ema_ref(x, hl):
        a = 1.0 - 0.5 ** (1.0 / hl)
        y = np.empty_like(x)
        y[0] = x[0]
        for i in range(1, x.shape[0]):
            y[i] = a * x[i] + (1.0 - a) * y[i - 1]
        return y
    ref = mod.B3 * ema_ref(x3, mod.HL3) + mod.BP * ema_ref(xp, mod.HLP)
    print()
    print("T5 smoothed carrier, row s computed from the history truncated at s against row s computed from all %d days:" % T)
    print("T5   max |difference| over all rows and assets = %.3e (carrier values have mean |value| %.3f)" % (worst, np.abs(slow_full).mean()))
    print("T5   against an explicit one-sided recursion y[s] = a x[s] + (1 - a) y[s-1], y[0] = x[0]: max |difference| = %.3e" % np.abs(ref - slow_full).max())

    # ------------------------------------------------------------------ T6 the burst rule
    thr_c = np.empty(T)
    thr_rel = np.empty(T)
    thr_c[0] = mod.BURST_SD
    thr_rel[0] = np.inf
    for t in range(1, T):
        m = float(np.median(s5[:t]))
        thr_c[t] = min(mod.BURST_SD, mod.BURST_REL * m)
        thr_rel[t] = mod.BURST_REL * m
    b_c = s5 > thr_c
    b_rel = s5 > thr_rel
    print()
    print("T6 burst rule. cross-sectional sd of f05 by day: flagged by the candidate's rule (above min(3, 3 x median over past days)): %d of %d days" % (int(b_c.sum()), T))
    print("T6   flagged by the constant alone (sd > 3): %d; by the past median alone (sd > 3 x median of past days, day 0 unflagged): %d" % (int(burst_abs.sum()), int(b_rel.sum())))
    print("T6   days on which the candidate's rule and the constant alone disagree: %d; the candidate's rule and the past median alone: %d" % (int((b_c != burst_abs).sum()), int((b_c != b_rel).sum())))
    print("T6   largest sd on an unflagged day: %.3f; smallest sd on a flagged day: %.3f; day 0 flagged: %s (sd %.3f)" % (s5[~b_c].max(), s5[b_c].min(), bool(b_c[0]), s5[0]))
    print("T6   3 x median of past days, over days 1..%d: min %.3f, max %.3f; over days 20..%d: min %.3f, max %.3f" % (T - 1, thr_rel[1:].min(), thr_rel[1:].max(), T - 1, thr_rel[20:].min(), thr_rel[20:].max()))

    # ------------------------------------------------------------------ T7 is f05 on burst days built from the label?
    y = (R - R.mean(axis=1, keepdims=True)) * 1e4          # market-demeaned label, bp
    f5c = x5 - x5.mean(axis=1, keepdims=True)
    B = b_c
    O = ~b_c
    slope_b = float((f5c[B] * y[B]).sum() / (f5c[B] ** 2).sum())
    res = y - slope_b * f5c
    def sd(a):
        return float(np.sqrt((a ** 2).mean()))
    sd_yb, sd_yo, sd_rb = sd(y[B]), sd(y[O]), sd(res[B])
    r2 = 1.0 - (res[B] ** 2).sum() / (y[B] ** 2).sum()
    print()
    print("T7 is f05 on its burst days built from the label, or the label from f05? Dev data, market-demeaned label in bp.")
    print("T7   pooled slope of the label on demeaned f05, burst days: %+.3f bp per unit; R2 %.4f" % (slope_b, r2))
    print("T7   pooled sd of the label: burst days %.2f bp, other days %.2f bp; of the label minus slope x f05 on burst days: %.2f bp" % (sd_yb, sd_yo, sd_rb))
    v_label = sd_yb ** 2 / sd_yo ** 2
    v_resid = sd_rb ** 2 / sd_yo ** 2
    # day-clustered bootstrap
    bi = np.flatnonzero(B)
    oi = np.flatnonzero(O)
    yb2 = (y[B] ** 2).mean(axis=1)
    yo2 = (y[O] ** 2).mean(axis=1)
    rb2 = (res[B] ** 2).mean(axis=1)
    nb = 5000
    bl = np.empty(nb)
    br = np.empty(nb)
    for i in range(nb):
        jb = rng.integers(0, len(bi), size=len(bi))
        jo = rng.integers(0, len(oi), size=len(oi))
        den = yo2[jo].mean()
        bl[i] = yb2[jb].mean() / den
        br[i] = rb2[jb].mean() / den
    print("T7   variance ratio, label on burst days / label on other days: %.4f (bootstrap over days, %d draws: se %.4f, 95%% interval %.4f to %.4f)" % (v_label, nb, bl.std(), np.quantile(bl, 0.025), np.quantile(bl, 0.975)))
    print("T7   variance ratio, label minus slope x f05 on burst days / label on other days: %.4f (se %.4f, 95%% interval %.4f to %.4f)" % (v_resid, br.std(), np.quantile(br, 0.025), np.quantile(br, 0.975)))
    print("T7   what each reading predicts: label = usual label + slope x f05 (f05 exists first): %.4f and 1.0000; f05 = a noisy copy of a label of the usual size: 1.0000 and %.4f" % (1.0 / (1.0 - r2), 1.0 - r2))
    # market component
    mf = x5.mean(axis=1)
    mk_next = R.mean(axis=1) * 1e4
    mk_today = np.concatenate([[np.nan], mk_next[:-1]])
    def corr(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())
    c1, n1 = corr(mf[B], mk_next[B])
    c2, n2 = corr(mf[B], mk_today[B])
    c3, n3 = corr(mf[O], mk_next[O])
    print("T7   correlation over burst days of the cross-sectional MEAN of f05[t] with the equal-weight market return over t to t+1: %+.3f (n=%d, se about %.3f)" % (c1, n1, 1.0 / np.sqrt(n1 - 3)))
    print("T7   the same with the market return realised on day t: %+.3f (n=%d); over the other days with t to t+1: %+.3f (n=%d)" % (c2, n2, c3, n3))
    k_leak = slope_b * (f5c[B] ** 2).mean() / (y[B] ** 2).mean()        # f05 units per bp of label if f05 were a copy of the label
    sd_mk = float(np.std(mk_next))
    sd_noise_mean = float(np.sqrt((f5c[B] ** 2).mean() * (1.0 - r2) / n))
    exp_leak = k_leak * sd_mk / np.sqrt((k_leak * sd_mk) ** 2 + sd_noise_mean ** 2)
    print("T7   expected value of the first correlation if f05 were a noisy copy of each asset's TOTAL next-day return (market part included): about %+.2f; sd of the market return %.1f bp" % (exp_leak, sd_mk))
    # lead-lag of the burst leg, compact (the scout measured the neighbours, M000005)
    print("T7   mean daily cross-sectional correlation of f05[t] on burst days with the market-demeaned return from t+h to t+h+1:")
    for h in (-3, -2, -1, 0, 1, 2, 3):
        vals = []
        for t in bi:
            u = t + h
            if 0 <= u < T:
                vals.append(np.corrcoef(f5c[t], y[u])[0, 1])
        vals = np.asarray(vals)
        print("T7     h=%+d: %+.4f (t=%+.2f, n=%d)%s" % (h, vals.mean(), vals.mean() / (vals.std(ddof=1) / np.sqrt(len(vals))), len(vals), "   <- the label" if h == 0 else ("   <- the return realised on the burst day itself" if h == -1 else "")))

    # ------------------------------------------------------------------ T8 the three slopes by block of days
    X1 = mod._ema(x3, mod.HL3)
    X2 = mod._ema(xp, mod.HLP)
    X3 = f5c * B[:, None]
    def fit(lo, hi):
        A = np.stack([X1[lo:hi].ravel(), X2[lo:hi].ravel(), X3[lo:hi].ravel()], axis=1)
        b, *_ = np.linalg.lstsq(A, y[lo:hi].ravel(), rcond=None)
        return b
    print()
    print("T8 joint pooled least squares of the market-demeaned label (bp) on the candidate's three legs: 2-day EMA of demeaned f03,")
    print("T8 2.75-day EMA of demeaned f07*f10, demeaned f05 on burst days. The candidate hard-codes 5.1, 5.8, 4.9.")
    for lo, hi in ((0, 500), (500, 1000), (1000, 1500), (0, 1500)):
        b = fit(lo, hi)
        print("T8   days %4d-%4d: %+.4f %+.4f %+.4f   ratios to the f03 slope: 1 : %.3f : %.3f" % (lo, hi - 1, b[0], b[1], b[2], b[1] / b[0], b[2] / b[0]))
    print("T8   hard-coded:     %+.4f %+.4f %+.4f   ratios to the f03 slope: 1 : %.3f : %.3f" % (mod.B3, mod.BP, mod.B5, mod.BP / mod.B3, mod.B5 / mod.B3))


if __name__ == "__main__":
    main()
