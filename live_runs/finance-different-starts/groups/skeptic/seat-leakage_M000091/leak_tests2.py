"""Leakage tests of candidate 67efb38bd4ae (claim M000091), part 2. Seat skeptic.leakage.M000091.

Usage:
    python -I leak_tests2.py <train.npz> <strategy.py> <series dir>

<series dir> holds the evaluator's daily series of this seat's dev evaluations:
    E000139  the claim's candidate (cached from E000065)
    E000156  seat B.1's stage-r1e1 finalist, candidate 923eb638f682 (selection look M000043)
    E000158  seat B.2's stage-r1e1 finalist, candidate b81d6817f22a (selection look M000060)
    E000157  the incumbent, candidate ed42f8a4f1e8

Nothing printed here is a score. Printed are equalities of weight vectors, measures of dependence
in the dev data, and sums and correlations of the evaluator's own daily series.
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


def series(sdir, eid):
    d = json.load(open("%s/%s.json" % (sdir, eid)))
    return np.asarray(d["unit_scores"], dtype=float)


def main():
    data_path, cand_path, sdir = sys.argv[1], sys.argv[2], sys.argv[3].rstrip("/")
    z = np.load(data_path)
    F = z["features"].astype(np.float64)
    R = z["fwd_returns"].astype(np.float64)
    T, n, k = F.shape
    rng = np.random.default_rng(912)
    mod = load_module(cand_path, "cand")

    # ------------------------------------------------------------------ T9 which columns does it read
    days = sorted(set(int(x) for x in rng.integers(0, T, size=300)) | {0, 1, T - 1})
    W = {t: np.asarray(mod.positions(ro(F[: t + 1]), ro(R[:t])), dtype=float) for t in days}
    used = [3, 5, 7, 10]
    P = F.copy()
    for c in range(k):
        if c not in used:
            P[:, :, c] = rng.normal(0.0, 25.0, size=(T, n))
    same = sum(int(np.array_equal(np.asarray(mod.positions(ro(P[: t + 1]), ro(R[:t])), dtype=float), W[t])) for t in days)
    print("T9 columns read. %d days (300 random draws plus the first two and the last)." % len(days))
    print("T9   f00, f01, f02, f04, f06, f08, f09, f11 replaced by Gaussian noise x 25 on every day: weights bitwise identical on %d of %d days" % (same, len(days)))
    for c in used:
        P = F.copy()
        P[:, :, c] = rng.normal(0.0, 1.0, size=(T, n))
        diff = sum(int(not np.array_equal(np.asarray(mod.positions(ro(P[: t + 1]), ro(R[:t])), dtype=float), W[t])) for t in days)
        print("T9   control, f%02d alone replaced by noise: weights changed on %d of %d days" % (c, diff, len(days)))

    # ------------------------------------------------------------------ T10 dose-response of label dispersion on the scale of f05
    x5 = F[:, :, 5]
    s5 = x5.std(axis=1)
    B = s5 > 3.0
    y = (R - R.mean(axis=1, keepdims=True)) * 1e4
    f5c = x5 - x5.mean(axis=1, keepdims=True)
    slope_b = float((f5c[B] * y[B]).sum() / (f5c[B] ** 2).sum())
    v_day = (y ** 2).mean(axis=1)                 # cross-sectional variance of the label, bp^2
    q_day = (f5c ** 2).mean(axis=1)               # cross-sectional variance of f05
    def ols(q, v):
        X = np.stack([np.ones_like(q), q], axis=1)
        b, *_ = np.linalg.lstsq(X, v, rcond=None)
        e = v - X @ b
        XtXi = np.linalg.inv(X.T @ X)
        cov = XtXi @ (X.T * (e ** 2)) @ X @ XtXi          # heteroskedasticity-robust
        return b, np.sqrt(np.diag(cov))
    b_all, se_all = ols(q_day, v_day)
    b_bu, se_bu = ols(q_day[B], v_day[B])
    print()
    print("T10 dose-response. Per day: cross-sectional variance of the market-demeaned label (bp^2) regressed on the cross-sectional variance of f05.")
    print("T10   if the label is the usual label plus slope x f05, the regression slope is slope^2 = %.2f bp^2 per unit^2; if f05 is a copy of a label of the usual size, it is 0." % (slope_b ** 2))
    print("T10   all %d days: slope %+.2f (robust se %.2f, t=%+.2f); intercept %.0f bp^2 (sd %.1f bp)" % (T, b_all[1], se_all[1], b_all[1] / se_all[1], b_all[0], np.sqrt(b_all[0])))
    print("T10   the %d burst days alone (variance of f05 from %.0f to %.0f): slope %+.2f (robust se %.2f, t=%+.2f)" % (int(B.sum()), q_day[B].min(), q_day[B].max(), b_bu[1], se_bu[1], b_bu[1] / se_bu[1]))
    nb = 5000
    bs = np.empty(nb)
    for i in range(nb):
        j = rng.integers(0, T, size=T)
        X = np.stack([np.ones(T), q_day[j]], axis=1)
        bs[i] = np.linalg.lstsq(X, v_day[j], rcond=None)[0][1]
    print("T10   bootstrap over days (%d draws), all days: slope se %.2f, 95%% interval %+.2f to %+.2f; share of draws at or below 0: %.4f" % (nb, bs.std(), np.quantile(bs, 0.025), np.quantile(bs, 0.975), float((bs <= 0).mean())))

    # ------------------------------------------------------------------ T11 how much of the third look is in the first two
    s_claim = series(sdir, "E000139")
    s_b1 = series(sdir, "E000156")
    s_b2 = series(sdir, "E000158")
    s_inc = series(sdir, "E000157")
    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])
    X = np.stack([np.ones(T), s_b1, s_b2], axis=1)
    coef, *_ = np.linalg.lstsq(X, s_claim, rcond=None)
    fit = X @ coef
    r2 = 1.0 - ((s_claim - fit) ** 2).sum() / ((s_claim - s_claim.mean()) ** 2).sum()
    print()
    print("T11 dependence between the evaluator's dev daily net series (1500 days) of the three group-B books taken to the selection split.")
    print("T11   claim's candidate (E000139) with seat B.1's stage-r1e1 finalist (E000156, f03 carrier + f05 bursts): correlation %+.4f" % corr(s_claim, s_b1))
    print("T11   claim's candidate (E000139) with seat B.2's stage-r1e1 finalist (E000158, f07*f10 band + f05 bursts): correlation %+.4f" % corr(s_claim, s_b2))
    print("T11   the two earlier finalists with each other (E000156, E000158): correlation %+.4f" % corr(s_b1, s_b2))
    print("T11   least squares of the claim's daily series on the two earlier finalists' series: coefficients %+.3f, %+.3f; R2 = %.4f" % (coef[1], coef[2], r2))
    print("T11   claim's candidate with the incumbent (E000157): correlation %+.4f" % corr(s_claim, s_inc))
    for lo, hi in ((0, 500), (500, 1000), (1000, 1500)):
        Xb = X[lo:hi]
        cb, *_ = np.linalg.lstsq(Xb, s_claim[lo:hi], rcond=None)
        fb = Xb @ cb
        r2b = 1.0 - ((s_claim[lo:hi] - fb) ** 2).sum() / ((s_claim[lo:hi] - s_claim[lo:hi].mean()) ** 2).sum()
        print("T11   days %4d-%4d: R2 of the same regression fitted inside the block = %.4f" % (lo, hi - 1, r2b))

    # ------------------------------------------------------------------ T12 where the claim's dev net return is earned
    after = np.zeros(T, dtype=bool)
    after[1:] = B[:-1]
    after &= ~B
    other = ~B & ~after
    tot = s_claim.sum()
    print()
    print("T12 the claim's candidate, evaluator's dev daily net series (E000139), summed by kind of day (burst day: cross-sectional sd of f05 > 3).")
    for nm, m in (("burst days", B), ("days after a burst day", after), ("all other days", other)):
        print("T12   %-22s %4d days: sum %+8.1f bp (%5.1f%% of the total %+.1f bp), mean %+6.2f bp a day" % (nm, int(m.sum()), s_claim[m].sum() * 1e4, 100.0 * s_claim[m].sum() / tot, tot * 1e4, s_claim[m].mean() * 1e4))


if __name__ == "__main__":
    main()
