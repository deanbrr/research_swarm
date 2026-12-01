"""Stage r1e2 private scan B (seat A.2): which learning rule, which memory, under which break.

Replica arithmetic: a way to think, NOT evidence.  Nothing printed here is a score.

Rules compared (all on z-scores of the EMA3-smoothed f01 and f03, gross 1, WARM = 20 days of equal weights):
  ols M        pooled OLS slopes over the last M days (0 = all), no floor
  ols M fl     the same, slopes floored at zero
  fm M js      mean of the daily cross-sectional slopes over the last M days, each multiplied by the
               positive-part shrinkage max(0, 1 - se^2 / b^2), se = sd of the daily slopes / sqrt(M)
  fm M         the same mean without shrinkage (to separate the estimator from the shrinkage)
  ret M (A.1)  A.1's rule (M000048): rank books weighted by trailing M-day mean realised return, floored
References: fixed z(EMA3 f01), z(EMA3 f03), rank(EMA3 f03), incumbent.
Breaks from day D on: 'dead' = every asset carries another asset's f01 path (seeded derangement);
'flip' = f01 replaced by its negative (sign reversal, the adversarial case for a floor).
"""

import sys

import numpy as np

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402
import s2lib as L     # noqa: E402

F, R = rp.load()
T, N, K = F.shape
WARM = 20
print("PRIVATE REPLICA SCAN B - not evidence, not scores.")


def unit(W):
    W = W - W.mean(axis=1, keepdims=True)
    g = np.abs(W).sum(axis=1, keepdims=True)
    return W / np.where(g > 0, g, 1.0)


def finish(W, za, zb):
    bad = ~np.isfinite(W).all(axis=1) | ~(np.abs(W).sum(axis=1) > 0)
    bad[:WARM] = True
    W = W.copy()
    W[bad] = (za + zb)[bad]
    return unit(W)


def ols_book(za, zb, mem, floor=False):
    b = L.rolling_slopes(za, zb, R, mem)
    if floor:
        b = np.maximum(b, 0.0)
    return finish(b[:, :1] * za + b[:, 1:] * zb, za, zb), b


def daily_slopes(za, zb):
    a11 = (za * za).sum(axis=1)
    a13 = (za * zb).sum(axis=1)
    a33 = (zb * zb).sum(axis=1)
    c1 = (za * R).sum(axis=1)
    c3 = (zb * R).sum(axis=1)
    det = a11 * a33 - a13 * a13
    return np.column_stack([(a33 * c1 - a13 * c3) / det, (a11 * c3 - a13 * c1) / det])


def fm_book(za, zb, mem, shrink=True):
    d = daily_slopes(za, zb)                         # d[s] uses features row s and returns row s
    cs = np.vstack([np.zeros((1, 2)), np.cumsum(d, axis=0)])
    cq = np.vstack([np.zeros((1, 2)), np.cumsum(d * d, axis=0)])
    b = np.full((T, 2), np.nan)
    for t in range(2, T):
        lo = max(0, t - mem) if mem > 0 else 0
        m = t - lo
        mean = (cs[t] - cs[lo]) / m
        var = np.maximum((cq[t] - cq[lo]) / m - mean ** 2, 0.0) * m / (m - 1)
        se2 = var / m
        if shrink:
            with np.errstate(divide="ignore", invalid="ignore"):
                k = np.where(mean ** 2 > 0, np.maximum(0.0, 1.0 - se2 / mean ** 2), 0.0)
            b[t] = mean * k
        else:
            b[t] = mean
    return finish(b[:, :1] * za + b[:, 1:] * zb, za, zb), b


def ret_book(sa, sb, mem):
    Ba, Bb = unit(L.rank_book(sa)), unit(L.rank_book(sb))
    ra, rb = (Ba * R).sum(axis=1), (Bb * R).sum(axis=1)
    ca, cb = np.concatenate([[0.0], np.cumsum(ra)]), np.concatenate([[0.0], np.cumsum(rb)])
    W = np.zeros((T, N))
    for t in range(T):
        m = min(mem, t)
        if m >= 20:
            wa = max((ca[t] - ca[t - m]) / m, 0.0)
            wb = max((cb[t] - cb[t - m]) / m, 0.0)
        else:
            wa = wb = 1.0
        if wa + wb <= 0:
            wa = wb = 1.0
        W[t] = wa * Ba[t] + wb * Bb[t]
    return unit(W)


def rules(sa, sb):
    za, zb = L.zscore(sa), L.zscore(sb)
    out = {"fixed z(EMA3 f01)": unit(za)}
    for mem in (125, 250, 0):
        tag = mem if mem else "all"
        out["ols %s" % tag] = ols_book(za, zb, mem)[0]
        if mem:
            out["ols %s fl" % tag] = ols_book(za, zb, mem, floor=True)[0]
            out["fm %s" % tag] = fm_book(za, zb, mem, shrink=False)[0]
            out["fm %s js" % tag] = fm_book(za, zb, mem)[0]
    out["fm all js"] = fm_book(za, zb, 0)[0]
    out["ret 125 (A.1)"] = ret_book(sa, sb, 125)
    out["ret 250 (A.1 rule)"] = ret_book(sa, sb, 250)
    return out


s1, s3 = L.ema(F[:, :, 1]), L.ema(F[:, :, 3])
z3 = L.zscore(s3)
refs = {"z(EMA3 f03)": unit(z3), "rank(EMA3 f03)": unit(L.rank_book(s3)), "incumbent rank(f03)": unit(L.rank_book(F[:, :, 3]))}
ref_stats = {k: rp.book(v, R) for k, v in refs.items()}

print("\n== A. no break (dev as it is) ==")
base = rules(s1, s3)
nets = {}
for n, W in list(base.items()) + list(refs.items()):
    s, gross, turn, net = rp.summary(W, R)
    nets[n] = net
    print(rp.fmt(n, s))
for n in base:
    if n != "fixed z(EMA3 f01)":
        d, se, z = rp.sharpe_diff(nets[n], nets["fixed z(EMA3 f01)"])
        th = " ".join("%+.2f" % rp.sharpe_diff(nets[n][lo:hi], nets["fixed z(EMA3 f01)"][lo:hi])[0]
                      for lo, hi in ((0, 500), (500, 1000), (1000, 1500)))
        print("   pair %-20s minus fixed z(EMA3 f01): delta=%+.3f se=%.3f z=%+.2f thirds=[%s]" % (n, d, se, z, th))

SEEDS = list(range(1, 21))
for kind in ("dead", "flip"):
    for D in (500, 750, 1000):
        if kind == "flip" and D != 750:
            continue
        wins = (("D..D+354", D, min(D + 355, T)), ("D..D+124", D, D + 125), ("D+125..D+354", D + 125, min(D + 355, T)),
                ("D+250..end", D + 250, T))
        print("\n== B. break '%s' at D=%d ==" % (kind, D))
        for k, st in ref_stats.items():
            print("   ref %-24s %s" % (k, " | ".join("%s %+.2f" % (w, rp.sharpe(st[2][lo:hi])) for w, lo, hi in wins)))
        acc, turn_acc = {}, {}
        seeds = SEEDS if kind == "dead" else [0]
        for seed in seeds:
            Fb = F.copy()
            if kind == "dead":
                Fb = L.break_feature(F, 1, D, L.derangement(N, seed))
            else:
                Fb[D:, :, 1] = -F[D:, :, 1]
            bk = rules(L.ema(Fb[:, :, 1]), s3)
            for n, W in bk.items():
                gross, turn, net, Wn = rp.book(W, R)
                acc.setdefault(n, {w[0]: [] for w in wins})
                turn_acc.setdefault(n, []).append(turn[D:].mean())
                for w, lo, hi in wins:
                    acc[n][w].append(rp.sharpe(net[lo:hi]))
        print("   net Sharpe by window: mean over %d seed(s) (sd) | turnover after D" % len(seeds))
        for n in acc:
            cells = ["%s %+.2f (%.2f)" % (w, np.mean(acc[n][w]), np.std(acc[n][w])) for w, lo, hi in wins]
            print("   %-22s to=%.3f | %s" % (n, np.mean(turn_acc[n]), " | ".join(cells)))
