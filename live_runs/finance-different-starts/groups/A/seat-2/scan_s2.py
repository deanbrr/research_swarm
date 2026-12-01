"""Stage r1e2 private scan (seat A.2): shape on top of A.1's smoothing, learned slopes with a memory,
and a synthetic break in f01.

Replica arithmetic: a way to think, NOT evidence.  Nothing printed here is a score; the candidates that
matter are confirmed with `swarm eval`.
(First version of this scan left the learned books at a gross exposure of about 0.03, because slopes are
in return units and the evaluator keeps a book whose gross is below 1.  Fixed: every book is scaled to
gross 1 before scoring, as the candidate files do.)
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
print("PRIVATE REPLICA SCAN - not evidence, not scores.  T=%d N=%d" % (T, N))

s1, s3 = L.ema(F[:, :, 1]), L.ema(F[:, :, 3])
z1, z3 = L.zscore(s1), L.zscore(s3)
vol = L.rel_vol(R)
series = {}
WARM = 20


def unit(W):
    W = W - W.mean(axis=1, keepdims=True)
    g = np.abs(W).sum(axis=1, keepdims=True)
    return W / np.where(g > 0, g, 1.0)


def learned_book(za, zb, mem, floor=False, warm=WARM):
    b = L.rolling_slopes(za, zb, R, mem)
    if floor:
        b = np.maximum(b, 0.0)
    W = b[:, :1] * za + b[:, 1:] * zb
    bad = ~np.isfinite(W).all(axis=1) | ~(np.abs(W).sum(axis=1) > 0)
    bad[:warm] = True
    W[bad] = (za + zb)[bad]
    return unit(W), b


def show(name, W):
    s, gross, turn, net = rp.summary(W, R)
    series[name] = net
    print(rp.fmt(name, s))
    return net


def pair(a, b):
    d, se, z = rp.sharpe_diff(series[a], series[b])
    parts = []
    for lo, hi in ((0, 500), (500, 1000), (1000, 1500)):
        dd, _, _ = rp.sharpe_diff(series[a][lo:hi], series[b][lo:hi])
        parts.append("%+.2f" % dd)
    print("   pair %-28s minus %-28s delta=%+.3f se=%.3f z=%+.2f thirds=[%s]" % (a, b, d, se, z, " ".join(parts)))


print("\n== 1. shape on top of smoothing (EMA half-life 3) ==")
show("incumbent rank(f03)", L.rank_book(F[:, :, 3]))
show("rank(EMA3 f03)", L.rank_book(s3))
show("z(EMA3 f03)", z3)
show("z(EMA3 f03)/vol", z3 / vol)
show("rank(EMA3 f01)", L.rank_book(s1))
show("z(EMA3 f01)", z1)
show("z(EMA3 f01)/vol", z1 / vol)
pair("z(EMA3 f03)", "rank(EMA3 f03)")
pair("z(EMA3 f03)/vol", "z(EMA3 f03)")
pair("z(EMA3 f01)", "rank(EMA3 f01)")
pair("z(EMA3 f01)/vol", "z(EMA3 f01)")
pair("z(EMA3 f03)", "incumbent rank(f03)")

print("\n== 2. learned slopes on [z(EMA3 f01), z(EMA3 f03)], pooled OLS on past rows, gross 1 ==")
for mem in (60, 125, 250, 0):
    W, b = learned_book(z1, z3, mem)
    name = "learned mem=%s" % (mem if mem else "all")
    show(name, W)
    fb = b[WARM:]
    print("   slopes bp: b1 mean %+.2f sd %.2f min %+.2f | b3 mean %+.2f sd %.2f min %+.2f | share of days b3<0: %.3f, b1<0: %.3f"
          % (fb[:, 0].mean() * 1e4, fb[:, 0].std() * 1e4, fb[:, 0].min() * 1e4, fb[:, 1].mean() * 1e4,
             fb[:, 1].std() * 1e4, fb[:, 1].min() * 1e4, (fb[:, 1] < 0).mean(), (fb[:, 0] < 0).mean()))
    pair(name, "z(EMA3 f01)")
W, b = learned_book(z1, z3, 125, floor=True)
show("learned mem=125 floored", W)
pair("learned mem=125 floored", "learned mem=125")
pair("learned mem=125", "learned mem=all")
pair("learned mem=125", "learned mem=250")
pair("learned mem=60", "learned mem=125")

print("\n== 3. synthetic break: from day D on every asset carries another asset's f01 path ==")
print("   (one derangement is one draw of a dead signal; many seeds show the spread)")
inc_book = L.rank_book(F[:, :, 3])
SEEDS = list(range(1, 21))
for D in (750,):
    wins = (("D..D+354", D, D + 355), ("D..D+124", D, D + 125), ("D+125..D+354", D + 125, D + 355),
            ("D+125..end", D + 125, T))
    names = ["fixed z(EMA3 f01)", "learned mem=60", "learned mem=125", "learned mem=125 floored",
             "learned mem=250", "learned mem=all"]
    refs = {"z(EMA3 f03)": z3, "rank(EMA3 f03)": L.rank_book(s3), "incumbent rank(f03)": inc_book}
    ref_net = {k: rp.book(v, R)[2] for k, v in refs.items()}
    print("  break at D=%d.  Reference books (no f01 in them), net by window:" % D)
    for k, net in ref_net.items():
        print("   %-26s %s" % (k, " | ".join("%s %+.2f" % (w, rp.sharpe(net[lo:hi])) for w, lo, hi in wins)))
    acc = {n: {w[0]: [] for w in wins} for n in names}
    dlt = {n: {r: {w[0]: [] for w in wins} for r in ref_net} for n in names}
    turn_acc = {n: [] for n in names}
    for seed in SEEDS:
        perm = L.derangement(N, seed)
        Fb = L.break_feature(F, 1, D, perm)
        z1b = L.zscore(L.ema(Fb[:, :, 1]))
        books = {"fixed z(EMA3 f01)": z1b}
        for mem in (60, 125, 250, 0):
            books["learned mem=%s" % (mem if mem else "all")] = learned_book(z1b, z3, mem)[0]
        books["learned mem=125 floored"] = learned_book(z1b, z3, 125, floor=True)[0]
        for n in names:
            gross, turn, net, Wn = rp.book(books[n], R)
            turn_acc[n].append(turn[D:].mean())
            for w, lo, hi in wins:
                acc[n][w].append(rp.sharpe(net[lo:hi]))
                for r in ref_net:
                    dlt[n][r][w].append(rp.sharpe(net[lo:hi]) - rp.sharpe(ref_net[r][lo:hi]))
    print("  net Sharpe by window over %d derangements: mean (sd over seeds) [min, max]" % len(SEEDS))
    for n in names:
        cells = []
        for w, lo, hi in wins:
            a = np.array(acc[n][w])
            cells.append("%s %+.2f (%.2f) [%+.2f, %+.2f]" % (w, a.mean(), a.std(), a.min(), a.max()))
        print("   %-26s to=%.3f | %s" % (n, np.mean(turn_acc[n]), " | ".join(cells)))
    for r in ref_net:
        print("  difference of net Sharpe to %s: mean over seeds (sd), share of seeds positive" % r)
        for n in names:
            cells = []
            for w, lo, hi in wins:
                a = np.array(dlt[n][r][w])
                cells.append("%s %+.2f (%.2f) %.2f" % (w, a.mean(), a.std(), (a > 0).mean()))
            print("   %-26s %s" % (n, " | ".join(cells)))
