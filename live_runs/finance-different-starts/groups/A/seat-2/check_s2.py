"""Private checks of the stage r1e2 candidate files (seat A.2).  Replica arithmetic: NOT evidence.

1. each file, called day by day as the evaluator is documented to call it, gives the weights the
   vectorised scan assumed;
2. cold calls, out of order, on a fresh import give the weights of the calls made in sequence;
3. the slopes computed inside the learned-slope files at day t equal a regression written
   independently here that pairs smoothed-feature rows lo..t-1 with return rows lo..t-1; a deliberately
   wrong pairing (features one row later) gives different slopes, so the check can tell;
4. a long history (the panel tiled to 3300 days; the values after day 1499 are stand-ins, only the
   length and the mechanics matter): a cold first call at t = 1505 equals the call made in sequence
   after calls at 1500..1504, and one call late in the history is timed;
5. the synthetic-break variants give the base file's weights before the break day and the vectorised
   broken-panel book after it.
"""

import importlib.util
import sys
import time

import numpy as np

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402
import s2lib as L     # noqa: E402

F, R = rp.load()
T, N, K = F.shape
WARM = 20


def load(path):
    spec = importlib.util.spec_from_file_location("m" + str(abs(hash(path + str(time.time())))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unit(W):
    W = W - W.mean(axis=1, keepdims=True)
    g = np.abs(W).sum(axis=1, keepdims=True)
    return W / np.where(g > 0, g, 1.0)


def learned_ref(Fx, mem):
    z1, z3 = L.zscore(L.ema(Fx[:, :, 1])), L.zscore(L.ema(Fx[:, :, 3]))
    b = L.rolling_slopes(z1, z3, R, mem)
    W = b[:, :1] * z1 + b[:, 1:] * z3
    bad = ~np.isfinite(W).all(axis=1) | ~(np.abs(W).sum(axis=1) > 0)
    bad[:WARM] = True
    W[bad] = (z1 + z3)[bad]
    return unit(W), z1, z3


def ref_for(name, Fx):
    if name.startswith("c11"):
        return unit(L.zscore(L.ema(Fx[:, :, 1])))
    if name.startswith("c12"):
        return learned_ref(Fx, 125)[0]
    if name.startswith("c13"):
        return learned_ref(Fx, 250)[0]
    raise KeyError(name)


Fl = np.concatenate([F, F, F[:300]], axis=0)
Rl = np.concatenate([R, R, R[:300]], axis=0)
bases = ["c11_z_ema3_f01.py", "c12_learned_ema3_m125.py", "c13_learned_ema3_m250.py"]
only = [a for a in sys.argv[1:] if not a.startswith("--")] or bases
base_W = {}
for name in only:
    path = SEAT + "/cands/" + name
    t0 = time.time()
    W = rp.run_candidate(path, F, R)
    dt = time.time() - t0
    base_W[name] = W
    s, gross, turn, net = rp.summary(W, R)
    d = np.abs(rp.normalise(W) - ref_for(name, F)).max()
    print(rp.fmt(name, s) + "  | max|w - vectorised| = %.2e" % d)
    mod = load(path)
    worst = 0.0
    for t in (1499, 0, 777, 250, 249, 1, 1000, 2, 19, 20, 21, 125, 126, 371, 372):
        w = np.asarray(mod.positions(F[: t + 1], R[:t]), float)
        worst = max(worst, np.abs(w - W[t]).max())
    print("   1500 sequential calls %.2fs; cold out-of-order calls at 15 days: max|difference| = %.2e; gross min %.6f "
          "max %.6f; |sum w| max %.2e" % (dt, worst, np.abs(W).sum(axis=1).min(), np.abs(W).sum(axis=1).max(),
                                           np.abs(W.sum(axis=1)).max()))
    if hasattr(mod, "slopes_today"):
        mem = mod.MEMORY
        _, z1, z3 = learned_ref(F, mem)
        for t in (20, 125, 250, 600, 1499):
            _, _, b_file = mod.slopes_today(F[: t + 1], R[:t])
            lo = max(0, t - mem)
            X = np.column_stack([z1[lo:t].ravel(), z3[lo:t].ravel()])
            b_ref, *_ = np.linalg.lstsq(X, R[lo:t].ravel(), rcond=None)
            Xw = np.column_stack([z1[lo + 1:t + 1].ravel(), z3[lo + 1:t + 1].ravel()])
            b_wrong, *_ = np.linalg.lstsq(Xw, R[lo:t].ravel(), rcond=None)
            print("   t=%4d slopes in file (bp) %+.4f %+.4f | independent OLS, feature rows %d..%d with return rows "
                  "%d..%d: %+.4f %+.4f | wrong pairing (features one row later) %+.4f %+.4f"
                  % (t, b_file[0] * 1e4, b_file[1] * 1e4, lo, t - 1, lo, t - 1, b_ref[0] * 1e4, b_ref[1] * 1e4,
                     b_wrong[0] * 1e4, b_wrong[1] * 1e4))
    # long history: sequence 1500..1510 on one import, cold calls on another
    seq = load(path)
    seq_w = {t: np.asarray(seq.positions(Fl[: t + 1], Rl[:t]), float) for t in range(1500, 1511)}
    cold = load(path)
    c1505 = np.asarray(cold.positions(Fl[:1506], Rl[:1505]), float)
    cold2 = load(path)
    c1510 = np.asarray(cold2.positions(Fl[:1511], Rl[:1510]), float)
    cold3 = load(path)
    c3299 = np.asarray(cold3.positions(Fl[:3300], Rl[:3299]), float)
    print("   long history: cold first call at t=1505 vs call in sequence: max|difference| = %.2e; at t=1510: %.2e; "
          "cold call at t=3299: finite=%s gross=%.6f"
          % (np.abs(c1505 - seq_w[1505]).max(), np.abs(c1510 - seq_w[1510]).max(), bool(np.all(np.isfinite(c3299))),
             np.abs(c3299).sum()))
    t0 = time.time()
    for t in range(3200, 3300, 10):
        cold3.positions(Fl[: t + 1], Rl[:t])
    per = (time.time() - t0) / 10
    print("   one call at t about 3250: %.2f ms -> 1800 such calls about %.1fs (budget 120s)" % (per * 1e3, per * 1800))

if "--stress" in sys.argv:
    D = 750
    for seed in (1, 2, 3):
        Fb = L.break_feature(F, 1, D, L.derangement(N, seed))
        for name in only:
            sname = name[:-3] + "_break%d_s%d.py" % (D, seed)
            t0 = time.time()
            W = rp.run_candidate(SEAT + "/cands/stress/" + sname, F, R)
            dt = time.time() - t0
            pre = np.abs(W[:D] - base_W[name][:D]).max()
            post = np.abs(rp.normalise(W) - ref_for(name, Fb)).max()
            gross, turn, net, Wn = rp.book(W, R)
            print("%-44s %.1fs | before day %d: max|w - base file| = %.2e | all days: max|w - vectorised broken-panel "
                  "book| = %.2e | replica net D..D+354 %+.2f, D+250..end %+.2f, turnover after D %.3f"
                  % (sname, dt, D, pre, post, rp.sharpe(net[D:D + 355]), rp.sharpe(net[D + 250:]), turn[D:].mean()))
