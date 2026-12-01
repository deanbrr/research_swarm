"""Private checks of the candidate files (seat A.2).  Replica arithmetic: NOT evidence.

1. each file, called day by day as the evaluator is documented to call it, gives the weights the
   vectorised scan assumed (max abs difference of the normalised weights);
2. a cold call at day t gives the same weights as the call made in sequence (pure function);
3. the slopes computed inside the two-signal file at day t equal a regression written
   independently here that pairs feature rows lo..t-1 with return rows lo..t-1;
4. wall-clock time of one call late in a long history (a stand-in for a held-out split).
"""

import importlib.util
import sys
import time

import numpy as np

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

F, R = rp.load()
T, N, K = F.shape


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def load(path):
    spec = importlib.util.spec_from_file_location("m" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


z1, z3 = zscore(F[:, :, 1]), zscore(F[:, :, 3])
rank1 = np.argsort(np.argsort(F[:, :, 1], axis=1), axis=1).astype(float)

# vectorised references
sq = R ** 2
cs = np.vstack([np.zeros((1, N)), np.cumsum(sq, axis=0)])
vol = np.ones((T, N))
for t in range(1, T):
    ss = cs[t]
    pooled = ss.sum() / (t * N)
    vol[t] = np.sqrt((ss + 20.0 * pooled) / (t + 20.0) / pooled)


def ols(lo, t):
    x1, x3, y = z1[lo:t].ravel(), z3[lo:t].ravel(), R[lo:t].ravel()
    X = np.column_stack([x1, x3])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def learned(memory, warm=250):
    W = np.zeros((T, N))
    for t in range(T):
        if t < warm:
            W[t] = z1[t]
        else:
            lo = max(0, t - memory) if memory > 0 else 0
            b = ols(lo, t)
            W[t] = b[0] * z1[t] + b[1] * z3[t]
    return W


refs = {
    "c1_control_rank_f01.py": rank1,
    "c2_z_f01.py": z1,
    "c3_z_f01_over_vol.py": z1 / vol,
    "c4_two_signal_expanding.py": learned(0),
    "c5_two_signal_250d.py": learned(250),
}
only = sys.argv[1:] or list(refs)
for name in only:
    path = SEAT + "/cands/" + name
    t0 = time.time()
    W = rp.run_candidate(path, F, R)
    dt = time.time() - t0
    s, gross, turn, net = rp.summary(W, R)
    line = rp.fmt(name, s)
    if name in refs:
        d = np.abs(rp.normalise(W) - rp.normalise(refs[name] * 1e6)).max()
        line += "  | max|w - vectorised| = %.2e" % d
    print(line)
    # cold calls, out of order, on a fresh import
    mod = load(path)
    worst = 0.0
    for t in (1499, 0, 777, 250, 249, 1, 1000, 2):
        w = np.asarray(mod.positions(F[: t + 1], R[:t]), float)
        worst = max(worst, np.abs(w - W[t]).max())
    print("   time for 1500 sequential calls %.2fs; cold out-of-order calls at 8 days: max|difference| = %.2e; "
          "gross min %.6f max %.6f; |sum w| max %.2e" % (dt, worst, np.abs(W).sum(axis=1).min(),
                                                          np.abs(W).sum(axis=1).max(), np.abs(W.sum(axis=1)).max()))
    if hasattr(mod, "learned_slopes"):
        for t in (250, 600, 1499):
            b_file = mod.learned_slopes(F[: t + 1], R[:t])
            lo = max(0, t - mod.MEMORY) if mod.MEMORY > 0 else 0
            b_ref = ols(lo, t)
            # a deliberately wrong pairing, to show the check can tell them apart
            xw = np.column_stack([z1[lo + 1:t + 1].ravel(), z3[lo + 1:t + 1].ravel()])
            b_wrong, *_ = np.linalg.lstsq(xw, R[lo:t].ravel(), rcond=None)
            print("   t=%4d slopes in file (bp) %+.4f %+.4f | independent OLS on rows %d..%d %+.4f %+.4f | "
                  "wrong pairing (features one row later) %+.4f %+.4f"
                  % (t, b_file[0] * 1e4, b_file[1] * 1e4, lo, t - 1, b_ref[0] * 1e4, b_ref[1] * 1e4,
                     b_wrong[0] * 1e4, b_wrong[1] * 1e4))
    # timing on a long history: tile the panel to 3300 days (values irrelevant, only the size matters)
    Fl = np.concatenate([F, F, F[:300]], axis=0)
    Rl = np.concatenate([R, R, R[:300]], axis=0)
    t0 = time.time()
    for t in range(3200, 3300, 10):
        mod.positions(Fl[: t + 1], Rl[:t])
    per = (time.time() - t0) / 10
    print("   one call at t about 3250: %.2f ms -> 1800 such calls about %.1fs (budget 120s)" % (per * 1e3, per * 1800))
