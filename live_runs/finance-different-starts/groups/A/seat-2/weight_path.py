"""The weight the two-signal candidates learn for f03, through time (seat A.2).

A fact about the dev data and the estimator, not a score.  For each decision day t the slopes are
obtained by calling the candidate file's own learned_slopes(features[:t+1], returns[:t]), i.e. the
function the evaluator ran, on the public dev data.  Slopes are in basis points of next-day return
per unit of within-day z-score.  a(t) = slope of f03 / slope of f01 is the weight of z(f03)
relative to z(f01) in the day's book.

Regenerate:  uv run --no-project --python 3.12 --with numpy python groups/A/seat-2/weight_path.py
"""

import importlib.util

import numpy as np

RUN = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
       "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1")
SEAT = RUN + "/groups/A/seat-2"
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")


def load(name):
    spec = importlib.util.spec_from_file_location(name, SEAT + "/cands/" + name + ".py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d = np.load(DATA)
F = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T = F.shape[0]

print("Learned weight of f03 beside f01 on the dev split (days 0-1499), from the candidates' own code")
print("slopes in bp of next-day return per unit of within-day z-score; a = slope_f03 / slope_f01")
print()
for name, label in (("c4_two_signal_expanding", "expanding window (all past days)"),
                    ("c5_two_signal_250d", "memory of 250 days")):
    mod = load(name)
    B = np.full((T, 2), np.nan)
    for t in range(mod.WARMUP, T):
        B[t] = mod.learned_slopes(F[: t + 1], R[:t])
    a = B[:, 1] / B[:, 0]
    print("== %s: %s; warm-up %d days (f01 alone before day %d)" % (name, label, mod.WARMUP, mod.WARMUP))
    for t in (250, 375, 500, 625, 750, 875, 1000, 1125, 1250, 1375, 1499):
        print("%s decision day %4d: slope_f01 %+6.2f bp, slope_f03 %+6.2f bp, a = %+.3f"
              % (name[:2], t, B[t, 0] * 1e4, B[t, 1] * 1e4, a[t]))
    v = a[mod.WARMUP:]
    print("%s over decision days %d-1499: a min %+.3f, 10th percentile %+.3f, median %+.3f, 90th percentile "
          "%+.3f, max %+.3f" % (name[:2], mod.WARMUP, v.min(), np.quantile(v, 0.1), np.median(v),
                                np.quantile(v, 0.9), v.max()))
    print("%s mean a by third of dev: days 250-499 %+.3f, days 500-999 %+.3f, days 1000-1499 %+.3f"
          % (name[:2], a[250:500].mean(), a[500:1000].mean(), a[1000:1500].mean()))
    print("%s days on which the learned slope of f03 is negative: %d of %d; of f01: %d of %d"
          % (name[:2], int((B[mod.WARMUP:, 1] < 0).sum()), T - mod.WARMUP, int((B[mod.WARMUP:, 0] < 0).sum()),
             T - mod.WARMUP))
    print()

mod = load("c4_two_signal_expanding")
print("== what the expanding estimate would be in the first days, had there been no warm-up")
for t in (1, 2, 5, 10, 20, 40, 60, 100, 150, 249):
    b1, b3 = mod.learned_slopes(F[: t + 1], R[:t])
    print("no warm-up, decision day %3d: slope_f01 %+7.2f bp, slope_f03 %+7.2f bp, a = %+.3f"
          % (t, b1 * 1e4, b3 * 1e4, b3 / b1))
print()
print("== realised slopes inside each window (in-sample description, for comparison with the learned ones)")


def zs(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


z1, z3 = zs(F[:, :, 1]), zs(F[:, :, 3])
for lo, hi in ((0, 500), (500, 1000), (1000, 1500), (0, 250), (250, 500), (500, 750), (750, 1000), (1000, 1250),
               (1250, 1500), (0, 1500)):
    X = np.column_stack([z1[lo:hi].ravel(), z3[lo:hi].ravel()])
    b, *_ = np.linalg.lstsq(X, R[lo:hi].ravel(), rcond=None)
    print("realised, days %4d-%4d: slope_f01 %+6.2f bp, slope_f03 %+6.2f bp, ratio %+.3f"
          % (lo, hi - 1, b[0] * 1e4, b[1] * 1e4, b[1] / b[0]))
