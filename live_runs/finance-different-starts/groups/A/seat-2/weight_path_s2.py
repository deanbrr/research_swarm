"""Learned slopes of the stage r1e2 rule through the dev period (seat A.2).

Calls slopes_today() of the candidate file itself on the public dev data, so the numbers are the ones
the rule trades on.  Slopes are regression coefficients in basis points of next-day return per unit of
z-score: an observation about the data, not a score.

usage: weight_path_s2.py   (writes to stdout)
"""

import importlib.util
import sys

import numpy as np

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

F, R = rp.load()
T = F.shape[0]


def load(path):
    spec = importlib.util.spec_from_file_location("m" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


print("Learned slopes (b1 on z of EMA3 f01, b3 on z of EMA3 f03), basis points of next-day return per unit z,")
print("computed by slopes_today() of each candidate file on train.npz at decision day t (rows lo..t-1 only).")
for name in ("c13_learned_ema3_m250.py", "c12_learned_ema3_m125.py"):
    mod = load(SEAT + "/cands/" + name)
    b = np.full((T, 2), np.nan)
    for t in range(mod.MIN_HISTORY, T):
        _, _, s = mod.slopes_today(F[: t + 1], R[:t])
        b[t] = s
    v = b[mod.MIN_HISTORY:] * 1e4
    full = b[mod.MEMORY:] * 1e4                  # days on which the window is a full MEMORY days
    share = np.abs(full[:, 1]) / (np.abs(full[:, 0]) + np.abs(full[:, 1]))
    print("")
    print("%s  MEMORY=%d MIN_HISTORY=%d" % (name, mod.MEMORY, mod.MIN_HISTORY))
    print("  days %d-1499 (full window): b1 mean %+.2f sd %.2f min %+.2f max %+.2f | b3 mean %+.2f sd %.2f min %+.2f max %+.2f"
          % (mod.MEMORY, full[:, 0].mean(), full[:, 0].std(), full[:, 0].min(), full[:, 0].max(),
             full[:, 1].mean(), full[:, 1].std(), full[:, 1].min(), full[:, 1].max()))
    print("  share of days %d-1499 with b3 < 0: %.4f ; with b1 < 0: %.4f ; mean of |b3| / (|b1| + |b3|): %.3f"
          % (mod.MEMORY, (full[:, 1] < 0).mean(), (full[:, 0] < 0).mean(), share.mean()))
    for t in list(range(250, T, 125)) + [1499]:
        print("  %s t=%4d: b1=%+.2f bp, b3=%+.2f bp, |b3|/(|b1|+|b3|)=%.3f"
              % (name[:3], t, b[t, 0] * 1e4, b[t, 1] * 1e4, abs(b[t, 1]) / (abs(b[t, 0]) + abs(b[t, 1]))))
