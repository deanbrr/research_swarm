"""Private checks of the shape-control files c15 and c16 (seat A.2).  Replica arithmetic: NOT evidence."""

import importlib.util
import sys

import numpy as np
from scipy.special import ndtri

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402
import s2lib as L     # noqa: E402

F, R = rp.load()
T, N, K = F.shape
s3 = L.ema(F[:, :, 3])
z3 = L.zscore(s3)
r3 = np.argsort(np.argsort(s3, axis=1), axis=1).astype(float)
refs = {"c15_nscore_ema3_f03.py": ndtri((r3 + 0.5) / N), "c16_zpow15_ema3_f03.py": np.sign(z3) * np.abs(z3) ** 1.5}


def load(path):
    spec = importlib.util.spec_from_file_location("m" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Fl = np.concatenate([F, F, F[:300]], axis=0)
Rl = np.concatenate([R, R, R[:300]], axis=0)
for name, ref in refs.items():
    path = SEAT + "/cands/" + name
    W = rp.run_candidate(path, F, R)
    s, gross, turn, net = rp.summary(W, R)
    d = np.abs(rp.normalise(W) - rp.normalise(ref)).max()
    mod = load(path)
    worst = 0.0
    for t in (1499, 0, 777, 250, 1, 120, 121, 122):
        worst = max(worst, np.abs(np.asarray(mod.positions(F[: t + 1], R[:t]), float) - W[t]).max())
    seq = load(path)
    for t in range(1500, 1506):
        w_seq = np.asarray(seq.positions(Fl[: t + 1], Rl[:t]), float)
    cold = np.asarray(load(path).positions(Fl[:1506], Rl[:1505]), float)
    print(rp.fmt(name, s))
    print("   max|w - vectorised| = %.2e; cold out-of-order calls at 8 days: max|difference| = %.2e; cold first call at "
          "t=1505 on a tiled panel vs call in sequence: %.2e; largest |weight| mean %.4f max %.4f; gross min %.6f"
          % (d, worst, np.abs(cold - w_seq).max(), np.abs(rp.normalise(W)).max(axis=1).mean(), np.abs(rp.normalise(W)).max(),
             np.abs(W).sum(axis=1).min()))
