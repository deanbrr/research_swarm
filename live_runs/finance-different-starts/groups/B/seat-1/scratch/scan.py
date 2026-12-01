"""Seat B.1 PRIVATE replica scan (thinking aid; NOT evaluator scores; never posted as scores).

Runs every candidate file under cands/ through the private replica (emulate.py) and prints, per arm,
the replica's Sharpe with the evaluator's convention (sample sd, ddof=1), the ordinary-day gross by
third and the day-type decomposition. Used to choose which arms are worth an evaluator run.

usage: uv run --with numpy --with scipy python scan.py [name ...]
"""
import pathlib
import sys

import numpy as np

import emulate

HERE = pathlib.Path(__file__).resolve().parent
CANDS = HERE.parent / "cands"
ANN = np.sqrt(252.0)

d = np.load(emulate.DATA)
X = d["features"].astype(np.float64)
T = X.shape[0]
s5 = X[:, :, 5].std(axis=1)
burst = s5 > 3.0
after = np.r_[False, burst[:-1]] & ~burst
ordinary = ~burst
plain = ordinary & ~after


def sh(x):
    return x.mean() / x.std(ddof=1) * ANN


names = sys.argv[1:] or sorted(p.name for p in CANDS.iterdir() if (p / "strategy.py").exists())
print("### PRIVATE REPLICA SCAN on the public dev file. NOT evaluator scores. ###")
res = {}
for nm in names:
    r = emulate.run(str(CANDS / nm / "strategy.py"))
    res[nm] = r
    np.savez(HERE / ("replica_%s.npz" % nm), **r)
    net = 1e4 * r["net"]
    gex = r["gex"]
    print("%-20s replica_sharpe=%.4f gross_sharpe=%.4f turnover=%.4f mean_gross=%.4f active=%.4f | ordinary gross by third: %s | net_bp plain=%+.3f after=%+.3f burst=%+.3f | cost_bp plain=%.3f after=%.3f burst=%.3f | thirds %s" % (
        nm, sh(net), sh(1e4 * r["gross_ret"]), r["turn"].mean(), gex.mean(), (gex >= 0.5).mean(),
        " ".join("%.4f" % gex[i:i + 500][ordinary[i:i + 500]].mean() for i in (0, 500, 1000)),
        net[plain].mean(), net[after].mean(), net[burst].mean(),
        1e4 * r["cost"][plain].mean(), 1e4 * r["cost"][after].mean(), 1e4 * r["cost"][burst].mean(),
        " ".join("%.3f" % sh(net[i:i + 500]) for i in (0, 500, 1000))))
if "armA_norm" in res:
    a = 1e4 * res["armA_norm"]["net"]
    print()
    print("relative to armA_norm (replica):")
    for nm in names:
        if nm == "armA_norm":
            continue
        b = 1e4 * res[nm]["net"]
        print("%-20s gain=%+.2f%%  by third: %s" % (nm, 100 * (sh(b) / sh(a) - 1), " ".join(
            "%+.2f%%" % (100 * (sh(b[i:i + 500]) / sh(a[i:i + 500]) - 1)) for i in (0, 500, 1000))))
