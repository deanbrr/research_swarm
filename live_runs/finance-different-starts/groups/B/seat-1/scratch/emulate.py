"""Seat B.1 PRIVATE replica of the scoring arithmetic of PROBLEM.md on the public dev file.

A THINKING AID. Its numbers are NOT evaluator scores and are never posted as scores.
It calls a candidate's positions() day by day exactly as CANDIDATE.md describes, then applies
PROBLEM.md steps 1-4 (subtract the mean, cap gross at 1, 10 bp per unit of turnover, empty book
before the first day).

usage: uv run --with numpy --with scipy python emulate.py <candidate strategy.py> <out.npz>
"""
import importlib.util
import sys

import numpy as np

DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
COST = 0.0010


def load_candidate(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    np.random.seed(0)
    spec.loader.exec_module(mod)
    return mod


def run(path):
    d = np.load(DATA)
    X = d["features"].astype(np.float64)
    R = d["fwd_returns"].astype(np.float64)
    T, N, _ = X.shape
    mod = load_candidate(path)
    if hasattr(mod, "fit"):
        mod.fit(X.copy(), R.copy())
    prev = np.zeros(N)
    gross_ret = np.empty(T)
    cost = np.empty(T)
    turn = np.empty(T)
    gex = np.empty(T)
    raw_gross = np.empty(T)
    for t in range(T):
        w = np.asarray(mod.positions(X[: t + 1], R[:t]), dtype=float)
        w = w - w.mean()
        g = np.abs(w).sum()
        raw_gross[t] = g
        if g > 1.0:
            w = w / g
        gross_ret[t] = (w * R[t]).sum()
        turn[t] = np.abs(w - prev).sum()
        cost[t] = COST * turn[t]
        gex[t] = np.abs(w).sum()
        prev = w
    net = gross_ret - cost
    return dict(net=net, gross_ret=gross_ret, cost=cost, turn=turn, gex=gex, raw_gross=raw_gross)


def sharpe(x):
    x = np.asarray(x, dtype=float)
    return x.mean() / x.std() * np.sqrt(252.0)


def summary(r):
    net = r["net"]
    return ("replica_net_sharpe=%.6f replica_gross_sharpe=%.6f turnover=%.4f gross_exposure=%.4f active_fraction=%.4f "
            "mean_net_bp=%.4f sd_net_bp=%.3f thirds=%s" % (
                sharpe(net), sharpe(r["gross_ret"]), r["turn"].mean(), r["gex"].mean(), (r["gex"] >= 0.5).mean(),
                1e4 * net.mean(), 1e4 * net.std(),
                " ".join("%.3f" % sharpe(net[i:i + 500]) for i in (0, 500, 1000))))


if __name__ == "__main__":
    res = run(sys.argv[1])
    print("PRIVATE REPLICA (not an evaluator score):", sys.argv[1])
    print(summary(res))
    if len(sys.argv) > 2:
        np.savez(sys.argv[2], **res)
