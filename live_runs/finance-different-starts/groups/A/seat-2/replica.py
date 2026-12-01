"""Private replica of the scoring arithmetic described in PROBLEM.md (seat A.2).

A way to think, not evidence: nothing printed by this module is a score.  Scores come from
`swarm eval` only.  The replica exists to scan variants cheaply and to check that a candidate
file gives, day by day, the weights the vectorised scan assumed.
"""

import importlib.util
import math

import numpy as np

DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
COST = 0.0010
ANN = math.sqrt(252.0)


def load():
    d = np.load(DATA)
    feats = d["features"].astype(np.float64)
    rets = d["fwd_returns"].astype(np.float64)
    return feats, rets


def normalise(W):
    """Evaluator step 1: subtract the mean, cap the gross exposure at 1."""
    W = np.asarray(W, dtype=np.float64)
    W = W - W.mean(axis=1, keepdims=True)
    g = np.abs(W).sum(axis=1, keepdims=True)
    return W / np.where(g > 1.0, g, 1.0)


def sharpe(x):
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return float("nan") if s == 0 else float(x.mean() / s * ANN)


def book(W, R, cost=COST):
    """Daily gross return, turnover and net return of a [T, N] matrix of raw weights."""
    Wn = normalise(W)
    gross = (Wn * R).sum(axis=1)
    prev = np.vstack([np.zeros((1, Wn.shape[1])), Wn[:-1]])
    turn = np.abs(Wn - prev).sum(axis=1)
    return gross, turn, gross - cost * turn, Wn


def summary(W, R, cost=COST):
    gross, turn, net, Wn = book(W, R, cost)
    T = len(net)
    a, b = T // 3, 2 * T // 3
    out = {
        "net": sharpe(net),
        "gross": sharpe(gross),
        "turnover": float(turn.mean()),
        "net2x": sharpe(gross - 2 * cost * turn),
        "net3x": sharpe(gross - 3 * cost * turn),
        "thirds": [sharpe(net[:a]), sharpe(net[a:b]), sharpe(net[b:])],
        "thirds2x": [sharpe((gross - 2 * cost * turn)[:a]), sharpe((gross - 2 * cost * turn)[a:b]),
                     sharpe((gross - 2 * cost * turn)[b:])],
        "gross_bp": float(gross.mean() * 1e4),
        "cost_bp": float(cost * turn.mean() * 1e4),
        "vol_ann": float(net.std() * ANN),
        "active": float((np.abs(Wn).sum(axis=1) >= 0.5).mean()),
    }
    return out, gross, turn, net


def fmt(name, s):
    th = " ".join("%+.2f" % v for v in s["thirds"])
    th2 = " ".join("%+.2f" % v for v in s["thirds2x"])
    return ("%-34s net=%+.3f gross=%+.3f to=%.3f net2x=%+.3f net3x=%+.3f thirds=[%s] thirds2x=[%s] "
            "gross_bp=%.2f cost_bp=%.2f vol=%.4f act=%.2f" % (
                name, s["net"], s["gross"], s["turnover"], s["net2x"], s["net3x"], th, th2,
                s["gross_bp"], s["cost_bp"], s["vol_ann"], s["active"]))


def sharpe_diff(a, b):
    """Rough paired z for Sharpe(a) - Sharpe(b) (iid delta method on the influence series).
    For scanning only; the evidence version is `swarm stats sharpe_diff_test`."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)

    def infl(x):
        mu, sd = x.mean(), x.std()
        sr = mu / sd
        zc = (x - mu) / sd
        return zc - 0.5 * sr * (zc ** 2 - 1.0)

    psi = infl(a) - infl(b)
    delta = (a.mean() / a.std() - b.mean() / b.std())
    se = psi.std(ddof=1) / math.sqrt(len(psi))
    return delta * ANN, se * ANN, delta / se


def run_candidate(path, feats, rets, start=0, stop=None, lag_features=0):
    """Call a candidate file's positions() day by day exactly as the evaluator is documented to:
    positions(features[:t+1], returns[:t]).  Returns the [T, N] matrix of raw weights."""
    spec = importlib.util.spec_from_file_location("cand_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    np.random.seed(0)
    spec.loader.exec_module(mod)
    if hasattr(mod, "fit"):
        mod.fit(feats[:1500], rets[:1500])
    stop = feats.shape[0] if stop is None else stop
    out = []
    for t in range(start, stop):
        fh = feats[: t + 1]
        rh = rets[:t]
        fh.setflags(write=False)
        rh.setflags(write=False)
        w = np.asarray(mod.positions(fh, rh), dtype=np.float64)
        assert w.shape == (feats.shape[1],) and np.all(np.isfinite(w)), (t, w)
        out.append(w)
    return np.array(out)
