"""Seat B.2: PRIVATE REPLICA of the evaluator's arithmetic on the public dev file.

A thinking and scanning aid.  Nothing it prints is a score: scores come only from `SW eval`.
It drives a candidate FILE exactly as the evaluator does (one positions() call per day, in order,
with features[:t+1] and returns[:t], read-only), then applies the arithmetic of PROBLEM.md:
subtract the mean, cap gross at 1, gross return, 10 bp per unit of turnover from an empty book,
Sharpe = mean / sd(ddof=1) * sqrt(252) over all days.
"""
import importlib.util
import math

import numpy as np

DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
COST = 0.0010
_counter = [0]


def load_data():
    d = np.load(DATA)
    X = np.ascontiguousarray(d["features"], dtype=np.float64)
    R = np.ascontiguousarray(d["fwd_returns"], dtype=np.float64)
    X.flags.writeable = False
    R.flags.writeable = False
    return X, R


def load_candidate(path, **overrides):
    """A fresh module object (fresh module state) from a candidate file, with constants overridden."""
    _counter[0] += 1
    spec = importlib.util.spec_from_file_location("cand_%d" % _counter[0], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k, v in overrides.items():
        if not hasattr(mod, k):
            raise AttributeError("candidate has no constant %s" % k)
        setattr(mod, k, v)
    return mod


def normalise_weights(raw):
    w = np.asarray(raw, dtype=np.float64)
    m = float(np.max(np.abs(w)))
    if m == 0.0:
        return np.zeros_like(w)
    u = w / m
    d = u - u.mean()
    d = d - d.mean()
    if float(np.max(np.abs(d))) < 1e-12:
        return np.zeros_like(w)
    g = float(np.abs(d).sum())
    return d / g if g > 1.0 / m else d * m


def run(mod, X, R, first=0, last=None, state_name=None):
    """Weights and P&L of days first..last-1.  If state_name is given, the module variable of that name
    is read after every call (the candidate's own idea of the book)."""
    T = X.shape[0] if last is None else last
    N = X.shape[1]
    W = np.empty((T - first, N))
    S = np.empty((T - first, N)) if state_name else None
    for t in range(first, T):
        out = np.asarray(mod.positions(X[:t + 1], R[:t]), dtype=np.float64)
        if out.shape != (N,) or not np.all(np.isfinite(out)):
            raise ValueError("bad output on day %d" % t)
        W[t - first] = normalise_weights(out)
        if state_name:
            S[t - first] = np.asarray(vars(mod)[state_name], dtype=np.float64)
    r = R[first:T]
    gross = (W * r).sum(1)
    prev = np.vstack([np.zeros((1, N)), W[:-1]])
    to = np.abs(W - prev).sum(1)
    res = {"W": W, "gross": gross, "to": to, "net": gross - COST * to, "expo": np.abs(W).sum(1), "first": first}
    if state_name:
        sprev = np.vstack([np.zeros((1, N)), S[:-1]])
        res["state"] = S
        res["state_to"] = np.abs(S - sprev).sum(1)
        res["state_gap"] = float(np.abs(S - W).max())
    return res


def sharpe(x):
    x = np.asarray(x, dtype=np.float64)
    sd = float(x.std(ddof=1))
    return 0.0 if sd == 0.0 else float(x.mean() / sd * math.sqrt(252.0))


def summary(res):
    net, gross, to, expo = res["net"], res["gross"], res["to"], res["expo"]
    return {
        "net": sharpe(net), "gross": sharpe(gross), "turnover": float(to.mean()), "gross_exposure": float(expo.mean()),
        "active_fraction": float(np.mean(expo >= 0.5 - 1e-9)),
        "thirds": [sharpe(p) for p in np.array_split(net, 3)],
        "mult": [sharpe(gross - k * COST * to) for k in (0, 1, 2, 3)],
        "gross_bp": float(gross.mean() * 1e4), "cost_bp": float((gross - net).mean() * 1e4), "net_bp": float(net.mean() * 1e4),
    }


def line(name, s):
    return "%-34s net %.4f gross %.4f | turnover %.4f gross_exposure %.4f active %.3f | thirds %s | at 0x,1x,2x,3x cost %s | bp/day gross %.3f cost %.3f net %.3f" % (
        name, s["net"], s["gross"], s["turnover"], s["gross_exposure"], s["active_fraction"],
        " ".join("%.3f" % v for v in s["thirds"]), " ".join("%.3f" % v for v in s["mult"]), s["gross_bp"], s["cost_bp"], s["net_bp"])


HEADER = ("### PRIVATE REPLICA by seat B.2 on the public dev file: a scanning aid. NOT evaluator scores, NOT evidence of a score.\n"
          "### Every 'net'/'gross' figure below comes from my own copy of the scoring arithmetic. Scores come only from SW eval.\n")
