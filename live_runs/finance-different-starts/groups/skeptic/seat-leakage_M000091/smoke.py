"""Smoke run of the skeptic's variants before they are sent to the evaluator: do they run on all
1500 dev days, how long do they take, and are the weights what each variant's docstring says
relative to the snapshot (v0)? No returns are used to judge anything here.

Usage: python -I smoke.py <train.npz> <cands dir>
"""
import sys
import time
import importlib.util

import numpy as np


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ro(a):
    v = a.view()
    v.flags.writeable = False
    return v


def main():
    z = np.load(sys.argv[1])
    F = z["features"].astype(np.float64)
    R = z["fwd_returns"].astype(np.float64)
    T = F.shape[0]
    cdir = sys.argv[2].rstrip("/")
    names = ["v0_orig", "v1_lag1_all", "v2_lag1_burst", "v3_noburst", "v3b_noburst_lag1", "v4_causal_thr",
             "v5_walkforward", "v6_third1_slopes", "v7_probe_pit"]
    W = {}
    for nm in names:
        mod = load_module("%s/%s/strategy.py" % (cdir, nm), "m_" + nm)
        t0 = time.time()
        out = np.empty((T, F.shape[1]))
        for t in range(T):
            out[t] = np.asarray(mod.positions(ro(F[: t + 1]), ro(R[:t])), dtype=float)
        W[nm] = out
        g = np.abs(out - out.mean(axis=1, keepdims=True)).sum(axis=1)
        print("%-18s ran %d days in %5.1f s; all finite: %s; gross exposure min %.3f mean %.4f max %.3f" % (
            nm, T, time.time() - t0, bool(np.isfinite(out).all()), g.min(), g.mean(), g.max()))
    w0 = W["v0_orig"]
    print()
    print("v4_causal_thr  vs v0: days bitwise identical %d of %d" % (int((W["v4_causal_thr"] == w0).all(axis=1).sum()), T))
    print("v7_probe_pit   vs v0: days bitwise identical %d of %d" % (int((W["v7_probe_pit"] == w0).all(axis=1).sum()), T))
    print("v1_lag1_all[t] vs v0[t-1], t >= 1: days bitwise identical %d of %d" % (int((W["v1_lag1_all"][1:] == w0[:-1]).all(axis=1).sum()), T - 1))
    print("v3b[t] vs v3[t-1], t >= 1: days bitwise identical %d of %d" % (int((W["v3b_noburst_lag1"][1:] == W["v3_noburst"][:-1]).all(axis=1).sum()), T - 1))
    print("v5_walkforward vs v0: days bitwise identical among days 0..249: %d of 250; among days 250..1499: %d of 1250" % (
        int((W["v5_walkforward"][:250] == w0[:250]).all(axis=1).sum()), int((W["v5_walkforward"][250:] == w0[250:]).all(axis=1).sum())))
    def cs_corr(a, b):
        a = a - a.mean(axis=1, keepdims=True)
        b = b - b.mean(axis=1, keepdims=True)
        return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    for nm in ("v5_walkforward", "v6_third1_slopes", "v2_lag1_burst", "v3_noburst"):
        c = cs_corr(W[nm], w0)
        print("%-18s vs v0: mean daily correlation of the weight vectors %.4f (min %.4f); days 500..1499: %.4f" % (nm, c.mean(), c.min(), c[500:].mean()))


if __name__ == "__main__":
    main()
