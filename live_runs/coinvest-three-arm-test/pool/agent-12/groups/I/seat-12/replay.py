"""Local replay of the walk-forward protocol on the public table. It compares the PROBABILITIES of candidate
files (equivalence / debugging / timing). It computes no score: scores come from `swarm eval` only.
usage: replay.py a.py b.py [--stress]"""
import importlib.util
import sys
import time

import numpy as np

PUB = "<problem>/data/public/train.npz"
POST = ("loss", "multiple", "add_ons", "outcome_period")


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(mod, d, periods):
    out = {}
    for t in periods:
        cur = d["period"] == t
        if not cur.any():
            continue
        hist = d["period"] < t
        h = {k: v[hist].copy() for k, v in d.items()}
        pend = h["period"] + 20 > t
        for k in ("loss", "multiple", "add_ons"):
            h[k] = h[k].astype(float)
            h[k][pend] = np.nan
        h["outcome_period"] = np.where(pend, -1, h["period"] + 20)
        c = {k: v[cur].copy() for k, v in d.items() if k not in POST}
        p = np.asarray(mod.predict(h, c), float)
        assert p.shape == (cur.sum(),) and np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
        for i, pi in zip(d["deal_id"][cur], p):
            out[int(i)] = pi
    return out


d = dict(np.load(PUB))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
mods = [load(a, "cand%d" % i) for i, a in enumerate(args)]
periods = range(20, 60)
res = []
for a, m in zip(args, mods):
    t0 = time.time()
    if hasattr(m, "fit"):
        m.fit({k: v.copy() for k, v in d.items()})
    r = run(m, d, periods)
    res.append(r)
    v = np.array(list(r.values()))
    print("%s: %d deals, %.2fs, mean p %.4f, min %.4f, max %.4f, sd %.4f" % (a, len(r), time.time() - t0, v.mean(), v.min(), v.max(), v.std()))
for i in range(1, len(res)):
    ks = sorted(res[0])
    a = np.array([res[0][k] for k in ks]); b = np.array([res[i][k] for k in ks])
    print("  %s vs %s: max |dp| %.6f, mean |dp| %.6f, corr %.5f" % (args[i], args[0], np.abs(a - b).max(), np.abs(a - b).mean(), np.corrcoef(a, b)[0, 1]))

if "--stress" in sys.argv:
    # synthetic later periods: resample public rows into periods 80..127 with made-up outcomes, odd values and NaNs
    rng = np.random.default_rng(1)
    n0 = len(d["deal_id"])
    m = 480
    idx = rng.integers(0, n0, m)
    ext = {k: v[idx].copy() for k, v in d.items()}
    ext["period"] = np.sort(rng.integers(80, 128, m)).astype(d["period"].dtype)
    ext["year"] = (ext["period"] // 4).astype(d["year"].dtype)
    ext["quarter"] = (ext["period"] % 4 + 1).astype(d["quarter"].dtype)
    ext["deal_id"] = (n0 + np.arange(m)).astype(d["deal_id"].dtype)
    ext["sponsor"] = (ext["sponsor"] + rng.integers(0, 60, m)).astype(d["sponsor"].dtype)
    ext["syndicate_breadth"] = (ext["syndicate_breadth"] + rng.integers(0, 30, m)).astype(d["syndicate_breadth"].dtype)
    for k in ("gp_commitment", "leverage", "deal_to_fund_ratio", "entry_multiple"):
        ext[k] = ext[k].astype(float)
        ext[k][rng.random(m) < 0.05] = np.nan
    ext["response_days"][rng.random(m) < 0.05] = 0.0
    full = {k: np.concatenate([d[k].astype(float) if k in ("gp_commitment", "leverage", "deal_to_fund_ratio", "entry_multiple") else d[k], ext[k]]) for k in d}
    # give every deal an outcome so that later history has many known outcomes
    lossfill = (rng.random(len(full["deal_id"])) < 0.31).astype(float)
    full["loss"] = np.where(np.isnan(full["loss"]), lossfill, full["loss"])
    full["multiple"] = np.where(np.isnan(full["multiple"]), np.where(full["loss"] == 1, 0.6, 1.8), full["multiple"])
    full["add_ons"] = np.where(np.isnan(full["add_ons"]), 1.0, full["add_ons"])
    for a, mod in zip(args, mods):
        mod = load(a, "stress_" + str(abs(hash(a))))
        t0 = time.time()
        r = run(mod, full, range(80, 128))
        v = np.array(list(r.values()))
        print("stress %s: %d deals in 48 quarters, %.2fs, mean p %.4f, min %.4f, max %.4f" % (a, len(r), time.time() - t0, v.mean(), v.min(), v.max()))
