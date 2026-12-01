"""Seat A.1: PRIVATE replica scans, part 3: a rule that weights each smoothed book by its own trailing return.

Nothing this file prints is a score.  Two panels are used:
  real   : the public dev data as they are.
  broken : the same data with f01 made useless from day BREAK on.  Each asset keeps a genuine f01
           path, but another asset's (one fixed permutation of the 40 assets), so the feature keeps
           its dynamics and its cross-sectional distribution and loses its link to the asset's own
           return.  This is a stress test of the RULE on made-up data, not a claim about held-out days.

  uv run --no-project --python 3.12 --with numpy --with scipy python replica3.py adaptive
"""

import pathlib
import sys

import numpy as np

import replica as R
import replica2 as R2

HERE = pathlib.Path(__file__).resolve().parent
BREAK = 750


def adaptive_module(memory, name="adaptive"):
    src = (HERE / "cand" / "adaptive_template.py").read_text().replace("__MEMORY__", str(int(memory)))
    mod = type(sys)(name)
    exec(compile(src, f"<adaptive memory={memory}>", "exec"), mod.__dict__)
    return mod


def broken_panel(feats):
    rng = np.random.default_rng(20261201)
    n = feats.shape[1]
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            break
    out = feats.copy()
    out[BREAK:, :, 1] = feats[BREAK:, perm, 1]
    out.setflags(write=False)
    return out


def seg(net, a, b):
    return R.sharpe(net[a:b])


def row(tag, s, extra=""):
    net = s["net"]
    return (f"{tag:>22} net={s['net_sharpe']:+.3f} gross={s['gross_sharpe']:+.3f} turn={s['turnover']:.4f} x2={s['x2']:+.3f} "
            f"thirds=[{' '.join(f'{v:+.2f}' for v in s['thirds'])}] | days0-749={seg(net, 0, 750):+.2f} "
            f"days750-1104={seg(net, 750, 1105):+.2f} days1105-1499={seg(net, 1105, 1500):+.2f} act={s['active']:.3f}{extra}")


def weight_path(mod, feats, rets, days):
    out = []
    for t in days:
        _, score = mod.book_weights(feats[: t + 1], rets[:t])
        tot = sum(score)
        out.append(score[0] / tot if tot > 0 else float("nan"))
    return out


def cmd_adaptive():
    feats, rets = R.load_data()
    broken = broken_panel(feats)
    print("PRIVATE REPLICA SCAN (seat A.1), part 3. Not scores.")
    print(f"rule: cand/adaptive_template.py (books on f01 and f03, EMA half-life 3, weight = trailing mean realised return, floored at 0)")
    print(f"broken panel: f01 of every asset replaced by another asset's f01 path from day {BREAK} on (fixed permutation)")
    for label, panel in (("REAL dev panel", feats), ("BROKEN panel", broken)):
        print()
        print(label)
        f01 = R.summary(R.run(R2.module_from(1, 3.0).positions, panel, rets))
        f03 = R.summary(R.run(R2.module_from(3, 3.0).positions, panel, rets))
        print(row("fixed EMA(f01) h=3", f01))
        print(row("fixed EMA(f03) h=3", f03))
        for memory in (60, 125, 250):
            mod = adaptive_module(memory)
            s = R.summary(R.run(mod.positions, panel, rets))
            days = [100, 400, 749, 780, 810, 840, 875, 935, 1000, 1105, 1300, 1499]
            wp = weight_path(mod, panel, rets, days)
            extra = " | f01 share of weight at days " + " ".join(f"{d}:{w:.2f}" for d, w in zip(days, wp))
            print(row(f"adaptive memory={memory}", s, extra))
            for other, name in ((f01, "fixed f01"), (f03, "fixed f03")):
                r = R.sharpe_diff_test(s["net"], other["net"], periods_per_year=252.0)
                print(f"{'':>22}   paired vs {name}: delta={r['delta']:+.4f} se={r['se']:.4f} z={r['z']:+.2f}")


def cmd_check(cand_path):
    """Alignment check of an adaptive candidate file, in code and not by its score.

    For several decision days t the weight the file gives each book is recomputed the slow way: for
    every day s in the memory window the single-signal candidate (ema_rank_template, the files the
    evaluator has scored) is called with the history up to s, and its weights are multiplied by
    rets[s], the return those weights earned.  The latest return used is rets[t-1]: realised at the
    close of day t.  Then the same check with every return after t-1 and every feature row after t
    replaced by NaN, which must change nothing.
    """
    import time
    feats, rets = R.load_data()
    mod = R.load_module(cand_path, "adaptive_file")
    singles = [R2.module_from(k, mod.HALF_LIFE) for k in mod.FEATURES]
    worst_score, worst_book, worst_future = 0.0, 0.0, 0.0
    days = [20, 21, 60, 125, 126, 300, 751, 1499]
    for t in days:
        today, score = mod.book_weights(feats[: t + 1], rets[:t])
        m = min(mod.MEMORY, t)
        for i, single in enumerate(singles):
            slow = np.mean([float(np.asarray(single.positions(feats[: s + 1], rets[:s])) @ rets[s]) for s in range(t - m, t)])
            slow = max(slow, 0.0) if m >= mod.MIN_HISTORY else 1.0
            worst_score = max(worst_score, abs(slow - score[i]))
            worst_book = max(worst_book, float(np.abs(np.asarray(single.positions(feats[: t + 1], rets[:t])) - today[i]).max()))
        poisoned_f = feats.copy()
        poisoned_r = rets.copy()
        poisoned_f[t + 1:] = np.nan
        poisoned_r[t:] = np.nan
        w0 = np.asarray(mod.positions(feats[: t + 1], rets[:t]))
        w1 = np.asarray(mod.positions(poisoned_f[: t + 1], poisoned_r[:t]))
        worst_future = max(worst_future, float(np.abs(w0 - w1).max()))
    print(f"alignment check of {pathlib.Path(cand_path).name} on decision days {days}:")
    print(f"  max |book weight (file) - book weight (slow, per-day single-signal calls paired with the return each earned)| = {worst_score:.3e}")
    print(f"  max |today's book (file) - single-signal candidate's weights| = {worst_book:.3e}")
    print(f"  max change of the weights when every later feature row and return is replaced by NaN = {worst_future:.3e}")
    t0 = time.time()
    for t in range(1100, 1500):
        mod.positions(feats[: t + 1], rets[:t])
    print(f"  seconds for 400 calls with about 1300 days of history = {time.time() - t0:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "adaptive":
        cmd_adaptive()
    elif sys.argv[1] == "check":
        cmd_check(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {sys.argv[1]}")
