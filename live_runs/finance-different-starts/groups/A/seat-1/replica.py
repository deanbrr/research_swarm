"""Seat A.1: a PRIVATE replica of the scoring arithmetic of PROBLEM.md, for scanning only.

Nothing this file prints is a score: scores come only from `swarm eval`.  The replica exists so that
(1) it can be checked against the evaluator's own daily series for a candidate the evaluator has
scored, and (2) half-lives can be scanned cheaply before two or three are confirmed by the evaluator.

Usage (from anywhere; every path is absolute or given as an argument):
  uv run --no-project --python 3.12 --with numpy --with scipy python replica.py validate <candidate.py> <series.json>
  uv run --no-project --python 3.12 --with numpy --with scipy python replica.py scan
  uv run --no-project --python 3.12 --with numpy --with scipy python replica.py coldstart <candidate.py>
"""

import importlib.util
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
KIT = pathlib.Path("C:/users/dean/ai_envs/swarm_research/swarm-research/scripts")
DATA = pathlib.Path("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/"
                    "scratchpad/e2e/fin-problem/data/public/train.npz")
COST = 0.0010
ANN = math.sqrt(252.0)

sys.path.insert(0, str(KIT))
from swarmlab.stats_core import sharpe_diff_test  # noqa: E402  (the kit's own paired test, read-only use)


def load_data():
    z = np.load(DATA)
    feats = z["features"].astype(np.float64)
    rets = z["fwd_returns"].astype(np.float64)
    feats.setflags(write=False)
    rets.setflags(write=False)
    return feats, rets


def load_module(path, name="cand"):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def module_from_template(half_life, lag, name="cand_t"):
    src = (HERE / "cand" / "ema_f01_template.py").read_text()
    src = src.replace("__HALF_LIFE__", repr(float(half_life))).replace("__LAG__", str(int(lag)))
    mod = type(sys)(name)
    exec(compile(src, f"<template h={half_life} lag={lag}>", "exec"), mod.__dict__)
    return mod


def normalise(w):
    w = np.asarray(w, dtype=np.float64)
    w = w - w.mean()
    g = np.abs(w).sum()
    if g > 1.0:
        w = w / g
    return w


def run(positions, feats, rets, days=None):
    """Day by day, as PROBLEM.md describes: weights from data known at the close of day t only."""
    n_days = feats.shape[0] if days is None else days
    n_assets = feats.shape[1]
    prev = np.zeros(n_assets)
    gross = np.empty(n_days)
    turn = np.empty(n_days)
    gexp = np.empty(n_days)
    W = np.empty((n_days, n_assets))
    for t in range(n_days):
        w = normalise(positions(feats[: t + 1], rets[:t]))
        gross[t] = float(w @ rets[t])
        turn[t] = float(np.abs(w - prev).sum())
        gexp[t] = float(np.abs(w).sum())
        W[t] = w
        prev = w
    return {"gross": gross, "turn": turn, "gexp": gexp, "W": W}


def sharpe(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * ANN) if sd > 0 else float("nan")


def summary(res):
    gross, turn = res["gross"], res["turn"]
    cost = COST * turn
    net = gross - cost
    n = len(net)
    thirds = [sharpe(net[i * n // 3:(i + 1) * n // 3]) for i in range(3)]
    thirds2 = [sharpe((gross - 2 * cost)[i * n // 3:(i + 1) * n // 3]) for i in range(3)]
    top5 = float(np.sort(net)[-5:].sum() / net.sum()) if net.sum() != 0 else float("nan")
    return {
        "net": net,
        "net_sharpe": sharpe(net),
        "gross_sharpe": sharpe(gross),
        "turnover": float(turn.mean()),
        "gross_bp": float(gross.mean() * 1e4),
        "cost_bp": float(cost.mean() * 1e4),
        "net_bp": float(net.mean() * 1e4),
        "x2": sharpe(gross - 2 * cost),
        "x3": sharpe(gross - 3 * cost),
        "thirds": thirds,
        "thirds_x2": thirds2,
        "top5": top5,
        "active": float((res["gexp"] >= 0.5).mean()),
        "vol_ann": float(net.std(ddof=1) * ANN),
    }


def cmd_validate(cand_path, series_path):
    feats, rets = load_data()
    mod = load_module(cand_path)
    s = summary(run(mod.positions, feats, rets))
    ev = np.asarray(json.loads(pathlib.Path(series_path).read_text())["unit_scores"], dtype=np.float64)
    d = np.abs(s["net"] - ev)
    print(f"PRIVATE REPLICA check of {pathlib.Path(cand_path).name} against {pathlib.Path(series_path).name}")
    print(f"days compared={len(ev)} max_abs_diff_of_daily_net_return={d.max():.3e} mean_abs_diff={d.mean():.3e}")
    print(f"replica: net_sharpe={s['net_sharpe']:.10f} gross_sharpe={s['gross_sharpe']:.10f} turnover={s['turnover']:.5f}")
    print(f"evaluator series: sharpe={sharpe(ev):.10f}")


def cmd_coldstart(cand_path):
    """A call made cold with a long history must equal the same call made in sequence."""
    feats, rets = load_data()
    seq = load_module(cand_path, "seq")
    seq_w = {}
    for t in range(feats.shape[0]):
        w = seq.positions(feats[: t + 1], rets[:t])
        if t in (0, 1, 2, 7, 50, 499, 500, 1000, 1498, 1499):
            seq_w[t] = np.array(w, dtype=np.float64)
    worst = 0.0
    for t in sorted(seq_w, reverse=True):
        cold = load_module(cand_path, f"cold{t}")       # a fresh module: nothing carried over
        w = np.asarray(cold.positions(feats[: t + 1], rets[:t]), dtype=np.float64)
        worst = max(worst, float(np.abs(w - seq_w[t]).max()))
    print(f"cold-start check of {pathlib.Path(cand_path).name}: days {sorted(seq_w)}; "
          f"max |cold - in-sequence| weight difference = {worst:.3e}")


def fmt_row(tag, s):
    th = " ".join(f"{v:+.2f}" for v in s["thirds"])
    th2 = " ".join(f"{v:+.2f}" for v in s["thirds_x2"])
    return (f"{tag:>10} net={s['net_sharpe']:+.3f} gross={s['gross_sharpe']:+.3f} turn={s['turnover']:.4f} "
            f"gross_bp={s['gross_bp']:.2f} cost_bp={s['cost_bp']:.2f} net_bp={s['net_bp']:.2f} "
            f"x2={s['x2']:+.3f} x3={s['x3']:+.3f} thirds=[{th}] thirds_x2=[{th2}] top5={s['top5']:.3f} act={s['active']:.3f}")


def cmd_scan():
    feats, rets = load_data()
    print("PRIVATE REPLICA SCAN (seat A.1). Not scores: a way to choose what to send to the evaluator.")
    print("book: rank of a causal per-asset EMA of f01 (cand/ema_f01_template.py), gross 1, 1500 dev days")
    inc = summary(run(load_module(HERE.parent.parent.parent / "candidates" / "ed42f8a4f1e8" / "strategy.py", "inc").positions,
                      feats, rets))
    print(fmt_row("incumbent", inc))
    ctl = summary(run(load_module(HERE / "cand" / "control_f01.py", "ctl").positions, feats, rets))
    print(fmt_row("control", ctl))
    grid = [0.25, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 21, 30]
    out = {}
    for h in grid:
        s = summary(run(module_from_template(h, 0).positions, feats, rets))
        out[h] = s
        print(fmt_row(f"h={h}", s))
    print()
    print("paired test, each half-life against the next shorter one (kit sharpe_diff_test, annualised):")
    prev_h, prev = None, None
    for h in grid:
        if prev is not None:
            for mult, key in ((1, "x1"), (2, "x2")):
                pass
            r1 = sharpe_diff_test(out[h]["net"], prev["net"], periods_per_year=252.0)
            print(f"  h={h:>5} vs h={prev_h:>5}: delta={r1['delta']:+.4f} se={r1['se']:.4f} z={r1['z']:+.2f}")
        prev_h, prev = h, out[h]
    print()
    print("paired test against the raw f01 control and against the incumbent (replica series):")
    for h in grid:
        rc = sharpe_diff_test(out[h]["net"], ctl["net"], periods_per_year=252.0)
        ri = sharpe_diff_test(out[h]["net"], inc["net"], periods_per_year=252.0)
        print(f"  h={h:>5}: vs control delta={rc['delta']:+.4f} se={rc['se']:.4f} z={rc['z']:+.2f} | "
              f"vs incumbent delta={ri['delta']:+.4f} se={ri['se']:.4f} z={ri['z']:+.2f}")
    print()
    print("one extra day of lag on every feature row (LAG=1):")
    for h in (0.25, 2, 3, 4, 5, 6, 8):
        s = summary(run(module_from_template(h, 1).positions, feats, rets))
        r = sharpe_diff_test(s["net"], out[h]["net"], periods_per_year=252.0)
        print(fmt_row(f"h={h} lag1", s))
        print(f"            lagged minus unlagged: delta={r['delta']:+.4f} se={r['se']:.4f} z={r['z']:+.2f}; "
              f"gross_bp ratio={s['gross_bp'] / out[h]['gross_bp']:.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "validate":
        cmd_validate(sys.argv[2], sys.argv[3])
    elif cmd == "scan":
        cmd_scan()
    elif cmd == "coldstart":
        cmd_coldstart(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
