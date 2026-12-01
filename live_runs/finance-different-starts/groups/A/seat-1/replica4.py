"""Seat A.1, stage r1e2: PRIVATE replica scan of shape x smoothing (rank against z-score, raw against EMA).

Nothing this file prints is a score: scores come only from `swarm eval`.  It is a way to decide what to
send to the evaluator.  Uses replica.py (validated against the evaluator's daily series in stage 1).

  uv run --no-project --python 3.12 --with numpy --with scipy python replica4.py scan > out/replica_shape_scan_private.txt
"""

import sys

import numpy as np

import replica as R
from replica import sharpe_diff_test


def ema_panel(x, half_life):
    """Causal per-asset EMA of a [T, N] panel, normalised by the sum of the weights used (as the candidates do)."""
    if half_life <= 0:
        return x.copy()
    a = 0.5 ** (1.0 / half_life)
    out = np.empty_like(x)
    num = np.zeros(x.shape[1])
    den = 0.0
    for t in range(x.shape[0]):
        num = x[t] + a * num
        den = 1.0 + a * den
        out[t] = num / den
    return out


def book(sig, shape):
    """One day's weights from the day's signal vector."""
    if shape == "rank":
        r = np.argsort(np.argsort(sig)).astype(float)
        w = r - r.mean()
    elif shape == "z":
        w = sig - sig.mean()
    else:
        raise ValueError(shape)
    return w / np.abs(w).sum()


def run_panel(sig_panel, shape, rets, lag=0):
    """Scoring arithmetic of PROBLEM.md for a book built from sig_panel[t - lag] on day t."""
    T, N = sig_panel.shape
    prev = np.zeros(N)
    gross = np.empty(T)
    turn = np.empty(T)
    gexp = np.empty(T)
    for t in range(T):
        w = R.normalise(book(sig_panel[max(t - lag, 0)], shape))
        gross[t] = float(w @ rets[t])
        turn[t] = float(np.abs(w - prev).sum())
        gexp[t] = float(np.abs(w).sum())
        prev = w
    return {"gross": gross, "turn": turn, "gexp": gexp}


def zscore_rows(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def line(a, b, tag):
    r = sharpe_diff_test(a, b, periods_per_year=252.0)
    return f"  {tag}: delta={r['delta']:+.4f} se={r['se']:.4f} z={r['z']:+.2f}"


def thirds_line(a, b, tag):
    n = len(a)
    parts = []
    for i in range(3):
        sl = slice(i * n // 3, (i + 1) * n // 3)
        r = sharpe_diff_test(a[sl], b[sl], periods_per_year=252.0)
        parts.append(f"{r['delta']:+.3f} (z {r['z']:+.2f})")
    return f"  {tag} by third: " + " | ".join(parts)


def cmd_scan():
    feats, rets = R.load_data()
    print("PRIVATE REPLICA SCAN (seat A.1, stage r1e2). Not scores: a way to choose what to send to the evaluator.")
    print("books: weights linear in rank ('rank') or linear in the value ('z') of a causal per-asset EMA of one feature,")
    print("       gross 1 every day, 1500 dev days.  'zz' = EMA of the daily within-day z-score, then linear.")
    halfs = [0, 1, 2, 3, 4, 6]
    for f in (3, 1):
        x = feats[:, :, f].astype(np.float64)
        sd = x.std(axis=1)
        print()
        print(f"=== feature f{f:02d}: cross-sectional sd by day: mean {sd.mean():.3f}, min {sd.min():.3f}, max {sd.max():.3f}; "
              f"largest |value| {np.abs(x).max():.2f}; excess kurtosis of pooled values "
              f"{float(((x - x.mean()) ** 4).mean() / x.var() ** 2 - 3):+.2f}")
        res = {}
        for h in halfs:
            p = ema_panel(x, h)
            pz = ema_panel(zscore_rows(x), h)
            for shape, panel in (("rank", p), ("z", p), ("zz", pz)):
                s = R.summary(run_panel(panel, "z" if shape == "zz" else shape, rets))
                res[(shape, h)] = s
                print(R.fmt_row(f"{shape} h={h}", s))
        print("paired, z minus rank at the same half-life (x1 cost, and x2 cost):")
        for h in halfs:
            a, b = res[("z", h)], res[("rank", h)]
            print(line(a["net"], b["net"], f"h={h} x1") )
            print(thirds_line(a["net"], b["net"], f"h={h} x1"))
        print("paired, smoothed minus raw at the same shape (x1 cost):")
        for shape in ("rank", "z"):
            for h in halfs[1:]:
                print(line(res[(shape, h)]["net"], res[(shape, 0)]["net"], f"{shape} h={h} vs raw"))
        print("paired, each book against the incumbent (rank of raw f03):")
        inc = R.summary(run_panel(feats[:, :, 3].astype(np.float64), "rank", rets))
        for shape in ("rank", "z"):
            for h in halfs:
                print(line(res[(shape, h)]["net"], inc["net"], f"{shape} h={h} vs incumbent"))
        print("interaction (do the gains add?): [z,h] - [rank,h] - [z,0] + [rank,0], daily net series, as a paired test of")
        print("  ([z,h] + [rank,0]) / 2  against  ([rank,h] + [z,0]) / 2   (mean-return difference only; printed in bp per day)")
        for h in halfs[1:]:
            d = res[("z", h)]["net"] - res[("rank", h)]["net"] - res[("z", 0)]["net"] + res[("rank", 0)]["net"]
            se = d.std(ddof=1) / np.sqrt(len(d))
            print(f"  h={h}: mean {d.mean() * 1e4:+.3f} bp a day, se {se * 1e4:.3f}, t {d.mean() / se:+.2f}")
        print("one more day of lag (book built from the signal of the day before):")
        for shape in ("rank", "z"):
            for h in (2, 3, 4):
                p = ema_panel(x, h)
                s = R.summary(run_panel(p, shape, rets, lag=1))
                print(R.fmt_row(f"{shape} h={h} L1", s))
                print(line(s["net"], res[(shape, h)]["net"], f"{shape} h={h} lagged minus unlagged"))


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        cmd_scan()
    else:
        raise SystemExit("unknown command")
