"""Seat B.1: write the candidate files of the M000010 first test from ONE template.

Every arm is the same file except for the two constants MODE and G_ORD, so that two arms can
differ only in how the SAME forecast is sized.

usage: uv run --with numpy python make_cands.py
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "cands"

TEMPLATE = '''"""Seat B.1, round 1: f01-free event book, sizing arm "{name}".

Forecast (bp), a pure function of the feature history handed in (no f01, no past returns):
    F[t] = B3 * EMA(demeaned f03, half-life HALF_LIFE days)[t]
           + (B5 * demeaned f05[t]   if day t is a burst day of f05, else 0)
Burst day: today's cross-sectional sd of f05 is above BURST_SD, or above BURST_REL times the
median of that sd over all past days (known at the close of day t from features alone).

Sizing, the only thing that differs between the arms (MODE, G_ORD):
    "norm"     w = F / sum|F|                       gross 1 every day (arm A, the control)
    "fixed"    w = F / K, K = (mean of sum|F| over PAST ordinary days) / G_ORD; days whose gross
               would exceed 1 (the burst days) are left to the evaluator's cap (arm B, M000010)
    "const"    w = G_ORD * F / sum|F|               the same gross G_ORD on every day (accounting check)
    "twostate" w = G_ORD * F / sum|F| on ordinary days, F / sum|F| on burst days

Hard-coded numbers: B3 = 5.1 and B5 = 4.9 (bp per unit, scout M000004 / M000005, fitted on dev;
only their ratio matters, and only on burst days), HALF_LIFE = 2, BURST_SD = 3, BURST_REL = 3, G_ORD.
"""
import numpy as np
from scipy.signal import lfilter

F3 = 3
F5 = 5
B3 = 5.1
B5 = 4.9
HALF_LIFE = 2.0
BURST_SD = 3.0
BURST_REL = 3.0
MODE = "{mode}"
G_ORD = {g_ord}


def positions(features_hist, returns_hist):
    feats = np.asarray(features_hist, dtype=float)
    t = feats.shape[0] - 1
    n = feats.shape[1]

    # slow carrier: causal per-asset EMA of the cross-sectionally demeaned f03, started at day 0
    x3 = feats[:, :, F3]
    x3 = x3 - x3.mean(axis=1, keepdims=True)
    a = 1.0 - 0.5 ** (1.0 / HALF_LIFE)
    zi = ((1.0 - a) * x3[0])[None, :]
    ema, _zf = lfilter([a], [1.0, -(1.0 - a)], x3, axis=0, zi=zi)
    carrier = B3 * ema                                  # [t + 1, n], bp

    # burst days of f05, from features alone
    x5 = feats[:, :, F5]
    s5 = x5.std(axis=1)                                 # cross-sectional sd per day
    thr = BURST_SD
    if t > 0:
        thr = min(BURST_SD, BURST_REL * float(np.median(s5[:t])))
    burst_today = bool(s5[t] > thr)

    f = carrier[t].copy()
    if burst_today:
        f = f + B5 * (x5[t] - x5[t].mean())
    gross_f = float(np.abs(f).sum())
    if not np.isfinite(gross_f) or gross_f <= 0.0:
        return np.zeros(n)

    if MODE == "norm":
        return f / gross_f
    if MODE == "const":
        return G_ORD * f / gross_f
    if MODE == "twostate":
        return (1.0 if burst_today else G_ORD) * f / gross_f
    # MODE == "fixed": one scale K from past ordinary days only
    k_sum = float(np.abs(carrier[t]).sum())             # day 0: nothing earlier to learn from
    if t > 0:
        ordinary = s5[:t] <= thr
        if ordinary.any():
            k_sum = float(np.abs(carrier[:t][ordinary]).sum(axis=1).mean())
    if k_sum <= 0.0:
        return np.zeros(n)
    return f * (G_ORD / k_sum)
'''

ARMS = [
    ("armA_norm", "norm", "1.0"),
    ("armB_fixed_g070", "fixed", "0.7"),
    ("armB_fixed_g060", "fixed", "0.6"),
    ("armB_fixed_g080", "fixed", "0.8"),
    ("armB_fixed_g090", "fixed", "0.9"),
    ("armB_fixed_g100", "fixed", "1.0"),
    ("armB_fixed_g050", "fixed", "0.5"),
    ("armB_fixed_g030", "fixed", "0.3"),
    ("armB_fixed_g020", "fixed", "0.2"),
    ("armB_fixed_g010", "fixed", "0.1"),
    ("ctl_const_g070", "const", "0.7"),
    ("ctl_twostate_g070", "twostate", "0.7"),
    ("ctl_twostate_g060", "twostate", "0.6"),
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, mode, g in ARMS:
        d = OUT / name
        d.mkdir(exist_ok=True)
        (d / "strategy.py").write_text(TEMPLATE.format(name=name, mode=mode, g_ord=g), encoding="utf-8", newline="\n")
        print("wrote", d / "strategy.py")
