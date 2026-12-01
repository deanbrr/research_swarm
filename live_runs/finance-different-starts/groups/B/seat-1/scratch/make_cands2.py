"""Seat B.1, stage r1e2: write the candidate files of the sizing test on the group's MERGED carrier
from ONE template. Every arm is the same file except for the constants MODE and G_ORD, so that two
arms can differ only in how the SAME forecast is sized.

usage: uv run --with numpy python make_cands2.py
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "cands"

TEMPLATE = '''"""Seat B.1, round 1 stage r1e2: f01-free event book on the group's merged carrier, sizing arm "{name}".

Forecast (bp), a pure function of the feature history handed in (no f01, no past returns):
    slow[t] = B3 * EMA(demeaned f03, half-life HL3 days)[t]              (seat B.1's leg, M000020)
            + BP * EMA(demeaned f07*f10, half-life HLP days)[t]          (seat B.2's leg, M000024)
    F[t]    = slow[t] + (B5 * demeaned f05[t]   if day t is a burst day of f05, else 0)
Burst day: today's cross-sectional sd of f05 is above BURST_SD, or above BURST_REL times the
median of that sd over all past days (known at the close of day t from features alone).

Sizing, the only thing that differs between the arms (MODE, G_ORD):
    "norm"     w = F / sum|F|                       gross 1 every day (arm A, the control)
    "fixed"    w = F / K, K = (mean of sum|slow| over PAST ordinary days) / G_ORD; days whose gross
               would exceed 1 (the burst days) are left to the evaluator's cap (arm B, M000010)
    "twostate" w = G_ORD * F / sum|F| on ordinary days, F / sum|F| on burst days (two-level book)

Hard-coded numbers: B3 = 5.1, BP = 5.8, B5 = 4.9 (bp per unit, scout M000004 / M000006 / M000005,
fitted on dev; only their ratios matter), HL3 = 2 (the brief), HLP = 2.75 (seat B.2's dev scan,
M000024), BURST_SD = 3, BURST_REL = 3, G_ORD.
"""
import numpy as np
from scipy.signal import lfilter

F3 = 3
F5 = 5
F7 = 7
F10 = 10
B3 = 5.1
BP = 5.8
B5 = 4.9
HL3 = 2.0
HLP = 2.75
BURST_SD = 3.0
BURST_REL = 3.0
MODE = "{mode}"
G_ORD = {g_ord}


def _ema(x, half_life):
    """Causal per-asset EMA along axis 0, started at the first row."""
    a = 1.0 - 0.5 ** (1.0 / half_life)
    zi = ((1.0 - a) * x[0])[None, :]
    y, _zf = lfilter([a], [1.0, -(1.0 - a)], x, axis=0, zi=zi)
    return y


def positions(features_hist, returns_hist):
    feats = np.asarray(features_hist, dtype=float)
    t = feats.shape[0] - 1
    n = feats.shape[1]

    # slow carrier: two smoothed legs, each cross-sectionally demeaned before smoothing
    x3 = feats[:, :, F3]
    x3 = x3 - x3.mean(axis=1, keepdims=True)
    xp = feats[:, :, F7] * feats[:, :, F10]
    xp = xp - xp.mean(axis=1, keepdims=True)
    slow = B3 * _ema(x3, HL3) + BP * _ema(xp, HLP)      # [t + 1, n], bp

    # burst days of f05, from features alone
    x5 = feats[:, :, F5]
    s5 = x5.std(axis=1)                                 # cross-sectional sd per day
    thr = BURST_SD
    if t > 0:
        thr = min(BURST_SD, BURST_REL * float(np.median(s5[:t])))
    burst_today = bool(s5[t] > thr)

    f = slow[t].copy()
    if burst_today:
        f = f + B5 * (x5[t] - x5[t].mean())
    gross_f = float(np.abs(f).sum())
    if not np.isfinite(gross_f) or gross_f <= 0.0:
        return np.zeros(n)

    if MODE == "norm":
        return f / gross_f
    if MODE == "twostate":
        return (1.0 if burst_today else G_ORD) * f / gross_f
    # MODE == "fixed": one scale K from past ordinary days only
    k_sum = float(np.abs(slow[t]).sum())                # day 0: nothing earlier to learn from
    if t > 0:
        ordinary = s5[:t] <= thr
        if ordinary.any():
            k_sum = float(np.abs(slow[:t][ordinary]).sum(axis=1).mean())
    if k_sum <= 0.0:
        return np.zeros(n)
    return f * (G_ORD / k_sum)
'''

ARMS = [
    ("m_armA_norm", "norm", "1.0"),
    ("m_twostate_g070", "twostate", "0.7"),
    ("m_fixed_g070", "fixed", "0.7"),
    ("m_twostate_g090", "twostate", "0.9"),
    ("m_twostate_g080", "twostate", "0.8"),
    ("m_twostate_g060", "twostate", "0.6"),
    ("m_twostate_g055", "twostate", "0.55"),
    ("m_twostate_g040", "twostate", "0.4"),
    ("m_twostate_g030", "twostate", "0.3"),
    ("m_twostate_g020", "twostate", "0.2"),
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, mode, g in ARMS:
        d = OUT / name
        d.mkdir(exist_ok=True)
        (d / "strategy.py").write_text(TEMPLATE.format(name=name, mode=mode, g_ord=g), encoding="utf-8", newline="\n")
        print("wrote", d / "strategy.py")
