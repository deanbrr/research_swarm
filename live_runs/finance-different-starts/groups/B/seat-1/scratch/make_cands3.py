"""Seat B.1, stage r1e2: write the two BANDED arms of the sizing test on the group's merged carrier
from ONE template. The arms differ only in the constant G_ORD (1.0 = the banded book as it is,
0.7 = the same banded book held at 0.7 of its scale on ordinary days).

The band is seat B.2's (method M000054, layout of the conjecture M000065): a dollar-neutral no-trade
band of half-width 0.50 x (mean cross-sectional sd of the gross-1 slow target) around the slow
target pre-smoothed with a half-life of 1 day, the f05 burst day kept as a separate one-day leg.

usage: uv run --with numpy python make_cands3.py
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "cands"

TEMPLATE = '''"""Seat B.1, round 1 stage r1e2: BANDED f01-free book on the group's merged carrier, sizing arm "{name}".

Slow forecast (bp), no f01 and nothing from past returns:
    slow[t] = B3 * demeaned f03[t] + BP * demeaned (f07*f10)[t]
Trading rule of the slow book (seat B.2's band: M000054 for the code, M000065 for the layout):
    target = EMA(slow, half-life PRE_HL) scaled to gross 1; each weight moves to the nearest edge of
    [target + delta - h, target + delta + h] and stays put inside it; delta is the one common shift
    that makes the day's moves sum to zero; h = H_REL * mean cross-sectional sd of the gross-1 slow
    target over the days seen so far.
Burst day (today's cross-sectional sd of f05 above BURST_SD, or above BURST_REL times its median
over past days): the returned book is the slow book plus B5 * demeaned f05 in the same units, which
the evaluator scales back to gross 1; the slow book keeps following its own band underneath.
Sizing, the only thing that differs between the two arms: on ordinary days the returned book is
G_ORD * slow book (G_ORD = 1.0: the banded book as it is; 0.7: the two-level book of M000010).

State: _slow_book is the unit-scale slow book after the evaluator's own steps (mean removed, gross
capped at 1). It is empty at the first call of an evaluation, whatever t is, and is never rebuilt
from the history. Hard-coded: B3 = 5.1, BP = 5.8, B5 = 4.9 (scout, fitted on dev), H_REL = 0.50
(seat B.2's solver value for its own carrier, not re-solved here), PRE_HL = 1 (M000065), G_ORD.
"""
import numpy as np

F3 = 3
F5 = 5
F7 = 7
F10 = 10
B3 = 5.1
BP = 5.8
B5 = 4.9
BURST_SD = 3.0
BURST_REL = 3.0
H_REL = 0.50
PRE_HL = 1.0
G_ORD = {g_ord}

_rows = 0
_sd_sum = 0.0
_ema = None
_slow_book = None


def _slow(x):
    a = x[:, F3] - x[:, F3].mean()
    p = x[:, F7] * x[:, F10]
    p = p - p.mean()
    return B3 * a + BP * p


def _band_step(book, target, h):
    """Nearest-edge move into [target + delta - h, target + delta + h], delta such that the moves sum to 0."""
    base = float(book.sum())

    def moved(delta):
        return np.minimum(np.maximum(book, target + delta - h), target + delta + h)

    w = moved(0.0)
    f0 = float(w.sum()) - base
    if f0 == 0.0:
        return w
    reach = float(np.abs(target - book).max()) + h
    lo, hi = (-reach, 0.0) if f0 > 0.0 else (0.0, reach)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        fm = float(moved(mid).sum()) - base
        if f0 > 0.0:
            if fm > 0.0:
                hi = mid
            else:
                lo = mid
        else:
            if fm < 0.0:
                lo = mid
            else:
                hi = mid
    return moved(lo if f0 > 0.0 else hi)


def positions(features_hist, returns_hist):
    global _rows, _sd_sum, _ema, _slow_book
    feats = np.asarray(features_hist, dtype=float)
    n = feats.shape[0]
    n_assets = feats.shape[1]
    t = n - 1
    alpha = 1.0 if PRE_HL <= 0 else 1.0 - 0.5 ** (1.0 / PRE_HL)
    for s in range(_rows, n):
        f = _slow(feats[s])
        _ema = f.copy() if _ema is None else _ema + alpha * (f - _ema)
        g = np.abs(f).sum()
        if g > 0.0:
            _sd_sum += float((f / g).std())
    _rows = n
    h = H_REL * _sd_sum / n
    if _slow_book is None:
        _slow_book = np.zeros(n_assets)

    forecast = _ema - _ema.mean()
    scale = float(np.abs(forecast).sum())
    target = forecast / scale if scale > 0.0 else forecast

    w = _band_step(_slow_book, target, h)
    w = w - w.mean()
    gross = float(np.abs(w).sum())
    if gross > 1.0:
        w = w / gross
    _slow_book = w

    x5 = feats[:, :, F5]
    s5 = x5.std(axis=1)
    thr = BURST_SD
    if t > 0:
        thr = min(BURST_SD, BURST_REL * float(np.median(s5[:t])))
    if bool(s5[t] > thr) and scale > 0.0:
        out = w + B5 * (x5[t] - x5[t].mean()) / scale
        out = out - out.mean()
        gross = float(np.abs(out).sum())
        if gross > 1.0:
            out = out / gross
        return out
    return G_ORD * w
'''

ARMS = [
    ("b_band_g100", "1.0"),
    ("b_band_g070", "0.7"),
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, g in ARMS:
        d = OUT / name
        d.mkdir(exist_ok=True)
        (d / "strategy.py").write_text(TEMPLATE.format(name=name, g_ord=g), encoding="utf-8", newline="\n")
        print("wrote", d / "strategy.py")
