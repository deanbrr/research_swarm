"""f03 slow base (a=0.25); on a self-detected f05 burst day mix 0.50 of the f05 rank book; sign = sign of the mean return of the f05 book over the LAST 20 past bursts (bounded memory). No fit."""
import numpy as np

REF = "R1"        # base forecast: R1 = f03 (the incumbent's) ; R2 = z(f01) + z(f03)
A = 0.25             # partial adjustment speed of the base path (M000028)
KREP = 49            # days replayed for the stateless base path
TILT = 5             # f05
K = 0.5              # weight of the signed f05 rank book in the mix on a detected burst day
LAG = 0          # 0 = today's f05 row ; 1 = yesterday's row and flag (red-team control)
REL = 4.0            # burst: today's cross-sectional std of f05 > REL x trailing median spread
WINDOW = 250         # past days in the trailing median
MINHIST = 20
MINBURST = 10        # no tilt before this many past bursts with a known return
MEMB = 20            # bursts remembered by the sign rule

_spread = []         # per-day cross-sectional std of f05
_flag = []           # per-day burst flag (past days only in the threshold)
_bday = []           # flagged days
_bret = []           # gross return of the f05 rank book on flagged days whose label is known


def _book(v):
    r = np.argsort(np.argsort(v)).astype(float)
    w = r - r.mean()
    return w / np.abs(w).sum()


def _score(f):
    if REF == "R1":
        return f[:, :, 3]
    out = np.zeros(f.shape[:2])
    for j in (1, 3):
        x = f[:, :, j]
        sd = x.std(axis=1, keepdims=True)
        sd = np.where(sd > 0, sd, 1.0)
        out = out + (x - x.mean(axis=1, keepdims=True)) / sd
    return out


def _base(fh):
    s = _score(np.asarray(fh[-KREP:], dtype=float))
    w = _book(s[0])
    for i in range(1, s.shape[0]):
        w = (1.0 - A) * w + A * _book(s[i])
        w = w - w.mean()
        g = np.abs(w).sum()
        if g > 0:
            w = w / g
    return w


def _update(fh, rh):
    t = fh.shape[0] - 1
    if len(_spread) > t + 1:
        del _spread[:], _flag[:], _bday[:], _bret[:]
    for s in range(len(_spread), t + 1):
        sp = float(fh[s][:, TILT].std())
        lo = max(0, s - WINDOW)
        fl = False
        if s - lo >= MINHIST:
            fl = sp > REL * float(np.median(_spread[lo:s]))
        _spread.append(sp)
        _flag.append(fl)
        if fl:
            _bday.append(s)
    while len(_bret) < len(_bday) and _bday[len(_bret)] < rh.shape[0]:
        s = _bday[len(_bret)]
        _bret.append(float(_book(fh[s][:, TILT]) @ rh[s]))


def positions(features_hist, returns_hist):
    t = features_hist.shape[0] - 1
    w = _base(features_hist)
    if K <= 0:
        return w
    _update(features_hist, returns_hist)
    s = t - LAG
    if s < 0 or not _flag[s]:
        return w
    past = [r for d, r in zip(_bday, _bret) if d < s]
    if len(past) < MINBURST:
        return w
    m = float(np.mean(past[-MEMB:]))
    sign = 1.0 if m > 0 else (-1.0 if m < 0 else 0.0)
    w = (1.0 - K) * w + K * sign * _book(features_hist[s][:, TILT])
    w = w - w.mean()
    g = np.abs(w).sum()
    return w / g if g > 0 else w
