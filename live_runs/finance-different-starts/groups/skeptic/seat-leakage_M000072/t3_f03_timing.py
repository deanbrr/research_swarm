"""Test 3 (data part): is anything in the panel's f03 dated later than its row says?  Public dev data only.

Usage: python -I t3_f03_timing.py <train.npz> <snapshot.py>

Diagnostics of dependence in train.npz.  None of these numbers is a score; no trading rule is scored here.

  0. Which rows does the book of day t depend on?  One row at a time is replaced by garbage.
  1. Lead/lag profile: mean daily cross-sectional Spearman IC between f03 dated k days after day t and the
     label of day t (fwd_returns[t], the return from the close of t to the close of t+1).
       k <= 0 : rows a rule may use at the close of day t.      k >= 1 : rows dated after the decision.
     A feature that is an exogenous persistent characteristic gives a profile that is symmetric in k and
     follows its own autocorrelation.  A feature that contains its own label gives a spike at k = 0.  A
     feature built from realised returns gives a step up at k = +1.  A feature built from a forward window
     of returns gives a profile that vanishes for k >= 1.
  2. How much of f03 is explained by returns at all (leads and lags -10 .. +10), against a placebo in which
     the return panel is rolled by 300 days.
  3. AR(1) innovation of f03 against the label of the same day and of neighbouring days.
  4. Universe: missing values, constant stretches, dead assets.
"""
import importlib.util
import sys

import numpy as np
from scipy.stats import rankdata

train_path, snap_path = sys.argv[1:3]
z = np.load(train_path, allow_pickle=False)
F = np.asarray(z["features"], dtype=np.float64)
R = np.asarray(z["fwd_returns"], dtype=np.float64)
T, N, K = F.shape
X = F[:, :, 3]

spec = importlib.util.spec_from_file_location("cand_snapshot", snap_path)
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)

# ---- 0. rows the book depends on ---------------------------------------------------------------
print("0. rows that change the book of day t when replaced by garbage (one row at a time, rows t-130 .. t+5)")
rng = np.random.default_rng(3)
for t in (130, 700, 1400, 1494):
    w0 = np.asarray(cand.positions(F[:t + 1], R[:t]), dtype=float)
    hit = []
    for s in range(max(t - 130, 0), min(t + 6, T)):
        buf = F.copy()
        buf[s] = rng.normal(0.0, 50.0, size=(N, K))
        w1 = np.asarray(cand.positions(buf[:t + 1], R[:t]), dtype=float)
        if np.max(np.abs(w1 - w0)) > 0.0:
            hit.append(s)
    print("   day %4d: %d rows matter, from day %d to day %d (t-%d .. t-%d); rows after t that matter: %d"
          % (t, len(hit), hit[0], hit[-1], t - hit[0], t - hit[-1], sum(1 for s in hit if s > t)))
    # other features of the same rows
    buf = F.copy()
    other = [k for k in range(K) if k != 3]
    buf[:, :, other] = rng.normal(0.0, 50.0, size=(T, N, K - 1))
    w2 = np.asarray(cand.positions(buf[:t + 1], R[:t]), dtype=float)
    print("            all 11 other features replaced by garbage on every row: max_abs_diff=%r" % float(np.max(np.abs(w2 - w0))))


def xs_rank(a):
    return np.apply_along_axis(rankdata, 1, a)


def daily_ic(sig, lab):
    """Spearman correlation across assets, one value per row."""
    a = xs_rank(sig)
    b = xs_rank(lab)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def mean_t(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.mean() / (v.std(ddof=1) / np.sqrt(v.size))), int(v.size)


# the candidate's smoothed signal on every day (same formula as the snapshot)
S = np.zeros((T, N))
for t in range(T):
    first = max(t - 120, 0)
    block = X[first:t + 1]
    age = np.arange(block.shape[0] - 1, -1, -1, dtype=float)
    d = 0.5 ** (age / 3.0)
    S[t] = d @ block / d.sum()

# per-asset lag-1 autocorrelation of f03 (mean over assets)
xc = X - X.mean(axis=0, keepdims=True)
rho = float(np.mean((xc[1:] * xc[:-1]).sum(axis=0) / (xc * xc).sum(axis=0)))
sc = S - S.mean(axis=0, keepdims=True)
rho_s = float(np.mean((sc[1:] * sc[:-1]).sum(axis=0) / (sc * sc).sum(axis=0)))
print()
print("per-asset lag-1 autocorrelation, mean over assets: raw f03 %.4f ; smoothed (half-life 3) %.4f" % (rho, rho_s))

# ---- 1. lead/lag profile -----------------------------------------------------------------------
print()
print("1. lead/lag profile.  IC(k) = mean daily Spearman corr( signal[t+k], fwd_returns[t] ) over the days where both exist")
print("   k    raw_f03_IC   t     ic0*rho^|k|   smoothed_IC   t      n_days")
KS = list(range(-12, 13))
prof_raw, prof_s = {}, {}
for k in KS:
    lo, hi = max(0, -k), min(T, T - k)
    idx = np.arange(lo, hi)
    m, tt, n = mean_t(daily_ic(X[idx + k], R[idx]))
    ms, ts, _ = mean_t(daily_ic(S[idx + k], R[idx]))
    prof_raw[k], prof_s[k] = (m, tt), (ms, ts)
ic0 = prof_raw[0][0]
for k in KS:
    lo, hi = max(0, -k), min(T, T - k)
    print("  %+3d   %+.5f  %+6.2f    %+.5f     %+.5f  %+6.2f   %5d"
          % (k, prof_raw[k][0], prof_raw[k][1], ic0 * rho ** abs(k), prof_s[k][0], prof_s[k][1], hi - lo))
neg = np.mean([prof_raw[k][0] for k in range(-5, 0)])
pos = np.mean([prof_raw[k][0] for k in range(1, 6)])
print("   raw f03: mean IC over k=-5..-1 (usable rows) %+.5f ; over k=+1..+5 (rows after the decision) %+.5f ; k=0 %+.5f"
      % (neg, pos, ic0))
print("   raw f03: IC(0) - IC(-1) = %+.5f ; IC(+1) - IC(0) = %+.5f ; (one daily-IC standard error is about %.5f)"
      % (ic0 - prof_raw[-1][0], prof_raw[1][0] - ic0, ic0 / prof_raw[0][1]))
# paired test of the same-day spike: daily IC(0) minus the average of its two neighbours
idx = np.arange(1, T - 1)
spike = daily_ic(X[idx], R[idx]) - 0.5 * (daily_ic(X[idx - 1], R[idx]) + daily_ic(X[idx + 1], R[idx]))
m, tt, n = mean_t(spike)
print("   same-day spike, paired by day: IC(0) - mean(IC(-1), IC(+1)) = %+.5f (t=%+.2f, n=%d); AR(1) expects %+.5f"
      % (m, tt, n, ic0 * (1 - rho)))
step = daily_ic(X[idx + 1], R[idx]) - daily_ic(X[idx - 1], R[idx])
m, tt, n = mean_t(step)
print("   asymmetry, paired by day: IC(+1) - IC(-1) = %+.5f (t=%+.2f, n=%d); a symmetric profile expects 0" % (m, tt, n))

# ---- 2. f03 explained by returns ---------------------------------------------------------------
print()
print("2. pooled regression of f03[t] (demeaned and scaled to unit variance within the day) on fwd_returns[t+j],")
print("   each demeaned within its day; rows t = 10 .. T-11")


def r2_block(lags, ret):
    rows = np.arange(10, T - 10)
    y = X[rows]
    y = y - y.mean(axis=1, keepdims=True)
    y = y / y.std(axis=1, keepdims=True)
    cols = []
    for j in lags:
        c = ret[rows + j]
        cols.append((c - c.mean(axis=1, keepdims=True)).ravel())
    A = np.column_stack(cols)
    yv = y.ravel()
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    res = yv - A @ beta
    return 1.0 - float(res @ res) / float(yv @ yv), yv.size


past = list(range(-10, 0))        # fwd[t-10] .. fwd[t-1]: returns realised by the close of day t
future = list(range(0, 11))       # fwd[t] .. fwd[t+10]: returns not realised at the close of day t
for label, lags in (("past returns j=-10..-1 (known at the close of t)", past),
                    ("future returns j=0..+10 (not known at the close of t)", future),
                    ("both, j=-10..+10", past + future)):
    r2, n = r2_block(lags, R)
    plc = [r2_block(lags, np.roll(R, sh, axis=0))[0] for sh in (300, 450, 600, 750, 900)]
    print("   %-55s R2=%.5f  placebo (panel rolled 300/450/600/750/900 days) R2: %s  n=%d"
          % (label, r2, " ".join("%.5f" % p for p in plc), n))
print("   for scale: an exogenous AR(1) feature with IC(k) = ic0 * rho^|k| would give R2 of about %.5f (future side) and %.5f (past side)"
      % (sum((ic0 * rho ** j) ** 2 for j in range(0, 11)), sum((ic0 * rho ** j) ** 2 for j in range(1, 11))))

# ---- 3. innovation -----------------------------------------------------------------------------
print()
print("3. AR(1) innovation e[t] = (f03[t] - asset mean) - rho * (f03[t-1] - asset mean), rho = %.4f" % rho)
E = np.zeros((T, N))
E[1:] = xc[1:] - rho * xc[:-1]
print("   k    IC( e[t+k], fwd_returns[t] )   t")
for k in range(-4, 5):
    lo, hi = max(1, 1 - k), min(T, T - k)
    idx = np.arange(lo, hi)
    m, tt, n = mean_t(daily_ic(E[idx + k], R[idx]))
    print("  %+3d   %+.5f                      %+6.2f" % (k, m, tt))
print("   an exogenous AR(1) feature expects ic0 * sqrt(1 - rho^2) * rho^|k| for k <= 0 (%.5f at k=0) and 0 for k >= 1"
      % (ic0 * np.sqrt(1 - rho ** 2)))
sd_e = float(E[1:].std())
sd_x = float(xc.std())
print("   sd of the innovation / sd of f03 (pooled): %.4f ; sqrt(1 - rho^2) = %.4f" % (sd_e / sd_x, np.sqrt(1 - rho ** 2)))

# ---- 4. universe -------------------------------------------------------------------------------
print()
print("4. universe")
print("   assets per day: %d on every one of %d days; non-finite cells: features %d, returns %d"
      % (N, T, int((~np.isfinite(F)).sum()), int((~np.isfinite(R)).sum())))
zero_ret = (R == 0.0).sum(axis=0)
same_f = (X[1:] == X[:-1]).sum(axis=0)
print("   exact-zero daily returns per asset: max %d ; days on which f03 repeats the previous day's value, per asset: max %d"
      % (int(zero_ret.max()), int(same_f.max())))
sd_first = R[:750].std(axis=0)
sd_last = R[750:].std(axis=0)
print("   per-asset return sd, first half / second half: min ratio %.3f max ratio %.3f (a dying asset would show a collapse)"
      % (float((sd_last / sd_first).min()), float((sd_last / sd_first).max())))
print("   per-asset mean daily return (bp): min %+.2f median %+.2f max %+.2f ; cross-sectional mean return per day (bp): %+.3f"
      % (float(R.mean(axis=0).min() * 1e4), float(np.median(R.mean(axis=0)) * 1e4), float(R.mean(axis=0).max() * 1e4), float(R.mean() * 1e4)))
