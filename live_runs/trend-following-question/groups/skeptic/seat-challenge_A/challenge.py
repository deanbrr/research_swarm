"""skeptic.challenge.A: controls missing from group A's report.
Reuses seat A.1's loaders and statistics (a1_combine.py is a byte copy of groups/A/seat-1/combine.py), reading A.1's dl/ inputs.
Run: uv run --with openpyxl --with numpy python -I challenge.py <path to groups/A/seat-1/dl> > challenge.txt
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import a1_combine as c
c.D = sys.argv[1]


def dd_dates(tot, keys):
    idx = np.concatenate([[1.0], np.cumprod(1 + np.asarray(tot))]); peak = np.maximum.accumulate(idx)
    d = idx / peak - 1; t = int(np.argmin(d)); p = int(np.argmax(idx[:t + 1]))
    ks = [None] + list(keys)
    return d[t], (ks[p] if p else ('start',)), ks[t]


def lever_to_vol(tot, RF, vol):
    ex = tot - RF; L = vol / (math.sqrt(12) * ex.std(ddof=1)); return RF + L * ex, L


def controls(label, keys, S, B, T, RF):
    print("\n==== %s ====" % label)
    base = c.stats(c.combo(S, B, T, .6, 0), RF)
    d0 = dd_dates(c.combo(S, B, T, .6, 0), keys)
    print("BASE 60/40: sharpe=%.3f vol=%.2f%% maxdd=%.1f%% | worst drawdown runs from peak %s to trough %s" % (base['sharpe'], 100 * base['vol'], 100 * base['mdd'], d0[1], d0[2]))
    for fund in ('prorata', 'stocks', 'bonds'):
        for w in (.1, .2, .3):
            if fund != 'prorata' and w != .2: continue
            t = c.stats(c.combo(S, B, T, .6, w, fund), RF); k = c.stats(c.combo(S, B, RF, .6, w, fund), RF)
            print("CASH-CONTROL %s | sleeve %d%% funded %s | trend sleeve: dSharpe=%+.3f dMaxDD=%+.1fpp | T-bill sleeve: dSharpe=%+.3f dMaxDD=%+.1fpp | drawdown reduction beyond T-bills=%+.1fpp" %
                  (label[:2], round(100 * w), fund, t['sharpe'] - base['sharpe'], 100 * (t['mdd'] - base['mdd']), k['sharpe'] - base['sharpe'], 100 * (k['mdd'] - base['mdd']), 100 * (t['mdd'] - k['mdd'])))
    for w in (.1, .2, .3):
        p = c.combo(S, B, T, .6, w); lv, L = lever_to_vol(p, RF, base['vol']); s = c.stats(lv, RF)
        print("EQUAL-VOL %s | 60/40 +%d%% trend levered x%.2f to the 60/40 volatility %.2f%% | sharpe=%.3f maxdd=%.1f%% | dMaxDD vs 60/40 at equal volatility=%+.1fpp" %
              (label[:2], round(100 * w), L, 100 * base['vol'], s['sharpe'], 100 * s['mdd'], 100 * (s['mdd'] - base['mdd'])))


def periods(label, keys, S, B, T, RF, decs):
    yrs = np.array([k[0] for k in keys])
    for lo, hi in decs:
        m = (yrs >= lo) & (yrs <= hi)
        if m.sum() < 24: continue
        b = c.stats(c.combo(S[m], B[m], T[m], .6, 0), RF[m]); t = c.stats(c.combo(S[m], B[m], T[m], .6, .2), RF[m]); k = c.stats(c.combo(S[m], B[m], RF[m], .6, .2), RF[m])
        print("PERIOD-CASH-CONTROL %s %d-%d | 60/40 maxdd=%.1f%% | +20%% trend maxdd=%.1f%% (%+.1fpp) | +20%% T-bills maxdd=%.1f%% (%+.1fpp) | trend beyond T-bills=%+.1fpp" %
              (label[:2], lo, hi, 100 * b['mdd'], 100 * t['mdd'], 100 * (t['mdd'] - b['mdd']), 100 * k['mdd'], 100 * (k['mdd'] - b['mdd']), 100 * (t['mdd'] - k['mdd'])))


def main():
    ts = c.load_tsmom(); mkt, rf = c.load_french(); b10 = c.load_bond10()
    print("skeptic.challenge.A controls. Same data, loaders and statistics as groups/A/seat-1/combine.py. Monthly returns, monthly rebalance, no costs.")
    print("T-bill sleeve = the same portfolio with the sleeve earning the 1-month T-bill every month (what plain de-risking gives).")
    keys = [k for k in sorted(ts) if k in mkt and k in b10]
    S = np.array([mkt[k] for k in keys]); B = np.array([b10[k] for k in keys]); RF = np.array([rf[k] for k in keys]); Tg = np.array([ts[k] for k in keys]) + RF
    controls("A1 GROSS BACKTEST 1985-01..2026-05", keys, S, B, Tg, RF)
    periods("A1", keys, S, B, Tg, RF, [(1985, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026), (1985, 2009), (2010, 2026)])
    yrs = np.array([k[0] for k in keys])
    for lo, hi in [(1985, 2009), (2010, 2026)]:
        m = (yrs >= lo) & (yrs <= hi)
        b = c.stats(c.combo(S[m], B[m], Tg[m], .6, 0), RF[m]); t = c.stats(c.combo(S[m], B[m], Tg[m], .6, .2), RF[m])
        print("A1 SPLIT %d-%d | 60/40 sharpe=%.3f | +20%% trend sharpe=%.3f | dSharpe=%+.3f dMaxDD=%+.1fpp" % (lo, hi, b['sharpe'], t['sharpe'], t['sharpe'] - b['sharpe'], 100 * (t['mdd'] - b['mdd'])))

    funds = ['AQMIX', 'ASFYX', 'PQTIX', 'ABYIX', 'AHLIX', 'EVOIX', 'GMSSX', 'RYMFX', 'WTMF', 'FMF', 'DBMF', 'KMLM', 'CTA', 'MFTNX', 'EBSIX', 'TFPN', 'LFMIX']
    fr = {}
    for f in funds:
        r, nm = c.load_yahoo(f); fr[f] = {k: v for k, v in r.items() if k <= (2026, 10)}

    def basket_of(fl, minn=3):
        allk = sorted(set(k for f in fl for k in fr[f])); out = {}; cnt = {}
        for k in allk:
            v = [fr[f][k] for f in fl if k in fr[f]]
            if len(v) >= minn: out[k] = float(np.mean(v)); cnt[k] = len(v)
        return out, cnt

    basket, cnt = basket_of(funds)
    keysB = [k for k in sorted(basket) if k in mkt and k in b10]
    S = np.array([mkt[k] for k in keysB]); B = np.array([b10[k] for k in keysB]); RF = np.array([rf[k] for k in keysB]); T = np.array([basket[k] for k in keysB])
    controls("B1 LIVE NET FUND BASKET 2010-09..2026-09", keysB, S, B, T, RF)
    periods("B1", keysB, S, B, T, RF, [(2010, 2019), (2020, 2026)])
    yrs = np.array([k[0] for k in keysB]); m = yrs != 2022
    b = c.stats(c.combo(S[m], B[m], T[m], .6, 0), RF[m]); t = c.stats(c.combo(S[m], B[m], T[m], .6, .2), RF[m]); k = c.stats(c.combo(S[m], B[m], RF[m], .6, .2), RF[m])
    print("B1 WITHOUT 2022 | 60/40 maxdd=%.1f%% | +20%% trend maxdd=%.1f%% (%+.1fpp) | +20%% T-bills maxdd=%.1f%% (%+.1fpp) | trend beyond T-bills=%+.1fpp" %
          (100 * b['mdd'], 100 * t['mdd'], 100 * (t['mdd'] - b['mdd']), 100 * k['mdd'], 100 * (k['mdd'] - b['mdd']), 100 * (t['mdd'] - k['mdd'])))
    print("\n==== B BASKET COMPOSITION ====")
    for y in range(2010, 2027):
        v = [cnt[k] for k in keysB if k[0] == y]
        if v: print("FUNDS IN BASKET %d: min %d max %d" % (y, min(v), max(v)))
    for f in funds:
        fl = [g for g in funds if g != f]; bk, _ = basket_of(fl)
        kk = [k for k in keysB if k in bk]
        s_, b_, r_, t_ = (np.array([d[k] for k in kk]) for d in (mkt, b10, rf, bk))
        b0 = c.stats(c.combo(s_, b_, t_, .6, 0), r_); t0 = c.stats(c.combo(s_, b_, t_, .6, .2), r_)
        own = [fr[f][k] - rf[k] for k in sorted(fr[f]) if k in rf]
        print("LEAVE-ONE-OUT without %s (own Sharpe %.2f over %d months) | n=%d | dSharpe at 20%%=%+.3f dMaxDD=%+.1fpp" % (f, 12 * np.mean(own) / (math.sqrt(12) * np.std(own, ddof=1)), len(own), len(kk), t0['sharpe'] - b0['sharpe'], 100 * (t0['mdd'] - b0['mdd'])))
    for nm, fl, mn in [("the 3 funds present in 2010-09 (AQMIX, ASFYX, RYMFX)", ['AQMIX', 'ASFYX', 'RYMFX'], 3),
                       ("funds with a first return month in 2019 or later removed (DBMF, KMLM, CTA, TFPN)", [g for g in funds if g not in ('DBMF', 'KMLM', 'CTA', 'TFPN')], 3)]:
        bk, _ = basket_of(fl, mn); kk = [k for k in keysB if k in bk]
        s_, b_, r_, t_ = (np.array([d[k] for k in kk]) for d in (mkt, b10, rf, bk))
        b0 = c.stats(c.combo(s_, b_, t_, .6, 0), r_); t0 = c.stats(c.combo(s_, b_, t_, .6, .2), r_); st = c.stats(t_, r_)
        print("SUB-BASKET %s | n=%d | basket sharpe=%.3f | dSharpe at 20%%=%+.3f dMaxDD=%+.1fpp" % (nm, len(kk), st['sharpe'], t0['sharpe'] - b0['sharpe'], 100 * (t0['mdd'] - b0['mdd'])))
    r = fr['RYMFX']; kk = [k for k in sorted(r) if k in mkt and k in b10]
    s_, b_, r_, t_ = (np.array([d[k] for k in kk]) for d in (mkt, b10, rf, r))
    b0 = c.stats(c.combo(s_, b_, t_, .6, 0), r_); t0 = c.stats(c.combo(s_, b_, t_, .6, .2), r_); k0 = c.stats(c.combo(s_, b_, r_, .6, .2), r_)
    print("ONE LIVE FUND THROUGH 2008: RYMFX %d-%02d..%d-%02d n=%d | fund sharpe=%.3f | 60/40 sharpe=%.3f maxdd=%.1f%% | +20%% fund sharpe=%.3f maxdd=%.1f%% | dSharpe=%+.3f dMaxDD=%+.1fpp | +20%% T-bills dMaxDD=%+.1fpp" %
          (kk[0] + kk[-1] + (len(kk), c.stats(t_, r_)['sharpe'], b0['sharpe'], 100 * b0['mdd'], t0['sharpe'], 100 * t0['mdd'], t0['sharpe'] - b0['sharpe'], 100 * (t0['mdd'] - b0['mdd']), 100 * (k0['mdd'] - b0['mdd']))))
    keysO = [k for k in sorted(basket) if k in ts and k in rf]
    RFo = np.array([rf[k] for k in keysO]); L = np.array([basket[k] for k in keysO]) - RFo; G = np.array([ts[k] for k in keysO])
    sg = 12 * G.mean() / (math.sqrt(12) * G.std(ddof=1)); sl = 12 * L.mean() / (math.sqrt(12) * L.std(ddof=1)); rho = np.corrcoef(L, G)[0, 1]
    print("\n==== C GAP DECOMPOSITION ====")
    print("GAP-DECOMP backtest Sharpe %.3f x correlation %.3f = %.3f = Sharpe of a zero-fee, zero-alpha fund with that correlation; live Sharpe %.3f; so correlation below 1 accounts for %.3f of the %.3f gap and the remainder is %+.3f" %
          (sg, rho, sg * rho, sl, sg - sg * rho, sg - sl, sg * rho - sl))


if __name__ == '__main__':
    main()
