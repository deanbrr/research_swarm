"""Seat A.1: what adding a trend-following sleeve did to a stock/bond portfolio.
Inputs (public, in dl/): AQR TSMOM factor xlsx, Ken French factors csv, FRED DGS10 csv, Yahoo monthly adj prices.
Run: uv run --with openpyxl --with numpy python -I combine.py > results.txt
All statistics are from monthly returns. Sharpe = 12*mean(excess over 1m T-bill) / (sqrt(12)*std).
maxDD = worst peak-to-trough of the monthly total-return index. Portfolios are rebalanced monthly, no rebalancing cost.
"""
import csv, json, glob, os, datetime, math, sys
import numpy as np
import openpyxl

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dl')

# ---------- load ----------
def load_tsmom():
    ws = openpyxl.load_workbook(os.path.join(D, 'tsmom.xlsx'), read_only=True, data_only=True)['TSMOM Factors']
    out = {}
    for r in ws.iter_rows(values_only=True):
        if r[0] is not None and hasattr(r[0], 'year') and r[1] is not None:
            out[(r[0].year, r[0].month)] = float(r[1])
    return out

def load_french():
    mkt, rf = {}, {}
    for row in csv.reader(open(os.path.join(D, 'ff', 'F-F_Research_Data_Factors.csv'))):
        if len(row) >= 5 and row[0].strip().isdigit() and len(row[0].strip()) == 6:
            k = (int(row[0].strip()[:4]), int(row[0].strip()[4:]))
            mkt[k] = (float(row[1]) + float(row[4])) / 100.0
            rf[k] = float(row[4]) / 100.0
    return mkt, rf

def load_bond10():
    """Monthly total return of a 10y constant-maturity Treasury from month-end DGS10 yields (par bond bought at
    y0, repriced one month later at y1 with 9y11m left, semi-annual compounding, plus one month of coupon)."""
    last = {}
    for row in csv.reader(open(os.path.join(D, 'dgs10.csv'))):
        try:
            d = datetime.date.fromisoformat(row[0]); y = float(row[1])
        except Exception:
            continue
        last[(d.year, d.month)] = y / 100.0
    ks = sorted(last)
    out = {}
    for a, b in zip(ks[:-1], ks[1:]):
        y0, y1 = last[a], last[b]
        m = 10 - 1 / 12
        p = (y0 / y1) * (1 - (1 + y1 / 2) ** (-2 * m)) + (1 + y1 / 2) ** (-2 * m)
        out[b] = p - 1 + y0 / 12
    return out

def load_yahoo(t):
    r = json.load(open(os.path.join(D, 'yh', t + '.json')))['chart']['result'][0]
    ts = r['timestamp']; adj = r['indicators']['adjclose'][0]['adjclose']
    px = {}
    for s, a in zip(ts, adj):
        if a is None: continue
        d = datetime.datetime.fromtimestamp(s, datetime.timezone.utc) + datetime.timedelta(hours=12)
        px[(d.year, d.month)] = a
    ks = sorted(px); out = {}
    for a, b in zip(ks[:-1], ks[1:]):
        if (b[0] - a[0]) * 12 + b[1] - a[1] == 1:
            out[b] = px[b] / px[a] - 1
    return out, r['meta'].get('longName')

# ---------- stats ----------
def mdd(tot):
    idx = np.cumprod(1 + np.asarray(tot)); peak = np.maximum.accumulate(np.concatenate([[1.0], idx]))[1:]
    return float(np.min(idx / np.maximum(peak, idx) - 1)) if len(idx) else float('nan')

def mdd0(tot):
    idx = np.concatenate([[1.0], np.cumprod(1 + np.asarray(tot))]); peak = np.maximum.accumulate(idx)
    return float(np.min(idx / peak - 1))

def stats(tot, rf):
    tot = np.asarray(tot); rf = np.asarray(rf); ex = tot - rf
    n = len(tot)
    return dict(n=n, exret=12 * ex.mean(), vol=math.sqrt(12) * ex.std(ddof=1),
                sharpe=12 * ex.mean() / (math.sqrt(12) * ex.std(ddof=1)),
                cagr=float(np.prod(1 + tot) ** (12 / n) - 1), mdd=mdd0(tot))

def fmt(s):
    return ("n=%d exret=%.2f%% vol=%.2f%% sharpe=%.3f cagr=%.2f%% maxdd=%.1f%%" %
            (s['n'], 100 * s['exret'], 100 * s['vol'], s['sharpe'], 100 * s['cagr'], 100 * s['mdd']))

def combo(S, B, T, a, w, fund='prorata'):
    if fund == 'prorata':
        return (1 - w) * (a * S + (1 - a) * B) + w * T
    if fund == 'stocks':
        return (a - w) * S + (1 - a) * B + w * T
    if fund == 'bonds':
        return a * S + (1 - a - w) * B + w * T
    raise ValueError(fund)

def table(label, S, B, T, RF, mixes=((0.6, '60/40'), (0.4, '40/60')), ws=(0.0, 0.1, 0.2, 0.3)):
    for a, nm in mixes:
        base = stats(combo(S, B, T, a, 0.0), RF)
        for w in ws:
            s = stats(combo(S, B, T, a, w), RF)
            print("%s | base %s | trend weight %2d%% pro rata | %s | dSharpe=%+.3f dMaxDD=%+.1fpp" %
                  (label, nm, round(100 * w), fmt(s), s['sharpe'] - base['sharpe'], 100 * (s['mdd'] - base['mdd'])))

def apply_fees(gross_tot, rf, keys, mgmt=0.02, perf=0.20, cost=0.0):
    """mgmt fee and trading cost charged monthly; performance fee crystallised at each calendar year end on NAV gains
    above the previous highest year-end NAV (annual high-water mark, as in Hurst-Ooi-Pedersen appendix B)."""
    nav = 1.0; hwm = 1.0; out = []; i0 = 0; nav_start = 1.0
    for i, k in enumerate(keys):
        r = gross_tot[i] - mgmt / 12 - cost / 12
        nav_new = nav * (1 + r)
        year_end = (i == len(keys) - 1) or (keys[i + 1][0] != k[0])
        if year_end and nav_new > hwm:
            fee = perf * (nav_new - hwm); nav_new -= fee; hwm = nav_new
        out.append(nav_new / nav - 1); nav = nav_new
    return np.array(out)

def bootstrap_dsharpe(S, B, T, RF, a, w, reps=5000, block=12, seed=7):
    rng = np.random.default_rng(seed); n = len(S); d = []; dd = 0
    for _ in range(reps):
        idx = np.empty(n, dtype=int); i = 0
        while i < n:
            st = rng.integers(0, n); L = rng.geometric(1.0 / block)
            for j in range(L):
                if i >= n: break
                idx[i] = (st + j) % n; i += 1
        s0 = stats(combo(S[idx], B[idx], T[idx], a, 0), RF[idx]); s1 = stats(combo(S[idx], B[idx], T[idx], a, w), RF[idx])
        d.append(s1['sharpe'] - s0['sharpe']); dd += s1['mdd'] > s0['mdd']
    d = np.array(d)
    return np.percentile(d, [5, 50, 95]), float((d > 0).mean()), dd / reps

def section(name, keys, S, B, T, RF, decades, note):
    print("\n==== %s ====" % name); print(note)
    print("sample %d-%02d to %d-%02d, %d months" % (keys[0] + keys[-1] + (len(keys),)))
    print("STANDALONE trend: %s corr_stocks=%.2f corr_bonds=%.2f" % (fmt(stats(T, RF)), np.corrcoef(T, S)[0, 1], np.corrcoef(T, B)[0, 1]))
    print("STANDALONE stocks: %s" % fmt(stats(S, RF))); print("STANDALONE bonds: %s corr_stocks_bonds=%.2f" % (fmt(stats(B, RF)), np.corrcoef(S, B)[0, 1]))
    table("FULL", S, B, T, RF)
    for fund in ('stocks', 'bonds'):
        base = stats(combo(S, B, T, .6, 0), RF); s = stats(combo(S, B, T, .6, .2, fund), RF)
        print("FULL | base 60/40 | trend weight 20%% funded from %s only | %s | dSharpe=%+.3f dMaxDD=%+.1fpp" %
              (fund, fmt(s), s['sharpe'] - base['sharpe'], 100 * (s['mdd'] - base['mdd'])))
    yrs = np.array([k[0] for k in keys])
    for lo, hi in decades:
        m = (yrs >= lo) & (yrs <= hi)
        if m.sum() < 24: continue
        st = stats(T[m], RF[m]); b = stats(combo(S[m], B[m], T[m], .6, 0), RF[m]); c = stats(combo(S[m], B[m], T[m], .6, .2), RF[m])
        print("DECADE %d-%d | trend sharpe=%.2f exret=%.1f%% corr_stocks=%.2f | 60/40 sharpe=%.3f maxdd=%.1f%% | with 20%% trend sharpe=%.3f maxdd=%.1f%% | dSharpe=%+.3f dMaxDD=%+.1fpp" %
              (lo, hi, st['sharpe'], 100 * st['exret'], np.corrcoef(T[m], S[m])[0, 1], b['sharpe'], 100 * b['mdd'], c['sharpe'], 100 * c['mdd'], c['sharpe'] - b['sharpe'], 100 * (c['mdd'] - b['mdd'])))
    # calendar years of trend
    cal = {}
    for k, t in zip(keys, T): cal.setdefault(k[0], []).append(t)
    full = {y: float(np.prod(1 + np.array(v)) - 1) for y, v in cal.items() if len(v) == 12}
    best = max(full, key=full.get)
    print("TREND CALENDAR YEARS (total return %): " + " ".join("%d:%+.1f" % (y, 100 * full[y]) for y in sorted(full)))
    print("REDTEAM-A best trend calendar year = %d (%+.1f%%)" % (best, 100 * full[best]))
    base = stats(combo(S, B, T, .6, 0), RF); c = stats(combo(S, B, T, .6, .2), RF)
    m = yrs != best
    b2 = stats(combo(S[m], B[m], T[m], .6, 0), RF[m]); c2 = stats(combo(S[m], B[m], T[m], .6, .2), RF[m])
    print("REDTEAM-A drop year %d from all series | 60/40 sharpe=%.3f maxdd=%.1f%% | with 20%% trend sharpe=%.3f maxdd=%.1f%% | dSharpe=%+.3f (full sample %+.3f) dMaxDD=%+.1fpp (full sample %+.1fpp)" %
          (best, b2['sharpe'], 100 * b2['mdd'], c2['sharpe'], 100 * c2['mdd'], c2['sharpe'] - b2['sharpe'], c['sharpe'] - base['sharpe'], 100 * (c2['mdd'] - b2['mdd']), 100 * (c['mdd'] - base['mdd'])))
    T3 = T.copy(); T3[~m] = RF[~m]
    c3 = stats(combo(S, B, T3, .6, .2), RF)
    print("REDTEAM-A trend earns only T-bill in %d, stocks and bonds unchanged | with 20%% trend sharpe=%.3f maxdd=%.1f%% | dSharpe=%+.3f dMaxDD=%+.1fpp" %
          (best, c3['sharpe'], 100 * c3['mdd'], c3['sharpe'] - base['sharpe'], 100 * (c3['mdd'] - base['mdd'])))
    # top two years
    top2 = sorted(full, key=full.get)[-2:]
    T4 = T.copy(); m2 = np.isin(yrs, top2); T4[m2] = RF[m2]
    c4 = stats(combo(S, B, T4, .6, .2), RF)
    print("REDTEAM-A trend earns only T-bill in its two best years %s | with 20%% trend sharpe=%.3f maxdd=%.1f%% | dSharpe=%+.3f dMaxDD=%+.1fpp" %
          (sorted(top2), c4['sharpe'], 100 * c4['mdd'], c4['sharpe'] - base['sharpe'], 100 * (c4['mdd'] - base['mdd'])))
    pct, ppos, pdd = bootstrap_dsharpe(S, B, T, RF, .6, .2)
    print("BOOTSTRAP (stationary, mean block 12 months, 5000 draws) dSharpe 60/40 +20%% trend: p5=%+.3f median=%+.3f p95=%+.3f share_positive=%.3f share_smaller_maxdd=%.3f" % (pct[0], pct[1], pct[2], ppos, pdd))
    # rolling 10y
    if len(keys) >= 132:
        ds, dd = [], []
        for i in range(0, len(keys) - 120 + 1):
            sl = slice(i, i + 120)
            b = stats(combo(S[sl], B[sl], T[sl], .6, 0), RF[sl]); c = stats(combo(S[sl], B[sl], T[sl], .6, .2), RF[sl])
            ds.append(c['sharpe'] - b['sharpe']); dd.append(c['mdd'] - b['mdd'])
        ds = np.array(ds); dd = np.array(dd); iw = int(np.argmin(ds))
        print("ROLLING 10-YEAR WINDOWS (%d overlapping windows) 60/40 +20%% trend: dSharpe min=%+.3f (window starting %d-%02d) median=%+.3f max=%+.3f share_positive=%.3f | dMaxDD worst=%+.1fpp median=%+.1fpp share_smaller_maxdd=%.3f" %
              (len(ds), ds.min(), keys[iw][0], keys[iw][1], np.median(ds), ds.max(), (ds > 0).mean(), 100 * dd.min(), 100 * np.median(dd), (dd > 0).mean()))
    return full

def breakeven(S, B, T, RF, a=.6, w=.2):
    base = stats(combo(S, B, T, a, 0), RF)['sharpe']
    lo, hi = 0.0, 0.30
    for _ in range(50):
        mid = (lo + hi) / 2
        if stats(combo(S, B, T - mid / 12, a, w), RF)['sharpe'] > base: lo = mid
        else: hi = mid
    return lo

def main():
    ts = load_tsmom(); mkt, rf = load_french(); b10 = load_bond10()
    print("Generated %s by combine.py. Monthly data. Sharpe uses excess return over 1-month T-bill (Ken French RF)." % datetime.date.today())
    print("Stocks = CRSP US value-weighted market total return (Ken French Mkt-RF + RF), gross, no costs.")
    print("Bonds = 10y constant-maturity US Treasury total return computed from FRED DGS10 month-end yields, gross, no costs.")
    print("Combination rule: monthly rebalance to fixed weights; trend sleeve funded pro rata from stocks and bonds unless stated; no rebalancing costs.")

    # ---- A: backtest
    keys = [k for k in sorted(ts) if k in mkt and k in b10]
    S = np.array([mkt[k] for k in keys]); B = np.array([b10[k] for k in keys]); RF = np.array([rf[k] for k in keys])
    Tg = np.array([ts[k] for k in keys]) + RF
    decs = [(1985, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026)]
    section("A1 BACKTEST GROSS: AQR TSMOM factor (Moskowitz-Ooi-Pedersen 12-month time-series momentum, updated by AQR)", keys, S, B, Tg, RF, decs,
            "Trend = TSMOM excess return + T-bill. Hypothetical, GROSS of fees and GROSS of trading costs. AQR reconstructs the history at each update.")
    print("BREAKEVEN A1: annual drag on the trend sleeve at which dSharpe of 60/40 +20%% trend = 0: %.2f%% per year" % (100 * breakeven(S, B, Tg, RF)))
    Tn = apply_fees(Tg, RF, keys, 0.02, 0.20, 0.0)
    section("A2 BACKTEST NET OF ASSUMED 2-AND-20: same factor after 2% management fee and 20% performance fee over annual high-water mark (my simulation), no trading cost deducted",
            keys, S, B, Tn, RF, decs, "Fee rule follows Hurst-Ooi-Pedersen appendix B; trading and roll costs NOT deducted (source gives no per-asset costs).")
    print("FEE DRAG A2: gross exret minus net exret = %.2f%% per year" % (100 * (stats(Tg, RF)['exret'] - stats(Tn, RF)['exret'])))
    Tm = apply_fees(Tg, RF, keys, 0.0125, 0.0, 0.01)
    section("A3 BACKTEST NET OF ASSUMED FLAT 1.25% FEE AND 1% TRADING COST (assumption, mutual-fund-like terms)", keys, S, B, Tm, RF, decs,
            "Flat 2.25% per year total drag, no performance fee. The 1% cost figure is an assumption, not a measured cost.")

    # ---- B: live fund basket
    funds = ['AQMIX', 'ASFYX', 'PQTIX', 'ABYIX', 'AHLIX', 'EVOIX', 'GMSSX', 'RYMFX', 'WTMF', 'FMF', 'DBMF', 'KMLM', 'CTA', 'MFTNX', 'EBSIX', 'TFPN', 'LFMIX']
    fr = {}
    print("\n==== B0 LIVE BASKET CONSTITUENTS (Yahoo Finance monthly adjusted close = NAV with distributions reinvested, net of fund expenses) ====")
    for f in funds:
        r, nm = load_yahoo(f); r = {k: v for k, v in r.items() if k <= (2026, 10)}; fr[f] = r
        ks = sorted(r)
        print("FUND %s | %s | first return month %d-%02d | last %d-%02d | months %d" % (f, nm, ks[0][0], ks[0][1], ks[-1][0], ks[-1][1], len(ks)))
    allk = sorted(set(k for r in fr.values() for k in r))
    basket = {}; cnt = {}
    for k in allk:
        v = [fr[f][k] for f in funds if k in fr[f]]
        if len(v) >= 3: basket[k] = float(np.mean(v)); cnt[k] = len(v)
    bk = sorted(basket)
    print("BASKET = equal weight of all listed funds with a return that month, rebalanced monthly, starts when 3 funds exist: %d-%02d to %d-%02d; funds in basket first month %d, last month %d" % (bk[0] + bk[-1] + (cnt[bk[0]], cnt[bk[-1]])))
    print("BASKET CAVEAT: only funds still quoted in November 2026 are included (dead funds are missing), so the basket is biased upward by survivorship.")
    vf, _ = load_yahoo('VFINX'); vb, _ = load_yahoo('VBMFX')
    # B1 with gross benchmarks, through French end
    keysB = [k for k in bk if k in mkt and k in b10]
    S = np.array([mkt[k] for k in keysB]); B = np.array([b10[k] for k in keysB]); RF = np.array([rf[k] for k in keysB]); T = np.array([basket[k] for k in keysB])
    section("B1 LIVE NET: equal-weight basket of US managed-futures mutual funds and ETFs vs gross CRSP stocks and 10y Treasury", keysB, S, B, T, RF, [(2010, 2019), (2020, 2026)],
            "Trend = fund basket total return, NET of all fund fees and trading costs actually paid. Survivors only.")
    print("BREAKEVEN B1: additional annual drag on the basket at which dSharpe of 60/40 +20%% trend = 0: %.2f%% per year (negative means already below zero)" % (100 * breakeven(S, B, T, RF)))
    # B2 investable benchmark
    keysC = [k for k in bk if k in vf and k in vb and k in rf]
    S2 = np.array([vf[k] for k in keysC]); B2 = np.array([vb[k] for k in keysC]); RF2 = np.array([rf[k] for k in keysC]); T2 = np.array([basket[k] for k in keysC])
    section("B2 LIVE NET, INVESTABLE BENCHMARK: same basket vs Vanguard 500 Index fund (VFINX) and Vanguard Total Bond Market Index fund (VBMFX), all legs net of fund expenses",
            keysC, S2, B2, T2, RF2, [(2010, 2019), (2020, 2026)], "Red-team (c): second benchmark, different bond leg (aggregate bonds instead of 10y Treasury).")

    # ---- C: gap live vs backtest on overlap
    keysO = [k for k in bk if k in ts and k in rf]
    RFo = np.array([rf[k] for k in keysO]); L = np.array([basket[k] for k in keysO]); G = np.array([ts[k] for k in keysO]) + RFo
    sl, sg = stats(L, RFo), stats(G, RFo)
    print("\n==== C GAP: live net basket vs gross TSMOM backtest over the overlap ====")
    print("overlap %d-%02d to %d-%02d, %d months" % (keysO[0] + keysO[-1] + (len(keysO),)))
    print("GAP live basket: %s" % fmt(sl)); print("GAP gross backtest: %s" % fmt(sg))
    print("GAP correlation of monthly returns live vs backtest = %.2f" % np.corrcoef(L, G)[0, 1])
    print("GAP Sharpe: backtest %.3f minus live %.3f = %.3f; at 10%% volatility that is %.2f%% per year" % (sg['sharpe'], sl['sharpe'], sg['sharpe'] - sl['sharpe'], 10 * (sg['sharpe'] - sl['sharpe'])))
    beta = np.cov(L - RFo, G - RFo)[0, 1] / np.var(G - RFo, ddof=1); alpha = 12 * ((L - RFo).mean() - beta * (G - RFo).mean())
    print("GAP regression of live excess on backtest excess: beta=%.3f annual alpha=%.2f%%" % (beta, 100 * alpha))
    yrs = np.array([k[0] for k in keysO])
    for lo, hi in [(2010, 2019), (2020, 2026)]:
        m = (yrs >= lo) & (yrs <= hi)
        a, b = stats(L[m], RFo[m]), stats(G[m], RFo[m])
        print("GAP %d-%d: live sharpe=%.3f exret=%.2f%% vol=%.2f%% | backtest sharpe=%.3f exret=%.2f%% vol=%.2f%%" % (lo, hi, a['sharpe'], 100 * a['exret'], 100 * a['vol'], b['sharpe'], 100 * b['exret'], 100 * b['vol']))
    # pre/post publication split for the backtest (Moskowitz-Ooi-Pedersen sample ended 2009)
    keysA = [k for k in sorted(ts) if k in rf]
    for lo, hi, lab in [(1985, 2009, "in-sample of the 2012 paper"), (2010, 2026, "after the paper's sample")]:
        kk = [k for k in keysA if lo <= k[0] <= hi]
        st = stats(np.array([ts[k] + rf[k] for k in kk]), np.array([rf[k] for k in kk]))
        print("BACKTEST SPLIT %d-%d (%s): %s" % (lo, hi, lab, fmt(st)))

if __name__ == '__main__':
    main()
