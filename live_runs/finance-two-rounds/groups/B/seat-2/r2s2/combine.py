"""B.2 r2e2: combined forecast x trade-rate table. Dev figures are descriptive statistics of evaluator dev
series of this seat's own evaluations; selection buckets are copied from evaluator replies (own) or board
messages (B.1, group A). Nothing here is a score. Usage: combine.py <seat dir>"""
import json, sys, pathlib
import numpy as np
S = pathlib.Path(sys.argv[1]); STEP = 0.8417732500909205
src = {"inc_f03_daily": "r2/evals/inc.json", "f03_a025": "r2/evals/f03_pa.json", "null_f00_a025": "r2/evals/null_pa.json",
       "f01_daily": "r2s2/evals/f01_daily.json", "f01_a025": "r2s2/evals/f01_pa.json",
       "R2_daily": "evals/r2_rank_v0_b0_l0.json", "R2_a025": "s2/evals/pa_r2_rank.json"}
# selection: (coarse, beats bit, where it is recorded)
sel = {"inc_f03_daily": (-STEP, None, "incumbent"), "f03_a025": (STEP, True, "E000113 M000099"),
       "null_f00_a025": (-STEP, False, "E000115 M000100"), "f01_daily": (-STEP, False, "M000025"),
       "f01_a025": (0.0, False, "M000103"), "R2_daily": (0.0, False, "M000104"), "R2_a025": (STEP, True, "M000039")}
ev = {n: json.loads((S / p).read_text()) for n, p in src.items()}
def series(e):
    x = json.loads(pathlib.Path(e["series_file"]).read_text())
    if isinstance(x, dict):
        k = [k for k in x if k != "unit_ids"]; x = x[k[0]]
    return np.asarray(x, dtype=float)
X = {n: series(e) for n, e in ev.items()}
def sh(x): return x.mean() / x.std() * np.sqrt(252)
def infl(x):
    m, s = x.mean(), x.std(); return (x - m) / s - 0.5 * m / s * (((x - m) / s) ** 2 - 1)
def dse(x, y): return (infl(x) - infl(y)).std() / np.sqrt(len(x)) * np.sqrt(252)
bk = lambda v: int(np.round(v / STEP))
W = (80, 435, 790, 1145)
print("bucket step %.10f ; bucket index = round(sharpe / step) (assumption, as in M000091)" % STEP)
print("== A. cells: dev (evaluator) and selection bucket ==")
for n in src:
    e = ev[n]; m = e["public_metrics"]; wb = [bk(sh(X[n][w:w + 355])) for w in W]
    print(f"CELL {n}: dev_eval={e['id']} dev_net={e['public_score']:.4f} dev_gross={m['gross_sharpe']:.4f} turnover={m['turnover']:.4f} annual_cost={m['annual_cost']:.4f} annual_vol={m['annual_volatility']:.4f} annual_return={m['annual_return']:.4f} dev_window_buckets={wb} selection_bucket={bk(sel[n][0]):+d} beats={sel[n][1]} ({sel[n][2]})")
print("== B. pairs: dev paired difference, dev-window bucket differences, selection bucket difference ==")
pairs = [("f03_a025", "inc_f03_daily", "trade rate on f03"), ("f01_a025", "f01_daily", "trade rate on f01"), ("R2_a025", "R2_daily", "trade rate on R2"),
         ("f01_daily", "inc_f03_daily", "forecast f01 vs f03, daily"), ("f01_a025", "f03_a025", "forecast f01 vs f03, a=0.25"),
         ("R2_a025", "f03_a025", "forecast R2 vs f03, a=0.25"), ("R2_daily", "inc_f03_daily", "forecast R2 vs f03, daily"),
         ("f03_a025", "null_f00_a025", "forecast f03 vs null f00, a=0.25"), ("f01_a025", "null_f00_a025", "forecast f01 vs null f00, a=0.25"),
         ("null_f00_a025", "inc_f03_daily", "null slow vs incumbent")]
for a, b, lab in pairs:
    x, y = X[a], X[b]; d = sh(x) - sh(y); se = dse(x, y)
    wd = [sh(x[w:w + 355]) - sh(y[w:w + 355]) for w in W]; ws = [dse(x[w:w + 355], y[w:w + 355]) for w in W]
    wb = [bk(sh(x[w:w + 355])) - bk(sh(y[w:w + 355])) for w in W]; bit = [bool(q > s) for q, s in zip(wd, ws)]
    sb = bk(sel[a][0]) - bk(sel[b][0]); gap = min(abs(sb - q) for q in wb)
    verdict = "OUTSIDE dev-window range (>= 2 buckets from every window)" if gap >= 2 else "not separated from dev windows"
    ma, mb = ev[a]["public_metrics"], ev[b]["public_metrics"]
    print(f"PAIR {a} minus {b} [{lab}]: dev_sharpe_diff={d:+.4f} delta_se={se:.4f} annual_return_diff={ma['annual_return']-mb['annual_return']:+.4f} annual_cost_diff={ma['annual_cost']-mb['annual_cost']:+.4f} vol={ma['annual_volatility']:.4f}/{mb['annual_volatility']:.4f} corr={np.corrcoef(x,y)[0,1]:+.3f} | window_diff=" + "/".join(f"{q:+.3f}" for q in wd) + " window_se=" + "/".join(f"{q:.3f}" for q in ws) + f" window_bucket_diff={wb} window_diff_exceeds_one_se={bit} | selection_bucket_diff={sb:+d} min_distance_to_dev_windows={gap} -> {verdict}")
print("== C. what a selection bucket difference bounds ==")
print("A bucket difference of k between two cells bounds the unrounded difference to the open interval ((k-1)*step, (k+1)*step).")
for a, b in (("f01_a025", "f03_a025"), ("f01_daily", "inc_f03_daily"), ("f03_a025", "inc_f03_daily"), ("f03_a025", "null_f00_a025")):
    k = bk(sel[a][0]) - bk(sel[b][0]); d = sh(X[a]) - sh(X[b])
    wse = np.mean([dse(X[a][w:w + 355], X[b][w:w + 355]) for w in W])
    print(f"BOUND {a} minus {b}: selection bucket diff {k:+d} -> unrounded diff in ({(k-1)*STEP:+.4f}, {(k+1)*STEP:+.4f}); dev diff {d:+.4f}; dev minus upper bound = {d-(k+1)*STEP:+.4f} = {(d-(k+1)*STEP)/wse:+.2f} mean 355-day paired se ({wse:.3f}); dev minus lower bound = {d-(k-1)*STEP:+.4f} = {(d-(k-1)*STEP)/wse:+.2f} se")
print("== D. f03 a=0.25 against the zero-forecast floor ==")
m = ev["f03_a025"]["public_metrics"]; fl = -m["annual_cost"] / m["annual_volatility"]; lo = 0.5 * STEP
s355 = float(np.mean([infl(X["f03_a025"][w:w + 355]).std() / np.sqrt(355) * np.sqrt(252) for w in W]))
print(f"FLOOR f03_a025: zero-forecast expectation at its dev cost and vol = {fl:+.4f}; selection bucket +1 means unrounded score in ({lo:+.4f}, {3*lo:+.4f}); lower edge minus floor = {lo-fl:+.4f} = {(lo-fl)/s355:.2f} single-book 355-day se ({s355:.3f}); bucket centre minus floor = {STEP-fl:+.4f} = {(STEP-fl)/s355:.2f} se; dev net {ev['f03_a025']['public_score']:.4f}")
m = ev["null_f00_a025"]["public_metrics"]; fl = -m["annual_cost"] / m["annual_volatility"]
print(f"FLOOR null_f00_a025: zero-forecast expectation = {fl:+.4f}; selection bucket -1 means unrounded score in ({-3*lo:+.4f}, {-lo:+.4f}); the floor lies {'inside' if -3*lo < fl < -lo else 'outside'} that interval ({'above its upper edge by %.4f' % (fl + lo) if fl > -lo else ''})")
