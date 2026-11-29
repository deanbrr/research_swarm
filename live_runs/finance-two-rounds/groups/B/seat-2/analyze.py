"""Table of evaluator metrics per variant, plus paired comparison with the same-reference rank-linear book.
Sharpe figures labelled 'eval' are copied from the evaluator replies; the paired difference, its SE (delta
method on the paired daily net series from the evaluator's series files) and market correlations are
derived descriptive statistics, not scores."""
import json, sys, pathlib
import numpy as np
S = pathlib.Path(sys.argv[1]); npz = sys.argv[2]
mkt = np.load(npz)["fwd_returns"].astype(float).mean(axis=1)
def series(e):
    d = json.loads(pathlib.Path(e["series_file"]).read_text())
    if isinstance(d, dict):
        for k in ("unit_scores", "series", "values", "per_unit", "net_returns", "scores"):
            if k in d: d = d[k]; break
    return np.asarray(d, dtype=float)
def sh(x): return x.mean() / x.std() * np.sqrt(252)
def dsh(a, b):
    # delta-method SE of Sharpe(a)-Sharpe(b) on paired daily series (influence functions)
    def infl(x):
        m, s = x.mean(), x.std()
        return (x - m) / s - 0.5 * m / s * (((x - m) / s) ** 2 - 1)
    d = infl(a) - infl(b)
    return (sh(a) - sh(b)), d.std() / np.sqrt(len(a)) * np.sqrt(252)
ev = {p.stem: json.loads(p.read_text()) for p in sorted((S / "evals").glob("*.json"))}
print("name eval net gross turnover gross_exp active ann_vol breakeven_bp thirds | d_vs_ref paired_se t | d_by_third | corr_mkt | sh@0.5x d@0.5x")
for n, e in ev.items():
    if not e.get("valid"): print(n, "INVALID", e.get("error")); continue
    ref = ev.get(n[:2] + "_rank_v0_b0_l0")
    x = series(e); m = e["public_metrics"]; dg = e["diagnostics"]
    line = f"{n} {e['id']} net={e['public_score']:.4f} gross={m['gross_sharpe']:.4f} to={m['turnover']:.4f} ge={m['gross_exposure']:.3f} af={m['active_fraction']:.3f} vol={m['annual_volatility']:.4f} be={dg['breakeven_cost_bp']:.2f} thirds={[round(v,3) for v in dg['net_sharpe_by_third']]}"
    if ref is not None and len(x) == 1500:
        y = series(ref); d, se = dsh(x, y)
        th = [round(float(sh(x[i:i+500]) - sh(y[i:i+500])), 3) for i in (0, 500, 1000)]
        # half cost: net + 0.5*cost; cost_t unknown per day -> use mean cost (approximation flagged)
        hx = x + 0.5 * dg["mean_daily_cost_bp"] / 1e4; hy = y + 0.5 * ref["diagnostics"]["mean_daily_cost_bp"] / 1e4
        line += f" | d={d:+.4f} se={se:.4f} t={d/se if se>0 else 0:+.2f} | d_thirds={th} | corr_mkt={np.corrcoef(x, mkt)[0,1]:+.4f} | sh05~{sh(hx):.3f} d05~{sh(hx)-sh(hy):+.3f}"
    print(line)
