"""Stage r1e2: paired comparison of clip-2 z target vs rank target inside partial adjustment a=0.25.
'eval' figures are copied from evaluator replies. Paired differences, SEs (delta method and 21-day block
bootstrap, 4000 draws, seed 0) and the local turnover replay are derived descriptive statistics, not scores."""
import json, sys, pathlib, importlib.util
import numpy as np
S = pathlib.Path(sys.argv[1]); d = np.load(sys.argv[2])
F = d["features"].astype(float); Rr = d["fwd_returns"].astype(float)
def series(e):
    x = json.loads(pathlib.Path(e["series_file"]).read_text())
    if isinstance(x, dict):
        for k in ("unit_scores", "series", "values", "per_unit", "net_returns", "scores"):
            if k in x: x = x[k]; break
    return np.asarray(x, dtype=float)
def sh(x): return x.mean() / x.std() * np.sqrt(252)
def infl(x):
    m, s = x.mean(), x.std(); return (x - m) / s - 0.5 * m / s * (((x - m) / s) ** 2 - 1)
def boot(a, b, L=21, n=4000):
    rng = np.random.default_rng(0); T = len(a); nb = int(np.ceil(T / L)); out = []
    for _ in range(n):
        st = rng.integers(0, T - L + 1, nb); idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:T]
        out.append(sh(a[idx]) - sh(b[idx]))
    return float(np.std(out))
ev = {p.stem: json.loads(p.read_text()) for p in sorted((S / "evals").glob("*.json"))}
for n, e in ev.items():
    m = e["public_metrics"]; dg = e["diagnostics"]
    print(f"{n} {e['id']} eval net={e['public_score']:.4f} gross={m['gross_sharpe']:.4f} turnover={m['turnover']:.5f} gross_exp={m['gross_exposure']:.3f} active={m['active_fraction']:.3f} ann_vol={m['annual_volatility']:.4f} breakeven_bp={dg['breakeven_cost_bp']:.2f} cost_multiples={ {k: round(v,3) for k,v in dg['net_sharpe_at_cost_multiple'].items()} } thirds={[round(v,3) for v in dg['net_sharpe_by_third']]} best5={dg.get('share_of_net_from_best_5_days', dg.get('best5_share'))}")
for r in (1, 2):
    a, b = ev[f"pa_r{r}_z2"], ev[f"pa_r{r}_rank"]; x, y = series(a), series(b)
    dd = sh(x) - sh(y); se = (infl(x) - infl(y)).std() / np.sqrt(len(x)) * np.sqrt(252); sb = boot(x, y)
    th = [round(float(sh(x[i:i+500]) - sh(y[i:i+500])), 3) for i in (0, 500, 1000)]
    dm = (x - y); tm = dm.mean() / (dm.std() / np.sqrt(len(dm)))
    g0 = a['diagnostics']['net_sharpe_at_cost_multiple']['0'] - b['diagnostics']['net_sharpe_at_cost_multiple']['0']
    print(f"PAIRED R{r} pa_z2 minus pa_rank ({a['id']}, {b['id']}): sharpe_diff={dd:+.4f} delta_se={se:.4f} t_delta={dd/se:+.2f} block_bootstrap_se={sb:.4f} t_boot={dd/sb:+.2f} mean_daily_diff_bp={dm.mean()*1e4:+.4f} t_mean_diff={tm:+.2f} sharpe_diff_by_third={th} corr={np.corrcoef(x,y)[0,1]:.4f} diff_at_zero_cost={g0:+.4f}")
for n in ev:
    spec = importlib.util.spec_from_file_location(n, S / "cands" / (n + ".py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    prev = np.zeros(40); to = []; mx = []
    for t in range(1500):
        w = np.asarray(mod.positions(F[:t + 1], Rr[:t]), dtype=float); w = w - w.mean(); g = np.abs(w).sum()
        if g > 1: w = w / g
        to.append(np.abs(w - prev).sum()); mx.append(np.abs(w).max()); prev = w
    to = np.array(to); mx = np.array(mx)
    print(f"REPLAY {n}: turnover all={to.mean():.5f} thirds={to[:500].mean():.4f}/{to[500:1000].mean():.4f}/{to[1000:].mean():.4f} p95_daily={np.percentile(to,95):.3f} mean_max_abs_weight={mx.mean():.4f} max_abs_weight={mx.max():.4f}")
    # first-call check on a held-out-like call: full dev history, fresh module
    w = np.asarray(mod.positions(F, Rr[:1499]), dtype=float)
    print(f"FIRSTCALL {n}: gross={np.abs(w - w.mean()).sum():.6f} finite={bool(np.isfinite(w).all())}")
