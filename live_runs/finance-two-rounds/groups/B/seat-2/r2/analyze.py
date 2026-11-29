"""Round 2 stage r2e1, seat B.2: cost floor. 'eval' lines are copied from evaluator replies (evals/*.json).
Paired differences, SEs, the local replay (gross series) and the floor arithmetic are derived descriptive
statistics on the dev split, not scores. Usage: analyze.py <r2 dir> <train.npz>"""
import json, sys, pathlib, importlib.util
import numpy as np
S = pathlib.Path(sys.argv[1]); d = np.load(sys.argv[2])
F = d["features"].astype(float); Rr = d["fwd_returns"].astype(float)
def series(e):
    x = json.loads(pathlib.Path(e["series_file"]).read_text())
    if isinstance(x, dict):
        k = [k for k in x if k != "unit_ids"]; x = x[k[0]]
    return np.asarray(x, dtype=float)
def sh(x): return x.mean() / x.std() * np.sqrt(252)
def infl(x):
    m, s = x.mean(), x.std(); return (x - m) / s - 0.5 * m / s * (((x - m) / s) ** 2 - 1)
def dse(x, y): return (infl(x) - infl(y)).std() / np.sqrt(len(x)) * np.sqrt(252)
def sse(x): return infl(x).std() / np.sqrt(len(x)) * np.sqrt(252)
def boot(a, b, L=21, n=4000):
    rng = np.random.default_rng(0); T = len(a); nb = int(np.ceil(T / L)); out = []
    for _ in range(n):
        st = rng.integers(0, T - L + 1, nb); idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:T]
        out.append(sh(a[idx]) - sh(b[idx]))
    return float(np.std(out))
names = ["inc", "f03_pa", "null_pa"]
ev = {n: json.loads((S / "evals" / (n + ".json")).read_text()) for n in names}
print("== A. evaluator dev figures (copied) ==")
for n in names:
    e = ev[n]; m = e["public_metrics"]; dg = e["diagnostics"]
    print(f"EVAL {n} {e['id']} cand={e['cand_id']} net_sharpe={e['public_score']:.4f} se={e['score_se']:.4f} gross_sharpe={m['gross_sharpe']:.4f} turnover={m['turnover']:.5f} gross_exposure={m['gross_exposure']:.3f} active_fraction={m['active_fraction']:.3f} annual_return={m['annual_return']:.5f} annual_volatility={m['annual_volatility']:.5f} annual_cost={m['annual_cost']:.5f} breakeven_bp={dg['breakeven_cost_bp']:.2f} net_by_third={[round(v,3) for v in dg['net_sharpe_by_third']]}")
print("== B. local replay of each candidate under the evaluator's rules (gross and cost series) ==")
G = {}; C = {}
for n in names:
    spec = importlib.util.spec_from_file_location(n, S / (n + ".py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    prev = np.zeros(40); g = []; c = []
    for t in range(1500):
        w = np.asarray(mod.positions(F[:t + 1], Rr[:t]), dtype=float); w = w - w.mean(); a = np.abs(w).sum()
        if a > 1: w = w / a
        g.append(float(w @ Rr[t])); c.append(0.001 * np.abs(w - prev).sum()); prev = w
    G[n] = np.array(g); C[n] = np.array(c); x = series(ev[n])
    print(f"REPLAY {n}: max_abs_diff_of_net_series_vs_evaluator={np.abs(G[n] - C[n] - x).max():.2e} replay_net_sharpe={sh(G[n]-C[n]):.4f} replay_gross_sharpe={sh(G[n]):.4f} turnover_by_third={C[n][:500].mean()*1e3:.4f}/{C[n][500:1000].mean()*1e3:.4f}/{C[n][1000:].mean()*1e3:.4f}")
print("== C. red-team (a): gross Sharpe of each book by third (replay), SE by delta method ==")
for n in names:
    parts = []
    for i in (0, 500, 1000):
        g = G[n][i:i + 500]; s = sh(g); se = sse(g); parts.append(f"days {i}-{i+499}: gross_sharpe={s:+.3f} se={se:.3f} z={s/se:+.2f}")
    print(f"GROSS_THIRDS {n}: " + " | ".join(parts) + f" | all: gross_sharpe={sh(G[n]):+.3f} se={sse(G[n]):.3f}")
print("== D. paired differences against the incumbent (evaluator dev net series) ==")
inc = series(ev["inc"])
for n in ("f03_pa", "null_pa"):
    x = series(ev[n]); dd = sh(x) - sh(inc); se = dse(x, inc); sb = boot(x, inc); dm = x - inc
    th = [round(float(sh(x[i:i+500]) - sh(inc[i:i+500])), 3) for i in (0, 500, 1000)]
    ma, mi = ev[n]["public_metrics"], ev["inc"]["public_metrics"]
    print(f"PAIRED {n} minus inc ({ev[n]['id']}, {ev['inc']['id']}): net_sharpe_diff={dd:+.4f} delta_se={se:.4f} block_bootstrap_se={sb:.4f} z_delta={dd/se:+.2f} sharpe_diff_by_third={th} corr={np.corrcoef(x,inc)[0,1]:+.4f}")
    print(f"PAIRED_RETURN {n} minus inc: annual_net_return_diff={ma['annual_return']-mi['annual_return']:+.5f} annual_cost_diff={ma['annual_cost']-mi['annual_cost']:+.5f} annual_gross_return_diff={(G[n].mean()-G['inc'].mean())*252:+.5f} annual_volatility={ma['annual_volatility']:.5f} vs {mi['annual_volatility']:.5f} gross_sharpe_diff={ma['gross_sharpe']-mi['gross_sharpe']:+.4f} mean_daily_net_diff_bp={dm.mean()*1e4:+.4f} t_mean_diff={dm.mean()/(dm.std()/np.sqrt(len(dm))):+.2f}")
    ws = []
    for s0 in (80, 435, 790, 1145):
        a, b = x[s0:s0 + 355], inc[s0:s0 + 355]; ws.append((sh(a) - sh(b), dse(a, b)))
    print(f"WINDOWS355 {n} minus inc, starts 80/435/790/1145: sharpe_diff=" + "/".join(f"{w[0]:+.3f}" for w in ws) + " delta_se=" + "/".join(f"{w[1]:.3f}" for w in ws) + f" mean_window_se={np.mean([w[1] for w in ws]):.3f} gain_needed_for_z1.645={1.645*np.mean([w[1] for w in ws]):.3f}")
print("== E. cost-floor arithmetic (from the evaluator figures in A) ==")
mi = ev["inc"]["public_metrics"]; mf = ev["f03_pa"]["public_metrics"]; mn = ev["null_pa"]["public_metrics"]
lost = mi["gross_sharpe"] - ev["inc"]["public_score"]
print(f"FLOOR incumbent: gross_sharpe {mi['gross_sharpe']:.4f} minus net_sharpe {ev['inc']['public_score']:.4f} = {lost:.4f} Sharpe lost to costs; annual_cost/annual_volatility = {mi['annual_cost']/mi['annual_volatility']:.4f}")
vol = 0.055
for to in (0.14, mf["turnover"], mn["turnover"]):
    c = to * 0.001 * 252; print(f"FLOOR zero-forecast book at turnover {to:.4f}: annual_cost={c:.5f} expected_net_sharpe={-c/vol:+.4f} (volatility {vol}); paired gain over a zero-forecast incumbent (expected {-mi['annual_cost']/mi['annual_volatility']:+.4f}) = {-c/vol + mi['annual_cost']/mi['annual_volatility']:+.4f}; gate needs 1.4 at paired SE 0.86")
print(f"FLOOR measured null slow book: net_sharpe {ev['null_pa']['public_score']:+.4f} against -annual_cost/annual_volatility = {-mn['annual_cost']/mn['annual_volatility']:+.4f}")
