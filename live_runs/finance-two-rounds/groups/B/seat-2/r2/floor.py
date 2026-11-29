"""Cost-floor arithmetic from the evaluator's dev figures (evals/*.json). Derived arithmetic, not scores.
Usage: floor.py <r2 dir>"""
import json, sys, pathlib
S = pathlib.Path(sys.argv[1])
ev = {n: json.loads((S / "evals" / (n + ".json")).read_text()) for n in ("inc", "f03_pa", "null_pa")}
mi, mf, mn = (ev[n]["public_metrics"] for n in ("inc", "f03_pa", "null_pa"))
si = ev["inc"]["public_score"]
print(f"F1 incumbent dev: gross_sharpe {mi['gross_sharpe']:.4f} - net_sharpe {si:.4f} = {mi['gross_sharpe']-si:.4f} Sharpe lost to costs (annual_cost {mi['annual_cost']:.5f} / annual_volatility {mi['annual_volatility']:.5f} = {mi['annual_cost']/mi['annual_volatility']:.4f})")
zi = -mi["annual_cost"] / mi["annual_volatility"]
print(f"F2 incumbent with zero forecast: expected net_sharpe = {zi:+.4f}")
VOL = 0.055
for lab, to in (("0.14 (brief)", 0.14), ("0.1568 (f03 a=0.25 measured)", mf["turnover"]), ("0.0741 (f00 a=0.25 measured)", mn["turnover"])):
    c = to * 0.001 * 252; z = -c / VOL
    print(f"F3 zero-forecast book at turnover {lab}: annual_cost {c:.5f}, expected net_sharpe {z:+.4f} at volatility {VOL}; expected paired gain over a zero-forecast incumbent {z - zi:+.4f}")
print("F4 gain needed for one-sided z 1.645 on 355 days: 1.413 at paired SE 0.859 (M000083, R2 a=0.25); 0.707 at paired SE 0.430 (f03 a=0.25 against incumbent, dev windows); 1.984 at paired SE 1.206 (f00 a=0.25 against incumbent, dev windows)")
cs = (mi["annual_cost"] - mf["annual_cost"]) / VOL
print(f"F5 f03 a=0.25 against incumbent: annual cost saved {mi['annual_cost']-mf['annual_cost']:.5f} = {cs:.4f} Sharpe at volatility {VOL}; ratio to the 0.707 needed = {cs/0.707:.2f}; ratio of the zero-forecast 0.14-turnover gain to the 1.413 needed = {(-0.14*0.252/VOL - zi)/1.413:.2f}")
print(f"F6 a book holding nothing scores 0.0 and would gain {-zi:+.4f} over a zero-forecast incumbent; the active_fraction >= 0.8 limit excludes it")
