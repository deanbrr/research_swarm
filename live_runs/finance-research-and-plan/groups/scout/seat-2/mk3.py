import json
m = json.load(open("synthesis.json"))
r = m["result"]
reps = [
("Share has 40 sources: 20 read in full by the lead, 12 at header level only (marked h), 8 not synthesised (ids in rationale; refs cap 32).", "40 sources: 20 read in full by the lead, 12 at header level (marked h), 8 not synthesised (see rationale)."),
("; none matches a small universe, about 12 anonymous features, daily, net of costs.", "; none has a small universe, about 12 anonymous features, daily, net."),
("Estimated mean-variance loses to 1/N with few assets: 4 assets need a 50-year window (M000044; one; M000046h).", "Estimated mean-variance loses to 1/N: 4 assets need a 50-year window (M000044; one; M000046h)."),
("Shallow nonlinear beats linear:", "Nonlinear beats linear:"),
("Reversal gross return fell 1.38%/day (1995) to 0.13% (2007) (M000037)", "Reversal gross return fell from 1.38%/day in 1995 to 0.13% in 2007 (M000037)"),
("ML on lagged returns, S&P 500, 5bp per half-turn: Sharpe 4.71 to 1.81 (M000038)", "ML on lagged returns, S&P 500, 5bp per half-turn, gross to net Sharpe: 4.71 to 1.81 (M000038)"),
("101 production alphas 2010-13: median Sharpe 2.22, turnover 0.48/day, pairwise corr 0.16, costs not stated (M000042; one).", "101 production alphas 2010-13: median Sharpe 2.22, turnover 0.48/day, mean pairwise corr 0.16, costs not stated (M000042; one)."),
("Theory: proportional cost gives a no-trade band, quadratic gives exponential smoothing", "Theory: proportional cost gives a no-trade band, quadratic cost exponential smoothing"),
("Monthly evidence: above 50% one-sided monthly turnover only 2 strategies keep a significant net spread; buy/hold band cuts turnover 41%; 2/3 fewer rebalances save 1/3 (M000065).", "Monthly: above 50% one-sided monthly turnover only 2 anomalies keep a significant net spread; buy/hold band cuts turnover 41% (M000065)."),
("888 live algorithms: backtest vs live Sharpe R2 0.02, more backtests, larger shortfall (M000036).", "888 live algorithms: backtest vs live Sharpe R2 0.02; shortfall grows with backtests run (M000036)."),
("Best of 10 zero-skill trials on 1 year: expected Sharpe 1.57; 5 years supports at most 45 configurations (M000049).", "Best of 10 zero-skill trials on 1 year: expected Sharpe 1.57; 5 years allow at most 45 trials (M000049)."),
("Tests and haircuts, header only: M000048h, M000051h, M000054h, M000062h.", "Also M000048h, M000051h, M000054h, M000062h."),
("NOT FOUND: gross vs net Sharpe of band vs smoothing on a daily proportional-cost long/short book; Suhonen et al. 2017 full text.", "NOT FOUND: net Sharpe of band vs smoothing on a daily proportional-cost long/short book; Suhonen et al. 2017 full text."),
("forecasts overstate dispersion, slope 0.44-0.80 (M000031): 3 independent.", "forecast slope 0.44-0.80 (M000031): 3 independent."),
("mean-variance R2 below 0, L2 shrinkage needed, sparsity hurts (M000033)", "mean-variance R2 below 0, L2 shrinkage needed (M000033)"),
]
for a,b in reps:
    assert a in r, a
    r = r.replace(a,b)
m["result"]=r
print(len(r)); print(r)
json.dump(m, open("synthesis.json","w"), indent=1)
